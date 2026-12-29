"""Scene loader and WorldVerse-AR 4-step streaming MLX inference pipeline.

Implements exact stage-boundary encoder offloading (`UMT5-XXL`, `OpenCLIP ViT-H/14`,
`Wan2.1` VAE encoder, `WorldVerse-AR` DiT+ControlBranch, `LightVAE Lite` or `Wan2.1` decoder),
`JointKVBuffer` caching, `condition_cache`, and frame-local `_RenderWindow` depth normalization.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Callable

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

from .camera import (
    camera_to_plucker_map,
    normalize_target_and_reference_poses,
    pack_plucker_map,
    rank_camera_coordinates,
    rank_rope_features,
    resize_crop_geometry,
    robust_camera_origin_divisor,
    scale_pose_translation,
    validate_cameras,
)
from .clip_encoder import OpenCLIPViTH14MLX
from .config import WorldVerseARConfig
from .dit import ARCache, WorldVerseARModelMLX, pdd_inference_mix, should_quantize_linear
from .gs_renderer_mlx import MLXGaussians, render_gaussians_rgbed
from .lightvae import load_lightvae_lite_mlx
from .spz_io import load_gaussians
from .text_encoder import UMT5TextEncoderMLX
from .vae import Wan21VideoVAE


@dataclass
class ScenePackage:
    width: int
    height: int
    prompt: str
    divisor: float
    first_frame: np.ndarray            # [H, W, 3] uint8
    target_poses: np.ndarray           # [F, 4, 4] float32
    target_intrs: np.ndarray           # [F, 3, 3] float32
    ref_images: np.ndarray | None      # [R, H, W, 3] uint8
    ref_poses: np.ndarray | None       # [R, 4, 4] float32
    ref_intrs: np.ndarray | None       # [R, 3, 3] float32
    spz_path: Path | None
    rendering: np.memmap | None
    mask: np.memmap | None

    @property
    def conditioning(self) -> str:
        if self.spz_path is not None:
            return "spz"
        return "prerendered" if self.rendering is not None else "camera_only"


def load_scene_package(
    input_dir: str | Path,
    *,
    width: int | None = None,
    height: int | None = None,
    max_frames: int | None = None,
) -> ScenePackage:
    root = Path(input_dir).expanduser().resolve()
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    w, h = int(meta["width"]), int(meta["height"])
    width = w if width is None else int(width)
    height = h if height is None else int(height)
    if width % 16 != 0 or height % 16 != 0 or width > w or height > h:
        raise ValueError(f"Output {width}x{height} must be multiples of 16 and <= {w}x{h}")

    paths = sorted(
        p for p in (root / "reference").iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    files = [p.relative_to(root).as_posix() for p in paths]
    if meta["first_frame"] not in files:
        raise ValueError(f"first_frame {meta['first_frame']!r} not in reference/")
    first = files.index(meta["first_frame"])

    with np.load(root / "cameras.npz", allow_pickle=False) as cams:
        rp, rk, tp, tk = (cams[k].astype(np.float32) for k in ("reference_poses", "reference_intrinsics", "target_poses", "target_intrinsics"))
    validate_cameras(rp, rk)
    validate_cameras(tp, tk)
    if max_frames is not None and max_frames > 0:
        tp = tp[:max_frames]
        tk = tk[:max_frames]

    rw, rh, x0, y0 = resize_crop_geometry(w, h, width, height)
    transform = np.array([[rw / w, 0, -x0], [0, rh / h, -y0], [0, 0, 1]], dtype=np.float64)
    imgs = []
    for p in paths:
        with Image.open(p) as im:
            im = im.convert("RGB").resize((rw, rh), Image.Resampling.BILINEAR)
            imgs.append(np.asarray(im.crop((x0, y0, x0 + width, y0 + height)), dtype=np.uint8))
    anchor = imgs.pop(first)
    keep = np.arange(len(rp)) != first
    if "divisor" in meta:
        divisor = float(meta["divisor"])
    else:
        divisor = 5.0 if meta["units"] == "meters" else robust_camera_origin_divisor(rp)

    spz_path = root / "geometry.spz"
    rend_path = root / "rendering.npy"
    mask_path = root / "mask.npy"
    rendering = np.load(rend_path, mmap_mode="r", allow_pickle=False) if rend_path.exists() else None
    mask = np.load(mask_path, mmap_mode="r", allow_pickle=False) if mask_path.exists() else None
    return ScenePackage(
        width=width,
        height=height,
        prompt=meta["prompt"],
        divisor=divisor,
        first_frame=anchor,
        target_poses=tp,
        target_intrs=(transform @ tk).astype(np.float32),
        ref_images=np.stack(imgs) if imgs else None,
        ref_poses=rp[keep] if imgs else None,
        ref_intrs=(transform @ rk[keep]).astype(np.float32) if imgs else None,
        spz_path=spz_path if spz_path.is_file() else None,
        rendering=rendering,
        mask=mask,
    )


def load_clip_encoder_mlx(ckpt_path: str | Path, dtype: mx.Dtype = mx.bfloat16) -> OpenCLIPViTH14MLX:
    """Load converted `clip_vision_bf16.safetensors` into pure MLX OpenCLIP ViT-H/14."""
    model = OpenCLIPViTH14MLX()
    weights = mx.load(str(ckpt_path))
    model.load_weights(list(weights.items()), strict=True)
    model.set_dtype(dtype)
    mx.eval(model.parameters())
    return model


def load_wan21_vae_mlx(ckpt_path: str | Path, dtype: mx.Dtype = mx.bfloat16) -> Wan21VideoVAE:
    vae = Wan21VideoVAE()
    weights = mx.load(str(ckpt_path))
    vae.load_weights(list(weights.items()), strict=True)
    vae.set_dtype(dtype)
    mx.eval(vae.parameters())
    return vae


def load_worldverse_ar_mlx(
    config_path: str | Path,
    weights_path: str | Path,
    *,
    quant_meta_path: str | Path | None = None,
    dtype: mx.Dtype = mx.bfloat16,
) -> tuple[WorldVerseARModelMLX, WorldVerseARConfig]:
    cfg = WorldVerseARConfig.from_json(config_path)
    model = WorldVerseARModelMLX(cfg)
    if quant_meta_path is not None and Path(quant_meta_path).is_file():
        qmeta = json.loads(Path(quant_meta_path).read_text(encoding="utf-8"))
        bits = int(qmeta["bits"])
        group_size = int(qmeta.get("group_size", 64))
        nn.quantize(
            model,
            group_size=group_size,
            bits=bits,
            class_predicate=lambda path, mod: should_quantize_linear(path, mod),
        )
    weights = mx.load(str(weights_path))
    model.load_weights(list(weights.items()), strict=True)
    # Keep non-quantized params aligned to target dtype where floating
    if quant_meta_path is None:
        model.set_dtype(dtype)
    mx.eval(model.parameters())
    return model, cfg


def _flow_match_schedule(num_steps: int = 4, shift: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    sigmas = np.linspace(1.0, 0.0, num_steps + 1, dtype=np.float32)[:-1]
    sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)
    timesteps = sigmas * 1000.0
    return sigmas, timesteps


def _depth_scale(depth_fhw: np.ndarray, opacity_fhw: np.ndarray | None, threshold: float = 0.5, pct: float = 0.98) -> float:
    valid = np.isfinite(depth_fhw) & (depth_fhw > 0.0)
    if opacity_fhw is not None:
        valid = valid & np.isfinite(opacity_fhw) & (opacity_fhw > threshold)
    vals = depth_fhw[valid]
    if vals.size == 0:
        return 1.0
    if vals.size > 1_000_000:
        step = math.ceil(vals.size / 1_000_000)
        vals = vals[::step][:1_000_000]
    return max(float(np.quantile(vals, pct)), 1e-6)


def _read_prerendered_window(scene: ScenePackage, indices: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f = len(indices)
    h, w = scene.height, scene.width
    if scene.rendering is None:
        zeros = np.zeros((f, h, w, 1), dtype=np.float32)
        return np.zeros((f, h, w, 3), dtype=np.float32), zeros.copy(), zeros.copy(), zeros.copy()
    arr = np.asarray(scene.rendering[indices], dtype=np.float32)
    src_h, src_w = arr.shape[1:3]
    if (src_w, src_h) != (w, h):
        rw, rh, x0, y0 = resize_crop_geometry(src_w, src_h, w, h)
        resized = []
        for i in range(f):
            # Bilinear per channel group via PIL for zero-torch dependency
            rgb_i = np.asarray(
                Image.fromarray(np.clip(arr[i, ..., :3] * 255.0, 0, 255).astype(np.uint8)).resize((rw, rh), Image.Resampling.BILINEAR)
            )[y0 : y0 + h, x0 : x0 + w].astype(np.float32) / 255.0
            d_i = np.asarray(Image.fromarray(arr[i, ..., 3], mode="F").resize((rw, rh), Image.Resampling.BILINEAR))[y0 : y0 + h, x0 : x0 + w]
            a_i = np.asarray(Image.fromarray(arr[i, ..., 4], mode="F").resize((rw, rh), Image.Resampling.BILINEAR))[y0 : y0 + h, x0 : x0 + w]
            resized.append((rgb_i, d_i[..., None], a_i[..., None]))
        rgb = np.stack([r[0] for r in resized])
        depth = np.stack([r[1] for r in resized])
        alpha = np.stack([r[2] for r in resized])
    else:
        rgb, depth, alpha = arr[..., :3], arr[..., 3:4], arr[..., 4:5]
    if scene.mask is not None:
        m = np.asarray(scene.mask[indices], dtype=np.float32)
        if m.shape[1:3] != (h, w):
            rw, rh, x0, y0 = resize_crop_geometry(m.shape[2], m.shape[1], w, h)
            m = np.stack(
                [
                    np.asarray(Image.fromarray(m[i, ..., 0].astype(np.uint8)).resize((rw, rh), Image.Resampling.NEAREST))[
                        y0 : y0 + h, x0 : x0 + w
                    ][..., None].astype(np.float32)
                    for i in range(f)
                ]
            )
    else:
        m = np.zeros((f, h, w, 1), dtype=np.float32)
    return rgb, depth, alpha, m


def _uint8_to_neg1_pos1_mx(arr_hwc: np.ndarray, dtype: mx.Dtype) -> mx.array:
    x = arr_hwc.astype(np.float32) / 255.0 * 2.0 - 1.0
    return mx.array(x, dtype=dtype)


def run_worldverse_ar_mlx(
    scene: ScenePackage,
    *,
    model_dir: str | Path,
    weights_name: str = "worldverse_ar_q4.safetensors",
    quant_meta_name: str | None = "quant_meta_q4.json",
    t5_path: str | Path = "/Volumes/1T ssd/models/vanast-mlx/umt5_xxl_bf16.safetensors",
    tokenizer_path: str | Path = "/Volumes/1T ssd/models/vanast-mlx/umt5_tokenizer.json",
    vae_path: str | Path = "/Volumes/1T ssd/models/vanast-mlx/wan21_vae_bf16.safetensors",
    lightvae_path: str | Path | None = None,
    use_lightvae: bool = True,
    render_opacity_threshold: float = 0.5,
    seed: int = 0,
    dtype: mx.Dtype = mx.bfloat16,
    kv_cache: bool = True,
    condition_cache: bool = True,
    on_chunk: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
) -> dict:
    """Run staged-offload pure MLX WorldVerse-AR inference and return timing + memory telemetry."""
    mdir = Path(model_dir)
    timings: dict[str, float] = {}
    peaks: dict[str, float] = {}
    t_total0 = time.perf_counter()
    mx.reset_peak_memory()

    # Stage 1: Streamed BF16 UMT5-XXL prompt encoding (offloaded immediately)
    t0 = time.perf_counter()
    t5 = UMT5TextEncoderMLX(t5_path, tokenizer_path, stream=True)
    text_ctx = t5.encode_padded(scene.prompt, dtype=dtype)
    mx.eval(text_ctx)
    del t5
    mx.clear_cache()
    timings["t5_encode_s"] = round(time.perf_counter() - t0, 3)
    peaks["t5_peak_gib"] = round(mx.get_peak_memory() / (1024**3), 3)
    print(f"[worldverse-mlx] stage1 T5: {timings['t5_encode_s']:.2f}s peak={peaks['t5_peak_gib']:.3f} GiB", flush=True)

    # Stage 2: OpenCLIP ViT-H/14 image encoding (offloaded immediately)
    t0 = time.perf_counter()
    clip = load_clip_encoder_mlx(mdir / "clip_vision_bf16.safetensors", dtype=dtype)
    clip_feat = clip.encode_image_hwc_uint8(scene.first_frame, dtype=dtype)
    mx.eval(clip_feat)
    del clip
    mx.clear_cache()
    timings["clip_encode_s"] = round(time.perf_counter() - t0, 3)
    peaks["clip_peak_gib"] = round(mx.get_peak_memory() / (1024**3), 3)

    # Stage 3: Pre-render 3DGS guidance with pure Metal rasterizer (if spz) + VAE encode fixed images & guidance
    t0 = time.perf_counter()
    gs_buf = MLXGaussians.from_data(load_gaussians(scene.spz_path)) if scene.spz_path is not None else None
    timings["gs_load_s"] = round(time.perf_counter() - t0, 3)

    cfg = WorldVerseARConfig.from_json(mdir / "config.json")
    ar_cfg = cfg.ar
    f_total = len(scene.target_poses)
    h, w = scene.height, scene.width
    lh, lw = h // 8, w // 8
    ph, pw = lh // 2, lw // 2

    # Encode all fixed images and target RGB guidance via framewise Wan2.1 VAE BEFORE loading 17B DiT (minimal peak RAM!)
    t0 = time.perf_counter()
    vae = load_wan21_vae_mlx(vae_path, dtype=dtype)
    anchor_mx = _uint8_to_neg1_pos1_mx(scene.first_frame[None, None], dtype)
    first_lat = vae.encode_framewise(anchor_mx)
    blank_lat = vae.encode_framewise(mx.zeros_like(anchor_mx))
    black_lat = vae.encode_framewise(mx.full(anchor_mx.shape, -1.0, dtype=dtype))
    ref_lat = None
    if scene.ref_images is not None:
        r_mx = _uint8_to_neg1_pos1_mx(scene.ref_images[None], dtype)
        ref_lat = vae.encode_framewise(r_mx)
        mx.eval(ref_lat)
    mx.eval(first_lat, blank_lat, black_lat)

    # Pre-compute per-frame rendered guidance RGB/Depth/Alpha/Mask + RGB latents (only for active windows in streaming mode!)
    # For optimal peak RAM and zero re-loading of VAE during DiT chunks, we cache rendered maps & depth latents
    # per AR chunk window OR encode RGB once and re-encode normalized depth per window before freeing VAE.
    # Let's pre-encode every window's normalized depth latent + every frame's RGB latent BEFORE loading DiT!
    # Wait: that is 100% mathematically IDENTICAL to WorldVerse-AR because camera path is known on disk,
    # AND keeps 17.28B DiT + VAE encoder NEVER co-resident (huge RAM win for 24-36GB Macs!).
    camera_only = scene.conditioning == "camera_only"
    render_time_s = 0.0
    frame_rgb_vis: dict[int, np.ndarray] = {}
    frame_depth_raw: dict[int, np.ndarray] = {}
    frame_alpha_raw: dict[int, np.ndarray] = {}
    frame_mask_raw: dict[int, np.ndarray] = {}
    frame_rgb_lat: dict[int, mx.array] = {}
    window_depth_lats: dict[int, mx.array] = {}

    chunk_bounds = [(s, min(s + ar_cfg.chunk_size, f_total)) for s in range(0, f_total, ar_cfg.chunk_size)]
    if not camera_only:
        for ci, (cs, ce) in enumerate(chunk_bounds):
            new_ids = list(range(cs, ce))
            if gs_buf is not None:
                tr = time.perf_counter()
                rgb_c, d_c, a_c = render_gaussians_rgbed(
                    gs_buf, scene.target_poses[new_ids], scene.target_intrs[new_ids], h, w
                )
                render_time_s += time.perf_counter() - tr
                m_c = np.zeros_like(a_c)
            else:
                rgb_c, d_c, a_c, m_c = _read_prerendered_window(scene, new_ids)
            rgb_mx = mx.array(rgb_c[None] * 2.0 - 1.0, dtype=dtype)
            rl_c = vae.encode_framewise(rgb_mx)
            mx.eval(rl_c)
            for k, fid in enumerate(new_ids):
                frame_rgb_vis[fid] = np.clip(rgb_c[k] * 255.0, 0, 255).astype(np.uint8)
                frame_depth_raw[fid] = d_c[k]
                frame_alpha_raw[fid] = a_c[k]
                frame_mask_raw[fid] = m_c[k]
                frame_rgb_lat[fid] = rl_c[:, k : k + 1]

            # Build window ids (Sink + Tail + current) for exact window-normalized depth latents
            hist_chunks = ar_cfg.history_chunks(ci)
            w_ids: list[int] = []
            for hc in hist_chunks:
                hs, he = chunk_bounds[hc]
                w_ids.extend(range(hs, he))
            w_ids.extend(new_ids)
            d_win = np.stack([frame_depth_raw[i][..., 0] for i in w_ids], axis=0)
            a_win = np.stack([frame_alpha_raw[i][..., 0] for i in w_ids], axis=0)
            d_scale = _depth_scale(d_win, a_win, threshold=render_opacity_threshold)
            valid = np.isfinite(d_win) & (d_win > 0.0) & np.isfinite(a_win) & (a_win > render_opacity_threshold)
            d_norm = np.where(valid, d_win, 0.0)
            d_norm = np.clip(d_norm / d_scale, 0.0, 1.0)
            d_rgb = np.repeat(d_norm[..., None], 3, axis=-1) * 2.0 - 1.0
            dl_win = vae.encode_framewise(mx.array(d_rgb[None], dtype=dtype))
            mx.eval(dl_win)
            window_depth_lats[ci] = dl_win
            # Drop depth buffers no longer needed by upcoming chunks (O(1) RAM on long loops)
            keep_d_ids = set(new_ids)
            for hc in ar_cfg.history_chunks(ci + 1):
                hs, he = chunk_bounds[hc]
                keep_d_ids.update(range(hs, he))
            frame_depth_raw = {fid: frame_depth_raw[fid] for fid in frame_depth_raw if fid in keep_d_ids}
    del vae, gs_buf
    mx.clear_cache()
    timings["gs_render_s"] = round(render_time_s, 3)
    timings["vae_encode_total_s"] = round(time.perf_counter() - t0 - render_time_s, 3)
    peaks["vae_enc_peak_gib"] = round(mx.get_peak_memory() / (1024**3), 3)
    print(
        f"[worldverse-mlx] stage3 GS+VAEenc: gs={timings['gs_render_s']:.2f}s vae={timings['vae_encode_total_s']:.2f}s peak={peaks['vae_enc_peak_gib']:.3f} GiB",
        flush=True,
    )

    # Stage 4: Load WorldVerse-AR DiT + ControlBranch (quantized Q4/Q8 or BF16)
    t0 = time.perf_counter()
    qmeta_path = (mdir / quant_meta_name) if quant_meta_name else None
    model, cfg = load_worldverse_ar_mlx(
        mdir / "config.json",
        mdir / weights_name,
        quant_meta_path=qmeta_path,
        dtype=dtype,
    )
    timings["dit_load_s"] = round(time.perf_counter() - t0, 3)
    peaks["dit_load_peak_gib"] = round(mx.get_peak_memory() / (1024**3), 3)

    sigmas, timesteps = _flow_match_schedule(cfg.pdd.eval_nfe, cfg.pdd.shift)
    mixes = [pdd_inference_mix(cfg.pdd, cfg.pdd.eval_nfe, s) for s in range(cfg.pdd.eval_nfe)]
    rng = np.random.default_rng(seed)

    cache = ARCache(kv_cache=kv_cache, condition_cache=condition_cache)
    outputs_lat: dict[int, mx.array] = {}
    all_decoded_latents: list[mx.array] = []
    chunk_times: list[float] = []
    ref_count = 0 if ref_lat is None else int(ref_lat.shape[1])

    # Reference camera rays relative to anchor (frame 0) are constant across all chunks
    ref_plucker_pack = None
    if ref_lat is not None and scene.ref_poses is not None and scene.ref_intrs is not None:
        _, ref_rel = normalize_target_and_reference_poses(
            scene.target_poses[:1][None], scene.ref_poses[None]
        )
        ref_rel = scale_pose_translation(ref_rel, scene.divisor)
        ref_pl = camera_to_plucker_map(ref_rel, scene.ref_intrs[None], h, w)
        ref_plucker_pack = mx.array(pack_plucker_map(ref_pl, ph, pw, 8), dtype=dtype)
        mx.eval(ref_plucker_pack)

    t_denoise0 = time.perf_counter()
    for ci, (cs, ce) in enumerate(chunk_bounds):
        tc0 = time.perf_counter()
        cur_count = ce - cs
        hist_chunks = ar_cfg.history_chunks(ci)
        hist_ids: list[int] = []
        for hc in hist_chunks:
            hs, he = chunk_bounds[hc]
            hist_ids.extend(range(hs, he))
        cur_ids = list(range(cs, ce))
        w_ids = hist_ids + cur_ids
        add_anchor = (ci > 0) and (0 not in hist_chunks)
        cam_ids = ([0] + w_ids) if add_anchor else w_ids

        t_poses_w = scene.target_poses[cam_ids][None]
        t_intrs_w = scene.target_intrs[cam_ids][None]
        r_poses = scene.ref_poses[None] if scene.ref_poses is not None else None
        t_rel, _ = normalize_target_and_reference_poses(t_poses_w, r_poses)
        t_rel = scale_pose_translation(t_rel, scene.divisor)
        t_pl = camera_to_plucker_map(t_rel, t_intrs_w, h, w)
        if add_anchor:
            t_pl = t_pl[:, 1:]
            t_poses_w_no_anc = scene.target_poses[w_ids][None]
        else:
            t_poses_w_no_anc = t_poses_w

        # RankRoPE features relative to frame 0 (even when frame 0 is sliced off)
        t_coords, r_coords = rank_rope_features(t_poses_w, r_poses, scene.divisor, cfg.rank_rope, apply_rank=False)
        if add_anchor:
            t_coords = t_coords[:, 1:]
        comb_coords = t_coords if r_coords is None else np.concatenate([t_coords, r_coords], axis=1)
        ranks = rank_camera_coordinates(comb_coords, cfg.rank_rope.eps_xyz, cfg.rank_rope.eps_dir)
        t_ranks = ranks[:, : len(w_ids)]
        r_ranks = ranks[:, len(w_ids) :] if r_coords is not None else None

        hist_len = len(hist_ids)
        t_pl_pack_hist = mx.array(pack_plucker_map(t_pl[:, :hist_len], ph, pw, 8), dtype=dtype) if hist_len else None
        t_pl_pack_cur = mx.array(pack_plucker_map(t_pl[:, hist_len:], ph, pw, 8), dtype=dtype)

        # Build i2v_condition: [known_mask (4ch), img_cond (16ch)]
        # known_mask=1 for all refs and global frame 0
        cond_list = []
        mask_list = []
        for fid in w_ids:
            if fid == 0:
                cond_list.append(first_lat)
                mask_list.append(mx.ones((1, 1, lh, lw, 4), dtype=dtype))
            else:
                cond_list.append(blank_lat)
                mask_list.append(mx.zeros((1, 1, lh, lw, 4), dtype=dtype))
        w_cond_img = mx.concatenate(cond_list, axis=1)
        w_cond_mask = mx.concatenate(mask_list, axis=1)
        w_i2v = mx.concatenate([w_cond_mask, w_cond_img], axis=-1)

        # Build rendering guidance tensors for window
        if camera_only:
            w_rgb_lat = mx.broadcast_to(black_lat, (1, len(w_ids), lh, lw, 16))
            w_depth_lat = w_rgb_lat
            w_op = mx.zeros((1, len(w_ids), h, w, 1), dtype=dtype)
            w_msk = mx.zeros((1, len(w_ids), h, w, 1), dtype=dtype)
        else:
            w_rgb_lat = mx.concatenate([frame_rgb_lat[i] for i in w_ids], axis=1)
            w_depth_lat = window_depth_lats[ci]
            w_op = mx.array(np.stack([frame_alpha_raw[i] for i in w_ids], axis=0)[None], dtype=dtype)
            w_msk = mx.array(np.stack([frame_mask_raw[i] for i in w_ids], axis=0)[None], dtype=dtype)

        # Build RankRoPE cos/sin & run either KV-cached fast path (64-128GB+) or low-RAM single-layer path (24-36GB)
        cache.clear_window()
        hist_lat = mx.concatenate([outputs_lat[hc] for hc in hist_chunks], axis=1) if hist_len > 0 else None
        if ref_lat is not None and ref_count > 0:
            ref_i2v = mx.concatenate([mx.ones((1, ref_count, lh, lw, 4), dtype=dtype), ref_lat], axis=-1)
        else:
            ref_i2v = None

        cur_lat = mx.array(rng.standard_normal((1, cur_count, lh, lw, 16), dtype=np.float32), dtype=dtype)
        cur_t_ranks = t_ranks[:, hist_len:]
        cur_dit_cos, cur_dit_sin = model.dit_rope.build_cos_sin(cur_t_ranks, ph, pw, dtype=mx.float32)
        cur_ctrl_cos, cur_ctrl_sin = model.ctrl_rope.build_cos_sin(cur_t_ranks, ph, pw, dtype=mx.float32)
        cur_i2v = w_i2v[:, hist_len:]
        cur_rgb_lat = w_rgb_lat[:, hist_len:]
        cur_depth_lat = w_depth_lat[:, hist_len:]
        cur_op = w_op[:, hist_len:]
        cur_msk = w_msk[:, hist_len:]

        if kv_cache:
            if hist_len > 0:
                pre_t_ranks = t_ranks[:, :hist_len]
                if ref_i2v is not None and r_ranks is not None:
                    pre_dit_ranks = np.concatenate([r_ranks, pre_t_ranks], axis=1)
                    pre_i2v = mx.concatenate([ref_i2v, w_i2v[:, :hist_len]], axis=1)
                    pre_dit_cam = mx.concatenate([ref_plucker_pack, t_pl_pack_hist], axis=1)
                else:
                    pre_dit_ranks = pre_t_ranks
                    pre_i2v = w_i2v[:, :hist_len]
                    pre_dit_cam = t_pl_pack_hist
                pre_dit_cos, pre_dit_sin = model.dit_rope.build_cos_sin(pre_dit_ranks, ph, pw, dtype=mx.float32)
                pre_ctrl_cos, pre_ctrl_sin = model.ctrl_rope.build_cos_sin(pre_t_ranks, ph, pw, dtype=mx.float32)
                model.prefill_context(
                    ref_lat, hist_lat, pre_i2v, text_ctx, clip_feat,
                    pre_dit_cam, t_pl_pack_hist, pre_dit_cos, pre_dit_sin, pre_ctrl_cos, pre_ctrl_sin,
                    w_rgb_lat[:, :hist_len], w_depth_lat[:, :hist_len], w_op[:, :hist_len], w_msk[:, :hist_len],
                    cache,
                )
            elif ref_i2v is not None and r_ranks is not None:
                ref_cos, ref_sin = model.dit_rope.build_cos_sin(r_ranks, ph, pw, dtype=mx.float32)
                model.prefill_references_only(
                    ref_lat, ref_i2v, text_ctx, clip_feat, ref_plucker_pack, ref_cos, ref_sin, cache
                )

            for step in range(cfg.pdd.eval_nfe):
                ts0 = time.perf_counter()
                vel = model.denoise_step(
                    cur_lat, cur_i2v, float(timesteps[step]), mixes[step],
                    text_ctx, clip_feat, t_pl_pack_cur,
                    cur_dit_cos, cur_dit_sin, cur_ctrl_cos, cur_ctrl_sin,
                    cur_rgb_lat, cur_depth_lat, cur_op, cur_msk,
                    cache,
                )
                sigma = float(sigmas[step])
                sigma_next = 0.0 if (step + 1 >= len(sigmas)) else float(sigmas[step + 1])
                cur_lat = (cur_lat.astype(mx.float32) + vel.astype(mx.float32) * (sigma_next - sigma)).astype(dtype)
                mx.eval(cur_lat)
                print(
                    f"  [step {step + 1}/{cfg.pdd.eval_nfe}] {time.perf_counter() - ts0:.2f}s peak={mx.get_peak_memory() / (1024**3):.2f} GiB",
                    flush=True,
                )
        else:
            full_i2v = w_i2v if ref_i2v is None else mx.concatenate([ref_i2v, w_i2v], axis=1)
            full_dit_ranks = t_ranks if r_ranks is None else np.concatenate([r_ranks, t_ranks], axis=1)
            full_dit_cos, full_dit_sin = model.dit_rope.build_cos_sin(full_dit_ranks, ph, pw, dtype=mx.float32)
            full_ctrl_cos, full_ctrl_sin = model.ctrl_rope.build_cos_sin(t_ranks, ph, pw, dtype=mx.float32)
            t_pl_full = t_pl_pack_cur if t_pl_pack_hist is None else mx.concatenate([t_pl_pack_hist, t_pl_pack_cur], axis=1)
            dit_cam_full = t_pl_full if ref_plucker_pack is None else mx.concatenate([ref_plucker_pack, t_pl_full], axis=1)
            for step in range(cfg.pdd.eval_nfe):
                ts0 = time.perf_counter()
                vel = model.denoise_step_uncached(
                    ref_lat, hist_lat, cur_lat, full_i2v, float(timesteps[step]), mixes[step],
                    text_ctx, clip_feat, dit_cam_full, t_pl_full,
                    full_dit_cos, full_dit_sin, full_ctrl_cos, full_ctrl_sin,
                    w_rgb_lat, w_depth_lat, w_op, w_msk,
                    cache,
                )
                sigma = float(sigmas[step])
                sigma_next = 0.0 if (step + 1 >= len(sigmas)) else float(sigmas[step + 1])
                cur_lat = (cur_lat.astype(mx.float32) + vel.astype(mx.float32) * (sigma_next - sigma)).astype(dtype)
                mx.eval(cur_lat)
                print(
                    f"  [step {step + 1}/{cfg.pdd.eval_nfe} nokv] {time.perf_counter() - ts0:.2f}s peak={mx.get_peak_memory() / (1024**3):.2f} GiB",
                    flush=True,
                )

        outputs_lat[ci] = cur_lat
        all_decoded_latents.append(cur_lat)
        # Keep only sink + tail chunks in KV/history memory
        keep_keys = set(ar_cfg.history_chunks(ci + 1))
        outputs_lat = {k: outputs_lat[k] for k in outputs_lat if k in keep_keys}
        if ci in window_depth_lats:
            del window_depth_lats[ci]
        dt_chunk = time.perf_counter() - tc0
        chunk_times.append(round(dt_chunk, 3))
        print(f"[worldverse-mlx] chunk {ci + 1}/{len(chunk_bounds)} ({cs}..{ce - 1}): {dt_chunk:.2f}s", flush=True)

    timings["dit_denoise_total_s"] = round(time.perf_counter() - t_denoise0, 3)
    timings["chunk_times_s"] = chunk_times
    peaks["dit_denoise_peak_gib"] = round(mx.get_peak_memory() / (1024**3), 3)

    # Offload 17.28B DiT before VAE decoding!
    cache.clear_all()
    del model, cache, outputs_lat, text_ctx, clip_feat
    mx.clear_cache()

    # Stage 5: Decode latents using LightVAE Lite (71 MB) or original Wan2.1 VAE decoder
    t0 = time.perf_counter()
    full_lat = mx.concatenate(all_decoded_latents, axis=1)
    mx.eval(full_lat)
    del all_decoded_latents
    lv_path = Path(lightvae_path) if lightvae_path else (mdir / "lightvae-lite-wan21-decoder.safetensors")
    if use_lightvae and lv_path.is_file():
        decoder = load_lightvae_lite_mlx(str(lv_path), dtype=dtype)
        decoder_name = "lightvae_lite_v1"
        vid_parts = []
        for s in range(0, full_lat.shape[1], 8):
            dec = decoder.decode_framewise(full_lat[:, s : s + 8])
            rgb_u8 = np.clip((np.asarray(dec[0].astype(mx.float32)) + 1.0) * 127.5, 0, 255).astype(np.uint8)
            vid_parts.append(rgb_u8)
            if on_chunk is not None:
                rend = np.stack([frame_rgb_vis.get(s + k, np.zeros((h, w, 3), dtype=np.uint8)) for k in range(len(rgb_u8))])
                on_chunk(s, rgb_u8, rend)
        del decoder
    else:
        vae = load_wan21_vae_mlx(vae_path, dtype=dtype)
        decoder_name = "wan21_vae_full"
        vid_parts = []
        for s in range(0, full_lat.shape[1], 8):
            dec = vae.decode_framewise(full_lat[:, s : s + 8])
            rgb_u8 = np.clip((np.asarray(dec[0].astype(mx.float32)) + 1.0) * 127.5, 0, 255).astype(np.uint8)
            vid_parts.append(rgb_u8)
            if on_chunk is not None:
                rend = np.stack([frame_rgb_vis.get(s + k, np.zeros((h, w, 3), dtype=np.uint8)) for k in range(len(rgb_u8))])
                on_chunk(s, rgb_u8, rend)
        del vae
    mx.clear_cache()
    timings["vae_decode_s"] = round(time.perf_counter() - t0, 3)
    timings["total_s"] = round(time.perf_counter() - t_total0, 3)
    peaks["overall_peak_gib"] = round(mx.get_peak_memory() / (1024**3), 3)

    return {
        "decoder": decoder_name,
        "frames": int(f_total),
        "resolution": [w, h],
        "weights": weights_name,
        "quant_meta": quant_meta_name,
        "timings": timings,
        "peaks_gib": peaks,
    }
