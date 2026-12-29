"""Verify WorldVerse-AR auxiliary components: Wan2.1 VAE, LightVAE Lite v1, OpenCLIP ViT-H/14, and SPZ reader."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np
from PIL import Image
from safetensors import safe_open
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "upstream_ref"))

from worldverse_mlx.clip_encoder import OpenCLIPViTH14MLX
from worldverse_mlx.lightvae import load_lightvae_lite_mlx
from worldverse_mlx.spz_io import load_gaussians
from worldverse_mlx.gs_renderer_mlx import MLXGaussians, render_gaussians_rgbed
from worldverse_mlx.vae import Wan21VideoVAE


def _cos_psnr(a: np.ndarray, b: np.ndarray, peak: float = 1.0) -> tuple[float, float]:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    cos = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
    mse = float(np.mean((af - bf) ** 2))
    psnr = 99.0 if mse < 1e-12 else float(10.0 * np.log10((peak * peak) / mse))
    return cos, psnr


def check_vae_match(wv_vae_pth: Path, vanast_vae_st: Path) -> None:
    print("[check] Comparing WorldVerse-AR Wan2.1_VAE.pth vs vanast-mlx wan21_vae_bf16.safetensors...")
    pt = torch.load(str(wv_vae_pth), map_location="cpu", weights_only=True)
    # Check 3 representative weights across encoder/decoder
    samples = {}
    with safe_open(str(vanast_vae_st), framework="pt", device="cpu") as sf:
        st_keys = set(sf.keys())
        for k_pt, k_st in [
            ("conv1.weight", "conv1.conv.weight"),
            ("conv2.weight", "conv2.conv.weight"),
            ("encoder.conv1.weight", "encoder.conv1.conv.weight"),
            ("decoder.conv1.weight", "decoder.conv1.conv.weight"),
        ]:
            if k_pt in pt and k_st in st_keys:
                a = pt[k_pt].float().numpy()
                b = sf.get_tensor(k_st).float().numpy()
                # MLX Conv3d weight is [O, kT, kH, kW, I] vs PyTorch [O, I, kT, kH, kW]
                if a.ndim == 5:
                    a = np.transpose(a, (0, 2, 3, 4, 1))
                cos, psnr = _cos_psnr(a, b, peak=max(float(np.abs(a).max()), 1e-6))
                samples[k_pt] = {"cosine": round(cos, 6), "psnr_db": round(psnr, 2), "shape": list(a.shape)}
            else:
                samples[k_pt] = {"missing_pt": k_pt not in pt, "missing_st": k_st not in st_keys}
    print("  VAE match:", json.dumps(samples, indent=2))


def check_lightvae_parity(ckpt_path: Path, lightvae_src_dir: Path | None = None) -> None:
    print("[check] Loading LightVAE Lite v1 checkpoint header...")
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
        meta = sf.metadata() or {}
        print(f"  num keys: {len(keys)}, meta_keys: {list(meta.keys())}")
        print("  sample keys:", keys[:12])
    dec = load_lightvae_lite_mlx(str(ckpt_path), dtype=mx.bfloat16)
    z = mx.zeros((1, 1, 16, 16, 16), dtype=mx.bfloat16)
    out = dec.decode_framewise(z)
    mx.eval(out)
    print(f"  LightVAE MLX forward OK: out.shape={out.shape}, min={float(out.min()):.4f}, max={float(out.max()):.4f}")


def check_clip_parity(raw_clip_st: Path, mlx_clip_st: Path) -> None:
    from worldverse.models.wan_image_encoder import WanImageEncoder

    print("[check] OpenCLIP ViT-H/14 parity (PyTorch FP32 vs MLX BF16)...")
    pt_enc = WanImageEncoder().eval()
    sd = {}
    with safe_open(str(raw_clip_st), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            sd[k] = sf.get_tensor(k).float()
    pt_enc.model.load_state_dict(sd, strict=True)

    mx_enc = OpenCLIPViTH14MLX()
    mw = mx.load(str(mlx_clip_st))
    mx_enc.load_weights(list(mw.items()), strict=True)
    mx_enc.set_dtype(mx.bfloat16)
    mx.eval(mx_enc.parameters())

    img = np.random.default_rng(123).integers(0, 255, size=(480, 832, 3), dtype=np.uint8)
    mx_out = np.asarray(mx_enc.encode_image_hwc_uint8(img, dtype=mx.bfloat16).astype(mx.float32))
    pil = Image.fromarray(img).resize((224, 224), Image.Resampling.BICUBIC)
    t_in = torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).permute(2, 0, 1)[None] * 2.0 - 1.0
    with torch.no_grad():
        pt_out = pt_enc.encode_image([t_in]).numpy()
    cos, psnr = _cos_psnr(pt_out, mx_out, peak=max(float(np.abs(pt_out).max()), 1e-6))
    print(f"  CLIP ViT-H/14: cosine={cos:.6f}, psnr={psnr:.2f} dB")


def check_spz_render(example_dir: Path, out_png: Path) -> None:
    from worldverse_mlx.ar_rollout import load_scene_package

    print(f"[check] Rendering frame 0 of {example_dir.name} via pure Metal 3DGS...")
    scene = load_scene_package(example_dir, width=832, height=480, max_frames=4)
    assert scene.spz_path is not None
    data = load_gaussians(scene.spz_path)
    print(f"  SPZ loaded: {data.count:,} splats, sh_degree={data.sh_degree}")
    gs = MLXGaussians.from_data(data)
    rgb, depth, alpha = render_gaussians_rgbed(gs, scene.target_poses[:1], scene.target_intrs[:1], 480, 832)
    ref = scene.first_frame.astype(np.float32) / 255.0
    cos, psnr = _cos_psnr(ref, rgb[0], peak=1.0)
    print(f"  Frame 0 render vs first_frame: cosine={cos:.4f}, psnr={psnr:.2f} dB, mean_alpha={float(alpha.mean()):.3f}, median_depth={float(np.median(depth[alpha>0.5])) if np.any(alpha>0.5) else 0:.3f}")
    sbs = np.concatenate([scene.first_frame, np.clip(rgb[0] * 255.0, 0, 255).astype(np.uint8)], axis=1)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sbs).save(out_png)
    print(f"  Saved sanity check PNG: {out_png}")


if __name__ == "__main__":
    mdir = Path("/Volumes/1T ssd/models/worldverse-ar-mlx")
    check_vae_match(mdir / "Wan2.1_VAE.pth", Path("/Volumes/1T ssd/models/vanast-mlx/wan21_vae_bf16.safetensors"))
    check_lightvae_parity(mdir / "lightvae-lite-wan21-decoder.safetensors")
    if (mdir / "clip_vision_bf16.safetensors").is_file():
        check_clip_parity(mdir / "clip_vision.safetensors", mdir / "clip_vision_bf16.safetensors")
    for ex in ("classroom_one_loop_ar", "car_trajectory"):
        p = ROOT / "examples" / ex
        if p.is_dir():
            check_spz_render(p, ROOT / "outputs" / f"sanity_spz_{ex}.png")
