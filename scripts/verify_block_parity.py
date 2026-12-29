"""Real-weight numerical parity check on WorldVerse-AR block 0 (PyTorch FP32 vs MLX BF16 / Q8 / Q4)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors import safe_open
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "upstream_ref"))

from worldverse.models.wan_dit import DiTBlock as TorchDiTBlock
from worldverse.models.camera_plucker import configure_plucker_conditioning
from worldverse_mlx.config import WorldVerseARConfig
from worldverse_mlx.dit import DiTBlock as MLXDiTBlock, should_quantize_linear
from worldverse_mlx.camera import RankRoPE, rank_camera_coordinates


def _cos_psnr(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    cos = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
    mse = float(np.mean((af - bf) ** 2))
    peak = max(float(np.abs(af).max()), 1e-6)
    psnr = 99.0 if mse < 1e-12 else float(10.0 * np.log10((peak * peak) / mse))
    return cos, psnr


def _load_torch_block0(mdir: Path) -> TorchDiTBlock:
    index = json.loads((mdir / "diffusion_pytorch_model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = index["weight_map"]
    prefix = "dit.blocks.0."
    sd = {}
    shards_needed = sorted(set(v for k, v in wm.items() if k.startswith(prefix)))
    for sh in shards_needed:
        with safe_open(str(mdir / sh), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k.startswith(prefix):
                    sd[k[len(prefix) :]] = sf.get_tensor(k).float()
    blk = TorchDiTBlock(has_image_input=True, dim=5120, num_heads=40, ffn_dim=13824, eps=1e-6)
    blk.camera_qk_proj = torch.nn.Linear(1536, 5120, bias=False)
    blk.load_state_dict(sd, strict=True)
    return blk.eval()


def _load_mlx_block0(mdir: Path, weights_name: str, quant_meta_name: str | None) -> MLXDiTBlock:
    cfg = WorldVerseARConfig.from_json(mdir / "config.json")
    blk = MLXDiTBlock(True, 5120, 40, 13824, camera_token_dim=1536, eps=1e-6)
    if quant_meta_name:
        qm = json.loads((mdir / quant_meta_name).read_text(encoding="utf-8"))
        nn.quantize(
            blk,
            group_size=int(qm.get("group_size", 64)),
            bits=int(qm["bits"]),
            class_predicate=lambda path, mod: should_quantize_linear("blocks.0." + path, mod),
        )
    prefix = "blocks.0."
    all_w = mx.load(str(mdir / weights_name))
    sub = {k[len(prefix) :]: v for k, v in all_w.items() if k.startswith(prefix)}
    blk.load_weights(list(sub.items()), strict=True)
    mx.eval(blk.parameters())
    del all_w, sub
    mx.clear_cache()
    return blk


def _load_mlx_block0_bf16_from_raw(mdir: Path) -> MLXDiTBlock:
    index = json.loads((mdir / "diffusion_pytorch_model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = index["weight_map"]
    prefix = "dit.blocks.0."
    shards_needed = sorted(set(v for k, v in wm.items() if k.startswith(prefix)))
    sub = {}
    for sh in shards_needed:
        with safe_open(str(mdir / sh), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k.startswith(prefix):
                    mk = k[len(prefix) :].replace("ffn.0.", "ffn.fc1.").replace("ffn.2.", "ffn.fc2.")
                    sub[mk] = mx.array(sf.get_tensor(k).float().numpy(), dtype=mx.bfloat16)
    blk = MLXDiTBlock(True, 5120, 40, 13824, camera_token_dim=1536, eps=1e-6)
    blk.load_weights(list(sub.items()), strict=True)
    mx.eval(blk.parameters())
    return blk


def main() -> None:
    mdir = Path("/Volumes/1T ssd/models/worldverse-ar-mlx")
    rng = np.random.default_rng(0)
    f, h, w = 2, 4, 4
    s = f * h * w
    x_np = rng.standard_normal((1, s, 5120)).astype(np.float32) * 0.1
    ctx_np = rng.standard_normal((1, 257 + 32, 5120)).astype(np.float32) * 0.1
    tmod_np = rng.standard_normal((1, 1, 6, 5120)).astype(np.float32) * 0.05
    cam_np = rng.standard_normal((1, s, 1536)).astype(np.float32) * 0.1

    ranks = np.zeros((1, f, 6), dtype=np.int64)
    ranks[0, 1] = [1, 0, 1, 0, 1, 0]
    rope = RankRoPE((4, 2, 4, 4, 4, 4), 128)
    cos_mx, sin_mx = rope.build_cos_sin(ranks, h, w, dtype=mx.float32)
    freqs_np = np.asarray(cos_mx)[0] + 1j * np.asarray(sin_mx)[0]  # [S, 1, 64]
    freqs_t = torch.from_numpy(freqs_np.astype(np.complex64))

    print("[parity] Computing PyTorch FP32 reference for dit.blocks.0 ...")
    t_blk = _load_torch_block0(mdir)
    with torch.no_grad():
        t_out = t_blk(
            torch.from_numpy(x_np),
            torch.from_numpy(ctx_np),
            torch.from_numpy(tmod_np[:, 0]),
            freqs_t,
            camera_tokens=torch.from_numpy(cam_np),
        ).numpy()
    del t_blk

    results = {}
    # Direct BF16 parity from raw FP32 shard (zero extra disk copy!)
    m_bf16 = _load_mlx_block0_bf16_from_raw(mdir)
    tmod_2 = mx.concatenate([mx.zeros((1, 1, 6, 5120), dtype=mx.bfloat16), mx.array(tmod_np, dtype=mx.bfloat16)], axis=1)
    m_out = m_bf16(
        mx.array(x_np, dtype=mx.bfloat16),
        mx.array(ctx_np, dtype=mx.bfloat16),
        tmod_2, cos_mx, sin_mx, ((0, s, 1),),
        camera_tokens=mx.array(cam_np, dtype=mx.bfloat16),
    )
    mx.eval(m_out)
    cos, psnr = _cos_psnr(t_out, np.asarray(m_out.astype(mx.float32)))
    results["bf16"] = {"cosine": round(cos, 6), "psnr_db": round(psnr, 2)}
    print(f"  dit.blocks.0 [bf16]: cosine={cos:.6f}, psnr={psnr:.2f} dB")
    del m_bf16
    mx.clear_cache()

    for label, wname, qname in [
        ("q8", "worldverse_ar_q8.safetensors", "quant_meta_q8.json"),
        ("q4", "worldverse_ar_q4.safetensors", "quant_meta_q4.json"),
    ]:
        if not (mdir / wname).is_file():
            continue
        m_blk = _load_mlx_block0(mdir, wname, qname)
        tmod_2 = mx.concatenate([mx.zeros((1, 1, 6, 5120), dtype=mx.bfloat16), mx.array(tmod_np, dtype=mx.bfloat16)], axis=1)
        m_out = m_blk(
            mx.array(x_np, dtype=mx.bfloat16),
            mx.array(ctx_np, dtype=mx.bfloat16),
            tmod_2,
            cos_mx,
            sin_mx,
            ((0, s, 1),),
            camera_tokens=mx.array(cam_np, dtype=mx.bfloat16),
        )
        mx.eval(m_out)
        m_np = np.asarray(m_out.astype(mx.float32))
        cos, psnr = _cos_psnr(t_out, m_np)
        results[label] = {"cosine": round(cos, 6), "psnr_db": round(psnr, 2)}
        print(f"  dit.blocks.0 [{label}]: cosine={cos:.6f}, psnr={psnr:.2f} dB")
        del m_blk
        mx.clear_cache()

    out_path = ROOT / "outputs" / "block0_parity.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
