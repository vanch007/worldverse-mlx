"""Shard-by-shard converter: Yuppie1204/WorldVerse-AR FP32 safetensors -> MLX BF16 / Q8 / Q4.

Processes one shard at a time so peak host RAM stays < 14 GB (never loads all 69 GB at once).
Also converts `clip_vision.safetensors` -> `clip_vision_bf16.safetensors` (MLX Conv2d OHWI layout).
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import re
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors import safe_open
import torch

from .dit import should_quantize_linear


def _map_dit_key(k: str) -> str | None:
    # Skip unused non-PDD baseline head if present
    if k.startswith("dit.head.head."):
        return None
    if k.startswith("dit."):
        sub = k[len("dit.") :]
        sub = sub.replace("patch_embedding.", "patch_embedding.")
        sub = sub.replace("text_embedding.0.", "text_fc1.")
        sub = sub.replace("text_embedding.2.", "text_fc2.")
        sub = sub.replace("time_embedding.0.", "time_fc1.")
        sub = sub.replace("time_embedding.2.", "time_fc2.")
        sub = sub.replace("time_projection.1.", "time_proj.")
        sub = sub.replace("img_emb.proj.0.", "img_emb.norm0.")
        sub = sub.replace("img_emb.proj.1.", "img_emb.fc1.")
        sub = sub.replace("img_emb.proj.3.", "img_emb.fc2.")
        sub = sub.replace("img_emb.proj.4.", "img_emb.norm1.")
        sub = sub.replace(".ffn.0.", ".ffn.fc1.")
        sub = sub.replace(".ffn.2.", ".ffn.fc2.")
        sub = sub.replace("head.pdd_head.weight", "head.pdd_weight")
        sub = sub.replace("head.pdd_head.bias", "head.pdd_bias")
        return sub
    if k.startswith("control_branch."):
        sub = k[len("control_branch.") :]
        sub = sub.replace("scalar_embedding.0.", "scalar_conv.")
        sub = sub.replace("scalar_embedding.1.", "scalar_norm.")
        sub = sub.replace(".ffn.0.", ".ffn.fc1.")
        sub = sub.replace(".ffn.2.", ".ffn.fc2.")
        return "control_branch." + sub
    return None


def _convert_tensor(mlx_key: str, t: torch.Tensor) -> tuple[str, mx.array]:
    arr = t.float().numpy()
    if mlx_key == "head.pdd_weight":
        # [128 * 64, 5120] -> [128, 64, 5120]
        arr = arr.reshape(128, 64, arr.shape[-1])
        return mlx_key, mx.array(arr, dtype=mx.bfloat16)
    if mlx_key == "head.pdd_bias":
        arr = arr.reshape(128, 64)
        return mlx_key, mx.array(arr, dtype=mx.bfloat16)
    if arr.ndim == 5 and ("patch_embedding.weight" in mlx_key or "scalar_conv.weight" in mlx_key):
        # Conv3d with kt=1: [O, I, 1, kH, kW] -> MLX Conv2d [O, kH, kW, I]
        arr = np.transpose(arr[:, :, 0, :, :], (0, 2, 3, 1))
        return mlx_key, mx.array(np.ascontiguousarray(arr), dtype=mx.bfloat16)
    return mlx_key, mx.array(arr, dtype=mx.bfloat16)


def _quantize_linear_weight(w_bf16: mx.array, bits: int, group_size: int = 64) -> tuple[mx.array, mx.array, mx.array]:
    wq, scales, biases = mx.quantize(w_bf16, group_size=group_size, bits=bits)
    mx.eval(wq, scales, biases)
    return wq, scales, biases


def convert_clip_vision(src_path: Path, dst_path: Path) -> None:
    print(f"[convert] CLIP {src_path} -> {dst_path}", flush=True)
    out: dict[str, mx.array] = {}
    with safe_open(str(src_path), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if not k.startswith("visual."):
                continue
            sub = k[len("visual.") :]
            # Skip unused head / post_norm when use_31_block=True? Keep all except head/post_norm mismatch
            if sub in ("head",) or sub.startswith("post_norm."):
                continue
            sub = sub.replace(".mlp.0.", ".fc1.").replace(".mlp.2.", ".fc2.")
            sub = re.sub(r"^transformer\.(\d+)\.", r"transformer.\1.", sub)
            t = sf.get_tensor(k).float().numpy()
            if sub == "patch_embedding.weight":
                # [O, I, kH, kW] -> [O, kH, kW, I]
                t = np.ascontiguousarray(np.transpose(t, (0, 2, 3, 1)))
            out[sub] = mx.array(t, dtype=mx.bfloat16)
    mx.save_safetensors(str(dst_path), out)
    print(f"[convert] Saved CLIP ({len(out)} tensors) to {dst_path}", flush=True)


def convert_worldverse_ar(
    src_dir: Path,
    out_dir: Path,
    precisions: tuple[str, ...] = ("q4", "q8"),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    index = json.loads((src_dir / "diffusion_pytorch_model.safetensors.index.json").read_text(encoding="utf-8"))
    wm: dict[str, str] = index["weight_map"]
    shards = sorted(set(wm.values()))
    print(f"[convert] Found {len(wm)} keys across {len(shards)} shards; targets={precisions}", flush=True)

    # Check clip vision
    clip_src = src_dir / "clip_vision.safetensors"
    clip_dst = out_dir / "clip_vision_bf16.safetensors"
    if clip_src.is_file() and not clip_dst.is_file():
        convert_clip_vision(clip_src, clip_dst)

    stores: dict[str, dict[str, mx.array]] = {p: {} for p in precisions}
    t0 = time.perf_counter()
    for si, shard_name in enumerate(shards):
        sp = src_dir / shard_name
        ts = time.perf_counter()
        print(f"[convert] Shard {si + 1}/{len(shards)}: {shard_name}", flush=True)
        with safe_open(str(sp), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                mk = _map_dit_key(k)
                if mk is None:
                    continue
                t = sf.get_tensor(k)
                mk, arr = _convert_tensor(mk, t)
                del t
                is_weight = mk.endswith(".weight") and arr.ndim == 2
                can_q = (
                    is_weight
                    and arr.shape[-1] % 64 == 0
                    and arr.shape[0] >= 512
                    and not any(s in mk for s in ("camera_qk_proj", "before_proj", "after_proj", "time_fc", "time_proj", "head."))
                    and (("blocks." in mk) or ("control_blocks." in mk) or ("text_fc" in mk))
                )
                for p in precisions:
                    if p == "bf16" or not can_q:
                        stores[p][mk] = arr
                    elif p == "q8":
                        wq, sc, bi = _quantize_linear_weight(arr, bits=8, group_size=64)
                        base = mk[: -len(".weight")]
                        stores[p][f"{base}.weight"] = wq
                        stores[p][f"{base}.scales"] = sc
                        stores[p][f"{base}.biases"] = bi
                    elif p == "q4":
                        wq, sc, bi = _quantize_linear_weight(arr, bits=4, group_size=64)
                        base = mk[: -len(".weight")]
                        stores[p][f"{base}.weight"] = wq
                        stores[p][f"{base}.scales"] = sc
                        stores[p][f"{base}.biases"] = bi
        gc.collect()
        mx.clear_cache()
        print(f"  done in {time.perf_counter() - ts:.1f}s", flush=True)

    for p in precisions:
        dst = out_dir / f"worldverse_ar_{p}.safetensors"
        print(f"[convert] Saving {dst} ({len(stores[p])} tensors)...", flush=True)
        mx.save_safetensors(str(dst), stores[p])
        if p in ("q4", "q8"):
            bits = 4 if p == "q4" else 8
            (out_dir / f"quant_meta_{p}.json").write_text(
                json.dumps({"precision": p, "bits": bits, "group_size": 64}, indent=2) + "\n", encoding="utf-8"
            )
        stores[p].clear()
        gc.collect()
        mx.clear_cache()
    print(f"[convert] All done in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--precisions", type=str, default="q4,q8", help="Comma-separated: q4,q8,bf16")
    args = ap.parse_args()
    precs = tuple(x.strip() for x in args.precisions.split(",") if x.strip())
    convert_worldverse_ar(args.src_dir, args.out_dir, precs)


if __name__ == "__main__":
    main()
