"""CLI for pure Apple Silicon MLX WorldVerse-AR inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys

import mlx.core as mx
import numpy as np
import yaml

from .ar_rollout import load_scene_package, run_worldverse_ar_mlx


def _write_mp4_ffmpeg(frames_rgb_u8: np.ndarray, out_path: Path, fps: int) -> None:
    f, h, w, _ = frames_rgb_u8.shape
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
        "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    proc.stdin.write(frames_rgb_u8.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Pure MLX WorldVerse-AR 4-step streaming CLI")
    ap.add_argument("--config", type=Path, default=Path("configs/worldverse_ar_mlx.yaml"))
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--precision", choices=("q4", "q8", "bf16"), default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--fps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-lightvae", action="store_true")
    ap.add_argument("--no-kv-cache", action="store_true")
    ap.add_argument("--no-condition-cache", action="store_true")
    ap.add_argument("--save-frames", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config.is_file() else {}
    model_dir = Path(args.model_dir or cfg.get("model_dir", "/Volumes/1T ssd/models/worldverse-ar-mlx"))
    precision = args.precision or cfg.get("precision", "q4")
    width = args.width or int(cfg.get("width", 832))
    height = args.height or int(cfg.get("height", 480))
    fps = args.fps or int(cfg.get("fps", 8))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))
    use_lightvae = False if args.no_lightvae else bool(cfg.get("lightvae_lite", True))
    kv_cache = False if args.no_kv_cache else bool(cfg.get("kv_cache", True))
    cond_cache = False if args.no_condition_cache else bool(cfg.get("condition_cache", True))

    weights_name = f"worldverse_ar_{precision}.safetensors"
    quant_meta_name = None if precision == "bf16" else f"quant_meta_{precision}.json"

    scene = load_scene_package(args.input, width=width, height=height, max_frames=args.max_frames)
    out_dir = args.output.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_chunks: list[np.ndarray] = []
    ren_chunks: list[np.ndarray] = []

    def _collect(start: int, gen_u8: np.ndarray, ren_u8: np.ndarray) -> None:
        del start
        gen_chunks.append(gen_u8)
        ren_chunks.append(ren_u8)

    report = run_worldverse_ar_mlx(
        scene,
        model_dir=model_dir,
        weights_name=weights_name,
        quant_meta_name=quant_meta_name,
        t5_path=cfg.get("t5_path", "/Volumes/1T ssd/models/vanast-mlx/umt5_xxl_bf16.safetensors"),
        tokenizer_path=cfg.get("tokenizer_path", "/Volumes/1T ssd/models/vanast-mlx/umt5_tokenizer.json"),
        vae_path=cfg.get("vae_path", "/Volumes/1T ssd/models/vanast-mlx/wan21_vae_bf16.safetensors"),
        use_lightvae=use_lightvae,
        render_opacity_threshold=float(cfg.get("render_opacity_threshold", 0.5)),
        seed=seed,
        dtype=mx.bfloat16,
        kv_cache=kv_cache,
        condition_cache=cond_cache,
        on_chunk=_collect,
    )
    gen_vid = np.concatenate(gen_chunks, axis=0)
    ren_vid = np.concatenate(ren_chunks, axis=0)
    _write_mp4_ffmpeg(gen_vid, out_dir / "prediction.mp4", fps)
    if scene.conditioning != "camera_only":
        sbs = np.concatenate([ren_vid, gen_vid], axis=2)
        _write_mp4_ffmpeg(sbs, out_dir / "rendering_vs_generation.mp4", fps)
    if args.save_frames:
        from PIL import Image

        img_dir = out_dir / "frames"
        img_dir.mkdir(exist_ok=True)
        for i in range(len(gen_vid)):
            Image.fromarray(gen_vid[i]).save(img_dir / f"{i:04d}.png")

    rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)
    report["host_max_rss_gib"] = round(rss_gib, 3)
    report["precision"] = precision
    report["fps"] = fps
    report["kv_cache"] = kv_cache
    report["condition_cache"] = cond_cache
    (out_dir / "run_info.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
