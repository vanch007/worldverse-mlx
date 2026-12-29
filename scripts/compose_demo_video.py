"""Compose a crisp 1920x1080 Full HD H.264 (yuv420p, CRF 17, AAC 48kHz) demo video for WorldVerse-AR MLX.

0-2s mute-scroll strong contrast:
- Top bar: `8x H20 Cluster Target (CUDA)  vs  4-Step Pure MLX on Single Mac`
- Left column (600px): Static anchor reference image + live 3D camera trajectory loop (sync'd frustum)
- Right column (1260px): Instant 4-step first-person world flight + optional raw 3DGS guidance PiP
- Zero dead loading/denoising/VAE frames.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
BG = (11, 13, 18)
PANEL = (19, 23, 31)
BORDER = (44, 52, 68)
CYAN = (56, 189, 248)
AMBER = (251, 191, 36)
GREEN = (52, 211, 153)
WHITE = (242, 245, 250)
MUTED = (148, 163, 184)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSDisplay.ttf",
    ]
    for p in candidates:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _read_video_frames(mp4_path: Path) -> tuple[list[np.ndarray], float]:
    probe = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate",
            "-of", "json", str(mp4_path),
        ],
        text=True,
    )
    info = json.loads(probe)["streams"][0]
    vw, vh = int(info["width"]), int(info["height"])
    num, den = map(int, info["r_frame_rate"].split("/"))
    fps = num / max(den, 1)
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(mp4_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, vh, vw, 3)
    return [arr[i] for i in range(len(arr))], fps


def _project_traj(poses: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Top-down X-Z trajectory in anchor frame normalized to fit canvas nicely."""
    p0_inv = np.linalg.inv(poses[0].astype(np.float64))
    rel = np.einsum("ij,fjk->fik", p0_inv, poses.astype(np.float64))
    pts = rel[:, :3, 3]
    dirs = rel[:, :3, 2]
    xz = pts[:, [0, 2]]
    mn, mxv = xz.min(axis=0), xz.max(axis=0)
    span = np.maximum(mxv - mn, 1e-4)
    pw, ph = size
    pad_x, pad_top, pad_bot = 60, 78, 48
    scale = min((pw - 2 * pad_x) / span[0], (ph - pad_top - pad_bot) / span[1])
    center = 0.5 * (mn + mxv)
    xy = np.empty_like(xz)
    xy[:, 0] = (xz[:, 0] - center[0]) * scale + pw * 0.5
    xy[:, 1] = -(xz[:, 1] - center[1]) * scale + pad_top + 0.5 * (ph - pad_top - pad_bot)
    d2 = np.stack([dirs[:, 0], -dirs[:, 2]], axis=1)
    d2 = d2 / np.maximum(np.linalg.norm(d2, axis=1, keepdims=True), 1e-6)
    return xy, d2


def _draw_traj(panel_w: int, panel_h: int, xy: np.ndarray, d2: np.ndarray, idx: int, fonts: dict) -> Image.Image:
    im = Image.new("RGB", (panel_w, panel_h), PANEL)
    dr = ImageDraw.Draw(im)
    # Subtle grid
    for gx in range(40, panel_w, 60):
        dr.line([(gx, 36), (gx, panel_h - 18)], fill=(29, 35, 48), width=1)
    for gy in range(48, panel_h, 60):
        dr.line([(20, gy), (panel_w - 20, gy)], fill=(29, 35, 48), width=1)
    dr.text((20, 12), "3D CAMERA TRAJECTORY (TOP-DOWN)", font=fonts["micro"], fill=MUTED)
    # Full planned loop path
    full_pts = [(float(p[0]), float(p[1])) for p in xy]
    if len(full_pts) >= 2:
        dr.line(full_pts, fill=(65, 78, 102), width=3)
    # Traveled path
    trav_pts = full_pts[: idx + 1]
    if len(trav_pts) >= 2:
        dr.line(trav_pts, fill=CYAN, width=5)
    # Start/anchor marker
    sx, sy = full_pts[0]
    dr.ellipse([sx - 8, sy - 8, sx + 8, sy + 8], fill=AMBER, outline=WHITE, width=2)
    dr.text((sx + 12, sy - 10), "START", font=fonts["tiny"], fill=AMBER)
    # Current frustum triangle
    cx, cy = full_pts[idx]
    vx, vy = float(d2[idx, 0]), float(d2[idx, 1])
    nx, ny = -vy, vx
    tip = (cx, cy)
    p1 = (cx + vx * 34 + nx * 16, cy + vy * 34 + ny * 16)
    p2 = (cx + vx * 34 - nx * 16, cy + vy * 34 - ny * 16)
    dr.polygon([tip, p1, p2], fill=(14, 116, 144), outline=CYAN)
    dr.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=GREEN, outline=WHITE, width=2)
    return im


def compose_demo(
    pred_mp4: Path,
    ref_img_path: Path,
    cameras_npz: Path,
    out_mp4: Path,
    *,
    guidance_mp4: Path | None = None,
    run_info_json: Path | None = None,
    headline: str = "8x H20 Cluster Target (CUDA)  vs  4-Step Pure MLX on Single Mac",
    subline: str = "WorldVerse-AR · Tencent Hunyuan + CASIA · M3 Max 128GB",
    out_fps: int = 16,
    hold_loop_repeats: int = 1,
    max_frames: int | None = None,
) -> None:
    pred_frames, src_fps = _read_video_frames(pred_mp4)
    guid_frames = _read_video_frames(guidance_mp4)[0] if guidance_mp4 and guidance_mp4.is_file() else None
    if max_frames:
        pred_frames = pred_frames[:max_frames]
        if guid_frames:
            guid_frames = guid_frames[:max_frames]
    n_f = len(pred_frames)
    with np.load(cameras_npz, allow_pickle=False) as cams:
        poses = cams["target_poses"][:n_f]

    ref_im = Image.open(ref_img_path).convert("RGB")
    ref_w, ref_h = 560, 315
    ref_im = ref_im.resize((ref_w, ref_h), Image.Resampling.LANCZOS)

    traj_w, traj_h = 560, 390
    xy, d2 = _project_traj(poses, (traj_w, traj_h))

    stats_line = "4-step streaming · Pure MLX SDPA + Metal 3DGS"
    if run_info_json and run_info_json.is_file():
        ri = json.loads(run_info_json.read_text(encoding="utf-8"))
        prec = ri.get("precision", "q4").upper()
        peak = ri.get("peaks_gib", {}).get("dit_denoise_peak_gib", "?")
        tot = ri.get("timings", {}).get("dit_denoise_total_s", "?")
        nf = ri.get("frames", "?")
        stats_line = f"{prec} · {nf}f Chunk 1 · DiT {tot}s · {peak} GiB"

    fonts = {
        "hero": _font(36, bold=True),
        "sub": _font(21, bold=False),
        "label": _font(20, bold=True),
        "micro": _font(16, bold=True),
        "tiny": _font(15, bold=True),
        "mono": _font(21, bold=True),
    }

    # Build base frame header & static regions
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(out_fps), "-i", "-",
        "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
        "-shortest",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
        "-c:a", "aac", "-ar", "48000", "-b:a", "128k",
        "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    right_x, right_y, right_w, right_h = 628, 128, 1252, 704
    total_seq = list(range(n_f)) * max(1, hold_loop_repeats)
    # Emit each frame twice if src_fps <= 8 so playback stays smooth & readable at 16fps
    dup = 2 if (out_fps >= 2 * src_fps and n_f < 120) else 1

    for idx in total_seq:
        canvas = Image.new("RGB", (W, H), BG)
        dr = ImageDraw.Draw(canvas)

        # Top high-contrast banner (0-2s instant mute comprehension)
        dr.rectangle([0, 0, W, 102], fill=(16, 20, 29))
        dr.line([(0, 102), (W, 102)], fill=CYAN, width=3)
        tw = dr.textbbox((0, 0), headline, font=fonts["hero"])[2]
        dr.text(((W - tw) // 2, 18), headline, font=fonts["hero"], fill=WHITE)
        sw = dr.textbbox((0, 0), subline, font=fonts["sub"])[2]
        dr.text(((W - sw) // 2, 66), subline, font=fonts["sub"], fill=CYAN)

        # Left column: Anchor reference image + 3D trajectory plot + compact stat card
        dr.rounded_rectangle([34, 126, 34 + ref_w + 8, 126 + ref_h + 44], radius=12, fill=PANEL, outline=BORDER, width=2)
        dr.text((50, 136), "STATIC REFERENCE VIEW (INPUT #0)", font=fonts["micro"], fill=MUTED)
        canvas.paste(ref_im, (38, 166))

        traj_im = _draw_traj(traj_w, traj_h, xy, d2, idx, fonts)
        dr.rounded_rectangle([34, 504, 34 + traj_w + 8, 504 + traj_h + 8], radius=12, fill=PANEL, outline=BORDER, width=2)
        canvas.paste(traj_im, (38, 508))

        # Left bottom compact metric pill
        dr.rounded_rectangle([34, 922, 602, 1032], radius=12, fill=PANEL, outline=BORDER, width=2)
        dr.text((54, 938), "APPLE SILICON PURE MLX ENGINE", font=fonts["micro"], fill=GREEN)
        dr.text((54, 968), stats_line, font=fonts["mono"], fill=WHITE)
        dr.text((54, 1000), "Zero CUDA · Zero PyTorch · Zero SageAttention", font=fonts["tiny"], fill=MUTED)

        # Right hero panel: WorldVerse-AR 4-step FPV flight
        dr.rounded_rectangle([right_x - 4, right_y - 4, right_x + right_w + 4, right_y + right_h + 4], radius=12, fill=PANEL, outline=CYAN, width=2)
        gen_im = Image.fromarray(pred_frames[idx]).resize((right_w, right_h), Image.Resampling.LANCZOS)
        canvas.paste(gen_im, (right_x, right_y))

        # Sleek floating badges inside right hero frame
        dr.rounded_rectangle([right_x + 18, right_y + 18, right_x + 540, right_y + 56], radius=8, fill=(11, 13, 18))
        dr.text((right_x + 32, right_y + 26), f"WORLDVERSE-AR CHUNK 1 (832x480) · FRAME {idx + 1:02d}/{n_f:02d}", font=fonts["tiny"], fill=CYAN)

        # Optional 3DGS guidance PiP bottom-right inside right footer bar
        dr.rounded_rectangle([right_x - 4, 856, right_x + right_w + 4, 1032], radius=12, fill=PANEL, outline=BORDER, width=2)
        if guid_frames is not None:
            gw, gh = 266, 150
            gf = guid_frames[idx]
            # Crop left half if a side-by-side rendering_vs_generation.mp4 was passed
            if gf.shape[1] > int(gf.shape[0] * 2.5):
                gf = gf[:, : gf.shape[1] // 2]
            g_im = Image.fromarray(gf).resize((gw, gh), Image.Resampling.LANCZOS)
            dr.rectangle([right_x + 14, 868, right_x + 14 + gw + 4, 868 + gh + 4], outline=AMBER, width=2)
            canvas.paste(g_im, (right_x + 16, 870))
            dr.text((right_x + 306, 878), "METAL 3DGS (7.33M SPLATS, 62.5 FPS)  →  4-STEP MLX Q8", font=fonts["label"], fill=AMBER)
            dr.text((right_x + 306, 916), "80f @ 832x480: 8x H20 35.3s | 1x H20 231.4s | M3 Max ~2.05h (est. Ch1-5)", font=fonts["sub"], fill=WHITE)
            dr.text((right_x + 306, 954), "Low-RAM Q4 nokv peak: 15.46 GiB | Full 23-prefix Q4 kv: 48.47 GiB", font=fonts["sub"], fill=MUTED)
            dr.text((right_x + 306, 990), "Apache-2.0 · Apple Silicon Only · Honest Local Reality · @vanchYe", font=fonts["micro"], fill=GREEN)
        else:
            dr.text((right_x + 28, 882), "4-STEP WORLDVERSE-AR TRAVERSAL · PURE APPLE SILICON MLX", font=fonts["label"], fill=AMBER)
            dr.text((right_x + 28, 922), "80f @ 832x480: 8x H20 35.3s | 1x H20 231.4s | M3 Max ~2.05h (est. Ch1-5)", font=fonts["sub"], fill=WHITE)
            dr.text((right_x + 28, 962), "Low-RAM Q4 nokv peak: 15.46 GiB | Full 23-prefix Q4 kv: 48.47 GiB", font=fonts["sub"], fill=MUTED)
            dr.text((right_x + 28, 998), "Apache-2.0 · Apple Silicon Only · @vanchYe", font=fonts["micro"], fill=GREEN)

        buf = np.asarray(canvas, dtype=np.uint8).tobytes()
        for _ in range(dup):
            proc.stdin.write(buf)

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with rc={rc}")
    print(f"[demo] Wrote 1080p Full HD video: {out_mp4}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--cameras", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--guidance", type=Path, default=None)
    ap.add_argument("--run-info", type=Path, default=None)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    compose_demo(
        args.pred, args.ref, args.cameras, args.out,
        guidance_mp4=args.guidance, run_info_json=args.run_info,
        out_fps=args.fps, hold_loop_repeats=args.repeats, max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
