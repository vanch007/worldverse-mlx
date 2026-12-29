"""Isolated-subprocess benchmark runner for WorldVerse-AR MLX on M3 Max 128GB.

Measures:
1. Single 8-frame chunk (4-step) latency & 80-frame (10-chunk) end-to-end wall time
2. Peak MLX Metal RAM (GiB), host RSS (GiB), and live macOS vm_stat swap delta with browser open
3. Comparison vs upstream CUDA 8x H20 (35.3s) and 1x H20 (231.4s)
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def _swap_bytes() -> tuple[int, int]:
    """Return (swapins_bytes, swapouts_bytes) using vm_stat."""
    out = subprocess.check_output(["vm_stat"], text=True)
    ps = 16384
    ins = outs = 0
    for ln in out.splitlines():
        if "page size of" in ln:
            try:
                ps = int(ln.split("page size of")[1].split("bytes")[0].strip())
            except Exception:
                pass
        elif ln.startswith("Swapins:"):
            ins = int(ln.split(":")[1].strip().rstrip(".")) * ps
        elif ln.startswith("Swapouts:"):
            outs = int(ln.split(":")[1].strip().rstrip(".")) * ps
    return ins, outs


def _chrome_rss_gib() -> float:
    try:
        out = subprocess.check_output(["ps", "-axo", "rss,comm"], text=True)
        kb = 0
        for ln in out.splitlines()[1:]:
            parts = ln.strip().split(None, 1)
            if len(parts) == 2 and "Google Chrome" in parts[1]:
                kb += int(parts[0])
        return round(kb / (1024 * 1024), 3)
    except Exception:
        return 0.0


def run_case(name: str, args: list[str]) -> dict:
    out_dir = ROOT / "outputs" / name
    cmd = [sys.executable, "-m", "worldverse_mlx.cli", *args, "--output", str(out_dir)]
    print(f"\n[bench] === {name} ===\n  cmd: {' '.join(cmd)}", flush=True)
    in0, out0 = _swap_bytes()
    chrome_gib = _chrome_rss_gib()
    t0 = time.perf_counter()
    env = {"PYTHONPATH": str(ROOT), "PATH": "/opt/homebrew/bin:/Users/vanch/.local/bin:/usr/bin:/bin"}
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, text=True)
    wall_s = round(time.perf_counter() - t0, 2)
    in1, out1 = _swap_bytes()
    if proc.returncode != 0:
        return {"name": name, "error": f"rc={proc.returncode}", "wall_s": wall_s}
    info = json.loads((out_dir / "run_info.json").read_text(encoding="utf-8"))
    info["name"] = name
    info["subprocess_wall_s"] = wall_s
    info["chrome_rss_gib_start"] = chrome_gib
    info["swapin_delta_mib"] = round((in1 - in0) / (1024**2), 2)
    info["swapout_delta_mib"] = round((out1 - out0) / (1024**2), 2)
    return info


def main() -> None:
    cases = [
        (
            "bench_q4_8f_chunk",
            ["--input", "examples/classroom_one_loop_ar", "--precision", "q4", "--width", "832", "--height", "480", "--max-frames", "8", "--fps", "8"],
        ),
        (
            "bench_q4_8f_nokv",
            ["--input", "examples/classroom_one_loop_ar", "--precision", "q4", "--width", "832", "--height", "480", "--max-frames", "8", "--fps", "8", "--no-kv-cache"],
        ),
        (
            "bench_q8_8f_chunk",
            ["--input", "examples/classroom_one_loop_ar", "--precision", "q8", "--width", "832", "--height", "480", "--max-frames", "8", "--fps", "8"],
        ),
        (
            "bench_q4_8f_cam_free",
            ["--input", "examples/classroom_one_loop_ar", "--precision", "q4", "--width", "832", "--height", "480", "--max-frames", "8", "--fps", "8", "--no-kv-cache"],
        ),
        (
            "bench_classroom_q4_80f",
            ["--input", "examples/classroom_one_loop_ar", "--precision", "q4", "--width", "832", "--height", "480", "--max-frames", "80", "--fps", "8"],
        ),
        (
            "bench_car_q4_48f",
            ["--input", "examples/car_trajectory", "--precision", "q4", "--width", "832", "--height", "480", "--max-frames", "48", "--fps", "8"],
        ),
        (
            "bench_q4_80f",
            ["--input", "examples/classroom_one_loop_ar", "--precision", "q4", "--width", "832", "--height", "480", "--max-frames", "80", "--fps", "8"],
        ),
        (
            "bench_q4_80f_nokv",
            ["--input", "examples/classroom_one_loop_ar", "--precision", "q4", "--width", "832", "--height", "480", "--max-frames", "80", "--fps", "8", "--no-kv-cache"],
        ),
        (
            "bench_q8_80f",
            ["--input", "examples/classroom_one_loop_ar", "--precision", "q8", "--width", "832", "--height", "480", "--max-frames", "80", "--fps", "8"],
        ),
    ]
    only = set(sys.argv[1:])
    results = []
    out_file = ROOT / "outputs" / "benchmark_summary.json"
    existing = json.loads(out_file.read_text(encoding="utf-8")) if out_file.is_file() else {}
    for name, args in cases:
        if only and name not in only:
            continue
        res = run_case(name, args)
        existing[name] = res
        results.append(res)
        out_file.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        print(f"[bench] DONE {name}: wall={res.get('subprocess_wall_s')}s peak={res.get('peaks_gib')} swapout={res.get('swapout_delta_mib')} MiB", flush=True)


if __name__ == "__main__":
    main()
