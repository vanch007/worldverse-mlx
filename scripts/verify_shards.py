"""Verify SHA-256 checksums of all 7 WorldVerse-AR denoiser shards."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

EXPECTED = {
    "diffusion_pytorch_model-00001-of-00007.safetensors": (9850314064, "62233c1328daab793aeb6933929f3ea1297a90ac2e17d42b300444e78be75b72"),
    "diffusion_pytorch_model-00002-of-00007.safetensors": (9860073280, "6c1d39dcbe086b770ca2cdf6f79099a3661956a0cdd69ff9b09aed1671606bde"),
    "diffusion_pytorch_model-00003-of-00007.safetensors": (9891694816, "1ea8948ba2cd010358239f58455760a4693e38bb1c727657e0594e4c7d51f4c8"),
    "diffusion_pytorch_model-00004-of-00007.safetensors": (9965019000, "dffcbc2c923ac1be5288b33f847e651614a621280fc062ae5538f131acac618d"),
    "diffusion_pytorch_model-00005-of-00007.safetensors": (9849601488, "1f269eca00263c98eb81812e23b250d04bca83a50588443865f2962a05c61af9"),
    "diffusion_pytorch_model-00006-of-00007.safetensors": (9859568960, "c5e9f0fd35c47fb85fb24323c7400e555a13b2cce234b05a1735b7cb6c0106a8"),
    "diffusion_pytorch_model-00007-of-00007.safetensors": (9859466040, "117d0b9afe9ff27483581dc08453606af30f67b3c486ce0dd648e701c7acf6aa"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    mdir = Path("/Volumes/1T ssd/models/worldverse-ar-mlx")
    ok = True
    for name, (exp_sz, exp_hash) in EXPECTED.items():
        p = mdir / name
        if not p.is_file():
            print(f"[FAIL] {name}: MISSING")
            ok = False
            continue
        sz = p.stat().st_size
        if sz != exp_sz:
            print(f"[FAIL] {name}: size={sz} != {exp_sz}")
            ok = False
            continue
        got = sha256_file(p)
        if got != exp_hash:
            print(f"[FAIL] {name}: sha256={got} != {exp_hash}")
            ok = False
        else:
            print(f"[OK]   {name} ({sz} bytes, sha256={got[:12]}...)", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
