"""Pure-Python reader for Niantic SPZ 3D Gaussian files (v1/v2/v3) plus PyTorch `.pt` fallback.

Spec: https://github.com/nianticlabs/spz (MIT License).
Zero CUDA, zero C++ extension build required on Apple Silicon.
"""
from __future__ import annotations

import gzip
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPZ_MAGIC = 0x5053474E  # "NGSP" little-endian
SH_C0 = 0.28209479177387814


@dataclass
class GaussianData:
    means: np.ndarray      # [N, 3] float32
    quats: np.ndarray      # [N, 4] float32 (w, x, y, z)
    scales: np.ndarray     # [N, 3] float32 (activated = exp(log_scale))
    opacities: np.ndarray  # [N] float32 (activated = sigmoid(logit_opacity))
    sh: np.ndarray         # [N, K, 3] float32 (raw SH coefficients, K=(deg+1)^2)
    sh_degree: int
    count: int


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def _unquantize_sh(u8: np.ndarray) -> np.ndarray:
    return (u8.astype(np.float32) - 128.0) / 128.0


def _decode_quat_first_three(raw_u8: np.ndarray) -> np.ndarray:
    """Decode SPZ v1/v2 3-byte XYZ quaternion -> normalized (w, x, y, z) float32."""
    xyz = raw_u8.astype(np.float32) / 127.5 - 1.0
    sq = np.sum(xyz * xyz, axis=-1, keepdims=True)
    w = np.sqrt(np.maximum(0.0, 1.0 - sq))
    q = np.concatenate([w, xyz], axis=-1)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    return (q / np.maximum(norms, 1e-12)).astype(np.float32)


def _decode_quat_smallest_three(raw_u32: np.ndarray) -> np.ndarray:
    """Decode SPZ v3 packed 4-byte smallest-three quaternion -> (w, x, y, z) float32."""
    c_mask = (1 << 9) - 1
    sqrt1_2 = 0.7071067811865475
    comp = raw_u32.copy()
    largest = (comp >> 30).astype(np.int32)  # 0=x, 1=y, 2=z, 3=w
    out = np.zeros((len(raw_u32), 4), dtype=np.float32)  # x, y, z, w
    sum_sq = np.zeros(len(raw_u32), dtype=np.float32)
    for step in range(2, -1, -1):
        mag = (comp & c_mask).astype(np.float32)
        neg = (comp >> 9) & 1
        comp = comp >> 10
        val = sqrt1_2 * (mag / float(c_mask))
        val = np.where(neg != 0, -val, val)
        # Assign into slot skipping `largest` (descending 3..0)
        sum_sq += val * val
        # Compute exact slot index per element
        slot = np.zeros(len(raw_u32), dtype=np.int32)
        rem = step
        # Map step (0,1,2) in order [3,2,1,0] excluding `largest`
        # Per nianticlabs/spz: for i in 3,2,1,0: if i != largest: read next 10 bits
        # Because loop above shifts LSB first, step=2 corresponds to first non-largest from i=0 upward
        del slot, rem
    # Clear exact per-element loop (vectorized using index table of 4 cases)
    comp = raw_u32.copy()
    vals = []
    for _ in range(3):
        mag = (comp & c_mask).astype(np.float32)
        neg = (comp >> 9) & 1
        comp = comp >> 10
        val = sqrt1_2 * (mag / float(c_mask))
        val = np.where(neg != 0, -val, val)
        vals.append(val)
    # nianticlabs/spz packs: for (i = 0; i < 4; ++i) if (i != iLargest) comp = (comp << 10) | bits
    # So LSB holds largest index from {0,1,2,3}\{iLargest}, i.e., vals[0] is the last non-largest slot!
    out_xyzw = np.zeros((len(raw_u32), 4), dtype=np.float32)
    sq_acc = np.zeros(len(raw_u32), dtype=np.float32)
    for k in range(4):
        mask = largest == k
        if not np.any(mask):
            continue
        slots = [i for i in range(4) if i != k][::-1]  # LSB -> highest non-largest
        for v_idx, s in enumerate(slots):
            vv = vals[v_idx][mask]
            out_xyzw[mask, s] = vv
            sq_acc[mask] += vv * vv
        out_xyzw[mask, k] = np.sqrt(np.maximum(0.0, 1.0 - sq_acc[mask]))
    # Convert xyzw -> wxyz
    wxyz = np.stack([out_xyzw[:, 3], out_xyzw[:, 0], out_xyzw[:, 1], out_xyzw[:, 2]], axis=1)
    norms = np.linalg.norm(wxyz, axis=-1, keepdims=True)
    return (wxyz / np.maximum(norms, 1e-12)).astype(np.float32)


def load_spz(path: str | Path) -> GaussianData:
    """Decode a Niantic `.spz` file (versions 1, 2, 3) into float32 Gaussian arrays."""
    raw_bytes = gzip.decompress(Path(path).read_bytes())
    magic, version, num_points, sh_degree, fractional_bits, flags, reserved = struct.unpack_from(
        "<IIIbbbb", raw_bytes, 0
    )
    if magic != SPZ_MAGIC:
        raise ValueError(f"Invalid SPZ magic 0x{magic:08x} in {path}")
    if version not in (1, 2, 3):
        raise ValueError(f"Unsupported SPZ version {version} in {path}")
    offset = 16
    n = int(num_points)
    sh_deg = int(sh_degree)
    flags_u8 = flags & 0xFF
    if sh_deg not in (0, 1, 2, 3):
        raise ValueError(f"Invalid SPZ sh_degree={sh_deg}")

    # Positions
    if version == 1:
        pos_raw = np.frombuffer(raw_bytes, dtype=np.float16, count=n * 3, offset=offset).reshape(n, 3)
        means = pos_raw.astype(np.float32)
        offset += n * 6
    else:
        pos_u8 = np.frombuffer(raw_bytes, dtype=np.uint8, count=n * 9, offset=offset).reshape(n, 3, 3)
        # Signed 24-bit little-endian integer
        signed = (
            pos_u8[..., 0].astype(np.int32)
            | (pos_u8[..., 1].astype(np.int32) << 8)
            | (pos_u8[..., 2].astype(np.int32) << 16)
        )
        signed = np.where((signed & 0x800000) != 0, signed - 0x1000000, signed)
        scale_pos = 1.0 / float(1 << int(fractional_bits))
        means = (signed.astype(np.float32) * scale_pos).astype(np.float32)
        offset += n * 9

    # Alphas (uint8 -> logit -> sigmoid)
    alphas_u8 = np.frombuffer(raw_bytes, dtype=np.uint8, count=n, offset=offset)
    opacities = (alphas_u8.astype(np.float32) / 255.0).astype(np.float32)
    offset += n

    # Colors (uint8 -> sh0: (c/255 - 0.5) / 0.15 per nianticlabs/spz!)
    # Note: spz packColorScale = 0.15, unpack: (u8 / 255.0 - 0.5) / 0.15
    colors_u8 = np.frombuffer(raw_bytes, dtype=np.uint8, count=n * 3, offset=offset).reshape(n, 3)
    sh0 = ((colors_u8.astype(np.float32) / 255.0) - 0.5) / 0.15
    offset += n * 3

    # Scales (log scale stored as u8 / 16.0 - 10.0)
    scales_u8 = np.frombuffer(raw_bytes, dtype=np.uint8, count=n * 3, offset=offset).reshape(n, 3)
    log_scales = scales_u8.astype(np.float32) / 16.0 - 10.0
    scales = np.exp(np.clip(log_scales, -20.0, 10.0)).astype(np.float32)
    offset += n * 3

    # Rotations
    if version >= 3:
        rot_u32 = np.frombuffer(raw_bytes, dtype=np.uint32, count=n, offset=offset)
        quats = _decode_quat_smallest_three(rot_u32)
        offset += n * 4
    else:
        rot_u8 = np.frombuffer(raw_bytes, dtype=np.uint8, count=n * 3, offset=offset).reshape(n, 3)
        quats = _decode_quat_first_three(rot_u8)
        offset += n * 3

    # Spherical harmonics (dim = (deg+1)^2 - 1, stored [N, sh_dim, 3] interleaved RGB per coeff)
    sh_dim = (sh_deg + 1) ** 2 - 1
    if sh_dim > 0:
        sh_u8 = np.frombuffer(raw_bytes, dtype=np.uint8, count=n * sh_dim * 3, offset=offset).reshape(n, sh_dim, 3)
        sh_rest = _unquantize_sh(sh_u8)
        sh = np.concatenate([sh0[:, None, :], sh_rest], axis=1).astype(np.float32)
    else:
        sh = sh0[:, None, :].astype(np.float32)

    del flags_u8, reserved
    return GaussianData(
        means=np.ascontiguousarray(means),
        quats=np.ascontiguousarray(quats),
        scales=np.ascontiguousarray(scales),
        opacities=np.ascontiguousarray(opacities),
        sh=np.ascontiguousarray(sh),
        sh_degree=sh_deg,
        count=n,
    )


def load_gaussians(path: str | Path) -> GaussianData:
    p = Path(path)
    if p.suffix.lower() == ".spz":
        return load_spz(p)
    import torch

    ckpt = torch.load(str(p), map_location="cpu", weights_only=True)
    if "splats" in ckpt:
        ckpt = ckpt["splats"]
    means = ckpt["means"].float().numpy()
    quats = ckpt["quats"].float().numpy()
    scales = np.exp(ckpt["scales"].float().numpy())
    opacities = _sigmoid(ckpt["opacities"].float().numpy())
    if "sh" in ckpt:
        sh = ckpt["sh"].float().numpy()
    else:
        sh0 = ckpt["sh0"].float().numpy()
        shn = ckpt.get("shN")
        sh = np.concatenate([sh0, shn.float().numpy()], axis=1) if shn is not None else sh0
    deg = int(round(math.sqrt(sh.shape[1]) - 1))
    return GaussianData(
        means=np.ascontiguousarray(means, dtype=np.float32),
        quats=np.ascontiguousarray(quats, dtype=np.float32),
        scales=np.ascontiguousarray(scales, dtype=np.float32),
        opacities=np.ascontiguousarray(opacities, dtype=np.float32),
        sh=np.ascontiguousarray(sh, dtype=np.float32),
        sh_degree=deg,
        count=len(means),
    )
