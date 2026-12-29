"""Pure NumPy/MLX camera geometry, Plücker ray conditioning, and RankRoPE.

Matches `worldverse/geometry/camera.py`, `worldverse/models/camera_plucker.py`,
and `worldverse/models/camera_rope.py` in float64 precision.
"""
from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from .config import RankRoPEConfig


def validate_cameras(poses: np.ndarray, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    poses = np.asarray(poses, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or intrinsics.shape != (len(poses), 3, 3):
        raise ValueError("Expected poses [N,4,4] and intrinsics [N,3,3]")
    if not np.isfinite(poses).all() or not np.isfinite(intrinsics).all():
        raise ValueError("Camera poses or intrinsics contain NaN or Inf")
    np.testing.assert_allclose(poses[:, 3], np.tile([0, 0, 0, 1], (len(poses), 1)), rtol=0, atol=1e-6)
    rotation = poses[:, :3, :3]
    np.testing.assert_allclose(
        rotation.transpose(0, 2, 1) @ rotation,
        np.broadcast_to(np.eye(3), rotation.shape),
        rtol=0,
        atol=1e-6,
    )
    np.testing.assert_allclose(np.linalg.det(rotation), 1.0, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(intrinsics[:, 2], np.tile([0, 0, 1], (len(poses), 1)))
    if (intrinsics[:, [0, 1], [0, 1]] <= 0).any() or (intrinsics[:, [0, 1], [1, 0]] != 0).any():
        raise ValueError("Intrinsics must be positive zero-skew pinhole matrices")
    return poses, intrinsics


def robust_camera_origin_divisor(camera_poses: np.ndarray) -> float:
    poses = np.asarray(camera_poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) == 0:
        raise ValueError(f"Expected camera_poses [N,4,4] with N>0, got {poses.shape}")
    centers = poses[:, :3, 3]
    if not np.isfinite(centers).all():
        raise ValueError("Camera centers contain NaN or Inf")
    center = np.median(centers, axis=0)
    distances = np.linalg.norm(centers - center[None], axis=1)
    scale = float(np.quantile(distances, 0.9))
    return max(scale, 1.0e-6) if scale > 0 else 1.0


def resize_crop_geometry(src_w: int, src_h: int, width: int, height: int) -> tuple[int, int, int, int]:
    scale = max(width / src_w, height / src_h)
    rw, rh = max(round(src_w * scale), width), max(round(src_h * scale), height)
    return rw, rh, (rw - width) // 2, (rh - height) // 2


def normalize_poses_to_anchor(poses_c2w: np.ndarray, anchor_pose_c2w: np.ndarray) -> np.ndarray:
    """Return anchor-relative c2w poses [B, F, 4, 4] in float32 using float64 inverse."""
    poses = np.asarray(poses_c2w, dtype=np.float32)
    anchor = np.asarray(anchor_pose_c2w, dtype=np.float64)
    if anchor.ndim == 4:
        anchor = anchor[:, 0]
    anchor_inv = np.linalg.inv(anchor).astype(np.float32)[:, None]
    return np.ascontiguousarray(anchor_inv @ poses)


def normalize_target_and_reference_poses(
    target_poses_c2w: np.ndarray,
    reference_poses_c2w: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    target_poses_c2w = np.asarray(target_poses_c2w, dtype=np.float32)
    target_frames = int(target_poses_c2w.shape[1])
    if reference_poses_c2w is None:
        combined = target_poses_c2w
    else:
        reference_poses_c2w = np.asarray(reference_poses_c2w, dtype=np.float32)
        combined = np.concatenate([target_poses_c2w, reference_poses_c2w], axis=1)
    rel = normalize_poses_to_anchor(combined, target_poses_c2w[:, 0])
    target_rel = np.ascontiguousarray(rel[:, :target_frames])
    target_rel[:, 0] = np.eye(4, dtype=np.float32)
    ref_rel = np.ascontiguousarray(rel[:, target_frames:]) if reference_poses_c2w is not None else None
    return target_rel, ref_rel


def scale_pose_translation(poses_c2w: np.ndarray, divisor: float) -> np.ndarray:
    if divisor <= 0 or not math.isfinite(divisor):
        raise ValueError(f"divisor must be finite and > 0, got {divisor}")
    if divisor == 1.0:
        return poses_c2w
    scaled = poses_c2w.copy()
    scaled[..., :3, 3] = scaled[..., :3, 3] / divisor
    return scaled


def camera_to_plucker_map(
    poses_c2w: np.ndarray,
    intrinsics: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    """Build `[B, F, 6, H, W]` float32 `[direction, origin x direction]` Plücker ray maps."""
    poses = np.asarray(poses_c2w, dtype=np.float32)
    intrs = np.asarray(intrinsics, dtype=np.float32)
    b, f = poses.shape[:2]
    ys = np.arange(height, dtype=np.float32) + 0.5
    xs = np.arange(width, dtype=np.float32) + 0.5
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    pixels = np.stack([xx, yy, np.ones_like(xx)], axis=0).reshape(1, 3, -1)
    pixels = np.broadcast_to(pixels, (b * f, 3, height * width))
    p_flat = poses.reshape(b * f, 4, 4)
    k_flat = intrs.reshape(b * f, 3, 3)
    # Solve K * ray_cam = pixel
    rays_cam = np.linalg.solve(k_flat, pixels)
    dirs = p_flat[:, :3, :3] @ rays_cam
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs = (dirs / np.maximum(norms, 1e-12)).reshape(b, f, 3, height, width)
    origins = p_flat[:, :3, 3].reshape(b, f, 3, 1, 1)
    origins_exp = np.broadcast_to(origins, dirs.shape)
    moments = np.cross(origins_exp, dirs, axis=2)
    return np.concatenate([dirs, moments], axis=2).astype(np.float32)


def pack_plucker_map(
    plucker: np.ndarray,
    patch_height: int,
    patch_width: int,
    latent_stride: int = 8,
) -> np.ndarray:
    """Hierarchically pack `[B, F, 6, H, W]` -> `[B, F*pH*pW, 6*stride^2*pSy*pSx]`."""
    b, f, c, h, w = plucker.shape
    lh, lw = h // latent_stride, w // latent_stride
    psy, psx = lh // patch_height, lw // patch_width
    x = plucker.reshape(b, f, c, lh, latent_stride, lw, latent_stride)
    x = x.transpose(0, 1, 3, 5, 2, 4, 6).reshape(b, f, lh, lw, c * latent_stride * latent_stride)
    x = x.reshape(b, f, patch_height, psy, patch_width, psx, c * latent_stride * latent_stride)
    x = x.transpose(0, 1, 2, 4, 6, 3, 5)
    return np.ascontiguousarray(
        x.reshape(b, f * patch_height * patch_width, c * latent_stride * latent_stride * psy * psx)
    )


def rank_camera_coordinates(
    coordinates: np.ndarray,
    eps_xyz: float = 1e-5,
    eps_dir: float = 1e-5,
    *,
    anchor_index: int = 0,
) -> np.ndarray:
    """Greedy bounded-span grouping per sample and pose axis, centered at `anchor_index`."""
    coords = np.asarray(coordinates, dtype=np.float64)
    b, n, d = coords.shape
    assert d == 6
    order = np.argsort(coords, axis=1, kind="stable")
    values = np.take_along_axis(coords, order, axis=1)
    eps = np.array([eps_xyz] * 3 + [eps_dir] * 3, dtype=np.float64).reshape(1, 6)
    group_min = values[:, 0].copy()
    rank = np.zeros((b, 6), dtype=np.int64)
    sorted_ranks = np.empty_like(order, dtype=np.int64)
    sorted_ranks[:, 0] = rank
    for frame in range(1, n):
        start_group = (values[:, frame] - group_min) > eps
        rank = rank + start_group.astype(np.int64)
        group_min = np.where(start_group, values[:, frame], group_min)
        sorted_ranks[:, frame] = rank
    ranks = np.empty_like(sorted_ranks)
    np.put_along_axis(ranks, order, sorted_ranks, axis=1)
    return ranks - ranks[:, anchor_index : anchor_index + 1]


def rank_rope_features(
    target_poses: np.ndarray,
    reference_poses: np.ndarray | None,
    divisor: float,
    config: RankRoPEConfig,
    *,
    apply_rank: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    divisor = float(divisor)
    target, reference = normalize_target_and_reference_poses(target_poses, reference_poses)
    pos_mul = config.position_scale / divisor

    def _pose_vecs(poses: np.ndarray | None) -> np.ndarray | None:
        if poses is None:
            return None
        pos = poses[..., :3, 3] * pos_mul
        d = poses[..., :3, 2].astype(np.float32)
        d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-12) * config.direction_scale
        return np.concatenate([pos, d], axis=-1).astype(np.float32)

    tf = _pose_vecs(target)
    rf = _pose_vecs(reference)
    combined = tf if rf is None else np.concatenate([tf, rf], axis=1)
    src = np.asarray(target_poses, dtype=np.float32)
    if rf is not None:
        src = np.concatenate([src, np.asarray(reference_poses, dtype=np.float32)], axis=1)
    anchor_copies = np.all(src == src[:, :1], axis=(-2, -1))
    combined = np.where(anchor_copies[..., None], combined[:, :1], combined)
    out = rank_camera_coordinates(combined, config.eps_xyz, config.eps_dir) if apply_rank else combined
    n_t = tf.shape[1]
    return out[:, :n_t], (out[:, n_t:] if rf is not None else None)


class RankRoPE:
    """Cyclic pose-rank allocation for temporal rotary pairs combined with 2D spatial RoPE."""

    def __init__(self, quotas: tuple[int, ...], head_dim: int):
        self.spatial_pairs = head_dim // 6
        self.spatial_dim = 2 * self.spatial_pairs
        self.temporal_dim = head_dim - 2 * self.spatial_dim
        self.temporal_pairs = self.temporal_dim // 2
        if sum(quotas) != self.temporal_pairs:
            raise ValueError(f"Quota sum {sum(quotas)} != temporal pairs {self.temporal_pairs} (head_dim={head_dim})")
        self.assignment = tuple(
            axis for turn in range(max(quotas)) for axis, count in enumerate(quotas) if turn < count
        )
        t_exp = np.arange(self.temporal_pairs, dtype=np.float64) / self.temporal_pairs
        self._t_inv_freq = 1.0 / np.power(10000.0, t_exp)
        s_exp = np.arange(0, self.spatial_dim, 2, dtype=np.float64)[: self.spatial_pairs] / self.spatial_dim
        self._s_inv_freq = 1.0 / np.power(10000.0, s_exp)

    def build_cos_sin(
        self,
        pose_ranks: np.ndarray,
        height: int,
        width: int,
        dtype: mx.Dtype = mx.float32,
    ) -> tuple[mx.array, mx.array]:
        """Return `(cos, sin)` of shape `[1, F*H*W, 1, head_dim//2]`."""
        assert pose_ranks.ndim == 3 and pose_ranks.shape[0] == 1 and pose_ranks.shape[2] == 6
        f = pose_ranks.shape[1]
        ranks = pose_ranks[0][:, list(self.assignment)].astype(np.float64)  # [F, temporal_pairs]
        t_phase = ranks * self._t_inv_freq[None, :]
        h_phase = np.outer(np.arange(height, dtype=np.float64), self._s_inv_freq)
        w_phase = np.outer(np.arange(width, dtype=np.float64), self._s_inv_freq)

        ct, st = np.cos(t_phase), np.sin(t_phase)
        ch, sh = np.cos(h_phase), np.sin(h_phase)
        cw, sw = np.cos(w_phase), np.sin(w_phase)

        cos_grid = np.concatenate(
            [
                np.broadcast_to(ct[:, None, None, :], (f, height, width, ct.shape[-1])),
                np.broadcast_to(ch[None, :, None, :], (f, height, width, ch.shape[-1])),
                np.broadcast_to(cw[None, None, :, :], (f, height, width, cw.shape[-1])),
            ],
            axis=-1,
        ).reshape(1, f * height * width, 1, -1).astype(np.float32)
        sin_grid = np.concatenate(
            [
                np.broadcast_to(st[:, None, None, :], (f, height, width, st.shape[-1])),
                np.broadcast_to(sh[None, :, None, :], (f, height, width, sh.shape[-1])),
                np.broadcast_to(sw[None, None, :, :], (f, height, width, sw.shape[-1])),
            ],
            axis=-1,
        ).reshape(1, f * height * width, 1, -1).astype(np.float32)
        return mx.array(cos_grid, dtype=dtype), mx.array(sin_grid, dtype=dtype)
