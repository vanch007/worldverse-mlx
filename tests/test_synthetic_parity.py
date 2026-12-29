"""Synthetic numerical parity tests: pure MLX/NumPy worldverse_mlx vs upstream PyTorch reference."""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream_ref"
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))

from worldverse.diffusion.pdd import PDDConfig as TorchPDDConfig, inference_projection as torch_pdd_mix
from worldverse.models.camera_plucker import (
    camera_to_plucker_map as torch_plucker,
    normalize_target_and_reference_poses as torch_norm_poses,
    pack_plucker_map as torch_pack_plucker,
)
from worldverse.models.camera_rope import (
    RankRoPE as TorchRankRoPE,
    RankRoPEConfig as TorchRankRoPEConfig,
    rank_rope_features as torch_rank_features,
)

from worldverse_mlx.camera import (
    RankRoPE as MLXRankRoPE,
    camera_to_plucker_map as mlx_plucker,
    normalize_target_and_reference_poses as mlx_norm_poses,
    pack_plucker_map as mlx_pack_plucker,
    rank_rope_features as mlx_rank_features,
)
from worldverse_mlx.config import ARConfig, PDDConfig, RankRoPEConfig, WorldVerseARConfig
from worldverse_mlx.dit import (
    ARCache,
    JointKVEntry,
    apply_rope,
    pdd_inference_mix,
)
from worldverse_mlx.gs_renderer_mlx import MLXGaussians, render_gaussians_rgbed
from worldverse_mlx.spz_io import GaussianData


def _random_se3(rng: np.random.Generator, n: int) -> np.ndarray:
    mats = np.repeat(np.eye(4, dtype=np.float32)[None], n, axis=0)
    for i in range(n):
        q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        mats[i, :3, :3] = q.astype(np.float32)
        mats[i, :3, 3] = rng.uniform(-2.0, 2.0, size=3).astype(np.float32)
    return mats


def test_plucker_and_pack_parity():
    rng = np.random.default_rng(42)
    tp = _random_se3(rng, 4)[None]
    rp = _random_se3(rng, 2)[None]
    K = np.array([[400.0, 0.0, 32.0], [0.0, 400.0, 24.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    tk = np.repeat(K[None, None], 4, axis=1)

    m_tr, m_rr = mlx_norm_poses(tp, rp)
    t_tr, t_rr = torch_norm_poses(torch.from_numpy(tp), torch.from_numpy(rp))
    np.testing.assert_allclose(m_tr, t_tr.numpy(), atol=1e-5)
    np.testing.assert_allclose(m_rr, t_rr.numpy(), atol=1e-5)

    m_pl = mlx_plucker(m_tr, tk, 48, 64)
    t_pl = torch_plucker(t_tr, torch.from_numpy(tk), 48, 64).numpy()
    np.testing.assert_allclose(m_pl, t_pl, atol=1e-5)

    m_pk = mlx_pack_plucker(m_pl, 3, 4, 8)
    t_pk = torch_pack_plucker(torch.from_numpy(t_pl), 3, 4, 8).numpy()
    np.testing.assert_allclose(m_pk, t_pk, atol=1e-5)


def test_rank_rope_parity():
    rng = np.random.default_rng(7)
    tp = _random_se3(rng, 5)[None]
    rp = _random_se3(rng, 3)[None]
    m_cfg = RankRoPEConfig()
    t_cfg = TorchRankRoPEConfig()

    m_tr, m_rr = mlx_rank_features(tp, rp, 5.0, m_cfg, apply_rank=True)
    t_tr, t_rr = torch_rank_features(torch.from_numpy(tp), torch.from_numpy(rp), 5.0, t_cfg, apply_rank=True)
    np.testing.assert_array_equal(m_tr, t_tr.numpy())
    np.testing.assert_array_equal(m_rr, t_rr.numpy())

    # Check cyclic temporal frequencies match torch polar output
    m_rope = MLXRankRoPE(m_cfg.backbone_quotas, 128)
    t_rope = TorchRankRoPE(t_cfg.backbone_quotas, 22)
    tf_torch = t_rope.temporal_freqs(t_tr, 5, torch.complex64).numpy()  # [5, 22]
    cos, sin = m_rope.build_cos_sin(m_tr, 2, 3, dtype=mx.float32)
    cos_np = np.asarray(cos).reshape(5, 2, 3, 64)[:, 0, 0, :22]
    sin_np = np.asarray(sin).reshape(5, 2, 3, 64)[:, 0, 0, :22]
    np.testing.assert_allclose(cos_np, tf_torch.real, atol=1e-5)
    np.testing.assert_allclose(sin_np, tf_torch.imag, atol=1e-5)


def test_pdd_mix_parity():
    m_cfg = PDDConfig()
    t_cfg = TorchPDDConfig()
    for step in range(4):
        m_mix = pdd_inference_mix(m_cfg, 4, step)
        t_mix = torch_pdd_mix(t_cfg, 4, step).numpy()
        np.testing.assert_allclose(m_mix, t_mix, atol=1e-6)
        assert abs(float(m_mix.sum()) - 1.0) < 1e-6


def test_ar_history_chunks_and_config():
    cfg = ARConfig(chunk_size=8, sink_chunks=1, tail_chunks=1)
    assert cfg.history_chunks(0) == ()
    assert cfg.history_chunks(1) == (0,)
    assert cfg.history_chunks(2) == (0, 1)
    assert cfg.history_chunks(3) == (0, 2)
    assert cfg.history_chunks(9) == (0, 8)
    full = WorldVerseARConfig()
    assert full.dit.dim == 5120 and full.dit.num_layers == 40 and full.control.dim == 1024


def test_apply_rope_and_joint_kv():
    rng = np.random.default_rng(0)
    x_np = rng.standard_normal((1, 6, 4, 16)).astype(np.float32)
    ang = rng.uniform(-1.0, 1.0, (1, 6, 1, 8)).astype(np.float32)
    out_mx = np.asarray(apply_rope(mx.array(x_np), mx.array(np.cos(ang)), mx.array(np.sin(ang))))
    x_c = x_np[..., 0::2] + 1j * x_np[..., 1::2]
    f_c = np.cos(ang) + 1j * np.sin(ang)
    out_ref = np.stack([(x_c * f_c).real, (x_c * f_c).imag], axis=-1).reshape(x_np.shape)
    np.testing.assert_allclose(out_mx, out_ref, atol=1e-5)

    kp = mx.ones((1, 2, 4, 8))
    vp = mx.zeros((1, 2, 4, 8))
    kv = JointKVEntry(kp, vp)
    kt = mx.full((1, 2, 3, 8), 2.0)
    vt = mx.full((1, 2, 3, 8), 3.0)
    kf, vf = kv.concat_target(kt, vt)
    assert kf.shape == (1, 2, 7, 8) and vf.shape == (1, 2, 7, 8)
    c = ARCache()
    c.dit_prefix.append(kv)
    c.clear_window()
    assert c.dit_prefix == []


def test_metal_gs_renderer_rgbed():
    # Single bright red splat centered at (0, 0, 3.0) -> expected depth ~= 3.0, center pixel red!
    data = GaussianData(
        means=np.array([[0.0, 0.0, 3.0]], dtype=np.float32),
        quats=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        scales=np.array([[0.25, 0.25, 0.25]], dtype=np.float32),
        opacities=np.array([0.99], dtype=np.float32),
        sh=np.array([[[1.77, -1.77, -1.77]]], dtype=np.float32),  # ~ (1, 0, 0)
        sh_degree=0,
        count=1,
    )
    gs = MLXGaussians.from_data(data)
    pose = np.eye(4, dtype=np.float32)[None]
    K = np.array([[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)[None]
    rgb, depth, alpha = render_gaussians_rgbed(gs, pose, K, 64, 64)
    assert rgb.shape == (1, 64, 64, 3)
    assert depth.shape == (1, 64, 64, 1)
    assert alpha.shape == (1, 64, 64, 1)
    assert float(rgb[0, 32, 32, 0]) > 0.85
    assert float(rgb[0, 32, 32, 1]) < 0.05
    assert abs(float(depth[0, 32, 32, 0]) - 3.0) < 1e-2
    assert float(alpha[0, 32, 32, 0]) > 0.95


def test_kv_cache_vs_uncached_parity():
    from worldverse_mlx.config import ControlBranchConfig, DiTConfig
    from worldverse_mlx.dit import WorldVerseARModelMLX

    tiny = WorldVerseARConfig(
        dit=DiTConfig(dim=64, ffn_dim=128, num_heads=4, num_layers=2, text_dim=32, freq_dim=16, out_dim=4, in_dim=12),
        control=ControlBranchConfig(dim=32, num_heads=2, ffn_dim=64, scalar_proj_dim=16, inject_into_dit_blocks=(0,)),
        rank_rope=RankRoPEConfig(backbone_quotas=(1, 1, 1, 1, 1, 1), control_branch_quotas=(1, 1, 1, 1, 1, 1)),
    )
    # Wait: head_dim for dit = 64/4 = 16 -> spatial_pairs = 2, spatial_dim = 4, temporal_dim = 8 -> temporal_pairs = 4
    # head_dim for ctrl = 32/2 = 16 -> temporal_pairs = 4
    # Use dim=192, num_heads=3 (head_dim=64 -> spatial=20, temporal=24, temporal_pairs=12) — or dim=128, num_heads=4 (hd=32 -> s=10, t=12 -> 6 pairs)
    tiny = WorldVerseARConfig(
        dit=DiTConfig(dim=128, ffn_dim=256, num_heads=4, num_layers=2, text_dim=32, freq_dim=16, out_dim=4, in_dim=12),
        control=ControlBranchConfig(dim=64, num_heads=2, ffn_dim=128, scalar_proj_dim=16, inject_into_dit_blocks=(0,)),
        rank_rope=RankRoPEConfig(backbone_quotas=(1, 1, 1, 1, 1, 1), control_branch_quotas=(1, 1, 1, 1, 1, 1)),
    )
    # Override ImageMLP in_dim? Default ImageMLP uses 1280, so pass clip_feat [1, 257, 1280]
    mx.random.seed(0)
    model = WorldVerseARModelMLX(tiny)
    text_ctx = mx.random.normal((1, 8, 32))
    clip_feat = mx.random.normal((1, 257, 1280))
    ref_lat = mx.random.normal((1, 1, 4, 4, 4))
    hist_lat = mx.random.normal((1, 1, 4, 4, 4))
    cur_lat = mx.random.normal((1, 2, 4, 4, 4))
    ref_i2v = mx.random.normal((1, 1, 4, 4, 8))
    w_i2v = mx.random.normal((1, 3, 4, 4, 8))
    cam_ref = mx.random.normal((1, 4, 1536))
    cam_hist = mx.random.normal((1, 4, 1536))
    cam_cur = mx.random.normal((1, 8, 1536))
    w_rgb = mx.random.normal((1, 3, 4, 4, 4))
    w_dep = mx.random.normal((1, 3, 4, 4, 4))
    w_op = mx.ones((1, 3, 32, 32, 1))
    w_msk = mx.zeros((1, 3, 32, 32, 1))

    r_dit = np.zeros((1, 1, 6), dtype=np.int64)
    h_dit = np.array([[[0, 0, 1, 0, 0, 0]]], dtype=np.int64)
    c_dit = np.array([[[0, 0, 2, 0, 0, 0], [0, 0, 3, 0, 0, 0]]], dtype=np.int64)
    pre_dc, pre_ds = model.dit_rope.build_cos_sin(np.concatenate([r_dit, h_dit], axis=1), 2, 2)
    cur_dc, cur_ds = model.dit_rope.build_cos_sin(c_dit, 2, 2)
    full_dc, full_ds = model.dit_rope.build_cos_sin(np.concatenate([r_dit, h_dit, c_dit], axis=1), 2, 2)
    pre_cc, pre_cs = model.ctrl_rope.build_cos_sin(h_dit, 2, 2)
    cur_cc, cur_cs = model.ctrl_rope.build_cos_sin(c_dit, 2, 2)
    full_cc, full_cs = model.ctrl_rope.build_cos_sin(np.concatenate([h_dit, c_dit], axis=1), 2, 2)

    mix = pdd_inference_mix(PDDConfig(), 4, 1)

    cache1 = ARCache(kv_cache=True, condition_cache=True)
    model.prefill_context(
        ref_lat, hist_lat, mx.concatenate([ref_i2v, w_i2v[:, :1]], axis=1),
        text_ctx, clip_feat,
        mx.concatenate([cam_ref, cam_hist], axis=1), cam_hist,
        pre_dc, pre_ds, pre_cc, pre_cs,
        w_rgb[:, :1], w_dep[:, :1], w_op[:, :1], w_msk[:, :1], cache1,
    )
    v_cached = model.denoise_step(
        cur_lat, w_i2v[:, 1:], 500.0, mix, text_ctx, clip_feat, cam_cur,
        cur_dc, cur_ds, cur_cc, cur_cs,
        w_rgb[:, 1:], w_dep[:, 1:], w_op[:, 1:], w_msk[:, 1:], cache1,
    )

    cache2 = ARCache(kv_cache=False, condition_cache=True)
    v_uncached = model.denoise_step_uncached(
        ref_lat, hist_lat, cur_lat, mx.concatenate([ref_i2v, w_i2v], axis=1),
        500.0, mix, text_ctx, clip_feat,
        mx.concatenate([cam_ref, cam_hist, cam_cur], axis=1),
        mx.concatenate([cam_hist, cam_cur], axis=1),
        full_dc, full_ds, full_cc, full_cs,
        w_rgb, w_dep, w_op, w_msk, cache2,
    )
    mx.eval(v_cached, v_uncached)
    np.testing.assert_allclose(np.asarray(v_cached), np.asarray(v_uncached), atol=1e-4, rtol=1e-4)
