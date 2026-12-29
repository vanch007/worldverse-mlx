"""Pure MLX WorldVerse-AR denoiser: Wan2.1-I2V-14B + Plücker rays + RankRoPE + ControlBranch + PDD head.

Replaces CUDA SageAttention, Hopper rowwise FP8 GEMM, and Triton fused norm+RoPE with:
- `mx.fast.scaled_dot_product_attention` (fused O(L)-memory Metal SDPA)
- `mx.fast.rms_norm` / `mx.fast.layer_norm`
- Per-layer `JointKVBuffer` (stores clean Reference/Sink/Tail K/V directly in `[B, H, S, D]` layout)
- Window-scoped `condition_cache` (text/image projections, cross-attn K/V, camera Q/K delta, control geometry)
- Native MLX `4-bit` / `8-bit` group-64 quantization (`nn.QuantizedLinear`) or `bf16`
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import ControlBranchConfig, DiTConfig, PDDConfig, RankRoPEConfig
from .camera import RankRoPE


def sinusoidal_embedding_1d(dim: int, positions: np.ndarray | mx.array) -> mx.array:
    half = dim // 2
    t_np = np.asarray(positions, dtype=np.float64).reshape(-1)
    freqs = np.power(10000.0, -np.arange(half, dtype=np.float64) / half)
    angles = np.outer(t_np, freqs)
    emb = np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
    return mx.array(emb)


def pdd_sigmas(cfg: PDDConfig) -> np.ndarray:
    values = np.linspace(1.0, 0.0, cfg.num_intervals + 1, dtype=np.float32)
    return cfg.shift * values / (1.0 + (cfg.shift - 1.0) * values)


def pdd_inference_mix(cfg: PDDConfig, nfe: int, step_index: int) -> np.ndarray:
    length = cfg.block_length(nfe)
    if not (0 <= step_index < nfe):
        raise ValueError(f"Invalid PDD step_index={step_index} for nfe={nfe}")
    start = step_index * length
    end = start + length
    sigmas = pdd_sigmas(cfg)
    mix = np.zeros((1, cfg.num_intervals), dtype=np.float32)
    mix[0, start:end] = (sigmas[start + 1 : end + 1] - sigmas[start:end]) / (sigmas[end] - sigmas[start])
    return mix


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply complex-pair RankRoPE to `x` `[B, S, H, D]` using `(cos, sin)` `[1, S, 1, D//2]`."""
    b, s, h, d = x.shape
    xr = x[..., 0::2]
    xi = x[..., 1::2]
    c = cos.astype(x.dtype)
    sn = sin.astype(x.dtype)
    out_r = xr * c - xi * sn
    out_i = xr * sn + xi * c
    return mx.stack([out_r, out_i], axis=-1).reshape(b, s, h, d)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight.astype(x.dtype), self.eps)


class LayerNormF32(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, affine: bool = False):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = mx.ones((dim,))
            self.bias = mx.zeros((dim,))
        else:
            self.weight = None
            self.bias = None

    def __call__(self, x: mx.array) -> mx.array:
        w = self.weight.astype(x.dtype) if self.affine and self.weight is not None else None
        b = self.bias.astype(x.dtype) if self.affine and self.bias is not None else None
        return mx.fast.layer_norm(x, w, b, self.eps)


class JointKVEntry:
    """Cached prefix K/V in SDPA-native `[B, H, S_prefix, D]` layout."""

    def __init__(self, k_prefix: mx.array, v_prefix: mx.array):
        self.k_prefix = k_prefix
        self.v_prefix = v_prefix

    def concat_target(self, k_target: mx.array, v_target: mx.array) -> tuple[mx.array, mx.array]:
        return (
            mx.concatenate([self.k_prefix, k_target], axis=2),
            mx.concatenate([self.v_prefix, v_target], axis=2),
        )


@dataclass
class ARCache:
    """Window-scoped KV and condition cache for WorldVerse-AR."""

    kv_cache: bool = True
    condition_cache: bool = True
    cache_cam_delta: bool = False  # [B, S, 5120] x 40 layers = ~10-20 GiB for <0.5s recompute; keep False!
    text_emb: mx.array | None = None
    img_emb: mx.array | None = None
    ctrl_text_emb: mx.array | None = None
    cross_kv: dict[int, tuple[mx.array, mx.array, mx.array, mx.array]] = field(default_factory=dict)
    # key = ("dit"|"ctrl", block_idx) -> camera_qk_delta
    cam_delta: dict[tuple[str, int], mx.array] = field(default_factory=dict)
    # cached prefix JointKVEntry per layer
    dit_prefix: list[JointKVEntry | None] = field(default_factory=list)
    ctrl_prefix: list[JointKVEntry | None] = field(default_factory=list)
    ctrl_geom: mx.array | None = None

    def clear_window(self) -> None:
        self.cam_delta.clear()
        self.dit_prefix.clear()
        self.ctrl_prefix.clear()
        self.ctrl_geom = None

    def clear_all(self) -> None:
        self.clear_window()
        self.text_emb = None
        self.img_emb = None
        self.ctrl_text_emb = None
        self.cross_kv.clear()


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q = nn.Linear(dim, dim, bias=True)
        self.k = nn.Linear(dim, dim, bias=True)
        self.v = nn.Linear(dim, dim, bias=True)
        self.o = nn.Linear(dim, dim, bias=True)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        camera_qk_delta: mx.array | None = None,
        prefix_kv: JointKVEntry | None = None,
        capture_kv: list[JointKVEntry] | None = None,
        ref_tokens: int = 0,
        ctx_tokens: int = 0,
    ) -> mx.array:
        b, s, _ = x.shape
        x_qk = x if camera_qk_delta is None else (x + camera_qk_delta)
        q = self.norm_q(self.q(x_qk)).reshape(b, s, self.num_heads, self.head_dim)
        k = self.norm_k(self.k(x_qk)).reshape(b, s, self.num_heads, self.head_dim)
        v = self.v(x).reshape(b, s, self.num_heads, self.head_dim)

        q = apply_rope(q, cos, sin).transpose(0, 2, 1, 3)  # [B, H, S, D]
        k = apply_rope(k, cos, sin).transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        if prefix_kv is not None:
            k_full, v_full = prefix_kv.concat_target(k, v)
            out = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=self.scale)
        elif capture_kv is not None:
            # Prefill clean prefix: all tokens attend to all prefix tokens (boundary == S).
            mx.eval(k, v)
            capture_kv.append(JointKVEntry(k, v))
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        else:
            # Uncached fallback matching chunk_attention boundary
            boundary = ref_tokens + ctx_tokens
            if 0 < boundary < s:
                out_pre = mx.fast.scaled_dot_product_attention(
                    q[:, :, :boundary], k[:, :, :boundary], v[:, :, :boundary], scale=self.scale
                )
                out_tgt = mx.fast.scaled_dot_product_attention(q[:, :, boundary:], k, v, scale=self.scale)
                out = mx.concatenate([out_pre, out_tgt], axis=2)
            else:
                out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)

        out = out.transpose(0, 2, 1, 3).reshape(b, s, self.dim)
        return self.o(out)


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, has_image_input: bool = True):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.has_image_input = has_image_input
        self.q = nn.Linear(dim, dim, bias=True)
        self.k = nn.Linear(dim, dim, bias=True)
        self.v = nn.Linear(dim, dim, bias=True)
        self.o = nn.Linear(dim, dim, bias=True)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        if has_image_input:
            self.k_img = nn.Linear(dim, dim, bias=True)
            self.v_img = nn.Linear(dim, dim, bias=True)
            self.norm_k_img = RMSNorm(dim, eps=eps)

    def _compute_kv(self, context: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        b = context.shape[0]
        img = context[:, :257]
        ctx = context[:, 257:]
        k = self.norm_k(self.k(ctx)).reshape(b, ctx.shape[1], self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v(ctx).reshape(b, ctx.shape[1], self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        ki = self.norm_k_img(self.k_img(img)).reshape(b, 257, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        vi = self.v_img(img).reshape(b, 257, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        return k, v, ki, vi

    def __call__(
        self,
        x: mx.array,
        context: mx.array,
        cache: ARCache | None = None,
        cache_key: int | None = None,
    ) -> mx.array:
        b, s, _ = x.shape
        q = self.norm_q(self.q(x)).reshape(b, s, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        if cache is not None and cache.kv_cache and cache_key is not None:
            if cache_key not in cache.cross_kv:
                kv = self._compute_kv(context)
                mx.eval(*kv)
                cache.cross_kv[cache_key] = kv
            k, v, ki, vi = cache.cross_kv[cache_key]
        else:
            k, v, ki, vi = self._compute_kv(context)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        if self.has_image_input:
            out = out + mx.fast.scaled_dot_product_attention(q, ki, vi, scale=self.scale)
        return self.o(out.transpose(0, 2, 1, 3).reshape(b, s, self.dim))


class FFN(nn.Module):
    def __init__(self, dim: int, ffn_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, ffn_dim, bias=True)
        self.fc2 = nn.Linear(ffn_dim, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu_approx(self.fc1(x)))


def _modulate_segments(
    value: mx.array,
    t_mod: mx.array,
    block_mod: mx.array,
    segments: tuple[tuple[int, int, int], ...],
    shift_idx: int,
    scale_idx: int,
) -> mx.array:
    """`t_mod`: [B, C, 6, D], `block_mod`: [1, 6, D]."""
    if len(segments) == 1:
        _, _, idx = segments[0]
        cond = block_mod.astype(t_mod.dtype) + t_mod[:, idx]  # [B, 6, D]
        shift = cond[:, shift_idx : shift_idx + 1]
        scale = cond[:, scale_idx : scale_idx + 1]
        return value * (1 + scale) + shift
    parts = []
    bm = block_mod.astype(t_mod.dtype)
    for start, end, idx in segments:
        cond = bm + t_mod[:, idx]
        shift = cond[:, shift_idx : shift_idx + 1]
        scale = cond[:, scale_idx : scale_idx + 1]
        parts.append(value[:, start:end] * (1 + scale) + shift)
    return mx.concatenate(parts, axis=1)


def _gate_segments(
    value: mx.array,
    residual: mx.array,
    t_mod: mx.array,
    block_mod: mx.array,
    segments: tuple[tuple[int, int, int], ...],
    gate_idx: int,
) -> mx.array:
    if len(segments) == 1:
        _, _, idx = segments[0]
        cond = block_mod.astype(t_mod.dtype) + t_mod[:, idx]
        return value + residual * cond[:, gate_idx : gate_idx + 1]
    parts = []
    bm = block_mod.astype(t_mod.dtype)
    for start, end, idx in segments:
        cond = bm + t_mod[:, idx]
        parts.append(value[:, start:end] + residual[:, start:end] * cond[:, gate_idx : gate_idx + 1])
    return mx.concatenate(parts, axis=1)


class DiTBlock(nn.Module):
    def __init__(
        self,
        has_image_input: bool,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        camera_token_dim: int = 1536,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(dim, num_heads, eps, has_image_input=has_image_input)
        self.norm1 = LayerNormF32(dim, eps=eps, affine=False)
        self.norm2 = LayerNormF32(dim, eps=eps, affine=False)
        self.norm3 = LayerNormF32(dim, eps=eps, affine=True)
        self.ffn = FFN(dim, ffn_dim)
        self.modulation = mx.zeros((1, 6, dim))
        self.camera_qk_proj = nn.Linear(camera_token_dim, dim, bias=False)

    def __call__(
        self,
        x: mx.array,
        context: mx.array,
        t_mod: mx.array,
        cos: mx.array,
        sin: mx.array,
        segments: tuple[tuple[int, int, int], ...],
        camera_tokens: mx.array | None = None,
        prefix_kv: JointKVEntry | None = None,
        capture_kv: list[JointKVEntry] | None = None,
        cache: ARCache | None = None,
        cache_tag: str = "dit",
        cache_idx: int = 0,
        ref_tokens: int = 0,
        ctx_tokens: int = 0,
    ) -> mx.array:
        attn_in = _modulate_segments(self.norm1(x), t_mod, self.modulation, segments, 0, 1)
        cam_delta = None
        if camera_tokens is not None:
            ck = (cache_tag, cache_idx)
            if cache is not None and cache.condition_cache and cache.cache_cam_delta and capture_kv is None:
                if ck not in cache.cam_delta:
                    d = self.camera_qk_proj(camera_tokens)
                    mx.eval(d)
                    cache.cam_delta[ck] = d
                cam_delta = cache.cam_delta[ck]
            else:
                cam_delta = self.camera_qk_proj(camera_tokens)
        res = self.self_attn(
            attn_in, cos, sin, camera_qk_delta=cam_delta,
            prefix_kv=prefix_kv, capture_kv=capture_kv,
            ref_tokens=ref_tokens, ctx_tokens=ctx_tokens,
        )
        x = _gate_segments(x, res, t_mod, self.modulation, segments, 2)
        ckey = (1000 + cache_idx) if cache_tag == "ctrl" else cache_idx
        x = x + self.cross_attn(self.norm3(x), context, cache=cache, cache_key=ckey)
        ffn_in = _modulate_segments(self.norm2(x), t_mod, self.modulation, segments, 3, 4)
        x = _gate_segments(x, self.ffn(ffn_in), t_mod, self.modulation, segments, 5)
        return x


class ControlBlock(DiTBlock):
    def __init__(
        self,
        block_id: int,
        dim: int,
        backbone_dim: int,
        num_heads: int,
        ffn_dim: int,
        camera_token_dim: int = 1536,
        eps: float = 1e-6,
    ):
        super().__init__(True, dim, num_heads, ffn_dim, camera_token_dim=camera_token_dim, eps=eps)
        self.block_id = block_id
        self.before_proj = nn.Linear(dim, dim, bias=True) if block_id == 0 else None
        self.after_proj = nn.Linear(dim, backbone_dim, bias=True)

    def forward_control(
        self,
        c: mx.array,
        x_backbone: mx.array | None,
        context: mx.array,
        t_mod: mx.array,
        cos: mx.array,
        sin: mx.array,
        segments: tuple[tuple[int, int, int], ...],
        camera_tokens: mx.array | None = None,
        prefix_kv: JointKVEntry | None = None,
        capture_kv: list[JointKVEntry] | None = None,
        cache: ARCache | None = None,
        cache_idx: int = 0,
        ctx_tokens: int = 0,
    ) -> tuple[mx.array, mx.array]:
        if self.block_id == 0 and self.before_proj is not None:
            c = self.before_proj(c)
            if x_backbone is not None:
                c = c + x_backbone
        c = super().__call__(
            c, context, t_mod, cos, sin, segments,
            camera_tokens=camera_tokens, prefix_kv=prefix_kv, capture_kv=capture_kv,
            cache=cache, cache_tag="ctrl", cache_idx=cache_idx, ctx_tokens=ctx_tokens,
        )
        return self.after_proj(c), c


class RenderingControlBranchMLX(nn.Module):
    def __init__(self, cfg: ControlBranchConfig, dit_cfg: DiTConfig, camera_token_dim: int):
        super().__init__()
        self.cfg = cfg
        self.control_layers = tuple(cfg.inject_into_dit_blocks)
        self.layer_map = {lid: i for i, lid in enumerate(self.control_layers)}
        self.backbone_input_proj = nn.Linear(dit_cfg.dim, cfg.dim, bias=True)
        self.context_proj = nn.Linear(dit_cfg.dim, cfg.dim, bias=True)
        self.timestep_proj = nn.Linear(dit_cfg.dim, cfg.dim, bias=True)
        self.scalar_conv = nn.Conv2d(2, cfg.scalar_proj_dim, kernel_size=cfg.scalar_spatial_stride, stride=cfg.scalar_spatial_stride, bias=True)
        self.scalar_norm = nn.GroupNorm(max(cfg.scalar_proj_dim // 8, 1), cfg.scalar_proj_dim, pytorch_compatible=True)
        in_ch = dit_cfg.out_dim * (2 if cfg.use_depth_latents else 1) + cfg.scalar_proj_dim
        self.control_patch_embedding = nn.Conv2d(
            in_ch, cfg.dim, kernel_size=dit_cfg.patch_size[1:], stride=dit_cfg.patch_size[1:], bias=True
        )
        self.control_blocks = [
            ControlBlock(
                lid, cfg.dim, dit_cfg.dim, cfg.num_heads, cfg.ffn_dim,
                camera_token_dim=camera_token_dim, eps=cfg.eps,
            )
            for lid in self.control_layers
        ]

    def embed_geometry(
        self,
        rgb_latents_nthwc: mx.array,
        depth_latents_nthwc: mx.array,
        opacity_nthwc: mx.array,
        mask_nthwc: mx.array,
    ) -> mx.array:
        """Framewise embedding -> `[B, F*pH*pW, ctrl_dim]`."""
        b, f, lh, lw, _ = rgb_latents_nthwc.shape
        h, w = opacity_nthwc.shape[2], opacity_nthwc.shape[3]
        scalars = mx.concatenate([opacity_nthwc, mask_nthwc], axis=-1).reshape(b * f, h, w, 2)
        sc = nn.silu(self.scalar_norm(self.scalar_conv(scalars)))
        sc = sc.reshape(b, f, lh, lw, self.cfg.scalar_proj_dim)
        parts = [rgb_latents_nthwc]
        if self.cfg.use_depth_latents:
            parts.append(depth_latents_nthwc)
        parts.append(sc)
        cat = mx.concatenate(parts, axis=-1).reshape(b * f, lh, lw, -1)
        patched = self.control_patch_embedding(cat)  # [B*F, pH, pW, ctrl_dim]
        return patched.reshape(b, f * patched.shape[1] * patched.shape[2], self.cfg.dim)

    def __call__(
        self,
        x_backbone: mx.array,
        rgb_latents_nthwc: mx.array,
        depth_latents_nthwc: mx.array,
        opacity_nthwc: mx.array,
        mask_nthwc: mx.array,
        context: mx.array,
        t_mod: mx.array,
        cos: mx.array,
        sin: mx.array,
        segments: tuple[tuple[int, int, int], ...],
        camera_tokens: mx.array | None,
        prefix_list: list[JointKVEntry] | None = None,
        capture_list: list[JointKVEntry] | None = None,
        cache: ARCache | None = None,
        ctx_tokens: int = 0,
    ) -> list[mx.array]:
        if cache is not None and cache.condition_cache and capture_list is None:
            if cache.ctrl_geom is None:
                g = self.embed_geometry(rgb_latents_nthwc, depth_latents_nthwc, opacity_nthwc, mask_nthwc)
                mx.eval(g)
                cache.ctrl_geom = g
            c_state = cache.ctrl_geom
            if cache.ctrl_text_emb is None:
                te = self.context_proj(context)
                mx.eval(te)
                cache.ctrl_text_emb = te
            ctrl_ctx = cache.ctrl_text_emb
        else:
            c_state = self.embed_geometry(rgb_latents_nthwc, depth_latents_nthwc, opacity_nthwc, mask_nthwc)
            ctrl_ctx = self.context_proj(context)
        x_proj = self.backbone_input_proj(x_backbone)
        ctrl_tmod = self.timestep_proj(t_mod)
        hints: list[mx.array] = []
        for idx, block in enumerate(self.control_blocks):
            pkv = prefix_list[idx] if prefix_list else None
            hint, c_state = block.forward_control(
                c_state, x_proj, ctrl_ctx, ctrl_tmod, cos, sin, segments,
                camera_tokens=camera_tokens, prefix_kv=pkv, capture_kv=capture_list,
                cache=cache, cache_idx=idx, ctx_tokens=ctx_tokens,
            )
            mx.eval(hint, c_state)
            hints.append(hint)
        return hints


class ImageMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.norm0 = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, in_dim, bias=True)
        self.fc2 = nn.Linear(in_dim, out_dim, bias=True)
        self.norm1 = nn.LayerNorm(out_dim)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.norm0(x)
        x = self.fc1(x)
        x = nn.gelu(x)
        x = self.fc2(x)
        return self.norm1(x)


class PDDHead(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: tuple[int, int, int], intervals: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.out_features = out_dim * math.prod(patch_size)
        self.intervals = intervals
        self.norm = LayerNormF32(dim, eps=eps, affine=False)
        self.modulation = mx.zeros((1, 2, dim))
        # Stored in `[intervals, out_features, dim]` for clean slice-weighted averaging
        self.pdd_weight = mx.zeros((intervals, self.out_features, dim))
        self.pdd_bias = mx.zeros((intervals, self.out_features))

    def __call__(
        self,
        x: mx.array,
        t_tokens: mx.array,
        mix: np.ndarray,
        segments: tuple[tuple[int, int, int], ...],
    ) -> mx.array:
        # t_tokens: [B, C, D] -> expand axis 2 to [B, C, 1, D] for _modulate_segments
        hidden = self.norm(x)
        bm = self.modulation.astype(t_tokens.dtype)
        parts = []
        for start, end, idx in segments:
            cond = bm + t_tokens[:, idx : idx + 1]  # [B, 2, D]
            shift = cond[:, 0:1]
            scale = cond[:, 1:2]
            parts.append(hidden[:, start:end] * (1 + scale) + shift)
        hidden = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
        mix_mx = mx.array(mix.reshape(1, self.intervals), dtype=self.pdd_weight.dtype)
        # Weighted average across active 32-interval slice for crisp 4-step speed
        nz = np.nonzero(mix[0])[0]
        start, end = int(nz[0]), int(nz[-1]) + 1
        w_slice = self.pdd_weight[start:end]
        b_slice = self.pdd_bias[start:end]
        m_slice = mix_mx[0, start:end].reshape(-1, 1, 1)
        w = mx.sum(w_slice * m_slice, axis=0)  # [out_features, dim]
        b = mx.sum(b_slice * mix_mx[0, start:end].reshape(-1, 1), axis=0)  # [out_features]
        return mx.matmul(hidden, w.T.astype(hidden.dtype)) + b.astype(hidden.dtype)


class WorldVerseARModelMLX(nn.Module):
    """Complete WorldVerse-AR denoiser (DiT + ControlBranch + PDD Head + RankRoPE)."""

    def __init__(self, cfg: WorldVerseARConfig):
        super().__init__()
        self.cfg = cfg
        dc = cfg.dit
        self.dim = dc.dim
        self.freq_dim = dc.freq_dim
        self.patch_size = dc.patch_size
        self.patch_embedding = nn.Conv2d(dc.in_dim, dc.dim, kernel_size=dc.patch_size[1:], stride=dc.patch_size[1:], bias=True)
        self.text_fc1 = nn.Linear(dc.text_dim, dc.dim, bias=True)
        self.text_fc2 = nn.Linear(dc.dim, dc.dim, bias=True)
        self.time_fc1 = nn.Linear(dc.freq_dim, dc.dim, bias=True)
        self.time_fc2 = nn.Linear(dc.dim, dc.dim, bias=True)
        self.time_proj = nn.Linear(dc.dim, dc.dim * 6, bias=True)
        self.img_emb = ImageMLP(1280, dc.dim)
        self.blocks = [
            DiTBlock(
                dc.has_image_input, dc.dim, dc.num_heads, dc.ffn_dim,
                camera_token_dim=cfg.camera.token_dim, eps=dc.eps,
            )
            for _ in range(dc.num_layers)
        ]
        self.head = PDDHead(dc.dim, dc.out_dim, dc.patch_size, cfg.pdd.num_intervals, eps=dc.eps)
        self.control_branch = RenderingControlBranchMLX(cfg.control, dc, cfg.camera.token_dim)
        self.dit_rope = RankRoPE(cfg.rank_rope.backbone_quotas, dc.dim // dc.num_heads)
        self.ctrl_rope = RankRoPE(cfg.rank_rope.control_branch_quotas, cfg.control.dim // cfg.control.num_heads)

    def _encode_context(self, text_ctx: mx.array, clip_feat: mx.array, cache: ARCache | None) -> mx.array:
        if cache is not None and cache.condition_cache:
            if cache.text_emb is None:
                te = self.text_fc2(nn.gelu_approx(self.text_fc1(text_ctx)))
                mx.eval(te)
                cache.text_emb = te
            if cache.img_emb is None:
                ie = self.img_emb(clip_feat)
                mx.eval(ie)
                cache.img_emb = ie
            return mx.concatenate([cache.img_emb, cache.text_emb], axis=1)
        te = self.text_fc2(nn.gelu_approx(self.text_fc1(text_ctx)))
        ie = self.img_emb(clip_feat)
        return mx.concatenate([ie, te], axis=1)

    def _time_mod(self, timestep_val: float, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
        # Class 0: t=0 (clean), Class 1: active chunk timestep
        ts = np.array([0.0, float(timestep_val)], dtype=np.float64)
        feats = sinusoidal_embedding_1d(self.freq_dim, ts).astype(dtype)
        t_tok = self.time_fc2(nn.silu(self.time_fc1(feats)))  # [2, dim]
        t_mod = self.time_proj(nn.silu(t_tok)).reshape(1, 2, 6, self.dim)
        return t_tok.reshape(1, 2, self.dim), t_mod

    def patchify(self, lat_cat_nthwc: mx.array) -> tuple[mx.array, int, int, int]:
        b, f, lh, lw, c = lat_cat_nthwc.shape
        out = self.patch_embedding(lat_cat_nthwc.reshape(b * f, lh, lw, c))
        ph, pw = out.shape[1], out.shape[2]
        return out.reshape(b, f * ph * pw, self.dim), f, ph, pw

    def unpatchify(self, tokens: mx.array, f: int, ph: int, pw: int) -> mx.array:
        b = tokens.shape[0]
        pt, py, px = self.patch_size
        c = self.cfg.dit.out_dim
        x = tokens.reshape(b, f, ph, pw, pt, py, px, c)
        x = x.transpose(0, 1, 4, 2, 5, 3, 6, 7)
        return x.reshape(b, f * pt, ph * py, pw * px, c)

    def prefill_references_only(
        self,
        ref_latents_nthwc: mx.array,
        ref_i2v_cond_nthwc: mx.array,
        text_ctx: mx.array,
        clip_feat: mx.array,
        ref_cam_tokens: mx.array,
        ref_cos: mx.array,
        ref_sin: mx.array,
        cache: ARCache,
    ) -> None:
        """Prefill ONLY Reference tokens into `cache.dit_prefix` (chunk 0)."""
        ctx = self._encode_context(text_ctx, clip_feat, cache)
        lat_cat = mx.concatenate([ref_latents_nthwc, ref_i2v_cond_nthwc], axis=-1)
        x, f, ph, pw = self.patchify(lat_cat)
        n_tok = x.shape[1]
        t_tok, t_mod = self._time_mod(0.0, x.dtype)
        segments = ((0, n_tok, 0),)
        capture: list[JointKVEntry] = []
        for idx, block in enumerate(self.blocks):
            x = block(
                x, ctx, t_mod, ref_cos, ref_sin, segments,
                camera_tokens=ref_cam_tokens, capture_kv=capture,
                cache=cache, cache_tag="dit", cache_idx=idx, ref_tokens=n_tok,
            )
            mx.eval(x)
        cache.dit_prefix = capture
        cache.ctrl_prefix = []

    def prefill_context(
        self,
        ref_latents_nthwc: mx.array | None,
        hist_latents_nthwc: mx.array,
        i2v_cond_nthwc: mx.array,
        text_ctx: mx.array,
        clip_feat: mx.array,
        dit_cam_tokens: mx.array,
        ctrl_cam_tokens: mx.array,
        dit_cos: mx.array,
        dit_sin: mx.array,
        ctrl_cos: mx.array,
        ctrl_sin: mx.array,
        hist_rgb_lat: mx.array,
        hist_depth_lat: mx.array,
        hist_opacity: mx.array,
        hist_mask: mx.array,
        cache: ARCache,
    ) -> None:
        """Prefill clean [References + Sink/Tail History] jointly into `dit_prefix` & `ctrl_prefix`."""
        ctx = self._encode_context(text_ctx, clip_feat, cache)
        lat_in = (
            hist_latents_nthwc
            if ref_latents_nthwc is None
            else mx.concatenate([ref_latents_nthwc, hist_latents_nthwc], axis=1)
        )
        lat_cat = mx.concatenate([lat_in, i2v_cond_nthwc], axis=-1)
        x, f, ph, pw = self.patchify(lat_cat)
        ref_f = 0 if ref_latents_nthwc is None else ref_latents_nthwc.shape[1]
        ref_tok = ref_f * ph * pw
        hist_tok = (f - ref_f) * ph * pw
        t_tok, t_mod = self._time_mod(0.0, x.dtype)
        segments = ((0, ref_tok, 0), (ref_tok, ref_tok + hist_tok, 0)) if ref_tok else ((0, hist_tok, 0),)
        ctrl_segments = ((0, hist_tok, 0),)
        ctrl_capture: list[JointKVEntry] = []
        hints = self.control_branch(
            x[:, ref_tok:], hist_rgb_lat, hist_depth_lat, hist_opacity, hist_mask,
            ctx, t_mod, ctrl_cos, ctrl_sin, ctrl_segments,
            camera_tokens=ctrl_cam_tokens, capture_list=ctrl_capture, cache=cache,
        )
        dit_capture: list[JointKVEntry] = []
        layer_map = self.control_branch.layer_map
        for idx, block in enumerate(self.blocks):
            x = block(
                x, ctx, t_mod, dit_cos, dit_sin, segments,
                camera_tokens=dit_cam_tokens, capture_kv=dit_capture,
                cache=cache, cache_tag="dit", cache_idx=idx, ref_tokens=ref_tok, ctx_tokens=hist_tok,
            )
            if idx in layer_map:
                res_hint = hints[layer_map[idx]]
                if ref_tok:
                    x = mx.concatenate([x[:, :ref_tok], x[:, ref_tok:] + res_hint], axis=1)
                else:
                    x = x + res_hint
            mx.eval(x)
        cache.dit_prefix = dit_capture
        cache.ctrl_prefix = ctrl_capture

    def denoise_step(
        self,
        cur_latents_nthwc: mx.array,
        cur_i2v_cond_nthwc: mx.array,
        timestep_val: float,
        mix: np.ndarray,
        text_ctx: mx.array,
        clip_feat: mx.array,
        cur_cam_tokens: mx.array,
        dit_cos: mx.array,
        dit_sin: mx.array,
        ctrl_cos: mx.array,
        ctrl_sin: mx.array,
        cur_rgb_lat: mx.array,
        cur_depth_lat: mx.array,
        cur_opacity: mx.array,
        cur_mask: mx.array,
        cache: ARCache,
        control_scale: float = 1.0,
    ) -> mx.array:
        """Predict velocity for the active chunk reusing cached prefix K/V and conditions."""
        ctx = self._encode_context(text_ctx, clip_feat, cache)
        lat_cat = mx.concatenate([cur_latents_nthwc, cur_i2v_cond_nthwc], axis=-1)
        x, f, ph, pw = self.patchify(lat_cat)
        n_tok = x.shape[1]
        t_tok, t_mod = self._time_mod(timestep_val, x.dtype)
        segments = ((0, n_tok, 1),)
        ctrl_prefix = cache.ctrl_prefix if cache.ctrl_prefix else None
        hints = self.control_branch(
            x, cur_rgb_lat, cur_depth_lat, cur_opacity, cur_mask,
            ctx, t_mod, ctrl_cos, ctrl_sin, segments,
            camera_tokens=cur_cam_tokens, prefix_list=ctrl_prefix, cache=cache,
        )
        layer_map = self.control_branch.layer_map
        for idx, block in enumerate(self.blocks):
            pkv = cache.dit_prefix[idx] if cache.dit_prefix else None
            x = block(
                x, ctx, t_mod, dit_cos, dit_sin, segments,
                camera_tokens=cur_cam_tokens, prefix_kv=pkv,
                cache=cache, cache_tag="dit", cache_idx=idx,
            )
            if idx in layer_map:
                x = x + hints[layer_map[idx]] * control_scale
            mx.eval(x)
        vel_tokens = self.head(x, t_tok, mix, segments)
        return self.unpatchify(vel_tokens, f, ph, pw)


    def denoise_step_uncached(
        self,
        ref_latents_nthwc: mx.array | None,
        hist_latents_nthwc: mx.array | None,
        cur_latents_nthwc: mx.array,
        full_i2v_cond_nthwc: mx.array,
        timestep_val: float,
        mix: np.ndarray,
        text_ctx: mx.array,
        clip_feat: mx.array,
        dit_cam_tokens: mx.array,
        ctrl_cam_tokens: mx.array,
        dit_cos: mx.array,
        dit_sin: mx.array,
        ctrl_cos: mx.array,
        ctrl_sin: mx.array,
        win_rgb_lat: mx.array,
        win_depth_lat: mx.array,
        win_opacity: mx.array,
        win_mask: mx.array,
        cache: ARCache,
        control_scale: float = 1.0,
    ) -> mx.array:
        """Low-RAM chunk-causal forward (no 40-layer persistent prefix KV buffer)."""
        ctx = self._encode_context(text_ctx, clip_feat, cache)
        parts = [p for p in (ref_latents_nthwc, hist_latents_nthwc, cur_latents_nthwc) if p is not None and p.shape[1] > 0]
        lat_in = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
        lat_cat = mx.concatenate([lat_in, full_i2v_cond_nthwc], axis=-1)
        x, f, ph, pw = self.patchify(lat_cat)
        ref_f = 0 if ref_latents_nthwc is None else ref_latents_nthwc.shape[1]
        hist_f = 0 if hist_latents_nthwc is None else hist_latents_nthwc.shape[1]
        cur_f = cur_latents_nthwc.shape[1]
        p_hw = ph * pw
        ref_tok = ref_f * p_hw
        hist_tok = hist_f * p_hw
        cur_tok = cur_f * p_hw
        t_tok, t_mod = self._time_mod(timestep_val, x.dtype)

        segs = []
        if ref_tok:
            segs.append((0, ref_tok, 0))
        if hist_tok:
            segs.append((ref_tok, ref_tok + hist_tok, 0))
        segs.append((ref_tok + hist_tok, ref_tok + hist_tok + cur_tok, 1))
        dit_segments = tuple(segs)
        ctrl_segments = ((0, hist_tok, 0), (hist_tok, hist_tok + cur_tok, 1)) if hist_tok else ((0, cur_tok, 1),)

        hints = self.control_branch(
            x[:, ref_tok:], win_rgb_lat, win_depth_lat, win_opacity, win_mask,
            ctx, t_mod, ctrl_cos, ctrl_sin, ctrl_segments,
            camera_tokens=ctrl_cam_tokens, cache=cache, ctx_tokens=hist_tok,
        )
        layer_map = self.control_branch.layer_map
        for idx, block in enumerate(self.blocks):
            x = block(
                x, ctx, t_mod, dit_cos, dit_sin, dit_segments,
                camera_tokens=dit_cam_tokens, cache=cache, cache_tag="dit", cache_idx=idx,
                ref_tokens=ref_tok, ctx_tokens=hist_tok,
            )
            if idx in layer_map:
                res_hint = hints[layer_map[idx]] * control_scale
                if ref_tok:
                    x = mx.concatenate([x[:, :ref_tok], x[:, ref_tok:] + res_hint], axis=1)
                else:
                    x = x + res_hint
            mx.eval(x)
        x_cur = x[:, ref_tok + hist_tok :]
        vel_tokens = self.head(x_cur, t_tok, mix, ((0, cur_tok, 1),))
        return self.unpatchify(vel_tokens, cur_f, ph, pw)


def should_quantize_linear(path: str, module: nn.Module) -> bool:
    """Quantize large DiT & ControlBlock Linear projections; keep embeddings, norms, PDD & camera projections crisp."""
    if not isinstance(module, nn.Linear):
        return False
    w = module.weight
    if w.ndim != 2 or w.shape[-1] % 64 != 0 or w.shape[0] < 512:
        return False
    # Keep tiny/sensitive heads & projections in bf16
    if any(skip in path for skip in ("camera_qk_proj", "before_proj", "after_proj", "time_fc", "time_proj", "head.")):
        return False
    return ("blocks." in path) or ("control_blocks." in path) or ("text_fc" in path)
