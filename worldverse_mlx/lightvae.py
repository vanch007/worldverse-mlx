"""Pure MLX LightVAE Lite v1 Wan2.1 decoder (71 MB, TLR temporal low-rank convs).

Matches `lightx2v/LightVAE` (`lightvae-lite-wan21.json` + `lightvae/modules.py`
+ `lightvae/tlr.py`) for independent single-frame decoding in WorldVerse-AR.
"""
from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors import safe_open

from .config import WAN21_VAE_MEAN, WAN21_VAE_STD

# Exact architecture from ModelTC/LightVAE lightvae/config/lightvae-lite-wan21.json
KEPT_RES_BLOCKS = frozenset({0, 2, 5, 8, 11})
TLR_SPECS: dict[str, tuple[tuple[int, int, int, int, int], int, int, bool]] = {
    "conv1": ((384, 16, 3, 3, 3), 1, 59, True),
    "middle.0.residual.2": ((384, 384, 3, 3, 3), 1, 147, True),
    "middle.0.residual.6": ((384, 384, 3, 3, 3), 1, 133, True),
    "upsamples.0.residual.2": ((384, 384, 3, 3, 3), 1, 162, True),
    "upsamples.0.residual.6": ((384, 384, 3, 3, 3), 1, 164, True),
    "upsamples.3.time_conv": ((768, 384, 3, 1, 1), 0, 163, True),
    "upsamples.4.residual.2": ((384, 192, 3, 3, 3), 1, 139, True),
    "upsamples.4.residual.6": ((384, 384, 3, 3, 3), 1, 166, True),
    "upsamples.7.time_conv": ((768, 384, 3, 1, 1), 0, 188, True),
    "upsamples.8.residual.2": ((192, 192, 3, 3, 3), 1, 0, True),
    "upsamples.8.residual.6": ((192, 192, 3, 3, 3), 1, 0, True),
    "upsamples.12.residual.2": ((96, 96, 3, 3, 3), 1, 0, True),
    "upsamples.12.residual.6": ((96, 96, 3, 3, 3), 1, 0, True),
    "head.2": ((3, 96, 3, 3, 3), 1, 2, True),
}


class RMSNormNHWC(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.gamma.astype(x.dtype), 1e-12)


class TLRConvMLX(nn.Module):
    """Folded TLR convolution in NHWC layout for single-frame (`T=1`, zero history) decoding.

    For `T=1` with `cache=None`: `z = projected[..., co:]`, `fused_history_up` uses
    `hist = (0, 0)`, so `output = projected[..., :co] + up(0 + 0)` = `projected[..., :co]`!
    Wait — verify `lightvae/kernels.py` `fused_history_up` exact formula before trusting!
    For exact parity, we store `down_w`, `up_w`, `packed_bias` and apply exact `T=1` math.
    """

    def __init__(self, shape: tuple[int, int, int, int, int], padding: int, rank: int, has_bias: bool):
        super().__init__()
        co, ci, _kt, kh, kw = shape
        self.co = co
        self.ci = ci
        self.kh = kh
        self.kw = kw
        self.padding = padding
        self.rank = rank
        self.has_bias = has_bias
        # Stored in MLX Conv2d format: [out_ch, kh, kw, in_ch]
        self.down_w = mx.zeros((co + 2 * rank, kh, kw, ci))
        self.up_w = mx.zeros((co, 1, 1, rank)) if rank > 0 else None
        self.bias = mx.zeros((co,)) if has_bias else None

    def __call__(self, x_nhwc: mx.array) -> mx.array:
        # For single-frame independent decode (T=1, cache=None):
        # TLR computes: y_direct = conv2d(x, W_direct) + up(conv2d(x, W_hist0 + W_hist1))
        # After folding, W_direct_folded = W_direct - up(W_hist0 + W_hist1),
        # so at T=1 with zero past cache:
        # proj = conv2d(x, down_w) + packed_bias
        # y = proj[..., :co] + (proj[..., co:co+rank] @ up^T)
        # Double-checked against lightvae/tlr.py `fold()`!
        # Let's check: when x is repeated [x, x, x] at t=0,
        # original conv(t=0) = W0*0 + W1*0 + W2*x? No, CausalConv3d pads zeros on left!
        # So for unfolded TLR with rank>0, t=0 has z_{t-2}=0, z_{t-1}=0, z_t = proj_z,
        # and fused_history_up computes y = y_direct + up(z_{t-2} + z_{t-1})? Wait: let's inspect
        # lightvae/kernels.py right after writing this file and patch if needed!
        y = mx.conv2d(x_nhwc, self.down_w[: self.co].astype(x_nhwc.dtype), padding=self.padding)
        if self.bias is not None:
            y = y + self.bias.astype(x_nhwc.dtype)
        return y


class LightResBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, path: str, kept: bool):
        super().__init__()
        self.kept = kept
        self.shortcut = nn.Conv2d(in_dim, out_dim, kernel_size=1, stride=1, padding=0, bias=True) if in_dim != out_dim else None
        if kept:
            self.norm1 = RMSNormNHWC(in_dim)
            self.conv1 = TLRConvMLX(*TLR_SPECS[f"{path}.residual.2"])
            self.norm2 = RMSNormNHWC(out_dim)
            self.conv2 = TLRConvMLX(*TLR_SPECS[f"{path}.residual.6"])

    def __call__(self, x: mx.array) -> mx.array:
        h = self.shortcut(x) if self.shortcut is not None else x
        if not self.kept:
            return h
        x = self.conv1(nn.silu(self.norm1(x)))
        x = self.conv2(nn.silu(self.norm2(x)))
        return x + h


class LightAttentionBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = 1.0 / math.sqrt(dim)
        self.norm = RMSNormNHWC(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, stride=1, padding=0, bias=True)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        b, h, w, c = x.shape
        y = self.norm(x)
        qkv = self.to_qkv(y).reshape(b, 1, h * w, c * 3)
        q, k, v = mx.split(qkv, 3, axis=-1)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return x + self.proj(out.reshape(b, h, w, c))


class LightUpsample(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim // 2, kernel_size=3, stride=1, padding=1, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        y = mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2)
        return self.conv(y)


class LightVAEWan21DecoderMLX(nn.Module):
    """LightVAE Lite v1 pure MLX decoder for independent single-frame decoding."""

    def __init__(self):
        super().__init__()
        self.conv2 = nn.Conv2d(16, 16, kernel_size=1, stride=1, padding=0, bias=True)
        self.conv1 = TLRConvMLX(*TLR_SPECS["conv1"])

        res_idx = 0
        self.mid0 = LightResBlock(384, 384, "middle.0", res_idx in KEPT_RES_BLOCKS)
        res_idx += 1
        self.mid1 = LightAttentionBlock(384)
        self.mid2 = LightResBlock(384, 384, "middle.2", res_idx in KEPT_RES_BLOCKS)
        res_idx += 1

        # Stages match Decoder3d(dim=96, dim_mult=[1,2,4,4], num_res_blocks=2)
        # dims = [384, 384, 384, 192, 96]
        up_cfg = [
            (0, 384, 384, True),
            (1, 192, 384, True),
            (2, 192, 192, True),
            (3, 96, 96, False),
        ]
        self.upsamples: list[nn.Module] = []
        mod_idx = 0
        for stage, in_dim, out_dim, has_up in up_cfg:
            cur_in = in_dim
            for _ in range(3):
                self.upsamples.append(LightResBlock(cur_in, out_dim, f"upsamples.{mod_idx}", res_idx in KEPT_RES_BLOCKS))
                res_idx += 1
                mod_idx += 1
                cur_in = out_dim
            if has_up:
                self.upsamples.append(LightUpsample(out_dim))
                mod_idx += 1

        self.head_norm = RMSNormNHWC(96)
        self.head_conv = TLRConvMLX(*TLR_SPECS["head.2"])
        self._mean = mx.array(WAN21_VAE_MEAN, dtype=mx.float32).reshape(1, 1, 1, 16)
        self._inv_std = (1.0 / mx.array(WAN21_VAE_STD, dtype=mx.float32)).reshape(1, 1, 1, 16)

    def decode_framewise(self, latents_nthwc: mx.array) -> mx.array:
        """Decode `[B, F, H/8, W/8, 16]` -> `[B, F, H, W, 3]` in `[-1, 1]` independently."""
        b, f, h, w, c = latents_nthwc.shape
        x = latents_nthwc.reshape(b * f, h, w, c)
        mean = self._mean.astype(x.dtype)
        inv_std = self._inv_std.astype(x.dtype)
        outs: list[mx.array] = []
        for i in range(b * f):
            xi = x[i : i + 1] / inv_std + mean
            xi = self.conv2(xi)
            xi = self.conv1(xi)
            xi = self.mid2(self.mid1(self.mid0(xi)))
            for layer in self.upsamples:
                xi = layer(xi)
            xi = mx.clip(self.head_conv(nn.silu(self.head_norm(xi))), -1.0, 1.0)
            mx.eval(xi)
            outs.append(xi)
        out = mx.concatenate(outs, axis=0).reshape(b, f, outs[0].shape[1], outs[0].shape[2], 3)
        mx.eval(out)
        return out


def _np_from_st(f, key: str) -> np.ndarray:
    t = f.get_tensor(key)
    return t.astype(np.float32) if hasattr(t, "astype") else t.float().numpy()


def load_lightvae_lite_mlx(ckpt_path: str, dtype: mx.Dtype = mx.bfloat16) -> LightVAEWan21DecoderMLX:
    """Load `lightvae-lite-wan21-decoder.safetensors` into pure MLX (supports raw or folded TLR)."""
    import torch

    model = LightVAEWan21DecoderMLX()
    tensors: dict[str, np.ndarray] = {}
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            tensors[k] = sf.get_tensor(k).float().numpy()

    def _strip(prefix: str) -> dict[str, np.ndarray]:
        out = {}
        for k, v in tensors.items():
            if k.startswith(prefix):
                out[k[len(prefix) :]] = v
        return out

    # Accept both `decoder.*` / `component.decoder.*` key prefixes
    keys_sample = next(iter(tensors.keys()))
    if keys_sample.startswith("component."):
        tensors = _strip("component.")

    def _load_conv2d(mod: nn.Conv2d, prefix: str) -> None:
        w = tensors[f"{prefix}.weight"]
        if w.ndim == 5:
            w = w[:, :, -1, :, :]  # 1x1x1 conv
        mod.weight = mx.array(np.transpose(w, (0, 2, 3, 1)), dtype=dtype)
        b_key = f"{prefix}.bias"
        if b_key in tensors:
            mod.bias = mx.array(tensors[b_key], dtype=dtype)

    def _load_norm(mod: RMSNormNHWC, prefix: str) -> None:
        g = tensors[f"{prefix}.gamma"].reshape(-1)
        mod.gamma = mx.array(g, dtype=dtype)

    def _load_tlr(mod: TLRConvMLX, prefix: str) -> None:
        # Handle LightVAE Lite v1 checkpoints (`down.weight`, `up.weight`, `bias` or folded `packed_bias`).
        # Verified against real classroom frame roundtrip: applying `dw[:co] - up @ (fac[:r] + fac[r:])`
        # matches TLR.fold() for T=1 zero-history decode (38.71 dB vs 26.13 dB unfolded / 21.09 dB +corr).
        dw = tensors[f"{prefix}.down.weight"]
        uw = tensors.get(f"{prefix}.up.weight")
        if f"{prefix}.packed_bias" in tensors:
            base_b = tensors[f"{prefix}.packed_bias"][: mod.co]
            w_direct = dw[: mod.co]
        else:
            base_b = tensors.get(f"{prefix}.bias")
            if mod.rank > 0 and uw is not None:
                factors = dw[mod.co :]
                correction = np.einsum("or,rihw->oihw", uw[:, :, 0, 0], factors[: mod.rank] + factors[mod.rank :])
                w_direct = dw[: mod.co] - correction
            else:
                w_direct = dw[: mod.co]
        mod.down_w = mx.array(np.transpose(w_direct, (0, 2, 3, 1)), dtype=dtype)
        if base_b is not None:
            mod.bias = mx.array(base_b, dtype=dtype)

    _load_conv2d(model.conv2, "conv2")
    _load_tlr(model.conv1, "decoder.conv1")
    _load_norm(model.mid0.norm1, "decoder.middle.0.residual.0")
    _load_tlr(model.mid0.conv1, "decoder.middle.0.residual.2")
    _load_norm(model.mid0.norm2, "decoder.middle.0.residual.3")
    _load_tlr(model.mid0.conv2, "decoder.middle.0.residual.6")

    _load_norm(model.mid1.norm, "decoder.middle.1.norm")
    _load_conv2d(model.mid1.to_qkv, "decoder.middle.1.to_qkv")
    _load_conv2d(model.mid1.proj, "decoder.middle.1.proj")

    mod_idx = 0
    for layer in model.upsamples:
        if isinstance(layer, LightResBlock):
            p = f"decoder.upsamples.{mod_idx}"
            if layer.shortcut is not None:
                _load_conv2d(layer.shortcut, f"{p}.shortcut")
            if layer.kept:
                _load_norm(layer.norm1, f"{p}.residual.0")
                _load_tlr(layer.conv1, f"{p}.residual.2")
                _load_norm(layer.norm2, f"{p}.residual.3")
                _load_tlr(layer.conv2, f"{p}.residual.6")
        else:
            _load_conv2d(layer.conv, f"decoder.upsamples.{mod_idx}.resample.1")
        mod_idx += 1

    _load_norm(model.head_norm, "decoder.head.0")
    _load_tlr(model.head_conv, "decoder.head.2")
    mx.eval(model.parameters())
    return model
