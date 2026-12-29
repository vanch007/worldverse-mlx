"""Pure MLX Wan2.1 16-channel Causal 3D Video VAE (framewise independent mode).

Matches `worldverse/models/wan_vae.py` (`encode_framewise` & `decode_framewise`)
where each frame is encoded/decoded independently with clean causal state.
Adapted from `vanast-mlx/vanast_mlx/vae.py` (NTHWC layout on Apple Silicon Metal).
"""
from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from .config import WAN21_VAE_MEAN, WAN21_VAE_STD, Wan21VAEConfig


class CausalConv3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
    ):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride, stride)
        self.kernel_size = kernel_size
        self.stride = stride
        kt, kh, kw = kernel_size
        self.history = kt - 1
        self.pad_h = kh // 2
        self.pad_w = kw // 2
        self.conv = nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            bias=True,
        )
        self._past: mx.array | None = None

    def reset_cache(self) -> None:
        self._past = None

    def __call__(self, x: mx.array) -> mx.array:
        if self.history > 0:
            if self._past is None:
                self._past = mx.repeat(mx.zeros_like(x[:, :1]), self.history, axis=1)
            x = mx.concatenate([self._past, x], axis=1)
            self._past = x[:, -self.history :]

        kt, kh, kw = self.kernel_size
        st, sh, sw = self.stride
        w = self.conv.weight
        bias = self.conv.bias

        if kt == 1 and kh == 1 and kw == 1 and st == 1 and sh == 1 and sw == 1:
            out = mx.matmul(x, w[:, 0, 0, 0, :].T)
            return out + bias if bias is not None else out

        b_sz, t_in, h, w_sz, c_in = x.shape
        t_out = (t_in - kt) // st + 1

        if kh == 1 and kw == 1 and sh == 1 and sw == 1:
            out = None
            for dt in range(kt):
                sl = x[:, dt : dt + t_out * st : st]
                term = mx.matmul(sl, w[:, dt, 0, 0, :].T)
                out = term if out is None else (out + term)
            return out + bias if bias is not None else out

        if sh == 1 and sw == 1:
            out = None
            for dt in range(kt):
                sl = x[:, dt : dt + t_out * st : st].reshape(b_sz * t_out, h, w_sz, c_in)
                term = mx.conv2d(sl, w[:, dt], stride=(sh, sw), padding=(self.pad_h, self.pad_w))
                out = term if out is None else (out + term)
            if bias is not None:
                out = out + bias
            return out.reshape(b_sz, t_out, out.shape[1], out.shape[2], out.shape[3])

        if self.pad_h > 0 or self.pad_w > 0:
            x = mx.pad(x, [(0, 0), (0, 0), (self.pad_h, self.pad_h), (self.pad_w, self.pad_w), (0, 0)])
        return self.conv(x)


class RMSNormChannelLast(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.gamma = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.gamma.astype(x.dtype), 1e-12)


class ResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.norm1 = RMSNormChannelLast(in_dim)
        self.conv1 = CausalConv3d(in_dim, out_dim, 3)
        self.norm2 = RMSNormChannelLast(out_dim)
        self.conv2 = CausalConv3d(out_dim, out_dim, 3)
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else None

    def __call__(self, x: mx.array) -> mx.array:
        h = self.shortcut(x) if self.shortcut is not None else x
        x = self.conv1(nn.silu(self.norm1(x)))
        x = self.conv2(nn.silu(self.norm2(x)))
        return x + h


class AttentionBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = 1.0 / math.sqrt(dim)
        self.norm = RMSNormChannelLast(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, stride=1, padding=0, bias=True)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        b, t, h, w, c = x.shape
        y = self.norm(x.reshape(b * t, h, w, c))
        qkv = self.to_qkv(y).reshape(b * t, 1, h * w, c * 3)
        q, k, v = mx.split(qkv, 3, axis=-1)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return x + self.proj(out.reshape(b * t, h, w, c)).reshape(b, t, h, w, c)


class Downsample(nn.Module):
    def __init__(self, dim: int, temporal: bool):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, kernel_size=3, stride=2, padding=0, bias=True)
        self.time_conv = (
            nn.Conv3d(dim, dim, kernel_size=(3, 1, 1), stride=(2, 1, 1), padding=0, bias=True) if temporal else None
        )
        self._past: mx.array | None = None

    def reset_cache(self) -> None:
        self._past = None

    def __call__(self, x: mx.array) -> mx.array:
        b, t, h, w, c = x.shape
        y = mx.pad(x.reshape(b * t, h, w, c), [(0, 0), (0, 1), (0, 1), (0, 0)])
        y = self.conv(y)
        x = y.reshape(b, t, y.shape[1], y.shape[2], c)
        if self.time_conv is not None:
            past = self._past
            self._past = x[:, -1:]
            if past is not None:
                xt = mx.concatenate([past, x], axis=1)
                wt = self.time_conv.weight
                t_out = (xt.shape[1] - 3) // 2 + 1
                out = None
                for dt in range(3):
                    sl = xt[:, dt : dt + t_out * 2 : 2]
                    term = mx.matmul(sl, wt[:, dt, 0, 0, :].T)
                    out = term if out is None else (out + term)
                x = out + self.time_conv.bias if self.time_conv.bias is not None else out
        return x


class Upsample(nn.Module):
    def __init__(self, dim: int, temporal: bool):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim // 2, kernel_size=3, stride=1, padding=1, bias=True)
        self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1)) if temporal else None
        self._past: bool = False

    def reset_cache(self) -> None:
        self._past = False
        if self.time_conv is not None:
            self.time_conv.reset_cache()

    def __call__(self, x: mx.array) -> mx.array:
        if self.time_conv is not None:
            if not self._past:
                self._past = True
            else:
                b, t, h, w, c = x.shape
                xc = self.time_conv(x)
                x = xc.reshape(b, t, h, w, 2, c).transpose(0, 1, 4, 2, 3, 5).reshape(b, t * 2, h, w, c)
        b, t, h, w, c = x.shape
        y = x.reshape(b * t, h, w, c)
        y = mx.repeat(mx.repeat(y, 2, axis=1), 2, axis=2)
        y = self.conv(y)
        return y.reshape(b, t, y.shape[1], y.shape[2], y.shape[3])


class Encoder(nn.Module):
    def __init__(self, widths: tuple[int, ...] = (96, 192, 384, 384), latent_channels: int = 16):
        super().__init__()
        self.conv1 = CausalConv3d(3, widths[0], 3)
        downsamples: list[nn.Module] = []
        in_dim = widths[0]
        for i, dim in enumerate(widths):
            downsamples.append(ResidualBlock(in_dim, dim))
            downsamples.append(ResidualBlock(dim, dim))
            if i < 3:
                downsamples.append(Downsample(dim, temporal=(i > 0)))
            in_dim = dim
        self.downsamples = downsamples
        self.middle = [ResidualBlock(in_dim, in_dim), AttentionBlock(in_dim), ResidualBlock(in_dim, in_dim)]
        self.head_norm = RMSNormChannelLast(in_dim)
        self.head_conv = CausalConv3d(in_dim, latent_channels * 2, 3)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.conv1(x)
        for layer in self.downsamples:
            x = layer(x)
        for layer in self.middle:
            x = layer(x)
        return self.head_conv(nn.silu(self.head_norm(x)))


class Decoder(nn.Module):
    def __init__(self, widths: tuple[int, ...] = (96, 192, 384, 384), latent_channels: int = 16):
        super().__init__()
        in_dim = widths[-1]
        self.conv1 = CausalConv3d(latent_channels, in_dim, 3)
        self.middle = [ResidualBlock(in_dim, in_dim), AttentionBlock(in_dim), ResidualBlock(in_dim, in_dim)]
        upsamples: list[nn.Module] = []
        for i, dim in enumerate(reversed(widths)):
            upsamples.append(ResidualBlock(in_dim, dim))
            upsamples.append(ResidualBlock(dim, dim))
            upsamples.append(ResidualBlock(dim, dim))
            if i < 3:
                upsamples.append(Upsample(dim, temporal=(i < 2)))
                in_dim = dim // 2
        self.upsamples = upsamples
        self.head_norm = RMSNormChannelLast(widths[0])
        self.head_conv = CausalConv3d(widths[0], 3, 3)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.conv1(x)
        for layer in self.middle:
            x = layer(x)
        for layer in self.upsamples:
            x = layer(x)
        return self.head_conv(nn.silu(self.head_norm(x)))


class Wan21VideoVAE(nn.Module):
    """Framewise independent Wan2.1 16-ch VAE matching WorldVerse (`encode_framewise` / `decode_framewise`)."""

    def __init__(self, config: Wan21VAEConfig = Wan21VAEConfig()):
        super().__init__()
        self.config = config
        self.encoder = Encoder(config.widths, config.latent_channels)
        self.conv1 = CausalConv3d(config.latent_channels * 2, config.latent_channels * 2, 1)
        self.conv2 = CausalConv3d(config.latent_channels, config.latent_channels, 1)
        self.decoder = Decoder(config.widths, config.latent_channels)
        self._mean = mx.array(WAN21_VAE_MEAN, dtype=mx.float32).reshape(1, 1, 1, 1, config.latent_channels)
        self._inv_std = (1.0 / mx.array(WAN21_VAE_STD, dtype=mx.float32)).reshape(1, 1, 1, 1, config.latent_channels)

    def _reset_caches(self, module: nn.Module) -> None:
        for _, m in module.named_modules():
            if hasattr(m, "reset_cache"):
                m.reset_cache()

    def encode_framewise(self, frames_nthwc: mx.array) -> mx.array:
        """Encode `[B, F, H, W, 3]` in `[-1, 1]` -> `[B, F, H/8, W/8, 16]` independently per frame."""
        b, f, h, w, c = frames_nthwc.shape
        parts: list[mx.array] = []
        mean = self._mean.astype(frames_nthwc.dtype)
        inv_std = self._inv_std.astype(frames_nthwc.dtype)
        for i in range(f):
            self._reset_caches(self.encoder)
            self.conv1.reset_cache()
            lat = self.encoder(frames_nthwc[:, i : i + 1])
            moments = self.conv1(lat)
            mu, _ = mx.split(moments, 2, axis=-1)
            out_i = (mu - mean) * inv_std
            mx.eval(out_i)
            parts.append(out_i)
        self._reset_caches(self.encoder)
        return mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]

    def decode_framewise(self, latents_nthwc: mx.array) -> mx.array:
        """Decode `[B, F, H/8, W/8, 16]` -> `[B, F, H, W, 3]` in `[-1, 1]` independently per frame."""
        f = latents_nthwc.shape[1]
        parts: list[mx.array] = []
        mean = self._mean.astype(latents_nthwc.dtype)
        inv_std = self._inv_std.astype(latents_nthwc.dtype)
        for i in range(f):
            self._reset_caches(self.decoder)
            self.conv2.reset_cache()
            z = self.conv2(latents_nthwc[:, i : i + 1] / inv_std + mean)
            out_i = mx.clip(self.decoder(z), -1.0, 1.0)
            mx.eval(out_i)
            parts.append(out_i)
        self._reset_caches(self.decoder)
        return mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
