"""Pure MLX OpenCLIP ViT-H/14 vision encoder (Wan2.1-I2V, 31-block output)."""
from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


class CLIPSelfAttention(nn.Module):
    def __init__(self, dim: int = 1280, num_heads: int = 16):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.to_qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        b, l, _ = x.shape
        q, k, v = mx.split(self.to_qkv(x), 3, axis=-1)
        q = q.reshape(b, l, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, l, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, l, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.proj(out.transpose(0, 2, 1, 3).reshape(b, l, -1))


class CLIPAttentionBlock(nn.Module):
    def __init__(self, dim: int = 1280, mlp_ratio: int = 4, num_heads: int = 16, eps: float = 1e-5):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.attn = CLIPSelfAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.fc1 = nn.Linear(dim, dim * mlp_ratio, bias=True)
        self.fc2 = nn.Linear(dim * mlp_ratio, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attn(self.norm1(x))
        x = x + self.fc2(nn.gelu(self.fc1(self.norm2(x))))
        return x


class OpenCLIPViTH14MLX(nn.Module):
    """Matches `clip_vision.safetensors` (`visual.*`) returning `[B, 257, 1280]` from block 30."""

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 14,
        dim: int = 1280,
        mlp_ratio: int = 4,
        num_heads: int = 16,
        num_layers: int = 32,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.image_size = image_size
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_embedding = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.cls_embedding = mx.zeros((1, 1, dim))
        self.pos_embedding = mx.zeros((1, self.num_patches + 1, dim))
        self.pre_norm = nn.LayerNorm(dim, eps=eps)
        self.transformer = [CLIPAttentionBlock(dim, mlp_ratio, num_heads, eps) for _ in range(num_layers)]

    def __call__(self, pixel_values_nhwc: mx.array, use_31_block: bool = True) -> mx.array:
        b = pixel_values_nhwc.shape[0]
        x = self.patch_embedding(pixel_values_nhwc)
        x = x.reshape(b, -1, x.shape[-1])
        cls = mx.broadcast_to(self.cls_embedding.astype(x.dtype), (b, 1, x.shape[-1]))
        x = mx.concatenate([cls, x], axis=1)
        x = x + self.pos_embedding.astype(x.dtype)
        x = self.pre_norm(x)
        blocks = self.transformer[:-1] if use_31_block else self.transformer
        for block in blocks:
            x = block(x)
        return x

    def encode_image_hwc_uint8(self, image_hwc: np.ndarray, dtype: mx.Dtype = mx.bfloat16) -> mx.array:
        """Resize [H, W, 3] uint8 RGB -> 224x224 bicubic, normalize, encode -> `[1, 257, 1280]`."""
        pil = Image.fromarray(image_hwc).convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BICUBIC
        )
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        arr = (arr - CLIP_MEAN[None, None, :]) / CLIP_STD[None, None, :]
        x = mx.array(arr[None], dtype=dtype)
        out = self(x, use_31_block=True)
        mx.eval(out)
        return out
