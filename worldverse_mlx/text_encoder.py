"""Pure MLX UMT5-XXL text encoder with zero-copy BF16 safetensors block streaming.

Adapted from `vanast-mlx/vanast_mlx/text_encoder.py` (zero PyTorch at runtime).
Differs from Vanast in one critical detail: WorldVerse keeps `[B, 512, 4096]`
with zero-padded positions after `seq_len` (matching `WorldVerse_PromptEmbedder`).
"""
from __future__ import annotations

import json
import math
import mmap
import struct
from pathlib import Path
from typing import Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

from .config import UMT5Config

_SAFETENSORS_DTYPES: dict[str, tuple[np.dtype, mx.Dtype | None]] = {
    "BF16": (np.uint16, mx.bfloat16),
    "F16": (np.float16, mx.float16),
    "F32": (np.float32, mx.float32),
    "I32": (np.int32, mx.int32),
    "I64": (np.int64, mx.int64),
}


class SafetensorsMmapReader:
    """Minimal zero-PyTorch mmap reader for BF16/FP16/FP32 safetensors files."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fp = open(self.path, "rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        header_len = struct.unpack("<Q", self._mm[:8])[0]
        self._data_offset = 8 + header_len
        header = json.loads(self._mm[8 : self._data_offset].decode("utf-8"))
        self.metadata = header.pop("__metadata__", None)
        self.tensors: dict[str, dict] = header

    def keys(self) -> list[str]:
        return list(self.tensors.keys())

    def get(self, name: str) -> mx.array:
        info = self.tensors[name]
        dtype_tag = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        np_dtype, mx_dtype = _SAFETENSORS_DTYPES[dtype_tag]
        buf = np.frombuffer(
            self._mm, dtype=np_dtype, count=(end - start) // np_dtype().itemsize, offset=self._data_offset + start
        )
        arr = mx.array(buf.copy()).reshape(shape)
        if dtype_tag == "BF16":
            arr = arr.view(mx.bfloat16)
        elif mx_dtype is not None and arr.dtype != mx_dtype:
            arr = arr.astype(mx_dtype)
        return arr

    def get_rows(self, name: str, row_indices: Sequence[int]) -> mx.array:
        info = self.tensors[name]
        dtype_tag = info["dtype"]
        rows, cols = info["shape"]
        start, _ = info["data_offsets"]
        np_dtype, mx_dtype = _SAFETENSORS_DTYPES[dtype_tag]
        row_bytes = cols * np_dtype().itemsize
        out = np.empty((len(row_indices), cols), dtype=np_dtype)
        for i, r in enumerate(row_indices):
            if r < 0 or r >= rows:
                raise IndexError(f"Token id {r} out of range for {name} ({rows} rows)")
            off = self._data_offset + start + int(r) * row_bytes
            out[i] = np.frombuffer(self._mm, dtype=np_dtype, count=cols, offset=off)
        arr = mx.array(out)
        if dtype_tag == "BF16":
            arr = arr.view(mx.bfloat16)
        elif mx_dtype is not None and arr.dtype != mx_dtype:
            arr = arr.astype(mx_dtype)
        return arr

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> "SafetensorsMmapReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class UMT5RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,), dtype=mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        x_f32 = x.astype(mx.float32)
        rms = mx.rsqrt(mx.mean(x_f32 * x_f32, axis=-1, keepdims=True) + self.eps).astype(x.dtype)
        return self.weight * (x * rms)


class UMT5RelativePosition(nn.Module):
    def __init__(self, buckets: int = 32, heads: int = 64, max_distance: int = 128):
        super().__init__()
        self.buckets = buckets
        self.heads = heads
        self.max_distance = max_distance
        self.embedding = nn.Embedding(buckets, heads)
        self._cached_len: int | None = None
        self._cached_bucket: mx.array | None = None

    def _bucket_indices(self, length: int) -> mx.array:
        if self._cached_len == length and self._cached_bucket is not None:
            return self._cached_bucket
        positions = np.arange(length, dtype=np.int64)
        offset = positions[None, :] - positions[:, None]
        half, exact = self.buckets // 2, self.buckets // 4
        distance = np.abs(offset)
        safe_dist = np.maximum(distance, 1).astype(np.float32)
        far = exact + (np.log(safe_dist / exact) / math.log(self.max_distance / exact) * (half - exact)).astype(
            np.int64
        )
        bucket = np.where(distance < exact, distance, np.minimum(far, half - 1)) + (offset > 0) * half
        self._cached_len = length
        self._cached_bucket = mx.array(bucket, dtype=mx.int32)
        return self._cached_bucket

    def __call__(self, length: int) -> mx.array:
        bucket = self._bucket_indices(length)
        return mx.transpose(self.embedding(bucket), (2, 0, 1))[None, :, :, :]


class UMT5Attention(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, heads: int):
        super().__init__()
        del ffn_dim
        self.heads = heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)

    def __call__(self, x: mx.array, mask_bool: mx.array, bias: mx.array) -> mx.array:
        b, l, _ = x.shape
        q = self.q(x).reshape(b, l, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k(x).reshape(b, l, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v(x).reshape(b, l, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        neg_inf = mx.array(-3.3895313892515355e38 if x.dtype == mx.bfloat16 else -1e9, dtype=x.dtype)
        m = mask_bool.reshape(b, 1, 1, l)
        attn_bias = mx.where(m, bias.astype(x.dtype), neg_inf)
        scores = mx.matmul(q, mx.transpose(k, (0, 1, 3, 2))) + attn_bias
        weights = mx.softmax(scores.astype(mx.float32), axis=-1).astype(x.dtype)
        out = mx.matmul(weights, v).transpose(0, 2, 1, 3).reshape(b, l, -1)
        return self.o(out)


class UMT5FeedForward(nn.Module):
    def __init__(self, dim: int, ffn_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.fc1 = nn.Linear(dim, ffn_dim, bias=False)
        self.fc2 = nn.Linear(ffn_dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(self.fc1(x) * nn.gelu_approx(self.gate_proj(x)))


class UMT5Block(nn.Module):
    def __init__(self, cfg: UMT5Config):
        super().__init__()
        self.norm1 = UMT5RMSNorm(cfg.dim, cfg.eps)
        self.attn = UMT5Attention(cfg.dim, cfg.ffn_dim, cfg.heads)
        self.norm2 = UMT5RMSNorm(cfg.dim, cfg.eps)
        self.ffn = UMT5FeedForward(cfg.dim, cfg.ffn_dim)
        self.pos_embedding = UMT5RelativePosition(cfg.buckets, cfg.heads, cfg.max_distance)

    def __call__(self, x: mx.array, mask_bool: mx.array) -> mx.array:
        bias = self.pos_embedding(x.shape[1])
        x = x + self.attn(self.norm1(x), mask_bool, bias)
        return x + self.ffn(self.norm2(x))


def _assign_block_weights(block: UMT5Block, reader: SafetensorsMmapReader, layer_idx: int) -> None:
    p = f"blocks.{layer_idx}"
    block.norm1.weight = reader.get(f"{p}.norm1.weight")
    block.attn.q.weight = reader.get(f"{p}.attn.q.weight")
    block.attn.k.weight = reader.get(f"{p}.attn.k.weight")
    block.attn.v.weight = reader.get(f"{p}.attn.v.weight")
    block.attn.o.weight = reader.get(f"{p}.attn.o.weight")
    block.norm2.weight = reader.get(f"{p}.norm2.weight")
    block.ffn.gate_proj.weight = reader.get(f"{p}.ffn.gate_proj.weight")
    block.ffn.fc1.weight = reader.get(f"{p}.ffn.fc1.weight")
    block.ffn.fc2.weight = reader.get(f"{p}.ffn.fc2.weight")
    block.pos_embedding.embedding.weight = reader.get(f"{p}.pos_embedding.embedding.weight")


class UMT5TextEncoderMLX:
    """Streamed BF16 UMT5-XXL encoder returning zero-padded `[1, max_tokens, 4096]`."""

    def __init__(
        self,
        weights_path: str | Path,
        tokenizer_path: str | Path,
        config: UMT5Config = UMT5Config(),
        stream: bool = True,
    ):
        self.weights_path = Path(weights_path)
        self.config = config
        self.stream = stream
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(config.max_tokens)
        self.tokenizer.enable_padding(length=config.max_tokens)

    def encode_padded(self, prompt: str, dtype: mx.Dtype = mx.bfloat16) -> mx.array:
        """Encode one prompt into `[1, 512, 4096]` with positions `>= seq_len` zeroed."""
        enc = self.tokenizer.encode(prompt)
        ids = enc.ids
        mask_np = np.asarray(enc.attention_mask, dtype=bool)
        mask_mx = mx.array(mask_np[None, :])
        seq_len = int(mask_np.sum())

        if self.stream:
            with SafetensorsMmapReader(self.weights_path) as reader:
                x = reader.get_rows("token_embedding.weight", ids)[None].astype(dtype)
                block = UMT5Block(self.config)
                for i in range(self.config.layers):
                    _assign_block_weights(block, reader, i)
                    mx.eval(block.parameters())
                    x = block(x, mask_mx)
                    mx.eval(x)
                norm = UMT5RMSNorm(self.config.dim, self.config.eps)
                norm.weight = reader.get("norm.weight")
                y = norm(x)
                mask_zero = mx.array((np.arange(self.config.max_tokens) < seq_len).reshape(1, -1, 1), dtype=dtype)
                out = y * mask_zero
                mx.eval(out)
            del block, norm, x, y
            mx.clear_cache()
            return out

        weights = mx.load(str(self.weights_path))
        x = mx.take(weights["token_embedding.weight"], mx.array(ids, dtype=mx.int32), axis=0)[None].astype(dtype)
        block = UMT5Block(self.config)
        for i in range(self.config.layers):
            p = f"blocks.{i}"
            block.norm1.weight = weights[f"{p}.norm1.weight"]
            block.attn.q.weight = weights[f"{p}.attn.q.weight"]
            block.attn.k.weight = weights[f"{p}.attn.k.weight"]
            block.attn.v.weight = weights[f"{p}.attn.v.weight"]
            block.attn.o.weight = weights[f"{p}.attn.o.weight"]
            block.norm2.weight = weights[f"{p}.norm2.weight"]
            block.ffn.gate_proj.weight = weights[f"{p}.ffn.gate_proj.weight"]
            block.ffn.fc1.weight = weights[f"{p}.ffn.fc1.weight"]
            block.ffn.fc2.weight = weights[f"{p}.ffn.fc2.weight"]
            block.pos_embedding.embedding.weight = weights[f"{p}.pos_embedding.embedding.weight"]
            x = block(x, mask_mx)
            mx.eval(x)
        norm = UMT5RMSNorm(self.config.dim, self.config.eps)
        norm.weight = weights["norm.weight"]
        mask_zero = mx.array((np.arange(self.config.max_tokens) < seq_len).reshape(1, -1, 1), dtype=dtype)
        out = norm(x) * mask_zero
        mx.eval(out)
        del weights, block, norm, x
        mx.clear_cache()
        return out
