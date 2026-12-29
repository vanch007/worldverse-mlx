# worldverse-mlx

Pure **Apple Silicon MLX / Metal** port of [YuxueYang1204/WorldVerse](https://github.com/YuxueYang1204/WorldVerse) (**`WorldVerse-AR`** 4-step streaming edition, **Apache-2.0**, Tencent Hunyuan + CASIA).

> **Platform**: **Apple Silicon Only** (MLX + Metal unified memory; zero CUDA, zero PyTorch, zero `gsplat`, zero `SageAttention` at runtime).  
> **Honest Speed Note**: Full `17.28B` WorldVerse-AR runs numerically and visually on a single M3 Max 128GB (`0.0 MiB` swap), **but is compute-bound**: steady-state 8f chunks take `~12.4–13.1 min` (`~7,395s` / `~2.05h` extrapolated for 80f @ `832×480` vs upstream `8× H20 = 35.3s` / `1× H20 = 231.4s`). See [BENCHMARK.md](BENCHMARK.md) for exact measured telemetry and Mac RAM tiers.

## What's Replaced (CUDA → Pure MLX/Metal)

| Upstream CUDA Dependency | Pure MLX / Metal Replacement |
|---|---|
| `SageAttention` (SM90) | `mx.fast.scaled_dot_product_attention` (fused O(L) Metal SDPA) |
| `rowwise fp8_dit` (SM90+) | MLX `4-bit` (`10G`) / `8-bit` (`18G`) group-64 `nn.QuantizedLinear` |
| `Triton fused_norm_rope` | `mx.fast.rms_norm` / `mx.fast.layer_norm` + complex-pair `RankRoPE` |
| `gsplat` CUDA + `spz` C++ | Pure-Python `.spz` v1/v2/v3 reader + Metal tile-based `RGB+ED` 3DGS (`62.5 FPS` @ `7.33M` splats) |
| PyTorch `UMT5-XXL` / `OpenCLIP` / `Wan2.1 VAE` | Streamed mmap BF16 `UMT5-XXL` (`0.64 GiB` peak), MLX `ViT-H/14`, framewise `Wan2.1 VAE`, fixed `LightVAE Lite v1` (`38.71 dB`) |

## Key Engineering Findings

1. **`LightVAE Lite v1` `TLR.fold()` Sign Fix (`+12.58 dB`)**: Unfolded `lightvae-lite-wan21-decoder.safetensors` requires subtracting `up @ (factors[:r] + factors[r:])` for `T=1` zero-history decode, jumping single-frame roundtrip PSNR from **`26.13 dB` → `38.71 dB`** (`0.084s/frame`, `3.7×` faster than full `Wan2.1 VAE`).
2. **`cache_cam_delta=False` + `--no-kv-cache` (`-13.08 GiB` / `-45.8%`)**: Dropping cached 40-layer `[B, S, 5120]` BF16 Plücker projection deltas alongside persistent prefix KV buffers drops `Q4` Chunk 1 peak MLX RAM from **`28.54 GiB` → `15.46 GiB`** for only `+1.3%` step time vs uncached KV.
3. **Exact `2,057 / 2,057` Key Alignment & Parity**: `dit.blocks.0` vs PyTorch FP32: `bf16` **`0.999972` (`64.64 dB`)**, `q8` **`0.999941` (`61.49 dB`)**, `q4` **`0.996937` (`44.26 dB`)**.
4. **Weight Reuse (Zero Symlinks)**: Verified `WorldVerse-AR`'s `Wan2.1_VAE.pth` matches `vanast-mlx/wan21_vae_bf16.safetensors` (`cosine=0.999999`, `62.12–71.50 dB`), reusing it and `umt5_xxl_bf16.safetensors` directly.

## Measured Highlights (M3 Max 128GB, `832×480`, `classroom_one_loop_ar`)

- `Q4 --no-kv-cache` (`cache_cam_delta=False`, Chunk 1 `8f`): **`15.46 GiB` MLX peak** · `480.77s` DiT · `0.0 MiB` swap
- `Q4 + kv_cache` (Chunk 1 `8f` -> full `23`-prefix steady state): **`23.36 → 48.47 GiB` MLX peak** · `393.88s → 741.30s` per 8f chunk
- `Q8 + kv_cache` (Chunk 1 `8f`, `cam_delta` cached): **`36.26 GiB` MLX peak** · `334.08s` DiT (`0.999941` vs FP32)
- `Metal 3DGS` (`7.33M` splats): **`1.28s` for 80 frames (`62.5 FPS`)**, frame 0 `cosine=0.9929` vs `initial_000.png`
- `16GB/18GB` Macs with Chrome open: **not viable** (heavy swap). `24GB` close-Chrome experimental; `32–36GB` entry with `--no-kv-cache`; `64GB` fits full-window `Q4 + kv_cache`; `128GB+` verified baseline.

## Quick Start

Pre-converted `Q4` MLX quantized weights are hosted at [vanch007/WorldVerse-AR-MLX](https://huggingface.co/vanch007/WorldVerse-AR-MLX) (`worldverse_ar_q4.safetensors` `10G`, `clip_vision_bf16.safetensors` `1.2G`, `lightvae-lite-wan21-decoder.safetensors` `68M`, `config.json`, `quant_meta_q4.json`; `Q8` can be reproduced locally from upstream `Yuppie1204/WorldVerse-AR` via `python3 -m worldverse_mlx.convert --precisions q8`). Also requires standard `Wan2.1` `umt5_xxl_bf16.safetensors`, `umt5_tokenizer.json`, and `wan21_vae_bf16.safetensors` (reused from `vanast-mlx` in local config, or downloaded from upstream).

```bash
# Download MLX weights from Hugging Face
hf download vanch007/WorldVerse-AR-MLX --local-dir /path/to/worldverse-ar-mlx

# Run unit & synthetic parity tests (7/7 passed)
PYTHONPATH=. python3 -m pytest tests/test_synthetic_parity.py -v

# Run WorldVerse-AR MLX (Q4 low-RAM Chunk 1)
PYTHONPATH=. python3 -m worldverse_mlx.cli \
  --config configs/worldverse_ar_mlx.yaml \
  --input examples/classroom_one_loop_ar \
  --output outputs/run_q4_nokv \
  --precision q4 --no-kv-cache --max-frames 8
```

## License

Apache License 2.0 (`LICENSE`), ported from [YuxueYang1204/WorldVerse](https://github.com/YuxueYang1204/WorldVerse) (Tencent Hunyuan & CASIA). See `NOTICE` for adapted local reference components.
