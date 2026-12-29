# WorldVerse-AR MLX — Apple M3 Max 128GB Benchmark Report

> **Platform**: **Apple Silicon Only** (Metal + MLX unified memory zero-copy; not for Intel Macs).  
> **Hardware**: Apple M3 Max (`128 GB` unified RAM, `40`-core GPU, `MLX 0.31.0`, `macOS`, Chrome live with `~3.49–3.50 GiB` RSS).  
> **Scene**: `Yuppie1204/WorldVerse-Examples/classroom_one_loop_ar` (`7` extra reference frames + `7,325,254`-splat `geometry.spz`, `832×480`, `4` steps, `shift=5.0`, `cfg=1.0`, `LightVAE Lite v1`).  
> **Live Services Protected**: `omlx-server (:8000)`, `CanvasHub`, `mac-ai-radar (:8790)` kept running untouched throughout.

---

## 1. Real Measured Results (Isolated Subprocesses)

### A. Single 8-Frame Chunk (`Chunk 1`, `7` refs + `8` target frames @ `832×480`, `4` steps)

| Run | Precision | `kv_cache` | `cache_cam_delta` | T5 Peak | VAE Enc Peak | DiT Load Peak | **Overall MLX Peak** | Host RSS* | DiT 4-Step Time | End-to-End | Swap Out |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bench_q4_8f_chunk` | `Q4` (`10G`) | `True` | `True` | `0.638 GiB` | `3.400 GiB` | `10.051 GiB` | `28.543 GiB` | `12.399 GiB` | `327.78s` | `366.71s` | `0.0 MiB` |
| `bench_q4_8f_nokv` | `Q4` (`10G`) | `False` | `True` | `0.638 GiB` | `3.399 GiB` | `10.051 GiB` | `24.863 GiB` | `12.406 GiB` | `474.71s` | `485.37s` | `0.0 MiB` |
| **`bench_q4_8f_cam_free`** | **`Q4` (`10G`)** | **`False`** | **`False`** | **`0.638 GiB`** | **`3.400 GiB`** | **`10.051 GiB`** | **`15.461 GiB`** | **`12.406 GiB`** | **`480.77s`** | **`507.12s`** | **`0.0 MiB`** |
| **`bench_q8_8f_chunk`** | **`Q8` (`18G`)** | **`True`** | **`True`** | **`0.638 GiB`** | **`3.400 GiB`** | **`17.769 GiB`** | **`36.260 GiB`** | **`20.121 GiB`** | **`334.08s`** | **`345.27s`** | **`0.0 MiB`** |

*\*Note: `bench_q4_8f_chunk` had cold OS cache (`T5=27.10s`, `gs_render=0.39s`). Warm `T5=1.73–1.79s`, warm `gs_render` (`7.33M` splats × 8f) = `0.17–0.18s` (**`44–47 FPS` pure Metal**), `LightVAE Lite v1` = `1.09–1.24s` (`6.4–7.3 FPS`). `bench_q8_8f_chunk` measured `73.38 / 71.32 / 73.59 / 72.14s` per denoising step (`Q8` is compute-bound and matches `Q4` wall-clock while scoring `0.999941` cosine).*

### B. Multi-Chunk Rollout (`bench_classroom_q4_80f`, `Q4`, `kv_cache=True`, `cache_cam_delta=False`)

Stopped at **Chunk 6/10, Step 3/4** on user request due to local wall-clock latency (`~12.4–13.1 min` per full 23-prefix-frame chunk). Exact measured stages:

- `stage1 T5`: **`1.85s`**, `0.638 GiB`
- `stage3 Metal 3DGS` (`7.33M` splats × `80` frames): **`1.28s` (`62.5 FPS`)**
- `stage3 Wan2.1 VAE encode` (`80` frames + window depth re-encodes): **`65.69s`**, `3.487 GiB`

| Chunk | Target Frames | Prefix Frames (`7` refs + hist) | DiT Time (4 steps) | Step Times (s) | MLX Peak RAM |
|---|---:|---:|---:|---|---:|
| Chunk 1/10 | `0..7` | `7` (`0` hist) | **`393.88s` (`6.6m`)** | `77.02 / 73.08 / 75.62 / 123.30` | **`23.36 GiB`** |
| Chunk 2/10 | `8..15` | `15` (`8` sink) | **`896.30s` (`14.9m`)** | `186.68 / 126.79 / 110.07 / 184.09` | **`34.36 GiB`** |
| Chunk 3/10 | `16..23` | `23` (`8` sink + `8` tail) | **`1046.34s` (`17.4m`)** | `123.58 / 147.85 / 145.42 / 142.90` | **`48.47 GiB`** |
| Chunk 4/10 | `24..31` | `23` (`8` sink + `8` tail) | **`784.80s` (`13.1m`)** | `115.78 / 111.71 / 112.58 / 114.44` | **`48.47 GiB`** |
| Chunk 5/10 | `32..39` | `23` (`8` sink + `8` tail) | **`741.30s` (`12.4m`)** | `110.53 / 113.79 / 117.34 / 117.18` | **`48.47 GiB`** |
| Chunk 6/10 *(stopped)* | `40..47` | `23` | *cancelled at step 3/4* | `110.82 / 111.63 / 113.25 / —` | **`48.47 GiB`** |

- **Measured 5-chunk (40f) DiT subtotal**: **`3,862.62s` (`64.4 min`)** (`~96.6s/frame`).
- **Steady-state 80f DiT extrapolation** *(not completed; extrapolated from Ch1 `393.9s` + Ch2 `896.3s` + `8 × 763.05s` avg of Ch4–5)*: **`~7,395s` (`~123 min` / `~2.05 hours`)**.

---

## 2. Upstream CUDA Cluster Comparison (`80f @ 832×480`)

| Hardware / Stack | Time (`80f`) | Relative Speed vs M3 Max est. | Notes |
|---|---:|---:|---|
| Upstream **`8× H20` (CUDA + SageAttention + SM90 FP8)** | **`35.3s`** | **`~210×` faster** | Official repo reference |
| Upstream **`1× H20` (CUDA + SageAttention + SM90 FP8)** | **`231.4s`** | **`~32×` faster** | Official repo reference |
| **Apple M3 Max 128GB (Pure MLX `Q4`, `kv_cache=True`)** | **`~7,395s` est.** *(Ch1–5 measured: `3,862.6s` for 40f)* | `1×` | `0.0 MiB` swap, compute-bound |

> **Honest Takeaway**: Porting works numerically and visually on pure Apple Silicon MLX with zero CUDA/PyTorch, and our `cache_cam_delta=False` + `--no-kv-cache` changes cut Chunk 1 peak RAM by **`-13.08 GiB` (`-45.8%`)**. However, **`17.28B` dense video DiT attention over `23–31` frames is heavily compute-bound on a single M3 Max GPU** (`~12.4 min` per 8f chunk steady-state). For practical local iteration, `Wan2.1-1.3B`-class streaming models (`ShotStream` / `Vanast`) are an order of magnitude more responsive than `14B+` world models on laptops.

---

## 3. Real-Weight Numerical Parity (PyTorch FP32 vs MLX)

| Component | Metric | Measured |
|---|---|---|
| `Wan2.1 VAE` (reused from `vanast-mlx` vs `WorldVerse-AR` `.pth`) | `conv1`/`conv2`/`enc`/`dec` cosine (PSNR) | `0.999999` (`62.12–71.50 dB`) |
| `OpenCLIP ViT-H/14` (`BF16` MLX vs `FP32` PyTorch) | cosine (PSNR) | `0.997379` (`53.21 dB`) |
| `LightVAE Lite v1` (`TLR.fold()` sign fix!) | single-frame roundtrip PSNR | **`26.13 dB → 38.71 dB` (`+12.58 dB`)** @ `0.084s/f` |
| `Full Wan2.1 VAE` decoder (optional `--no-lightvae`) | single-frame roundtrip PSNR | **`43.08 dB`** @ `0.311s/f` |
| `dit.blocks.0` **`BF16`** vs PyTorch FP32 | cosine (PSNR) | **`0.999972` (`64.64 dB`)** |
| `dit.blocks.0` **`Q8`** (`18G`) vs PyTorch FP32 | cosine (PSNR) | **`0.999941` (`61.49 dB`)** |
| `dit.blocks.0` **`Q4`** (`10G`) vs PyTorch FP32 | cosine (PSNR) | **`0.996937` (`44.26 dB`)** |
| Metal 3DGS (`7,325,254` splats, `classroom` frame 0) | cosine (PSNR vs `initial_000.png`) | **`0.9929` (`25.85 dB`)**, `alpha=0.995` |

Unit/synthetic parity (`pytest tests/test_synthetic_parity.py -v`): **`7/7 passed`** (`Plücker`, `RankRoPE`, `PDD`, `ARConfig`, `RoPE/JointKV`, Metal `RGB+ED` 3DGS, `kv_cache=True` vs `False` `atol=1e-4`).

---

## 4. Apple Silicon Mac Unified Memory Tiers

*Lower tiers below 128 GB are extrapolated from measured M3 Max MLX peaks (`3.5 GiB` Chrome RSS open during measurements).*

| Unified RAM | Recommended Preset | Honest Verdict |
|---|---|---|
| **`16GB / 18GB`** | **Not recommended** | **Hard skip with Chrome open.** Even `Q4 --no-kv-cache` Chunk 1 hits **`15.46 GiB`** MLX peak before macOS + browser overhead, causing heavy disk swap. |
| **`24GB`** | `Q4 --no-kv-cache` (close Chrome) | **Borderline experimental.** Fits Chunk 1 (`15.46 GiB` peak, `~12.4 GiB` RSS) with apps closed; multi-chunk steady state (`23` prefix frames) will be tight and very slow. |
| **`32–36GB`** | `Q4 --no-kv-cache` (`cache_cam_delta=False`) | **Entry tier with Chrome open.** Keeps ~16–20 GiB headroom on Chunk 1 without persistent 40-layer KV buffers (~`12+ min`/8f chunk). |
| **`48–64GB`** | `48GB`: `Q4 --no-kv-cache` · `64GB`: `Q4 + kv_cache` | **`64GB` fits measured full-window `Q4 + kv_cache` (`48.47 GiB` peak)** with modest headroom. `48GB` should keep `--no-kv-cache`. |
| **`128GB+`** | `Q8 + kv_cache` / `Q4 + kv_cache` | **Verified M3 Max baseline (`0.0 MiB` swap).** Compute-bound, not memory-bound. |

---

## 5. Copy-Paste YAML & CLI

```yaml
# configs/worldverse_ar_mlx.yaml
mode: ar
model_dir: /Volumes/1T ssd/models/worldverse-ar-mlx
t5_path: /Volumes/1T ssd/models/vanast-mlx/umt5_xxl_bf16.safetensors
tokenizer_path: /Volumes/1T ssd/models/vanast-mlx/umt5_tokenizer.json
vae_path: /Volumes/1T ssd/models/vanast-mlx/wan21_vae_bf16.safetensors
precision: q4            # q4 (10G) | q8 (18G, same speed, 61.49 dB parity)
width: 832
height: 480
fps: 8
seed: 0
num_inference_steps: 4
cfg_scale: 1.0
shift: 5.0
render_opacity_threshold: 0.5
attn_backend: mlx_sdpa
gs_backend: mlx_metal_rgbed
kv_cache: true           # false cuts Chunk 1 peak 28.54 -> 15.46 GiB (with cache_cam_delta=False)
condition_cache: true
lightvae_lite: true
```

```bash
# Low-RAM preset (15.46 GiB Chunk 1 peak)
PYTHONPATH=. python3 -m worldverse_mlx.cli \
  --input examples/classroom_one_loop_ar \
  --output outputs/run_q4_nokv \
  --precision q4 --no-kv-cache \
  --width 832 --height 480 --max-frames 8 --fps 8

# High-fidelity Q8 preset (61.49 dB vs FP32, 36.26 GiB Chunk 1 peak)
PYTHONPATH=. python3 -m worldverse_mlx.cli \
  --input examples/classroom_one_loop_ar \
  --output outputs/run_q8_8f \
  --precision q8 \
  --width 832 --height 480 --max-frames 8 --fps 8
```
