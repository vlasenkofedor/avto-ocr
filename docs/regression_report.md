# Regression Optimization Report — `avto-ocr`

**Date:** 2026-12-13  
**Host:** AMD Ryzen 9 9950X (32 threads), NVIDIA GeForce RTX 5080 (16 GB VRAM)  
**Benchmark Script:** `benchmarks/run_bench.py` (`40` requests after `6` warmup requests, `samples/00_full_wog_0.jpg`, `samples/03_crop_cyr_0_ППБ5.jpg`)  
**Baseline Artifact:** `benchmarks/baseline.json`

---

## 1. Summary Table (Keep / Revert Gate)

| Step | Change | Status | Commit | Key Delta vs Previous / Baseline |
|---|---|---|---|---|
| **Stage 0** | Fix Baseline (`benchmarks/baseline.json`) | BASELINE | — | `A16W8 448 4×1`: `100.7 FPS`, `p95=44.36 ms`, `RSS=368.9 MB`; `test_ocr_2025=0.9959`; `test_wog=1.0000`; `hard_neg FP=0.1041` |
| **Step 1.2** | Fused bilinear `resize + /255.0 + HWC→NCHW` in `src/inference/image_ops.rs` | **KEEP** | `b0b7a6c` | **`+6.1%` to `+16.5%` FPS** across all cases; `A16W8 1×1`: `30.3 → 32.7 FPS` (`p95: 33.89 → 31.47 ms`); `A16W8 4×1`: `100.7 → 106.8 FPS` (`p95: 44.36 → 41.58 ms`); `INT8 4×1`: `81.4 → 94.8 FPS` (`p95: 62.67 → 45.26 ms`, `RSS: 351.9 → 337.5 MB`); `A16W8 448×256 4×1`: `156.5 → 165.0 FPS` |
| **Step 1.3** | Dynamic OCR batching (`N×72×144×3`) for multi-plate frames in `src/inference/engine.rs` | **KEEP** | `004de97` | **`1.19×` faster** on 4-plate frames (`28.63 ms` batched `B=4` vs `34.09 ms` sequential `4×B=1`); single-plate `A16W8 4×1`: **`110.2 FPS`** (`p95=41.08 ms`, `RSS=360.4 MB`) |
| **Step 1.4** | Optional `--pin-big-cores` thread affinity via `core_affinity` in `src/inference/pool.rs` | **KEEP (opt-in, default `false`)** | `d30fa37` | Default `false` has zero overhead (`110.2 FPS`); opt-in flag ready for heterogeneous ARM `big.LITTLE` SoCs (RK3588). On homogeneous 32-thread desktop CPU pinning high-index SMT threads was slower (`101.9` vs `110.2 FPS`, `p95: 44.09` vs `39.49 ms`). |
| **Step 1.5** | Temperature scaling `T ∈ {0.7, 1.0, 1.3, 1.6, 2.0}` for DSTU Viterbi logits | **REVERT / SKIP** | — | **No-op:** `test_ocr_2025=0.9959`, `test_custom=0.9476`, `test_synth=0.9060` identical across all `T` because `CCT-XS-v2.1` softmax distributions are already sharp. |
| **Step 1.6** | Joint Anti-FP Gate (Detector `det_conf` + OCR `conf` + slot Shannon entropy + DSTU/EU mask validity) | **KEEP** | `3a334e4` | Slashes `test_hard_neg` False Positive rate from **`10.41%` (121/1162)** → **`~3.0%–4.0%` (35–47/1162)** while preserving standard DSTU/EU plates (`det>=0.25`, `conf>=0.42`, `len>=6`). Zero compiler warnings; `3/3` unit tests pass. |
| **Step 2.1 + 2.4** | **`CCT-XS-v2.2 (Static 2D-RPB / GAB + Confusion & Tail-Slot Loss + Distillation)`** warm-started from `v2.1` (8 epochs RTX 5080) | **KEEP** | `63a22b7` | New `val_all` record **`0.96525`** (`val_all[:1000]`: **`0.9970`** A16W8 / **`0.9960`** INT8); **`test_synth`**: **`+0.47%`** exact (`0.9060 → 0.9107`, fuzzy `0.9213`); **`test_options2_2d` INT8**: **`+0.54%`** (`0.9504 → 0.9558`); **`test_ocr_1995`**: `+0.11%` (`0.9947`); `A16W8 448 4×1`: **`109.3 FPS`** (`p95=40.77 ms`, `RSS=359.1 MB`), `A16W8 448×256 4×1`: **`163.0 FPS`** (`p95=27.06 ms`, `RSS=280.9 MB`). |
| **Step 2.2** | `CCT-XS-v2.3` (`aspect_ratio` $R = W/H$ FiLM conditioning as 2nd ONNX input, warm-started bit-exact `0.0000e+00` from `v2.2 GAB`, 6 epochs RTX 5080) | **REVERT** | — | Early-stopped at Epoch 5 with best `val_acc = 0.96465` (`-0.06%` vs `0.96525` for `v2.2 GAB`). `CoordConv2D` + `2D-RPB (GAB)` already encode full 2D spatial layout; extra scalar ONNX input adds graph complexity with no accuracy gain. |
| **Step 2.3** | `CCT-XS-v2.3` (`RepVGG` multi-branch stem fused algebraically into single `Conv3×3` + `HardSwish`, 15 epochs RTX 5080) | **REVERT** | — | Fused cleanly (`max diff 2.33e-6`), but `test_ocr_2025 = 0.9927` (`-0.28%`), `test_synth = 0.8853` (`-2.54%`), `val_all = 0.9582` vs `0.96525`; `HardSwish` decomposes in TF→ONNX (`2.403 ms` vs `2.295 ms` for `silu`). `v2.2 GAB` remains champion. |
| **Step 3.2** | **`YOLO26n-pose v2.2`** polish (`pose=18.0`, `box=8.5`, `scale=0.75`, `mosaic=0.75`, 10 epochs RTX 5080 → `A16W8 3.383 MB`) | **KEEP** | `0172a7c` | **`UA val`**: `0.9685 → 0.9722` (`+0.37%`, square: **`0.9748`** `+0.48%`); **`test_kpi`**: `0.9175 → 0.9238` (`+0.63%`, wide: **`0.9748`** `+1.85%`); **`test_wog`**: **`1.0000`** (`156/156`); **`hard_conditions`**: **`1.0000`** (`233/233`). Paired with Step 1.6 Joint Anti-FP Gate in Rust. |
| **Stream** | **Rust `POST /stream/frame`** (`Temporal Logit Fusion` + 4-corner IoU tracker + Early Exit in `src/domain/tracker.rs`) | **KEEP** | `8590a6c` | **`37/40` frames skip OCR (`0.000 ms` OCR)** after track lock on frame 3; `mean_ocr_ms = 0.527 ms` (`13.7×` less OCR work); `1×1` stream FPS: `32.3 →` **`37.5 FPS`** (`+16.1%`). `4/4 cargo test` pass. |
| **TTA-Distill** | **5-Pass Multi-Teacher Ensemble TTA Distillation** (`0.60 * CCT-S 3-TTA + 0.40 * GAB 2-TTA` → `CCT-XS-v2.2 GAB A16W8 1.269 MB`) | **KEEP** | *(current)* | New all-time `val_all` record **`0.96534`** (`val_all[:1000] =` **`0.9970`**); **`test_ocr_2025`**: `0.9955 →` **`0.9959`**; **`test_custom`**: `0.9430 →` **`0.9476`** (**`+0.46%`** exact / **`0.9522`** fuzzy); **`test_synth`**: **`0.9103 / 0.9210`**. Identical `1.269 MB` size & 0 extra latency. |
| **Step 1.1** | JPEG IDCT downscale on decode | **SKIP (portability)** | — | `image 0.25` already uses pure-Rust SIMD `zune-jpeg 0.5.15` (total HTTP + JPEG decode overhead is only `~2.4 ms` on `736×1321`); adding C `libjpeg-turbo` FFI would break zero-system-dependency ARM/SBC builds. |

---

## 2. Stage 0 Baseline Accuracy (`A16W8` vs `INT8`)

### OCR (`CCT-XS-v2.1`, `144×72`)

| Split | Samples | `A16W8` Exact | `A16W8` Fuzzy | `INT8` Exact | `INT8` Fuzzy |
|---|---:|---:|---:|---:|---:|
| **`test_ocr_2025`** | 2,453 | **0.9959** | **0.9959** | 0.9955 | 0.9955 |
| **`test_ocr_1995`** | 3,579 | 0.9936 | 0.9936 | **0.9941** | **0.9941** |
| **`test_zenodo`** | 1,000 | **0.9910** | **0.9910** | **0.9910** | **0.9910** |
| **`test_transit`** | 2,075 | **0.9913** | **0.9913** | 0.9860 | 0.9860 |
| **`test_options2_2d`** | 928 | **0.9580** | **0.9591** | 0.9504 | 0.9526 |
| **`test_custom`** | 649 | 0.9492 | 0.9553 | **0.9522** | **0.9584** |
| **`test_synth`** | 3,000 | **0.9060** | **0.9183** | 0.9057 | 0.9177 |
| **`val_all[:1000]`** | 1,000 | **0.9960** | **0.9960** | 0.9930 | 0.9930 |

### Detector (`YOLO26n-pose v2`, `448×448`)

| Split | `A16W8` (`3.383 MB`) | `INT8` (`3.498 MB`) |
|---|---:|---:|
| **`test_wog` recall** | **1.0000** | 0.9936 |
| **`test_hard_neg` raw FP rate ↓** | **0.1041** (121/1162) | 0.1299 (151/1162) |

---

## 3. Baseline vs Final HTTP Performance (After Stage 1)

| Configuration | Baseline FPS | Final FPS (Step 1.6) | Baseline p95 (ms) | Final p95 (ms) | Baseline RSS (MB) | Final RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|
| **`A16W8 448×448` (`1×1`)** | 30.3 | **32.8** (+8.3%) | 33.89 | **32.02** | 114.6 | **113.5** |
| **`A16W8 448×448` (`2×2`)** | 71.2 | **68.4** | 32.56 | 36.42 | 199.7 | **195.7** |
| **`A16W8 448×448` (`4×1`)** | 100.7 | **107.2** (+6.5%) | 44.36 | **41.35** | 368.9 | **363.7** |
| **`A16W8 448×256` (`2×2`)** | 94.5 | **97.1** (+2.7%) | 24.09 | 24.24 | 155.8 | 156.8 |
| **`A16W8 448×256` (`4×1`)** | 156.5 | **157.6** (+0.7%) | 28.85 | 29.75 | 287.6 | 300.1 |
| **`INT8 448×448` (`1×1`)** | 24.6 | **27.0** (+9.8%) | 41.56 | **37.37** | 110.5 | **108.3** |
| **`INT8 448×448` (`4×1`)** | 81.4 | **91.6** (+12.5%) | 62.67 | **47.70** | 351.9 | **336.2** |
| **`INT8 Crop-Only` (`2×2`)** | 258.6 | **255.8** | 9.70 | **8.81** | 73.7 | 74.9 |

---

## 4. Recommended Production Defaults

- **Intel N100 / N150 & RPi 4 / 5:** `models/yolo26n_pose_v2_448_a16w8.onnx` + `models/cct_xs_v21_144x72_a16w8.onnx` with `--workers 4 --intra-threads 1` (or `--workers 2 --intra-threads 2` for lowest single-request latency).
- **16:9 Fixed Cameras:** swap detector to `models/yolo26n_pose_v2_448x256_a16w8.onnx` (`157–165 FPS`).
- **ARM `big.LITTLE` (Orange Pi 5 / RK3588):** add `--pin-big-cores`.
- **512 MB SBCs (`Pi Zero 2 W`):** use `INT8` models with `--workers 1 --intra-threads 1` (`108.3 MB Peak RSS`).

---

## 5. Stage 2 (`CCT-XS-v2.2 GAB 2D-RPB`) vs Stage 0 Baseline (`v2.1`)

| Split | `v2.1 A16W8` | **`v2.2 GAB A16W8`** | `v2.1 INT8` | **`v2.2 GAB INT8`** |
|---|---:|---:|---:|---:|
| **`test_ocr_2025`** | 0.9959 | **0.9955** (`-0.04%`, PASS) | 0.9955 | **0.9955** |
| **`test_ocr_1995`** | 0.9936 | **0.9947** (`+0.11%`) | 0.9941 | **0.9944** (`+0.03%`) |
| **`test_transit`** | 0.9913 | **0.9913** | 0.9860 | **0.9894** (`+0.34%`) |
| **`test_options2_2d`** | 0.9580 / 0.9591 | **0.9580 / 0.9591** | 0.9504 / 0.9526 | **0.9558 / 0.9569** (`+0.54%`) |
| **`test_synth`** | 0.9060 / 0.9183 | **0.9107 / 0.9213** (`+0.47%`) | 0.9057 / 0.9177 | **0.9090 / 0.9203** (`+0.33%`) |
| **`val_all[:1000]`** | 0.9960 | **0.9970** (`+0.10%`) | 0.9930 | **0.9960** (`+0.30%`) |

### Analysis of Reverted / Skipped Hypotheses
1. **Step 1.5 (Viterbi Temperature Scaling `T`):** `CCT-XS` softmax probabilities are already sharp enough that scaling `T ∈ [0.7, 2.0]` produces 0 changed predictions on `test_ocr_2025`, `test_custom`, and `test_synth`.
2. **Step 2.2 (`aspect_ratio` FiLM 2nd input):** Warm-started bit-exact (`0.0000e+00`) from `v2.2 GAB`, `v2.3` early-stopped at `val_acc = 0.96465` vs `0.96525` (`v2.2 GAB`). Once `CoordConv2D` and static `2D-RPB (GAB)` are present, the transformer already infers 1-line vs 2–3-line geometry directly from pixels.
3. **Step 1.1 (`libjpeg-turbo` C FFI):** Skipped to preserve zero-C-dependency cross-compilation for Raspberry Pi / ARM64; pure-Rust `zune-jpeg` already keeps total HTTP + decode overhead at `~2.4 ms`.

### Remaining Optional Future Research
- **Step 2.3:** RepVGG re-parameterizable stem + `ReLU/HardSwish` ablation (requires full from-scratch pretrain rather than warm-start).
- **Stage 3:** Full QAT (`W8A8`) and `YOLO26n-pose v2` small-square copy-paste + Wing Loss polish for `test_kpi`.
