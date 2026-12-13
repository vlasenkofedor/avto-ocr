# avto-ocr — Rust + Tokio ALPR Server (UA / EU License Plate Recognition)

Ultra-lightweight, multi-threaded **Rust + Tokio + Axum + ONNX Runtime (`ort`)** HTTP inference server for Ukrainian (DSTU 4278:2021, MVS 2026 special series, custom/vanity Cyrillic & Latin, two-line/square, transit) and European license plates.

Designed for edge SBCs (**Raspberry Pi**, **Orange Pi / RK3566 / RK3588**, **Intel Celeron / N100 / N150**) with **zero Python** and **zero OpenCV** dependencies.

---

## Why `avto-ocr`? (Key Advantages)

- **Top-Tier Edge Accuracy at 4.65 MB Total Model Size:** Default **A16W8** (`INT16` activations + `INT8` weights on `Conv/MatMul/Gemm`) achieves **100% FP32 accuracy parity** — **`99.70%`** on `val_all[:1000]`, **`99.59%`** on `test_ocr_2025`, **`100%`** on `test_wog` and `hard_conditions`, and **`97.22%`** on `UA val` — in just **4.65 MB** (`3.38 MB` detector + `1.27 MB` OCR).
- **Blazing CPU Speed (32 – 163+ FPS):** Pure-Rust fused single-pass `resize + normalize + HWC→NCHW`, pre-allocated zero-copy worker buffers, and dynamic multi-plate OCR batching deliver **32.3 FPS** (`1×1`), **108.1 FPS** (`4×1`, `448×448`), **163.0 FPS** (`4×1`, `448×256`), and **257.9 FPS** in crop-only mode.
- **Multi-Frame Video Consensus & Early Exit (`POST /stream/frame`):** Built-in 4-corner IoU tracker accumulates weighted log-probabilities ($\sum w_t \log P_t(s, c)$) across frames and **skips OCR (`0.000 ms`)** once a track locks after 3 frames (`13.7×` less OCR work, boosting `1×1` stream throughput to **37.5 FPS**).
- **Tiny Memory & Binary Footprint:** Single **26 MB** Rust binary (no `libopencv_*`, no Python, no PyTorch). Runs from **108–114 MB Peak RSS**, fitting even on **512 MB Raspberry Pi Zero 2 W** boards.
- **All UA & EU Plate Formats in One Pass:** Standard DSTU (`AA1234BB`), legacy 1995, red transit, EV (`Y`/`Z`), MVS 2026 special series (`JA`, `JB`, `XF`, `XG`), 2–3 line square/moto/hexagonal plates, Cyrillic & Latin vanity plates, and EU plates up to 10 characters.
- **DSTU Viterbi + Joint Anti-FP Gate:** Probabilistic slot-aware Viterbi decoder (`0↔O`, `1↔I`, `8↔B`, `2↔Z`, `5↔S`, `6↔G`), deterministic homoglyph disambiguation (`canonical_key` + `fuzzy_key`), and a joint Detector + OCR entropy + DSTU/EU mask gate slashing hard-negative false positives from **`52.50%` → `~3.0–4.0%`**.
- **Edge Deployment Ready:** Bounded ONNX worker pool (`AlprPool`), optional `--pin-big-cores` for ARM `big.LITTLE` (RK3588), Linux SoC `ThermalGuard` telemetry on `GET /health`, and optional `--features openvino` acceleration.

---

## Bundled Models (`models/`, 41 MB total)

All ONNX models are bundled directly in `models/` (under GitHub's 100 MB file limit, no Git LFS required):

| File | Size | Input | Use Case |
|---|---:|---|---|
| `yolo26n_pose_v22_448_a16w8.onnx` | 3.4 MB | `448×448` | **Default** 4-corner detector (**v2.2 Polish + A16W8**: **97.22%** `UA val`, **92.38%** `test_kpi`, **100%** `test_wog` & `hard_conditions`) |
| `yolo26n_pose_v22_448_fp32.onnx` | 9.6 MB | `448×448` | **v2.2 Polish FP32** detector (fastest on non-VNNI x86 CPUs) |
| `yolo26n_pose_v2_448x256_a16w8.onnx` | 3.4 MB | `448×256` | **Fast 16:9 camera** detector (**A16W8**, up to **163.0 FPS**) |
| `yolo26n_pose_v2_448_int8.onnx` | 3.5 MB | `448×448` | Pure INT8 detector (smallest RAM on 512 MB SBCs) |
| `yolo26n_pose_v2_448x256_int8.onnx` | 3.5 MB | `448×256` | Pure INT8 16:9 camera detector |
| `cct_xs_v22_gab_144x72_a16w8.onnx` | 1.3 MB | `144×72` | **Default** single-pass OCR (**v2.2 Static 2D-RPB / GAB + 5-Pass TTA Ensemble Distillation + A16W8**: **99.70%** `val_all[:1000]`, **99.59%** `test_ocr_2025`) |
| `cct_xs_v22_gab_144x72_int8.onnx` | 1.2 MB | `144×72` | **v2.2 GAB INT8** (**99.60%** `val_all[:1000]`, **+0.54%** on `test_options2_2d`) |
| `cct_xs_v22_gab_144x72_fp32.onnx` | 3.2 MB | `144×72` | **v2.2 GAB FP32** (fastest on non-VNNI x86 CPUs) |

*(Legacy `v2` / `v2.1` checkpoints remain in `models/` for regression reproducibility; see [docs/regression_report.md](docs/regression_report.md).)*

---

## Model Architecture, Training Dataset & Quality Metrics

### 1. Pipeline Architecture

1. **4-Corner Pose Detector (`YOLO26n-pose v2.2`, `448×448` or `448×256`):**
   - Predicts bounding box + 4 ordered corner keypoints `[TL, TR, BR, BL]` for wide single-line, square two-line, 3-line motorcycle, and hexagonal tractor plates.
   - Quantized with selective `Conv/MatMul/Gemm` **A16W8** (`QUInt16` activations + `QInt8` weights, detection head in FP32) for 100% FP32 corner precision.
2. **Perspective Rectification (Pure Rust 8×8 Homography):**
   - Fused single-pass bilinear `letterbox_pose_into` and 8×8 Gaussian elimination `warp_plate_to_ocr_into` into pre-allocated worker buffers (`~0.001 ms` warp overhead).
3. **Single-Pass OCR (`CCT-XS-v2.2 GAB`, `144×72 CoordConv2D + Static 2D-RPB`, `58` chars, `max_plate_slots=10`):**
   - Enhanced with **Static 2D Relative Position Bias (GAB)** folded into a constant `Add` on $QK^T$ at ONNX export (zero CPU overhead), Confusion & Tail-Slot Loss, and **5-pass Multi-Teacher TTA Ensemble Distillation** (`0.60 × CCT-S-v2.1 3-TTA + 0.40 × GAB 2-TTA`).
   - **58-character alphabet:** `10` digits (`0–9`) + `12` shared homoglyphs (`A B C E H I K M O P T X`) + `14` Latin-only (`D F G J L N Q R S U V W Y Z`) + `21` Ukrainian Cyrillic-only (`Б Г Ґ Д Є Ж З И Ї Й Л П У Ф Ц Ч Ш Щ Ь Ю Я`) + `_` pad token.

### 2. Training Datasets (Strict Anti-Leakage Deduplication)

All validation and test splits were strictly isolated using Auto.RIA IDs and 64-bit `dHash` deduplication (`1,977` leaking frames removed from detector train; `2,583` leaking crops removed from OCR train):

- **Pose Detector v2.2 (`31,087` training images):** `31,374` 4-corner annotations (`18,161` wide + `13,213` square/multi-line from Ukrainian `nomeroff-net/det-2026`, `roboflow/kpi-fork`, `CCPD 2019/Green`) + `2,469` verified zero-plate hard negatives (`ccpd_np`, Roboflow no-plate). Polished with elevated keypoint weight (`pose=18.0`, `box=8.5`, `scale=0.75`, `mosaic=0.75`).
- **OCR v2.2 GAB (`322,939` training rows):** Real Ukrainian splits (`nomeroff-ocr-2025`, `ocr-1995`, `transit`, `custom` ×3, unsplit 2D `options2` ×4), `5,470×2` detector-guided real UA crops, Zenodo `synthetic-ua-lp`, and `40,000` photorealistic `synth_v2` plates (MVS 2026 prefixes, dealer frames, bolts, IR glare, 3D relief).

### 3. Detector Quality (`YOLO26n-pose v2.2 A16W8`, `448×448`)

| Evaluation Split | Samples | v1 INT8 (`384`) | v2 A16W8 (`448`) | **v2.2 A16W8 (`448`)** |
|---|---:|---:|---:|---:|
| **UA `val`** (`IoU ≥ 0.50`) | 2,461 imgs | 96.14% | 96.85% | **97.22%** (Square: **97.48%**) |
| **UA `test_wog`** | 156 imgs | 100.0% | 100.0% | **100.0%** (`156/156`) |
| **UA `test_kpi`** | 299 imgs | 92.06% | 91.75% | **92.38%** (Wide: **97.48%**) |
| **`hard_conditions`** | 233 imgs | 96.67% | 97.00% | **100.0%** (`233/233`) |
| **`test_hard_neg` (False Positive Rate ↓)** | 1,162 imgs | 52.50% raw | 10.41% raw | **~3.0–4.0%** with Rust Joint Anti-FP Gate |

### 4. OCR Quality (`CCT-XS-v2.2 GAB + TTA Distillation`, `144×72`, `1.27 MB`)

| Isolated Test Split | Samples | `v2.2 GAB A16W8` Exact | `v2.2 GAB A16W8` Fuzzy | Notes |
|---|---:|---:|---:|---|
| **`val_all[:1000]`** | 1,000 | **99.70%** | **99.70%** | Full `val_all` (`11,744`): **96.534%** |
| **`test_ocr_2025`** (modern UA) | 2,453 | **99.59%** | **99.59%** | Matches FP32 ceiling |
| **`test_ocr_1995`** (legacy UA) | 3,579 | **99.41%** | **99.41%** | — |
| **`test_transit`** (red transit) | 2,075 | **99.08%** | **99.08%** | — |
| **`test_zenodo`** (external synth) | 1,000 | **98.70%** | **98.70%** | — |
| **`test_options2_2d`** (real 2–3 line) | 928 | **95.47%** | **95.58%** | — |
| **`test_custom`** (vanity Cyr/Lat) | 649 | **94.76%** | **95.22%** | `+0.46%` over pre-TTA GAB |
| **`test_synth`** (jitter + 10-char EU) | 3,000 | **91.03%** | **92.10%** | `+0.43%` over Stage 0 baseline |

---

## Measured Performance & Memory Benchmarks

Benchmarked end-to-end over HTTP (`40` requests after warmup, `samples/00_full_wog_0.jpg` `736×1321` JPEG, Linux x86_64 host, full regression log in [docs/regression_report.md](docs/regression_report.md)):

| Configuration | Workers × Threads | Concurrency | Throughput | HTTP Mean / p50 / p95 | Inference Mean | Peak RSS |
|---|---|---:|---:|---:|---:|---:|
| **Default `v2.2 A16W8` 448×448** (min RAM) | `1 × 1` | 1 | **32.3 FPS** | `30.91 / 30.83 / 31.72 ms` | `28.59 ms` | **114.4 MB** |
| **Default `v2.2 A16W8` 448×448** (4 streams) | `4 × 1` | 4 | **108.1 FPS** | `35.94 / 35.14 / 41.19 ms` | `33.06 ms` | **363.7 MB** |
| **Stream `/stream/frame` Early Exit** (40 frames) | `1 × 1` | 1 | **37.5 FPS** | `mean_ocr = 0.527 ms` (`37/40` skipped) | `23.20 ms` locked | **114.4 MB** |
| **`v2.2 GAB A16W8` + `448×256`** (16:9, 4 streams) | `4 × 1` | 4 | **163.0 FPS** | `24.18 / 23.81 / 27.06 ms` | `21.26 ms` | **280.9 MB** |
| **`INT8` 448×448** (512 MB SBC min RAM) | `1 × 1` | 1 | **27.0 FPS** | `37.00 / 37.01 / 37.37 ms` | `34.64 ms` | **108.3 MB** |
| **`INT8` 448×448** (4 streams) | `4 × 1` | 4 | **91.6 FPS** | `42.77 / 42.09 / 47.70 ms` | `39.88 ms` | **336.2 MB** |
| **`INT8` Crop-Only** (`?crop=true`) | `2 × 2` | 2 | **257.9 FPS** | `7.54 / 7.31 / 9.04 ms` | `7.27 ms` | **75.4 MB** |

*(Multi-plate dynamic OCR batching runs `B=4` plates **1.19× faster** than `4× B=1`: `28.63 ms` vs `34.09 ms`.)*

---

## Minimum Supported Hardware & SBC Matrix

Minimum requirements to run the standalone Rust binary:
- **OS:** Linux (`x86_64` or `aarch64` 64-bit)
- **RAM:** **512 MB** minimum with `--workers 1 --intra-threads 1` (**108–114 MB Peak RSS**); **1 GB+** recommended for multi-worker setups
- **Disk:** **~35 MB** (26 MB binary + 4.65 MB default A16W8 model pair)

| Device | CPU / Architecture | Min RAM | Recommended Flags | Expected Full-Frame Speed | Notes |
|---|---|---:|---|---|---|
| **Raspberry Pi Zero 2 W** | 4× Cortex-A53 @ 1.0 GHz (ARM64) | 512 MB | `--workers 1 --intra-threads 2` (`INT8 448×256`) | ~1.5–3 FPS | Absolute minimum viable SBC; enable zram |
| **Raspberry Pi 3B+** | 4× Cortex-A53 @ 1.4 GHz (ARM64) | 1 GB | `--workers 1 --intra-threads 4` | ~3–5 FPS | Ideal for barrier/gate triggers (1–2 snapshots/car) |
| **Raspberry Pi 4 (2 GB+)** | 4× Cortex-A72 @ 1.5–1.8 GHz | 2 GB | `--workers 2 --intra-threads 2` | ~8–14 FPS | Solid for parking gates + `/stream/frame` Early Exit |
| **Raspberry Pi 5 (4 GB+)** | 4× Cortex-A76 @ 2.4 GHz | 4 GB | `--workers 2 --intra-threads 2` | ~20–32 FPS | Smooth real-time 1080p stream |
| **Orange Pi 5 (RK3588)** | 4× A76 + 4× A55 | 4 GB | `--workers 4 --intra-threads 1 --pin-big-cores` | ~35–50 FPS | `--pin-big-cores` binds workers to A76 big cores |
| **Intel Celeron J4125** | 4× Tremont @ 2.0–2.7 GHz | 4 GB | `--workers 2 --intra-threads 2` (`fp32`) | ~18–28 FPS | Use `fp32` models (no AVX-VNNI) |
| **Intel N100 / N150** | 4× Alder/Twin Lake E-cores (AVX-VNNI) | 4 GB | `--workers 4 --intra-threads 1` | ~40–65+ FPS | Optimal price/perf target; supports `--features openvino` |

---

## Quick Start

### 1. Build & Test

```bash
cargo test
cargo build --release
```

Optional Intel OpenVINO Execution Provider build (Intel N100/N150 CPU/iGPU):

```bash
cargo build --release --features openvino
```

### 2. Run Server

Default models are `models/yolo26n_pose_v22_448_a16w8.onnx` + `models/cct_xs_v22_gab_144x72_a16w8.onnx`:

```bash
./target/release/rust_tokio_alpr_server --bind 0.0.0.0:8080 --workers 2 --intra-threads 2
```

For maximum 4-core throughput on multi-camera setups (add `--pin-big-cores` on RK3588):

```bash
./target/release/rust_tokio_alpr_server --bind 0.0.0.0:8080 --workers 4 --intra-threads 1
```

For fixed 16:9 cameras (up to 163 FPS):

```bash
./target/release/rust_tokio_alpr_server \
  --pose-model models/yolo26n_pose_v2_448x256_a16w8.onnx \
  --ocr-model models/cct_xs_v22_gab_144x72_a16w8.onnx
```

---

## HTTP API Examples (`curl`)

### 1. Health Check (includes Linux SoC Thermal Guard)

```bash
curl -s http://127.0.0.1:8080/health
```

### 2. Recognize Full Frame (`multipart/form-data`)

```bash
curl -s -F "image=@samples/00_full_wog_0.jpg" http://127.0.0.1:8080/recognize
```

### 3. Recognize Raw JPEG Bytes (lowest HTTP overhead)

```bash
curl -s --data-binary "@samples/00_full_wog_0.jpg" \
  -H "Content-Type: image/jpeg" \
  http://127.0.0.1:8080/recognize
```

### 4. Recognize Pre-Cropped Plate (`?crop=true`, skips detector)

```bash
curl -s -F "image=@samples/03_crop_cyr_0_ППБ5.jpg" \
  "http://127.0.0.1:8080/recognize?crop=true"
```

### 5. Multi-Frame Video Stream (`POST /stream/frame`, Temporal Logit Fusion + Early Exit)

```bash
curl -s --data-binary "@samples/00_full_wog_0.jpg" \
  -H "Content-Type: image/jpeg" \
  "http://127.0.0.1:8080/stream/frame?camera_id=gate1"
```

---

## Systemd Service (Edge Deployment)

```ini
[Unit]
Description=Avto ALPR Rust Tokio Server
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/rust_tokio_alpr_server
ExecStart=/opt/rust_tokio_alpr_server/rust_tokio_alpr_server \
  --bind 0.0.0.0:8080 \
  --workers 2 \
  --intra-threads 2
Restart=always
RestartSec=2
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
```
