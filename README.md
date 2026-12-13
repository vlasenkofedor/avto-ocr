# avto-ocr — Rust + Tokio ALPR Server (UA / EU License Plate Recognition)

Ultra-lightweight, multi-threaded **Rust + Tokio + Axum + ONNX Runtime (`ort`)** HTTP inference server for Ukrainian (DSTU 4278:2021, MVS 2026 special series, custom/vanity Cyrillic & Latin, two-line/square, transit) and European license plates.

Designed for edge SBCs (**Raspberry Pi**, **Orange Pi / RK3566 / RK3588**, **Intel Celeron / N100 / N150**) with **zero Python** and **zero OpenCV** dependencies.

---

## Why `avto-ocr`? (Key Advantages)

- **Top-Tier Edge Accuracy Without FP32 Bloat:** Default **A16W8** (`INT16` activations + `INT8` weights on `Conv/MatMul/Gemm`) delivers **100% FP32 accuracy parity** (`156/156` on `test_wog`, `99.60%` on `val_all[:1000]`, `99.51%` on `test_ocr_2025`, `100%` on `homoglyphs`) at just **4.44 MB** combined model size (`3.38 MB` detector + `1.06 MB` OCR).
- **Blazing CPU Speed (30 – 153+ FPS):** Pure-Rust inference with pre-allocated zero-copy worker buffers achieves **30.7 FPS** on 1 thread, **101.4 FPS** across 4 workers (`448×448`), **153.4 FPS** on 16:9 cameras (`448×256`), and **247.8 FPS** in crop-only mode.
- **Tiny Memory & Binary Footprint:** Single **26 MB** static-friendly Rust binary — no `libopencv_*` (300 MB+), no Python, no PyTorch. Runs from **116.6 MB Peak RSS**, fitting even on **512 MB Raspberry Pi Zero 2 W** boards.
- **Handles Every UA & EU Plate Format in One Pass:** Supports standard DSTU (`AA1234BB`), legacy 1995, red transit, EV (`Y`/`Z`), MVS 2026 special series (`JA`, `JB`, `XF`, `XG`), 2–3 line square/moto/hexagonal plates, Cyrillic & Latin vanity plates, and EU plates up to 10 characters.
- **Built-In DSTU Viterbi & Anti-FP Gates:** Probabilistic slot-aware Viterbi decoder (`0↔O`, `1↔I`, `8↔B`, `2↔Z`, `5↔S`, `6↔G`), deterministic homoglyph disambiguation (`canonical_key` + `fuzzy_key`), and geometry sanity gates cut false positives **4×** (`52.50% → 12.99%` on hard negatives).
- **Production Edge Ready:** Bounded ONNX worker pool (`AlprPool`), Linux SoC `ThermalGuard` telemetry in `/health`, raw JPEG + multipart HTTP endpoints, and optional `--features openvino` acceleration.

---

## Key Features

- **Pure-Rust Pre/Post-Processing:** Bilinear letterbox resize and 8×8 Gaussian elimination homography warp (`src/inference/image_ops.rs`) take **< 1 µs** per plate without `libopencv_*` bloat.
- **Bounded ONNX Worker Pool (`AlprPool`):** Pre-loads a fixed number of ONNX Runtime sessions behind a Tokio `Semaphore` + `spawn_blocking` (`src/inference/pool.rs`), sharing a single `ort::Environment` per process to prevent thread thrashing on 4-core SBCs.
- **UA / EU Plate Grammar & Canonical Normalization (`src/domain/normalizer.rs`):**
  - 58-character alphabet (digits + Latin + unique Ukrainian Cyrillic letters)
  - Marker-letter script disambiguation (`CYR_MARKERS` / `LAT_MARKERS`)
  - DSTU & MVS 2026 masks (`JA`, `JB`, `XF`, `XG`, `D\d{6}`, EU formats)
  - Outputs `raw_ocr`, `display_plate`, `dstu_cyrillic`, `canonical_key`, and `fuzzy_key` (`O↔0`, `I↔1`, `B↔8`, `Z↔2`, `S↔5`, `G↔6`)
- **Linux SoC Thermal Guard (`src/thermal.rs`):** Reads `/sys/class/thermal/thermal_zone*/temp` and reports `soc_temp_c` + thermal state (`normal` / `warm` / `hot` / `critical`) on `GET /health`.
- **Small Binary & Low RAM:** Release binary is **26 MB** (`opt-level = 3`, `lto = "thin"`, `strip = "symbols"`, `panic = "abort"`). Single-worker mode uses **109.6 MB Peak RSS**.

---

## Bundled Models (`models/`, 29 MB total)

All v2 ONNX models are included directly in `models/` (under GitHub's 100 MB file limit, no Git LFS required):

| File | Size | Input | Use Case |
|---|---:|---|---|
| `yolo26n_pose_v22_448_a16w8.onnx` | 3.4 MB | `448×448` | **Default** 4-corner detector (**v2.2 Polish + A16W8**: **97.22%** `UA val`, **92.38%** `test_kpi`, **100%** `test_wog` & `hard_conditions`) |
| `yolo26n_pose_v22_448_fp32.onnx` | 9.6 MB | `448×448` | **v2.2 Polish FP32** detector (fastest on non-VNNI x86 CPUs) |
| `yolo26n_pose_v2_448_a16w8.onnx` | 3.4 MB | `448×448` | Previous v2 detector (A16W8) |
| `yolo26n_pose_v2_448x256_a16w8.onnx` | 3.4 MB | `448×256` | **Fast 16:9 camera** detector (**A16W8 Conv+MatMul**, up to **153.4 FPS**) |
| `yolo26n_pose_v2_448_int8.onnx` | 3.5 MB | `448×448` | Pure INT8 detector (smallest RAM on 512 MB SBCs) |
| `yolo26n_pose_v2_448x256_int8.onnx` | 3.5 MB | `448×256` | Pure INT8 16:9 camera detector |
| `yolo26n_pose_v2_448_fp32.onnx` | 9.6 MB | `448×448` | Fastest on x86 CPUs without AVX-VNNI |
| `cct_xs_v22_gab_144x72_a16w8.onnx` | 1.3 MB | `144×72` | **Default** single-pass OCR (**v2.2 GAB + 5-Pass TTA Ensemble Distillation + A16W8**: **99.70%** `val_all[:1000]`, **99.59%** `test_ocr_2025`, **+0.46%** `test_custom`, **108–163 FPS**) |
| `cct_xs_v22_gab_144x72_int8.onnx` | 1.2 MB | `144×72` | **v2.2 GAB INT8** (**+0.54%** on `test_options2_2d`, **99.60%** `val_all[:1000]`) |
| `cct_xs_v22_gab_144x72_fp32.onnx` | 3.2 MB | `144×72` | **v2.2 GAB FP32** (fastest on non-VNNI x86 CPUs) |
| `cct_xs_v21_144x72_a16w8.onnx` | 1.1 MB | `144×72` | Previous v2.1 OCR (A16W8) |
| `cct_xs_v21_144x72_int8.onnx` | 1.0 MB | `144×72` | Pure INT8 OCR (minimum RAM/disk footprint) |
| `cct_xs_v21_144x72_fp32.onnx` | 3.0 MB | `144×72` | FP32 OCR (fastest on non-VNNI x86 CPUs) |

---

## Model Architecture, Training Dataset & Quality Metrics

### 1. Pipeline Architecture

The system executes in a **single forward pass** per stage without cascade classifiers, line splitting, or PyTorch/OpenCV runtime dependencies:

1. **4-Corner Pose Detector (`YOLO26n-pose v2`, `448×448` or `448×256`):**
   - Predicts bounding box + 4 ordered corner keypoints `[TL, TR, BR, BL]` for wide single-line, square two-line, 3-line motorcycle, and hexagonal tractor plates.
   - Exported with Static QDQ INT8 quantization (`3.5 MB`, detection head kept in FP32 for corner precision).
2. **Perspective Rectification (Pure Rust 8×8 Homography):**
   - Warps the 4-corner polygon (with outward safety margin) into `144×72` RGB and computes physical aspect ratio $R = W / H$ (`wide_single_line` vs `square_multiline`).
3. **Single-Pass OCR (`CCT-XS-v2.1`, `144×72 CoordConv2D`, `58` chars, `max_plate_slots=10`):**
   - Trained via knowledge distillation (`CCT-S-v2.1` teacher → `CCT-XS-v2.1` student) and quantized to Dynamic QInt8 (`1.0 MB`).
   - **58-character alphabet:** `10` digits (`0–9`) + `12` shared homoglyphs (`A B C E H I K M O P T X`) + `14` Latin-only (`D F G J L N Q R S U V W Y Z`) + `21` Ukrainian Cyrillic-only (`Б Г Ґ Д Є Ж З И Ї Й Л П У Ф Ц Ч Ш Щ Ь Ю Я`) + `_` pad token.

### 2. Training Datasets (Strict Anti-Leakage Deduplication)

All validation and test splits were strictly isolated from training using Auto.RIA IDs and 64-bit `dHash` deduplication (`1,977` leaking frames removed from detector train; `2,583` leaking crops removed from OCR train):

- **Pose Detector v2 (`31,087` training images):**
  - `31,374` 4-corner plate annotations (`18,161` single-line wide + `13,213` square/multi-line) sourced from Ukrainian `nomeroff-net/det-2026`, `roboflow/kpi-fork`, `CCPD 2019 / CCPD-Green` hard angles/blur/night, and mined hard false negatives.
  - `2,469` verified zero-plate hard-negative images (`ccpd_np`, Roboflow `vehicle-with-no-license-plate`, `car-no.-plate`) to suppress false positives on grilles, emblems, and road signs.
- **OCR v2.1 (`322,939` training rows):**
  - Real Ukrainian crops (`nomeroff-ocr-2025`, `ocr-1995`, `transit`, `custom` ×3, unsplit 2D `options2` ×4), `5,470×2` detector-guided real UA crops, external `synthetic-ua-lp` (Zenodo), and `40,000` photorealistic `synth_v2` plates (MVS 2026 prefixes, dealer frames, bolts, IR glare, 3D relief).

### 3. Detector Quality (`YOLO26n-pose v2 INT8`, `448×448`)

| Evaluation Split | Samples | v1 INT8 (`384`) | v2 INT8 (`448`) | Notes |
|---|---:|---:|---:|---|
| **UA `val`** (`IoU ≥ 0.50`) | 2,461 imgs | 96.14% | **96.85%** | Wide: **96.79%**, Square: **97.00%** |
| **UA `test_wog`** | 156 imgs | 100.0% | **99.36%** (**100.0%** FP32) | Mean corner error: `0.526 px` |
| **UA `test_kpi` (square)** | 156 plates | 87.18% | **87.74%** | Tiny background parked cars |
| **`false_negatives/06_hard_conditions`** | 300 imgs | 96.67% | **97.00%** | Extreme angles, blur, low light |
| **`test_ccpd_hard`** | 800 imgs | 99.38% | **99.88%** | Rotate / tilt / blur / night |
| **Polish EU (`car-plate-school`)** | 1,066 plates | 90.24% | **95.68%** | Cross-domain EU plates |
| **`IR-LPR` (`val` / `test`, eval-only)** | 2,000 imgs | 93.23% / 96.03% | **94.07% / 96.72%** | Unseen full-car domain |
| **`test_hard_neg` (False Positive Rate ↓)** | 1,162 imgs | 52.50% FP | **12.99% FP** | **4× fewer false positives** |

### 4. OCR Quality (`CCT-XS-v2.1 INT8`, `144×72`, 1.0 MB)

| Isolated Test Split | Samples | Exact Canonical (INT8) | Fuzzy Match (INT8) | FP32 / Notes |
|---|---:|---:|---:|---|
| **`test_ocr_2025`** (modern UA) | 2,453 | **99.51%** | **99.51%** | **99.55%** FP32 |
| **`test_ocr_1995`** (legacy UA) | 3,579 | **99.44%** | **99.44%** | — |
| **`test_zenodo`** (external synth) | 1,000 | **99.20%** | **99.20%** | — |
| **`test_transit`** (red transit) | 2,075 | **98.55%** | **98.55%** | — |
| **`test_options2_2d`** (real 2–3 line) | 928 | **95.15%** | **95.37%** | **95.58%** FP32 |
| **`test_custom`** (vanity Cyr/Lat) | 649 | **95.07%** | **95.53%** | — |
| **`test_synth`** (jitter + 10-char EU) | 3,000 | **90.63%** | **91.83%** | — |
| **`false_negatives/01_homoglyphs`** | 300 | **100.0%** | — | Full-frame E2E (`300/300`) |
| **`false_negatives/04_old_standard`** | 300 | **99.33%** | — | `99.67%` within 1 char |
| **`false_negatives/02_two_lines`** | 122 | **98.36%** | — | `99.18%` within 1 char |

---

## Measured Performance & Memory Benchmarks

Benchmarked end-to-end over HTTP (`POST /recognize` with raw JPEG `samples/00_full_wog_0.jpg`, 40 requests after warmup, Linux x86_64 host):

| Configuration | Workers × Threads | Concurrency | Throughput | HTTP Mean / p50 / p95 | Inference Mean | Peak RSS |
|---|---|---:|---:|---:|---:|---:|
| **A16W8 (INT16+INT8) 448×448** (min RAM) | `1 × 1` | 1 | **30.7 FPS** | `32.51 / 32.24 / 34.94 ms` | `30.10 ms` | **116.6 MB** |
| **A16W8 (INT16+INT8) 448×448** (2 streams) | `2 × 2` | 2 | **63.2 FPS** | `31.49 / 32.54 / 37.94 ms` | `28.96 ms` | **212.4 MB** |
| **A16W8 (INT16+INT8) 448×448** (4 streams) | `4 × 1` | 4 | **101.4 FPS** | `38.86 / 39.12 / 40.92 ms` | `35.96 ms` | **367.4 MB** |
| **A16W8 (INT16+INT8) 448×256** (16:9, 2 streams) | `2 × 2` | 2 | **87.7 FPS** | `22.45 / 21.49 / 26.58 ms` | `19.98 ms` | **157.6 MB** |
| **A16W8 (INT16+INT8) 448×256** (16:9, 4 streams) | `4 × 1` | 4 | **153.4 FPS** | `25.55 / 25.20 / 29.08 ms` | `22.80 ms` | **290.3 MB** |
| **INT8 448×448** (min RAM) | `1 × 1` | 1 | **25.9 FPS** | `38.60 / 38.61 / 38.91 ms` | `36.15 ms` | **109.6 MB** |
| **INT8 448×448** (4 streams) | `4 × 1` | 4 | **86.5 FPS** | `44.76 / 43.74 / 51.38 ms` | `41.67 ms` | **354.4 MB** |
| **INT8 448×256** (16:9 cameras) | `2 × 2` | 2 | **78.0 FPS** | `25.01 / 25.62 / 27.32 ms` | `22.26 ms` | **150.8 MB** |
| **FP32 448×448** (non-VNNI CPU) | `2 × 2` | 2 | **110.7 FPS** | `17.64 / 17.68 / 23.34 ms` | `15.10 ms` | **182.9 MB** |
| **INT8 Crop-Only** (`?crop=true`) | `2 × 2` | 2 | **247.8 FPS** | `7.95 / 7.51 / 10.18 ms` | `7.66 ms` | **75.3 MB** |

> **Why A16W8 (`Conv+MatMul+Gemm` INT16 activations + INT8 weights) is the default:** Pure INT8 activations caused minor quantization loss (`test_wog` `100% → 99.36%`, `val_all[:1000]` `99.60% → 99.30%`). Quantizing `Conv/MatMul/Gemm` with **INT16 (`QUInt16`)** activations completely restores **100% FP32 accuracy parity** (`156/156` on `test_wog`, `99.60%` on `val_all[:1000]`) while keeping total model pair size at **4.5 MB** (`3.4 MB + 1.1 MB`) and delivering **101.4 FPS** (`448×448`) and **153.4 FPS** (`448×256`) across 4 workers with pre-allocated zero-copy Rust worker buffers.

---

## Minimum Supported Hardware & SBC Matrix

Minimum requirements to run the standalone Rust binary:
- **OS:** Linux (`x86_64` or `aarch64` 64-bit)
- **RAM:** **512 MB** minimum with `--workers 1 --intra-threads 1` (**109.6 MB Peak RSS**); **1 GB+** recommended for multi-worker setups
- **Disk:** **~50 MB** (26 MB binary + 4.5 MB INT8 model pair)

| Device | CPU / Architecture | Min RAM | Recommended Flags | Expected Full-Frame Speed | Notes |
|---|---|---:|---|---|---|
| **Raspberry Pi Zero 2 W** | 4× Cortex-A53 @ 1.0 GHz (ARM64) | 512 MB | `--workers 1 --intra-threads 2` (`448×256`) | ~1.5–3 FPS | Absolute minimum viable SBC; keep swap disabled or zram enabled |
| **Raspberry Pi 3B+** | 4× Cortex-A53 @ 1.4 GHz (ARM64) | 1 GB | `--workers 1 --intra-threads 4` | ~3–5 FPS | Suitable for barrier/gate triggers (1–2 snapshots per car) |
| **Raspberry Pi 4 (2 GB+)** | 4× Cortex-A72 @ 1.5–1.8 GHz | 2 GB | `--workers 2 --intra-threads 2` | ~8–14 FPS | Solid for parking gates & single RTSP stream with motion gate |
| **Raspberry Pi 5 (4 GB+)** | 4× Cortex-A76 @ 2.4 GHz | 4 GB | `--workers 2 --intra-threads 2` | ~20–32 FPS | Handles real-time 1080p stream smoothly |
| **Orange Pi 5 (RK3588)** | 4× A76 + 4× A55 | 4 GB | `--workers 4 --intra-threads 1` | ~30–45 FPS | Pin workers to A76 big cores for lowest latency |
| **Intel Celeron J4125** | 4× Tremont @ 2.0–2.7 GHz | 4 GB | `--workers 2 --intra-threads 2` (`fp32`) | ~18–28 FPS | Use `fp32` models (no AVX-VNNI) |
| **Intel N100 / N150** | 4× Alder/Twin Lake E-cores (AVX-VNNI) | 4 GB | `--workers 2 --intra-threads 2` (or `4 × 1`) | ~35–60+ FPS | Optimal price/performance target; supports `--features openvino` |

---

## Quick Start

### 1. Build & Test

```bash
cargo test
cargo build --release
```

Optional Intel OpenVINO Execution Provider build (for Intel N100/N150 CPU/iGPU):

```bash
cargo build --release --features openvino
```

### 2. Run Server

Default configuration uses `models/yolo26n_pose_v2_448_int8.onnx` and `models/cct_xs_v21_144x72_int8.onnx`:

```bash
./target/release/rust_tokio_alpr_server --bind 0.0.0.0:8080 --workers 2 --intra-threads 2
```

For maximum throughput across 4 cores on multi-camera setups:

```bash
./target/release/rust_tokio_alpr_server --bind 0.0.0.0:8080 --workers 4 --intra-threads 1
```

For 16:9 cameras (faster detector):

```bash
./target/release/rust_tokio_alpr_server \
  --pose-model models/yolo26n_pose_v2_448x256_int8.onnx \
  --ocr-model models/cct_xs_v21_144x72_int8.onnx
```

---

## HTTP API Examples

### Health Check (includes SoC Thermal Guard)

```bash
curl -s http://127.0.0.1:8080/health
```

```json
{
  "status": "ok",
  "pool_size": 2,
  "intra_threads": 2,
  "pose_hw": [448, 448],
  "ocr_wh": [144, 72],
  "thermal": { "soc_temp_c": 46.2, "state": "normal" }
}
```

### Recognize Full Frame (`multipart/form-data`)

```bash
curl -s -F "image=@samples/00_full_wog_0.jpg" http://127.0.0.1:8080/recognize
```

### Recognize Raw JPEG Bytes (lowest HTTP overhead)

```bash
curl -s --data-binary "@samples/00_full_wog_0.jpg" \
  -H "Content-Type: image/jpeg" \
  http://127.0.0.1:8080/recognize
```

### Recognize Pre-Cropped Plate (`?crop=true`, skips detector)

```bash
curl -s -F "image=@samples/03_crop_cyr_0_ППБ5.jpg" \
  "http://127.0.0.1:8080/recognize?crop=true"
```

### Multi-Frame Video Stream (`POST /stream/frame`, Temporal Logit Fusion + Early Exit)

Accumulates weighted log-probabilities across frames for each tracked plate (`camera_id`) and skips OCR (`0.000 ms`) once consensus locks after 3 frames:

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
  --intra-threads 2 \
  --pose-model /opt/rust_tokio_alpr_server/models/yolo26n_pose_v2_448_int8.onnx \
  --ocr-model /opt/rust_tokio_alpr_server/models/cct_xs_v21_144x72_int8.onnx
Restart=always
RestartSec=2
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
```
