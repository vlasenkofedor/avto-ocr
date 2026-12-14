# 🇺🇦 avto-ocr — UA-Focused Rust + Tokio ALPR Server (with Latin / EU-Format Support)

![avto-ocr — Ultra-Fast Ukrainian & EU License Plate Recognition](docs/banner.jpg)

![CI](https://github.com/vlasenkofedor/avto-ocr/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/Code%20License-MIT-yellow.svg)
![E2E Hard-Case Exact Match](https://img.shields.io/badge/E2E%20Hard--Case%20Exact-97.73%25%20(1292%2F1322)-blue)
![OCR Modern UA](https://img.shields.io/badge/OCR%20Modern%20UA-99.59%25%20(0.066%25%20CER)-brightgreen)
![Models Size](https://img.shields.io/badge/Default%20Models-4.65%20MiB%20(A16W8)-brightgreen)
![Binary Size](https://img.shields.io/badge/Release%20Binary-25.98%20MiB-brightgreen)
![HTTP Throughput](https://img.shields.io/badge/HTTP%20Short%20Load-79.4%20req%2Fs%20(x86__64)-informational)
![Soak Test](https://img.shields.io/badge/24--72h%20Soak%20Test-NOT%20MEASURED-lightgrey)

---

## ✨ Key Highlights: Footprint, Speed & Accuracy

| | Pillar | Verified Specification |
|---|---|---|
| 📦 | **Tiny Model Footprint** | **`4.65 MiB`** combined (`YOLO26n-pose v2.2 A16W8` `3.38 MiB` + `CCT-XS v2.2 GAB A16W8` `1.27 MiB`) |
| 🦀 | **Zero-Bloat Native Binary** | **`25.98 MiB`** stripped Rust binary (`27,241,648` B), **zero Python**, **zero OpenCV**, **`203.9 ms`** cold start |
| 🧠 | **Low Memory Usage** | **`~114 MB`** Peak RSS (`1×1` worker), **`313 MB`** Peak RSS (`2×2` workers under 1,000-req load) |
| ⚡ | **Fast CPU Inference** | **`22.01 ms`** mean server inference (`14.56 ms` detect + `7.45 ms` OCR) — **`40.6 req/s`** (1 client) / **`79.4 req/s`** (4 clients, `2×2`) / **`163.0 req/s`** (`448×256` 16:9, `4×1`) / **`257.9 req/s`** crop-only (`?crop=true`) |
| 🇺🇦 | **UA-Focused ALPR (DSTU 4278:2021 & MVS 2026 + Latin/EU Formats)** | **`97.73%`** E2E Exact Match (`1,292/1,322` labeled hard-case imgs), **`99.59%`** OCR Exact Match (`0.066%` CER / `99.934%` char acc) on modern UA plates; native Cyrillic + Latin + 12-homoglyph disambiguation, 2-line/square, transit, EV, diplomatic & custom plates |
| 📡 | **Production Observability & CI** | Prometheus `GET /metrics` histograms (`alpr_request_duration_ms`, `alpr_pool_wait_ms`, `alpr_stage_detect_ms`, `alpr_stage_ocr_ms`), per-camera frame ordering (`frame_id`), vehicle-swap lock invalidation, bounded `StreamRegistry` (`256` cams / `300s` TTL), and GitHub Actions CI |

- **Scope:** CPU-optimized, production-oriented Rust ALPR engine for Ukrainian license plates (with Latin / EU-format support).
- **Audit Reports:** [ALPR_BENCHMARK_AUDIT_V2.md](docs/benchmark/ALPR_BENCHMARK_AUDIT_V2.md) *(current)* | [ALPR_BENCHMARK_AUDIT.md](docs/benchmark/ALPR_BENCHMARK_AUDIT.md) *(historical baseline `21bde4a`)* | [audit_v2_2026_12_13.json](benchmarks/audit_v2_2026_12_13.json) | [stage2_evidence_2026_12_13.json](benchmarks/stage2_evidence_2026_12_13.json)

---

## 📊 Metrics Summary (30-Second Overview)

Evidence labels: `MEASURED` (reproduced on current commit & dataset), `REPORTED` (from prior run log, not re-executed here), `RECALCULATED` (computed from verified raw counts), `ESTIMATED` (extrapolated, not measured on target hardware), `NOT MEASURED` / `NOT VALIDATED`.

| Metric | Result | Evaluation Scope | Status |
|---|---:|---|---|
| 🎯 **UA End-to-End Exact Match** | **97.73%** (`1,292/1,322`, 95% CI `[96.78, 98.41]`) | `false_negatives/manifest.csv` (5 labeled hard-case categories, `POST /recognize`, strict EU filter) | `MEASURED` |
| 🔍 **Hard-Condition Accepted Rate** | **72.33%** (`217/300`, 95% CI `[67.01, 77.09]`) | `false_negatives/06_hard_conditions` (no text GT; strict EU filter rejects low-conf noise; baseline `21bde4a` was `95.67%`) | `MEASURED` |
| 🔤 **OCR Exact Match (Modern UA)** | **99.59%** (`2,409/2,419` unseen, CI `[99.24, 99.78]`; **`0.066%` CER**) | `test_ocr_2025`: `0` exact image duplicates; `34/2,453` (`1.39%`) plate-string overlaps; separate unseen-plate eval (`2,419` imgs) | `MEASURED` |
| 📐 **Detector Quality (`UA val`, `A16W8`)** | **P `93.30%` / R `97.15%`** (`mIoU 0.899`, `0.0756 FP/img`) | `2,461` imgs (`2,665` GT boxes, `IoU ≥ 0.50`, `conf ≥ 0.25`); PyTorch `mAP@50 = 97.22%`, `mAP@50:95 = 80.06%` (`REPORTED`) | `MEASURED` |
| 🇨🇳 **CCPD Stress Detector Recall** | **100.0%** (`700/700` across 7×100 subsets, `v2.2 A16W8`) | Foreign-domain Chinese plates (detector only; separate historical `test_ccpd_hard` `800` imgs `v2 INT8` = `99.88%` `REPORTED`) | `MEASURED` |
| 🚫 **Single-Frame False Positive Rate** | **1.00%** (`2/200`, 95% CI `[0.27, 3.57]`) | `hard_neg` zero-plate images (`POST /recognize`, down from `2.00%` after closing loose EU mask) | `MEASURED` |
| 🔐 **Temporal 3-Frame Negative Check** | **0.00%** (`0/200` locked, 95% CI `[0.00, 1.88]`) | `POST /stream/frame` (`tracker.rs:107` fixed); `<0.01%` event-level FAR **NOT VALIDATED** (needs `≥30,000` real negative approaches) | `MEASURED` (`n=200`) / `NOT VALIDATED` (`<0.01%`) |
| ⚡ **HTTP Short Load Throughput** | **79.4 req/s** (`1,000/1,000` ok, `0` timeouts) | `1,000` reqs (`4` clients, `2×2` workers, `736×1321` JPEG, Ryzen 9 9950X) | `MEASURED` |
| ⏱️ **HTTP Short Load p95 / p99 Latency** | **58.41 ms** / **62.65 ms** (max `70.06 ms`) | Same `1,000`-req short load (`mean 50.21 ms`, `p50 49.21 ms`; sequential `mean 24.35 ms`) | `MEASURED` |
| ⏳ **24–72 h Long-Running Soak Test** | Not available | Multi-camera stability, memory leak & thermal throttle verification | `NOT MEASURED` |

> ⚠️ **Important:** Test-set accuracy is **not** production accuracy. `false_negatives/manifest.csv` is a curated hard-case benchmark, not a random traffic sample. Do **not** deploy for unattended automated barrier control until event-level False Acceptance Rate is validated on `≥30,000` real negative vehicle approaches and an external whitelist/authorization layer is integrated.

---

## 🎯 1. End-to-End & OCR Accuracy

### 1.1 End-to-End Exact Match (`POST /recognize`, `MEASURED`)

Evaluated on live `POST /recognize` (`workers=2, intra_threads=2`). **Accepted Results** counts images that produced at least one plate after passing YOLO, geometry validation, OCR, and the Joint Anti-FP Gate (raw YOLO detector recall on the `1,322` labeled images is **`1,322/1,322 = 100.00%`**, see §1.2).

| Category (`false_negatives/manifest.csv`) | Images | Accepted Results | Accepted Rate (95% Wilson CI) | Exact Matches | End-to-End Exact Match (95% Wilson CI) |
|---|---:|---:|---:|---:|---:|
| `01_homoglyphs` | 300 | 300 | 100.00% `[98.74, 100.00]` | 299 | **99.67%** `[98.14, 99.94]` |
| `02_two_lines` | 122 | 122 | 100.00% `[96.95, 100.00]` | 117 | **95.90%** `[90.76, 98.24]` |
| `03_transit` | 300 | 300 | 100.00% `[98.74, 100.00]` | 293 | **97.67%** `[95.26, 98.87]` |
| `04_old_standard` | 300 | 300 | 100.00% `[98.74, 100.00]` | 298 | **99.33%** `[97.60, 99.82]` |
| `05_custom` | 300 | 298 | 99.33% `[97.60, 99.82]` | **285** | **95.00%** `[91.92, 96.95]` |
| **Weighted Aggregate (current, strict EU filter)** | **1,322** | **1,320** | **99.85%** `[99.45, 99.96]` | **1,292** | **97.73%** `[96.78, 98.41]` |
| *Historical baseline (`21bde4a`)* | *1,322* | *1,320* | *99.85%* | *1,291* | *97.66% `[96.69, 98.34]`* |
| `06_hard_conditions` *(no text GT)* | 300 | **217** | **72.33%** `[67.01, 77.09]` | N/A | No text ground truth *(strict Anti-FP rejects low-conf noise)* |

### 1.2 End-to-End Failure Stage Decomposition (`1,322` Labeled Images, `MEASURED`)

Exact attribution of all `30` non-exact-match outcomes (`1,292 / 1,320 = 97.88%` conditional exact match among accepted results):

| Pipeline Stage | Failures | Share of `1,322` | Notes |
|---|---:|---:|---|
| Raw detector miss (`conf < 0.25`) | **0** | 0.00% | Detector localized a plate candidate on all `1,322/1,322` labeled images |
| Geometry / aspect gate rejection | **0** | 0.00% | Zero valid plates rejected by geometry filter |
| Joint Anti-FP Gate rejection | **2** | 0.15% | Both in `05_custom` (detected by YOLO, filtered by non-standard `ocr_conf`/`entropy` gate) |
| OCR decoding error (incl. warp/crop) | **28** | 2.12% | Character substitution/insertion/deletion on accepted results *(down from `29` in `21bde4a`)* |
| Character normalization error | **0** | 0.00% | Zero cases where raw OCR matched GT but normalization corrupted it |
| **Total Non-Exact Outcomes** | **30** | **2.27%** | `1,292` exact matches + `30` failures = `1,322` |

### 1.3 OCR Character-Level Metrics & Strict vs Normalized Exact Match (`MEASURED`)

Direct evaluation of `cct_xs_v22_gab_144x72_a16w8.onnx` on ground-truth plate crops (not directly comparable to full-frame E2E). **Strict Exact Match** compares the raw decoded string directly against raw GT; **Normalized Exact Match** applies `normalize_canonical()` (uppercase, strip non-alphanumeric, map 12 Cyrillic homoglyphs `АВСЕНІКМОРТХ` → Latin `ABCEHIKMOPTX`).

| Test Split (`n`) | Strict Exact | Normalized Exact (95% CI) | Unseen-Plate Exact (`n`) | Char Acc | CER | Sub / Ins / Del | Top Character Confusions (`GT→Pred`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `test_ocr_2025` (`2,453`) | **99.59%** | **99.59%** `[99.25, 99.78]` | **99.59%** (`2,409/2,419`) | **99.934%** | **0.066%** | `0.041 / 0.010 / 0.015%` | `T→X (1)`, `M→H (1)`, `O→C (1)`, `0→8 (1)` |
| `test_transit` (`2,075`) | **99.08%** | **99.08%** `[98.57, 99.41]` | **99.08%** (`2,047/2,066`) | **99.873%** | **0.127%** | `0.127 / 0.000 / 0.000%` | `7→2 (2)`, `4→2 (2)`, `0→1 (2)` |
| `test_options2_2d` (`928`) | **95.47%** | **95.47%** `[93.94, 96.63]` | **94.30%** (`695/737`) | **97.876%** | **2.124%** | `1.376 / 0.344 / 0.404%` | `1→0 (3)`, `8→5 (3)`, `8→7 (2)`, `7→2 (2)` |
| `test_custom` (`649`) | **94.76%** | **94.76%** `[92.77, 96.23]` | **94.50%** (`447/473`) | **98.564%** | **1.436%** | `0.663 / 0.387 / 0.387%` | `Й→И (3)`, `B→8 (2)`, `Л→N (1)`, `Q→O (1)` |
| `test_ocr_1995` (`3,579`) | — | `99.41%` (`REPORTED`) | **98.95%** (`660/667`) | — | — | — | Contains `738` SHA-256 dups (see §6) |
| `test_synth` (`3,000`) | — | `91.03%` (`REPORTED`) | — | — | — | — | Synthetic 10-char EU + jitter |
| `val_all` (`11,744`) | — | `96.534%` (`REPORTED`) | — | — | — | — | Full val (`val_all[:1000]` = `99.70%`) |

---

## 🔍 2. Detection Quality, EU Coverage & Foreign-Domain Robustness

### 2.1 Detector Localization Quality (`YOLO26n-pose v2.2`, `448×448`)

Deployed `yolo26n_pose_v22_448_a16w8.onnx` evaluated via greedy confidence-sorted matching (`IoU ≥ 0.50`, `conf ≥ 0.25`) alongside PyTorch Ultralytics `mAP` from `eval_metrics.json`:

| Split | Images / GT Boxes | Precision (`A16W8`) | Recall (`A16W8`) | FP / Image | Mean IoU | PyTorch `mAP@0.50` / `mAP@0.50:0.95` (`REPORTED`) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `UA val` | `2,461` / `2,665` | **93.30%** | **97.15%** (`2,589/2,665`) | `0.0756` | **0.8990** | `97.22%` / `80.06%` (Pose `96.79%` / `94.33%`) | `MEASURED` / `REPORTED` |
| `UA test_wog` | `156` / `157` | **94.01%** | **100.00%** (`157/157`) | `0.0641` | **0.8636** | — | `MEASURED` |
| `UA test_kpi` | `299` / `315` | **84.80%** | **92.06%** (`290/315`) | `0.1739` | **0.9010** | `88.43%` / `72.64%` (Pose `81.62%` / `74.91%`) | `MEASURED` / `REPORTED` |
| `hard_conditions` | `233` (PT) / `300` (HTTP) | — | **100.0%** (PT) / **95.67%** (HTTP) | — | — | — | `REPORTED` / `MEASURED` |

### 2.2 European Country Coverage Matrix

While the OCR alphabet supports full Latin (`A–Z`, `0–9`) and synthetic EU plates (`test_synth`, `91.03%`), real-world production validation is currently confirmed **only for Ukraine**:

| Country | Real Images Tested | Synthetic Tested | Exact Match | Status |
|---|---:|---:|---:|---|
| 🇺🇦 **Ukraine** | `1,322` E2E + `9,684` OCR crops | Included in train | **97.66%** E2E / **99.59%** modern OCR | `MEASURED` |
| 🇵🇱 Poland | — | In `test_synth` mix | — | `NOT VALIDATED` *(detector recall `95.68%` on Roboflow `car-plate-school` `REPORTED`)* |
| 🇩🇪 Germany | — | In `test_synth` mix | — | `NOT VALIDATED` |
| 🇫🇷 France | — | In `test_synth` mix | — | `NOT VALIDATED` |
| 🇷🇴 Romania | — | In `test_synth` mix | — | `NOT VALIDATED` |
| 🇨🇿 Czech Republic | — | In `test_synth` mix | — | `NOT VALIDATED` |
| 🇸🇰 Slovakia | — | In `test_synth` mix | — | `NOT VALIDATED` |
| 🇪🇺 Other EU | — | `3,000` (`test_synth`) | `91.03%` (synthetic only) | `NOT VALIDATED` (real traffic) |

### 2.3 CCPD Foreign-Domain Stress Test (`MEASURED`, Chinese Plates)

CCPD contains **Chinese license plates** outside the UA/EU OCR alphabet. Do **not** treat CCPD HTTP acceptance as UA/EU OCR accuracy. Two distinct CCPD benchmarks exist:
1. **Current Audited Stress Test (`v2.2 A16W8`, `700` images = 7 subsets × 100, `MEASURED`):** `100%` (`700/700`) raw detector recall & geometry gate; `464/700` (`66.29%`) accepted by `POST /recognize`.
2. **Historical Detector-Only Eval (`v2 INT8`, `test_ccpd_hard`, `800` images, `REPORTED`):** `99.88%` (`799/800`) detector recall.

| CCPD Subset (`n=100`, `v2.2 A16W8`) | Raw Detector Recall | Geometry Passed | Live `POST /recognize` Accepted | Filtered by OCR + Anti-FP Gate |
|---|---:|---:|---:|---:|
| `ccpd_db` (night/dark) | **100/100 (100.0%)** | 100/100 | 78/100 (78.0%) | 22 |
| `ccpd_tilt` (perspective) | **100/100 (100.0%)** | 100/100 | 73/100 (73.0%) | 27 |
| `ccpd_rotate` (steep angle) | **100/100 (100.0%)** | 100/100 | 69/100 (69.0%) | 31 |
| `ccpd_weather` (rain/snow) | **100/100 (100.0%)** | 100/100 | 69/100 (69.0%) | 31 |
| `ccpd_fn` (far/near distance) | **100/100 (100.0%)** | 100/100 | 62/100 (62.0%) | 38 |
| `ccpd_challenge` (extreme) | **100/100 (100.0%)** | 100/100 | 60/100 (60.0%) | 40 |
| `ccpd_blur` (motion blur) | **100/100 (100.0%)** | 100/100 | 53/100 (53.0%) | 47 |

---

## 🛡️ 3. False-Positive Behavior & Access-Control Boundaries

Four distinct operations must **not** be conflated: **(1)** Recognition accepted by HTTP gate → **(2)** Valid UA/EU format match → **(3)** External whitelist match → **(4)** Barrier authorization. This server implements **(1)** and **(2)** and outputs `canonical_key` / `fuzzy_key`; **(3)** and **(4)** are external.

- **Single-Frame Anti-FP Gate (`src/domain/normalizer.rs`):** Strict UA DSTU matches require `det_conf ≥ 0.25`, `ocr_conf ≥ 0.42`, `len ≥ 6`; all other reads (structured EU formats & custom plates) require `det_conf ≥ 0.35`, `ocr_conf ≥ 0.60`, `mean_entropy ≤ 1.25`, `len ≥ 3`.
- **Temporal Tracking (`POST /stream/frame`):** Per-camera serialized execution (`tokio::sync::Mutex` per `camera_id`, parallel across different cameras), monotonic `frame_id` out-of-order rejection, IoU tracking + weighted log-probability fusion + lock after `≥3` consecutive frames (`conf ≥ 0.96`). To prevent vehicle-swap plate inheritance, **any absence gap (`≥1` missed frame) invalidates the lock**, and continuous locked tracks run **periodic OCR revalidation every 10 frames**. Bounded to `256` active cameras (`300s` idle TTL + LRU eviction) and `64` tracks/camera.

### Negative Scenarios & Unsupported-Domain Acceptance Rate (`MEASURED` / `NOT MEASURED`)

> **Terminology note:** **Unsupported-Domain Acceptance Rate** measures how often out-of-domain foreign plates (Chinese CCPD) produce an accepted HTTP response — it is **not** an access-control False Acceptance Rate (whitelist & barrier authorization are external).

| Scenario | Samples / Events | Accepted | Rate (95% Wilson CI) | Status |
|---|---:|---:|---:|---|
| Zero-plate hard negatives (`POST /recognize`, single-frame, strict EU filter) | `200` images | `2` | **1.00%** `[0.27, 3.57]` *(was `2.00%`)* | `MEASURED` |
| Zero-plate hard negatives (`POST /stream/frame`, 3-frame lock) | `200` static events | **0** | **0.00%** `[0.00, 1.88]` | `MEASURED` *(does not prove `<0.01%`)* |
| **Unsupported-Domain Acceptance Rate** (CCPD Chinese → HTTP accept, strict EU filter) | `700` images | `240` | **34.29%** `[30.86, 37.88]` *(down from `66.29%`)* | `MEASURED` |
| **Unsupported-Domain Acceptance Rate** (CCPD Chinese → strict UA DSTU match) | `700` images | `238` | **34.00%** `[30.58, 37.59]` | `MEASURED` |
| Empty road / vehicles without plates / ad boards / reflections / partial plates | — | — | — | `NOT MEASURED` |
| Independent negative vehicle approaches (`<0.01%` claim) | `≥30,000` needed | — | **NOT VALIDATED** | `NOT MEASURED` |

---

## ⚡ 4. Performance, Latency Breakdown & Hardware

Measured on **AMD Ryzen 9 9950X (Linux x86_64)** using `samples/00_full_wog_0.jpg` (`736×1321` JPEG), `workers=2, intra_threads=2`. Cold-start + ONNX model load time (`2×2` workers): **`203.9 ms`** (`MEASURED`).

### 4.1 Component Latency Breakdown (`200` Sequential Requests, `MEASURED`)

| Pipeline Component | Mean | p95 | p99 | Included Work |
|---|---:|---:|---:|---|
| HTTP + JPEG decode + JSON (`rtt - total_ms`) | **2.34 ms** | 2.49 ms | 2.57 ms | TCP/HTTP parsing, `image::load_from_memory`, JSON serialize |
| YOLO Detector (`det_ms`) | **14.56 ms** | 14.88 ms | 16.87 ms | Letterbox `448×448` + `YOLO26n-pose A16W8` ONNX + NMS |
| Corner Ordering & Geometry (`warp_ms`) | **<0.01 ms** | 0.00 ms | 0.00 ms | Clockwise corner sort + aspect/size validation |
| Perspective Warp + OCR + Gate (`ocr_ms`) | **7.45 ms** | 8.27 ms | 8.55 ms | Perspective warp `144×72` + `CCT-XS GAB A16W8` + Viterbi + Gate |
| **Server Total (`total_ms`)** | **22.01 ms** | **22.91 ms** | **24.19 ms** | Full in-process inference |
| **Client End-to-End RTT** | **24.35 ms** | **25.34 ms** | **26.72 ms** | Full HTTP round-trip |

### 4.2 Concurrency Scaling (`2×2` Workers, `200` Reqs/Level, `MEASURED`) & Historical Configs

| Benchmark / Concurrency | Requests | Workers × Threads | Clients | Throughput | Mean / p50 / p95 / p99 | Peak RSS | Status |
|---|---:|---|---:|---:|---|---:|---|
| Concurrency `1` (`v2.2 A16W8`) | 200 | `2 × 2` | 1 | **40.6 req/s** | `24.59 / 24.35 / 26.43 / 30.47 ms` | — | `MEASURED` |
| Concurrency `2` (`v2.2 A16W8`) | 200 | `2 × 2` | 2 | **75.1 req/s** | `26.42 / 26.05 / 29.85 / 31.82 ms` | — | `MEASURED` |
| Concurrency `4` (`v2.2 A16W8`) | 200 | `2 × 2` | 4 | **78.4 req/s** | `50.51 / 49.93 / 60.59 / 63.49 ms` | — | `MEASURED` |
| Concurrency `8` (`v2.2 A16W8`) | 200 | `2 × 2` | 8 | **75.8 req/s** | `103.62 / 102.56 / 121.78 / 126.27 ms` | — | `MEASURED` |
| **1,000-req Short Load** (`v2.2 A16W8`, hardened) | 1,000 | `2 × 2` | 4 | **79.4 req/s** (`0` errs) | `50.21 / 49.21 / 58.41 / 62.65 ms` (max `70.06`) | `313.0 MB` | `MEASURED` |
| Single-Worker Baseline (`v2.2 A16W8`) | 40 | `1 × 1` | 1 | **32.3 req/s** | `30.91 / 30.83 / 31.72 / — ms` | `114.4 MB` | `REPORTED` |
| 4-Worker Throughput (`v2.2 A16W8`) | 40 | `4 × 1` | 4 | **108.1 req/s** | `35.94 / 35.14 / 41.19 / — ms` | `363.7 MB` | `REPORTED` |
| 16:9 `448×256` Detector (`v2.2 GAB`) | 40 | `4 × 1` | 4 | **163.0 req/s** | `24.18 / 23.81 / 27.06 / — ms` | `280.9 MB` | `REPORTED` |
| Crop-Only (`?crop=true`) | 40 | `2 × 2` | 2 | **257.9 req/s** | `7.54 / 7.31 / 9.04 / — ms` | `75.4 MB` | `REPORTED` |
| **24–72 h Long-Running Soak Test** | — | — | — | Not available | Not available | — | `NOT MEASURED` |

### 4.3 Real ARM64 Hardware Benchmark (`MEASURED`, Raspberry Pi 3 Model B Rev 1.2)

Cross-compiled to `aarch64-unknown-linux-gnu` (`-C target-cpu=cortex-a53`, `25.91 MiB` stripped binary) and measured directly on **Raspberry Pi 3 Model B Rev 1.2** (`4× ARM Cortex-A53 @ 1.2 GHz`, `894 MB` RAM, `0` swap, Ubuntu `aarch64`, kernel `7.0.0-1024-raspi`, CPU governor `performance`). Full HTTP integration & fault-injection suite (`benchmarks/ci_smoke_test.py`) **PASSED** on-device with identical plate predictions (`AB1395IH`, `ППБ5`). Artifacts: [rpi3_benchmark_2026_12_14.json](benchmarks/rpi3_benchmark_2026_12_14.json) | [rpi3_optimized_2026_12_14.json](benchmarks/rpi3_optimized_2026_12_14.json).

| Profile (`Raspberry Pi 3B`) | Workers × Threads | Throughput | Speedup vs `A16W8` | p50 / p95 RTT | Detect / OCR Mean | Peak RSS | SoC Temp |
|---|---|---:|---:|---|---|---:|---:|
| *Baseline:* `448×448` `A16W8` (`736×1321` JPG) | `1 × 4` (c=1) | `0.55 req/s` | `1.0×` | `1806.7 / 1834.9 ms` | `1238.1 / 492.3 ms` | `140.9 MB` | `40.8→45.1 °C` |
| *Baseline:* `448×256` `A16W8` (`736×1321` JPG) | `1 × 4` (c=1) | `0.75 req/s` | `1.4×` | `1325.1 / 1366.5 ms` | `760.8 / 489.4 ms` | `119.8 MB` | `46.2 °C` |
| **`448×256` `FP32` + `CCT-XS FP32`** (`736×1321` JPG) | `1 × 4` (c=1) | **1.47 req/s** | **2.7×** | `680.3 / 685.8 ms` | `471.9 / 133.1 ms` | `108.2 MB` | `40.2→45.1 °C` |
| **`448×256` `INT8 (A8W8)` + `CCT-XS INT8`** (`736×1321` JPG) | `1 × 4` (c=1) | **1.53 req/s** | **2.8×** | `646.8 / 666.3 ms` | `345.0 / 230.1 ms` | `88.8 MB` | `44.0→45.1 °C` |
| **`320×192` `FP32` + `CCT-XS FP32`** (`640px` RTSP sub-stream) | `2 × 2` (c=2) | **2.13 req/s** | **3.9×** | `932.5 / 951.1 ms` | `465.3 / 440.4 ms` | `126.1 MB` | `47.2→48.3 °C` |
| **`/stream/frame` (`320×192 FP32`, locked stream)** | `1 × 4` (c=1) | **2.29 req/s** | **4.2×** | `435.7 / 438.5 ms` | `278.6 / 132.4 ms` | `92.4 MB` | `48.3 °C` |
| **`/stream/frame?motion_gate=true`** (static gate scene) | `1 × 4` (c=1) | **38.33 req/s** | **69.7×** | `24.9 / 25.1 ms` | `0.0 / 0.0 ms` | `83.9 MB` | `48.3→47.2 °C` |
| **Crop-only (`?crop=true`, `CCT-XS FP32`)** | `1 × 4` (c=1) | **7.14 req/s** | **3.6×** *(vs `2.01` `A16W8`)* | `138.8 / 139.4 ms` | `0.0 / 132.1 ms` | `79.2 MB` | `47.2→47.8 °C` |

> **Key ARMv8.0 Cortex-A53 insight:** On Cortex-A53 (which lacks ARMv8.2 `dotprod` INT8 instructions), `A16W8` `QLinearConv` falls back to slow scalar dequantization (`489 ms` OCR), whereas **NEON `FP32`** runs OCR in **`132 ms` (3.7× faster, `7.14 req/s`)** and **`INT8 (A8W8)`** cuts `448×256` detector latency from `761 ms` to **`345 ms`**. Combining `320×192 FP32` + `CCT-XS FP32` + `/stream/frame` reaches **`2.13–2.29 req/s`** active and **`38.33 req/s`** on static scenes (`motion_gate=true`) with `79–126 MB` Peak RSS and zero thermal throttling (`≤48.3 °C`). Optional `--features xnnpack` is wired in `Cargo.toml` for custom ONNX Runtime builds with XNNPACK EP.

### 4.4 Edge Hardware Matrix (`MEASURED` on Pi 3B; `ESTIMATED` on Other SBCs)

| Target Device | Architecture | Min RAM | Recommended Flags | Full-Frame Speed | Status |
|---|---|---:|---|---|---|
| Raspberry Pi Zero 2 W | 4× Cortex-A53 @ 1.0 GHz | 512 MB | `--workers 1 --intra-threads 4` (`320×192 FP32`) | ~1.4–1.8 req/s | `ESTIMATED` |
| **Raspberry Pi 3 Model B** | **4× Cortex-A53 @ 1.2 GHz** | **1 GB** | `--workers 1 --intra-threads 4` (`320×192` / `448×256` `FP32`/`INT8`) | **1.53–2.29 req/s** (`7.14` crop / `38.3` motion-gated) | **`MEASURED`** |
| Raspberry Pi 4 (2 GB+) | 4× Cortex-A72 @ 1.5–1.8 GHz | 2 GB | `--workers 2 --intra-threads 2` | ~2.5–5 req/s | `ESTIMATED` |
| Raspberry Pi 5 (4 GB+) | 4× Cortex-A76 @ 2.4 GHz (`dotprod`) | 4 GB | `--workers 2 --intra-threads 2` | ~12–22 req/s | `ESTIMATED` |
| Orange Pi 5 (RK3588) | 4× A76 + 4× A55 (`dotprod`) | 4 GB | `--workers 4 --intra-threads 1 --pin-big-cores` | ~20–35 req/s | `ESTIMATED` |
| Intel Celeron J4125 | 4× Tremont @ 2.0–2.7 GHz | 4 GB | `--workers 2 --intra-threads 2` | ~12–20 req/s | `ESTIMATED` |
| Intel N100 / N150 | 4× Alder/Twin Lake (`AVX-VNNI`) | 4 GB | `--workers 4 --intra-threads 1` | ~35–55 req/s | `ESTIMATED` |

---

## ⚙️ 5. Operational Specifications (API, Reliability & Deployment)

### 5.1 API Contract

Max request body: **`16 MiB`** (`DefaultBodyLimit::max(16 * 1024 * 1024)`). Accepts raw image bytes (`image/jpeg`, `image/png`, `image/webp`, `image/bmp`) or `multipart/form-data` (`image` / `file` field).

| Endpoint | Purpose | Status Codes | Status |
|---|---|---|---|
| `GET /health` | Readiness, worker config, `in_flight`, active cameras/tracks, Linux SoC thermal state | `200 OK` | Implemented |
| `GET /metrics` | Prometheus histograms (`alpr_request_duration_ms`, `alpr_pool_wait_ms`, `alpr_stage_detect_ms`, `alpr_stage_ocr_ms`) & counters | `200 OK` | Implemented |
| `POST /recognize[?crop=true]` | Single-image detection + OCR + normalization (`?crop=true` skips YOLO) | `200 OK`, `400 Bad Request`, `500 Internal Error` | Implemented |
| `POST /stream/frame?camera_id=<id>[&frame_id=<u64>][&motion_gate=true]` | Per-camera serialized IoU tracking, monotonic `frame_id` guard, optional 64×36 Motion Gate, gap-reset & periodic revalidation (`camera_id`: `1..=128` B) | `200 OK`, `400 Bad Request`, `500 Internal Error` | Implemented |

<details>
<summary>Example JSON responses (<code>GET /health</code> &amp; <code>POST /recognize</code>)</summary>

```json
// GET /health
{"status":"ok","pool_size":2,"intra_threads":2,"pose_hw":[448,448],"ocr_wh":[144,72],"thermal":{"soc_temp_c":42.5,"state":"normal"}}

// POST /recognize
{
  "plates": [{
    "text": "AA1234BB", "dstu_text": "AA1234BB", "canonical_key": "AA1234BB", "fuzzy_key": "AA123488",
    "raw_ocr": "AA1234BB", "script": "standard_latin", "shape": "wide",
    "det_conf": 0.94, "ocr_conf": 0.996, "bbox_xyxy": [210.1, 480.3, 412.7, 526.8], "corners": [...]
  }],
  "timings_ms": {"det_ms": 14.5, "warp_ms": 0.0, "ocr_ms": 7.4, "total_ms": 21.9}
}
```
</details>

### 5.2 Reliability Smoke Tests (`MEASURED`, Commit `0412112`)

| Fault / Stress Scenario | Observed Result | Status |
|---|---|---|
| Empty request body (`0 B`) | `400 Bad Request` (`missing image field`) | `PASS` |
| Corrupt JPEG header/bytes | `400 Bad Request` (`invalid or unsupported image payload`) | `PASS` |
| Unsupported payload (`text/plain`) | `400 Bad Request` | `PASS` |
| Oversized payload (`17 MiB > 16 MiB` limit) | `400 Bad Request` (rejected cleanly by body limit) | `PASS` |
| `16` concurrent `/stream/frame` calls on same `camera_id` (`8` threads) | `16/16` returned `200 OK`, zero panics | `PASS` |
| `/health` check post-fault suite | `200 OK` | `PASS` |

### 5.3 Deployment Requirements

- **OS / Arch:** Tested on Linux `x86_64` (Ubuntu) and Linux `aarch64` (**Raspberry Pi 3 Model B Rev 1.2**, `894 MB` RAM, `0` swap). Other SBCs (Pi 5 / RK3588 / N100) remain `ESTIMATED`.
- **Runtime:** ONNX Runtime via `ort 2.0.0-rc.15` (CPU EP default; optional Intel OpenVINO EP via `--features openvino`).
- **Minimum Resources:** `≥512 MB` RAM (`1×1` uses `~114 MB` RSS), `1–4` CPU cores, `~31 MiB` disk (`25.98 MiB` binary + `4.65 MiB` models).

---

## 📜 6. Dataset Integrity, Model & Dataset Provenance

### 6.1 Layered Leakage Audit (`MEASURED` vs `train_v2_ocr.csv`: `266,453` files / `257,176` SHA-256)

- **Image-independent (`0` SHA-256 dups):** `test_ocr_2025` (`34/2,453 = 1.39%` plate-string overlap), `test_transit` (`9/2,075 = 0.43%`), `test_options2_2d` (`191/928 = 20.58%`).
- **Splits with exact SHA-256 overlap:** `test_ocr_1995` (`738/3,579` SHA-256 dups, `81.36%` plate overlap) and `test_custom` (`66/649` SHA-256 dups, `27.12%` plate overlap). Unseen-plate-string accuracy is reported separately in §1.3.

### 6.2 Model & Dataset Provenance & Licensing

> **Legal Notice:** The **MIT License** in [LICENSE](LICENSE) applies to the **Rust server source code**. Model weights and training/evaluation datasets carry separate upstream licenses — verify compliance before commercial deployment.

| Artifact | Origin / Upstream | License / Usage Terms | Role in Project |
|---|---|---|---|
| **Rust ALPR Server** (`src/`) | Original (`vlasenkofedor/avto-ocr`) | **MIT** | Production inference service |
| **ONNX Runtime** (`ort 2.0.0-rc.15`) | Microsoft ONNX Runtime + `pykeio/ort` | **MIT** / Apache-2.0 | Inference runtime |
| **Detector (`YOLO26n-pose v2.2`)** | Ultralytics YOLO26 architecture, fine-tuned weights | Upstream Ultralytics **AGPL-3.0** (commercial license required for closed-source distribution) | Plate + 4-corner pose detection |
| **OCR (`CCT-XS v2.2 GAB`)** | `fast-plate-ocr` (ankandrew) architecture + custom 2D-RPB GAB weights | Upstream **MIT** | 58-char UA/EU OCR |
| **Nomeroff / Auto.RIA datasets** | `ria-com/nomeroff-net` | No explicit commercial license in public index (verify before commercial use) | UA train / val / test |
| **Synthetic Ukrainian LP (Zenodo)** | PAIS 2024 diffusion dataset (`zenodo.org/records/13342103`) | **CC BY 4.0** | Synthetic UA training/eval |
| **Roboflow Hard Negatives & KPI** | Roboflow Universe (`vehicle-with-no-license-plate`, `car-plate-school`, `car-no.-plate`) | **CC BY 4.0** | Hard negatives & UA square eval |
| **CCPD 2019** | `detectRecog/CCPD` | **MIT** | Foreign-domain detector stress test |
| **IR-LPR / BDD100K** | `mut-deep/IR-LPR`, UC Berkeley BDD100K | **GPL-3.0** / **Non-Commercial** | External eval only (excluded from training) |

---

## 🚀 7. Quick Start, Reproducibility & Stage 3 Roadmap

### Build, Test & Run

```bash
cargo test
cargo build --release
./target/release/rust_tokio_alpr_server --bind 0.0.0.0:8080 --workers 2 --intra-threads 2
```

### Quick `curl` Test

```bash
curl -s http://127.0.0.1:8080/health
curl -s -F "image=@samples/00_full_wog_0.jpg" http://127.0.0.1:8080/recognize
curl -s -F "image=@samples/03_crop_cyr_0_ППБ5.jpg" "http://127.0.0.1:8080/recognize?crop=true"
```

### Reproduce Audits

```bash
python3 benchmarks/independent_audit.py   # -> benchmarks/audit_2026_12_13.json
python3 benchmarks/stage2_evidence.py     # -> benchmarks/stage2_evidence_2026_12_13.json
```

### Audited Model SHA-256 Hashes

- `models/yolo26n_pose_v22_448_a16w8.onnx`: `42af3d4eceaeae6adfeb53f3f09a89c1dd5aff684ff2e9882040a83ff8eb7d9b`
- `models/cct_xs_v22_gab_144x72_a16w8.onnx`: `0b6412a76cef2dc6124f918eb603f2bb1fbc0c235bbe12994040d24ba834aafe`
- `models/yolo26n_pose_v2_448x256_a16w8.onnx`: `305d0234419a3d44b0d86da51976394840862d77f25c73f5988df5bda2d862b4`

### Stage 3 Production Qualification (Not Yet Completed)

- [ ] `≥30,000` independent real negative vehicle-approach events to statistically bound event-level FAR near `0.01%`
- [ ] `24–72 h` multi-camera soak test (RSS drift, p99 stability, queue backpressure, thermal throttling)
- [ ] Direct hardware benchmarks on Raspberry Pi 5, Orange Pi 5 (RK3588), and Intel N100/N150
- [ ] Real-traffic EU country validation (Poland, Germany, France, Romania, Czech Republic, Slovakia)

---

## License

Source code is licensed under the **MIT License** — see [LICENSE](LICENSE). See **Section 6.2** for model and dataset provenance.
