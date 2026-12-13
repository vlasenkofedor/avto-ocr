# avto-ocr — Rust + Tokio ALPR Server (UA / EU License Plate Recognition)

![avto-ocr — Ultra-Fast Ukrainian & EU License Plate Recognition](docs/banner.jpg)

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![E2E Hard-Case Exact Match](https://img.shields.io/badge/E2E%20Hard--Case%20Exact-97.66%25%20(1291%2F1322)-blue)
![Models Size](https://img.shields.io/badge/Default%20Models-4.65%20MiB%20(A16W8)-brightgreen)
![Binary Size](https://img.shields.io/badge/Release%20Binary-25.98%20MiB-brightgreen)
![HTTP Throughput](https://img.shields.io/badge/HTTP%20Short%20Load-78.8%20req%2Fs%20(x86__64)-informational)
![Soak Test](https://img.shields.io/badge/24--72h%20Soak%20Test-NOT%20MEASURED-lightgrey)

Lightweight, multi-threaded **Rust + Tokio + Axum + ONNX Runtime (`ort`)** HTTP ALPR service for Ukrainian (DSTU 4278:2021, MVS 2026 special series, custom Cyrillic & Latin, two-line/square, transit) and European license plates — with **zero Python** and **zero OpenCV** runtime dependencies.

- **Default Models:** `YOLO26n-pose v2.2 A16W8` (`3.38 MiB`) + `CCT-XS v2.2 GAB A16W8` (`1.27 MiB`)
- **Audited Commit:** `21bde4af3242c169fbb035e875d0c11085d87201` (2026-12-13)
- **Full Independent Audit Report:** [docs/benchmark/ALPR_BENCHMARK_AUDIT.md](docs/benchmark/ALPR_BENCHMARK_AUDIT.md) | [benchmarks/audit_2026_12_13.json](benchmarks/audit_2026_12_13.json)

---

## Metrics Summary (30-Second Overview)

Evidence labels: `MEASURED` (reproduced on current commit & dataset), `REPORTED` (from prior run log, not re-executed here), `RECALCULATED` (computed from verified raw counts), `ESTIMATED` (extrapolated, not measured on target hardware), `NOT MEASURED`.

| Metric | Result | Evaluation Scope | Status |
|---|---:|---|---|
| **UA/EU End-to-End Exact Match** | **97.66%** (`1,291/1,322`, 95% CI `[96.69, 98.34]`) | `false_negatives/manifest.csv` (5 labeled hard-case categories, `POST /recognize`) | `MEASURED` / `RECALCULATED` |
| **Hard-Condition Detection Rate** | **95.67%** (`287/300`, 95% CI `[92.73, 97.45]`) | `false_negatives/06_hard_conditions` (no text GT, `POST /recognize`) | `MEASURED` |
| **OCR Exact Match (Modern UA, Unseen Plates)** | **99.59%** (`2,409/2,419`, 95% CI `[99.24, 99.78]`) | `test_ocr_2025` (`0` SHA-256 dups, zero plate-string overlap) | `MEASURED` |
| **CCPD Stress Detector Recall** | **100.0%** (`700/700` across 7 subsets) | Foreign-domain Chinese plates (`ccpd_db/blur/fn/rotate/tilt/weather/challenge`, detector only) | `MEASURED` |
| **Single-Frame False Positive Rate** | **2.00%** (`4/200`, 95% CI `[0.78, 5.03]`) | `hard_neg` zero-plate images (`POST /recognize`) | `MEASURED` |
| **Event-Level False Acceptance Rate** | `<0.01%` claimed / **NOT VALIDATED** | `POST /stream/frame` (blocked by panic defect at `src/domain/tracker.rs:107`; whitelist not implemented) | `NOT MEASURED` |
| **HTTP Short Load Throughput** | **78.8 req/s** (`1,000/1,000` ok, `0` timeouts) | 1,000 reqs (`4` clients, `2×2` workers, `736×1321` JPEG, Ryzen 9 9950X) | `MEASURED` |
| **HTTP Short Load p95 / p99 Latency** | **60.22 ms** / **63.96 ms** (max `72.47 ms`) | Same 1,000-request short load benchmark (`mean 50.67 ms`, `p50 49.22 ms`) | `MEASURED` |
| **24–72 h Long-Running Soak Test** | Not available | Multi-camera stability, memory leak & thermal throttle verification | `NOT MEASURED` |

> **Important:** Test-set accuracy is **not** production accuracy. `false_negatives/manifest.csv` is a curated difficult-case benchmark, not a random traffic sample. Do not use this service for unattended automated barrier control without fixing `src/domain/tracker.rs:107` and validating event-level FAR on real negative approaches.

---

## 1. End-to-End & OCR Accuracy

### 1.1 End-to-End Exact Match (`POST /recognize`, `MEASURED`)

Measured on live `POST /recognize` (`workers=2, intra_threads=2`, commit `21bde4a`). Includes detector misses, warp errors, OCR errors, and Joint Anti-FP Gate rejections.

| Category (`false_negatives/manifest.csv`) | Images | Detected | Detection Rate (95% Wilson CI) | Exact Matches | End-to-End Exact Match (95% Wilson CI) |
|---|---:|---:|---:|---:|---:|
| `01_homoglyphs` | 300 | 300 | 100.00% `[98.74, 100.00]` | 299 | **99.67%** `[98.14, 99.94]` |
| `02_two_lines` | 122 | 122 | 100.00% `[96.95, 100.00]` | 117 | **95.90%** `[90.76, 98.24]` |
| `03_transit` | 300 | 300 | 100.00% `[98.74, 100.00]` | 293 | **97.67%** `[95.26, 98.87]` |
| `04_old_standard` | 300 | 300 | 100.00% `[98.74, 100.00]` | 298 | **99.33%** `[97.60, 99.82]` |
| `05_custom` | 300 | 298 | 99.33% `[97.60, 99.82]` | 284 | **94.67%** `[91.51, 96.69]` |
| **Weighted Aggregate (labeled only)** | **1,322** | **1,320** | **99.85%** `[99.45, 99.96]` | **1,291** | **97.66%** `[96.69, 98.34]` |
| `06_hard_conditions` *(no text GT)* | 300 | 287 | **95.67%** `[92.73, 97.45]` | N/A | No text ground truth |

### 1.2 OCR-Only Accuracy (`CCT-XS v2.2 GAB A16W8`, Pre-Cropped Plates)

OCR-only metrics evaluate `cct_xs_v22_gab_144x72_a16w8.onnx` directly on ground-truth crops (not directly comparable to full-frame end-to-end accuracy).

| Test Split | Full Split (`n`) | Full Split Exact (`REPORTED`) | Unseen-Plate Subset (`n`) | Unseen-Plate Exact (`MEASURED`, 95% CI) | Split Integrity |
|---|---:|---:|---:|---:|---|
| `test_ocr_2025` (modern UA) | 2,453 | 99.59% | 2,419 | **99.59%** (`2,409/2,419`) `[99.24, 99.78]` | `0` SHA-256 dups; 1.39% plate overlap |
| `test_transit` (red transit) | 2,075 | 99.08% | 2,066 | **99.08%** (`2,047/2,066`) `[98.57, 99.41]` | `0` SHA-256 dups; 0.43% plate overlap |
| `test_options2_2d` (2–3 line) | 928 | 95.47% | 737 | **94.30%** (`695/737`) `[92.39, 95.76]` | `0` SHA-256 dups; 20.58% plate overlap |
| `test_ocr_1995` (legacy UA) | 3,579 | 99.41% | 667 | **98.95%** (`660/667`) `[97.85, 99.49]` | **738 SHA-256 dups**; 81.36% plate overlap |
| `test_custom` (vanity) | 649 | 94.76% | 473 | **94.50%** (`447/473`) `[92.07, 96.22]` | **66 SHA-256 dups**; 27.12% plate overlap |
| `test_synth` (10-char EU + jitter) | 3,000 | 91.03% | — | — | Synthetic (`REPORTED`) |
| `val_all` (full validation) | 11,744 | 96.534% | — | — | Full val (`REPORTED`; `val_all[:1000]` = 99.70%) |

---

## 2. Detection & Foreign-Domain Robustness

### 2.1 Ukrainian Detector Recall (`YOLO26n-pose v2.2`, `448×448`)

| Split | Samples | Result | Status |
|---|---:|---:|---|
| `UA val` (`IoU ≥ 0.50`) | 2,461 imgs | **97.22%** (Square: **97.48%**) | `REPORTED` (PyTorch eval) |
| `UA test_wog` (`A16W8`) | 156 imgs | **100.00%** (`156/156`) | `MEASURED` |
| `UA test_kpi` (`IoU ≥ 0.50`) | 299 imgs | **92.38%** (Wide: **97.48%**, Square: 87.18%) | `REPORTED` (PyTorch eval) |
| `hard_conditions` (PyTorch eval / HTTP `06_hard_conditions`) | 233 / 300 imgs | **100.0%** (`REPORTED`) / **95.67%** (`MEASURED` HTTP) | `REPORTED` / `MEASURED` |

### 2.2 CCPD Foreign-Domain Stress Test (`MEASURED`, 100 Images per Subset)

CCPD contains **Chinese license plates** whose characters are outside the 58-character UA/EU OCR alphabet. Do **not** interpret HTTP acceptance on CCPD as UA/EU OCR accuracy.

| CCPD Subset (`n=100`) | Raw Detector Recall | Geometry Gate Passed | Live `POST /recognize` Accepted | Filtered by OCR + Joint Anti-FP Gate |
|---|---:|---:|---:|---:|
| `ccpd_db` (night/dark) | **100/100 (100.0%)** | 100/100 | 78/100 (78.0%) | 22 |
| `ccpd_tilt` (perspective) | **100/100 (100.0%)** | 100/100 | 73/100 (73.0%) | 27 |
| `ccpd_rotate` (steep angle) | **100/100 (100.0%)** | 100/100 | 69/100 (69.0%) | 31 |
| `ccpd_weather` (rain/snow) | **100/100 (100.0%)** | 100/100 | 69/100 (69.0%) | 31 |
| `ccpd_fn` (far/near distance) | **100/100 (100.0%)** | 100/100 | 62/100 (62.0%) | 38 |
| `ccpd_challenge` (extreme) | **100/100 (100.0%)** | 100/100 | 60/100 (60.0%) | 40 |
| `ccpd_blur` (motion blur) | **100/100 (100.0%)** | 100/100 | 53/100 (53.0%) | 47 |

*(Prior detector-only recall on `test_ccpd_hard` (`800` images, `v2 INT8`): `99.88%`, `REPORTED`.)*

---

## 3. False-Positive & Access-Control Behavior

- **Single-Frame Anti-FP Gate (`src/domain/normalizer.rs`):** Standard DSTU/EU mask matches require `det_conf >= 0.25`, `ocr_conf >= 0.42`, `len >= 6`; non-standard reads require `det_conf >= 0.35`, `ocr_conf >= 0.60`, `mean_entropy <= 1.25`, `len >= 3`.
- **Single-Frame Negative FP Rate (`MEASURED`):** `4 / 200` (**`2.00%`**, 95% Wilson CI `[0.78%, 5.03%]`) on `hard_neg` zero-plate images via `POST /recognize`.
- **Temporal Tracking (`POST /stream/frame`):** Implements IoU tracking + weighted log-probability fusion + lock after 3 frames (`conf >= 0.96`). *(Post-audit update: the `src/domain/tracker.rs:107` multi-detection panic uncovered during the `21bde4a` audit has been fixed with a regression unit test; event-level FAR remains unvalidated until ~30,000 independent negative approaches are tested.)*
- **Whitelist Matching:** Not implemented in the server (outputs `canonical_key` and `fuzzy_key` for external matching).
- **Event-Level FAR (`<0.01%` claimed):** **`CLAIMED / NOT INDEPENDENTLY VALIDATED`** (requires ~30,000 independent negative approach events with 0 false accepts for a 95% one-sided upper bound near `0.01%`).

---

## 4. Performance & Hardware

### 4.1 Short HTTP Load Benchmark (`MEASURED`, x86_64 Ryzen 9 9950X)

End-to-end HTTP timing (transfer + JPEG decode + detection + warp + OCR + JSON serialization) on `samples/00_full_wog_0.jpg` (`736×1321` JPEG):

| Benchmark | Requests | Workers × Threads | Clients | Throughput | Mean / p50 / p95 / p99 / Max | Peak RSS | Status |
|---|---:|---|---:|---:|---|---:|---|
| **1,000-req Short Load** (`v2.2 A16W8`) | 1,000 (20 warmup) | `2 × 2` | 4 | **78.8 req/s** (`0` failed/timeouts) | `50.67 / 49.22 / 60.22 / 63.96 / 72.47 ms` | `313.0 MB` | `MEASURED` |
| **40-req Single Worker** (`v2.2 A16W8`) | 40 (6 warmup) | `1 × 1` | 1 | **32.3 req/s** | `30.91 / 30.83 / 31.72 / — / — ms` | `114.4 MB` | `REPORTED` |
| **40-req 4-Worker** (`v2.2 A16W8`) | 40 (6 warmup) | `4 × 1` | 4 | **108.1 req/s** | `35.94 / 35.14 / 41.19 / — / — ms` | `363.7 MB` | `REPORTED` |
| **40-req 16:9 `448×256`** (`v2.2 GAB`) | 40 (6 warmup) | `4 × 1` | 4 | **163.0 req/s** | `24.18 / 23.81 / 27.06 / — / — ms` | `280.9 MB` | `REPORTED` |
| **40-req Crop-Only** (`?crop=true`) | 40 (6 warmup) | `2 × 2` | 2 | **257.9 req/s** | `7.54 / 7.31 / 9.04 / — / — ms` | `75.4 MB` | `REPORTED` |
| **24–72 h Long-Running Soak Test** | — | — | — | Not available | Not available | — | `NOT MEASURED` |

### 4.2 Edge Hardware Matrix (`ESTIMATED` — Not Measured on Target SBCs)

Minimum verified footprint on Linux `x86_64`: **25.98 MiB** binary (`27,241,648` B) + **4.65 MiB** default `A16W8` models + **~108–114 MB** Peak RSS (`1×1`).

| Target Device | Architecture | Min RAM | Recommended Flags | Expected Full-Frame Speed (`ESTIMATED`) |
|---|---|---:|---|---|
| Raspberry Pi Zero 2 W | 4× Cortex-A53 @ 1.0 GHz | 512 MB | `--workers 1 --intra-threads 2` (`INT8 448×256`) | ~1.5–3 req/s (`ESTIMATED`) |
| Raspberry Pi 3B+ | 4× Cortex-A53 @ 1.4 GHz | 1 GB | `--workers 1 --intra-threads 4` | ~3–5 req/s (`ESTIMATED`) |
| Raspberry Pi 4 (2 GB+) | 4× Cortex-A72 @ 1.5–1.8 GHz | 2 GB | `--workers 2 --intra-threads 2` | ~8–14 req/s (`ESTIMATED`) |
| Raspberry Pi 5 (4 GB+) | 4× Cortex-A76 @ 2.4 GHz | 4 GB | `--workers 2 --intra-threads 2` | ~20–32 req/s (`ESTIMATED`) |
| Orange Pi 5 (RK3588) | 4× A76 + 4× A55 | 4 GB | `--workers 4 --intra-threads 1 --pin-big-cores` | ~35–50 req/s (`ESTIMATED`) |
| Intel Celeron J4125 | 4× Tremont @ 2.0–2.7 GHz | 4 GB | `--workers 2 --intra-threads 2` (`fp32`) | ~18–28 req/s (`ESTIMATED`) |
| Intel N100 / N150 | 4× Alder/Twin Lake E-cores | 4 GB | `--workers 4 --intra-threads 1` | ~40–65+ req/s (`ESTIMATED`) |

---

## 5. Dataset Integrity & Known Limitations

Layered leakage audit against `train_v2_ocr.csv` (`266,453` unique image files, `257,176` unique SHA-256 hashes):
- **Clean image-independent splits (`0` SHA-256 duplicates):** `test_ocr_2025` (`1.39%` plate-string overlap), `test_transit` (`0.43%` plate-string overlap), `test_options2_2d` (`20.58%` plate-string overlap).
- **Splits with verified exact SHA-256 image overlap:** `test_ocr_1995` (`738/3,579` exact SHA-256 duplicates, `81.36%` plate-string overlap) and `test_custom` (`66/649` exact SHA-256 duplicates, `27.12%` plate-string overlap). Unseen-plate-string exact match is reported separately in Section 1.2.
- Full methodology and recommended group-split policy: [docs/benchmark/ALPR_BENCHMARK_AUDIT.md](docs/benchmark/ALPR_BENCHMARK_AUDIT.md#6-layered-dataset-leakage-audit-measured).

---

## 6. Reproducibility & Quick Start

### Build, Test & Run

```bash
cargo test
cargo build --release
./target/release/rust_tokio_alpr_server --bind 0.0.0.0:8080 --workers 2 --intra-threads 2
```

Optional OpenVINO Execution Provider (Intel N100/N150): `cargo build --release --features openvino`.

### Reproduce Benchmarks & Audit

```bash
# Short multi-config HTTP benchmark (40 reqs/config):
python3 benchmarks/run_bench.py --out benchmarks/repro_http.json --n-req 40

# Full independent audit (requires local avto_dataset + live server on :8080):
python3 benchmarks/independent_audit.py
```

### HTTP API (`curl`)

```bash
# Health check (includes Linux SoC thermal telemetry)
curl -s http://127.0.0.1:8080/health

# Full-frame recognition (multipart)
curl -s -F "image=@samples/00_full_wog_0.jpg" http://127.0.0.1:8080/recognize

# Full-frame recognition (raw JPEG bytes)
curl -s --data-binary "@samples/00_full_wog_0.jpg" \
  -H "Content-Type: image/jpeg" http://127.0.0.1:8080/recognize

# Pre-cropped plate recognition (skips detector)
curl -s -F "image=@samples/03_crop_cyr_0_ППБ5.jpg" \
  "http://127.0.0.1:8080/recognize?crop=true"
```

### Audited Artifact Hashes (`commit 21bde4af3242c169fbb035e875d0c11085d87201`)

- `models/yolo26n_pose_v22_448_a16w8.onnx`: `42af3d4eceaeae6adfeb53f3f09a89c1dd5aff684ff2e9882040a83ff8eb7d9b`
- `models/cct_xs_v22_gab_144x72_a16w8.onnx`: `0b6412a76cef2dc6124f918eb603f2bb1fbc0c235bbe12994040d24ba834aafe`
- `models/yolo26n_pose_v2_448x256_a16w8.onnx`: `305d0234419a3d44b0d86da51976394840862d77f25c73f5988df5bda2d862b4`
- Audit reports: [docs/benchmark/ALPR_BENCHMARK_AUDIT.md](docs/benchmark/ALPR_BENCHMARK_AUDIT.md), [docs/regression_report.md](docs/regression_report.md), [benchmarks/audit_2026_12_13.json](benchmarks/audit_2026_12_13.json)

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
