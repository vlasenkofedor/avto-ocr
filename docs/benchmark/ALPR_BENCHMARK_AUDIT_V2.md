# Independent ALPR Benchmark Audit v2 (Post-Hardening & Strict EU Filter)

- **Audit Date (UTC):** 2026-12-13
- **Supersedes (as current state):** [ALPR_BENCHMARK_AUDIT.md](ALPR_BENCHMARK_AUDIT.md) *(preserved unchanged as historical baseline for commit `21bde4a`)*
- **Models (unchanged SHA-256):**
  - Detector: `models/yolo26n_pose_v22_448_a16w8.onnx` (`42af3d4eceaeae6adfeb53f3f09a89c1dd5aff684ff2e9882040a83ff8eb7d9b`)
  - OCR: `models/cct_xs_v22_gab_144x72_a16w8.onnx` (`0b6412a76cef2dc6124f918eb603f2bb1fbc0c235bbe12994040d24ba834aafe`)
- **Machine-Readable Artifacts:** [benchmarks/audit_v2_2026_12_13.json](../../benchmarks/audit_v2_2026_12_13.json) | [benchmarks/stage2_evidence_2026_12_13.json](../../benchmarks/stage2_evidence_2026_12_13.json)
- **Audit Status:** `AUDIT_VERIFIED_WITH_EXCEPTIONS` *(Stage 3 long-duration soak test, `≥30,000` real negative approach events, and physical ARM SBC benchmarks remain `NOT MEASURED`)*

---

## 1. Engineering Changes Audited Since `21bde4a`

1. **Tracker Panic Fixed (`0412112`):** `src/domain/tracker.rs` multi-detection panic resolved with regression test.
2. **Memory & Safety Hardening (`5ac7856`):** Bounded `StreamRegistry` (`256` cameras, `300s` idle TTL + LRU eviction, `64` tracks/camera), RAII `WorkerLease` preventing pool starvation, PNG/JPEG decompression-bomb `Limits` (`8192×8192`, `128 MiB`), zero-copy `Bytes` decode, and hoisted bilinear resize.
3. **Strict EU Format Filter & UA-Only Relaxed Gate (`905fd4a`):** Replaced loose `is_standard_eu_plate` with structured 6–8 char EU format validation; restricted relaxed Anti-FP tier (`ocr_conf >= 0.42`) strictly to `is_standard_ua_plate`.
4. **Vehicle-Swap Safety, Per-Camera Ordering & Prometheus Histograms (current):**
   - Any absence gap (`misses >= 2`) invalidates locked track state to prevent a newly arriving vehicle from inheriting the prior vehicle's cached plate.
   - Periodic OCR revalidation every `10` hits catches zero-gap vehicle swaps.
   - Per-camera `tokio::sync::Mutex` serializes frames within a single `camera_id` while keeping different cameras parallel; monotonic `frame_id` drops stale out-of-order frames.
   - Lock-free Prometheus histograms (`alpr_request_duration_ms`, `alpr_pool_wait_ms`, `alpr_stage_detect_ms`, `alpr_stage_ocr_ms`) exposed on `GET /metrics`.

---

## 2. Re-Measured End-to-End Results (`false_negatives/manifest.csv`, `MEASURED`)

| Category | Images | Accepted Results | Accepted Rate (95% CI) | Exact Matches | E2E Exact Match (95% CI) | Delta vs `21bde4a` |
|---|---:|---:|---:|---:|---:|---|
| `01_homoglyphs` | 300 | 300 | 100.00% `[98.74, 100.00]` | 299 | **99.67%** `[98.14, 99.94]` | `0` |
| `02_two_lines` | 122 | 122 | 100.00% `[96.95, 100.00]` | 117 | **95.90%** `[90.76, 98.24]` | `0` |
| `03_transit` | 300 | 300 | 100.00% `[98.74, 100.00]` | 293 | **97.67%** `[95.26, 98.87]` | `0` |
| `04_old_standard` | 300 | 300 | 100.00% `[98.74, 100.00]` | 298 | **99.33%** `[97.60, 99.82]` | `0` |
| `05_custom` | 300 | 298 | 99.33% `[97.60, 99.82]` | **285** | **95.00%** `[91.92, 96.95]` | **+1** (`+0.33 pp`) |
| **Weighted Aggregate (labeled)** | **1,322** | **1,320** | **99.85%** `[99.45, 99.96]` | **1,292** | **97.73%** `[96.78, 98.41]` | **+1** (`+0.07 pp`) |
| `06_hard_conditions` *(no text GT)* | 300 | **217** | **72.33%** `[67.01, 77.09]` | N/A | No text GT | `-70` accepted *(precision/recall tradeoff)* |

> **Precision / Recall Tradeoff on `06_hard_conditions`:** Closing the loose EU mask reduced HTTP acceptance on unlabelled extreme-condition images (`287/300` → `217/300`) because low-confidence (`0.42–0.60`) noisy reads that previously slipped through as generic "EU" are now rejected by the Anti-FP Gate. In exchange, `hard_neg` single-frame FP dropped by 50% (`2.00%` → `1.00%`) and CCPD Unsupported-Domain Acceptance Rate dropped from `66.29%` to `34.29%`, with zero loss (actually `+1`) on all `1,322` labeled UA plates.

---

## 3. Updated E2E Failure Stage Decomposition (`1,322` Labeled Images, `MEASURED`)

Conditional exact match among accepted results: **`1,292 / 1,320 = 97.88%`**.

| Failure Stage | Count | Share of `1,322` | Notes |
|---|---:|---:|---|
| Raw detector miss (`conf < 0.25`) | **0** | 0.00% | Raw YOLO recall is `1,322/1,322 (100.00%)` |
| Geometry / aspect gate rejection | **0** | 0.00% | Zero valid plates rejected |
| Joint Anti-FP Gate rejection | **2** | 0.15% | Both in `05_custom` |
| OCR decoding error (incl. warp/crop) | **28** | 2.12% | Down from `29` in `21bde4a` |
| Character normalization error | **0** | 0.00% | Zero normalization regressions |
| **Total Non-Exact Outcomes** | **30** | **2.27%** | `1,292 + 30 = 1,322` |

---

## 4. Negative & Unsupported-Domain Verification (`MEASURED`)

- **Zero-plate `hard_neg` single-frame FP (`POST /recognize`):** **`2 / 200` (`1.00%`, 95% CI `[0.27, 3.57]`)** — improved from `4 / 200` (`2.00%`).
- **Zero-plate `hard_neg` 3-frame temporal lock (`POST /stream/frame`):** **`0 / 200` (`0.00%`, 95% CI `[0.00, 1.88]`)** — does **not** prove `<0.01%` event-level FAR.
- **CCPD Unsupported-Domain Acceptance Rate (`700` Chinese plates):** **`240 / 700` (`34.29%`, 95% CI `[30.86, 37.88]`)** — improved from `464 / 700` (`66.29%`). Remaining `238/700` pass strict 7-char legacy UA DSTU patterns when Chinese characters are read as Latin/digits.

---

## 5. Automated Verification & Remaining Stage 3 Gaps

- **Automated CI:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `11/11` unit tests (including vehicle-swap gap reset, periodic revalidation, out-of-order `frame_id` drop, and bounded registry), release build, and `benchmarks/ci_smoke_test.py` — **ALL PASS**.
- **Unverified / Stage 3:** `≥30,000` independent real negative approaches, `24–72 h` multi-camera soak test, physical Raspberry Pi 5 / RK3588 benchmarks, and real-traffic EU country datasets.

---

## 6. On-Device ARM64 Verification (`MEASURED`, Raspberry Pi 3 Model B Rev 1.2)

- **Artifacts:** [benchmarks/rpi3_benchmark_2026_12_14.json](../../benchmarks/rpi3_benchmark_2026_12_14.json) (A16W8 baseline) | [benchmarks/rpi3_optimized_2026_12_14.json](../../benchmarks/rpi3_optimized_2026_12_14.json) (FP32 / INT8 / 320×192 / Motion Gate)
- **Optimized ARMv8.0 Cortex-A53 Results (`performance` governor @ 1.2 GHz):**
  - `448×256 FP32 + CCT-XS FP32` (`1×4`): **`1.47 req/s`** (`p50 680.3 ms`, `RSS 108.2 MB`), `448×256 INT8 (A8W8)` (`1×4`): **`1.53 req/s`** (`det 345.0 ms`, `RSS 88.8 MB`).
  - `320×192 FP32 + CCT-XS FP32` (`2×2`, `640px` RTSP sub-stream): **`2.13 req/s`** (`RSS 126.1 MB`); `/stream/frame` (`1×4`): **`2.29 req/s`** (`p50 435.7 ms`, `RSS 92.4 MB`).
  - `/stream/frame?motion_gate=true` (static scene): **`38.33 req/s`** (`p50 24.9 ms`, `RSS 83.9 MB`).
  - Crop-only (`?crop=true`, `CCT-XS FP32`): **`7.14 req/s`** (`p50 138.8 ms`, **3.6×** faster than `A16W8`, `RSS 79.2 MB`).
- **Hardware:** Raspberry Pi 3 Model B Rev 1.2 (`4× ARM Cortex-A53 @ 1.2 GHz`, `894 MB` RAM, `0` swap, Ubuntu `aarch64`, kernel `7.0.0-1024-raspi`), `aarch64` stripped binary `25.91 MiB` (`27,170,312` B).
- **HTTP Integration & Fault-Injection Suite (`benchmarks/ci_smoke_test.py`):** **ALL PASSED** on ARM64.
- **Measured Performance (`A16W8`):**
  - `448×448` (`1×4`, c=1): **`0.55 req/s`**, `p50 1806.7 ms` / `p95 1834.9 ms` (`det 1238.1 ms`, `ocr 492.3 ms`), Peak RSS **`140.9 MB`**, SoC temp `40.8→45.1 °C`.
  - `448×448` (`2×2`, c=2): **`0.74 req/s`**, `p50 2609.2 ms` / `p95 2799.4 ms`, Peak RSS **`213.0 MB`**, SoC temp `45.1→46.7 °C`.
  - `448×256` 16:9 (`1×4`, c=1): **`0.75 req/s`**, `p50 1325.1 ms` / `p95 1366.5 ms` (`det 760.8 ms`, `ocr 489.4 ms`), Peak RSS **`119.8 MB`**, SoC temp `46.2 °C`.
  - Crop-only (`?crop=true`, `1×4`, c=1): **`2.01 req/s`**, `p50 493.5 ms` / `p95 518.1 ms`, Peak RSS **`84.9 MB`**, SoC temp `45.6→45.1 °C`.

