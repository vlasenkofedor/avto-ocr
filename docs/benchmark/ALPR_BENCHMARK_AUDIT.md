# Independent ALPR Benchmark Audit Report (`avto-ocr`)

- **Audit Date (UTC):** `2026-12-13T16:41:07Z`
- **Audit Status:** `AUDIT_VERIFIED_WITH_EXCEPTIONS`
- **Source Commit:** `21bde4af3242c169fbb035e875d0c11085d87201`
- **Audit Script:** [benchmarks/independent_audit.py](../../benchmarks/independent_audit.py)
- **Machine-Readable Artifact:** [benchmarks/audit_2026_12_13.json](../../benchmarks/audit_2026_12_13.json)
- **Host Hardware:** AMD Ryzen 9 9950X (16C / 32T), Linux `x86_64`, CPU-only ONNX Runtime (`ort 2.0.0-rc.15`)
- **Audited Runtime Binary:** `target/release/rust_tokio_alpr_server` (`27,241,648` bytes / `25.98 MiB`)

---

## 1. Audited Artifact Provenance (SHA-256)

| File | Size | SHA-256 |
|---|---:|---|
| `models/yolo26n_pose_v22_448_a16w8.onnx` | 3,547,511 B (3.38 MiB) | `42af3d4eceaeae6adfeb53f3f09a89c1dd5aff684ff2e9882040a83ff8eb7d9b` |
| `models/cct_xs_v22_gab_144x72_a16w8.onnx` | 1,330,879 B (1.27 MiB) | `0b6412a76cef2dc6124f918eb603f2bb1fbc0c235bbe12994040d24ba834aafe` |
| `models/yolo26n_pose_v2_448x256_a16w8.onnx` | 3,491,031 B (3.33 MiB) | `305d0234419a3d44b0d86da51976394840862d77f25c73f5988df5bda2d862b4` |
| `Cargo.toml` | — | `1eb28520f5f8a1c371068c814c293a1f5eb6f0563185339d6c71851af0719830` |
| `src/main.rs` | — | `0693277cd790d401cfa673942c8012f68873c566612b36c4bf237fe920c5f9e4` |
| `src/domain/normalizer.rs` | — | `101949a58ad2c05a8abd0fd5d0fa8ad046252e738352f0d4201224c27d77b22e` |
| `src/domain/tracker.rs` | — | `8e28ed0bdf3da215fa63d7466d335e1b4c6f6358b175b9e32de19deea18ce0ad` |

---

## 2. End-to-End UA/EU Exact Match (`POST /recognize`, `MEASURED`)

- **Dataset:** `/home/fedor/Projects/Avto/avto_dataset/datasets/false_negatives/manifest.csv` (`1,622` images total: `1,322` with text ground truth + `300` hard-condition images without text ground truth).
- **Important Provenance Limitation:** `false_negatives/manifest.csv` is a **curated hard-case collection** (homoglyphs, 2-line, transit, old standard, custom, hard conditions) — it is **not** a random sample of normal production traffic.
- **Methodology:** Every raw image was posted to live `POST /recognize` (`workers=2, intra_threads=2`). A prediction counts as exact match only if the image was detected, passed the geometry and Joint Anti-FP Gate, and produced an exact normalized `canonical_key` match against `ground_truth`.

| Category | Samples | Detected | Detection Rate (95% Wilson CI) | Exact Matches | End-to-End Exact Match (95% Wilson CI) | Status |
|---|---:|---:|---:|---:|---:|---|
| `01_homoglyphs` | 300 | 300 | 100.00% `[98.74, 100.00]` | 299 | **99.67%** `[98.14, 99.94]` | `MEASURED` |
| `02_two_lines` | 122 | 122 | 100.00% `[96.95, 100.00]` | 117 | **95.90%** `[90.76, 98.24]` | `MEASURED` |
| `03_transit` | 300 | 300 | 100.00% `[98.74, 100.00]` | 293 | **97.67%** `[95.26, 98.87]` | `MEASURED` |
| `04_old_standard` | 300 | 300 | 100.00% `[98.74, 100.00]` | 298 | **99.33%** `[97.60, 99.82]` | `MEASURED` |
| `05_custom` | 300 | 298 | 99.33% `[97.60, 99.82]` | 284 | **94.67%** `[91.51, 96.69]` | `MEASURED` |
| **Weighted Aggregate (5 labeled categories)** | **1,322** | **1,320** | **99.85%** `[99.45, 99.96]` | **1,291** | **97.66%** `[96.69, 98.34]` | `MEASURED` / `RECALCULATED` |
| `06_hard_conditions` *(no text GT)* | 300 | 287 | **95.67%** `[92.73, 97.45]` | N/A | N/A (no text ground truth) | `MEASURED` |

---

## 3. CCPD Foreign-Domain Stress Test — Failure Stage Breakdown (`MEASURED`)

CCPD contains **Chinese license plates** (out-of-alphabet characters for this UA/EU OCR model). It must be interpreted strictly as a **foreign-domain detector and image-condition stress test**, never as UA/EU OCR accuracy.

| CCPD Subset (`n=100` each) | Stage 1: Raw Detector Recall (`YOLO26n-pose v2.2 A16W8`) | Stage 2: Geometry Gate Passed | Stage 3: Live `POST /recognize` Accepted | Filtered Strictly at OCR + Joint Anti-FP Gate | Status |
|---|---:|---:|---:|---:|---|
| `ccpd_db` (night/dark) | **100/100 (100.0%)** | 100/100 (100.0%) | 78/100 (78.0%) | 22 | `MEASURED` |
| `ccpd_tilt` (perspective) | **100/100 (100.0%)** | 100/100 (100.0%) | 73/100 (73.0%) | 27 | `MEASURED` |
| `ccpd_rotate` (steep angle) | **100/100 (100.0%)** | 100/100 (100.0%) | 69/100 (69.0%) | 31 | `MEASURED` |
| `ccpd_weather` (rain/snow) | **100/100 (100.0%)** | 100/100 (100.0%) | 69/100 (69.0%) | 31 | `MEASURED` |
| `ccpd_fn` (far/near distance) | **100/100 (100.0%)** | 100/100 (100.0%) | 62/100 (62.0%) | 38 | `MEASURED` |
| `ccpd_challenge` (extreme) | **100/100 (100.0%)** | 100/100 (100.0%) | 60/100 (60.0%) | 40 | `MEASURED` |
| `ccpd_blur` (motion blur) | **100/100 (100.0%)** | 100/100 (100.0%) | 53/100 (53.0%) | 47 | `MEASURED` |

**Finding:** `100%` of CCPD rejections (`22–47%`) occur at the **OCR decoding + Joint Anti-FP Gate** (`det_conf >= 0.35 && ocr_conf >= 0.60 && entropy <= 1.25` for non-standard masks) because Chinese glyphs are absent from the 58-character UA/EU alphabet. Detector recall across all 700 audited CCPD images was `700/700 (100.0%)`.

---

## 4. False-Positive & Access-Control Audit (`AUDIT EXCEPTIONS`)

### 4.1 Code Inspection Findings
1. **Whitelist matching is NOT implemented in the Rust server:** `src/domain/normalizer.rs` and `src/domain/tracker.rs` only return `canonical_key` and `fuzzy_key` strings; whitelist lookup is delegated to external callers.
2. **CRITICAL DEFECT in `POST /stream/frame` (`src/domain/tracker.rs:107`):**
   - In `CameraTracker::match_detections`, `matched_track_idx` is initialized with `vec![false; self.tracks.len()]`, while unmatched detections push new tracks onto `self.tracks` inside the loop.
   - When a new `camera_id` receives `>= 2` detections on frame 1, detection #2 indexes `matched_track_idx[0]` (length `0`) and **panics with exit code 134** (`panic = "abort"` terminates the entire server process).
   - Per Audit Rule #1, this bug was **not** patched during the audit and blocks event-level negative-track FAR testing on `/stream/frame`.

### 4.2 Measured & Unverified Security Metrics
- **Single-Frame Negative FP Rate (`POST /recognize`, `200` `hard_neg` zero-plate images, `MEASURED`):** **`4 / 200` (`2.00%`)**, 95% Wilson CI `[0.78%, 5.03%]`.
- **Event-Level 3-Frame Stream FAR (`POST /stream/frame`):** **`NOT MEASURED`** (blocked by `src/domain/tracker.rs:107` panic on multi-detection frames).
- **Previously Claimed `< 0.01%` FAR:** **`CLAIMED / NOT INDEPENDENTLY VALIDATED`**. Three consecutive video frames of the same approach are correlated, not independent trials. Demonstrating a one-sided 95% upper bound near `0.01%` with `0` false accepts requires `~30,000` independent negative gate-approach events. **The current server must NOT be considered validated for unattended automated barrier control.**

---

## 5. HTTP Performance & Soak-Test Audit

### 5.1 Short HTTP Load Benchmark (`MEASURED`)
- **Configuration:** `1,000` requests after `20` warm-up requests, `4` concurrent clients, `workers=2`, `intra_threads=2`, single `736×1321` JPEG (`samples/00_full_wog_0.jpg`), end-to-end HTTP timing (transfer + JPEG decode + detection + warp + OCR + JSON serialization).
- **Results:**
  - Completed: `1,000 / 1,000` (`0` failed, `0` timeouts) in `12.70 s`
  - **Throughput:** **`78.8 req/s`** (`images/s`, 1 image per HTTP request)
  - **Latency:** Mean `50.67 ms` | p50 `49.22 ms` | p95 `60.22 ms` | p99 `63.96 ms` | Max `72.47 ms`
  - **Server Peak RSS (PID `VmHWM`):** `313.0 MB` (after running E2E + CCPD + 1,000-request load)

### 5.2 Long-Running Soak Test (`NOT MEASURED`)
- A 12.7-second, 1,000-request benchmark is a **short load benchmark**, NOT a soak test.
- **24–72 h Soak Test Status:** `NOT YET VALIDATED`.
- **Required Soak Scenario:** 24–72 hours continuous multi-camera mixed-resolution JPEG/video stream (steady + burst traffic), tracking RSS slope for memory leaks, CPU%, queue/backpressure behavior, p50/p95/p99 latency over time, error/timeout rate, crash/restart recovery, and thermal throttling on target SBC hardware (N100/N150, RPi 4/5, RK3588).

---

## 6. Layered Dataset Leakage Audit (`MEASURED`)

Audited `train_v2_ocr.csv` (`266,453` unique image paths; `257,176` unique SHA-256 hashes) against the 5 real UA OCR test splits:

| Test Split | Samples (`n`) | Exact Image SHA-256 Dups | Normalized Plate-String Overlap | Unseen-Plate Subset (`n`) | Unseen-Plate OCR Exact Match (`v2.2 GAB A16W8`, 95% Wilson CI) | Independence Protocol Satisfied |
|---|---:|---:|---:|---:|---:|---|
| `test_ocr_2025` | 2,453 | **0 (0.00%)** | 34 (1.39%) | 2,419 | **99.59%** (`2,409/2,419`) `[99.24, 99.78]` | Image-independent (98.61% plate-independent) |
| `test_transit` | 2,075 | **0 (0.00%)** | 9 (0.43%) | 2,066 | **99.08%** (`2,047/2,066`) `[98.57, 99.41]` | Image-independent (99.57% plate-independent) |
| `test_options2_2d` | 928 | **0 (0.00%)** | 191 (20.58%) | 737 | **94.30%** (`695/737`) `[92.39, 95.76]` | Image-independent; **partial plate overlap** |
| `test_ocr_1995` | 3,579 | **738 (20.62%)** | 2,912 (81.36%) | 667 | **98.95%** (`660/667`) `[97.85, 99.49]` | **LEAKED (exact image + plate overlap)** |
| `test_custom` | 649 | **66 (10.17%)** | 176 (27.12%) | 473 | **94.50%** (`447/473`) `[92.07, 96.22]` | **LEAKED (exact image + plate overlap)** |

**Recommended Split Policy (for future releases, not applied during this audit):** Group-split strictly by `(SHA-256, dHash cluster, normalized plate_text, Auto.RIA vehicle ID, camera/session ID)` so zero exact images, near-duplicates, or identical plate strings cross train/val/test boundaries.

---

## 7. Discrepancies Found vs Previously Reported Figures

1. **Weighted E2E Exact Match rounding:** `1,291 / 1,322 = 97.6551%` rounds to **`97.66%`**, not `97.65%`.
2. **Exact image SHA-256 leakage in `test_ocr_1995` (`738/3,579`) and `test_custom` (`66/649`):** Previously described as fully deduplicated; SHA-256 auditing revealed exact byte-identical image duplicates between `train_v2_ocr.csv` and these two splits. Unseen-plate-string exact match is `98.95%` (`test_ocr_1995`, `-0.46%` vs full split) and `94.50%` (`test_custom`, `-0.26%` vs full split).
3. **`test_options2_2d` plate-string overlap (`20.58%`):** `0` exact SHA-256 duplicates, but unseen-plate-string exact match is `94.30%` (`-1.17%` vs `95.47%` full split).
4. **Short HTTP Load Benchmark variance:** Reproduced at `78.8 req/s`, `p95 = 60.22 ms`, `p99 = 63.96 ms`, `max = 72.47 ms`, `RSS = 313.0 MB` (vs earlier `79.9 req/s`, `p95 = 57.58 ms` prior to adding 20 warm-up requests and running after E2E/CCPD).
5. **Critical panic in `POST /stream/frame` (`src/domain/tracker.rs:107`):** Undiscovered prior to this audit; crashes the server on multi-detection first frames.
6. **SBC hardware table (RPi / Orange Pi / N100):** All values are **`ESTIMATED`**, not `MEASURED` on target boards.
