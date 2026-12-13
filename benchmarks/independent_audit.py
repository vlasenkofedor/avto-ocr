#!/usr/bin/env python3
"""Independent, reproducible ALPR benchmark audit (zero code/model/split modifications)."""

import csv
import hashlib
import json
import math
import statistics
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from avto_alpr.core.normalizer import normalize_canonical, normalize_fuzzy_key
from avto_alpr.runtime.pose_decode import decode_yolo_pose_output
from avto_alpr.runtime.warp import letterbox_pose

REPO = Path(__file__).resolve().parent.parent
AVTO_MODEL = REPO.parent.parent
DS_ROOT = Path("/home/fedor/Projects/Avto/avto_dataset")
OCR_DIR = AVTO_MODEL / "artifacts/04_prepared_ocr"
BASE_URL = "http://127.0.0.1:8080"


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score confidence interval (z = 1.959964)."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def post_image(url: str, data: bytes, ct: str = "image/jpeg") -> tuple[float, dict]:
    req = urllib.request.Request(url, data=data, headers={"Content-Type": ct})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=20) as r:
        body = json.loads(r.read())
    return (time.perf_counter() - t0) * 1000.0, body


def get_server_rss_mb() -> float:
    out = subprocess.check_output(["pgrep", "-f", "rust_tokio_alpr_server"], text=True).strip().splitlines()
    for pid in out:
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        return round(int(line.split()[1]) / 1024.0, 1)
        except OSError:
            continue
    return 0.0


def run_e2e_audit() -> dict:
    with open(DS_ROOT / "datasets/false_negatives/manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)

    cats = {}
    tot_gt, tot_exact, tot_fuzzy, tot_det = 0, 0, 0, 0
    for cat, items in sorted(by_cat.items()):
        det_ok = exact_ok = fuzzy_ok = n = 0
        for r in items:
            p = DS_ROOT / r["path"]
            if not p.exists():
                continue
            ct = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
            _, res = post_image(f"{BASE_URL}/recognize", p.read_bytes(), ct)
            plates = res.get("plates", [])
            gt = normalize_canonical(r["ground_truth"])
            n += 1
            if plates:
                det_ok += 1
                if gt:
                    if any(normalize_canonical(pl["canonical_key"]) == gt for pl in plates):
                        exact_ok += 1
                    if any(normalize_fuzzy_key(pl["canonical_key"]) == normalize_fuzzy_key(gt) for pl in plates):
                        fuzzy_ok += 1
        has_gt = cat != "06_hard_conditions"
        if has_gt:
            tot_gt += n
            tot_exact += exact_ok
            tot_fuzzy += fuzzy_ok
            tot_det += det_ok
        cats[cat] = {
            "n": n,
            "detected": det_ok,
            "det_rate_pct": round(det_ok / max(n, 1) * 100.0, 2),
            "det_wilson_95": list(wilson_ci_95(det_ok, n)),
            "exact_matches": exact_ok if has_gt else None,
            "exact_pct": round(exact_ok / max(n, 1) * 100.0, 2) if has_gt else None,
            "exact_wilson_95": list(wilson_ci_95(exact_ok, n)) if has_gt else None,
            "fuzzy_matches": fuzzy_ok if has_gt else None,
            "fuzzy_pct": round(fuzzy_ok / max(n, 1) * 100.0, 2) if has_gt else None,
        }
        print(f"[E2E] {cat:20s}: det={det_ok}/{n} | exact={cats[cat]['exact_matches']}/{n} ({cats[cat]['exact_pct']}%) CI95={cats[cat]['exact_wilson_95']}", flush=True)

    return {
        "total_images": sum(c["n"] for c in cats.values()),
        "labeled_images": tot_gt,
        "weighted_exact_matches": tot_exact,
        "weighted_exact_pct": round(tot_exact / max(tot_gt, 1) * 100.0, 2),
        "weighted_exact_wilson_95": list(wilson_ci_95(tot_exact, tot_gt)),
        "weighted_fuzzy_matches": tot_fuzzy,
        "weighted_fuzzy_pct": round(tot_fuzzy / max(tot_gt, 1) * 100.0, 2),
        "categories": cats,
    }


def run_ccpd_stage_audit() -> dict:
    pose_sess = ort.InferenceSession(str(REPO / "models/yolo26n_pose_v22_448_a16w8.onnx"), providers=["CPUExecutionProvider"])
    in_name = pose_sess.get_inputs()[0].name
    ccpd_root = DS_ROOT / "datasets/ccpd"
    out = {}
    for cond in ["ccpd_db", "ccpd_blur", "ccpd_fn", "ccpd_rotate", "ccpd_tilt", "ccpd_weather", "ccpd_challenge"]:
        found = list(ccpd_root.rglob(cond))
        if not found:
            continue
        imgs = sorted(found[0].glob("*.jpg"))[:100]
        raw_det = geom_ok = http_acc = 0
        for p in imgs:
            im = cv2.imread(str(p))
            if im is None:
                continue
            t, sc, pad = letterbox_pose(im, (448, 448))
            dets = decode_yolo_pose_output(pose_sess.run(None, {in_name: t})[0], sc, pad, conf_thres=0.25)
            if dets:
                raw_det += 1
                any_geom = False
                for _, bbox, _ in dets:
                    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
                    ratio = bw / max(bh, 1e-6)
                    if bw >= 18.0 and bh >= 9.0 and 0.55 <= ratio <= 8.5:
                        any_geom = True
                if any_geom:
                    geom_ok += 1
            _, res = post_image(f"{BASE_URL}/recognize", p.read_bytes(), "image/jpeg")
            if res.get("plates"):
                http_acc += 1
        out[cond] = {
            "n": len(imgs),
            "raw_detector_detected": raw_det,
            "raw_detector_pct": round(raw_det / max(len(imgs), 1) * 100.0, 2),
            "geometry_gate_passed": geom_ok,
            "http_gate_accepted": http_acc,
            "http_gate_pct": round(http_acc / max(len(imgs), 1) * 100.0, 2),
            "rejected_by_ocr_and_antifp_gate": max(0, geom_ok - http_acc),
        }
        print(f"[CCPD] {cond:15s}: det={raw_det}/100 -> geom={geom_ok}/100 -> http_accepted={http_acc}/100 (filtered_by_gate={geom_ok - http_acc})", flush=True)
    return out


def run_negative_event_audit() -> dict:
    hn_dir = AVTO_MODEL / "artifacts/03_eval_external/hard_neg"
    if not hn_dir.exists():
        hn_dir = DS_ROOT / "datasets/hard_negatives"
    imgs = sorted(p for p in hn_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:200]
    sf_fp = 0
    for p in imgs:
        data = p.read_bytes()
        ct = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        _, r1 = post_image(f"{BASE_URL}/recognize", data, ct)
        if r1.get("plates"):
            sf_fp += 1
    n = len(imgs)
    res = {
        "negative_images_tested": n,
        "single_frame_fp_count": sf_fp,
        "single_frame_fp_pct": round(sf_fp / max(n, 1) * 100.0, 2),
        "single_frame_fp_wilson_95": list(wilson_ci_95(sf_fp, n)),
        "stream_3frame_event_far": "BLOCKED_BY_TRACKER_PANIC_AT_src/domain/tracker.rs:107",
        "stream_defect_note": "POST /stream/frame panicked (exit 134, index out of bounds len 0 index 0) when a new camera received >=2 detections in a single frame because matched_track_idx was not grown when pushing new tracks.",
    }
    print(f"[NEG] n={n}: single_frame_fp={sf_fp}/{n} ({res['single_frame_fp_pct']}%) CI95={res['single_frame_fp_wilson_95']} | stream_event_far=BLOCKED_BY_TRACKER_PANIC", flush=True)
    return res


def run_short_http_load() -> dict:
    sample = (REPO / "samples/00_full_wog_0.jpg").read_bytes()
    for _ in range(20):
        post_image(f"{BASE_URL}/recognize", sample)
    failed = timeouts = 0
    lats: list[float] = []

    def req_one(_):
        try:
            dt, _ = post_image(f"{BASE_URL}/recognize", sample)
            return ("ok", dt)
        except TimeoutError:
            return ("timeout", 0.0)
        except Exception:
            return ("err", 0.0)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        for st, dt in ex.map(req_one, range(1000)):
            if st == "ok":
                lats.append(dt)
            elif st == "timeout":
                timeouts += 1
            else:
                failed += 1
    wall = time.perf_counter() - t0
    lats.sort()
    n_ok = len(lats)
    res = {
        "requests_total": 1000,
        "completed": n_ok,
        "failed": failed,
        "timeouts": timeouts,
        "warmup_requests": 20,
        "concurrency": 4,
        "workers": 2,
        "intra_threads": 2,
        "wall_s": round(wall, 2),
        "throughput_req_per_s": round(n_ok / max(wall, 1e-6), 1),
        "mean_ms": round(statistics.mean(lats), 2),
        "p50_ms": round(statistics.median(lats), 2),
        "p95_ms": round(lats[min(n_ok - 1, int(0.95 * n_ok))], 2),
        "p99_ms": round(lats[min(n_ok - 1, int(0.99 * n_ok))], 2),
        "max_ms": round(lats[-1], 2),
        "server_peak_rss_mb": get_server_rss_mb(),
    }
    print(f"[LOAD] 1000 reqs in {res['wall_s']}s = {res['throughput_req_per_s']} req/s | p50={res['p50_ms']} p95={res['p95_ms']} p99={res['p99_ms']} max={res['max_ms']} ms | RSS={res['server_peak_rss_mb']} MB", flush=True)
    return res


def run_layered_leakage_audit() -> dict:
    with open(OCR_DIR / "train_v2_ocr.csv", encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))
    train_plates = {normalize_canonical(r["plate_text"]) for r in train_rows}
    train_stems = {Path(r["image_path"]).name for r in train_rows}

    # Exact SHA-256 of train images (sample all real train files — deduplicate by path first)
    train_paths = sorted({OCR_DIR / r["image_path"] for r in train_rows})
    train_hashes = set()
    for p in train_paths:
        if p.exists():
            train_hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())
    print(f"[LEAK] Hashed {len(train_paths)} unique train OCR images ({len(train_hashes)} unique SHA-256).", flush=True)

    ocr_sess = ort.InferenceSession(str(REPO / "models/cct_xs_v22_gab_144x72_a16w8.onnx"), providers=["CPUExecutionProvider"])
    in_name = ocr_sess.get_inputs()[0].name
    import yaml
    from fast_plate_ocr.core.process import postprocess_output, read_and_resize_plate_image
    from fast_plate_ocr.train.model.config import load_plate_config_from_yaml
    pcfg = load_plate_config_from_yaml(AVTO_MODEL / "configs/plate_cct_v21_144x72.yaml")

    splits_out = {}
    for sp in ["test_ocr_2025", "test_ocr_1995", "test_transit", "test_custom", "test_options2_2d"]:
        with open(OCR_DIR / f"{sp}.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        exact_sha = name_ov = plate_ov = 0
        unseen_idx = []
        for idx, r in enumerate(rows):
            p = OCR_DIR / r["image_path"]
            if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() in train_hashes:
                exact_sha += 1
            if p.name in train_stems:
                name_ov += 1
            if normalize_canonical(r["plate_text"]) in train_plates:
                plate_ov += 1
            else:
                unseen_idx.append(idx)

        # Evaluate OCR on unseen-plate-string subset
        if unseen_idx:
            u_rows = [rows[i] for i in unseen_idx]
            imgs = np.stack([read_and_resize_plate_image(str(OCR_DIR / r["image_path"]), 72, 144, "rgb").astype(np.float32) for r in u_rows], axis=0)
            preds = []
            for i in range(0, len(imgs), 256):
                o = ocr_sess.run(None, {in_name: imgs[i : i + 256]})[0]
                preds.extend(x.plate for x in postprocess_output(o, pcfg.max_plate_slots, pcfg.alphabet, pcfg.pad_char, True))
            u_ok = sum(1 for r, pr in zip(u_rows, preds) if normalize_canonical(pr) == normalize_canonical(r["plate_text"]))
            u_pct = round(u_ok / len(u_rows) * 100.0, 2)
            u_ci = list(wilson_ci_95(u_ok, len(u_rows)))
        else:
            u_ok, u_pct, u_ci = 0, 0.0, [0.0, 0.0]

        n = len(rows)
        splits_out[sp] = {
            "n": n,
            "exact_sha256_dups": exact_sha,
            "filename_overlap": name_ov,
            "plate_string_overlap": plate_ov,
            "plate_string_overlap_pct": round(plate_ov / max(n, 1) * 100.0, 2),
            "unseen_plate_n": len(unseen_idx),
            "unseen_plate_exact": u_ok,
            "unseen_plate_exact_pct": u_pct,
            "unseen_plate_wilson_95": u_ci,
        }
        print(f"[LEAK] {sp:17s}: sha256_dups={exact_sha}/{n}, plate_ov={plate_ov}/{n} ({splits_out[sp]['plate_string_overlap_pct']}%) | unseen_plate_exact={u_ok}/{len(unseen_idx)} ({u_pct}%)", flush=True)
    return splits_out


def main() -> None:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO), text=True).strip()
    report = {
        "audit_date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": commit,
        "e2e_false_negatives": run_e2e_audit(),
        "ccpd_stage_breakdown": run_ccpd_stage_audit(),
        "negative_event_far": run_negative_event_audit(),
        "short_http_load_1000": run_short_http_load(),
        "layered_leakage_ocr": run_layered_leakage_audit(),
    }
    out_path = REPO / "benchmarks/audit_2026_12_13.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nAUDIT COMPLETE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
