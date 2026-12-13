#!/usr/bin/env python3
"""Stage 2 technical evidence runner (zero code/model/threshold/split changes)."""

from __future__ import annotations

import csv
import json
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from fast_plate_ocr.core.process import postprocess_output, read_and_resize_plate_image
from fast_plate_ocr.train.model.config import load_plate_config_from_yaml

from avto_alpr.core.normalizer import normalize_canonical
from avto_alpr.runtime.pose_decode import decode_yolo_pose_output
from avto_alpr.runtime.warp import letterbox_pose
from stage2_metrics_core import match_detections, percentile, summarize_ocr_char_metrics, wilson_ci_95

REPO = Path(__file__).resolve().parent.parent
AVTO_MODEL = REPO.parent.parent
DS_ROOT = Path("/home/fedor/Projects/Avto/avto_dataset")
OCR_DIR = AVTO_MODEL / "artifacts/04_prepared_ocr"
YOLO_DIR = AVTO_MODEL / "artifacts/03_prepared_yolo"
BASE_URL = "http://127.0.0.1:8080"


def post_raw(url: str, data: bytes, ct: str = "image/jpeg") -> tuple[int, float, dict]:
    req = urllib.request.Request(url, data=data, headers={"Content-Type": ct})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, (time.perf_counter() - t0) * 1000.0, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, (time.perf_counter() - t0) * 1000.0, {"error": e.read().decode("utf-8", "ignore")}


def measure_e2e_failure_decomposition(pose_sess: ort.InferenceSession) -> dict:
    """2.1 Decompose all 31 non-exact cases out of 1,322 labeled false_negatives."""
    in_name = pose_sess.get_inputs()[0].name
    with open(DS_ROOT / "datasets/false_negatives/manifest.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["category"] != "06_hard_conditions"]
    stages = {
        "total_labeled": 0,
        "exact_match": 0,
        "detector_miss": 0,
        "geometry_gate_rejected": 0,
        "anti_fp_gate_rejected": 0,
        "ocr_decoding_error": 0,
        "normalization_error": 0,
    }
    for r in rows:
        p = DS_ROOT / r["path"]
        if not p.exists():
            continue
        stages["total_labeled"] += 1
        ct = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        _, _, res = post_raw(f"{BASE_URL}/recognize", p.read_bytes(), ct)
        plates = res.get("plates", [])
        gt_norm = normalize_canonical(r["ground_truth"])
        if any(normalize_canonical(pl["canonical_key"]) == gt_norm for pl in plates):
            stages["exact_match"] += 1
            continue
        if plates:
            if any(pl.get("raw_ocr", "").strip() == r["ground_truth"].strip() for pl in plates):
                stages["normalization_error"] += 1
            else:
                stages["ocr_decoding_error"] += 1
            continue
        im = cv2.imread(str(p))
        t, sc, pad = letterbox_pose(im, (448, 448))
        dets = decode_yolo_pose_output(pose_sess.run(None, {in_name: t})[0], sc, pad, conf_thres=0.25)
        if not dets:
            stages["detector_miss"] += 1
        else:
            any_geom = any(
                (b[2] - b[0]) >= 18.0 and (b[3] - b[1]) >= 9.0 and 0.55 <= (b[2] - b[0]) / max(b[3] - b[1], 1e-6) <= 8.5
                for _, b, _ in dets
            )
            stages["anti_fp_gate_rejected" if any_geom else "geometry_gate_rejected"] += 1
    print(f"[2.1 E2E] {stages}", flush=True)
    return stages


def measure_detection_quality(pose_sess: ort.InferenceSession) -> dict:
    """2.2 Precision, Recall, FP/Image, Mean IoU on deployed A16W8 ONNX (IoU>=0.50, conf>=0.25)."""
    in_name = pose_sess.get_inputs()[0].name
    out = {}
    for split in ["val", "test_wog", "test_kpi"]:
        img_dir = YOLO_DIR / "images" / split
        lbl_dir = YOLO_DIR / "labels" / split
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        tp_t = fp_t = fn_t = 0
        ious_all: list[float] = []
        for p in imgs:
            im = cv2.imread(str(p))
            if im is None:
                continue
            h, w = im.shape[:2]
            gts = []
            lp = lbl_dir / f"{p.stem}.txt"
            if lp.exists():
                for line in lp.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) >= 5:
                        cx, cy, bw, bh = map(float, parts[1:5])
                        gts.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
            t, sc, pad = letterbox_pose(im, (448, 448))
            dets = decode_yolo_pose_output(pose_sess.run(None, {in_name: t})[0], sc, pad, conf_thres=0.25)
            preds = [(float(c), (float(b[0]), float(b[1]), float(b[2]), float(b[3]))) for c, b, _ in dets]
            tp, fp, fn, ious = match_detections(preds, gts, 0.50)
            tp_t += tp
            fp_t += fp
            fn_t += fn
            ious_all.extend(ious)
        prec = tp_t / max(tp_t + fp_t, 1) * 100.0
        rec = tp_t / max(tp_t + fn_t, 1) * 100.0
        out[split] = {
            "images": len(imgs),
            "gt_boxes": tp_t + fn_t,
            "tp": tp_t,
            "fp": fp_t,
            "fn": fn_t,
            "precision_pct": round(prec, 2),
            "recall_pct": round(rec, 2),
            "fp_per_image": round(fp_t / max(len(imgs), 1), 4),
            "mean_iou": round(statistics.mean(ious_all), 4) if ious_all else 0.0,
        }
        print(f"[2.2 DET] {split:10s}: P={out[split]['precision_pct']}% R={out[split]['recall_pct']}% FP/img={out[split]['fp_per_image']} mIoU={out[split]['mean_iou']}", flush=True)
    return out


def measure_ocr_char_metrics() -> dict:
    """2.3 Strict vs Normalized Exact Match, CER, S/I/D, and top character confusions."""
    ocr_sess = ort.InferenceSession(str(REPO / "models/cct_xs_v22_gab_144x72_a16w8.onnx"), providers=["CPUExecutionProvider"])
    in_name = ocr_sess.get_inputs()[0].name
    pcfg = load_plate_config_from_yaml(AVTO_MODEL / "configs/plate_cct_v21_144x72.yaml")
    out = {}
    for sp in ["test_ocr_2025", "test_transit", "test_options2_2d", "test_custom"]:
        with open(OCR_DIR / f"{sp}.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        imgs = np.stack([read_and_resize_plate_image(str(OCR_DIR / r["image_path"]), 72, 144, "rgb").astype(np.float32) for r in rows], axis=0)
        preds = []
        for i in range(0, len(imgs), 256):
            o = ocr_sess.run(None, {in_name: imgs[i : i + 256]})[0]
            preds.extend(x.plate for x in postprocess_output(o, pcfg.max_plate_slots, pcfg.alphabet, pcfg.pad_char, True))
        pairs = [(r["plate_text"].strip(), pr.strip(), normalize_canonical(r["plate_text"]), normalize_canonical(pr)) for r, pr in zip(rows, preds)]
        out[sp] = summarize_ocr_char_metrics(pairs)
        print(f"[2.3 OCR] {sp:17s}: strict={out[sp]['strict_exact_pct']}% norm={out[sp]['normalized_exact_pct']}% CER={out[sp]['cer_pct']}% top3={out[sp]['top_confusions'][:3]}", flush=True)
    return out


def measure_ccpd_and_stream_neg() -> dict:
    """4. Unsupported-Domain FAR on 700 CCPD Chinese plates + fixed 3-frame /stream/frame neg check."""
    ccpd_root = DS_ROOT / "datasets/ccpd"
    ccpd_tot = ccpd_acc = ccpd_std_ua_eu = 0
    per_sub = {}
    for cond in ["ccpd_db", "ccpd_blur", "ccpd_fn", "ccpd_rotate", "ccpd_tilt", "ccpd_weather", "ccpd_challenge"]:
        found = list(ccpd_root.rglob(cond))
        if not found:
            continue
        imgs = sorted(found[0].glob("*.jpg"))[:100]
        acc = std_acc = 0
        for p in imgs:
            _, _, res = post_raw(f"{BASE_URL}/recognize", p.read_bytes(), "image/jpeg")
            pls = res.get("plates", [])
            if pls:
                acc += 1
                if any(pl.get("script") == "standard_latin" for pl in pls):
                    std_acc += 1
        per_sub[cond] = {"n": len(imgs), "any_accepted": acc, "std_ua_eu_format_accepted": std_acc}
        ccpd_tot += len(imgs)
        ccpd_acc += acc
        ccpd_std_ua_eu += std_acc
    # Fixed /stream/frame 3-frame negative-event check (n=200 independent static negative events)
    hn_dir = AVTO_MODEL / "artifacts/03_eval_external/hard_neg"
    if not hn_dir.exists():
        hn_dir = DS_ROOT / "datasets/hard_negatives"
    neg_imgs = sorted(p for p in hn_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:200]
    locked_fp = 0
    for idx, p in enumerate(neg_imgs):
        data = p.read_bytes()
        ct = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        url = f"{BASE_URL}/stream/frame?camera_id=audit_neg_{idx}"
        locked = False
        for _ in range(3):
            st, _, r = post_raw(url, data, ct)
            assert st == 200, f"stream/frame returned {st}"
            if any(tr.get("locked") for tr in r.get("tracks", [])):
                locked = True
        if locked:
            locked_fp += 1
    res = {
        "ccpd_total": ccpd_tot,
        "ccpd_any_accepted": ccpd_acc,
        "ccpd_any_accepted_pct": round(ccpd_acc / max(ccpd_tot, 1) * 100.0, 2),
        "ccpd_std_ua_eu_format_accepted": ccpd_std_ua_eu,
        "ccpd_std_ua_eu_far_pct": round(ccpd_std_ua_eu / max(ccpd_tot, 1) * 100.0, 2),
        "ccpd_std_ua_eu_wilson_95": wilson_ci_95(ccpd_std_ua_eu, ccpd_tot),
        "ccpd_subsets": per_sub,
        "stream_3frame_neg_events": len(neg_imgs),
        "stream_3frame_locked_fp": locked_fp,
        "stream_3frame_far_pct": round(locked_fp / max(len(neg_imgs), 1) * 100.0, 2),
        "stream_3frame_wilson_95": wilson_ci_95(locked_fp, len(neg_imgs)),
    }
    print(f"[4 NEG] CCPD any={ccpd_acc}/{ccpd_tot}, std_ua_eu_FAR={ccpd_std_ua_eu}/{ccpd_tot} ({res['ccpd_std_ua_eu_far_pct']}%) | stream_3f_neg={locked_fp}/{len(neg_imgs)} CI95={res['stream_3frame_wilson_95']}", flush=True)
    return res


def measure_perf_and_reliability() -> dict:
    """5. Cold-start, component latency breakdown, concurrency scaling (1/2/4/8), & 6. Reliability."""
    # Cold-start + model load time on ephemeral port 18081
    t_boot = time.perf_counter()
    proc = subprocess.Popen(
        [str(REPO / "target/release/rust_tokio_alpr_server"), "--bind", "127.0.0.1:18081", "--workers", "2", "--intra-threads", "2"],
        cwd=str(REPO), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    cold_ms = 0.0
    try:
        while time.perf_counter() - t_boot < 15.0:
            try:
                with urllib.request.urlopen("http://127.0.0.1:18081/health", timeout=1) as r:
                    if r.status == 200:
                        cold_ms = round((time.perf_counter() - t_boot) * 1000.0, 1)
                        break
            except Exception:
                time.sleep(0.01)
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    sample = (REPO / "samples/00_full_wog_0.jpg").read_bytes()
    for _ in range(10):
        post_raw(f"{BASE_URL}/recognize", sample)
    # Component breakdown (200 sequential reqs)
    comp = {k: [] for k in ["det_ms", "warp_ms", "ocr_ms", "total_ms", "http_decode_json_ms", "client_rtt_ms"]}
    for _ in range(200):
        _, rtt, body = post_raw(f"{BASE_URL}/recognize", sample)
        tm = body["timings_ms"]
        for k in ["det_ms", "warp_ms", "ocr_ms", "total_ms"]:
            comp[k].append(float(tm[k]))
        comp["http_decode_json_ms"].append(max(0.0, rtt - float(tm["total_ms"])))
        comp["client_rtt_ms"].append(rtt)
    comp_summary = {
        k: {"mean": round(statistics.mean(v), 2), "p95": percentile(sorted(v), 95), "p99": percentile(sorted(v), 99)}
        for k, v in comp.items()
    }
    # Concurrency scaling (1, 2, 4, 8 clients, 200 reqs each)
    scaling = {}
    for c in [1, 2, 4, 8]:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=c) as ex:
            lats = sorted(ex.map(lambda _: post_raw(f"{BASE_URL}/recognize", sample)[1], range(200)))
        wall = time.perf_counter() - t0
        scaling[str(c)] = {
            "concurrency": c,
            "throughput_req_s": round(200 / max(wall, 1e-6), 1),
            "mean_ms": round(statistics.mean(lats), 2),
            "p50_ms": percentile(lats, 50),
            "p95_ms": percentile(lats, 95),
            "p99_ms": percentile(lats, 99),
        }
    # Reliability smoke tests
    rel = {
        "empty_body_status": post_raw(f"{BASE_URL}/recognize", b"", "image/jpeg")[0],
        "corrupt_jpeg_status": post_raw(f"{BASE_URL}/recognize", b"\xff\xd8\xff\x00corrupt", "image/jpeg")[0],
        "unsupported_text_status": post_raw(f"{BASE_URL}/recognize", b"hello world", "text/plain")[0],
        "oversized_17mb_status": post_raw(f"{BASE_URL}/recognize", b"0" * (17 * 1024 * 1024), "image/jpeg")[0],
    }
    with ThreadPoolExecutor(max_workers=8) as ex:
        st_codes = list(ex.map(lambda _: post_raw(f"{BASE_URL}/stream/frame?camera_id=same_cam_stress", sample)[0], range(16)))
    rel["concurrent_same_camera_id_all_200"] = all(s == 200 for s in st_codes)
    with urllib.request.urlopen(f"{BASE_URL}/health", timeout=5) as r:
        rel["health_after_tests_status"] = r.status
    print(f"[5/6 PERF+REL] cold={cold_ms}ms | comp={comp_summary} | scale={scaling} | rel={rel}", flush=True)
    return {"cold_start_ms": cold_ms, "component_latency_ms": comp_summary, "concurrency_scaling": scaling, "reliability": rel}


def main() -> None:
    pose_sess = ort.InferenceSession(str(REPO / "models/yolo26n_pose_v22_448_a16w8.onnx"), providers=["CPUExecutionProvider"])
    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO), text=True).strip(),
        "e2e_failure_decomposition": measure_e2e_failure_decomposition(pose_sess),
        "detection_quality_a16w8": measure_detection_quality(pose_sess),
        "ocr_character_metrics": measure_ocr_char_metrics(),
        "ccpd_and_stream_negative": measure_ccpd_and_stream_neg(),
        "performance_and_reliability": measure_perf_and_reliability(),
    }
    out = REPO / "benchmarks/stage2_evidence_2026_12_13.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSTAGE 2 EVIDENCE COMPLETE -> {out}", flush=True)


if __name__ == "__main__":
    main()
