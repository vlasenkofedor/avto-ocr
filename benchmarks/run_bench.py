#!/usr/bin/env python3
"""Repeatable HTTP latency, throughput, and RSS benchmark for avto-ocr Rust server."""
import argparse
import json
import os
import statistics
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "rust_tokio_alpr_server"


def get_peak_rss_mb(pid: int) -> float:
    hwm = 0.0
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    hwm = int(line.split()[1]) / 1024.0
                    break
    except OSError:
        pass
    return round(hwm, 1)


def post_img(url: str, data: bytes) -> tuple[float, dict]:
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "image/jpeg"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=20) as r:
        body = json.loads(r.read())
    return (time.perf_counter() - t0) * 1000.0, body


def bench_case(
    name: str,
    pose: str,
    ocr: str,
    workers: int,
    threads: int,
    conc: int,
    payload: bytes,
    crop: bool = False,
    n_req: int = 40,
    warmup: int = 6,
    port: int = 18110,
    extra_args: list[str] | None = None,
) -> dict:
    cmd = [
        str(BIN),
        "--bind", f"127.0.0.1:{port}",
        "--workers", str(workers),
        "--intra-threads", str(threads),
        "--pose-model", pose,
        "--ocr-model", ocr,
    ]
    if extra_args:
        cmd.extend(extra_args)
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).read()
                break
            except Exception:
                time.sleep(0.15)
        url = f"http://127.0.0.1:{port}/recognize" + ("?crop=true" if crop else "")
        for _ in range(warmup):
            post_img(url, payload)
        t0 = time.perf_counter()
        if conc == 1:
            res = [post_img(url, payload) for _ in range(n_req)]
        else:
            with ThreadPoolExecutor(max_workers=conc) as ex:
                res = list(ex.map(lambda _: post_img(url, payload), range(n_req)))
        wall = time.perf_counter() - t0
        http_ms = sorted(x[0] for x in res)
        inf_ms = sorted(x[1]["timings_ms"]["total_ms"] for x in res)
        det_ms = [x[1]["timings_ms"]["det_ms"] for x in res]
        warp_ms = [x[1]["timings_ms"]["warp_ms"] for x in res]
        ocr_ms = [x[1]["timings_ms"]["ocr_ms"] for x in res]
        hwm = get_peak_rss_mb(proc.pid)
        plate = res[0][1]["plates"][0]["display_plate"] if res[0][1]["plates"] else "NONE"
        pose_mb = round((ROOT / pose).stat().st_size / (1024**2), 3)
        ocr_mb = round((ROOT / ocr).stat().st_size / (1024**2), 3)
        return {
            "case": name,
            "plate": plate,
            "workers": workers,
            "intra_threads": threads,
            "concurrency": conc,
            "n_req": n_req,
            "fps": round(n_req / wall, 1),
            "http_mean_ms": round(statistics.mean(http_ms), 2),
            "http_p50_ms": round(statistics.median(http_ms), 2),
            "http_p95_ms": round(http_ms[min(n_req - 1, int(0.95 * n_req))], 2),
            "infer_mean_ms": round(statistics.mean(inf_ms), 2),
            "det_mean_ms": round(statistics.mean(det_ms), 2),
            "warp_mean_ms": round(statistics.mean(warp_ms), 4),
            "ocr_mean_ms": round(statistics.mean(ocr_ms), 2),
            "peak_rss_mb": hwm,
            "pose_mb": pose_mb,
            "ocr_mb": ocr_mb,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="Output JSON path")
    parser.add_argument("--n-req", type=int, default=40)
    args = parser.parse_args()

    full_bytes = (ROOT / "samples" / "00_full_wog_0.jpg").read_bytes()
    crop_bytes = (ROOT / "samples" / "03_crop_cyr_0_ППБ5.jpg").read_bytes()

    matrix = [
        ("a16w8_448_1w_1t", "models/yolo26n_pose_v2_448_a16w8.onnx", "models/cct_xs_v21_144x72_a16w8.onnx", 1, 1, 1, full_bytes, False),
        ("a16w8_448_2w_2t", "models/yolo26n_pose_v2_448_a16w8.onnx", "models/cct_xs_v21_144x72_a16w8.onnx", 2, 2, 2, full_bytes, False),
        ("a16w8_448_4w_1t", "models/yolo26n_pose_v2_448_a16w8.onnx", "models/cct_xs_v21_144x72_a16w8.onnx", 4, 1, 4, full_bytes, False),
        ("a16w8_448x256_2w_2t", "models/yolo26n_pose_v2_448x256_a16w8.onnx", "models/cct_xs_v21_144x72_a16w8.onnx", 2, 2, 2, full_bytes, False),
        ("a16w8_448x256_4w_1t", "models/yolo26n_pose_v2_448x256_a16w8.onnx", "models/cct_xs_v21_144x72_a16w8.onnx", 4, 1, 4, full_bytes, False),
        ("int8_448_1w_1t", "models/yolo26n_pose_v2_448_int8.onnx", "models/cct_xs_v21_144x72_int8.onnx", 1, 1, 1, full_bytes, False),
        ("int8_448_4w_1t", "models/yolo26n_pose_v2_448_int8.onnx", "models/cct_xs_v21_144x72_int8.onnx", 4, 1, 4, full_bytes, False),
        ("int8_crop_2w_2t", "models/yolo26n_pose_v2_448_int8.onnx", "models/cct_xs_v21_144x72_int8.onnx", 2, 2, 2, crop_bytes, True),
    ]

    results = []
    for idx, (name, pose, ocr, w, t, c, payload, crop) in enumerate(matrix):
        row = bench_case(name, pose, ocr, w, t, c, payload, crop=crop, n_req=args.n_req, port=18110 + idx)
        print(json.dumps(row), flush=True)
        results.append(row)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "http": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
