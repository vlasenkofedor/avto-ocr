#!/usr/bin/env python3
"""On-device ARM SBC optimization benchmark suite for rust_tokio_alpr_server."""

from __future__ import annotations

import json
import platform
import statistics
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target/release/rust_tokio_alpr_server"
PORT = 18085
BASE = f"http://127.0.0.1:{PORT}"


def read_soc_temp_c() -> float | None:
    temps = []
    for p in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            v = float(p.read_text().strip())
            temps.append(v / 1000.0 if v > 200.0 else v)
        except OSError:
            pass
    return round(max(temps), 1) if temps else None


def read_vmhwm_mb(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return 0.0


def post_img(path: str, data: bytes) -> tuple[float, dict]:
    req = urllib.request.Request(f"{BASE}{path}", data=data, headers={"Content-Type": "image/jpeg"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as r:
        return (time.perf_counter() - t0) * 1000.0, json.loads(r.read())


def pct(vals: list[float], p: float) -> float:
    return round(vals[min(len(vals) - 1, int(p / 100.0 * len(vals)))], 2)


def bench_config(
    name: str,
    args: list[str],
    path_fn,
    img: bytes,
    n_warm: int,
    n_req: int,
    conc: int,
) -> dict:
    temp_before = read_soc_temp_c()
    t_boot = time.perf_counter()
    proc = subprocess.Popen(
        [str(BIN), "--bind", f"127.0.0.1:{PORT}", *args],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    cold_ms = 0.0
    try:
        while time.perf_counter() - t_boot < 30.0:
            try:
                with urllib.request.urlopen(f"{BASE}/health", timeout=2) as r:
                    if r.status == 200:
                        cold_ms = round((time.perf_counter() - t_boot) * 1000.0, 1)
                        break
            except Exception:
                time.sleep(0.05)
        assert cold_ms > 0.0, f"{name}: server failed to start"

        for i in range(n_warm):
            post_img(path_fn(i), img)

        t0 = time.perf_counter()
        if conc == 1:
            results = [post_img(path_fn(n_warm + i), img) for i in range(n_req)]
        else:
            with ThreadPoolExecutor(max_workers=conc) as ex:
                results = list(ex.map(lambda i: post_img(path_fn(n_warm + i), img), range(n_req)))
        wall = time.perf_counter() - t0

        rtts = sorted(r[0] for r in results)
        dets = [float(r[1]["timings_ms"]["det_ms"]) for r in results]
        ocrs = [float(r[1]["timings_ms"]["ocr_ms"]) for r in results]
        tots = [float(r[1]["timings_ms"]["total_ms"]) for r in results]
        rss_mb = read_vmhwm_mb(proc.pid)
        temp_after = read_soc_temp_c()
        body0 = results[-1][1]
        if "plates" in body0:
            sample_plates = [pl["canonical_key"] for pl in body0.get("plates", [])]
        else:
            sample_plates = [tr["plate"]["canonical_key"] for tr in body0.get("tracks", [])]

        res = {
            "name": name,
            "args": args,
            "requests": n_req,
            "warmup": n_warm,
            "concurrency": conc,
            "cold_start_ms": cold_ms,
            "wall_s": round(wall, 2),
            "throughput_req_s": round(n_req / max(wall, 1e-6), 2),
            "rtt_mean_ms": round(statistics.mean(rtts), 2),
            "rtt_p50_ms": pct(rtts, 50),
            "rtt_p95_ms": pct(rtts, 95),
            "rtt_p99_ms": pct(rtts, 99),
            "rtt_max_ms": round(rtts[-1], 2),
            "det_mean_ms": round(statistics.mean(dets), 2),
            "ocr_mean_ms": round(statistics.mean(ocrs), 2),
            "server_total_mean_ms": round(statistics.mean(tots), 2),
            "peak_rss_mb": rss_mb,
            "soc_temp_before_c": temp_before,
            "soc_temp_after_c": temp_after,
            "sample_plates": sample_plates,
        }
        print(
            f"[RPI] {name:30s}: {res['throughput_req_s']:6.2f} req/s | p50={res['rtt_p50_ms']:7.2f} p95={res['rtt_p95_ms']:7.2f} ms "
            f"(det={res['det_mean_ms']:6.1f} ocr={res['ocr_mean_ms']:5.1f}) | RSS={rss_mb:5.1f} MB | T={temp_before}->{temp_after}C | plates={sample_plates}",
            flush=True,
        )
        return res
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def main() -> None:
    board = Path("/proc/device-tree/model").read_text(errors="ignore").strip("\x00\n ") if Path("/proc/device-tree/model").exists() else platform.machine()
    gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip() if Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").exists() else "unknown"
    full_img = (ROOT / "samples/00_full_wog_0.jpg").read_bytes()
    sub_img = (ROOT / "samples/00_full_wog_0_640x360.jpg").read_bytes()
    crop_img = (ROOT / "samples/03_crop_cyr_0_ППБ5.jpg").read_bytes()

    m_448x256_fp32 = ["--pose-model", "models/yolo26n_pose_v2_448x256_fp32.onnx", "--ocr-model", "models/cct_xs_v22_gab_144x72_fp32.onnx"]
    m_448x256_int8 = ["--pose-model", "models/yolo26n_pose_v2_448x256_int8.onnx", "--ocr-model", "models/cct_xs_v22_gab_144x72_int8.onnx"]
    m_320x192_fp32 = ["--pose-model", "models/yolo26n_pose_v22_320x192_fp32.onnx", "--ocr-model", "models/cct_xs_v22_gab_144x72_fp32.onnx"]

    runs = [
        bench_config("448x256_fp32_1x4", ["--workers", "1", "--intra-threads", "4", *m_448x256_fp32], lambda _: "/recognize", full_img, 3, 25, 1),
        bench_config("448x256_int8_1x4", ["--workers", "1", "--intra-threads", "4", *m_448x256_int8], lambda _: "/recognize", full_img, 3, 25, 1),
        bench_config("320x192_fp32_1x4_fulljpg", ["--workers", "1", "--intra-threads", "4", *m_320x192_fp32], lambda _: "/recognize", full_img, 3, 30, 1),
        bench_config("320x192_fp32_1x4_640x360", ["--workers", "1", "--intra-threads", "4", *m_320x192_fp32], lambda _: "/recognize", sub_img, 3, 30, 1),
        bench_config("320x192_fp32_2x2_640x360", ["--workers", "2", "--intra-threads", "2", *m_320x192_fp32], lambda _: "/recognize", sub_img, 3, 30, 2),
        bench_config("stream_locked_320x192_640x360", ["--workers", "1", "--intra-threads", "4", *m_320x192_fp32], lambda i: f"/stream/frame?camera_id=gate1&frame_id={i+1}", sub_img, 5, 30, 1),
        bench_config("stream_motion_gate_static", ["--workers", "1", "--intra-threads", "4", *m_320x192_fp32], lambda i: f"/stream/frame?camera_id=gate2&frame_id={i+1}&motion_gate=true", sub_img, 2, 50, 1),
        bench_config("crop_only_fp32_1x4", ["--workers", "1", "--intra-threads", "4", *m_320x192_fp32], lambda _: "/recognize?crop=true", crop_img, 5, 50, 1),
    ]
    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "board": board,
        "cpu_governor": gov,
        "arch": platform.machine(),
        "kernel": platform.release(),
        "binary_bytes": BIN.stat().st_size,
        "runs": runs,
    }
    out = ROOT / "benchmarks/rpi3_optimized_2026_12_14.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRPI OPTIMIZED BENCHMARK COMPLETE -> {out}", flush=True)


if __name__ == "__main__":
    main()
