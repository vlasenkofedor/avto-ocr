#!/usr/bin/env python3
"""Self-contained CI HTTP integration & fault-injection test (zero external datasets required)."""

from __future__ import annotations

import json
import struct
import subprocess
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PORT = 18082
BASE = f"http://127.0.0.1:{PORT}"


def req(path: str, data: bytes | None = None, ct: str = "image/jpeg") -> tuple[int, str]:
    r = urllib.request.Request(f"{BASE}{path}", data=data, headers={"Content-Type": ct} if data is not None else {})
    try:
        with urllib.request.urlopen(r, timeout=15) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "ignore")


def make_png_bomb(w: int, h: int) -> bytes:
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    crc = struct.pack(">I", zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + crc + b"\x00\x00\x00\x00IEND\xaeB`\x82"


def main() -> None:
    proc = subprocess.Popen(
        [str(REPO / "target/release/rust_tokio_alpr_server"), "--bind", f"127.0.0.1:{PORT}", "--workers", "1", "--intra-threads", "2"],
        cwd=str(REPO), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        ready = False
        for _ in range(150):
            try:
                st, body = req("/health")
                if st == 200 and json.loads(body)["status"] == "ok":
                    ready = True
                    break
            except Exception:
                time.sleep(0.1)
        assert ready, "Server failed to become healthy within 15s"

        sample = (REPO / "samples/00_full_wog_0.jpg").read_bytes()
        st, body = req("/recognize", sample)
        assert st == 200 and len(json.loads(body)["plates"]) >= 1, f"recognize failed: {st} {body}"

        crop = (REPO / "samples/03_crop_cyr_0_ППБ5.jpg").read_bytes()
        st, body = req("/recognize?crop=true", crop)
        assert st == 200 and len(json.loads(body)["plates"]) == 1, f"crop failed: {st} {body}"

        # Fault-injection assertions
        assert req("/recognize", b"")[0] == 400
        assert req("/recognize", b"\xff\xd8\xffbad")[0] == 400
        assert req("/recognize", make_png_bomb(10000, 10000), "image/png")[0] == 400
        assert req("/stream/frame?camera_id=", sample)[0] == 400
        assert req("/stream/frame?camera_id=" + "x" * 200, sample)[0] == 400

        # Stream tracking + monotonic frame_id ordering assertion
        for fid, expected_hits in ((10, 1), (11, 2)):
            st, body = req(f"/stream/frame?camera_id=ci_cam&frame_id={fid}", sample)
            assert st == 200
            parsed = json.loads(body)
            assert not parsed["out_of_order_dropped"]
            assert parsed["tracks"][0]["hits"] == expected_hits
        st, body = req("/stream/frame?camera_id=ci_cam&frame_id=9", sample)
        assert st == 200 and json.loads(body)["out_of_order_dropped"] is True

        # Observability Prometheus histogram & counter assertions
        st, prom = req("/metrics")
        assert st == 200
        for metric in (
            "alpr_requests_total",
            "alpr_requests_4xx_total",
            "alpr_out_of_order_frames_dropped_total 1",
            "alpr_request_duration_ms_bucket",
            "alpr_pool_wait_ms_bucket",
            "alpr_stage_detect_ms_bucket",
            "alpr_stage_ocr_ms_bucket",
        ):
            assert metric in prom, f"Missing {metric} in /metrics"

        print("CI HTTP INTEGRATION & FAULT-INJECTION SMOKE TESTS: ALL PASSED")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
