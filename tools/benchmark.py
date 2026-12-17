"""Latency and throughput of the model service.

    python tools/benchmark.py --url http://localhost:8000 --key change-me
Writes reports/benchmark.json.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import requests

from iot_anomaly.generator import SensorGenerator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--key", default="change-me")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default="reports/benchmark.json")
    a = ap.parse_args()
    s = requests.Session()
    s.headers["X-API-Key"] = a.key
    gen = SensorGenerator()
    readings = [{k: v for k, v in gen.next_reading().items() if k != "label"} for _ in range(a.n)]

    for r in readings[:20]:  # warm-up
        s.post(f"{a.url}/v1/predict", json=r)
    lat = []
    for r in readings:
        t0 = time.perf_counter()
        resp = s.post(f"{a.url}/v1/predict", json=r)
        lat.append((time.perf_counter() - t0) * 1000)
        resp.raise_for_status()
    lat.sort()

    batch = 100
    t0 = time.perf_counter()
    for i in range(0, len(readings), batch):
        s.post(f"{a.url}/v1/predict", json={"readings": readings[i:i + batch]}).raise_for_status()
    batch_rate = len(readings) / (time.perf_counter() - t0)

    res = {
        "single_request_ms": {"p50": round(statistics.median(lat), 2),
                              "p95": round(lat[int(0.95 * len(lat)) - 1], 2),
                              "p99": round(lat[int(0.99 * len(lat)) - 1], 2), "n": len(lat)},
        "single_request_throughput_per_s": round(1000 / statistics.mean(lat), 1),
        "batch100_throughput_readings_per_s": round(batch_rate, 1),
        "setup": "one model-api container (gunicorn, 1 worker, 4 threads), client on the same host",
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
