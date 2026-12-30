"""Lightweight local scoring latency benchmark."""
from __future__ import annotations

import argparse
import statistics
import time

import httpx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8080/v1/score")
    parser.add_argument("--n", type=int, default=100)
    args = parser.parse_args()

    payload = {
        "user_id": "bench-42",
        "amount": 320.0,
        "merchant_category": "electronics",
        "country": "US",
        "device_risk": 0.42,
        "hour": 14,
    }
    latencies_ms: list[float] = []
    with httpx.Client(timeout=5.0) as client:
        for _ in range(args.n):
            t0 = time.perf_counter()
            r = client.post(args.url, json=payload)
            r.raise_for_status()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    latencies_ms.sort()
    p50 = statistics.median(latencies_ms)
    p95 = latencies_ms[int(0.95 * (len(latencies_ms) - 1))]
    p99 = latencies_ms[int(0.99 * (len(latencies_ms) - 1))]
    print(f"n={args.n} p50={p50:.2f}ms p95={p95:.2f}ms p99={p99:.2f}ms max={latencies_ms[-1]:.2f}ms")


if __name__ == "__main__":
    main()
