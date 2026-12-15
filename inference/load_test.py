"""Hit POST /generate and write latency numbers for the design doc."""

from __future__ import annotations

import json
import statistics
import threading
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8765/generate"
BODY = json.dumps({"alphabet": "dna", "n": 8}).encode("utf-8")
OUT = Path(__file__).resolve().parents[1] / "docs" / "inference_load_test.json"


def one_request() -> tuple[int, float]:
    started = time.perf_counter()
    request = urllib.request.Request(
        URL,
        data=BODY,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        response.read()
        code = response.status
    return code, (time.perf_counter() - started) * 1000


def run_series(count: int, workers: int) -> dict:
    latencies: list[float] = []
    errors = 0
    lock = threading.Lock()

    def worker(jobs: int) -> None:
        nonlocal errors
        for _ in range(jobs):
            try:
                code, elapsed = one_request()
                with lock:
                    if code == 200:
                        latencies.append(elapsed)
                    else:
                        errors += 1
            except Exception:
                with lock:
                    errors += 1

    started = time.perf_counter()
    base, extra = divmod(count, workers)
    threads = []
    for index in range(workers):
        jobs = base + (1 if index < extra else 0)
        thread = threading.Thread(target=worker, args=(jobs,))
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()
    wall = time.perf_counter() - started
    ordered = sorted(latencies)

    def percentile(q: float) -> float:
        if not ordered:
            return 0.0
        pos = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
        return ordered[pos]

    return {
        "requests": count,
        "workers": workers,
        "ok": len(latencies),
        "errors": errors,
        "wall_s": round(wall, 3),
        "rps": round(len(latencies) / wall, 2) if wall else 0.0,
        "mean_ms": round(statistics.fmean(latencies), 2) if latencies else 0.0,
        "p50_ms": round(percentile(0.50), 2),
        "p95_ms": round(percentile(0.95), 2),
        "max_ms": round(max(latencies), 2) if latencies else 0.0,
        "latencies_ms": [round(value, 3) for value in latencies],
    }


def main() -> None:
    for _ in range(10):
        one_request()
    report = {
        "endpoint": "/generate",
        "body": {"alphabet": "dna", "n": 8},
        "warmup_excluded": 10,
        "series": [run_series(100, 1), run_series(100, 4)],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            [{k: v for k, v in s.items() if k != "latencies_ms"} for s in report["series"]],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
