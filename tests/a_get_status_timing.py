from __future__ import annotations

"""A: time deployment_manager.get_status(<deployment_id>) 20 times in-process,
once while idle, once while a c=4 benchmark runs. Reports min/median/max ms
plus a per-call breakdown (docker inspect vs /v1/models probe) to confirm
where the time goes.
"""

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import httpx

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from backend import deployment_manager  # noqa: E402

from common import BACKEND_BASE, DEPLOYMENT_ID, save  # noqa: E402

N = 20


def stats(samples_ms: list[float]) -> dict:
    return {
        "n": len(samples_ms),
        "min_ms": min(samples_ms),
        "median_ms": statistics.median(samples_ms),
        "max_ms": max(samples_ms),
        "mean_ms": statistics.fmean(samples_ms),
        "samples_ms": samples_ms,
    }


def time_get_status() -> tuple[float, str]:
    t0 = time.perf_counter()
    record = deployment_manager.get_status(DEPLOYMENT_ID)
    ms = (time.perf_counter() - t0) * 1000.0
    return ms, record.get("status", "?")


def breakdown(n: int = 5) -> dict:
    """Separately time the two blocking pieces inside get_status()."""
    rec = deployment_manager.get_status(DEPLOYMENT_ID)
    name = rec["container_name"]
    port = rec["port"]
    inspect_ms, probe_ms, total_ms = [], [], []
    for _ in range(n):
        t0 = time.perf_counter()
        deployment_manager._docker_inspect(name)
        t1 = time.perf_counter()
        try:
            with urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2):
                pass
        except Exception:
            pass
        t2 = time.perf_counter()
        inspect_ms.append((t1 - t0) * 1000.0)
        probe_ms.append((t2 - t1) * 1000.0)
        total_ms.append((t2 - t0) * 1000.0)
    return {
        "n": n,
        "docker_inspect_ms": stats(inspect_ms),
        "v1_models_probe_ms": stats(probe_ms),
        "sum_ms": stats(total_ms),
    }


def main() -> int:
    out: dict = {"deployment_id": DEPLOYMENT_ID, "n_per_phase": N}

    # ---- phase 1: idle -------------------------------------------------
    deployment_manager.get_status(DEPLOYMENT_ID)  # warm the record
    idle_samples = []
    idle_status = set()
    for _ in range(N):
        ms, status = time_get_status()
        idle_samples.append(ms)
        idle_status.add(status)
    out["idle"] = stats(idle_samples)
    out["idle"]["statuses_seen"] = sorted(idle_status)
    out["idle_breakdown"] = breakdown()

    # ---- phase 2: while a c=4 benchmark runs ---------------------------
    with httpx.Client(timeout=httpx.Timeout(60.0)) as client:
        before = client.get(f"{BACKEND_BASE}/api/benchmarks/status").json()
        if before.get("status") not in ("idle", None):
            print(f"benchmark busy before start: {before.get('status')}", flush=True)
            return 1
        started = client.post(
            f"{BACKEND_BASE}/api/benchmarks",
            json={
                "deployment_id": DEPLOYMENT_ID,
                "request_count": 32,
                "concurrency": 4,
                "max_tokens": 64,
                "request_timeout": 120.0,
            },
        )
        out["benchmark_start_status"] = started.status_code
        out["benchmark_start_body"] = started.json()
        print(f"benchmark start -> {started.status_code}", flush=True)
        if started.status_code >= 400:
            out["error"] = started.text
            save("a_get_status_timing.json", out)
            print(json.dumps(out, indent=2))
            return 1

        deadline = time.time() + 120
        job = None
        while time.time() < deadline:
            job = client.get(f"{BACKEND_BASE}/api/benchmarks/status").json()
            if job.get("status") == "running":
                break
            time.sleep(0.1)
        out["benchmark_status_at_sampling"] = (job or {}).get("status")

        bench_samples = []
        bench_status = set()
        poll_gaps = []
        last_poll = time.perf_counter()
        for _ in range(N):
            gap = time.perf_counter() - last_poll
            poll_gaps.append(gap * 1000.0)
            ms, status = time_get_status()
            bench_samples.append(ms)
            bench_status.add(status)
            last_poll = time.perf_counter()
        out["benchmark"] = stats(bench_samples)
        out["benchmark"]["statuses_seen"] = sorted(bench_status)
        out["benchmark"]["wall_ms_for_20_calls"] = sum(bench_samples)
        out["benchmark"]["poll_gap_ms"] = stats(poll_gaps)
        out["benchmark"]["job_status_after_sampling"] = (job or {}).get("status")

        deadline = time.time() + 300
        while time.time() < deadline:
            job = client.get(f"{BACKEND_BASE}/api/benchmarks/status").json()
            if job.get("status") in ("idle", "completed", "failed", "error"):
                break
            time.sleep(1.0)
        out["benchmark_final"] = job

    path = save("a_get_status_timing.json", out)
    print(json.dumps(
        {
            "idle": {k: out["idle"][k] for k in ("n", "min_ms", "median_ms", "max_ms", "mean_ms")},
            "idle_breakdown": {
                "docker_inspect": {k: out["idle_breakdown"]["docker_inspect_ms"][k]
                                   for k in ("min_ms", "median_ms", "max_ms")},
                "v1_models_probe": {k: out["idle_breakdown"]["v1_models_probe_ms"][k]
                                    for k in ("min_ms", "median_ms", "max_ms")},
            },
            "benchmark": {k: out["benchmark"][k] for k in ("n", "min_ms", "median_ms", "max_ms", "mean_ms", "wall_ms_for_20_calls", "statuses_seen")},
            "benchmark_start_status": out["benchmark_start_status"],
            "benchmark_final_status": (out.get("benchmark_final") or {}).get("status"),
        },
        indent=2,
    ))
    print(f"saved -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
