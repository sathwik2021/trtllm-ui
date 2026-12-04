from __future__ import annotations

"""TEST 3: realistic fan-out timing, direct vs proxy.

8 different ~900-token prompts (distinct real source files, so no shared
prefix cache), max_tokens=256, temperature 0, stream false.

For concurrency c in [1, 3, 4, 8]: 5 repeats per route, direct URL first
then proxy URL. Each repeat fires c requests simultaneously. Plus one
sequential c=3 baseline. While everything runs, /api/request-stats is
polled every 0.5s to capture the max total_active observed.
"""

import asyncio
import json
import statistics
import sys
import threading
import time
from pathlib import Path

import httpx

from common import (
    BACKEND_BASE,
    DIRECT_BASE,
    MODEL_DIR,
    MODEL_NAME,
    PROXY_BASE,
    REQUEST_STATS_URL,
    RESULTS_DIR,
    TIMEOUT,
    load_tokenizer,
    mann_whitney_u,
    median,
    save,
)

REPO = Path(__file__).resolve().parent.parent
SOURCE_FILES = [
    "backend/deployment_manager.py",
    "backend/main.py",
    "backend/benchmark_manager.py",
    "backend/build_sweep.py",
    "backend/capability_probe.py",
    "README.md",
    "trtllm-ui-build-spec.md",
    "PHASE5_STATUS.md",
]
TARGET_PROMPT_TOKENS = 900
MAX_TOKENS = 256
CONCURRENCIES = [1, 3, 4, 8]
REPEATS = 5
SEQUENTIAL_REPEATS = 1
ROUTES = [("direct", DIRECT_BASE), ("proxy", PROXY_BASE)]


class StatsSampler(threading.Thread):
    def __init__(self, interval: float = 0.5):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self.started_at = time.time()
        self.error: str | None = None

    def run(self) -> None:
        with httpx.Client(timeout=httpx.Timeout(10.0)) as client:
            while not self._stop.is_set():
                t = time.time()
                try:
                    resp = client.get(REQUEST_STATS_URL)
                    body = resp.json()
                    total_active = body.get("total_active")
                except Exception as exc:
                    total_active = None
                    self.error = f"{type(exc).__name__}: {exc}"
                self.samples.append(
                    {"t": t, "rel": t - self.started_at, "total_active": total_active}
                )
                self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()

    def max_active_between(self, t0: float, t1: float):
        vals = [
            s["total_active"]
            for s in self.samples
            if t0 <= s["t"] <= t1 and s["total_active"] is not None
        ]
        return max(vals) if vals else None


def build_prompts(tokenizer) -> list[dict]:
    prompts = []
    for rel in SOURCE_FILES:
        text = (REPO / rel).read_text(encoding="utf-8", errors="replace")
        ids = tokenizer.encode(text, add_special_tokens=False)
        trimmed = ids[:TARGET_PROMPT_TOKENS]
        content = tokenizer.decode(trimmed, skip_special_tokens=True)
        prompts.append(
            {
                "source": rel,
                "text": content,
                "token_ids": len(trimmed),
                "chars": len(content),
            }
        )
    return prompts


async def fire(base: str, prompt_text: str, client: httpx.AsyncClient) -> dict:
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "stream": False,
    }
    t0 = time.perf_counter()
    wall0 = time.time()
    try:
        resp = await client.post(f"{base}/chat/completions", json=payload)
        t1 = time.perf_counter()
        wall1 = time.time()
        body = resp.json()
        if resp.status_code != 200:
            return {
                "start": wall0,
                "end": wall1,
                "t0": t0,
                "t1": t1,
                "latency": t1 - t0,
                "status": resp.status_code,
                "completion_tokens": None,
                "error": body,
            }
        usage = body.get("usage") or {}
        return {
            "start": wall0,
            "end": wall1,
            "t0": t0,
            "t1": t1,
            "latency": t1 - t0,
            "status": resp.status_code,
            "completion_tokens": usage.get("completion_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "error": None,
        }
    except Exception as exc:
        t1 = time.perf_counter()
        return {
            "start": wall0,
            "end": time.time(),
            "t0": t0,
            "t1": t1,
            "latency": t1 - t0,
            "status": None,
            "completion_tokens": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


async def run_batch(base: str, prompt_texts: list[str]) -> dict:
    limits = httpx.Limits(max_connections=max(64, len(prompt_texts) + 8))
    timeout = httpx.Timeout(600.0, connect=15.0)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        t_start = time.time()
        perf_start = time.perf_counter()
        results = await asyncio.gather(*(fire(base, p, client) for p in prompt_texts))
        perf_end = time.perf_counter()
        t_end = time.time()
    wall = perf_end - perf_start
    latencies = [r["latency"] for r in results]
    toks = [r["completion_tokens"] for r in results if r["completion_tokens"]]
    total_tokens = sum(toks) if toks else 0
    stream_tps = [
        (r["completion_tokens"] / r["latency"])
        for r in results
        if r["completion_tokens"] and r["latency"] > 0
    ]
    return {
        "requests": [
            {
                "start": r["start"],
                "end": r["end"],
                "latency_s": r["latency"],
                "status": r["status"],
                "completion_tokens": r["completion_tokens"],
                "prompt_tokens": r.get("prompt_tokens"),
                "error": r["error"],
            }
            for r in results
        ],
        "wall_s": wall,
        "t_start": t_start,
        "t_end": t_end,
        "aggregate_tokens": total_tokens,
        "aggregate_tok_per_s": total_tokens / wall if wall else 0.0,
        "per_stream_tok_per_s": stream_tps,
        "effective_concurrency": (sum(latencies) / wall) if wall else 0.0,
        "latencies": latencies,
        "errors": sum(1 for r in results if r["status"] != 200),
    }


async def run_sequential(base: str, prompt_texts: list[str]) -> dict:
    limits = httpx.Limits(max_connections=8)
    timeout = httpx.Timeout(600.0, connect=15.0)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        t_start = time.time()
        perf_start = time.perf_counter()
        results = []
        for p in prompt_texts:
            results.append(await fire(base, p, client))
        perf_end = time.perf_counter()
        t_end = time.time()
    wall = perf_end - perf_start
    latencies = [r["latency"] for r in results]
    toks = [r["completion_tokens"] for r in results if r["completion_tokens"]]
    total_tokens = sum(toks) if toks else 0
    return {
        "requests": [
            {
                "start": r["start"],
                "end": r["end"],
                "latency_s": r["latency"],
                "status": r["status"],
                "completion_tokens": r["completion_tokens"],
                "prompt_tokens": r.get("prompt_tokens"),
                "error": r["error"],
            }
            for r in results
        ],
        "wall_s": wall,
        "t_start": t_start,
        "t_end": t_end,
        "aggregate_tokens": total_tokens,
        "aggregate_tok_per_s": total_tokens / wall if wall else 0.0,
        "per_stream_tok_per_s": [
            (r["completion_tokens"] / r["latency"])
            for r in results
            if r["completion_tokens"] and r["latency"] > 0
        ],
        "effective_concurrency": (sum(latencies) / wall) if wall else 0.0,
        "latencies": latencies,
        "errors": sum(1 for r in results if r["status"] != 200),
    }


def run() -> dict:
    tokenizer = load_tokenizer()
    prompts = build_prompts(tokenizer)
    sampler = StatsSampler(interval=0.5)
    sampler.start()

    runs: list[dict] = []
    with httpx.Client(timeout=TIMEOUT) as warm_client:
        warmup_prompt = (
            "Reply with a single short sentence explaining what a KV cache is."
        )
        try:
            warmup_resp = warm_client.post(
                f"{DIRECT_BASE}/chat/completions",
                json={
                    "model": MODEL_NAME,
                    "messages": [{"role": "user", "content": warmup_prompt}],
                    "max_tokens": 32,
                    "temperature": 0,
                    "stream": False,
                },
            )
            warmup = {"status": warmup_resp.status_code, "discarded": True}
        except Exception as exc:
            warmup = {"status": None, "error": f"{type(exc).__name__}: {exc}", "discarded": True}
    print(f"warmup: {warmup}", flush=True)

    loop_ok = True
    for c in CONCURRENCIES:
        for route_name, base in ROUTES:
            for rep in range(REPEATS):
                texts = [prompts[i % len(prompts)]["text"] for i in range(c)]
                batch = asyncio.run(run_batch(base, texts))
                batch.update({"c": c, "route": route_name, "repeat": rep, "mode": "concurrent"})
                runs.append(batch)
                print(
                    f"c={c} {route_name} rep={rep} wall={batch['wall_s']:.3f}s "
                    f"agg={batch['aggregate_tok_per_s']:.2f} tok/s "
                    f"eff={batch['effective_concurrency']:.2f} err={batch['errors']}",
                    flush=True,
                )
                if batch["errors"]:
                    loop_ok = False

    # sequential baseline: c=3, requests sent one after another
    seq_texts = [prompts[i]["text"] for i in range(3)]
    seq = asyncio.run(run_sequential(DIRECT_BASE, seq_texts))
    seq.update({"c": 3, "route": "sequential-direct", "repeat": 0, "mode": "sequential"})
    runs.append(seq)
    print(
        f"sequential c=3 wall={seq['wall_s']:.3f}s agg={seq['aggregate_tok_per_s']:.2f} tok/s",
        flush=True,
    )

    sampler.stop()
    sampler.join(timeout=5)

    for r in runs:
        r["stats_max_total_active"] = sampler.max_active_between(r["t_start"], r["t_end"])

    # ---- aggregation -------------------------------------------------------
    cells: dict[str, dict] = {}
    for r in runs:
        key = f"c{r['c']}|{r['route']}"
        cells.setdefault(key, []).append(r)

    table = []
    for key, group in cells.items():
        lat_all = [lat for r in group for lat in r["latencies"]]
        agg = [r["aggregate_tok_per_s"] for r in group]
        eff = [r["effective_concurrency"] for r in group]
        wall = [r["wall_s"] for r in group]
        table.append(
            {
                "cell": key,
                "n_runs": len(group),
                "n_requests": len(lat_all),
                "latency_s_median": median(lat_all),
                "latency_s_min": min(lat_all) if lat_all else None,
                "latency_s_max": max(lat_all) if lat_all else None,
                "agg_tok_s_median": median(agg),
                "agg_tok_s_min": min(agg),
                "agg_tok_s_max": max(agg),
                "eff_concurrency_median": median(eff),
                "eff_concurrency_min": min(eff),
                "eff_concurrency_max": max(eff),
                "wall_s_median": median(wall),
                "stats_max_total_active": max(
                    (r["stats_max_total_active"] for r in group
                     if r["stats_max_total_active"] is not None),
                    default=None,
                ),
                "errors": sum(r["errors"] for r in group),
            }
        )

    mw = []
    for c in CONCURRENCIES:
        direct = [lat for r in runs if r["c"] == c and r["route"] == "direct" for lat in r["latencies"]]
        proxy = [lat for r in runs if r["c"] == c and r["route"] == "proxy" for lat in r["latencies"]]
        if direct and proxy:
            res = mann_whitney_u(direct, proxy)
            res["c"] = c
            res["direct_n"] = len(direct)
            res["proxy_n"] = len(proxy)
            res["direct_median_s"] = median(direct)
            res["proxy_median_s"] = median(proxy)
            mw.append(res)

    header = (
        f"{'cell':<24}{'n_req':>6}{'lat_med':>10}{'lat_min':>10}{'lat_max':>10}"
        f"{'agg_med':>10}{'eff_med':>9}{'stats_max':>10}{'err':>5}"
    )
    lines = [header, "-" * len(header)]
    for row in sorted(table, key=lambda r: (r["cell"].split("|")[0], r["cell"])):
        lines.append(
            f"{row['cell']:<24}{row['n_requests']:>6}"
            f"{row['latency_s_median']:>10.3f}{row['latency_s_min']:>10.3f}{row['latency_s_max']:>10.3f}"
            f"{row['agg_tok_s_median']:>10.2f}{row['eff_concurrency_median']:>9.2f}"
            f"{str(row['stats_max_total_active']):>10}{row['errors']:>5}"
        )
    print("\n".join(lines))

    print("\nMann-Whitney U (direct vs proxy, per-request latency):")
    for res in mw:
        print(
            f"  c={res['c']}: n1={res['direct_n']} n2={res['proxy_n']} "
            f"med_direct={res['direct_median_s']:.3f}s med_proxy={res['proxy_median_s']:.3f}s "
            f"U={res['u']:.1f} p={res['p_value_two_sided']:.6f} ({res['method']})"
        )

    print(
        f"\nrequest-stats samples={len(sampler.samples)} "
        f"max_total_active_overall="
        f"{max((s['total_active'] for s in sampler.samples if s['total_active'] is not None), default=None)}"
        + (f" sampler_error={sampler.error}" if sampler.error else "")
    )

    result = {
        "test": "TEST 3 realistic fan-out timing",
        "direct_base": DIRECT_BASE,
        "proxy_base": PROXY_BASE,
        "model": MODEL_NAME,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "target_prompt_tokens": TARGET_PROMPT_TOKENS,
        "prompt_sources": [
            {"source": p["source"], "token_ids": p["token_ids"], "chars": p["chars"]}
            for p in prompts
        ],
        "warmup": warmup,
        "concurrencies": CONCURRENCIES,
        "repeats": REPEATS,
        "sequential_repeats": SEQUENTIAL_REPEATS,
        "table": sorted(table, key=lambda r: (r["cell"].split("|")[0], r["cell"])),
        "mann_whitney": mw,
        "stats_samples": sampler.samples,
        "stats_max_total_active_overall": max(
            (s["total_active"] for s in sampler.samples if s["total_active"] is not None),
            default=None,
        ),
        "stats_sampler_error": sampler.error,
        "runs": runs,
        "no_errors": loop_ok,
    }
    path = save("test3_fanout_timing.json", result)
    print(f"saved -> {path}")
    return result


if __name__ == "__main__":
    run()
