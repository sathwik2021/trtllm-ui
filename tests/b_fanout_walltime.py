from __future__ import annotations

"""B: post-patch repeat of Test 3, proxy vs direct, c=3 and c=4 only,
10 repeats each. Statistics are computed on PER-RUN WALL TIME (n=10 per
cell), with Mann-Whitney U on wall times.
"""

import asyncio
import json
import statistics
import sys
import threading
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    DIRECT_BASE,
    MODEL_NAME,
    PROXY_BASE,
    REQUEST_STATS_URL,
    mann_whitney_u,
    median,
    save,
)
from test3_fanout_timing import (  # noqa: E402
    MAX_TOKENS,
    REPO,
    TARGET_PROMPT_TOKENS,
    build_prompts,
    run_batch,
    run_sequential,
)

from common import load_tokenizer  # noqa: E402

CONCURRENCIES = [3, 4]
REPEATS = 10
SEQUENTIAL_REPEATS = 5
ROUTES = [("direct", DIRECT_BASE), ("proxy", PROXY_BASE)]
LABEL = "postpatch"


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
                    body = client.get(REQUEST_STATS_URL).json()
                    total_active = body.get("total_active")
                    peak_total_active = body.get("peak_total_active")
                except Exception as exc:
                    total_active = peak_total_active = None
                    self.error = f"{type(exc).__name__}: {exc}"
                self.samples.append(
                    {"t": t, "rel": t - self.started_at,
                     "total_active": total_active,
                     "peak_total_active": peak_total_active}
                )
                self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()

    def max_between(self, key: str, t0: float, t1: float):
        vals = [s[key] for s in self.samples if t0 <= s["t"] <= t1 and s[key] is not None]
        return max(vals) if vals else None


def wall_stats(values: list[float]) -> dict:
    return {
        "n": len(values),
        "min_s": min(values),
        "median_s": statistics.median(values),
        "max_s": max(values),
        "mean_s": statistics.fmean(values),
        "stdev_s": statistics.stdev(values) if len(values) > 1 else 0.0,
        "values_s": values,
    }


def run() -> dict:
    tokenizer = load_tokenizer()
    prompts = build_prompts(tokenizer)
    sampler = StatsSampler(0.5)
    sampler.start()

    with httpx.Client(timeout=300.0) as client:
        warm = client.post(
            f"{DIRECT_BASE}/chat/completions",
            json={"model": MODEL_NAME,
                  "messages": [{"role": "user", "content": "Reply with one short sentence."}],
                  "max_tokens": 32, "temperature": 0, "stream": False},
        )
    print(f"warmup: {warm.status_code} (discarded)", flush=True)

    runs: list[dict] = []
    for c in CONCURRENCIES:
        for route_name, base in ROUTES:
            for rep in range(REPEATS):
                texts = [prompts[i % len(prompts)]["text"] for i in range(c)]
                batch = asyncio.run(run_batch(base, texts))
                batch.update({"c": c, "route": route_name, "repeat": rep})
                runs.append(batch)
                print(
                    f"c={c} {route_name} rep={rep:2d} wall={batch['wall_s']:.3f}s "
                    f"agg={batch['aggregate_tok_per_s']:.2f} tok/s "
                    f"eff={batch['effective_concurrency']:.2f} err={batch['errors']}",
                    flush=True,
                )

    # C: sequential c=3 baseline, direct only, 5 repeats
    seq_runs: list[dict] = []
    for rep in range(SEQUENTIAL_REPEATS):
        texts = [prompts[i]["text"] for i in range(3)]
        seq = asyncio.run(run_sequential(DIRECT_BASE, texts))
        seq.update({"c": 3, "route": "sequential-direct", "repeat": rep})
        seq_runs.append(seq)
        print(
            f"C sequential c=3 rep={rep} wall={seq['wall_s']:.3f}s "
            f"agg={seq['aggregate_tok_per_s']:.2f} tok/s err={seq['errors']}",
            flush=True,
        )

    sampler.stop()
    sampler.join(timeout=5)

    for r in runs + seq_runs:
        r["stats_max_total_active"] = sampler.max_between("total_active", r["t_start"], r["t_end"])
        r["stats_peak_total_active"] = sampler.max_between("peak_total_active", r["t_start"], r["t_end"])

    # ---- per-run wall-time cells ----------------------------------------
    cells: dict[str, list[float]] = {}
    for r in runs:
        cells.setdefault(f"c{r['c']}|{r['route']}", []).append(r["wall_s"])
    for r in seq_runs:
        cells.setdefault("c3|sequential-direct", []).append(r["wall_s"])

    table = []
    for key in sorted(cells):
        table.append({"cell": key, **wall_stats(cells[key])})

    mw = []
    for c in CONCURRENCIES:
        d = cells.get(f"c{c}|direct", [])
        p = cells.get(f"c{c}|proxy", [])
        if d and p:
            res = mann_whitney_u(d, p)
            res.update({
                "c": c,
                "direct_n": len(d),
                "proxy_n": len(p),
                "direct_median_s": statistics.median(d),
                "proxy_median_s": statistics.median(p),
                "direct_wall_s": d,
                "proxy_wall_s": p,
            })
            mw.append(res)

    lines = [f"{'cell':<26}{'n':>4}{'min_s':>9}{'median_s':>10}{'max_s':>9}{'mean_s':>9}",
             "-" * 67]
    for row in table:
        lines.append(
            f"{row['cell']:<26}{row['n']:>4}{row['min_s']:>9.3f}{row['median_s']:>10.3f}"
            f"{row['max_s']:>9.3f}{row['mean_s']:>9.3f}"
        )
    print("\nPER-RUN WALL TIME")
    print("\n".join(lines))

    print("\nMann-Whitney U on per-run wall time (direct vs proxy):")
    for res in mw:
        print(
            f"  c={res['c']}: n1={res['direct_n']} n2={res['proxy_n']} "
            f"med_direct={res['direct_median_s']:.3f}s med_proxy={res['proxy_median_s']:.3f}s "
            f"U={res['u']:.1f} p={res['p_value_two_sided']:.6f} ({res['method']})"
        )

    print(
        f"\nrequest-stats samples={len(sampler.samples)} "
        f"max_total_active_overall="
        f"{max((s['total_active'] for s in sampler.samples if s['total_active'] is not None), default=None)} "
        f"peak_total_active_reported="
        f"{max((s['peak_total_active'] for s in sampler.samples if s['peak_total_active'] is not None), default=None)}"
        + (f" sampler_error={sampler.error}" if sampler.error else "")
    )

    result = {
        "test": "B post-patch Test 3 repeat (per-run wall time)",
        "label": LABEL,
        "direct_base": DIRECT_BASE,
        "proxy_base": PROXY_BASE,
        "model": MODEL_NAME,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "target_prompt_tokens": TARGET_PROMPT_TOKENS,
        "prompt_sources": [p["source"] for p in prompts],
        "concurrencies": CONCURRENCIES,
        "repeats": REPEATS,
        "sequential_repeats": SEQUENTIAL_REPEATS,
        "order": "per c: direct x10 then proxy x10; C after B",
        "table": table,
        "mann_whitney_wall_time": mw,
        "c_sequential_wall_s": [r["wall_s"] for r in seq_runs],
        "c_sequential_runs": seq_runs,
        "stats_samples": sampler.samples,
        "stats_sampler_error": sampler.error,
        "runs": runs,
        "errors_total": sum(r["errors"] for r in runs + seq_runs),
    }
    path = save("b_fanout_walltime_postpatch.json", result)
    print(f"saved -> {path}")
    path2 = save("c_sequential_baseline_postpatch.json", {
        "test": "C c=3 sequential baseline, direct only",
        "repeats": SEQUENTIAL_REPEATS,
        "wall_s": [r["wall_s"] for r in seq_runs],
        "runs": seq_runs,
    })
    print(f"saved -> {path2}")
    return result


if __name__ == "__main__":
    run()
