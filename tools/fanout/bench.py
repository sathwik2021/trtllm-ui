"""Self-baseline bench: N runs at --max-concurrency 1 vs N at the default,
same files, alternating arms, compared with an exact one-sided Mann-Whitney U.

Both arms are launched the same way (fresh interpreter, same CLI), so
interpreter startup and imports cancel out. The in-process wall_s parsed from
the CLI's own meta line is the cleaner figure and is reported next to the
subprocess wall time.

Failure rule: a run with any error marks that run failed and the bench
continues (MAX_FAILURES of them abort it); an engine death aborts immediately;
fewer than MIN_COMPLETED_PER_ARM completed runs in either arm makes the result
inconclusive. Nothing is ever retried or restarted.

A 1 s heartbeat (GET /v1/models) runs for the whole bench: a host freeze shows
up as a gap in the heartbeat itself, which separates "host stalled" from
"engine slow".
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

from . import core

REPO = Path(__file__).resolve().parents[2]
DEFAULT_JSON = REPO / "tests" / "results" / "bench_fanout.json"

_HEADER_RE = re.compile(r"^=== (.+?) \[(.+?), ([0-9.]+)s(?:, ctok=(\d+))?\] ===$")

CRITERION = (
    "agg_tok_s: median ratio (cN/c1) >= 1.5 AND one-sided exact p <= 0.05 "
    "(direction fixed in advance: cN throughput >= c1)"
)
# A transient connection failure marks that run failed and the bench carries
# on; too many of them and the data is not worth producing.
MAX_FAILURES = 3
# Pre-declared: fewer than this many completed runs in either arm -> the
# result is reported as inconclusive rather than PASS or FAIL.
MIN_COMPLETED_PER_ARM = 8


def classify_failure(record: dict) -> str | None:
    """engine_dead stops the bench; anything else is a transient failure."""
    if record.get("engine_dead"):
        return "engine_dead"
    if "engine dead" in (record.get("stderr") or "").lower():
        return "engine_dead"
    if (record.get("returncode") != 0
            or record.get("n_err") is None
            or (record.get("n_err") or 0) > 0):
        return "transient"
    return None


def _failures_by_arm(failures: list[dict]) -> dict:
    return {
        "c1": sum(1 for f in failures if f.get("arm") == "c1"),
        "cN": sum(1 for f in failures if f.get("arm") == "cN"),
        "warmup": sum(1 for f in failures if f.get("phase") == "warmup"),
        "total": len(failures),
    }


HEARTBEAT_INTERVAL_S = 1.0


def heartbeat_url(args: argparse.Namespace) -> str:
    if args.base_url:
        base = args.base_url
    elif args.via_proxy:
        base = "http://127.0.0.1:8420/proxy/%s/v1" % args.via_proxy
    else:
        base = "http://127.0.0.1:%d/v1" % args.port
    return base.rstrip("/") + "/models"


def summarize_heartbeat(samples: list[dict],
                        interval: float = HEARTBEAT_INTERVAL_S) -> dict:
    """Gap analysis: a frozen host leaves a hole in the sample series itself,
    whereas a slow engine still answers the ticker every interval."""
    timestamps = [s["t"] for s in samples]
    gaps = [round(b - a, 3) for a, b in zip(timestamps, timestamps[1:])]
    errors = [s for s in samples if s.get("err")]
    return {
        "interval_s": interval,
        "n_samples": len(samples),
        "max_gap_s": max(gaps) if gaps else None,
        "gaps_over_3x_interval": sum(1 for g in gaps if g > 3 * interval),
        "errors": len(errors),
        "error_samples": errors[:10],
        "samples": samples,
    }


# The two Windows System-log sources seen around the one recorded connection
# drop: a Realtek NIC driver error storm and corrected WHEA PCIe errors. They
# are chronic on this host, so the bench only *records* them - correlation is
# judged later from the JSON, never acted on live.
STORM_PROVIDERS = ("rt68cx21", "Microsoft-Windows-WHEA-Logger")


def collect_system_events(start_epoch: float, end_epoch: float,
                          timeout: float = 40.0) -> dict:
    """Windows System-log events in [start, end): storm providers in full
    (timestamps), every other error-level provider as counts only."""
    script = (
        "$s=[DateTimeOffset]::FromUnixTimeMilliseconds(%d);"
        "$e=[DateTimeOffset]::FromUnixTimeMilliseconds(%d);"
        "$ev=@(Get-WinEvent -FilterHashtable @{LogName='System'; "
        "StartTime=$s.LocalDateTime; EndTime=$e.LocalDateTime} "
        "-ErrorAction SilentlyContinue);"
        "$storm=@($ev | Where-Object { $_.ProviderName -eq '%s' -or "
        "$_.ProviderName -eq '%s' } | ForEach-Object { "
        "@{t=[DateTimeOffset]$_.TimeCreated.ToUnixTimeMilliseconds(); "
        "p=$_.ProviderName} });"
        "$other=@($ev | Where-Object { $_.LevelDisplayName -eq 'Error' -and "
        "$_.ProviderName -ne '%s' -and $_.ProviderName -ne '%s' } | "
        "Group-Object ProviderName | ForEach-Object { "
        "@{p=$_.Name; n=$_.Count} });"
        "ConvertTo-Json -InputObject @{storm=$storm; other=$other} "
        "-Compress -Depth 5"
    ) % (int(start_epoch * 1000), int(end_epoch * 1000),
         STORM_PROVIDERS[0], STORM_PROVIDERS[1],
         STORM_PROVIDERS[0], STORM_PROVIDERS[1])
    empty = {"storm": [], "other": [], "error": ""}
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True, text=True, timeout=timeout,
        )
    except Exception as exc:
        return {**empty, "error": "%s: %s" % (type(exc).__name__, exc)}
    if proc.returncode != 0:
        return {**empty, "error": (proc.stderr or "").strip()[-300:]}
    raw = (proc.stdout or "").strip()
    if not raw:
        return {**empty, "error": "no output"}
    try:
        data = json.loads(raw)
    except ValueError as exc:
        return {**empty, "error": "bad json: %s" % exc}
    storm = data.get("storm") or []
    if isinstance(storm, dict):      # ConvertTo-Json unwraps a single item
        storm = [storm]
    other = data.get("other") or []
    if isinstance(other, dict):
        other = [other]
    return {"storm": storm, "other": other, "error": ""}


def storm_counts_in_window(events: list[dict], start_epoch: float,
                           end_epoch: float) -> dict:
    """Storm-provider event counts inside [start, end) - per run window."""
    lo, hi = start_epoch * 1000, end_epoch * 1000
    counts: dict[str, int] = {}
    for event in events:
        when = event.get("t")
        if not isinstance(when, (int, float)) or not (lo <= when < hi):
            continue
        provider = event.get("p") or "?"
        counts[provider] = counts.get(provider, 0) + 1
    counts["total"] = sum(v for k, v in counts.items() if k != "total")
    return counts


class Heartbeat:
    """Background 1 s GET /v1/models ticker for the duration of the bench."""

    def __init__(self, url: str, interval: float = HEARTBEAT_INTERVAL_S,
                 timeout: float = 5.0) -> None:
        self.url = url
        self.interval = interval
        self.timeout = timeout
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # no proxy env interference: this is a loopback health check
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}))

    def _tick(self) -> None:
        started = time.time()
        sample = {"t": round(started, 3), "latency_ms": None,
                  "status": None, "err": ""}
        try:
            request = urllib.request.Request(
                self.url, headers={"Connection": "close"})
            with self._opener.open(request, timeout=self.timeout) as response:
                response.read(64)
                sample["status"] = getattr(response, "status", 200)
            sample["latency_ms"] = round((time.time() - started) * 1000, 1)
        except Exception as exc:
            sample["err"] = "%s: %s" % (type(exc).__name__, exc)
        self.samples.append(sample)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._tick()
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="bench-heartbeat")
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.timeout + 1.0)
        return summarize_heartbeat(self.samples, self.interval)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.fanout.bench",
        description="Compare --max-concurrency 1 against the default, 5 vs 5.",
    )
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--instruction", "-i", required=True)
    parser.add_argument("--root", default=str(REPO))
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--via-proxy", default=None, metavar="ID")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default=None)
    parser.add_argument("--runs-per-arm", type=int, default=5)
    parser.add_argument("--default-max-concurrency", type=int, default=8)
    parser.add_argument(
        "--nonce",
        action="store_true",
        help="cache-bust: prepend a unique 'Run ID: <uuid>' line to every "
             "prompt so no request shares a prefix with another",
    )
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument(
        "--max-inflight-tokens", type=int, default=40000,
        help="admission-control budget for the measured runs. Default is open "
             "(40000) so the bench measures the engine's parallelism, not the "
             "gate; production default is %d (untested above ~10k)."
             % core.DEFAULT_MAX_INFLIGHT_TOKENS,
    )
    parser.add_argument(
        "--long-generation-s", type=float, default=6.0,
        help="stratification cut: runs whose slowest file is at or above this "
             "latency are the 'long generation' stratum",
    )
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    return parser


def cli_command(args: argparse.Namespace, arm: int, nonce: str | None) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "tools.fanout",
        *args.paths,
        "--instruction",
        args.instruction,
        "--root",
        args.root,
        "--max-concurrency",
        str(arm),
        "--max-tokens",
        str(args.max_tokens),
        "--max-inflight-tokens",
        str(args.max_inflight_tokens),
    ]
    if nonce:
        command += ["--nonce", nonce]
    if args.base_url:
        command += ["--base-url", args.base_url]
    if args.via_proxy:
        command += ["--via-proxy", args.via_proxy]
    else:
        command += ["--port", str(args.port)]
    if args.model:
        command += ["--model", args.model]
    return command


def parse_output(stdout: str) -> tuple[dict | None, list[dict]]:
    meta = None
    per_file = []
    for line in stdout.splitlines():
        if line.startswith("meta: "):
            meta = json.loads(line[len("meta: "):])
        match = _HEADER_RE.match(line)
        if match:
            per_file.append(
                {"path": match.group(1), "status": match.group(2),
                 "latency_s": float(match.group(3)),
                 "completion_tokens": (
                     int(match.group(4)) if match.group(4) else None)}
            )
    return meta, per_file


def run_one(args: argparse.Namespace, arm: int, nonce: str | None = None) -> dict:
    command = cli_command(args, arm, nonce)
    started = time.perf_counter()
    started_at = time.time()
    proc = subprocess.run(
        command, cwd=str(REPO), capture_output=True, text=True, timeout=600
    )
    subprocess_wall = time.perf_counter() - started
    meta, per_file = parse_output(proc.stdout)
    latencies = [f["latency_s"] for f in per_file]
    return {
        "arm": arm,
        "nonce": nonce,
        "returncode": proc.returncode,
        "t_start": round(started_at, 3),
        "t_end": round(time.time(), 3),
        "subprocess_wall_s": round(subprocess_wall, 3),
        "meta": meta,
        "per_file": per_file,
        "in_process_wall_s": (meta or {}).get("wall_s"),
        "sum_latency_s": (meta or {}).get("sum_latency_s"),
        "max_latency_s": max(latencies) if latencies else None,
        "ideal_speedup": (
            round(sum(latencies) / max(latencies), 3) if latencies else None
        ),
        "n_err": (meta or {}).get("n_err"),
        "suspected_stall": (meta or {}).get("suspected_stall"),
        "agg_tok_s": (meta or {}).get("agg_tok_s"),
        "total_completion_tokens": (meta or {}).get("total_completion_tokens"),
        "any_length": any("cut off" in f["status"] for f in per_file),
        "engine_dead": (meta or {}).get("engine_dead"),
        "inflight_token_peak": (meta or {}).get("inflight_token_peak"),
        "token_admission_waits": (meta or {}).get("token_admission_waits"),
        "stderr": proc.stderr[-2000:],
        # the CLI prints ERROR lines on stdout - that is the abort diagnosis
        "stdout_tail": proc.stdout[-4000:],
    }


def ranks(values: list[float]) -> list[float]:
    """Average ranks, ties included."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        average = (position + 1 + end) / 2.0
        for k in range(position, end):
            result[order[k]] = average
        position = end
    return result


def mann_whitney_exact(x: list[float], y: list[float]) -> tuple[float, float]:
    """Exact one-sided Mann-Whitney U.

    H1: x is stochastically larger (slower) than y - fixed in advance, since
    "fan-out is faster" was the design hypothesis. Returns (U, p) where U
    counts the pairs (i, j) with x_i > y_j and p = P(U' >= U | H0).
    """
    pool = list(x) + list(y)
    rank = ranks(pool)
    n1 = len(x)
    observed = sum(rank[i] for i in range(n1))
    extreme = 0
    total = 0
    for combo in itertools.combinations(range(len(pool)), n1):
        total += 1
        if sum(rank[i] for i in combo) >= observed:
            extreme += 1
    u = float(sum(1 for a in x for b in y if a > b))
    return u, extreme / total


def save(path: str, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    runs: list[dict] = []
    payload: dict = {
        "params": {
            "paths": args.paths,
            "instruction": args.instruction,
            "root": args.root,
            "runs_per_arm": args.runs_per_arm,
            "default_max_concurrency": args.default_max_concurrency,
            "max_tokens": args.max_tokens,
            "max_inflight_tokens": args.max_inflight_tokens,
            "nonce": bool(args.nonce),
            "long_generation_s": args.long_generation_s,
            "sys_executable": sys.executable,
            "test": "one-sided exact Mann-Whitney U; "
                    "'fan-out is faster' fixed in advance by design",
            "primary_statistic": "agg_tok_s (total completion tokens / wall)",
            "criterion": CRITERION,
            "transient_failure_policy": (
                "a run with any error marks that run failed and the bench "
                "continues; %d failures abort the bench; engine death aborts "
                "immediately" % MAX_FAILURES
            ),
            "min_completed_per_arm": MIN_COMPLETED_PER_ARM,
            "retries_per_request": 2,
        },
        "warmup": None,
        "runs": [],
        "failed_runs": [],
        "stats": {},
        "aborted": None,
        "heartbeat": None,
    }

    heartbeat = Heartbeat(heartbeat_url(args))
    heartbeat.start()
    bench_started_at = time.time()

    def finish(code: int) -> int:
        payload["heartbeat"] = heartbeat.stop()
        # correlation data only: storm-event counts against each run window
        events = collect_system_events(bench_started_at, time.time())
        events["per_run"] = [
            {
                "run_index": record.get("run_index"),
                "t_start": record.get("t_start"),
                "t_end": record.get("t_end"),
                "counts": storm_counts_in_window(
                    events.get("storm") or [],
                    record.get("t_start") or 0.0,
                    record.get("t_end") or 0.0,
                ),
            }
            for record in runs
        ]
        events["counts_total"] = storm_counts_in_window(
            events.get("storm") or [], bench_started_at, time.time())
        payload["system_events"] = events
        save(args.json_out, payload)
        hb = payload["heartbeat"]
        freeze = (hb["max_gap_s"] or 0.0) > 3 * hb["interval_s"]
        print("[bench] heartbeat: %d samples, max gap %ss, errors=%d%s"
              % (hb["n_samples"], hb["max_gap_s"], hb["errors"],
                 "  <-- HOST FREEZE?" if freeze else ""))
        totals = events.get("counts_total") or {}
        print("[bench] system events in window: %s%s"
              % ({k: v for k, v in totals.items() if k != "total"} or "none",
                 " (see system_events in json)" if events.get("storm") else ""))
        if events.get("error"):
            print("[bench] system event collection failed: %s" % events["error"])
        return code

    print("[bench] instruction: %s" % args.instruction)
    failures: list[dict] = []
    print("[bench] max_tokens=%d  nonce=%s  transient failures allowed=%d"
          % (args.max_tokens,
             "ON (unique 'Run ID: <uuid>' line per prompt)" if args.nonce else "OFF",
             MAX_FAILURES))
    print("[bench] warmup run (discarded)...")
    warmup = run_one(args, args.default_max_concurrency,
                     uuid.uuid4().hex if args.nonce else None)
    payload["warmup"] = warmup
    warmup_failure = classify_failure(warmup)

    if warmup_failure == "engine_dead":
        payload["aborted"] = {
            "phase": "warmup", "reason": "engine_dead",
            "arm": args.default_max_concurrency, "run_index": 0,
            "returncode": warmup["returncode"],
        }
        save(args.json_out, payload)
        print("[bench] ABORTED: ENGINE DEAD at warmup - restart the container")
        print(warmup["stdout_tail"][-800:] or warmup["stderr"][-800:])
        return finish(1)
    if warmup_failure:
        failures.append({
            "phase": "warmup", "arm": "cN", "concurrency": args.default_max_concurrency,
            "run_index": 0, "returncode": warmup["returncode"],
            "n_err": warmup["n_err"],
        })
        payload["failed_runs"] = failures
        save(args.json_out, payload)
        print("[bench] warmup FAILED (transient) - continuing, failure %d/%d"
              % (len(failures), MAX_FAILURES))
        print((warmup["stdout_tail"][-400:] or warmup["stderr"][-400:]).strip())

    total_runs = args.runs_per_arm * 2
    for index in range(total_runs):
        arm = 1 if index % 2 == 0 else args.default_max_concurrency
        arm_label = "c1" if arm == 1 else "cN"
        nonce = uuid.uuid4().hex if args.nonce else None
        print("[bench] run %d/%d arm=%s concurrency=%d nonce=%s"
              % (index + 1, total_runs, arm_label, arm, nonce or "-"))
        record = run_one(args, arm, nonce)
        kind = classify_failure(record)

        if kind == "engine_dead":
            payload["aborted"] = {
                "phase": "runs", "reason": "engine_dead",
                "arm": arm_label, "concurrency": arm, "run_index": index + 1,
                "returncode": record["returncode"], "n_err": record["n_err"],
            }
            payload["runs"] = runs
            save(args.json_out, payload)
            print("[bench] ABORTED: ENGINE DEAD arm=%s run_index=%d"
                  % (arm_label, index + 1))
            print(record["stdout_tail"][-800:] or record["stderr"][-800:])
            return finish(1)

        if kind == "transient":
            failures.append({
                "phase": "runs", "arm": arm_label, "concurrency": arm,
                "run_index": index + 1, "returncode": record["returncode"],
                "n_err": record["n_err"],
                "stdout_tail": record["stdout_tail"][-600:],
                "stderr": record["stderr"][-300:],
            })
            payload["failed_runs"] = failures
            payload["runs"] = runs
            save(args.json_out, payload)
            print("[bench] run %d FAILED (transient): returncode=%s n_err=%s "
                  "failures=%d/%d - continuing"
                  % (index + 1, record["returncode"], record["n_err"],
                     len(failures), MAX_FAILURES))
            if len(failures) >= MAX_FAILURES:
                payload["aborted"] = {
                    "phase": "runs", "reason": "too_many_transient_failures",
                    "failures": len(failures),
                    "failures_by_arm": _failures_by_arm(failures),
                    "last_run_index": index + 1,
                }
                save(args.json_out, payload)
                print("[bench] ABORTED: %d transient failures (cap %d)"
                      % (len(failures), MAX_FAILURES))
                print(record["stdout_tail"][-600:] or record["stderr"][-600:])
                return finish(1)
            continue

        runs.append(record)
        record["run_index"] = index + 1
        payload["runs"] = runs
        save(args.json_out, payload)

    completed_by_arm = {
        "c1": sum(1 for r in runs if r["arm"] == 1),
        "cN": sum(1 for r in runs if r["arm"] != 1),
    }
    failure_by_arm = _failures_by_arm(failures)
    # pre-declared: fewer than MIN_COMPLETED_PER_ARM in either arm -> inconclusive
    inconclusive = (completed_by_arm["c1"] < MIN_COMPLETED_PER_ARM
                    or completed_by_arm["cN"] < MIN_COMPLETED_PER_ARM)

    c1 = [r["subprocess_wall_s"] for r in runs if r["arm"] == 1]
    cn = [r["subprocess_wall_s"] for r in runs if r["arm"] != 1]
    c1_in = [r["in_process_wall_s"] for r in runs if r["arm"] == 1]
    cn_in = [r["in_process_wall_s"] for r in runs if r["arm"] != 1]

    if not c1 or not cn:
        payload["stats"] = {
            "primary": "agg_tok_s",
            "criterion": CRITERION,
            "pass": False,
            "verdict": "inconclusive",
            "inconclusive": True,
            "reason": "no completed runs in at least one arm",
            "completed": completed_by_arm,
            "failures": failure_by_arm,
            "min_completed_per_arm": MIN_COMPLETED_PER_ARM,
        }
        save(args.json_out, payload)
        print("[bench] INCONCLUSIVE: completed=%s failures=%s"
              % (completed_by_arm, failure_by_arm))
        return finish(1)

    u, p = mann_whitney_exact(c1, cn)
    median_c1 = statistics.median(c1)
    median_cn = statistics.median(cn)
    ratio = median_c1 / median_cn if median_cn else float("inf")
    u_in, p_in = mann_whitney_exact(c1_in, cn_in)
    median_c1_in = statistics.median(c1_in)
    median_cn_in = statistics.median(cn_in)
    ratio_in = median_c1_in / median_cn_in if median_cn_in else float("inf")

    # primary v3 statistic: aggregate completion tokens per second of wall time
    agg1 = [r["agg_tok_s"] for r in runs if r["arm"] == 1 and r["agg_tok_s"]]
    aggN = [r["agg_tok_s"] for r in runs if r["arm"] != 1 and r["agg_tok_s"]]
    median_agg1 = statistics.median(agg1) if agg1 else 0.0
    median_aggN = statistics.median(aggN) if aggN else 0.0
    ratio_agg = median_aggN / median_agg1 if median_agg1 else float("inf")
    if agg1 and aggN:
        # H1 fixed in advance: cN throughput is larger than c1 throughput
        u_agg, p_agg = mann_whitney_exact(aggN, agg1)
    else:
        u_agg, p_agg = float("nan"), float("nan")

    stratum_long = [
        r for r in runs if (r["max_latency_s"] or 0.0) >= args.long_generation_s
    ]
    stratum_short = [
        r for r in runs if (r["max_latency_s"] or 0.0) < args.long_generation_s
    ]

    def stratum_view(group: list[dict]) -> dict:
        view = {}
        for label, arm in (("c1", 1), ("cN", 0)):
            subset = [
                r for r in group
                if (r["arm"] == 1 if arm else r["arm"] != 1) and r["agg_tok_s"]
            ]
            view[label] = {
                "n": len(subset),
                "median_agg_tok_s": (
                    round(statistics.median([r["agg_tok_s"] for r in subset]), 4)
                    if subset else None
                ),
                "n_any_length": sum(1 for r in subset if r["any_length"]),
            }
        view["ratio"] = (
            round(view["cN"]["median_agg_tok_s"]
                  / view["c1"]["median_agg_tok_s"], 4)
            if view["c1"]["median_agg_tok_s"] else None
        )
        return view

    payload["stats"] = {
        "primary": "agg_tok_s",
        "criterion": CRITERION,
        "pass": bool(ratio_agg >= 1.5 and p_agg <= 0.05 and not inconclusive),
        "verdict": (
            "inconclusive" if inconclusive
            else ("PASS" if ratio_agg >= 1.5 and p_agg <= 0.05 else "FAIL")
        ),
        "inconclusive": inconclusive,
        "completed": completed_by_arm,
        "failures": failure_by_arm,
        "min_completed_per_arm": MIN_COMPLETED_PER_ARM,
        "agg_tok_s": {
            "median_c1": round(median_agg1, 4),
            "median_default": round(median_aggN, 4),
            "ratio": round(ratio_agg, 4),
            "U": u_agg,
            "p": p_agg,
        },
        "any_length_runs": {
            "c1": sum(1 for r in runs if r["arm"] == 1 and r["any_length"]),
            "cN": sum(1 for r in runs if r["arm"] != 1 and r["any_length"]),
        },
        "strata": {
            "long_generation": stratum_view(stratum_long),
            "short_generation": stratum_view(stratum_short),
            "cut_s": args.long_generation_s,
        },
        "median_c1_subprocess_s": median_c1,
        "median_default_subprocess_s": median_cn,
        "ratio_subprocess": ratio,
        "U_subprocess": u,
        "p_subprocess": p,
        "median_c1_in_process_s": median_c1_in,
        "median_default_in_process_s": median_cn_in,
        "ratio_in_process": ratio_in,
        "U_in_process": u_in,
        "p_in_process": p_in,
        "pass_wall_v2": bool(ratio >= 1.5 and p <= 0.05),
        "criterion_wall_v2": "median ratio >= 1.5 AND one-sided exact p <= 0.05",
    }
    save(args.json_out, payload)

    print()
    print("%-6s %-4s %-14s %-11s %-8s %-6s %-9s %s"
          % ("arm", "run", "subprocess_s", "agg_tok_s", "ctok", "len?", "max_lat",
             "stall"))
    for index, record in enumerate(runs, start=1):
        print("%-6s %-4d %-14.3f %-11s %-8s %-6s %-9s %s"
              % ("c1" if record["arm"] == 1 else "cN",
                 record.get("run_index", index),
                 record["subprocess_wall_s"],
                 record["agg_tok_s"],
                 record["total_completion_tokens"],
                 "YES" if record["any_length"] else "no",
                 record["max_latency_s"],
                 record["suspected_stall"]))
    print()
    print("instruction: %s" % args.instruction)
    print("max_tokens: %d   nonce: %s   per_file_token_cap: 4000 (default)"
          % (args.max_tokens, "ON" if args.nonce else "OFF"))
    print("completed: c1=%d cN=%d   transient failures: c1=%d cN=%d warmup=%d "
          "(cap %d)"
          % (completed_by_arm["c1"], completed_by_arm["cN"],
             failure_by_arm["c1"], failure_by_arm["cN"], failure_by_arm["warmup"],
             MAX_FAILURES))
    if failure_by_arm["cN"] > failure_by_arm["c1"]:
        print("PRIMARY FINDING: more transient failures at cN than c1 "
              "(%d vs %d) - concurrency is implicated in the connection drops "
              "and this outranks the speed ratio"
              % (failure_by_arm["cN"], failure_by_arm["c1"]))
    print("PRIMARY agg_tok_s: median c1=%.3f default=%.3f  ratio=%.3fx  U=%.1f  p=%.6f"
          % (median_agg1, median_aggN, ratio_agg, u_agg, p_agg))
    print("wall subprocess: median c1=%.3fs default=%.3fs  ratio=%.3fx  U=%.1f  p=%.6f"
          % (median_c1, median_cn, ratio, u, p))
    print("wall in-process: median c1=%.3fs default=%.3fs  ratio=%.3fx  U=%.1f  p=%.6f"
          % (median_c1_in, median_cn_in, ratio_in, u_in, p_in))
    print("finish_reason=length runs: c1=%d  cN=%d"
          % (payload["stats"]["any_length_runs"]["c1"],
             payload["stats"]["any_length_runs"]["cN"]))
    for label in ("long_generation", "short_generation"):
        view = payload["stats"]["strata"][label]
        print("stratum %-18s c1 n=%d agg=%s | cN n=%d agg=%s | ratio=%s"
              % (label + ":", view["c1"]["n"], view["c1"]["median_agg_tok_s"],
                 view["cN"]["n"], view["cN"]["median_agg_tok_s"], view["ratio"]))
    print("criterion: %s" % CRITERION)
    print("min completed per arm: %d  -> %s" % (
        MIN_COMPLETED_PER_ARM,
        "inconclusive" if inconclusive else "criterion evaluated"))
    print("verdict: %s" % payload["stats"]["verdict"])
    print("json: %s" % args.json_out)
    # exit 1 when the bench could not answer its own question
    return finish(1 if payload["stats"].get("inconclusive") else 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
