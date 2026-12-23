"""A/B for connection drops: keep-alive on vs off, 20 requests each at c=1 and c=4.

retries=0 so every drop is counted instead of being hidden by the retry.

Conditions (declared before running):
  config  concurrency  requests   what it answers
  on      1            20         baseline sequential drop rate
  on      4            20         does concurrency raise the rate
  off     1            20         does removing socket reuse remove the drops
  off     4            20         same, concurrent

A drop = a result whose error mentions RemoteProtocolError (or ConnectError).

Validity rules (added after review):
  * Engine liveness is probed before the run, after EVERY condition, and at the end.
    If the engine stops answering, the run stops immediately and that condition
    is marked invalid: a dead engine makes every later request fail with
    ConnectError, which would otherwise be counted as keep-alive "drops".
  * Condition order is counterbalanced (on, off, off, on) so a drift or a
    degrading server does not land entirely on one arm; each label's counts are
    summed over its passes. Use --order fixed for the old on-then-off order.
  * Each condition uses a unique first line, so no condition can reuse another's
    cached prompt prefix.
  * The token-admission gate stays at its default unless --no-token-gate is passed.
  * Exit code is non-zero if the engine failed any liveness probe.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "tests" / "results" / "drop_probe.json"
MODEL = "Qwen2.5-1.5B-Instruct"
SKIP_DIRS = {".venv", ".git", "node_modules", ".pytest_cache", "__pycache__",
             ".cursor", ".opencode"}


def collect_files(root: Path, count: int) -> list[str]:
    found = []
    for path in sorted(root.rglob("*")):
        if path.suffix not in (".py", ".md"):
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        found.append(str(rel))
        if len(found) >= count:
            break
    return found


async def probe_engine(base_url: str) -> dict:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
        "temperature": 0,
    }
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                base_url.rstrip("/") + "/chat/completions", json=payload
            )
        return {"status": response.status_code}
    except Exception as exc:
        return {"status": 0, "error": "%s: %s" % (type(exc).__name__, exc)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="drop-probe")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--root", default=str(REPO))
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--order", choices=["abba", "fixed"], default="abba",
                        help="abba = on,off,off,on passes (counterbalanced); fixed = on then off (old behaviour)")
    parser.add_argument("--no-token-gate", action="store_true",
                        help="disable the in-flight token admission gate (UNSAFE on a small GPU)")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--json-out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    if not (1 <= args.requests <= 200):
        parser.error("--requests must be between 1 and 200")
    if any(c < 1 or c > 16 for c in args.concurrency):
        parser.error("--concurrency values must be between 1 and 16")

    from tools.fanout import core

    root = Path(args.root).resolve()
    paths = collect_files(root, args.requests)
    if len(paths) < args.requests:
        print("[probe] only found %d files, wanted %d" % (len(paths), args.requests))
        return 2

    payload = {
        "params": {
            "requests": args.requests,
            "concurrency": args.concurrency,
            "max_tokens": args.max_tokens,
            "retries": 0,
            "files": paths,
            "base_url": args.base_url,
        },
        "pre_probe": None,
        "conditions": [],
        "post_probe": None,
    }

    payload["pre_probe"] = asyncio.run(probe_engine(args.base_url))
    print("[probe] pre: %s" % payload["pre_probe"])
    if payload["pre_probe"]["status"] != 200:
        print("[probe] engine not ready - aborting")
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 1

    passes = [True, False, False, True] if args.order == "abba" else [True, False]
    payload["params"]["order"] = args.order
    payload["params"]["token_gate"] = not args.no_token_gate
    engine_died = False
    for pass_no, keepalive in enumerate(passes):
        if engine_died:
            break
        for concurrency in args.concurrency:
            label = "keepalive=%s c=%d" % ("on" if keepalive else "off", concurrency)
            started = time.perf_counter()
            bundle = asyncio.run(
                core.fan_out(
                    paths,
                    "Summarise this file in one sentence.",
                    root=root,
                    base_url=args.base_url,
                    model=MODEL,
                    max_tokens=args.max_tokens,
                    max_concurrency=concurrency,
                    max_inflight_tokens=(1000000 if args.no_token_gate else core.DEFAULT_MAX_INFLIGHT_TOKENS),
                    prompt_prefix="Run ID: %s" % uuid.uuid4().hex[:12],
                    no_keepalive=not keepalive,
                    retries=0,
                    # probe asks for 20 files; default max_paths is 16
                    max_paths=len(paths) + 1,
                    runs_log=root / "tests" / "results" / "_drop_probe_runs.jsonl",
                )
            )
            wall = time.perf_counter() - started
            if bundle["meta"].get("rejected"):
                print("[probe] REJECTED: %s" % bundle["meta"]["error"])
                Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.json_out).write_text(
                    json.dumps(payload, indent=2), encoding="utf-8")
                return 2
            errors = [
                {"path": r["path"], "error": r["error"]}
                for r in bundle["results"] if r["status"] == "error"
            ]
            drops = [e for e in errors
                     if "RemoteProtocolError" in e["error"]
                     or "ConnectError" in e["error"]]
            liveness = asyncio.run(probe_engine(args.base_url))
            died = liveness["status"] != 200
            entry = {
                "label": label,
                "pass": pass_no,
                "engine_alive_after": not died,
                "valid": not died,
                "keepalive": keepalive,
                "concurrency": concurrency,
                "n": len(bundle["results"]),
                "n_ok": bundle["meta"]["n_ok"],
                "n_error": bundle["meta"]["n_err"],
                "n_drops": len(drops),
                "wall_s": round(wall, 3),
                "drop_details": drops,
                "all_errors": errors,
            }
            payload["conditions"].append(entry)
            print("[probe] %-22s pass=%d ok=%d err=%d drops=%d wall=%.1fs%s"
                  % (label, pass_no, entry["n_ok"], entry["n_error"], entry["n_drops"], wall,
                     "  ** ENGINE DEAD AFTER THIS CONDITION: result INVALID, stopping **" if died else ""))
            for drop in drops:
                print("        drop: %s -> %s" % (drop["path"], drop["error"][:90]))
            if died:
                engine_died = True
                break

    # aggregate valid conditions per label (summed over passes); invalid ones are excluded
    agg: dict[str, dict] = {}
    for c in payload["conditions"]:
        if not c["valid"]:
            continue
        a = agg.setdefault(c["label"], {"n": 0, "n_drops": 0, "passes": 0})
        a["n"] += c["n"]; a["n_drops"] += c["n_drops"]; a["passes"] += 1
    for a in agg.values():
        a["drop_rate"] = round(a["n_drops"] / a["n"], 4) if a["n"] else None
    payload["aggregate_valid_only"] = agg
    payload["engine_died"] = engine_died
    for label, a in agg.items():
        print("[probe] TOTAL %-22s drops=%d/%d (%.1f%%) over %d pass(es)"
              % (label, a["n_drops"], a["n"], 100 * (a["drop_rate"] or 0), a["passes"]))

    payload["post_probe"] = asyncio.run(probe_engine(args.base_url))
    print("[probe] post: %s" % payload["post_probe"])
    post_ok = payload["post_probe"]["status"] == 200

    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("[probe] json: %s" % args.json_out)
    return 0 if (post_ok and not engine_died) else 3


if __name__ == "__main__":
    sys.exit(main())
