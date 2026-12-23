"""Ladder repro for the 18:00:58 engine death.

Rung = 8 concurrent prompts of N tokens each. After every rung, a real
completion probe (max_tokens=1) must return 200; the ladder stops at the first
run that does not.

Pre-registered rungs (8 concurrent):
  500, 900, 1000, 1500, 2000 tokens each  ->  4000, 7200, 8000, 12000, 16000 total
  + rung 6 (declared before running): 3244 each -> ~26000 total, the as-run
    condition of the 8-file warmup that actually killed the engine.

Nothing here restarts anything. If the probe fails, the ladder stops and the
caller decides.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "tests" / "results" / "ladder_repro.json"
CONTAINER = "trtllm-ui-qwen2-5-1-5b-instruct"
MODEL = "Qwen2.5-1.5B-Instruct"

DEFAULT_RUNGS = [500, 900, 1000, 1500, 2000, 3244]


def build_prompt(tokenizer, tokens: int, index: int) -> tuple[str, int]:
    """Build text that tokenizes to (close to) exactly `tokens` tokens.

    Each concurrent request gets a DISTINCT leading section: with the engine's
    cache_reuse=True / block_reuse_policy='all_reusable', eight identical
    prompts would let requests 2..8 reuse request 1's KV blocks and measure
    almost nothing. The real incident had eight different files.
    """
    word = "the"
    # The unique tag is at the START and includes the rung size: prefix caching
    # matches from the first token, so a rung must not share any leading text
    # with another rung (or a larger rung would reuse the smaller rung's KV
    # blocks and understate the real prefill cost).
    base = (
        "Rung %d tokens, document %d. Subject line number %d. "
        "Corpus identifier %d-%d.\n" % (tokens, index, index, tokens, index)
    )
    filler = (word + " ") * (tokens + 8)
    text = base + filler
    count = len(tokenizer.encode(text, add_special_tokens=True))
    # trim or extend by whole words until we land on the target
    while count > tokens + 1:
        text = text[:-5]
        count = len(tokenizer.encode(text, add_special_tokens=True))
    while count < tokens:
        text += "x "
        count = len(tokenizer.encode(text, add_special_tokens=True))
    return text, len(tokenizer.encode(text, add_special_tokens=True))


def docker_log_tail(lines: int = 25) -> str:
    try:
        proc = subprocess.run(
            ["docker", "logs", "--tail", str(lines), CONTAINER],
            capture_output=True, text=True, timeout=60,
        )
        return (proc.stdout or "") + (proc.stderr or "")
    except Exception as exc:  # log capture must never break the ladder
        return "log capture failed: %s" % exc


async def send_rung(client, base_url, prompts, max_tokens) -> list[dict]:
    payload_template = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens}
    requests = []
    for prompt in prompts:
        payload = dict(payload_template)
        payload["messages"] = [{"role": "user", "content": prompt}]
        requests.append(client.post(base_url, json=payload))

    started = time.perf_counter()
    results = await asyncio.gather(*requests, return_exceptions=True)
    wall = time.perf_counter() - started

    out = []
    for index, result in enumerate(results):
        if isinstance(result, Exception):
            out.append({"index": index, "error": "%s: %s"
                        % (type(result).__name__, result)})
            continue
        entry = {"index": index, "status": result.status_code}
        try:
            body = result.json()
            entry["prompt_tokens"] = (
                body.get("usage", {}) or {}).get("prompt_tokens")
            entry["completion_tokens"] = (
                body.get("usage", {}) or {}).get("completion_tokens")
            if result.status_code != 200:
                entry["error_body"] = json.dumps(body)[:300]
        except Exception as exc:
            entry["error_body"] = "unparseable: %s" % exc
        out.append(entry)
    return {"wall_s": round(wall, 3), "results": out}


async def probe(client, base_url) -> dict:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
        "temperature": 0,
    }
    try:
        response = await client.post(base_url, json=payload)
        return {"status": response.status_code}
    except Exception as exc:
        return {"status": 0, "error": "%s: %s" % (type(exc).__name__, exc)}


async def run(args) -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=False)
    base_url = args.base_url.rstrip("/") + "/chat/completions"
    payload_out = {
        "params": {
            "concurrency": args.concurrency,
            "rungs": args.rungs,
            "rung_max_tokens": args.max_tokens,
            "distinct_prompts": True,
            "model": MODEL,
            "tokenizer": args.tokenizer,
            "note": "probe = real completion, max_tokens=1, expect 200",
        },
        "rungs": [],
        "stopped_at": None,
    }

    timeout = httpx.Timeout(180.0, connect=15.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        initial = await probe(client, base_url)
        print("[ladder] pre-check probe: %s" % initial)
        payload_out["pre_probe"] = initial
        if initial["status"] != 200:
            payload_out["stopped_at"] = "pre-check"
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(
                json.dumps(payload_out, indent=2), encoding="utf-8")
            print("[ladder] engine not ready - aborting, no requests sent")
            return 1

        for rung in args.rungs:
            prompts = []
            actuals = []
            for index in range(args.concurrency):
                prompt, actual = build_prompt(tokenizer, rung, index)
                prompts.append(prompt)
                actuals.append(actual)
            print("[ladder] rung target=%d tokens x%d (distinct, actual=%s)..."
                  % (rung, args.concurrency, actuals))
            rung_result = await send_rung(
                client, base_url, prompts, args.max_tokens)
            statuses = [r.get("status") or r.get("error")
                        for r in rung_result["results"]]
            prompt_tokens = [r.get("prompt_tokens")
                             for r in rung_result["results"]]
            total_prompt = sum(t for t in prompt_tokens if t)
            ok = sum(1 for s in statuses if s == 200)
            print("         -> %d/%d ok, statuses=%s, total_prompt_tokens=%s, wall=%.2fs"
                  % (ok, len(statuses), statuses, total_prompt, rung_result["wall_s"]))

            after_probe = await probe(client, base_url)
            entry = {
                "target_tokens_each": rung,
                "distinct_prompts": True,
                "actual_content_tokens": actuals,
                "total_prompt_tokens": total_prompt,
                "ok": ok,
                "statuses": statuses,
                "prompt_tokens_each": prompt_tokens,
                "rung_wall_s": rung_result["wall_s"],
                "probe_after": after_probe,
                "docker_log_tail": docker_log_tail(25),
            }
            payload_out["rungs"].append(entry)
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(
                json.dumps(payload_out, indent=2), encoding="utf-8")

            if after_probe["status"] != 200 or ok != len(statuses):
                payload_out["stopped_at"] = rung
                Path(args.json_out).write_text(
                    json.dumps(payload_out, indent=2), encoding="utf-8")
                print("[ladder] STOPPED at rung %d: probe=%s ok=%d/%d"
                      % (rung, after_probe, ok, len(statuses)))
                return 2

            print("[ladder] probe after rung %d: %s (alive)" % (rung, after_probe))

    payload_out["stopped_at"] = None
    Path(args.json_out).write_text(json.dumps(payload_out, indent=2), encoding="utf-8")
    print("[ladder] all rungs survived")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="ladder")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--rungs", type=int, nargs="+", default=DEFAULT_RUNGS)
    parser.add_argument("--max-tokens", type=int, default=32,
                        help="completion budget for the rung requests")
    parser.add_argument("--tokenizer", default=r"D:\models\Qwen2.5-1.5B-Instruct")
    parser.add_argument("--json-out", default=str(DEFAULT_OUT))
    return asyncio.run(run(parser.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
