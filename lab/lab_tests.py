"""Test definitions for the TRT-LLM lab.

Each test states the question it decides and how to read the answer (CATALOG is
served to the UI, which builds its forms and guides from it). Each runner returns

  {"summary": [{level, title, detail}], "tables": [...], "charts": [...],
   "samples": {cond: [{v, order, warmup, ...}]}, "raw": [{title, text}]}

Sampling design: conditions are interleaved in randomised blocks (a randomised
complete block design) so slow drift of the machine (the 50% swings you saw)
is spread across conditions instead of being mistaken for an effect. The unit of
analysis is one RUN, never one stream: streams inside a run share a batch and
are not independent observations.
"""
from __future__ import annotations

import asyncio
import json
import math
import random
import re
import subprocess
import time
from collections import Counter
from typing import Any, Optional

import lab_stats as S
from lab_backend import (CFG, NO_WINDOW, LabError, RunCtx, auth_headers, norm_base, parse_hermes_calls, wall_of)

# --------------------------------------------------------------------------- catalog
CATALOG: list[dict] = [
    {
        "id": "server_info", "title": "Server & engine probe", "cost": "seconds, no load",
        "question": "What is the server actually doing, and can I see its internals?",
        "why": "Reads /health, /v1/models, engine stats endpoints, GPU power limits and clock-throttle reasons, and greps the "
               "container log for the KV-cache size and launch options. Everything later depends on these numbers.",
        "params": [{"key": "log_tail", "label": "Container log lines to scan", "type": "int", "default": 4000, "min": 100, "max": 50000,
                    "help": "Needs the container name in Setup."}],
        "reading": [
            {"if": "The KV-cache lines show a token or block capacity", "then": "Divide by ~28 KB/token (Qwen2.5-1.5B, FP16 KV) to sanity-check; concurrent long contexts must fit in that pool."},
            {"if": "/metrics returns 404", "then": "No live engine stats. Enable iteration stats in the server config (enable_iter_perf_stats) and relaunch. Whether rc22 supports it is unverified."},
            {"if": "Throttle reasons include SW_power_cap while under load", "then": "The laptop GPU is hitting its power limit. That explains run-to-run swings better than temperature."},
        ],
    },
    {
        "id": "tool_probe", "title": "Tool-calling probe", "cost": "~1 min, one request at a time",
        "question": "Does the model emit tool calls, does the server parse them, and does it ever emit more than one per turn?",
        "why": "Separates three suspects for why Continue reads files one at a time: (1) server parser not extracting calls, "
               "(2) the model writing only one call per turn, (3) the client protocol. The 'text' variants bypass the server parser "
               "so you see what the model itself wrote.",
        "params": [
            {"key": "variants", "label": "Variants", "type": "multichoice", "default": ["native_hint", "native_plain", "text_hint", "text_plain"],
             "options": ["native_hint", "native_plain", "text_hint", "text_plain"],
             "help": "native = OpenAI 'tools' field (uses the server's chat template + --tool_parser). text = Hermes-style tool prompt in the system message, no 'tools' field. hint = the prompt explicitly asks for all calls at once; plain = neutral wording."},
            {"key": "repeats", "label": "Repeats per variant", "type": "int", "default": 8, "min": 2, "max": 50},
            {"key": "temperature", "label": "Temperature", "type": "float", "default": 0.7, "min": 0.0, "max": 2.0,
             "help": "Above 0 so repeats are different samples. At 0 all repeats would be identical."},
            {"key": "max_tokens", "label": "Max tokens", "type": "int", "default": 300, "min": 32, "max": 2000},
            {"key": "parser_note", "label": "Server --tool_parser value (for the record)", "type": "text", "default": "",
             "help": "The lab cannot change the server launch flags. Write down what the server was started with, then re-run after relaunching with another parser and compare in History."},
        ],
        "reading": [
            {"if": "native: 200 OK, tool_calls empty, but valid <tool_call> text in content", "then": "Server parser is not extracting what the model wrote. Relaunch with --tool_parser qwen3 and re-run."},
            {"if": "native: tool_calls filled", "then": "The server side works. The remaining question is calls per turn."},
            {"if": "text_hint: never more than 1 call per turn, even when asked for three", "then": "One-call-per-turn is model behaviour. Fixing the parser alone will not parallelise the agent."},
            {"if": "text variants show 2+ calls per turn but native shows 1", "then": "The template or parser path drops calls. Compare raw responses."},
        ],
    },
    {
        "id": "rate_ab", "title": "Per-stream speed vs concurrency (randomised)", "cost": "~3-6 min",
        "question": "Is a single stream really 24 tok/s, or is C=1 an outlier? How does per-stream speed change with concurrency?",
        "why": "Your table shows ~33-38 tok/s per stream at C=4-20 but 24 at C=1. Batching should not speed up one stream, so either C=1 was noisy "
               "or per-step overhead dominates. Runs are interleaved in random order so machine drift cannot masquerade as an effect. "
               "Also use it for A/B of server configs (e.g. speculative decoding): run once per config with a different label, then compare in History.",
        "params": [
            {"key": "concurrencies", "label": "Concurrency levels", "type": "intlist", "default": [1, 4], "max": 64, "help": "First one is the baseline. Capped at 64 so one form cannot launch a runaway burst on a small GPU."},
            {"key": "repeats", "label": "Runs per level (n)", "type": "int", "default": 8, "min": 3, "max": 40,
             "help": "Each run launches C simultaneous streams. n=6 vs 6 can detect only very consistent differences (min exact p = 0.0022)."},
            {"key": "warmups", "label": "Discarded warm-up runs per level", "type": "int", "default": 1, "min": 0, "max": 5},
            {"key": "prompt", "label": "Workload", "type": "choice", "default": "code_gen", "options": ["code_gen", "code_edit"],
             "help": "code_gen = write a long module (little copying). code_edit = rewrite a given file (heavy copying: the case where n-gram speculative decoding can help)."},
            {"key": "max_tokens", "label": "Max tokens", "type": "int", "default": 256, "min": 32, "max": 2048},
            {"key": "seed", "label": "Random seed", "type": "int", "default": 1234, "min": 0, "max": 2 ** 31 - 1},
            {"key": "salt", "label": "Prompt salt (empty = fresh each run)", "type": "text", "default": "", "help": "Fresh prompts every run keep the server KV cache from carrying hits over from earlier runs. Enter a previous run's salt only to replay identical prompts."},
        ],
        "reading": [
            {"if": "C=4 per-stream is significantly ABOVE C=1", "then": "Single-stream speed is limited by per-step overhead (host/launch), not by weight reads. Extra tokens per step are nearly free, which is why speculative decoding is worth testing."},
            {"if": "No significant difference and ratio ~1", "then": "The earlier 24 vs 35 gap was noise. Per-stream speed is flat, so 'single stream is 1% of peak' was overstated."},
            {"if": "Per-stream drops as C grows", "then": "Concurrency costs latency per stream. Note where it starts."},
            {"if": "Order plot shows a trend (drift rho far from 0)", "then": "The machine changed during the run (power/thermal). Check the throttle badge and clocks in the telemetry panel."},
        ],
    },
    {
        "id": "prefill", "title": "Prefill scaling (long inputs)", "cost": "~4-8 min",
        "question": "Does concurrency speed up prefill, or is prefill already compute-saturated?",
        "why": "Coding agents send long inputs. If prefill does not speed up with concurrency, fanning out 'analyse these 4 files' gains little. "
               "Decode-heavy fan-out (tests, docs) is a different case: see the fan-out test.",
        "params": [
            {"key": "ctx_tokens", "label": "Prompt lengths (tokens)", "type": "intlist", "default": [1024, 4096], "min": 64, "max": 32768, "help": "The lab calibrates the text length so the SERVER-counted prompt tokens hit the target. Prompts longer than the server's max_num_tokens are rejected with HTTP 400 (8192 on the default launch, chunked prefill off)."},
            {"key": "concurrencies", "label": "Concurrency levels", "type": "intlist", "default": [1, 2, 4, 8], "max": 64, "help": "First one is the baseline. Capped at 64."},
            {"key": "repeats", "label": "Repeats per cell", "type": "int", "default": 6, "min": 3, "max": 30,
             "help": "Holm multiplies p by the number of (length, C) contrasts; n<5 cannot reach significance."},
            {"key": "prompt_mode", "label": "Prompts", "type": "choice", "default": "unique", "options": ["unique", "shared"],
             "help": "unique = every request differs (no KV reuse). shared = identical prompts (measures reuse under concurrency)."},
            {"key": "seed", "label": "Random seed", "type": "int", "default": 1234, "min": 0, "max": 2 ** 31 - 1},
            {"key": "salt", "label": "Prompt salt (empty = fresh each run)", "type": "text", "default": "", "help": "Fresh prompts every run keep the server KV cache from carrying hits over from earlier runs. Enter a previous run's salt only to replay identical prompts."},
        ],
        "reading": [
            {"if": "Speedup at max C stays under ~1.25", "then": "Prefill is compute-bound here. Fan-out over long inputs buys almost nothing; only decode overlaps."},
            {"if": "Speedup above ~2", "then": "Prefill still has headroom at that length; the GPU was not saturated by one request."},
            {"if": "Per-request latency grows ~linearly with C", "then": "Requests are effectively serialised through prefill."},
        ],
    },
    {
        "id": "prefix_cache", "title": "KV prefix reuse", "cost": "~1-2 min",
        "question": "Is prompt prefix caching working? (Agents resend a growing prefix every turn.)",
        "why": "If reuse works, turn N only prefills the new tokens. If not, every tool round-trip re-processes the whole context.",
        "params": [
            {"key": "ctx_tokens", "label": "Prompt length (tokens)", "type": "int", "default": 3000, "min": 256, "max": 32768,
             "help": "Prompts longer than the server's max_num_tokens are rejected with HTTP 400 (8192 on the default launch, chunked prefill off)."},
            {"key": "repeats", "label": "Repeats", "type": "int", "default": 6, "min": 3, "max": 30},
            {"key": "seed", "label": "Random seed", "type": "int", "default": 1234, "min": 0, "max": 2 ** 31 - 1},
            {"key": "salt", "label": "Prompt salt (empty = fresh each run)", "type": "text", "default": "", "help": "Fresh prompts every run keep the server KV cache from carrying hits over from earlier runs. Enter a previous run's salt only to replay identical prompts."},
        ],
        "reading": [
            {"if": "warm/cold TTFT ratio well below 1 (e.g. <0.6) in every repeat", "then": "Prefix reuse is working."},
            {"if": "ratio ~1", "then": "No reuse: check enable_block_reuse in the server config."},
            {"if": "partial/cold ratio between warm and 1", "then": "Shared 85% prefix is reused, changed tail is recomputed. This is the agent case."},
        ],
    },
    {
        "id": "fanout", "title": "Fan-out wall-clock: sequential vs concurrent", "cost": "~8-10 min",
        "question": "For N independent tasks, how much faster is running them concurrently, for decode-heavy vs prefill-heavy tasks?",
        "why": "This is the number your DAG feature must beat. Each repeat runs both modes back-to-back in random order, so the comparison is paired.",
        "params": [
            {"key": "n_list", "label": "Parallel tasks N", "type": "intlist", "default": [2, 4], "max": 64},
            {"key": "kinds", "label": "Task kinds", "type": "multichoice", "default": ["decode", "prefill"], "options": ["decode", "prefill"],
             "help": "decode = short prompt, long output. prefill = long prompt, short output."},
            {"key": "repeats", "label": "Repeats (paired)", "type": "int", "default": 8, "min": 3, "max": 30,
             "help": "With n pairs the smallest exact p is 2/2^n; Holm multiplies it by the number of cells. n=8 with 4 cells can reach 0.031; n=6 cannot get below 0.125."},
            {"key": "decode_tokens", "label": "Decode task output tokens", "type": "int", "default": 128, "min": 32, "max": 1024},
            {"key": "prefill_ctx", "label": "Prefill task prompt tokens", "type": "int", "default": 3000, "min": 256, "max": 16384,
             "help": "Prompts longer than the server's max_num_tokens are rejected with HTTP 400 (8192 on the default launch, chunked prefill off)."},
            {"key": "seed", "label": "Random seed", "type": "int", "default": 1234, "min": 0, "max": 2 ** 31 - 1},
            {"key": "salt", "label": "Prompt salt (empty = fresh each run)", "type": "text", "default": "", "help": "Fresh prompts every run keep the server KV cache from carrying hits over from earlier runs. Enter a previous run's salt only to replay identical prompts."},
        ],
        "reading": [
            {"if": "decode speedup close to N, prefill speedup close to 1", "then": "Parallelise generation-heavy work (tests, docs, code). Do not expect gains from parallel file reading/summarising."},
            {"if": "Both near 1", "then": "The server serialises requests (check engine queue and max_batch_size)."},
            {"if": "Token totals differ between modes by >10%", "then": "Outputs had different lengths; the speedup is confounded. Fix output length first."},
        ],
    },
]


def spec(test_id: Any) -> Optional[dict]:
    return next((t for t in CATALOG if t["id"] == test_id), None)


def coerce_params(sp: dict, raw: dict) -> dict:
    out: dict[str, Any] = {}
    for p in sp["params"]:
        v = raw.get(p["key"], p["default"])
        t, label = p["type"], p["label"]
        try:
            if t in ("int", "float"):
                v = int(v) if t == "int" else float(v)
                if t == "float" and v != v or v in (float("inf"), float("-inf")):
                    raise ValueError("must be a finite number")  # NaN passes every <, > comparison
                if "min" in p and v < p["min"] or "max" in p and v > p["max"]:
                    raise ValueError(f"must be between {p.get('min')} and {p.get('max')}")
            elif t == "text":
                v = str(v)[:500]
            elif t == "bool":
                v = bool(v)
            elif t == "choice":
                if v not in p["options"]:
                    raise ValueError(f"must be one of {p['options']}")
            elif t == "multichoice":
                v = list(v)
                if not v or any(x not in p["options"] for x in v):
                    raise ValueError(f"choose at least one of {p['options']}")
            elif t == "intlist":
                v = [int(x) for x in (re.split(r"[,\s]+", v.strip()) if isinstance(v, str) else v) if str(x).strip()]
                lo, hi = p.get("min", 1), p.get("max", 1024)
                if not v or any(x < lo or x > hi for x in v) or len(v) > 12:
                    raise ValueError(f"comma-separated integers between {lo} and {hi} (max 12 values)")
                if len(set(v)) != len(v):
                    raise ValueError("values must be unique")
        except (ValueError, TypeError) as e:
            raise LabError(f"Parameter '{label}': {e}")
        out[p["key"]] = v
    return out


# --------------------------------------------------------------------------- prompts
NAMES = ["load", "parse", "merge", "sync", "flush", "route", "score", "batch", "index", "token", "cache", "queue", "probe", "store"]
ARGS = ["items", "limit", "offset", "config", "state", "key", "value", "timeout", "retries"]


def rng_for(seed: int, *parts: Any) -> random.Random:
    return random.Random(f"{seed}:" + ":".join(map(str, parts)))


def nonce_of(rng: random.Random) -> str:
    return "%08x" % rng.getrandbits(32)


def synth_code(rng: random.Random, n_chars: int) -> str:
    out, total, i = [], 0, 0
    while total < n_chars:
        i += 1
        a = rng.sample(ARGS, 3)
        blk = "\n".join([
            f"def {rng.choice(NAMES)}_{rng.choice(NAMES)}_{i}({', '.join(a)}):",
            f'    """{rng.choice(NAMES)} helper number {i}."""', "    result = []",
            f"    for i, x in enumerate({a[0]}):", f"        if x is None or i >= {rng.randint(3, 99)}:", "            continue",
            f"        result.append((i, x, {rng.randint(0, 9999)}))", "    return result", ""])
        out.append(blk)
        total += len(blk) + 1
    return "\n".join(out)


def prefill_prompt(nonce: str, code: str, question: str = "In one word, what language is this file written in?") -> str:
    return f"# build-id: {nonce}\n{code}\n\n{question}"


def decode_prompt(nonce: str) -> str:
    return (f"[request {nonce}] Write a complete, well-commented Python module (at least 250 lines) that implements a thread-safe "
            "LRU cache with per-item TTL, a small command-line interface, and unit tests. Keep writing until the module is complete.")


EDIT_SAMPLE = '''import json
import os


def read_config(path):
    with open(path) as f:
        return json.load(f)


def merge_config(base, override):
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = value
    return result


def find_files(root, suffix):
    found = []
    for folder, _dirs, files in os.walk(root):
        for name in files:
            if name.endswith(suffix):
                found.append(os.path.join(folder, name))
    return sorted(found)


def summarize(paths):
    total = 0
    counts = {}
    for path in paths:
        size = os.path.getsize(path)
        total += size
        ext = os.path.splitext(path)[1]
        counts[ext] = counts.get(ext, 0) + 1
    return {"total_bytes": total, "by_extension": counts}


def main():
    cfg = merge_config(read_config("defaults.json"), read_config("local.json"))
    files = find_files(cfg.get("root", "."), cfg.get("suffix", ".py"))
    print(json.dumps(summarize(files), indent=2))


if __name__ == "__main__":
    main()
'''


def edit_prompt(nonce: str) -> str:
    return (f"[request {nonce}] Add type hints and a one-line docstring to every function in this file. "
            f"Return the complete modified file and nothing else.\n\n```python\n{EDIT_SAMPLE}```")


async def calibrate(ctx: RunCtx, target: int, seed: int) -> tuple[int, int]:
    """Find the text length whose SERVER-counted prompt tokens ~ target. Returns (chars, measured_tokens)."""
    chars, pt = int(target * 3.3), 0
    for attempt in range(4):
        rng = rng_for(seed, "calibrate", target, attempt)
        prompt = prefill_prompt(nonce_of(rng), synth_code(rng, chars))
        rec = await ctx.stream("calibrate", ctx.body([{"role": "user", "content": prompt}], 1), label=f"calibrate {target}t")
        pt = rec.get("prompt_tokens") or 0
        if rec["status"] == "http_error":
            raise LabError(f"The server rejected the {target}-token calibration prompt (HTTP {rec.get('http')}): {rec.get('error')}  "
                           "If this is a length limit such as max_num_tokens, choose a smaller prompt length. The Server & engine probe shows the server's limits in its 'LLM arguments' table.")
        if rec["status"] != "ok" or not pt:
            raise LabError(f"Calibration request failed ({rec['status']}: {rec.get('error')}). The server must return usage.prompt_tokens.")
        ctx.note("info", f"calibration for {target} tokens: {chars} chars -> {pt} server-counted prompt tokens")
        if abs(pt - target) / target < 0.05:
            break
        chars = max(200, int(chars * target / pt))
    return chars, pt


def fp(p: Optional[float]) -> str:
    """Format a p-value."""
    return "n/a" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")


def cell(v: Optional[float], nd: int = 1) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def iqr(vals: list[float]) -> str:
    q1, q3 = S.percentile(vals, 25), S.percentile(vals, 75)
    return "n/a" if q1 is None else f"{q1:.1f}-{q3:.1f}"


# --------------------------------------------------------------------------- 1. server_info
KV_RE = re.compile(r"(?i)(kv|cache).*(token|block|memory|size|fraction|alloc|capacity|pool)|max_batch|max_num_tokens|max_seq_len|free_gpu|tokens_per_block|allocated")
CFG_RE = re.compile(r"(?i)tool_parser|reasoning_parser|speculative|block_reuse|chunked_prefill|iter_perf|cuda_graph|attn_backend|scheduler|backend\W")
ARG_KEYS = ["backend", "dtype", "kv_cache_config", "enable_chunked_prefill", "speculative_config", "cuda_graph_config", "scheduler_config",
            "enable_iter_perf_stats", "return_perf_metrics", "disable_overlap_scheduler", "attn_backend", "max_batch_size", "max_num_tokens",
            "max_seq_len", "tool_parser", "reasoning_parser", "enable_attention_dp", "num_postprocess_workers", "stream_interval", "sampler_type",
            "enable_trtllm_sampler", "load_format", "tensor_parallel_size"]


def split_top(line: str) -> list[str]:
    """Split a pydantic-style dump into top-level tokens (spaces/commas outside brackets and quotes)."""
    toks: list[str] = []
    cur: list[str] = []
    depth, quote = 0, ""
    for c in line:
        if quote:
            cur.append(c)
            if c == quote:
                quote = ""
        elif c in "'\"":
            quote = c
            cur.append(c)
        elif c in "([{":
            depth += 1
            cur.append(c)
        elif c in ")]}":
            depth = max(0, depth - 1)
            cur.append(c)
        elif c in " ," and depth == 0:
            if cur:
                toks.append("".join(cur))
                cur = []
        else:
            cur.append(c)
    if cur:
        toks.append("".join(cur))
    return toks


def extract_args(line: str, keys: list[str]) -> dict[str, str]:
    """Top-level key=value pairs of an 'a=1 b=Foo(x=1, y=2) c=None' dump. Nested fields (Foo's x, y) are NOT mistaken for top-level ones."""
    kv: dict[str, str] = {}
    for tok in split_top(line):
        k, sep, v = tok.partition("=")
        if sep and re.fullmatch(r"[A-Za-z_]\w*", k):
            kv[k] = v
    return {k: kv[k][:700] for k in keys if k in kv}




async def run_server_info(ctx: RunCtx, p: dict) -> dict:
    base = norm_base(CFG["base_url"])
    rows, raws, summary = [], [], []
    got: dict[str, int] = {}
    for path in ["/health", "/version", "/v1/models", "/metrics", "/prometheus/metrics", "/perf_metrics"]:
        t = time.perf_counter()
        try:
            r = await ctx.client.get(base + path, headers=auth_headers(), timeout=6)  # type: ignore[union-attr]
            body, code, ct = r.text, r.status_code, r.headers.get("content-type", "")
        except Exception as e:  # noqa: BLE001
            body, code, ct = f"{type(e).__name__}: {e}", None, ""
        got[path] = code or 0
        rows.append([path, code if code is not None else "unreachable", f"{(time.perf_counter() - t) * 1000:.0f}", ct, len(body)])
        raws.append({"title": f"GET {path}  ->  {code}", "text": body[:3500]})
        ctx.note("info", f"GET {path} -> {code}")
    if got.get("/health", 0) == 0:
        raise LabError(f"Cannot reach {base}. Check the base URL in Setup and that the container is running.")
    engine = [p_ for p_ in ("/metrics", "/prometheus/metrics") if got.get(p_) == 200]
    summary.append({"level": "pass" if engine else "warn", "title": "Engine stats endpoint " + ("available: " + engine[0] if engine else "not available"),
                    "detail": "The Live view will chart in-flight and queued requests and KV usage from it." if engine else
                              "Without it you cannot see queueing or KV occupancy. Enable iteration stats in the server config and relaunch (unverified for rc22)."})
    try:
        cp = await asyncio.to_thread(subprocess.run, ["nvidia-smi", "-q", "-d", "POWER,PERFORMANCE,CLOCK"], capture_output=True, encoding="utf-8", errors="replace", timeout=15, creationflags=NO_WINDOW)
        raws.append({"title": "nvidia-smi -q -d POWER,PERFORMANCE,CLOCK", "text": (cp.stdout or "")[:7000] or (cp.stderr or "")[:1000]})
    except Exception as e:  # noqa: BLE001
        raws.append({"title": "nvidia-smi", "text": f"unavailable: {e}"})
    name = (CFG.get("container") or "").strip()
    tables = [{"title": "Endpoints", "columns": ["path", "HTTP", "ms", "content-type", "bytes"], "rows": rows}]
    if name:
        try:
            cp = await asyncio.to_thread(subprocess.run, ["docker", "logs", "--tail", str(p["log_tail"]), name], capture_output=True, encoding="utf-8", errors="replace", timeout=40, creationflags=NO_WINDOW)
            if cp.returncode != 0:
                names = ""
                try:
                    ps = await asyncio.to_thread(subprocess.run, ["docker", "ps", "--format", "{{.Names}}"], capture_output=True, encoding="utf-8", errors="replace", timeout=15, creationflags=NO_WINDOW)
                    names = ", ".join(x.strip() for x in (ps.stdout or "").splitlines() if x.strip())
                except Exception:  # noqa: BLE001
                    pass
                err = ((cp.stderr or "") + (cp.stdout or "")).strip()[:300]
                summary.append({"level": "fail", "title": f"docker logs failed for container name {name!r} (exit code {cp.returncode})",
                                "detail": f"{err}  Running containers: {names or 'none found by docker ps'}.  Fix the name in Setup (compare character by character with the NAMES column of docker ps)."})
            else:
                text = (cp.stdout or "") + "\n" + (cp.stderr or "")
                lines = text.splitlines()
                kv = [ln.strip()[:300] for ln in lines if KV_RE.search(ln) and "warmup" not in ln.lower()][:150]
                cf = [ln.strip()[:300] for ln in lines if CFG_RE.search(ln)][:80]
                pools = re.findall(r"Allocated ([\d.]+) GiB for max tokens in paged KV cache \((\d+)\)", text)
                per_tok = re.findall(r"kv size per token is (\d+) bytes/token", text)
                if pools:
                    gib, toks = float(pools[-1][0]), int(pools[-1][1])
                    summary.append({"level": "info", "title": f"KV cache pool: {toks:,} tokens ({gib} GiB)" + (f", {int(per_tok[-1]):,} bytes per token" if per_tok else ""),
                                    "detail": "This is the hard limit on tokens held by all in-flight sequences together (last allocation in the log; an earlier larger one is a sizing dry run)."})
                    tables.append({"title": "How many sequences fit in the KV pool at once", "columns": ["context per sequence (prompt + output tokens)", "sequences that fit"],
                                   "rows": [[c, toks // c] for c in (256, 512, 1024, 2048, 4096, 8192, 16384, 32768)],
                                   "note": "Simple division. Real admission depends on the scheduler policy and on shared-prefix blocks, which are counted once."})
                dump = next((ln for ln in reversed(lines) if "tensor_parallel_size=" in ln), None)
                if dump:
                    args = extract_args(dump, ARG_KEYS)
                    tables.append({"title": "LLM arguments the server actually started with (parsed from the log)", "columns": ["argument", "value"], "rows": [[k, v] for k, v in args.items()],
                                   "note": "Missing arguments were not in the log line. tool_parser is a trtllm-serve option and may only appear in the launch command below."})
                    raws.append({"title": "Full LLM-arguments line from the container log", "text": dump[:30000]})
                tables.append({"title": f"Log lines about KV cache / batch limits ({len(kv)}; CUDA-graph warm-up lines hidden)", "columns": ["line"], "rows": [[x] for x in kv],
                               "note": "Read the KV pool size (tokens or blocks x tokens_per_block) from here."})
                tables.append({"title": f"Log lines about launch options ({len(cf)})", "columns": ["line"], "rows": [[x] for x in cf]})
                summary.append({"level": "pass" if kv else "warn", "title": f"Container log scanned ({len(lines)} lines)",
                                "detail": f"{len(kv)} KV/limit lines and {len(cf)} option lines found." if kv else "No KV-cache lines matched. Increase the tail or read the log manually."})
            try:
                ins = await asyncio.to_thread(subprocess.run, ["docker", "inspect", "--format", "{{.Path}} {{json .Args}} | Cmd={{json .Config.Cmd}} | Entrypoint={{json .Config.Entrypoint}}", name],
                                              capture_output=True, encoding="utf-8", errors="replace", timeout=20, creationflags=NO_WINDOW)
                if ins.returncode == 0 and (ins.stdout or "").strip():
                    raws.append({"title": "Launch command (docker inspect)", "text": ins.stdout.strip()})
                    tables.append({"title": "Launch command", "columns": ["command"], "rows": [[ins.stdout.strip()[:1500]]], "note": "Look for --tool_parser, --config / --extra_llm_api_options, --max_batch_size."})
            except Exception:  # noqa: BLE001 - optional extra
                pass
        except Exception as e:  # noqa: BLE001 - the log scan is optional and must never fail the probe
            summary.append({"level": "warn", "title": "Could not read docker logs", "detail": f"{type(e).__name__}: {e}"})
    else:
        summary.append({"level": "info", "title": "No container name set", "detail": "Set it in Setup to scan the launch log for the KV pool size."})
    return {"summary": summary, "tables": tables, "raw": raws}


# --------------------------------------------------------------------------- 2. tool_probe
TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file from the workspace",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "grep", "description": "Search the workspace for a regular expression",
                                      "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}},
]
REQUIRED = {"read_file": "path", "grep": "pattern"}
HERMES_SYS = ("You are a helpful coding assistant.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
              "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tools}\n</tools>\n\n"
              "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
              "<tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>")
PROMPT_HINT = ("I need three things done. Read src/auth.py. Read src/api.py. Grep the workspace for TODO. "
               "These three actions are independent, so request all three tool calls in this one response.")
PROMPT_PLAIN = "Read src/auth.py, src/api.py and src/db.py, then tell me how they relate."


def call_valid(name: Any, args: Any) -> bool:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return False
    return name in REQUIRED and isinstance(args, dict) and isinstance(args.get(REQUIRED[name]), str)


def dist(counts: list[int]) -> str:
    c = {k: sum(1 for x in counts if x == k) for k in range(3)}
    c["3+"] = sum(1 for x in counts if x >= 3)
    return "  ".join(f"{k}:{v}" for k, v in c.items())


async def run_tool_probe(ctx: RunCtx, p: dict) -> dict:
    stats: dict[str, dict] = {}
    tps_all: list[float] = []
    for vname in p["variants"]:
        mode, kind = vname.split("_")
        prompt = PROMPT_HINT if kind == "hint" else PROMPT_PLAIN
        ctx.phase(f"variant {vname}")
        srv_counts, cli_counts, valid, tot_calls, empty200, finish = [], [], 0, 0, 0, Counter()
        n_ok = 0
        for r in range(p["repeats"]):
            if mode == "native":
                msgs = [{"role": "system", "content": "You are a coding assistant with access to tools."}, {"role": "user", "content": prompt}]
                body = ctx.body(msgs, p["max_tokens"], stream=False, temperature=p["temperature"], tools=TOOLS, tool_choice="auto")
            else:
                sysmsg = HERMES_SYS.format(tools="\n".join(json.dumps(t) for t in TOOLS))
                body = ctx.body([{"role": "system", "content": sysmsg}, {"role": "user", "content": prompt}], p["max_tokens"],
                                stream=False, temperature=p["temperature"])
            rec = await ctx.post(vname, body, label=f"{vname} #{r + 1}", meta={"variant": vname, "repeat": r})
            if rec["status"] != "ok":
                continue
            n_ok += 1
            if rec.get("overall_tps") and not ctx.is_stalled(rec):
                tps_all.append(rec["overall_tps"])
            finish[rec.get("finish_reason")] += 1
            srv = rec["tool_calls"]
            cli = parse_hermes_calls(rec["content"])
            srv_counts.append(len(srv))
            cli_counts.append(len(cli))
            for tc in srv:
                fn = tc.get("function") or {}
                tot_calls += 1
                valid += call_valid(fn.get("name"), fn.get("arguments"))
            if not srv:
                for c in cli:
                    tot_calls += 1
                    valid += bool(c["ok"]) and call_valid(c["name"], c["arguments"])
            if not srv and cli:
                empty200 += 1
        best = [max(a, b) for a, b in zip(srv_counts, cli_counts)]
        stats[vname] = {"n": n_ok, "srv": srv_counts, "cli": cli_counts, "best": best, "valid": valid, "calls": tot_calls,
                        "empty200": empty200, "finish": dict(finish)}
    rows, summary = [], []
    for v, s in stats.items():
        ge2 = sum(1 for x in s["best"] if x >= 2)
        ph, lo, hi = S.wilson(ge2, s["n"])
        vp = S.wilson(s["valid"], s["calls"])
        rows.append([v, s["n"], dist(s["srv"]), dist(s["cli"]), f"{s['empty200']}/{s['n']}",
                     f"{ge2}/{s['n']}" + ("" if ph is None else f"  ({ph:.0%}, CI {lo:.0%}-{hi:.0%})"),
                     "n/a" if vp[0] is None else f"{s['valid']}/{s['calls']}", json.dumps(s["finish"])])
    tables = [{"title": "Calls per response (count of responses with 0, 1, 2, 3+ calls)",
               "columns": ["variant", "ok reqs", "server-parsed tool_calls", "calls visible in content text", "200 + empty tool_calls but calls in text",
                           "P(2+ calls in one turn)", "valid calls", "finish_reason"], "rows": rows,
               "note": "Wilson 95% intervals. 'valid' = known function name and required argument present."}]
    natives = [s for k, s in stats.items() if k.startswith("native")]
    if natives:
        n = sum(s["n"] for s in natives)
        e = sum(s["empty200"] for s in natives)
        srvany = sum(1 for s in natives for x in s["srv"] if x >= 1)
        if n and e / n >= 0.5:
            summary.append({"level": "fail", "title": f"Server did not extract tool calls the model wrote ({e}/{n} native responses)",
                            "detail": "HTTP 200, tool_calls empty, but valid <tool_call> blocks are in the text. This is a parser/template mismatch or a missing --tool_parser. "
                                      "Relaunch with --tool_parser qwen3 (its markers match Qwen2.5's Hermes-style output; not yet verified on your build) and re-run, then compare in History."})
        elif srvany:
            summary.append({"level": "pass", "title": f"Server parser extracts calls ({srvany}/{n} native responses had tool_calls)", "detail": "Protocol path works."})
        elif n:
            summary.append({"level": "warn", "title": "Native variants produced no tool calls at all", "detail": "Neither parsed nor visible in text. Read the raw responses in the event log."})
    for k, s in stats.items():
        if k.endswith("_hint") and s["n"] >= 5:
            ge2 = sum(1 for x in s["best"] if x >= 2)
            if ge2 == 0:
                _, _, hi = S.wilson(0, s["n"])
                summary.append({"level": "info", "title": f"{k}: never more than one call per turn (0/{s['n']}), even when asked for three",
                                "detail": f"95% upper bound on P(2+ calls) = {hi:.0%}. One-call-per-turn is then a model behaviour; a parser fix alone will not make the agent parallel."})
            else:
                summary.append({"level": "info", "title": f"{k}: {ge2}/{s['n']} responses contained 2+ calls", "detail": "The model can emit parallel calls when asked."})
    if len(tps_all) >= 3:
        summary.append({"level": "info", "title": f"Single-request generation speed while writing tool calls: median {S.median(tps_all):.1f} tok/s (range {min(tps_all):.1f}-{max(tps_all):.1f}, n={len(tps_all)})",
                        "detail": "Output tokens divided by total request time, non-streaming, prefill included and not separated out. One request at a time, so this is a concurrency-1 data point."})
    return {"summary": summary, "tables": tables, "note": f"server --tool_parser recorded by you: {p['parser_note'] or '(not recorded)'}"}



# --------------------------------------------------------------------------- 3. rate_ab
def stream_rates(ctx: RunCtx, recs: list[dict]) -> tuple[list[float], int, int]:
    """Per-stream decode rates, excluding streams whose timing cannot be trusted.
    stalled = the lab's own event loop froze while the stream was open.
    bunched = >25% of chunks arrived less than 1 ms apart (buffered, then delivered at once), so per-token timing is meaningless."""
    rates: list[float] = []
    bunched = stalled = 0
    for r in recs:
        if r["status"] != "ok" or r.get("decode_tps") is None:
            continue
        if ctx.is_stalled(r):
            stalled += 1
        elif (r.get("burst_frac") or 0) > 0.25:
            bunched += 1
        else:
            rates.append(r["decode_tps"])
    return rates, bunched, stalled


async def run_rate_ab(ctx: RunCtx, p: dict) -> dict:
    seed, conds, mt = f"{p['seed']}.{ctx.salt}", p["concurrencies"], p["max_tokens"]
    rng = random.Random(seed)
    samples: dict[str, list[dict]] = {f"C={c}": [] for c in conds}
    order = 0
    short = 0

    def mk(c: int, tag: Any) -> list[dict]:
        bodies = []
        for i in range(c):
            r = rng_for(seed, "rate", tag, c, i)
            nn = nonce_of(r)
            prompt = edit_prompt(nn) if p["prompt"] == "code_edit" else decode_prompt(nn)
            bodies.append(ctx.body([{"role": "user", "content": prompt}], mt))
        return bodies

    async def one_run(c: int, tag: Any, warmup: bool) -> None:
        nonlocal order, short
        recs = await ctx.burst(f"C={c}", mk(c, tag), label=f"{'warmup ' if warmup else ''}C={c}")
        await asyncio.sleep(0.12)  # let the stall detector record any freeze that ended with this burst
        rates, n_bunched, n_stalled = stream_rates(ctx, recs)
        if not warmup:
            ctx.dropped["bunched"] += n_bunched
            ctx.dropped["stalled"] += n_stalled
        need = max(1, math.ceil(0.75 * c))
        ok = [r for r in recs if r["status"] == "ok"]
        clean_all = all(not ctx.is_stalled(r) and (r.get("burst_frac") or 0) <= 0.25 for r in ok)
        wall = wall_of(recs) if clean_all else None
        short += sum(1 for r in ok if (r.get("completion_tokens") or 0) < 0.5 * mt)
        toks = sum(r.get("completion_tokens") or 0 for r in ok)
        v = (sum(rates) / len(rates)) if len(rates) >= need else None
        order += 1
        s = {"v": v, "order": order, "warmup": warmup, "agg": (toks / wall) if wall and toks else None, "wall_s": wall, "n_ok": len(ok),
             "rates": [round(x, 2) for x in rates], "n_bunched": n_bunched, "n_stalled": n_stalled,
             "ttft_ms": S.median([r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None and not ctx.is_stalled(r)])}
        samples[f"C={c}"].append(s)
        ctx.bus.emit("sample", cond=f"C={c}", **s)
        await asyncio.sleep(0.5)

    for w in range(p["warmups"]):
        for c in conds:
            ctx.phase(f"warm-up C={c}")
            await one_run(c, f"w{w}", True)
    for rep in range(p["repeats"]):
        block = conds[:]
        rng.shuffle(block)
        for c in block:
            ctx.phase(f"run {rep + 1}/{p['repeats']}  C={c}", cond=f"C={c}")
            await one_run(c, rep, False)

    base = f"C={conds[0]}"
    vals = {k: [s["v"] for s in v if not s["warmup"] and s["v"] is not None] for k, v in samples.items()}
    rows = []
    for k, v in samples.items():
        real = [s for s in v if not s["warmup"]]
        vv = vals[k]
        rho = S.spearman([s["order"] for s in real if s["v"] is not None], vv)
        rows.append([k, f"{len(vv)}/{len(real)}", cell(S.median(vv)), iqr(vv), f"{cell(min(vv)) if vv else 'n/a'}-{cell(max(vv)) if vv else 'n/a'}",
                     cell(rho, 2), cell(S.median([s["agg"] for s in real]), 0), cell(S.median([s["ttft_ms"] for s in real]), 0)])
    tables = [{"title": "Per-stream decode rate (unit = one run; value = mean over the run's streams)",
               "columns": ["condition", "valid/total runs", "median tok/s", "IQR", "min-max", "drift rho (order vs value)", "median run-aggregate tok/s", "median TTFT ms"],
               "rows": rows, "note": "Decode rate = (completion_tokens-1)/(last token time - first token time) per stream. Warm-up runs excluded. rho is descriptive."}]
    summary: list[dict] = []
    comps = []
    for k in list(samples)[1:]:
        cg = S.compare_groups(vals[k], vals[base], seed=seed)
        comps.append((k, cg))
    adj = S.holm([cg["mw"]["p"] for _, cg in comps])
    crow = []
    for (k, cg), pa in zip(comps, adj):
        lo, hi = cg["diff_ci95"]
        ratio = cg["ratio_median"]
        crow.append([f"{k} vs {base}", f"{cell(cg['median_a'])} vs {cell(cg['median_b'])}", cell(ratio, 3), f"{cell(cg['diff_median'])}  [{cell(lo)}, {cell(hi)}]",
                     cell(cg["mw"]["u"], 1), cell(cg["mw"]["p"], 4), cell(pa, 4), f"{cell(cg['cliffs']['delta'], 2)} ({cg['cliffs']['label']})", cg["mw"]["method"]])
        sig = pa is not None and pa < 0.05
        if ratio is None:
            summary.append({"level": "warn", "title": f"{k} vs {base}: not enough valid runs", "detail": "Too many runs failed or had too few tokens."})
        elif sig and ratio > 1.1:
            summary.append({"level": "info", "title": f"{k} per-stream is {ratio:.2f}x the {base} rate (p_holm={fp(pa)})",
                            "detail": f"Median difference {cell(cg['diff_median'])} tok/s, 95% CI [{cell(lo)}, {cell(hi)}]. Batch peers do not slow a stream; they raise its rate. "
                                      "That fits per-step overhead dominating single-stream speed, but it does not prove it (alternatives: C=1 measured during a slow phase)."})
        elif sig and ratio < 0.9:
            summary.append({"level": "info", "title": f"{k} per-stream is {ratio:.2f}x the {base} rate (p_holm={fp(pa)})", "detail": "Per-stream speed falls with concurrency here."})
        else:
            mp = cg["mw"].get("min_p")
            summary.append({"level": "info", "title": f"{k} vs {base}: no detectable difference (ratio {cell(ratio, 2)}, p_holm={fp(pa)})",
                            "detail": "With this n only large, consistent differences are detectable" + (f" (smallest possible exact p = {mp:.4f})." if mp else ".")})
        if cg.get("warning"):
            summary.append({"level": "warn", "title": "Small sample", "detail": cg["warning"]})
    if comps:
        tables.append({"title": "Contrasts against the baseline (Mann-Whitney U, Holm-corrected)",
                       "columns": ["contrast", "medians (tok/s)", "ratio", "diff of medians [95% bootstrap CI]", "U", "p", "p Holm", "Cliff's delta", "method"], "rows": crow})
    if short:
        summary.append({"level": "warn", "title": f"{short} streams ended before 50% of max_tokens",
                        "detail": "Output length varied. Rates are still per-stream, but very short outputs are noisy. Consider extra_body min_tokens/ignore_eos in Setup if the server supports it."})
    charts = [{"kind": "dots", "title": "Per-stream tok/s by condition (each dot = one run)", "ylabel": "tok/s",
               "groups": [{"name": k, "values": [s for s in v if s["v"] is not None]} for k, v in samples.items()]},
              {"kind": "order", "title": "Same runs in the order they executed (drift shows as a slope)", "ylabel": "tok/s",
               "groups": [{"name": k, "values": [s for s in v if s["v"] is not None]} for k, v in samples.items()]}]
    return {"summary": summary, "tables": tables, "charts": charts, "samples": samples}


# --------------------------------------------------------------------------- 4. prefill
async def run_prefill(ctx: RunCtx, p: dict) -> dict:
    seed, concs = f"{p['seed']}.{ctx.salt}", p["concurrencies"]
    shared = p["prompt_mode"] == "shared"
    rng = random.Random(seed)
    samples: dict[str, list[dict]] = {}
    med_latency: dict[str, list[float]] = {}
    measured_tokens: dict[int, int] = {}
    for T in p["ctx_tokens"]:
        ctx.phase(f"calibrate {T} tokens")
        chars, pt = await calibrate(ctx, T, seed)
        measured_tokens[T] = pt

        def bodies(c: int, tag: Any) -> list[dict]:
            out = []
            for i in range(c):
                r = rng_for(seed, "prefill", T, tag, 0 if shared else i)
                out.append(ctx.body([{"role": "user", "content": prefill_prompt(nonce_of(r), synth_code(r, chars))}], 1))
            return out

        ctx.phase(f"warm-up ctx={T}")
        await ctx.burst("warmup", bodies(max(concs), "warm"), label=f"warmup ctx{T}")
        for rep in range(p["repeats"]):
            block = concs[:]
            rng.shuffle(block)
            for c in block:
                ctx.phase(f"ctx={T}  rep {rep + 1}/{p['repeats']}  C={c}", cond=f"ctx{T}/C={c}")
                recs = await ctx.burst(f"ctx{T}/C={c}", bodies(c, f"{rep}-{c}"), label=f"ctx{T} C={c}")
                await asyncio.sleep(0.12)
                dirty = any(ctx.is_stalled(r) for r in recs)
                if dirty:
                    ctx.dropped["stalled"] += 1
                ok = [r for r in recs if r["status"] == "ok" and r.get("prompt_tokens")]
                wall = wall_of(ok)
                v = (sum(r["prompt_tokens"] for r in ok) / wall) if ok and wall and not dirty and len(ok) >= max(1, math.ceil(0.75 * c)) else None
                key = f"ctx{T}/C={c}"
                s = {"v": v, "order": len(samples.get(key, [])) + 1, "warmup": False, "wall_s": wall, "lat_ms": None if dirty else S.median([r["total_ms"] for r in ok])}
                samples.setdefault(key, []).append(s)
                ctx.bus.emit("sample", cond=key, **s)
                await asyncio.sleep(0.3)
    rows, summary, series = [], [], []
    contrasts = []
    for T in p["ctx_tokens"]:
        base = f"ctx{T}/C={concs[0]}"
        bv = [s["v"] for s in samples[base] if s["v"] is not None]
        pts = []
        for c in concs:
            k = f"ctx{T}/C={c}"
            vv = [s["v"] for s in samples[k] if s["v"] is not None]
            lat = S.median([s["lat_ms"] for s in samples[k]])
            mv, mb = S.median(vv), S.median(bv)
            sp = (mv / mb) if mv and mb else None
            if sp is not None:
                pts.append([c, sp])
            rows.append([f"{T} (measured {measured_tokens[T]})", c, f"{len(vv)}/{len(samples[k])}", cell(mv, 0), f"{cell(min(vv), 0) if vv else 'n/a'}-{cell(max(vv), 0) if vv else 'n/a'}",
                         cell(sp, 2), cell(lat, 0)])
            if c != concs[0]:
                contrasts.append((T, c, S.compare_groups(vv, bv, seed=seed)))
        series.append({"name": f"ctx {T}", "points": pts})
    adj = S.holm([cg["mw"]["p"] for _, _, cg in contrasts])
    padj = {(T, c): pa for (T, c, _), pa in zip(contrasts, adj)}
    for r in rows:
        T = int(str(r[0]).split()[0])
        r.append(cell(padj.get((T, r[1])), 4) if (T, r[1]) in padj else "baseline")
    for T in p["ctx_tokens"]:
        top = max(concs)
        pts = dict((c, s) for c, s in next(s_["points"] for s_ in series if s_["name"] == f"ctx {T}"))
        sp = pts.get(top)
        if sp is None or top == concs[0]:
            continue
        _caveat = (" Ratio of medians only: check the Holm-adjusted p-values in the table for whether it is distinguishable from noise."
                   + (" Shared-prefix mode: cached prompt tokens count in the numerator, so this ratio includes KV reuse, not only prefill compute."
                      if p.get("prompt_mode") == "shared" else ""))
        if sp < 1.25:
            summary.append({"level": "info", "title": f"ctx {T}: prefill throughput at C={top} is only {sp:.2f}x C={concs[0]}", "detail": "Consistent with prefill being compute-saturated by one request: concurrent long inputs mostly queue behind each other." + _caveat})
        elif sp > 2:
            summary.append({"level": "info", "title": f"ctx {T}: prefill throughput at C={top} is {sp:.2f}x C={concs[0]}", "detail": "Prefill still scales with concurrency at this length, so one request was not saturating the GPU." + _caveat})
        else:
            summary.append({"level": "info", "title": f"ctx {T}: prefill throughput at C={top} is {sp:.2f}x C={concs[0]}", "detail": "Partial scaling." + _caveat})
    summary.append({"level": "warn", "title": "Small sample", "detail": S.SMALL_N_WARNING + f" (n={p['repeats']} per cell; ratios of medians, min-max shown.)"})
    series.append({"name": "ideal (linear)", "points": [[c, c / concs[0]] for c in concs], "dash": True})
    series.append({"name": "no gain", "points": [[c, 1.0] for c in concs], "dash": True})
    tables = [{"title": "Prefill throughput = sum(server-counted prompt tokens) / wall time of the burst", "columns": ["prompt tokens", "C", "valid/total", "median tok/s", "min-max", "speedup vs baseline C", "median request latency ms", "p Holm vs baseline"], "rows": rows}]
    return {"summary": summary, "tables": tables, "charts": [{"kind": "line", "title": "Prefill speedup vs concurrency", "xlabel": "concurrency", "ylabel": "speedup", "series": series}], "samples": samples}


# --------------------------------------------------------------------------- 5. prefix_cache
async def run_prefix_cache(ctx: RunCtx, p: dict) -> dict:
    seed, T = f"{p['seed']}.{ctx.salt}", p["ctx_tokens"]
    chars, pt = await calibrate(ctx, T, seed)
    ctx.phase("throw-away warm-up request")
    r0 = rng_for(seed, "pc-warm")
    await ctx.stream("warmup", ctx.body([{"role": "user", "content": prefill_prompt(nonce_of(r0), synth_code(r0, chars))}], 1), label="warmup")
    cold_l, warm_l, part_l = [], [], []
    for rep in range(p["repeats"]):
        ctx.phase(f"repeat {rep + 1}/{p['repeats']}")
        r = rng_for(seed, "pc", rep)
        nn = nonce_of(r)
        head = synth_code(r, int(chars * 0.85))
        tail_a = synth_code(rng_for(seed, "pc-tail-a", rep), int(chars * 0.15))
        tail_b = synth_code(rng_for(seed, "pc-tail-b", rep), int(chars * 0.15))

        def bd(tail: str) -> dict:
            return ctx.body([{"role": "user", "content": prefill_prompt(nn, head + "\n" + tail)}], 1)

        cold = await ctx.stream("cold", bd(tail_a), label=f"cold #{rep + 1}")
        warm = await ctx.stream("warm", bd(tail_a), label=f"warm #{rep + 1}")
        part = await ctx.stream("partial", bd(tail_b), label=f"partial #{rep + 1}")
        await asyncio.sleep(0.12)
        if any(ctx.is_stalled(x) for x in (cold, warm, part)):
            ctx.dropped["stalled"] += 1
            cold_l.append(None)
            warm_l.append(None)
            part_l.append(None)
        else:
            cold_l.append(cold["ttft_ms"])
            warm_l.append(warm["ttft_ms"])
            part_l.append(part["ttft_ms"])
        await asyncio.sleep(0.3)
    pairs = [(c, w, q) for c, w, q in zip(cold_l, warm_l, part_l) if None not in (c, w, q) and c > 0]
    wr = [w / c for c, w, q in pairs]
    prr = [q / c for c, w, q in pairs]
    rows = [[i + 1, cell(c, 0), cell(w, 0), cell(q, 0), cell(w / c, 2), cell(q / c, 2)] for i, (c, w, q) in enumerate(pairs)]
    summary = []
    mw, mp = S.median(wr), S.median(prr)
    if mw is not None:
        all_low = all(x < 0.8 for x in wr)
        if mw <= 0.6 and all_low:
            summary.append({"level": "pass", "title": f"Prefix reuse is working: warm TTFT is {mw:.2f}x cold (median), all {len(wr)} repeats below 0.8", "detail": f"Partial-overlap request: {mp:.2f}x cold (shared 85% prefix)."})
        elif mw >= 0.9:
            summary.append({"level": "fail", "title": f"No visible prefix reuse: warm TTFT is {mw:.2f}x cold", "detail": "Every tool round-trip re-prefills the whole context. Check enable_block_reuse / kv_cache_config in the server config."})
        else:
            summary.append({"level": "warn", "title": f"Ambiguous: warm TTFT is {mw:.2f}x cold", "detail": "Reuse may be partial or noisy. Increase repeats or prompt length."})
    summary.append({"level": "warn", "title": "Small sample", "detail": S.SMALL_N_WARNING})
    lo, hi = S.bootstrap_ci(wr, seed)
    tables = [{"title": f"TTFT (ms) at {pt} prompt tokens (server-counted)", "columns": ["rep", "cold", "warm (identical)", "partial (85% shared)", "warm/cold", "partial/cold"], "rows": rows,
               "note": f"warm/cold median {cell(mw, 2)}, bootstrap 95% CI [{cell(lo, 2)}, {cell(hi, 2)}]. The fixed system prompt is always shared, so 'cold' is not literally 0% cached."}]
    samples = {"warm_over_cold": [{"v": x, "order": i + 1, "warmup": False} for i, x in enumerate(wr)],
               "partial_over_cold": [{"v": x, "order": i + 1, "warmup": False} for i, x in enumerate(prr)]}
    return {"summary": summary, "tables": tables, "samples": samples,
            "charts": [{"kind": "dots", "title": "TTFT ratio vs cold (1.0 = no reuse)", "ylabel": "ratio", "groups": [{"name": k, "values": v} for k, v in samples.items()]}]}


# --------------------------------------------------------------------------- 6. fanout
async def run_fanout(ctx: RunCtx, p: dict) -> dict:
    seed = f"{p['seed']}.{ctx.salt}"
    rng = random.Random(seed)
    chars = None
    if "prefill" in p["kinds"]:
        chars, _ = await calibrate(ctx, p["prefill_ctx"], seed)

    def mk(kind: str, tag: str, i: int) -> dict:
        r = rng_for(seed, "fan", kind, tag, i)
        if kind == "decode":
            return ctx.body([{"role": "user", "content": decode_prompt(nonce_of(r))}], p["decode_tokens"])
        return ctx.body([{"role": "user", "content": prefill_prompt(nonce_of(r), synth_code(r, chars or 3000), "Describe what this code does in three sentences.")}], 48)

    cells = [(k, n) for k in p["kinds"] for n in p["n_list"]]
    data: dict[tuple, dict[str, list]] = {c: {"seq": [], "conc": [], "ratio": [], "tok_seq": [], "tok_conc": [], "share": []} for c in cells}
    ctx.phase("warm-up")
    await ctx.burst("warmup", [mk(cells[0][0], "warm", 0)], label="warmup")
    for rep in range(p["repeats"]):
        for kind, n in rng.sample(cells, len(cells)):
            modes = ["seq", "conc"]
            rng.shuffle(modes)
            walls, toks, share = {}, {}, None
            for mode in modes:
                ctx.phase(f"rep {rep + 1}/{p['repeats']}  {kind} N={n}  {mode}", cond=f"{kind}/N={n}/{mode}")
                if mode == "seq":
                    recs = [await ctx.stream(f"{kind}/N={n}/seq", mk(kind, f"{rep}s", i), label=f"seq {i + 1}/{n}") for i in range(n)]
                else:
                    recs = await ctx.burst(f"{kind}/N={n}/conc", [mk(kind, f"{rep}c", i) for i in range(n)], label=f"conc N={n}")
                await asyncio.sleep(0.12)
                stalled = any(ctx.is_stalled(r) for r in recs)
                if stalled:
                    ctx.dropped["stalled"] += 1
                ok = all(r["status"] == "ok" for r in recs) and not stalled
                if mode == "seq" and ok:
                    share = S.median([r["ttft_ms"] / r["total_ms"] for r in recs if r.get("ttft_ms") and r["total_ms"]])
                walls[mode] = wall_of(recs) if ok else None
                toks[mode] = sum(r.get("completion_tokens") or 0 for r in recs)
                await asyncio.sleep(0.4)
            d = data[(kind, n)]
            if walls["seq"] and walls["conc"]:
                d["seq"].append(walls["seq"])
                d["conc"].append(walls["conc"])
                d["ratio"].append(walls["seq"] / walls["conc"])
                d["tok_seq"].append(toks["seq"])
                d["tok_conc"].append(toks["conc"])
                if share is not None:
                    d["share"].append(share)
                ctx.bus.emit("sample", cond=f"{kind}/N={n}", v=walls["seq"] / walls["conc"], order=rep + 1, seq_s=walls["seq"], conc_s=walls["conc"])
    rows, summary, pvals = [], [], []
    for (kind, n), d in data.items():
        lg = [math.log(x) for x in d["ratio"]]
        pvals.append(S.sign_flip_p(lg, seed)["p"])
    adj = S.holm(pvals)
    for ((kind, n), d), pa in zip(data.items(), adj):
        ci = S.bootstrap_ci(d["ratio"], seed)
        mr = S.median(d["ratio"])
        ts, tc = S.median(d["tok_seq"]), S.median(d["tok_conc"])
        diff = (abs(ts - tc) / ts) if ts else None
        rows.append([kind, n, len(d["ratio"]), cell(S.median(d["seq"]), 2), cell(S.median(d["conc"]), 2), cell(mr, 2), f"[{cell(ci[0], 2)}, {cell(ci[1], 2)}]",
                     f"{n}.00", cell(pa, 4), f"{ts:.0f} / {tc:.0f}" if ts else "n/a", cell(S.median(d["share"]), 2)])
        if diff is not None and diff > 0.10:
            summary.append({"level": "warn", "title": f"{kind} N={n}: token totals differ {diff:.0%} between modes", "detail": "Speedup is confounded by output length."})
    for kind in p["kinds"]:
        top = max(p["n_list"])
        d = data[(kind, top)]
        sh = S.median(d["share"])
        if kind == "prefill" and sh is not None and sh < 0.5:
            summary.append({"level": "warn", "title": f"The 'prefill' task is not prefill-dominated (TTFT is {sh:.0%} of its time)",
                            "detail": "Its speedup mostly measures decode overlap. Raise 'Prefill task prompt tokens' to isolate prefill."})
        if kind == "decode" and sh is not None and sh > 0.5:
            summary.append({"level": "warn", "title": f"The 'decode' task is not decode-dominated (TTFT is {sh:.0%} of its time)", "detail": "Raise output tokens."})
        mr = S.median(d["ratio"])
        ci = S.bootstrap_ci(d["ratio"], seed)
        if mr is not None:
            summary.append({"level": "info", "title": f"{kind}-heavy, N={top}: concurrent is {mr:.2f}x faster than sequential (ideal {top}x)", "detail": f"Bootstrap 95% CI of the median [{cell(ci[0], 2)}, {cell(ci[1], 2)}], n={len(d['ratio'])} paired repeats."})
    summary.append({"level": "warn", "title": "Small sample", "detail": S.SMALL_N_WARNING})
    tables = [{"title": "Wall-clock for N independent tasks (paired per repeat, order randomised)",
               "columns": ["kind", "N", "pairs", "median sequential s", "median concurrent s", "median speedup", "95% CI", "ideal", "p Holm (speedup != 1)", "tokens seq / conc", "prefill share of one task"], "rows": rows,
               "note": "p = exact sign-flip test on log(speedup). Speedup = sequential wall / concurrent wall. 'prefill share' = TTFT / total time of a sequential task: if a 'prefill' task shows a low share, it is NOT prefill-dominated and its speedup mostly reflects decode overlap. "
                       "Speedup above the ideal N means one lone stream is slower per token than a stream with batch peers. "
                       f"Smallest exact p with {p['repeats']} pairs = {2 / 2 ** p['repeats']:.4f}; after Holm over {len(cells)} cells = {min(1.0, len(cells) * 2 / 2 ** p['repeats']):.4f}."}]
    samples = {f"{k}/N={n}": [{"v": x, "order": i + 1, "warmup": False} for i, x in enumerate(d["ratio"])] for (k, n), d in data.items()}
    return {"summary": summary, "tables": tables, "samples": samples,
            "charts": [{"kind": "dots", "title": "Speedup (sequential / concurrent) per repeat", "ylabel": "speedup",
                        "groups": [{"name": k, "values": v} for k, v in samples.items()]}]}


RUNNERS = {"server_info": run_server_info, "tool_probe": run_tool_probe, "rate_ab": run_rate_ab, "prefill": run_prefill,
           "prefix_cache": run_prefix_cache, "fanout": run_fanout}
