"""F1 offline tool-choice probe (pre-registered in F1_DESIGN.md).

Replays Continue's real system prompt and 14-tool list against the engine
for each of the 64 frozen prompts and three description variants, scores
correct calls / false positives / turn-2 coherence, and writes raw JSON to
tests/results/. No IDE involved; the engine is probed with a real
completion before each batch.

    python -m tools.fanout.f1_probe --variant v0 --split dev
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.fanout import mcp_server  # noqa: E402

ASSETS = REPO / "tools" / "fanout" / "f1_assets.json"
PROMPTS = REPO / "tools" / "fanout" / "f1_prompts.json"
FB_PROMPTS = REPO / "tools" / "fanout" / "f_b_prompts.json"
RESULTS = REPO / "tests" / "results"

MODEL = "Qwen2.5-1.5B-Instruct"
ENGINE_HOST, ENGINE_PORT = "127.0.0.1", 8000
MAX_TOKENS = 4096
TIMEOUT_S = 300

V1_DESC = (
    "Use this tool INSTEAD of read_file when a task involves two or more "
    "files. It analyses all listed files concurrently in one call and "
    "returns a labelled summary block per file plus timing metadata. For a "
    "single file, prefer read_file."
)
V2_RULE = (
    "When a task involves two or more files (for example summarise, compare, "
    "or review them), call fanout_analyze_files exactly once with all of the "
    "paths, instead of calling read_file multiple times."
)
FANOUT_NAME = "fanout_analyze_files"
STOPWORDS = frozenset(
    "the and for with that this from are was were been have has had will "
    "would could should each per plus into onto than then them they their "
    "there here what which when where who whom how not but or nor so yet "
    "about above after again against because before below between during "
    "under until within without being having does did done doing can may "
    "might must shall while both few more most other some such only same "
    "all any each file files block blocks meta labelled labeled timing "
    "metadata instruction paths path summary summaries summarize "
    "summarise analyse analyze concurrent concurrently return returns "
    "read reads reading tool tools".split()
)


def _post(payload: dict) -> dict:
    raw = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(ENGINE_HOST, ENGINE_PORT, timeout=TIMEOUT_S)
    try:
        conn.request(
            "POST", "/v1/chat/completions", body=raw,
            headers={"Content-Type": "application/json",
                     "Content-Length": str(len(raw))},
        )
        response = conn.getresponse()
        body = response.read()
        return response.status, json.loads(body) if body else {}
    finally:
        conn.close()


def engine_probe() -> None:
    status, data = _post({
        "model": MODEL,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "max_tokens": 8,
        "stream": False,
    })
    if status != 200:
        raise SystemExit("engine probe failed: HTTP %s %r" % (status, data))


def build_variant(variant: str, assets: dict):
    system = assets["system_prompt"]
    tools = json.loads(json.dumps(assets["tools"]))  # deep copy
    for tool in tools:
        if tool["function"]["name"] == FANOUT_NAME:
            if variant in ("v1", "v2"):
                tool["function"]["description"] = V1_DESC
    if variant == "v2":
        system = system + "\n\n" + V2_RULE
    return system, tools


def _wire_tool_calls(message: dict) -> list:
    return [
        {"id": call["id"], "type": "function",
         "function": {"name": call["function"]["name"],
                      "arguments": call["function"]["arguments"]}}
        for call in (message.get("tool_calls") or [])
    ]


def _content_words(text: str) -> set:
    words = set()
    for token in re.findall(r"[A-Za-z][A-Za-z_]{4,}", text.lower()):
        if token not in STOPWORDS:
            words.add(token)
    return words


def correct_call(call: dict, requested: list) -> bool:
    if call.get("function", {}).get("name") != FANOUT_NAME:
        return False
    try:
        args = json.loads(call["function"].get("arguments") or "{}")
    except ValueError:
        return False
    instruction = args.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        return False
    paths = args.get("paths")
    if not isinstance(paths, list) or not paths:
        return False
    have = {Path(str(p)).name.lower() for p in paths}
    want = {Path(f).name.lower() for f in requested}
    return want <= have


def run_turn2(user_text: str, system: str, tools: list, turn1: dict,
              call: dict) -> dict:
    message = turn1["choices"][0]["message"]
    result_text = mcp_server.analyze_files_impl(
        json.loads(call["function"]["arguments"])["paths"],
        json.loads(call["function"]["arguments"])["instruction"],
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": message.get("content"),
         "tool_calls": _wire_tool_calls(message)},
        {"role": "tool", "tool_call_id": call["id"], "content": result_text},
    ]
    status, data = _post({
        "model": MODEL, "messages": messages, "tools": tools,
        "max_tokens": MAX_TOKENS, "stream": False,
    })
    if status != 200:
        return {"ok": False, "status": status, "text": "",
                "coherent": False, "tool_result_len": len(result_text)}
    text = (data["choices"][0]["message"].get("content") or "").strip()
    words = [w for w in text.split() if w]
    overlap = _content_words(text) & _content_words(result_text)
    coherent = len(words) >= 40 and len(overlap) >= 3
    return {"ok": True, "status": status, "text": text, "coherent": coherent,
            "overlap": sorted(overlap)[:10], "words": len(words),
            "tool_result_len": len(result_text)}


def run_batch(variant: str, split: str, assets: dict, prompts: list,
              partial_path=None) -> dict:
    """Run every prompt. A bad response (non-JSON, missing 'choices', HTTP error)
    marks THAT record failed and the batch continues; results so far are written
    to partial_path after each prompt so a crash never loses a 300 s/prompt run."""
    system, tools = build_variant(variant, assets)
    records = []
    for prompt in prompts:
        # the prompt is kept under "prompt"; "text" is the model's reply (or the
        # prompt only if no reply was obtained)
        rec = {"id": prompt["id"], "kind": prompt["kind"],
               "files": prompt["files"], "prompt": prompt["text"],
               "text": prompt["text"], "status": None, "failed": False}
        calls = []
        try:
            status, data = _post({
                "model": MODEL,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": prompt["text"]}],
                "tools": tools, "max_tokens": MAX_TOKENS, "stream": False,
            })
            rec["status"] = status
            turn2 = None
            picked = None
            if status == 200:
                message = data["choices"][0]["message"]
                calls = _wire_tool_calls(message)
                rec["finish"] = data["choices"][0].get("finish_reason")
                rec["calls"] = [
                    {"name": c["function"]["name"],
                     "args": c["function"]["arguments"][:300]}
                    for c in calls]
                rec["text"] = (message.get("content") or "")[:400]
                if prompt["kind"] == "positive":
                    matching = [c for c in calls
                                if correct_call(c, prompt["files"])]
                    rec["correct_call"] = bool(matching)
                    if matching:
                        picked = matching[0]
                else:
                    rec["false_positive"] = any(
                        c["function"]["name"] == FANOUT_NAME for c in calls)
                if picked is not None:
                    turn2 = run_turn2(prompt["text"], system, tools, data, picked)
                    rec["turn2"] = {k: v for k, v in turn2.items()
                                    if k != "text"}
                    rec["turn2_text"] = turn2["text"][:500]
        except Exception as exc:  # noqa: BLE001
            rec["status"] = rec["status"] or 0
            rec["error"] = "%s: %s" % (type(exc).__name__, exc)
        if rec["status"] != 200 or rec.get("error"):
            # failed prompts are reported separately; they are NOT scored as
            # clean negatives or silently as wrong positives
            rec["failed"] = True
        records.append(rec)
        if partial_path is not None:
            try:
                Path(partial_path).parent.mkdir(parents=True, exist_ok=True)
                Path(partial_path).write_text(json.dumps(
                    {"variant": variant, "split": split, "records": records,
                     "partial": True}, indent=1, ensure_ascii=False),
                    encoding="utf-8")
            except OSError:
                pass
        label = rec.get("correct_call", rec.get("false_positive", rec["status"]))
        print("  %s %s -> %s calls=%s%s" % (
            variant, prompt["id"], label,
            [c["function"]["name"] for c in calls],
            "  FAILED: %s" % rec.get("error", "HTTP %s" % rec["status"]) if rec["failed"] else ""),
            flush=True)
    return {"variant": variant, "split": split, "records": records}


def summarize(batch: dict) -> dict:
    recs = batch["records"]
    failed = [r for r in recs if r.get("failed")]
    ok_recs = [r for r in recs if not r.get("failed")]
    pos = [r for r in ok_recs if r["kind"] == "positive"]
    neg = [r for r in ok_recs if r["kind"] == "negative"]
    correct = sum(1 for r in pos if r.get("correct_call"))
    fps = sum(1 for r in neg if r.get("false_positive"))
    executed = [r for r in pos if r.get("turn2")]
    coherent = sum(1 for r in executed if r["turn2"].get("coherent"))
    return {
        "variant": batch["variant"], "split": batch["split"],
        # rates use COMPLETED prompts only; failures are counted, not hidden
        "n_pos": len(pos), "correct": correct,
        "correct_rate": correct / len(pos) if pos else None,
        "n_neg": len(neg), "false_positives": fps,
        "fp_rate": fps / len(neg) if neg else None,
        "n_failed": len(failed),
        "n_failed_pos": sum(1 for r in failed if r["kind"] == "positive"),
        "n_failed_neg": sum(1 for r in failed if r["kind"] == "negative"),
        "valid": not failed,
        "executed": len(executed), "coherent": coherent,
        "coherence_rate": coherent / len(executed) if executed else None,
    }


def passes(s: dict) -> bool:
    return (s.get("valid", True) and s["correct"] >= 15 and s["false_positives"] <= 1
            and (s["executed"] > 0
                 and s["coherent"] / s["executed"] >= 0.9))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="f1_probe")
    parser.add_argument("--variant", choices=["v0", "v1", "v2"], required=True)
    parser.add_argument("--split", choices=["dev", "test", "fb"], required=True)
    args = parser.parse_args(argv)

    assets = json.loads(ASSETS.read_text(encoding="utf-8"))
    if args.split == "fb":
        data = json.loads(FB_PROMPTS.read_text(encoding="utf-8"))
    else:
        data = json.loads(PROMPTS.read_text(encoding="utf-8"))
    prompts = [p for p in data["prompts"]
               if p["split"] == args.split]
    expected = 32 if args.split != "fb" else 32
    assert len(prompts) == expected, len(prompts)

    os.environ["FANOUT_ROOT"] = str(REPO)
    os.environ["FANOUT_BASE_URL"] = "http://%s:%d/v1" % (ENGINE_HOST, ENGINE_PORT)
    os.environ["FANOUT_LOG"] = str(RESULTS / "f1_fanout_runs.jsonl")

    engine_probe()
    print("[f1] engine probed OK; variant=%s split=%s n=32"
          % (args.variant, args.split), flush=True)
    started = time.time()
    batch = run_batch(args.variant, args.split, assets, prompts,
                      partial_path=RESULTS / ("f1_%s_%s.partial.json" % (args.variant, args.split)))
    batch["elapsed_s"] = round(time.time() - started, 1)
    batch["summary"] = summarize(batch)

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / ("f1_%s_%s.json" % (args.variant, args.split))
    out.write_text(json.dumps(batch, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    print(json.dumps(batch["summary"], indent=1))
    print("[f1] wrote", out, "elapsed", batch["elapsed_s"], "s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
