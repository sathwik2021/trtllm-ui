from __future__ import annotations

"""TEST 1: tool-call reliability.

32 sequential requests to /v1/chat/completions with exactly one tool
(analyze_batch) and varied user prompts. 16 at temperature 0, then 16 more
at temperature 0.7.

Usage:
    python tests/test1_tool_call_reliability.py <label>
where <label> is the result-file suffix (e.g. baseline, qwen3).
"""

import json
import re
import sys
import time

import httpx

from common import DIRECT_BASE, MODEL_NAME, TIMEOUT, save

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "analyze_batch",
            "description": "Analyze a batch of labeled text items and return per-item observations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "description": "The items to analyze.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string", "description": "Short item label."},
                                "prompt": {"type": "string", "description": "The text to analyze."},
                            },
                            "required": ["label", "prompt"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["items"],
                "additionalProperties": False,
            },
        },
    }
]

TOOL_SYNTAX_RE = re.compile(r"analyze_batch\s*\(|```\s*json|\"items\"\s*:", re.IGNORECASE)

SNIPPETS = [
    ("auth.py", "def check(user, token):\n    return verify(token) == user.id\n"),
    ("cache.py", "def get(key):\n    return store.get(key) or load(key)\n"),
    ("loop.py", "for item in items:\n    total += item.cost\n"),
    ("db.py", "cur.execute('select * from t where id = ?', (i,))\n"),
    ("http.py", "resp = client.post(url, json=payload, timeout=5)\n"),
    ("log.py", "logger.info('done in %.2fs', elapsed)\n"),
    ("sort.py", "rows.sort(key=lambda r: r['score'], reverse=True)\n"),
    ("io.py", "with open(path) as fh:\n    data = fh.read()\n"),
    ("cfg.py", "cfg = {**defaults, **json.load(open('c.json'))}\n"),
    ("retry.py", "for _ in range(3):\n    try: return call()\n    except E: pass\n"),
    ("hash.py", "digest = hashlib.sha256(payload).hexdigest()\n"),
    ("queue.py", "q.put_nowait(task)\n"),
    ("vec.py", "sim = dot(a, b) / (norm(a) * norm(b))\n"),
    ("state.py", "self.state = IDLE if not jobs else BUSY\n"),
    ("parse.py", "m = re.match(r'(\\w+)=(\\d+)', line)\n"),
    ("init.py", "def __init__(self, size=16):\n    self.buf = [0] * size\n"),
]

WORDINGS = [
    "Use analyze_batch to summarize these 3 files: {snips}",
    "Please call analyze_batch on the following 3 files: {snips}",
    "Run analyze_batch over these 3 files and report findings: {snips}",
    "I need analyze_batch used here for 3 files: {snips}",
    "Analyze these 3 files by invoking analyze_batch: {snips}",
    "Here are 3 files; use the analyze_batch tool on them: {snips}",
    "Could you apply analyze_batch to each of these 3 files? {snips}",
    "Batch-analyze these 3 files with analyze_batch: {snips}",
    "Take these 3 files and pass them to analyze_batch: {snips}",
    "Analyze the 3 files below -- call analyze_batch: {snips}",
    "For these 3 files, do the analysis via analyze_batch: {snips}",
    "Use the analyze_batch tool to look at these 3 files: {snips}",
    "These 3 files need analyzing through analyze_batch: {snips}",
    "invoke analyze_batch for me on these 3 files: {snips}",
    "summarize via analyze_batch please, these 3 files: {snips}",
    "Analyze a batch of these 3 files using analyze_batch: {snips}",
]

EXPECTED_ITEMS = 3
MAX_TOKENS = 768


def build_prompts() -> list[dict]:
    prompts = []
    for i, wording in enumerate(WORDINGS):
        trip = SNIPPETS[i % len(SNIPPETS) :]
        trip = (trip + SNIPPETS)[:3]
        snips = "\n".join(f"--- {name} ---\n{code}" for name, code in trip)
        prompts.append(
            {
                "index": i,
                "file_names": [n for n, _ in trip],
                "text": wording.format(snips=snips),
            }
        )
    return prompts


def evaluate(message: dict) -> dict:
    content = message.get("content")
    content_text = content if isinstance(content, str) else (
        "" if content is None else json.dumps(content)
    )
    tool_calls = message.get("tool_calls") or []
    rec = {
        "has_tool_calls": bool(tool_calls),
        "content_present": bool(content_text),
        "content_looks_like_tool_syntax": bool(TOOL_SYNTAX_RE.search(content_text)),
        "args_valid_json": False,
        "matches_schema": False,
        "items_count_ok": False,
        "items_count": None,
        "tool_names": [tc.get("function", {}).get("name") for tc in tool_calls],
        "parse_error": None,
    }
    if not tool_calls:
        return rec
    try:
        args = json.loads(tool_calls[0]["function"]["arguments"])
    except Exception as exc:
        rec["parse_error"] = f"{type(exc).__name__}: {exc}"
        return rec
    rec["args_valid_json"] = True
    if not isinstance(args, dict):
        rec["parse_error"] = f"arguments is {type(args).__name__}, not object"
        return rec
    items = args.get("items")
    schema_ok = set(args.keys()) == {"items"} and isinstance(items, list)
    if schema_ok:
        for it in items:
            if not isinstance(it, dict):
                schema_ok = False
                break
            if set(it.keys()) != {"label", "prompt"}:
                schema_ok = False
                break
            if not (isinstance(it.get("label"), str) and isinstance(it.get("prompt"), str)):
                schema_ok = False
                break
    rec["matches_schema"] = bool(schema_ok)
    if isinstance(items, list):
        rec["items_count"] = len(items)
        rec["items_count_ok"] = len(items) == EXPECTED_ITEMS
    return rec


def run(label: str) -> dict:
    prompts = build_prompts()
    records = []
    with httpx.Client(timeout=TIMEOUT) as client:
        for temp_group, temperature in (("t0", 0.0), ("t07", 0.7)):
            for p in prompts:
                payload = {
                    "model": MODEL_NAME,
                    "messages": [{"role": "user", "content": p["text"]}],
                    "tools": TOOLS,
                    "temperature": temperature,
                    "max_tokens": MAX_TOKENS,
                }
                started = time.perf_counter()
                try:
                    resp = client.post(f"{DIRECT_BASE}/chat/completions", json=payload)
                    elapsed = time.perf_counter() - started
                    body = resp.json()
                    if resp.status_code != 200:
                        records.append(
                            {
                                "temp_group": temp_group,
                                "temperature": temperature,
                                "prompt_index": p["index"],
                                "http_status": resp.status_code,
                                "error": body,
                                "latency_s": elapsed,
                            }
                        )
                        continue
                    message = body["choices"][0]["message"]
                    ev = evaluate(message)
                    records.append(
                        {
                            "temp_group": temp_group,
                            "temperature": temperature,
                            "prompt_index": p["index"],
                            "http_status": 200,
                            "latency_s": elapsed,
                            "usage": body.get("usage"),
                            "finish_reason": body["choices"][0].get("finish_reason"),
                            "message_role": message.get("role"),
                            "content_preview": (message.get("content") or "")[:400],
                            "tool_calls_raw": message.get("tool_calls"),
                            **ev,
                        }
                    )
                except Exception as exc:
                    records.append(
                        {
                            "temp_group": temp_group,
                            "temperature": temperature,
                            "prompt_index": p["index"],
                            "http_status": None,
                            "error": f"{type(exc).__name__}: {exc}",
                            "latency_s": time.perf_counter() - started,
                        }
                    )

    total = len(records)
    ok = [r for r in records if r.get("http_status") == 200]

    def count(pred) -> int:
        return sum(1 for r in ok if pred(r))

    summary = {
        "label": label,
        "requests_sent": total,
        "http_200": len(ok),
        "http_errors": total - len(ok),
        "tool_calls_populated": count(lambda r: r["has_tool_calls"]),
        "arguments_valid_json": count(lambda r: r["args_valid_json"]),
        "matches_schema": count(lambda r: r["matches_schema"]),
        "items_count_correct": count(lambda r: r["items_count_ok"]),
        "tool_syntax_in_plain_content_instead": count(
            lambda r: (not r["has_tool_calls"]) and r["content_looks_like_tool_syntax"]
        ),
        "no_tool_calls_at_all": count(lambda r: not r["has_tool_calls"]),
        "empty_content_with_tool_calls": count(
            lambda r: r["has_tool_calls"] and not r["content_present"]
        ),
        "by_temperature": {},
    }
    for grp in ("t0", "t07"):
        sub = [r for r in ok if r["temp_group"] == grp]
        summary["by_temperature"][grp] = {
            "n": len(sub),
            "tool_calls_populated": sum(1 for r in sub if r["has_tool_calls"]),
            "arguments_valid_json": sum(1 for r in sub if r["args_valid_json"]),
            "matches_schema": sum(1 for r in sub if r["matches_schema"]),
            "items_count_correct": sum(1 for r in sub if r["items_count_ok"]),
            "tool_syntax_in_plain_content_instead": sum(
                1 for r in sub if (not r["has_tool_calls"]) and r["content_looks_like_tool_syntax"]
            ),
        }

    result = {
        "test": "TEST 1 tool-call reliability",
        "label": label,
        "base_url": DIRECT_BASE,
        "model": MODEL_NAME,
        "max_tokens": MAX_TOKENS,
        "expected_items": EXPECTED_ITEMS,
        "summary": summary,
        "records": records,
    }
    path = save(f"test1_{label}.json", result)
    print(json.dumps(summary, indent=2))
    print(f"saved -> {path}")
    return result


if __name__ == "__main__":
    lbl = sys.argv[1] if len(sys.argv) > 1 else "run"
    run(lbl)
