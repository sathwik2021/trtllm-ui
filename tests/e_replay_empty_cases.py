from __future__ import annotations

"""E: replay of Test 1 prompt indices 12, 13, 14 on the CURRENT qwen3
deployment.

Per spec:
  - 5 runs each at temperature=0 WITH the tools definition (is the empty
    result the same every time?)
  - 1 run each at temperature=0 WITHOUT tools (does it answer normally?)
  - raw HTTP response body saved for every empty case
  - docker logs captured for the replay window and grepped for
    error / traceback / parse / tool / warn
  - docker inspect RestartCount + StartedAt
  - the three prompts printed verbatim
"""

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CONTAINER_NAME, DIRECT_BASE, MODEL_NAME, TIMEOUT, save  # noqa: E402
from test1_tool_call_reliability import TOOLS, build_prompts  # noqa: E402

INDICES = [12, 13, 14]
REPEATS_WITH_TOOLS = 5
MAX_TOKENS = 768
GREP_PATTERN = r"error|traceback|parse|tool|warn"


def is_empty(message: dict) -> bool:
    content = message.get("content")
    text = content if isinstance(content, str) else ("" if content is None else json.dumps(content))
    return not (message.get("tool_calls") or []) and not text.strip()


def send(client: httpx.Client, text: str, with_tools: bool, temperature: float) -> dict:
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": text}],
        "temperature": temperature,
        "max_tokens": MAX_TOKENS,
    }
    if with_tools:
        payload["tools"] = TOOLS
    t0 = time.perf_counter()
    rec = {"with_tools": with_tools, "temperature": temperature}
    try:
        resp = client.post(f"{DIRECT_BASE}/chat/completions", json=payload)
        rec["latency_s"] = time.perf_counter() - t0
        rec["http_status"] = resp.status_code
        try:
            body = resp.json()
        except Exception:
            body = {"raw_text": resp.text}
        rec["raw_response"] = body
        if resp.status_code == 200:
            msg = body["choices"][0]["message"]
            rec["finish_reason"] = body["choices"][0].get("finish_reason")
            rec["usage"] = body.get("usage")
            rec["content"] = msg.get("content")
            rec["tool_calls"] = msg.get("tool_calls")
            rec["is_empty"] = is_empty(msg)
        else:
            rec["is_empty"] = None
    except Exception as exc:
        rec["latency_s"] = time.perf_counter() - t0
        rec["http_status"] = None
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["is_empty"] = None
    return rec


def docker(*args: str) -> str:
    p = subprocess.run(["docker", *args], capture_output=True, text=True, check=False)
    return (p.stdout + p.stderr).strip()


def main() -> int:
    prompts = {p["index"]: p for p in build_prompts()}

    out: dict = {"test": "E replay of Test 1 prompts 12/13/14", "prompts": {}}
    print("=" * 78)
    for idx in INDICES:
        print(f"--- PROMPT idx {idx} (verbatim) ---")
        print(prompts[idx]["text"])
        print("=" * 78)
        out["prompts"][str(idx)] = {
            "text": prompts[idx]["text"],
            "file_names": prompts[idx]["file_names"],
        }

    inspect_line = docker(
        "inspect", CONTAINER_NAME,
        "--format", "{{.State.RestartCount}} {{.State.StartedAt}}",
    )
    out["container_inspect"] = inspect_line
    print(f"docker inspect RestartCount+StartedAt: {inspect_line}")

    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    out["replay_started_utc"] = started_at

    results = []
    empties = []
    with httpx.Client(timeout=TIMEOUT) as client:
        for idx in INDICES:
            text = prompts[idx]["text"]
            runs = []
            for i in range(REPEATS_WITH_TOOLS):
                rec = send(client, text, with_tools=True, temperature=0.0)
                rec.update({"index": idx, "run": i})
                runs.append(rec)
                results.append(rec)
                print(
                    f"idx={idx} with_tools run={i} status={rec['http_status']} "
                    f"empty={rec.get('is_empty')} finish={rec.get('finish_reason')} "
                    f"completion_tokens={(rec.get('usage') or {}).get('completion_tokens')} "
                    f"tool_calls={len(rec.get('tool_calls') or [])}",
                    flush=True,
                )
                if rec.get("is_empty"):
                    empties.append(rec)
            no_tools = send(client, text, with_tools=False, temperature=0.0)
            no_tools.update({"index": idx, "run": "no_tools"})
            results.append(no_tools)
            print(
                f"idx={idx} WITHOUT tools status={no_tools['http_status']} "
                f"empty={no_tools.get('is_empty')} finish={no_tools.get('finish_reason')} "
                f"content_len={len(no_tools.get('content') or '')} "
                f"preview={repr((no_tools.get('content') or '')[:80])}",
                flush=True,
            )
            out.setdefault("determinism", {})[str(idx)] = {
                "with_tools_runs": len(runs),
                "with_tools_empty_count": sum(1 for r in runs if r.get("is_empty")),
                "with_tools_statuses": [r["http_status"] for r in runs],
                "with_tools_finish_reasons": [r.get("finish_reason") for r in runs],
                "with_tools_completion_tokens": [
                    (r.get("usage") or {}).get("completion_tokens") for r in runs
                ],
                "all_identical": len({
                    json.dumps(
                        {
                            "content": r.get("content"),
                            "tool_calls": r.get("tool_calls"),
                            "finish": r.get("finish_reason"),
                            "ctok": (r.get("usage") or {}).get("completion_tokens"),
                        },
                        sort_keys=True,
                    )
                    for r in runs
                }) == 1,
                "without_tools_status": no_tools["http_status"],
                "without_tools_empty": no_tools.get("is_empty"),
                "without_tools_content": (no_tools.get("content") or "")[:500],
                "without_tools_completion_tokens": (no_tools.get("usage") or {}).get("completion_tokens"),
            }

    ended_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    out["replay_ended_utc"] = ended_at

    # ---- docker logs for the replay window ------------------------------
    window = docker("logs", "--since", started_at, "--timestamps", CONTAINER_NAME)
    lines = window.splitlines()
    out["docker_log_line_count"] = len(lines)
    pattern = GREP_PATTERN.lower()
    hits = [ln for ln in lines if pattern in ln.lower()]
    out["docker_log_grep_pattern"] = GREP_PATTERN
    out["docker_log_grep_hits"] = hits
    out["docker_log_grep_hit_count"] = len(hits)

    print(f"\ndocker logs --since {started_at}: {len(lines)} lines, "
          f"{len(hits)} lines matching /{GREP_PATTERN}/i")
    for ln in hits[:60]:
        print(f"  HIT: {ln}")

    out["empty_cases"] = [
        {
            "index": r["index"],
            "run": r["run"],
            "http_status": r["http_status"],
            "finish_reason": r.get("finish_reason"),
            "usage": r.get("usage"),
            "content": r.get("content"),
            "tool_calls": r.get("tool_calls"),
            "raw_response": r.get("raw_response"),
        }
        for r in empties
    ]
    out["results"] = results
    out["empty_case_count"] = len(empties)
    out["total_runs"] = len(results)

    path = save("e_replay_idx12_13_14.json", out)
    print(f"\nempty cases: {len(empties)} / {len(results)}")
    print(f"saved -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
