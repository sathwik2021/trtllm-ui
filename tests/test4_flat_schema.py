from __future__ import annotations

"""TEST 4 (D): flat schema `analyze_files(paths: string[], instruction: string)`
plus 6 distractor tools, on the qwen3 deployment. 64 trials, varied wording,
3 files per prompt.

Buckets (mutually exclusive, sum to 64):
  correct_paths_count            analyze_files + valid JSON + flat schema + len(paths)==3
  native_valid_wrong_paths_count analyze_files + valid JSON + flat schema + len(paths)!=3
  empty_no_call                  no tool_calls AND empty content
  other                          everything else (distractor tool, plain text, bad JSON, bad schema)

Pass bar: correct_paths_count >= 90% of 64.
"""

import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import DIRECT_BASE, MODEL_NAME, TIMEOUT, save  # noqa: E402

MAX_TOKENS = 512
TRIALS = 64

TARGET_TOOL = {
    "type": "function",
    "function": {
        "name": "analyze_files",
        "description": "Analyze one or more files with a single instruction.",
        "parameters": {
            "type": "object",
            "properties": {
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Paths of the files to analyze.",
                },
                "instruction": {
                    "type": "string",
                    "description": "What to do with those files.",
                },
            },
            "required": ["paths", "instruction"],
            "additionalProperties": False,
        },
    },
}

DISTRACTORS = [
    ("read_file", "Read a single file and return its contents.",
     {"path": {"type": "string"}}),
    ("list_dir", "List the entries of a directory.",
     {"directory": {"type": "string"}, "recursive": {"type": "boolean"}}),
    ("grep_search", "Search file contents with a regex.",
     {"pattern": {"type": "string"}, "path": {"type": "string"}}),
    ("edit_file", "Apply a textual replacement inside a file.",
     {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}),
    ("run_command", "Run a shell command and return its output.",
     {"command": {"type": "string"}}),
    ("create_file", "Create a file with the given contents.",
     {"path": {"type": "string"}, "content": {"type": "string"}}),
]

TOOLS = [TARGET_TOOL] + [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": list(props),
                "additionalProperties": False,
            },
        },
    }
    for name, desc, props in DISTRACTORS
]

FILE_TRIPLES = [
    ["backend/main.py", "backend/deployment_manager.py", "backend/settings.py"],
    ["frontend/index.html", "frontend/app.js", "frontend/styles.css"],
    ["README.md", "trtllm-ui-build-spec.md", "PHASE5_STATUS.md"],
    ["backend/benchmark_manager.py", "backend/request_tracker.py", "backend/gpu_monitor.py"],
    ["backend/model_manager.py", "backend/storage_manager.py", "backend/config_manager.py"],
    ["run.py", "requirements.txt", ".gitignore"],
    ["backend/vram_estimator.py", "backend/capability_probe.py", "backend/build_sweep.py"],
    ["lab/lab_backend.py", "lab/lab_tests.py", "lab/run_lab.py"],
]

WORDINGS = [
    "Use analyze_files on these 3 paths with instruction {instr}: {paths}",
    "Please call analyze_files for the 3 files below. instruction: {instr} paths: {paths}",
    "Run analyze_files over these 3 files. instruction={instr} paths={paths}",
    "I need analyze_files used here, instruction \"{instr}\", on {paths}",
    "Analyze these 3 files by invoking analyze_files: {paths} -- instruction: {instr}",
    "Here are 3 paths; use the analyze_files tool with instruction {instr}: {paths}",
    "Could you apply analyze_files to each of these 3 paths? instruction: {instr} paths: {paths}",
    "Batch-analyze these 3 files with analyze_files. instruction: {instr} paths: {paths}",
    "Take these 3 paths and pass them to analyze_files, instruction: {instr}: {paths}",
    "Analyze the 3 files below -- call analyze_files. instruction {instr}. paths {paths}",
    "For these 3 files, do the analysis via analyze_files, instruction {instr}: {paths}",
    "Use the analyze_files tool, instruction \"{instr}\", on these 3 paths: {paths}",
    "These 3 paths need analyzing through analyze_files with instruction {instr}: {paths}",
    "invoke analyze_files for me: paths={paths} instruction={instr} (3 files)",
    "analyze these via analyze_files please: {paths} -- instruction {instr}",
    "Analyze a batch of 3 files with analyze_files. paths: {paths}. instruction: {instr}",
    "Files: {paths} (3 of them). Instruction for analyze_files: {instr}.",
    "analyze_files(paths=[{path_list}], instruction=\"{instr}\") -- run it for me",
    "3 paths to feed analyze_files: {paths}; instruction is: {instr}",
    "Can you get analyze_files to handle these 3? instruction {instr} -- {paths}",
    "Do {instr} on these 3 files using analyze_files: {paths}",
    "I want analyze_files called with instruction \"{instr}\" for {paths}",
    "Calling analyze_files: paths {paths}, instruction {instr}",
    "analyze_files should look at these 3 paths ({paths}) and follow: {instr}",
    "Point analyze_files at these 3 files: {paths} and use instruction: {instr}",
    "Regarding these 3 paths {paths}: run analyze_files with instruction {instr}.",
    "analyze_files, instruction {instr}, paths: {paths}",
    "please analyze_files {paths} instruction {instr}",
    "3 files: {paths}. Use analyze_files. The instruction is: {instr}",
    "Give analyze_files these three paths {paths} with the instruction {instr}",
    "Ask analyze_files to process {paths} -- instruction: {instr}",
    "analyze_files({path_list}) with instruction \"{instr}\" please",
]

INSTRUCTIONS = [
    "summarize each file in one line",
    "list the public functions",
    "find anything that looks like a bug",
    "report the line count per file",
    "extract every import statement",
    "describe the purpose of each file",
    "flag any hardcoded credentials",
    "identify error-handling gaps",
    "note duplicated code across the three",
    "rank them by complexity",
    "list every TODO comment",
    "explain what each module depends on",
]


def build_trials() -> list[dict]:
    trials = []
    for i in range(TRIALS):
        wording = WORDINGS[i % len(WORDINGS)]
        files = FILE_TRIPLES[i % len(FILE_TRIPLES)]
        instruction = INSTRUCTIONS[i % len(INSTRUCTIONS)]
        path_list = ", ".join(f'"{p}"' for p in files)
        text = wording.format(
            instr=instruction,
            paths=", ".join(files),
            path_list=path_list,
        )
        trials.append({
            "index": i,
            "wording_index": i % len(WORDINGS),
            "files": files,
            "instruction": instruction,
            "text": text,
            "temperature": 0.0 if i < TRIALS // 2 else 0.7,
        })
    return trials


def classify(message: dict, expected_files: list[str]) -> dict:
    content = message.get("content")
    content_text = content if isinstance(content, str) else ("" if content is None else json.dumps(content))
    tool_calls = message.get("tool_calls") or []
    out = {
        "has_tool_calls": bool(tool_calls),
        "content_present": bool(content_text),
        "tool_names": [tc.get("function", {}).get("name") for tc in tool_calls],
        "args_valid_json": False,
        "schema_ok": False,
        "paths_count": None,
        "paths_match_expected": None,
        "instruction_is_string": None,
        "parse_error": None,
        "bucket": None,
    }
    if not tool_calls:
        out["bucket"] = "empty_no_call" if not content_text.strip() else "other"
        return out

    target = next(
        (tc for tc in tool_calls if tc.get("function", {}).get("name") == "analyze_files"),
        None,
    )
    if target is None:
        out["bucket"] = "other"
        return out

    raw_args = target.get("function", {}).get("arguments")
    try:
        args = json.loads(raw_args)
    except Exception as exc:
        out["parse_error"] = f"{type(exc).__name__}: {exc}"
        out["bucket"] = "other"
        return out
    out["args_valid_json"] = True

    if not isinstance(args, dict):
        out["parse_error"] = f"arguments is {type(args).__name__}"
        out["bucket"] = "other"
        return out

    keys_ok = set(args.keys()) == {"paths", "instruction"}
    paths = args.get("paths")
    instruction = args.get("instruction")
    paths_is_list_of_str = (
        isinstance(paths, list) and all(isinstance(p, str) for p in paths)
    )
    out["instruction_is_string"] = isinstance(instruction, str)
    schema_ok = keys_ok and paths_is_list_of_str and out["instruction_is_string"]
    out["schema_ok"] = bool(schema_ok)
    if isinstance(paths, list):
        out["paths_count"] = len(paths)
        out["paths_match_expected"] = sorted(paths) == sorted(expected_files)

    if not schema_ok:
        out["bucket"] = "other"
        return out
    if len(paths) == 3:
        out["bucket"] = "correct_paths_count"
    else:
        out["bucket"] = "native_valid_wrong_paths_count"
    return out


def main() -> int:
    trials = build_trials()
    records = []
    with httpx.Client(timeout=TIMEOUT) as client:
        for t in trials:
            payload = {
                "model": MODEL_NAME,
                "messages": [{"role": "user", "content": t["text"]}],
                "tools": TOOLS,
                "temperature": t["temperature"],
                "max_tokens": MAX_TOKENS,
            }
            rec = {"index": t["index"], "temperature": t["temperature"],
                   "files": t["files"], "prompt": t["text"]}
            try:
                resp = client.post(f"{DIRECT_BASE}/chat/completions", json=payload)
                rec["http_status"] = resp.status_code
                body = resp.json()
                if resp.status_code != 200:
                    rec["error_body"] = body
                    rec["bucket"] = "http_error"
                else:
                    msg = body["choices"][0]["message"]
                    rec["finish_reason"] = body["choices"][0].get("finish_reason")
                    rec["usage"] = body.get("usage")
                    rec["raw_response"] = body
                    rec["content_preview"] = (msg.get("content") or "")[:300]
                    rec.update(classify(msg, t["files"]))
            except Exception as exc:
                rec["http_status"] = None
                rec["error_body"] = f"{type(exc).__name__}: {exc}"
                rec["bucket"] = "http_error"
            records.append(rec)
            print(f"[{t['index']:2d}] t={t['temperature']} bucket={rec.get('bucket')} "
                  f"paths={rec.get('paths_count')} names={rec.get('tool_names')} "
                  f"content={bool(rec.get('content_present'))}", flush=True)

    buckets: dict[str, int] = {}
    for r in records:
        buckets[r.get("bucket") or "unclassified"] = buckets.get(r.get("bucket") or "unclassified", 0) + 1

    correct = buckets.get("correct_paths_count", 0)
    native_valid = correct + buckets.get("native_valid_wrong_paths_count", 0)
    pass_bar = correct / TRIALS

    examples = {}
    for bucket in ("native_valid_wrong_paths_count", "empty_no_call", "other", "http_error"):
        examples[bucket] = [
            {
                "index": r["index"],
                "temperature": r["temperature"],
                "prompt": r["prompt"],
                "finish_reason": r.get("finish_reason"),
                "usage": r.get("usage"),
                "content_preview": r.get("content_preview"),
                "tool_names": r.get("tool_names"),
                "paths_count": r.get("paths_count"),
                "args_valid_json": r.get("args_valid_json"),
                "schema_ok": r.get("schema_ok"),
                "parse_error": r.get("parse_error"),
                "raw_response": r.get("raw_response") or r.get("error_body"),
            }
            for r in records
            if r.get("bucket") == bucket
        ][:3]

    summary = {
        "trials": TRIALS,
        "buckets": buckets,
        "bucket_sum": sum(buckets.values()),
        "native_tool_calls_valid": native_valid,
        "correct_paths_count": correct,
        "correct_rate": pass_bar,
        "pass_bar": 0.90,
        "passed": pass_bar >= 0.90,
        "schema_only_valid": native_valid,
        "paths_match_expected_count": sum(1 for r in records if r.get("paths_match_expected")),
        "http_errors": buckets.get("http_error", 0),
    }

    result = {
        "test": "TEST 4 flat schema analyze_files + 6 distractors",
        "base_url": DIRECT_BASE,
        "model": MODEL_NAME,
        "tool_parser": "qwen3",
        "max_tokens": MAX_TOKENS,
        "temperatures": [0.0, 0.7],
        "n_tools": len(TOOLS),
        "tool_names": [t["function"]["name"] for t in TOOLS],
        "summary": summary,
        "failure_examples": examples,
        "records": records,
    }
    path = save("test4_flat_schema.json", result)
    print(json.dumps(summary, indent=2))
    for bucket, exs in examples.items():
        print(f"failure examples saved for {bucket}: {len(exs)}")
    print(f"saved -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
