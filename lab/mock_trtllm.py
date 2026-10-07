"""Mock of a trtllm-serve endpoint with PLANTED behaviours, to verify the lab detects them.

  * per-token step time is flat up to 20 concurrent streams, plus a penalty when only
    ONE stream is active (planted "C=1 is slower" effect: ratio ~ 1.4)
  * prefill is serialised (compute-bound): no speedup from concurrency
  * prefix caching works (shared prefix is not re-prefilled)
  * tool calls: model writes <tool_call> text; MOCK_PARSER=1 makes the server parse them
    (MOCK_PARSER=0 reproduces "200 OK, tool_calls empty, calls only in text")
  * /metrics returns trtllm-style iteration stats JSON

Times are divided by MOCK_SPEED so tests run fast; only ratios matter.
Run:  MOCK_SPEED=10 uvicorn mock_trtllm:app --port 8000
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

SPEED = float(os.environ.get("MOCK_SPEED", "10"))
PARSER = os.environ.get("MOCK_PARSER", "0") == "1"
SINGLE_PENALTY = float(os.environ.get("MOCK_SINGLE_PENALTY", "0.012"))
STEP = 0.030 / SPEED
PREFILL_TPS = 3000.0 * SPEED

app = FastAPI()
state = {"active": 0, "queued": 0, "iter": 0}
prefill_lock = asyncio.Lock()
seen_prompts: list[str] = []
rng = random.Random(7)


def text_of(body: dict) -> str:
    return "\n".join(str(m.get("content") or "") for m in body.get("messages", []))


def n_tokens(text: str) -> int:
    return max(1, int(len(text) / 3.3))


def lcp(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


async def do_prefill(prompt: str) -> tuple[int, int]:
    """Returns (prompt_tokens, cached_tokens). Serialised through a lock."""
    pt = n_tokens(prompt)
    cached = 0
    if os.environ.get("MOCK_PREFIX", "1") == "1":
        best = max((lcp(prompt, s) for s in seen_prompts), default=0)
        cached = int(best / 3.3) if best > 200 else 0
    state["queued"] += 1
    async with prefill_lock:
        state["queued"] -= 1
        await asyncio.sleep(max(0, pt - cached) / PREFILL_TPS)
    seen_prompts.append(prompt)
    del seen_prompts[:-60]
    return pt, cached


async def step_sleep() -> None:
    extra = SINGLE_PENALTY / SPEED if state["active"] <= 1 else 0.0
    over = max(0, state["active"] - 20) * 0.0004 / SPEED
    await asyncio.sleep(STEP + extra + over)


def tool_output(body: dict) -> tuple[str, list]:
    user = body["messages"][-1]["content"]
    n = 2 if ("independent" in user and rng.random() < 0.2) else 1
    files = ["src/auth.py", "src/api.py", "src/db.py"]
    calls = [{"name": "read_file", "arguments": {"path": files[i % 3]}} for i in range(n)]
    content = "\n".join("<tool_call>\n" + json.dumps(c) + "\n</tool_call>" for c in calls)
    return content, calls


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/version")
async def version():
    return {"version": "mock-1.3.0rc22"}


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": "mock-qwen2.5-1.5b", "object": "model"}]}


@app.get("/metrics")
async def metrics():
    state["iter"] += 1
    used = state["active"] * 40
    return [{"iter": state["iter"], "numActiveRequests": state["active"], "numQueuedRequests": state["queued"],
             "kvCacheStats": {"maxNumBlocks": 1800, "usedNumBlocks": used, "freeNumBlocks": 1800 - used, "tokensPerBlock": 32},
             "inflightBatchingStats": {"numCtxTokens": 0, "numGenRequests": state["active"]}}]


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    prompt = text_of(body)
    max_tokens = int(body.get("max_tokens") or 16)
    wants_tools = bool(body.get("tools")) or "<tools>" in prompt
    stream = bool(body.get("stream"))
    pt, cached = await do_prefill(prompt)
    if wants_tools:
        content, calls = tool_output(body)
        native = bool(body.get("tools")) and PARSER
        msg = {"role": "assistant", "content": None if native else content}
        if native:
            msg["tool_calls"] = [{"id": f"call_{i}", "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}} for i, c in enumerate(calls)]
        ct = n_tokens(content)
        await asyncio.sleep(ct * STEP)
        return JSONResponse({"id": "x", "object": "chat.completion", "model": "mock", "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if native else "stop"}],
                             "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}})
    state["active"] += 1

    async def gen():
        try:
            for i in range(max_tokens):
                await step_sleep()
                yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": "tok "}, "finish_reason": None}]}) + "\n\n"
            yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}) + "\n\n"
            if (body.get("stream_options") or {}).get("include_usage"):
                yield "data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": pt, "completion_tokens": max_tokens, "total_tokens": pt + max_tokens}}) + "\n\n"
            yield "data: [DONE]\n\n"
        finally:
            state["active"] -= 1

    if not stream:
        try:
            await asyncio.sleep(max_tokens * STEP)
        finally:
            state["active"] -= 1
        return JSONResponse({"choices": [{"index": 0, "message": {"role": "assistant", "content": "tok " * max_tokens}, "finish_reason": "length"}],
                             "usage": {"prompt_tokens": pt, "completion_tokens": max_tokens}})
    return StreamingResponse(gen(), media_type="text/event-stream")
