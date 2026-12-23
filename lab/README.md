# Inference lab

Measurement bench for your local TRT-LLM server. Every request is traced and shown in the UI: full request body, timings, token arrival times, raw output, GPU, clocks, power, throttle reasons, engine queue, KV use. Nothing is summarised before you can see it.

## Run it

```
pip install -r requirements-lab.txt
python run_lab.py --base-url http://127.0.0.1:8000 --container <docker container name>
```
Open `http://127.0.0.1:8430/lab`. Or mount into trtllm-ui (include it **before** any catch-all static mount):

```python
from lab_backend import router as lab_router
app.include_router(lab_router)        # UI at /lab, API at /api/lab/*
```
Needs Python 3.9+, `fastapi`, `httpx`. `psutil` is optional (host CPU). Data goes to `./lab_data` (set `TRTLAB_DATA` to change).

## Order to run things

| # | Test | Answers | Time |
|---|------|---------|------|
| 1 | Server & engine probe | KV pool size from launch log, which stats endpoint exists, power limit | seconds |
| 2 | Tool-calling probe | Parser mismatch vs model writing one call per turn | ~1 min |
| 3 | Capture client traffic | What Continue really sends; is it ever concurrent | live |
| 4 | Per-stream speed vs concurrency | Was the early C=1 reading of 24 tok/s an outlier (later isolated runs: about 48 tok/s) | ~3-6 min |
| 5 | KV prefix reuse | Does turn N re-prefill everything | ~1-2 min |
| 6 | Prefill scaling | Do long inputs gain from concurrency | ~4-8 min |
| 7 | Fan-out sequential vs concurrent | The number your DAG feature must beat | ~8-10 min |

For A/B of a server config (tool parser, speculative decoding, block reuse): relaunch the server, change the **label**, rerun the same test, then compare in **History & compare**.

## Capture Continue's traffic

Use the Continue `config.yaml` shown in the Capture tab (API base `http://127.0.0.1:8430/api/lab/proxy/v1`, `contextLength` kept under the server's 8192-token prompt limit). Do it twice: without and with `capabilities: [tool_use]`. Read: `tools field` column, `tool calls native / in text`, `open at start` (>1 means overlap), `idle gap`, and the "What the client is doing" table (server busy share of wall time).

## Statistics

Mann-Whitney U (exact permutation when n1+n2 ≤ 20), Cliff's delta, bootstrap CI (5000, seeded), Holm correction, exact sign-flip for paired fan-out. The unit is one **run**, never one stream (streams in a run share a batch). Runs are interleaved in random order so machine drift is not mistaken for an effect. Every result carries the n<30 warning and, where relevant, the smallest p the design can reach. A run with >10% failed requests is marked INVALID. `test_lab_stats.py` checks the statistics against scipy.

## What was verified, and what was not

Verified here, against a **mock** server with planted behaviours: all six tests recover the planted effects (slow single stream, serialised prefill, prefix reuse, parser mismatch); cancel, 409 on concurrent start, dead server, bad config, proxy pass-through of concurrent streams, run replay from disk after restart, atomic JSON + SHA-256 sidecar. UI: 80+ DOM assertions in jsdom on real event streams, plus rendered charts inspected.

**Not verified:**
- When the lab was written, nothing had been run against a real TRT-LLM 1.3.0rc22 server, GPU, Windows or Docker Desktop. Later, `rate_ab` was run on the author's real server (the ~48 tok/s figure in `WRITEUP.md`); which other tests were run on real hardware is not recorded in this repo.
- Later check (2026-12-23): the lab page was opened in headless Chromium against the mock server; all five tabs rendered without script errors and a probe run completed and appeared in History. It has not been tested in a desktop browser on the author's machine by this review.
- Whether your build serves `/metrics` with iteration stats, whether `--tool_parser qwen3` parses Qwen2.5 output, and whether n-gram speculative decoding works on it are questions the lab is built to answer; they are not answered.
- `seed`, `min_tokens`, `ignore_eos` request fields may or may not be accepted by your server; use Setup > extra JSON only if they are.
- Decode rate assumes ~1 token per stream chunk unless the server reports usage; the drawer shows chunks/token so you can see when that breaks (speculative decoding).
