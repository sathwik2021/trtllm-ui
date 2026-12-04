# Getting parallel requests out of a 6 GB laptop GPU: a measured write-up

## Summary

I run a local LLM (Qwen2.5-1.5B-Instruct) on an RTX 3050 6 GB laptop GPU using TensorRT-LLM, behind a control panel I built (FastAPI + Docker). The server handles hundreds of concurrent requests, but a single developer's VS Code assistant (Continue) sends one request at a time, so most of the GPU sits idle. I wanted one user to be able to use that idle capacity.

Result: a command-line tool (`tools/fanout`) that sends up to 8 requests at once. On a batch of 24 small independent files it ran about **4.5x faster** in aggregate throughput (n=5 per arm, pre-registered). On large files it is limited to about **1.7x** by a safety cap. It does **not** make Continue's own chat or agent flow parallel.

## Setup

- GPU: RTX 3050 6 GB laptop (compute capability 8.6), Windows with Docker Desktop and WSL2
- Server: TensorRT-LLM 1.3.0rc22, `trtllm-serve`, PyTorch backend
- Model: Qwen2.5-1.5B-Instruct
- Client: VS Code + Continue

## What the server can do

| Concurrency | Aggregate throughput |
|---|---|
| 1 | about 48 tok/s (single stream) |
| 8 | about 286 tok/s |
| 250 to 600 | about 2,400 to 2,550 tok/s (GPU compute-bound, no out-of-memory errors) |

Single-stream decoding uses only a small fraction of the GPU. That gap is the opportunity.

## What did not work

- **Config tuning.** An 11-variant sweep (repeats, Mann-Whitney comparison) found nothing better than baseline. One variant (FlashInfer attention) was about 60% slower.
- **Letting the model call a parallel tool itself.** I gave the model a `fanout` tool and measured how often it chose it. With the best prompt variant (V2), correct selection was 13/16 on a held-out set (small sample, wide error bar), with 2/16 (12.5%) false-positive calls to the tool on negative prompts (12.5% to 18.8% across dev/V1/V2). On dev negative prompts it also hallucinated non-existent tool names (`fanout_cli`, `query_database`, `is_prime`, `translate_to_french`). I closed this path.
- **Speculative decoding.** Not usable for this model in this build: no trained draft heads, and the draft-target path fails to load for Qwen2.

## What I built

- A fan-out core that runs N requests concurrently, with a token-admission gate so too many long prompts are never in flight at once.
- A command-line mode for batch work (`--glob`, `--out-dir`), a VS Code task, a Continue context provider (`@fanout`), and an MCP server.
- A small gateway that removes a request field (`parallel_tool_calls`) that the server rejects with HTTP 400.

## Results

Pre-registered before the data existed (commit `ee607f5`). Same 24 small files, frozen list, per-file cache-busting nonce, hash-checked inputs.

| | c=1 | c=8 |
|---|---|---|
| Median aggregate throughput | 35.4 tok/s | 160.9 tok/s |
| Wall time per run | 90 to 94 s | 19 to 20 s |

Ratio 4.55x, exact one-sided Mann-Whitney U = 25 (the maximum at n=5), p = 0.004 (the smallest possible p at this sample size). Every validity check passed: real overlap of 8 requests in every c=8 run, c=1 effective concurrency about 1.0, inputs unchanged. The lower c=1 throughput here (35.4 tok/s vs about 48 tok/s in 256-token single-stream runs) comes from shorter outputs (mean 136.5 completion tokens at c=1, so prefill is a larger share of aggregate throughput).

On 8 large files (1,844 to 3,640 real prompt tokens each, mean ~2.87k in `tests/results/bench_fanout_v3_8files.json`) the gain was 1.67x aggregate throughput. The token cap admits only about 2 large files at a time, by design.

## Mistakes I made, and what I changed

- **Cached prefixes inflated a benchmark.** A first 3-file test showed 2.2x. With a unique first line per run to defeat prefix caching, it dropped to 1.05x. The first number was the cache, not the fan-out.
- **A wrong baseline.** My early benchmark run showed single-stream at 23.9 tok/s. Later isolated single-stream runs (`rate_ab`) measured about 48 tok/s.
- **An overwrite incident (2026-10-14 to 2026-10-20).** My batch mode wrote its output over the 24 input files. Later "benchmark" runs silently read those large output files as input, which is how I found it: prompt tokens per run jumped from 20,548 to 84,858 between two consecutive runs (`runs.jsonl` entries 1244 and 1245). I invalidated all affected results, rebuilt from git, and added a hardened writer (outputs always get a distinct suffix, refuse to overwrite inputs) with SHA-256 regression tests. The H3 rerun above is the clean replacement.
- **A latency timer in the wrong place.** The effective-concurrency metric included queue wait, so it read 2.0 at concurrency 1. Fixed, with a test.

## Limits and what I have not tested

- The 4.5x applies to a batch of small independent prompts, sent directly to the engine, on one machine. It is not a general speed-up for Continue.
- The server died once when about 22.7k real prompt tokens were in flight at once (the 8-file set calibrated at 22,714 real tokens in `token_calibration.json`, matching the concurrent crash in `runs.jsonl` entry 49). It was clean at about 8.4k (and passed a later 26.2k synthetic ladder probe). Because the crash threshold isn't reliably bounded, the default cap sits at the safe ~8.4k end.
- Not tested: `@fanout` speed inside the IDE, summary quality beyond spot checks, what happens when a batch is cancelled in Continue.
- About 1 in 5 summaries is cut off at the 256-token limit (the output says so).
- There are unexplained host stalls and Docker Desktop restarts that I logged but did not diagnose.

## Reproduce

Check out tag `h3-rerun-20261203`, run the H3 runner (`run_h3_bench.py`), and compare against `tests/results/h3_rerun_20261203_154014.json`.

## How this was built

I directed the design and measurements; much of the code was written with an AI coding agent (OpenCode), and I reviewed its reports and checked its claims against the data.
