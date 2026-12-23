# `tools.fanout` — Concurrent Multi-File Analysis for TRT-LLM

`tools.fanout` dispatches one `/v1/chat/completions` request per file concurrently over `asyncio` + `httpx` so `trtllm-serve` processes multiple files in parallel via continuous batching.

## Components

- `core.py` — Async fan-out engine (`fan_out`) with:
  - Workspace path confinement (`resolve_path`) and secret deny-list (`DENY_COMPONENTS`, `DENY_PATTERNS`)
  - Prompt-injection framing and delimiter neutralization (`<untrusted_file_summaries>`, `BEGIN/END FILE` escaping)
  - Concurrency cap (`asyncio.Semaphore(max_concurrency)`, default `8`) and in-flight token admission gate (`_TokenGate`)
  - Connection-level retry (`_post`) and dead-engine abort detection
- `cli.py` / `__main__.py` — CLI (`python -m tools.fanout`) supporting explicit paths and `--glob` batch mode (outputs written with `.fanout.md` suffix and `<!-- fanout-output -->` marker to a scratch directory outside the source tree by default)
- `http_server.py` — Loopback-only Continue `@fanout` HTTP context provider (default `127.0.0.1:18974`)
- `mcp_server.py` — MCP stdio server exposing `analyze_files(paths, instruction)` (`FANOUT_ROOT` required)
- `capture_server.py` — Loopback capture/tap proxy (`127.0.0.1:18973`) with optional `--log` and `--strip-fields` (e.g., `parallel_tool_calls`)

## Token-Gate Cap (in Real Tokens)

- **Admission cap (`DEFAULT_MAX_INFLIGHT_TOKENS = 10000` gate-weighted tokens)**: corresponds to **~8.4k real prompt tokens**. The local run log records one engine death (8 large prompts in flight, cause unknown), and a later ~26.2k-token synthetic probe survived, so in-flight prompt tokens are **not** a demonstrated crash threshold. The cap is a conservative guess that has not crashed, not a proven protection, on the RTX 3050 6 GB (`enable_chunked_prefill=False`).
- **Estimator**: `estimate_prompt_tokens(messages)` computes from the serialized `messages` payload (`ceil(total_chars / 3.85) + 28` template/system tokens), then multiplies by `TOKEN_SAFETY_FACTOR = 1.2`.
- **Independent 24-file dry-count validation**: `16,049` estimated vs `15,993` real prompt tokens (`ratio = 1.0035`; per-file `est/actual` min `0.7433`, max `1.1888`), with `gate_weight >= actual` on `8 / 8` calibration probe files (`run.py` through 14k-char truncated files).

## Measured H3 Benchmark (`tests/results/h3_rerun_20261203_154014.json`)

Batch of 24 small independent files, direct to the engine, 8-way: **~4.55× aggregate throughput**, **~4.6× wall time** (`n=5`). Large files are cap-limited to **~1.7×** (`1.67×` in the pre-incident 8-file bench under the cap, `tests/results/bench_fanout_v3_8files.json`). Continue cannot dispatch parallel requests by itself.

Measured on `Qwen2.5-1.5B-Instruct` (`nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc22`, RTX 3050 Laptop 6 GB) across the frozen 24-file set (`list_sha256=8aab3c6c40d65eab68a3a3930227eb4862f94925f47dc31643574de1763d3a05`, max real prompt `1,350` tokens, read-only scratch copies, SHA-256 verified pre/post every run, 1 discarded warmup per arm + `n=5` alternating pairs, `max_tokens=256`, per-file nonces):

| Arm | Median `agg_tok_s` | Per-run `agg_tok_s` | Wall time (s) | Overlap / Eff. conc. | `length` rate | Mean output tokens |
|---|---:|---|---|---|---|---:|
| `c=1` | **35.37 tok/s** | `35.37, 35.04, 35.36, 35.43, 36.26` | `90.05–94.45s` | overlap `1`, eff `0.9989–0.9991` | `22.5%` | `136.5` |
| `c=8` | **160.95 tok/s** | `160.95, 161.00, 160.51, 161.37, 157.79` | `18.83–20.15s` | overlap `8` on 5/5, eff `6.20–6.55` | `19.2%` | `132.2` |

- **Primary result**: `c8 / c1` median `agg_tok_s` ratio = **`4.55×`** (`U = 25.0`, one-sided exact `p = 0.00397`, **PASS** vs `>= 3.0` and `p <= 0.05`).
- **Why `c=1` is `~35 tok/s` (shorter outputs)**: Outputs averaged `~136` tokens here, so prefill is a bigger share of `agg_tok_s` than in 256-token tests (`~48 tok/s`); this matches the pre-run sequential `c=1` check (**`36.02 tok/s`**).
- **Truncation**: About **1 in 5 summaries** (`19–22%` `finish_reason=length` rate) hit `max_tokens=256` and arrive cut off (marked `[cut off at max_tokens]`).
- **Heartbeat (`1s GET /v1/models`)**: `665` samples, `max_gap_s = 1.039s`, `0` errors, `0` gaps `> 3s`.

## Known Limits, Untested Areas & Incident Record

- **Engine-death hazard**: One engine death is recorded locally, with 8 large prompts in flight; cause unknown. No in-flight token threshold has been demonstrated (a ~26.2k-token probe survived), and the `~8.4k` cap has not crashed but is unproven.
- **Unexplained host stalls & throughput swings**: Identical configs show `50%+` run-to-run throughput swings and occasional host stalls; `bench.py` and `run_h3_bench.py` run a 1s `/v1/models` heartbeat to separate host freezes from slow inference.
- **Unreliable model-driven tool selection at 1.5B**: In Continue Agent studies (`F1_DESIGN.md`, `G_DESIGN.md`), `Qwen2.5-1.5B-Instruct` did not reliably pick `analyze_files` over native `read_file`, and `@fanout` was slower than native `read_file` on 3 small files (`11.9s` vs `5.8s`). Deterministic CLI `--glob` and explicit `@fanout` batches are the reliable paths.
- **Batch-writer overwrite incident (`2026-10-20`) & fix**: Earlier unhardened `cli.run_batch` wrote combined output directly over the 24 repo input files (`runs.jsonl` entries `1245–1307`, invalidating prior `h3_bench_202610*.json` runs). Fixed by writing `<relpath>.fanout.md` with a `<!-- fanout-output -->` marker, defaulting `--out-dir` outside the source tree, refusing root or input collisions, restricting `--force` to marker/manifest-owned files, and verifying input SHA-256 invariance in `TestBatchWriterSafety` (`tools/fanout/test_fanout.py`).
- **Untested / partial**:
  - Summary quality beyond spot checks.
  - Live VS Code IDE UI click-through for `@fanout` (`G-C` never ran beyond an `n=3` confounded pilot). Note on `slow60` provider timeout: inspecting Continue `2.0.0` (`HttpContextProvider` -> `fetchwithRequestOptions` -> `getAgentOptions`) shows a `7,200s` (2-hour) default `http.Agent` timeout with no shorter RPC/AbortSignal timeout, and a live `FANOUT_HTTP_DELAY_S=60` smoke test against `http_server` + `trtllm-serve` using that Node agent completed `200 OK` in `61.31s`.

## Quick usage

```powershell
# Single-shot multi-file analysis
python -m tools.fanout run.py backend/main.py -i "Summarize each file in 2 sentences."

# Glob batch mode (writes .fanout.md files to a scratch folder outside the tree by default)
python -m tools.fanout --glob "frontend/*" -i "Summarize this file." --root .

# Run unit tests (65 tests across `test_fanout`, `test_hardening`, `test_hardening2`, mocked upstream; needs `mcp<2`; `test_49` uses a Windows-only path and fails on Linux)
python -m unittest tools.fanout.test_fanout tools.fanout.test_hardening tools.fanout.test_hardening2 -v
```
