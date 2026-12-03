# `tools.fanout` — Concurrent Multi-File Analysis for TRT-LLM

`tools.fanout` dispatches one `/v1/chat/completions` request per file concurrently over `asyncio` + `httpx` so `trtllm-serve` processes multiple files in parallel via continuous batching.

## Components

- `core.py` — Async fan-out engine (`fan_out`) with:
  - Workspace path confinement (`resolve_path`) and secret deny-list (`DENY_COMPONENTS`, `DENY_PATTERNS`)
  - Prompt-injection framing and delimiter neutralization (`<untrusted_file_summaries>`, `BEGIN/END FILE` escaping)
  - Concurrency cap (`asyncio.Semaphore(max_concurrency)`, default `8`) and in-flight token admission gate (`_TokenGate`, default `10000` estimated tokens)
  - Connection-level retry (`_post`) and dead-engine abort detection
- `cli.py` / `__main__.py` — CLI (`python -m tools.fanout`) supporting explicit paths and `--glob` batch mode (outputs written with `.fanout.md` suffix to a scratch directory outside the source tree by default, never overwriting inputs)
- `http_server.py` — Loopback-only Continue `@fanout` HTTP context provider (default `127.0.0.1:18974`)
- `mcp_server.py` — MCP stdio server exposing `analyze_files(paths, instruction)` (`FANOUT_ROOT` required)
- `capture_server.py` — Loopback capture/tap proxy (`127.0.0.1:18973`) with optional `--log` and `--strip-fields` (e.g., `parallel_tool_calls`)

## Quick usage

```powershell
# Single-shot multi-file analysis
python -m tools.fanout run.py backend/main.py -i "Summarize each file in 2 sentences."

# Glob batch mode (writes .fanout.md files to a temp scratch folder by default)
python -m tools.fanout --glob "frontend/*" -i "Summarize this file." --root .

# Run unit tests (mocked upstream, never touches live engine)
python -m unittest tools.fanout.test_fanout -v
```
