> See [USAGE.md](USAGE.md) for how to operate every page, connect other devices and run the tools, and [WRITEUP.md](WRITEUP.md) for the measured write-up of fan-out results, the overwrite incident, and limits.

# TensorRT-LLM Local Control Panel

A localhost-only web app for running and operating TensorRT-LLM on a
single consumer GPU: deploy a model, benchmark it under load, tune its
config against real measurements, and have it survive a reboot without
any manual steps. Built and validated end-to-end on an RTX 3050 Laptop
(6GB) serving Qwen2.5-1.5B-Instruct via `nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc22`.

FastAPI backend, vanilla JS frontend, no build step, no database (JSON
files on disk). Test counts are in "Verification status" below.

## What it does

- **Deploy** an HF-format model checkpoint straight into a Docker
  container running `trtllm-serve`: create a new container if none
  exists, `docker start` an existing stopped one, or reuse one that is
  already running (it never re-runs `docker run` into a name collision).
  When an existing container is reused, its original flags stay in
  force: the deployment record shows the container's actual config,
  `config_applied` is `false`, and a `REUSED: the requested config was
  NOT applied` warning is returned. Stop the container first to apply a
  different config. A stopped deployment frees its port.
- **Survive a reboot with zero manual steps**: deployments use
  `--restart unless-stopped`, so Docker brings the container back on its
  own; a Windows Scheduled Task brings the app itself back at logon;
  and the app self-heals its own view of what's running (via
  `docker inspect`, not memory) if it ever misses a container at
  startup. Verified against a real cold boot, not just unit tests —
  see `scripts/PHASE1_STATUS.md`.
- **Probe real hardware capability before offering it in the UI**: runs
  `nvidia-smi` and the image's own `trtllm-serve --help` output, then
  derives what's actually usable — FP8/NVFP4 are hardware-excluded
  below Ada Lovelace/Blackwell and are omitted from the UI entirely,
  not just shown disabled. Every capability is labeled with how
  confident the app actually is in it (`confirmed` vs
  `hardware_only, needs runtime testing`), not asserted as fact.
- **Pre-flight check a deployment before touching Docker**: model
  exists, Docker/GPU reachable, requested precision/KV-cache dtype and
  parallelism are within what the probed capability manifest supports,
  port is free, and a VRAM estimate (real KV-cache math from the
  model's own `config.json` — heads, layers, hidden size — not a flat
  guess) against currently-free GPU memory.
- **Benchmark a running deployment**: fixed request count and target
  tokens, concurrency sweep, wall-clock throughput, p50/p95 latency,
  and GPU utilization/VRAM sampled for the duration of the run — same
  methodology end-to-end so results are comparable across configs.
- **Automated, statistically-aware config tuning**
  (`backend/build_sweep.py`): runs a config-variant sweep unattended —
  redeploys, waits for readiness, benchmarks, repeats each variant
  multiple times — and ranks results by median with an exact Mann-Whitney U
  test against baseline (exact permutation for n1+n2 <= 20), because
  this project measured 50%+ run-to-run throughput noise with no config
  change. With fewer than 4 runs per arm a result cannot reach p < 0.05
  (3 vs 3 can reach at best p = 0.10), and the ranking says so.
- **A from-evidence decision on whether engine-build is worth
  pursuing** (`PHASE5_STATUS.md`): checked GPU hardware exclusions,
  confirmed the deployment is compute-saturated (97-98% GPU utilization
  from concurrency 250 onward) via real benchmark data, ran the config
  sweep above to confirm no lever closes a meaningful gap, and checked
  current upstream release notes directly rather than trusting
  documentation that might lag behind. Conclusion: don't pursue it, and
  the evidence is in `PHASE5_STATUS.md`.

## Important binding distinction

Four network bindings are in play, and they are intentionally
different from each other:

1. FastAPI/uvicorn binds `127.0.0.1:8420` on the host — the control
   panel itself is never reachable off this machine.
2. Docker publishes each deployment's serving port as
   `<publish_host>:<port>:<port>`, defaulting to `127.0.0.1` (loopback
   only). Setting `publish_host` to `0.0.0.0` opts a specific
   deployment into being reachable from other devices on the LAN — the
   app surfaces an explicit warning when you do this, since there's no
   authentication anywhere in this stack.
3. TensorRT-LLM receives `--host 0.0.0.0` *inside* the container. This
   is correct and intentional — it's what lets Docker's own port
   publishing (point 2) work at all — and is not the same setting as
   point 2.

4. Optional standalone proxy listener (off by default): set
   `TRTLLM_UI_PROXY_HOST=0.0.0.0` (and optionally `TRTLLM_UI_PROXY_PORT`,
   default 8421) before `python run.py`. It serves ONLY
   `/proxy/<deployment_id>/...`, in the same process so the per-client
   tracker counts real LAN IPs, without exposing the control panel itself.
   The control panel additionally refuses foreign `Host` headers (DNS
   rebinding) and cross-origin state-changing requests (CSRF); add a LAN
   hostname with `TRTLLM_UI_ALLOWED_HOSTS` if you ever need one.

No authentication is included anywhere. Don't set `publish_host` to
anything but loopback unless you understand and accept that trade-off.

## Install

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run.py
```

WSL:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py
```

Open `http://127.0.0.1:8420`.

To have the app start itself automatically at Windows logon, see
`scripts/install-autostart.ps1` and `scripts/REBOOT_TEST_CHECKLIST.md`.
The task runs `.venv\Scripts\python.exe run.py`, so every package in
`requirements.txt` (including `httpx`) must be installed in `.venv`.
Run the install and uninstall scripts from an elevated PowerShell with
`-ExecutionPolicy Bypass` (both were required on the real machine, see
`scripts/PHASE1_STATUS.md`). Known limitations of the install script (read
from the script, not changed): the task runs `python.exe` (a console
window, not `pythonw.exe`), output is not redirected to a log, the venv
path is fixed at install time, and the principal is `$env:USERNAME` (not
tested on domain accounts).

## Storage

Default model directory: `D:\models` (`/mnt/d/models` under WSL).

Application data (capability manifests, benchmark results, deployment
profiles): `D:\trtllm-ui` (`/mnt/d/trtllm-ui` under WSL).

The app warns if configured application paths resolve to `C:`.

## API surface

28 routes (including the static index and the `/proxy/...` passthrough) across settings, capability probing, model discovery,
deployment lifecycle (deploy / preflight / status / stop / logs /
generated-command), live GPU polling, benchmarking (start / status /
list / get / delete), and named config profiles. See `backend/main.py`
for the full route table.

## Scope

**In:** capability-driven deployment (precision/KV-cache/parallelism
gated on actually-detected hardware), VRAM pre-flight estimation,
Docker lifecycle with reboot persistence, live GPU monitoring, log
streaming, load benchmarking with GPU sampling, an automated
statistical config-tuning sweep, named deployment profiles.

**Out, on purpose:** HuggingFace downloads (bring your own local
checkpoint), TensorRT engine building (investigated and explicitly
rejected for this hardware/model/release combination — see
`PHASE5_STATUS.md`, not an oversight), quantization tooling beyond what
`trtllm-serve` exposes natively, authentication (localhost-only by
design).

## Status / process docs

Each project phase closed out with a written status doc rather than
just a commit message, including what was actually tested vs. merely
implemented, and — for the reboot-persistence and engine-build
questions specifically — real evidence with file paths, not narrated
claims:

- `scripts/PHASE1_STATUS.md` — Docker/app reboot persistence, closed
  out against a real cold boot.
- `scripts/REBOOT_TEST_CHECKLIST.md` — the manual verification
  procedure used for the above.
- `PHASE5_STATUS.md` — the engine-build investigation and decision.

## Verification status

Deployment, benchmarking, and reboot-persistence have all been run
against real hardware (RTX 3050 Laptop, Windows 11 + Docker Desktop +
WSL2). Automated suites use mocked `docker`/`nvidia-smi`/HTTP upstreams.
Counts at commit time (2026-12-23, all passing on Windows):

| Suite | Command | Tests |
|---|---|---|
| backend | `python -m unittest discover -s backend` | 114 |
| tools.fanout | `python -m unittest tools.fanout.test_fanout tools.fanout.test_hardening tools.fanout.test_hardening2` | 65 |
| tests/ | `python -m unittest discover -s tests -p "test_*.py"` | 7 |
| lab | `cd lab; python -m pytest -q` | 33 |

`tools.fanout` needs `mcp>=1.28,<2` and `httpx`; lab needs `pytest`
(`scipy` for the stats cross-check). `test_49` in the fanout suite uses
a Windows-only path and fails on Linux.

## Concurrent Multi-File Fan-out (`tools/fanout/`) & Measured Limits

Batch of 24 small independent files, direct to the engine, 8-way: **~4.55×
aggregate throughput**, **~4.6× wall time** (`n=5`). Large files are
cap-limited to **~1.7×** (`1.67×` in the pre-incident 8-file bench under
the cap). Continue cannot dispatch parallel requests by itself. See
[`tools/fanout/README.md`](tools/fanout/README.md) and
[`tools/fanout/G_DESIGN.md`](tools/fanout/G_DESIGN.md) for full details.

- **Clean H3 rerun (`tests/results/h3_rerun_20261203_154014.json`)** across
  24 frozen small files (SHA-256 verified pre/post every run, `max_tokens=256`,
  per-file nonces, 1 discarded warmup per arm + `n=5` alternating pairs):
  - `c=1`: median **`35.37 tok/s`** (wall `90.05–94.45s`, `effective_concurrency` `0.9989–0.9991`, `length` rate `22.5%`, mean output `136.5` tokens; pre-run sequential `c=1` median `36.02 tok/s`).
  - `c=8`: median **`160.95 tok/s`** (wall `18.83–20.15s`, real sweep-line overlap peak `8` on 5/5 runs, `effective_concurrency` `6.20–6.55`, `length` rate `19.2%`, mean output `132.2` tokens).
  - **Ratio `c8 / c1 = 4.55×`** (Mann-Whitney `U = 25.0`, one-sided exact `p = 0.00397`, **PASS**). The `~35–36 tok/s` `c=1` baseline reflects **shorter outputs** (`~136` tokens avg vs 256-token tests, making prefill a larger share of `agg_tok_s`), consistent with the pre-run `c=1` check. About **1 in 5 summaries** (`19–22%`) hit `max_tokens=256` and arrive cut off (`[cut off at max_tokens]`).
  - **Heartbeat (`1s GET /v1/models`)**: `665` samples, `max_gap_s = 1.039s`, `0` errors.
- **In-flight token cap (real tokens)**: `_TokenGate` (`DEFAULT_MAX_INFLIGHT_TOKENS = 10000` gate-weighted) admits about **8.4k real prompt tokens**. The local run log records one engine death (8 large prompts in flight, cause unknown), and a ~26.2k-token probe survived, so no in-flight token threshold is demonstrated and the cap is a conservative guess (`estimate_prompt_tokens` calibrated at `3.85` chars/token + `28` template tokens × `1.2` safety factor; 24-file dry ratio `1.0035`).
- **Host stalls & throughput swings**: Back-to-back runs show `50%+` swings and occasional host stalls; runners use a 1s `/v1/models` heartbeat to separate host freezes from slow inference.
- **Unreliable tool selection at 1.5B**: Continue Agent trials (`F1_DESIGN.md`, `G_DESIGN.md`) showed `Qwen2.5-1.5B-Instruct` does not reliably select MCP `analyze_files` over `read_file`; use deterministic CLI `--glob` or explicit `@fanout`.
- **Batch-writer incident (`2026-10-20`) & fix**: Earlier `cli.run_batch` overwrote 24 input files in place (`runs.jsonl` `1245–1307`, invalidating earlier `h3_bench_202610*.json` runs). Fixed with `<relpath>.fanout.md` outputs, `<!-- fanout-output -->` ownership markers, external temp scratch `--out-dir` default, root/input-collision refusal, guarded `--force`, and SHA-256 regression tests (`TestBatchWriterSafety`).
- **Untested / partial**:
  - Summary quality beyond spot checks.
  - Live VS Code IDE UI click-through for `@fanout` (`G-C` never ran beyond an `n=3` confounded pilot). On `slow60` timeout: Continue `2.0.0` (`HttpContextProvider` -> `fetchwithRequestOptions` -> `getAgentOptions`) defaults to a `7,200s` (2-hour) `http.Agent` timeout with no shorter webview RPC timeout, and a live `FANOUT_HTTP_DELAY_S=60` smoke against `http_server` + `trtllm-serve` with that Node agent returned `200 OK` in `61.31s`.