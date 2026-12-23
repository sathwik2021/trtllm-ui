# Usage guide

Everything here describes the code in this repo as of the commit that added
this file. Each claim is tagged where it matters:

- **Checked** = I ran it (control panel and lab pages in headless Chromium
  against mock servers, no GPU or Docker; tests as listed in `README.md`).
- **Read from code** = read in the source, not run end-to-end on a real GPU
  for this guide.
- **Not verified** = could not be tested in the environment this guide was
  written in. Try it and treat the first run as a test.

Contents: [1 What runs where](#1-what-runs-where) ·
[2 First run](#2-first-run) · [3 Control panel pages](#3-control-panel-pages) ·
[4 Connect another device](#4-connect-another-device) ·
[5 Autostart at logon](#5-autostart-at-logon) ·
[6 Fan-out tool](#6-fan-out-tool-toolsfanout) · [7 Inference lab](#7-inference-lab-lab) ·
[8 Where files live](#8-where-files-live) · [9 Environment variables](#9-environment-variables) ·
[10 Troubleshooting](#10-troubleshooting) · [11 Running the tests](#11-running-the-tests)

---

## 1. What runs where

| Port | What | Reachable from | How it starts |
|---|---|---|---|
| 8420 | Control panel (web UI + API) | this machine only | `python run.py` or the autostart task |
| 8000 (default; you choose per deployment) | `trtllm-serve` inside Docker, OpenAI-compatible API | this machine only, unless you set Network exposure to `0.0.0.0` | Deploy page |
| 8421 | Optional proxy listener: only `/proxy/<deployment_id>/...` | whole LAN if `TRTLLM_UI_PROXY_HOST=0.0.0.0` | `run.py`, only when that env var is set |
| 8430 | Inference lab (separate app) | this machine only | `python lab/run_lab.py` |
| 18974 | Fan-out `@fanout` HTTP provider for Continue | this machine only | `python -m tools.fanout.http_server` |
| 18973 | Fan-out capture proxy | this machine only | `python tools/fanout/capture_server.py` |

There is **no authentication anywhere**. Anything you expose to the network can
be used by anyone on that network.

Two different "hosts" appear in the Deploy form, and they are not the same
setting:

- **Internal TensorRT-LLM host** (`0.0.0.0`): the address `trtllm-serve` listens on
  *inside the container*. Leave it at `0.0.0.0`; Docker's port publishing needs it.
- **Network exposure** (`127.0.0.1` or `0.0.0.0`): which address on *your machine*
  Docker publishes the port on. This is the one that decides who can reach it.

---

## 2. First run

Requirements: Windows with Docker Desktop (WSL2 backend, GPU enabled), an NVIDIA
GPU with a working `nvidia-smi`, Python 3.11, and a Hugging Face format model
folder (a directory containing `config.json` and the weights).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run.py
```

Open <http://127.0.0.1:8420>. Order of operations that works:

1. **Settings**: by default models are read from `D:\models` and data is written
   to `D:\trtllm-ui`. Change them by editing `settings.json` in the data directory (there is no settings
   page in the UI; see section 3.10).
   Each model is one sub-folder of the model directory, e.g.
   `D:\models\Qwen2.5-1.5B-Instruct\config.json`.
2. **Diagnostics page → Run Diagnostics.** This probes `nvidia-smi` and the image's
   `trtllm-serve --help`. Until you do, precision/KV-cache options are unrestricted and
   the parallelism controls are hidden.
3. **Deploy page**: pick the model, optionally press **Run Pre-flight Check**, then **Deploy**.
4. **Deployments page**: watch the status go `starting` → `ready`. Use **Logs** to see
   `trtllm-serve` start up. First start can take minutes (weights load, CUDA graph capture).
5. **Chat** or **Benchmark** page to try it.

The first image pull of `nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc22` is large;
Docker does it on the first Deploy.

---

## 3. Control panel pages

The top bar has ten buttons. Every page reloads settings, capabilities, models and
deployments from the backend when you open it. (**Checked**: all ten pages render
without script errors; the texts below are what they show.)

### 3.1 Dashboard
Shows the panel's own address, the model and data directories, any warning that those
resolve under `C:`, whether the hardware has been probed, and a one-line list of
deployments (`id — status — port`). After a probe it also shows the GPU name, VRAM
total/free at probe time, compute capability, and a badge per precision:
`available`, `unavailable (hardware)` or `unknown`. **Run Diagnostics** jumps to page 3.10.

### 3.2 Models
A table of every sub-folder in the model directory that contains a `config.json`:
name, size on disk, architecture, path. **Deploy** on a row opens the Deploy page with
that model preselected and its name copied into "Served model name".

### 3.3 Deploy
Builds a `docker run … trtllm-serve serve …` command live in the **Generated command**
box as you edit fields. Nothing runs until you press **Deploy**.

| Field | Meaning |
|---|---|
| Model | which folder to serve (mounted read-only into the container) |
| Backend | `pytorch` (the only one verified for this image) |
| Internal TensorRT-LLM host | see section 1; leave at `0.0.0.0` |
| Host-published port | port on your machine; default `8000`. Must be free (a *stopped* deployment frees its port) |
| Network exposure | `127.0.0.1` = this machine only (recommended); `0.0.0.0` = anyone on your network |
| Served model name | the `model` string clients must send; defaults to the folder name |
| Max batch size / Max input/context length | `--max_batch_size`, `--max_seq_len` |
| Max output tokens | used only by the VRAM estimate; **not** a `trtllm-serve` flag |
| KV cache dtype | a free-text box until you probe; afterwards a list limited to what the probe confirmed |
| Free GPU memory fraction | `--free_gpu_memory_fraction`: the share of free VRAM the KV pool may take |
| Parallelism (only if the probe found more than one GPU) | tensor / pipeline / context / MoE expert parallel size, GPUs per node |
| **Expert** (collapsed section) | custom module dirs, `trust_remote_code`, "Unsafe confirmation", extra flags JSON, extra LLM API options JSON |

Notes:

- **Unsafe options.** `trust_remote_code` and custom module dirs execute code from the
  model folder. They are refused unless "Unsafe confirmation" contains exactly
  `ENABLE UNSAFE`. The same applies if you put those flags in "Extra flags JSON"
  (**Checked** by tests; this used to be bypassable).
- **Extra flags JSON** is a flat `{"flag_name": value}` object appended to the command;
  `true` adds the bare flag. **Extra LLM API options** is nested JSON written to a file and
  passed as `--config`; the form says these are unconfirmed against this exact build.
- **Run Pre-flight Check** is read-only. It reports one line per check: `model`, `docker`,
  `gpu`, `capability_manifest`, `kv_cache_dtype`, `parallelism`, `port`, `vram`, each
  pass / warn / fail, plus a VRAM estimate. The estimate is arithmetic on `config.json`
  (weights plus KV cache for the batch and context you typed). It is far below real use,
  because `trtllm-serve` sizes its KV pool from *free* memory. Treat it as a floor.
- **Deploy** starts the container, then jumps to the Deployments page.
- **If a container with the same name already exists** (same deployment id, which comes
  from the model name), the app does *not* recreate it: it starts it if stopped or reuses it if
  running. In that case the flags you just typed are **not applied**. The response carries a
  `REUSED: the requested config was NOT applied` warning and `config_applied: false`, and the
  deployment record shows the container's real flags. To change flags, press **Stop** on the
  Deployments page first (that removes the container), then Deploy again.

### 3.4 Deployments
One card per deployment: id, status, reason, port, and two buttons.

- Status values you will see: `starting`, `ready` (answering `/health`), `running`
  (container up, not yet answering), `error`, `stopped`, `exited`, `not-found`.
- **Logs** opens a live `docker logs -f` stream (last 2000 lines first). Navigating away
  from the page does not close that stream in the UI code, so open Logs only when you need it.
- **Stop** runs `docker stop` then `docker rm`. The container is removed, not paused. The
  status becomes `stopped` and the port is free again. If Docker refuses, you get an HTTP 500 with
  Docker's message; the status is not changed to `stopped`.
- The deployment **id** shown here (for example `qwen2-5-1-5b-instruct`) is what you put in
  proxy URLs in section 4.

Deployments use `--restart unless-stopped`: after a reboot Docker brings running ones back by
itself. A deployment you stopped with **Stop** does not come back.

### 3.5 Benchmark
Runs a load test against a `running`/`ready` deployment, one job at a time.

| Field | Meaning |
|---|---|
| Deployment | the target |
| Request count (20) | total requests |
| Concurrency (1) | requests in flight at once |
| Max tokens per request (256) | cap on each reply |
| Prompt | blank uses a built-in default prompt |

Press **Run Benchmark**; the page polls every 2 s and shows the result when done. A result lists
wall time, throughput (completion tokens ÷ wall time), OK/failed counts, latency min/avg/p50/p95/max
and GPU utilization and memory (min/avg/max from samples taken during the run). **Past runs** lists saved
results with View and Delete; each is a JSON file in `<data_dir>\benchmarks\`.

How to use it honestly:

- Throughput on this machine varied by 50% or more between identical runs at other times
  (see `WRITEUP.md`). One run proves nothing; repeat and compare medians.
- Replies are truncated at max tokens and the reported throughput counts the tokens the server
  reports. If the server omits usage, the report says so (`requests_no_usage`) instead of
  silently using zero.
- A report has `status`: `ok`, `partial` (some requests failed) or `error` (all failed), and a
  `warnings` list. The simple page shows the counts; the full set is in the JSON file / `GET /api/benchmarks/<id>`.
- The UI has no warm-up option; the API (`POST /api/benchmarks`) accepts `deployment_id` instead of
  host/port, and `request_timeout`.
- For automated, statistically compared sweeps use `backend/build_sweep.py` (it redeploys variants
  itself; read the file header before running it, it takes a long time and restarts your container).
  Its ranking uses an exact Mann-Whitney test and tells you when n is too small to ever reach p < 0.05.

### 3.6 Live Monitor
Three panels, all live:

1. **GPU**: utilization %, VRAM used/total, temperature, power draw for each GPU, two colored bars and a
   sparkline of the last 60 samples (about two minutes). Data comes from `nvidia-smi` every 2 s over
   `/api/gpu/stream`. If `nvidia-smi` fails you see `GPU unreachable: …`.
2. **Requests by client**: per client IP, total requests, requests active right now, last seen.
   **It only counts traffic that goes through this app's proxy** (`/proxy/<id>/...` on port 8420, or on the
   8421 listener). A client talking directly to the deployment's own port (for example `127.0.0.1:8000`)
   is invisible here. See section 4 for why LAN clients appear with their real IP only via port 8421.
3. **Raw samples**: the last 60 text lines, newest first.

The stream is closed when you leave the page.

### 3.7 Chat
A one-shot test box: choose a running deployment, type a message, set temperature / top-p / max tokens,
press **Send**. The reply is printed as raw JSON with the round-trip latency.

It sends the request **from your browser directly to `http://127.0.0.1:<port>/v1/chat/completions`**
(not through the proxy, so it is not counted in Live Monitor). It does not send a `model` field.
**Not verified:** whether `trtllm-serve` allows that cross-origin browser request (port 8420 → 8000). If the box
shows `Failed to fetch`, the browser blocked it; use `curl.exe` instead:

```powershell
curl.exe http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{\"model\":\"Qwen2.5-1.5B-Instruct\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"max_tokens\":64}'
```

### 3.8 Storage
Raw JSON: used/free space of the C: and D: drives, sizes in bytes of the model, logs and profiles folders, any path warnings, and
`docker_system_df`. That last field is **not live**: it is the second command recorded in the last capability probe, or `null` if
you have not probed yet.

### 3.9 Profiles
Named copies of the **Deploy form**.

- **Save:** open Deploy, set it up, go to Profiles, type a name, press **Save current Deploy form**.
  It saves the form as you left it. Names are reduced to letters, digits, `_ . -` (a space becomes `_`).
  The "Unsafe confirmation" text is **never saved**; you must type it again after loading.
- **Load:** switches to the Deploy page and fills the form. If the profile's model is no longer in the model
  folder, you get a message and the first model stays selected.
- **Delete:** removes the file.
- Files live in `<data_dir>\profiles\<name>.json`.

(**Checked** in headless Chromium: save, load, and that `unsafe_ack` is stored as `null`. Before this
commit Save and Load were placeholders that only showed an alert.)

### 3.10 Diagnostics
**Run Diagnostics** starts the capability probe: it runs `nvidia-smi` and
`trtllm-serve --help` inside the image and records the output. The page says "Probe started. Refresh in a few seconds"
and re-reads the result after 5 s; if the probe is slower, open the page again. Each command is shown with its
exit code; expand one to see its output.

Probe results are saved only when complete (GPUs found *and* serve flags parsed). An incomplete probe is shown but not
saved, so a bad run (Docker not ready) cannot poison later checks.

There is no Settings page. The directories and image come from `<data_dir>\settings.json` (fields `model_dir`, `data_dir`,
`profiles_dir`, `logs_dir`, `docker_image`, `host`, `port_range_start`; see `backend/settings.py`). Edit that file while the app is
stopped, or use `PUT /api/settings` with the same fields. `TRTLLM_UI_DATA_DIR` chooses which data directory is read first.

---

## 4. Connect another device

Two separate things people mean by this:

### 4.1 Another device **using the model** (phone, second laptop, Continue on another PC)
Choose one.

**Option A, recommended: the proxy listener on port 8421.** Counts each client by its real IP in Live Monitor, and the control
panel itself stays private.

1. On the server laptop, find its LAN address: `ipconfig` → "IPv4 Address" of your Wi-Fi/Ethernet adapter, say `192.168.1.50`.
2. Allow the port through Windows Firewall (elevated PowerShell; `Private` assumes your Wi-Fi is set to a private network):

   ```powershell
   New-NetFirewallRule -DisplayName "trtllm-ui proxy 8421" -Direction Inbound -Protocol TCP -LocalPort 8421 -Action Allow -Profile Private
   ```
3. Start the app with the listener enabled:

   ```powershell
   $env:TRTLLM_UI_PROXY_HOST = "0.0.0.0"
   .venv\Scripts\python.exe run.py
   ```

   You should see `[proxy] listening on 0.0.0.0:8421`. Optional: `TRTLLM_UI_PROXY_PORT` changes the port.
   For the **autostart** task, set the variable for your user instead and restart the task
   (**Not verified** that Task Scheduler picks the new value up without a logoff/logon; check for the `[proxy]` line, which you cannot see because output is not logged, or test from the other device):

   ```powershell
   setx TRTLLM_UI_PROXY_HOST 0.0.0.0
   Stop-ScheduledTask -TaskName trtllm-ui-autostart ; Start-ScheduledTask -TaskName trtllm-ui-autostart
   ```
4. Make sure a deployment is `ready` and note its **id** (Deployments page).
5. From the other device:

   ```bash
   curl http://192.168.1.50:8421/proxy/<deployment_id>/v1/models
   curl http://192.168.1.50:8421/proxy/<deployment_id>/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model":"Qwen2.5-1.5B-Instruct","messages":[{"role":"user","content":"Hi"}],"max_tokens":64}'
   ```
   Any OpenAI-compatible client works with base URL `http://192.168.1.50:8421/proxy/<deployment_id>/v1` and any API key string.
6. Open **Live Monitor** on the server: the other device appears in "Requests by client" with its own IP.

Continue on the other device (`~/.continue/config.yaml`):

```yaml
models:
  - name: Local TRT-LLM
    provider: openai
    model: Qwen2.5-1.5B-Instruct          # = the deployment's served model name
    apiBase: http://192.168.1.50:8421/proxy/<deployment_id>/v1
    apiKey: none
```

**Option B: publish the model port itself.** In Deploy set **Network exposure** to `0.0.0.0`, open that port in the firewall the
same way, and use `http://192.168.1.50:8000/v1` as the base URL. Simpler, but the control panel does not see these clients
properly: Docker NATs them, so they all appear as one gateway address if they appear at all, and the proxy is bypassed.

Limits to know:

- No authentication, no TLS. Use only on a network you trust. Anyone who can reach port 8421 (or the published port) can use the GPU.
- The proxy forwards `GET/POST/PUT/DELETE` to the deployment. It does not enforce concurrency limits; one slow generation
  occupies the GPU for everyone.
- The Windows machine must be awake. Sleep or hibernate stops the server.
- **Not verified** by me on a real second device. The proxy and per-IP counting are covered by unit tests with mocked upstreams.

### 4.2 Another device **viewing the control panel** (port 8420)
Not supported directly. The panel binds `127.0.0.1` only, and its guard returns HTTP 403 for any other `Host` header or
cross-origin write. That is deliberate: the panel can start and stop containers and has no login.

If you need it remotely, forward the port instead of exposing it. From the other computer (**Not verified**; needs an SSH server
on the laptop):

```bash
ssh -L 8420:127.0.0.1:8420 youruser@192.168.1.50
# then open http://127.0.0.1:8420 on that computer
```

or use Remote Desktop to the laptop. `TRTLLM_UI_ALLOWED_HOSTS` only adds extra accepted `Host` names (for example for a
tunnel); it does not change the loopback bind.

---

## 5. Autostart at logon

`scripts/install-autostart.ps1` registers a Scheduled Task `trtllm-ui-autostart` that runs
`.venv\Scripts\python.exe run.py` 30 seconds after you log on, restarting up to 3 times if it dies.

```powershell
# elevated (Administrator) PowerShell, in the repo folder
powershell -ExecutionPolicy Bypass -File .\scripts\install-autostart.ps1
Start-ScheduledTask -TaskName trtllm-ui-autostart      # test without rebooting
Invoke-WebRequest http://127.0.0.1:8420 -UseBasicParsing
```

Remove with `powershell -ExecutionPolicy Bypass -File .\scripts\uninstall-autostart.ps1` (also elevated). Removing the task does
not stop a running app or any container.

Facts from the project's own test (`scripts/PHASE1_STATUS.md`, 2026-08-29, real machine): both scripts need an elevated session
and `-ExecutionPolicy Bypass`; the installed task runs with limited rights as your user.

Known limitations (read from the script): it runs `python.exe`, so a console window is created and nothing is written to a log
file; the interpreter path is fixed when you install (re-run the script if you move or rebuild `.venv`); the task needs every
package in `requirements.txt` present in that `.venv` (a missing `httpx` made it fail silently once). The reboot procedure is in
`scripts/REBOOT_TEST_CHECKLIST.md`.

To check what it is doing: `Get-ScheduledTask -TaskName trtllm-ui-autostart | Select State`, and
`netstat -ano | findstr :8420`.

---

## 6. Fan-out tool (`tools/fanout`)

Sends one request per file concurrently so the GPU's idle capacity is used. Measured: about 4.55× aggregate throughput for 24 small
independent files at 8-way concurrency (details and caveats in `WRITEUP.md`); about 1.7× for large files because of the token cap. It
is a batch tool for the terminal. It does not speed up ordinary Continue chat.

Install its extra dependencies: `pip install -r tools/fanout/requirements.txt` (`httpx`, `mcp>=1.28,<2`).

### 6.1 Command line
Run from the repo root with a deployment up on port 8000:

```powershell
# a few named files
python -m tools.fanout run.py backend/main.py -i "Summarize each file in 2 sentences."
# a glob; one output file per input, written to a scratch folder outside the tree
python -m tools.fanout --glob "frontend/*" -i "Summarize this file." --root .
# choose where results go; --force replaces only files this tool itself wrote
python -m tools.fanout --glob "docs/*.md" -i "Summarize." --out-dir D:\fanout_out
```

| Flag | Meaning (default) |
|---|---|
| `paths…` or `--glob/-g` | files to analyze (one or the other) |
| `--instruction/-i` | the prompt, required |
| `--root` | workspace root; files outside it are refused (cwd) |
| `--out-dir`, `--force` | batch output folder (fresh temp folder); overwrite own outputs |
| `--base-url` / `--port` / `--via-proxy ID` | `http://127.0.0.1:8000/v1` / 8000 / route via `http://127.0.0.1:8420/proxy/ID/v1` so it shows in Live Monitor |
| `--model` | served model name (`Qwen2.5-1.5B-Instruct`) |
| `--max-concurrency` (8), `--max-paths` (16), `--max-tokens` (256) | concurrency, max files per call, reply cap |
| `--per-file-token-cap` (4000), `--max-inflight-tokens` (10000 gate-weighted) | truncation per file, admission cap |
| `--retries` (2), `--no-keepalive` | connection-level retry and pooling |

Safety behaviour: a deny-list blocks secrets (`.env`, keys and similar); outputs are `<file>.fanout.md` with a marker
line and the tool refuses to overwrite inputs; file contents are wrapped so instructions inside a file are treated as data. About one
summary in five can end with `[cut off at max_tokens]`.

The token cap (`DEFAULT_MAX_INFLIGHT_TOKENS`, about 8.4k real prompt tokens) is a conservative guess, not a proven threshold; one
engine death is recorded in the local logs with cause unknown.

### 6.2 `@fanout` inside Continue
```powershell
$env:FANOUT_ROOT = "D:\Documents\trtllm-ui"
python -m tools.fanout.http_server          # listens on 127.0.0.1:18974
```
Continue `config.yaml`:

```yaml
context:
  - provider: http
    name: fanout
    params:
      url: "http://127.0.0.1:18974/"
```
In chat: `@fanout README.md backend/main.py what does each file do?`. Optional `FANOUT_HTTP_SECRET` adds a required
`X-Fanout-Secret` header. Other variables: `FANOUT_BASE_URL`, `FANOUT_MODEL`. **Not tested inside the IDE UI end to end**
(documented in `WRITEUP.md`); with the 1.5B model, Continue's agent does not reliably choose the tool by itself, so type `@fanout` explicitly.

### 6.3 MCP server
`python -m tools.fanout.mcp_server` (stdio) exposes `analyze_files(paths, instruction)`. `FANOUT_ROOT` is mandatory in its
`env` block; without it the tool refuses. The 1.5B model chose this tool correctly in only 13 of 16 held-out prompts with 2 of 16
false calls on negatives (`WRITEUP.md`), so prefer the CLI or `@fanout`.

### 6.4 Other scripts
`bench.py`, `run_h3_bench.py` (repo root), `ladder.py`, `drop_probe.py`, `f1_probe.py` are measurement scripts used for the write-up. They send
real load to your engine (`ladder.py` and `drop_probe.py` can stress it hard, and one engine death has been recorded). Read the
docstring of each before running, and keep the engine container name/port in the script constants in line with your setup.
`capture_server.py --port 18973 --upstream http://127.0.0.1:8000` records what a client sends.

---

## 7. Inference lab (`lab/`)

A separate measurement app with its own page. Needs `pip install -r lab/requirements-lab.txt`.

```powershell
cd lab
python run_lab.py --base-url http://127.0.0.1:8000 --container trtllm-ui-qwen2-5-1-5b-instruct
```
Open <http://127.0.0.1:8430/lab>. Run one test at a time (the lab refuses a second). Close other GPU programs while measuring.
(**Checked** in headless Chromium against the bundled mock server: all five tabs render without script errors and a probe run completes and
appears in History. Real-server runs by the author, such as the `rate_ab` single-stream measurement quoted in `WRITEUP.md`, are not
re-created here.)

Tabs:

- **Tests**: six tests, each with a "How to read the result" box. Set the **label** at the top before running: the lab cannot change
  the server's flags, so for an A/B comparison you relaunch the server, change the label, and rerun the same test.
  1. *Server & engine probe* (seconds): `/health`, `/v1/models`, engine stats endpoints, GPU power limit and throttle reasons, KV pool size from the container log.
  2. *Tool-calling probe* (~1 min): does the model emit tool calls, does the server parse them.
  3. *Per-stream speed vs concurrency* (~3-6 min, randomized order).
  4. *Prefill scaling* (~4-8 min).
  5. *KV prefix reuse* (~1-2 min).
  6. *Fan-out wall-clock, sequential vs concurrent* (~8-10 min).
  Each concurrency level is capped at 64.
- **Live run**: progress counters, events, current step, then the result with a validity verdict. A run with more than 10% failed requests is marked invalid.
- **Capture client traffic**: a logging proxy at `http://127.0.0.1:8430/api/lab/proxy/v1`. Point Continue's `apiBase` there (the tab shows a ready
  `config.yaml`) to see exactly what it sends, including whether requests overlap.
- **History & compare**: saved runs (JSON on disk); pick two sample sets and get an exact Mann-Whitney comparison with effect size and a bootstrap interval.
- **Setup**: server URL, model name (Detect button), container name, capture upstream, timeouts, engine-stats polling (leave off unless the
  server exposes iteration stats), API key, extra JSON merged into every request, free-text notes about how the server was launched.

Statistics are checked against scipy in `lab/test_lab_stats.py`. Whether `/metrics` iteration stats and the `qwen3` tool parser work on your
build are questions the lab is built to answer; they are not answered in this repo.

Mounting the lab inside the control panel (`app.include_router(lab_router)`) is described in `lab/README.md`; it is not wired in by default.

---

## 8. Where files live

| What | Path |
|---|---|
| Model folders | `settings.model_dir` (default `D:\models`) |
| Settings | `<data_dir>\settings.json` (default data dir `D:\trtllm-ui`) |
| Capability probe result | `<data_dir>\capability_manifest_*.json` |
| Benchmark results | `<data_dir>\benchmarks\<id>.json` |
| Profiles | `<data_dir>\profiles\<name>.json` |
| Extra LLM API option files | `<data_dir>\llm_api_options\<deployment_id>.yaml` |
| Sweep results | `backend\sweep_results\*.json` |
| Lab runs | `lab\lab_data\` (git-ignored; set `TRTLAB_DATA` to move) |
| Fan-out run log | `tools\fanout\runs.jsonl` (git-ignored) |
| Fan-out batch output | a `fanout_batch_<hex>` folder in the system temp directory unless `--out-dir` is given |
| H3 benchmark result | `tests\results\h3_rerun_20261203_154014.json` (the only committed raw result) |

---

## 9. Environment variables

| Variable | Used by | Effect |
|---|---|---|
| `TRTLLM_UI_DATA_DIR` | control panel | where to look for `settings.json` first |
| `TRTLLM_UI_PROXY_HOST` / `TRTLLM_UI_PROXY_PORT` | `run.py` | enable the LAN proxy listener (port default 8421) |
| `TRTLLM_UI_ALLOWED_HOSTS` | control panel | extra accepted `Host` names, comma-separated |
| `FANOUT_ROOT` | MCP and HTTP servers | workspace root (required) |
| `FANOUT_BASE_URL`, `FANOUT_MODEL` | MCP and HTTP servers | engine URL and model name |
| `FANOUT_HTTP_SECRET` | HTTP provider | require the `X-Fanout-Secret` header |
| `FANOUT_MAX_INFLIGHT_TOKENS`, `FANOUT_LOG` | fan-out core | admission cap, run-log path |
| `TRTLAB_DATA` | lab | lab data directory |

---

## 10. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Autostart task runs but port 8420 never opens | `.venv` is missing a package. Run `.venv\Scripts\python.exe run.py` by hand and read the error. `httpx` was the one that was missing. |
| `403 {"detail":"host not allowed"}` | You opened the panel via a name or IP other than `127.0.0.1`/`localhost`. Use those, or add the name to `TRTLLM_UI_ALLOWED_HOSTS` (the bind is still loopback only). |
| `403 cross-origin request refused` | A browser page on another origin tried to change state. Expected for attacks; for your own tools, send no `Origin` header (curl does not). |
| Deploy says it **REUSED** a container and the flags did not change | See 3.3. Stop first, then Deploy. |
| "port … in use" in pre-flight | Another running/starting deployment, or any other program, holds it. Pick another port or stop it. |
| Dashboard shows "Not yet probed" | Run Diagnostics (3.10). |
| Live Monitor: `GPU unreachable` | `nvidia-smi` is not on the PATH of the process running the app, or Docker/WSL GPU is not up yet after boot; wait and reopen the page. |
| Chat box prints `Failed to fetch` | See 3.7; use `curl.exe`. |
| Other device gets "connection refused/timed out" | App started without `TRTLLM_UI_PROXY_HOST`; Windows Firewall rule missing; wrong network profile (Public blocks it); laptop asleep. |
| Other device appears as the same IP or not at all | It is hitting the deployment's own port, not 8421. Use the `/proxy/<id>/` URL. |
| Benchmark result has `status: partial` or `error` | Some or all requests failed; open the JSON for the first error. |
| Throughput differs a lot between identical runs | Normal on this laptop (see `WRITEUP.md`). Repeat and use medians. |
| Fan-out: `engine_dead` | The engine stopped answering during the batch. Check `docker logs`; restart the deployment. |
| `test_49` fails on Linux | Windows-only path in that test; passes on Windows. |

---

## 11. Running the tests

Counts and commands are in the Verification table of `README.md`. Quick version, from the repo root with the venv that has
`requirements.txt`, `tools/fanout/requirements.txt` and `pytest` installed:

```powershell
python -m unittest discover -s backend
python -m unittest tools.fanout.test_fanout tools.fanout.test_hardening tools.fanout.test_hardening2
python -m unittest discover -s tests -p "test_*.py"
cd lab ; python -m pytest -q ; cd ..
```

`.venv` as created by section 2 does not contain `mcp` or `pytest`, so those suites need a different environment (the author used a conda
base interpreter). The control-panel tests that use `fastapi.testclient` print a deprecation warning about `httpx2` with starlette 1.x;
they still pass.
