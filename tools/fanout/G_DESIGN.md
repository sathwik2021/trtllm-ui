# G pre-registration (tool-on vs tool-off in real Continue)

Status: **pre-registered before any G data exists.** Amendments are allowed
only before data collection and must be recorded here with a date.
Amended 2026-10-10 (streams decided, invalid-trial rule, arm toggle,
blind quality scoring, decision order) - still zero trials run.
Amended 2026-10-10 after the F capture (see below): the tap now runs with
`--strip-fields parallel_tool_calls`; still zero G trials run.
**Superseded 2026-10-10 by G-C below** (after F1/F-B): G-A is retired
(model-driven selection fails the bar, F1), G-B is shelved (passes offline
when the tool is named, but stays a narrow claim). G-C is the shipped-path
study. Zero G trials of any kind have run.

## G-C pre-registration (deterministic @fanout vs native agent; frozen 2026-10-10, zero trials)

The shipped path is the **Continue HTTP context provider**
(`provider: http` -> `tools/fanout/http_server.py`): the user types
`@fanout <files> <question>`, the server runs the fan-out, one context item
comes back, and the model answers in a single turn. No tool calling.

- **Arms** (same 3 files - the size-safe trio **README.md,
  backend/main.py, backend/gpu_monitor.py**, ~12.3 KB total (~5.1k real
  tokens; the earlier deployment_manager.py pick was ~32 KB alone and is
  dropped under the size rule below) - and the same question every trial;
  **Agent mode in both arms**, MCP `fanout_analyze_files` tool Excluded
  in both arms - see amendment 1 below):
  - **@fanout**: user message contains the `@fanout ...` mention (provider
    POSTs to the local endpoint; fan-out runs; context injected; one model
    turn answers).
  - **native**: Agent mode without the mention - the model's own flow
    (read_file xN plus the final answer; one model turn per read); the
    question still names the three files (amendment 2).
- **Order**: alternating blocks `@fanout @fanout native native` repeating;
  n=5/arm look 1 (U >= 22), extend to n=10/arm (U >= 76) - the Pocock
  two-look thresholds frozen earlier. CLI supplementary stream unchanged.
- **Same rules as before**: new chat per trial; unique first-line
  `Run ID: <nonce>` (the provider forwards fullInput, so the nonce reaches
  the fan-out instruction and misses prefix cache symmetrically); void only
  on container restart/dead engine per StartedAt + tap, never on outcome;
  ITT; **model turns and error turns reported** per session (hallucinated
  tool calls and retries count as error turns).
- **Fairness claim (frozen)**: G-C compares @fanout against the *actual*
  native flow with this 1.5B model - including its hallucinated tool
  calls, extra turns, and retries - not an ideal native flow. Native
  failures count as native slowness.
- **Information difference (frozen)**: @fanout feeds the final answer
  summaries of summaries; native feeds raw file text. Speed alone is not a
  win if depth drops - hence the mechanical quality gate below.

## G-C timing (amended 2026-10-10 before any trial - blocking fix)

Continue calls the HTTP provider *before* the chat request reaches the
tap, so in the @fanout arm the fan-out (~5-14 s) is invisible to
"first tap request -> last response end". That definition would bias the
result toward @fanout and is **replaced**:

- **@fanout wall** = last tap response `t_end` of the trial
  **minus the provider request-received timestamp** (`t_received`, logged
  by http_server per request; same machine, same clock; within
  milliseconds of the user's send).
- **native wall** = last tap response `t_end` **minus the first tap
  request `t_start`** (excludes only Continue's tiny pre-request work - a
  small bias *against* @fanout, i.e. the conservative direction; stated
  here as frozen).
- **Duplicate-provider rule**: exactly one provider request per @fanout
  trial is expected. The provider logs one metadata JSONL record per
  request (`tests/results/fanout_provider.jsonl`: t_received, t_end,
  nonce from fullInput, n_paths, status, duration - no content). Trials
  with != 1 provider record are counted and reported as duplicates or
  misses; they stay in ITT.

## G-C frozen guards (amended 2026-10-10 before any trial)

- **Size rule**: the trio stays under ~7k real tokens. If any trial's
  request `prompt_tokens` exceeds **8 000**, record the trial and **stop
  before continuing** (unexplored 8.4k-22.7k zone; no engine death on
  watch).
- **Restart budget: 1** (unused). If the engine dies, stop and ask - do
  not restart unasked.
- **Quality scoring (mechanical, frozen; replaces "blind quality
  scoring")**: per answer, for each of the 3 files - names the file (1),
  states >= 1 fact verifiable against the file by grep (1, verified by
  OpenCode against the file), makes no false claim about the file (1;
  any false claim -> 0 for that file). Max 9. Report mean and full
  distribution per arm. **"Not worse" = @fanout median >= native median
  - 1** (margin frozen now). OpenCode is not truly blind (knows the
  arms), so the rubric is mechanical; additionally OpenCode blind-scores
  4 random answers with labels stripped as a spot check.
- **Pre-trial smoke (unscored)**: provider through the real IDE at 3
  files, 8 files, provider down, provider slow (20 s injection via
  FANOUT_HTTP_DELAY_S), secret mismatch - to learn Continue's provider
  timeout and error UI before any scored trial; then 2 unscored dry-run
  trials to verify tap and provider timestamps line up.
- **Pass (unchanged)**: median wall ratio native/@fanout >= 1.3 AND
  one-sided exact Mann-Whitney p <= 0.029 per look, quality not worse.
  No numeric promise - the expected effect is unmeasured.
- Prerequisite: http_server running on loopback with FANOUT_ROOT set; tap
  logging on; provider wired in config.yaml (`context: - provider: http,
  name: fanout, params: url http://127.0.0.1:18974/`).

## G-C amendments (2026-10-10, after user review, before any trial)

### 1. One factor only: MCP tool excluded in BOTH arms (blocking)

The `fanout_analyze_files` MCP tool is set to **Excluded** in Continue for
every G-C trial, in both arms. Otherwise the native arm can call it, and
the @fanout arm may call it again after receiving context - the arms would
differ in more than one factor. Both arms use the same model entry (via
the tap) and the same mode (**Agent**, both arms). The only difference is
`@fanout` in the user message vs not. Excluded tools are assumed not to be
sent to the model; verify from the first tap record of each arm that
`fanout_analyze_files` is absent from `tools` (if present, stop before
scored trials and report).

### 2. Native prompt names the files (frozen)

"No mention" means no `@fanout`, not no paths. Same question in both arms:

- **native**: "Summarize what each of README.md, backend/main.py and
  backend/gpu_monitor.py does."
- **@fanout**: the same sentence plus the `@fanout` item naming the same
  three files.

Each trial still starts with the unique first line `Run ID: <nonce>`.

### 3. 8 000-token rule checked against the NATIVE flow (frozen)

Baseline measured on the real engine (Continue's frozen agent system
prompt + all 14 tool definitions + trivial user message, no files):
**prompt_tokens = 2 525**. The trio's raw content is ~5.1k real tokens.
The native arm's *second* request (system + tools + assistant tool-calls +
full file texts) is therefore estimated ~7.7k-8.0k - inside the tested
range but close to the ceiling. The rule is unchanged and applies to every
request in both arms: any trial request with `prompt_tokens` > 8 000 ->
record and **stop**. The dry-run native trial measures the actual second
request; if it exceeds 8 000, drop to a smaller file trio before any
scored trial. The rule is not tuned to let trials through.

### 4. Design worry, stated plainly (pre-registered expectation)

The native flow never generates per-file summaries - it reads raw files
with cheap tool calls, then writes one answer. @fanout generates three
summaries (~7 s decode each, parallel), then writes the final answer: it
does *more* generation, and parallelism only offsets that. For "summarize
3 small files", expect the wall ratio **near 1.0, below the 1.3 bar**
[medium confidence, unmeasured]. The tool's value is likely for heavier
per-file work (reviews, per-file docs) or batches too big for one context.

The two unscored dry-runs time both flows on the planned light question.
If native is already close to @fanout, that is reported **before** any
scored trial. Decision then (frozen fork):

- **If pilot ratio < 1.3**: switch the primary task to a heavier per-file
  task (candidate: "for each file, list its public functions and one
  risk"), state plainly "light task not worth fanning out", and
  pre-register the heavier task *from pilot timing alone, before any
  scored data*. A null on the light task remains reportable as a
  secondary result - never hidden.
- **If pilot ratio >= 1.3**: keep the light task as primary.

**Pilot definition (amended 2026-10-10)**: the fork decision uses the
**median of 3 pilot runs per arm** (6 unscored runs total), clearly
labeled pilot and excluded from scored data - one run per arm is too
noisy to read a ratio from. A pilot ratio between 1.0 and 1.3 means the
light task is borderline; the heavier task is then the honest primary.

### 5. Task switch executed (2026-10-12, after dry-runs)

Dry-run ratio = 0.13 (native 3.55s / @fanout 27.0s = 0.13) **well below
the 1.3 bar**. Light task "summarize 3 files" is not worth fanning out.

**Primary task switched to:** "For each file, list its public functions
and one risk." Pre-registered now, before any scored data.

**Pilot definition (amended):** the fork decision uses the **median of 3
pilot runs per arm** (6 unscored runs total), clearly labeled pilot and
excluded from scored data.

### 6. Pilot results (2026-10-12, 3 runs per arm, heavier task) — CONFOUNDED

**Heavier task:** "For each file, list its public functions and one risk."

| Run | Arm | Provider/Mode | Tap wall (s) | Provider (s) | Model answer (s) |
|-----|-----|---------------|--------------|--------------|------------------|
| P1 | @fanout | Chat, @fanout | 8.9 | 7.0 | ~2 |
| P2 | @fanout | Chat, @fanout | 12.5 | 7.2 | ~5 |
| P3 | @fanout | Chat, @fanout | 11.9 | 7.1 | ~5 |
| **@fanout median** | | | **11.9** | **7.1** | ~5 |
| P4 | Native | Agent | 5.8 | N/A | 5.8 |
| P5 | Native | Agent | 5.5 | N/A | 5.5 |
| P6 | Native | Agent | 66.7 | N/A | 66.7 |
| **Native median** | | | **5.8** | N/A | ~5.5 |

**Wall ratio (native/@fanout) = 5.8 / 11.9 = 0.49** — **well below
the 1.3 pass threshold** (native is faster; @fanout is 2x slower).

**Caveats (confounds):**
- The pilot was n=3 per arm, only meant to decide the task fork, not to
  test the hypothesis.
- Design guard violated: @fanout ran in Chat mode, native in Agent mode
  (design requires Agent in both).
- No quality scoring performed; native P4/P5 **did read files** (tap
  shows read_file calls for all 3 files in P4/P5), finished in 5.5–5.8 s
  (one short generation). Native P6 took 66.7 s; median hides the outlier.
- @fanout light task (27.0 s tap wall) **not contaminated by slow20**;
  provider log shows delay_s=0 for all @fanout pilot runs (g-pilot-f-01
  6.98s, g-pilot-f-02 7.16s, g-pilot-f-03 7.12s). The earlier 27.0 s
  figure came from a slow20-injected smoke, not the pilot.
- **Smoke gate (`slow60`, `2026-12-03` follow-up)**:
  - Inspected Continue VS Code extension `2.0.0` (`out/extension.js` + `gui/assets/index.js`): `HttpContextProvider.getContextItems` passes no `AbortSignal`; `fetchwithRequestOptions` -> `getAgentOptions` sets `TIMEOUT = 7200` seconds (`7,200,000 ms` = **2 hours**, overridable via global `requestOptions.timeout`) on the `http.Agent` passed to `node-fetch-patch`; neither `Core.getContextItems` nor the webview `request()` wrapper adds a shorter RPC timeout.
  - Ran live `slow60` smoke against `tools.fanout.http_server` (`FANOUT_HTTP_DELAY_S=60`, port `18976`) + live `trtllm-serve` engine (`run.py`) using Node `http.Agent({ timeout: 7200000, keepAlive: true })`: returned **`200 OK` in `61.31s`** (`DESC: 1 file(s), 1.2865s`). Note: driven via Node matching Continue's agent/fetch path rather than clicking inside the VS Code GUI (`cn` CLI does not bundle `HttpContextProvider`).

**Conclusion:** Pilot gives no reason to think @fanout wins on small
files. Scored G-C not run. Hypothesis "fan-out speeds up multi-file
work" **not supported in an n=3 confounded pilot; scored G-C not run**.

The deterministic CLI (`python -m tools.fanout ...`), VS Code task, and
`@fanout` context provider remain valuable for **deterministic**
multi-file analysis, independent of model-driven tool calling.

## F finding (captured 2026-10-10, drives the strip)

The first real Continue Agent request through the tap
(`tests/results/continue_capture.jsonl`, record at 15:28:58) answered all
three F questions:

- **What Continue sends**: fields
  `max_tokens, messages, model, parallel_tool_calls, stream, stream_options, tools`;
  `parallel_tool_calls: False`; 13 tools attached; `capabilities:
  [tool_use]` worked (Agent mode did not refuse).
- **What the engine does**: HTTP 400 `extra_forbidden` on
  `parallel_tool_calls` - the field is never accepted, so no tool-enabled
  request can reach the model unchanged.
- **Model behavior**: untested until the strip (nothing could get through).

**Decision (no backend change, restart budget untouched)**: the tap strips
`parallel_tool_calls` from the forwarded copy only (`--strip-fields
parallel_tool_calls`); the logged `raw_body` keeps the original as evidence.
Validated: the exact Continue payload shape (incl. `parallel_tool_calls:
False` + tools) returns 200 through the strip-tap. If G reveals another
extra_forbidden field (e.g. `stream_options`), add it to the strip list and
record the amendment here.

## Streams (decided 2026-10-10, before any trial)

| stream | role | n | run by |
|---|---|---|---|
| VS Code Continue extension | **primary / powered test** | 5/arm; look 1 passes if U>=22; if not, extend to 10/arm (U>=76) | you send, OpenCode judges from the tap |
| CLI (`cn -p`, same `config.yaml` + MCP block) | supplementary, labeled "CLI" | whatever is convenient | OpenCode, unattended |

- The CLI never substitutes for the IDE result; its system prompt and tool
  set may differ from the extension, so it stays separate evidence.
- Dropped: the earlier "IDE 3+3 confirmation". At n=3+3 the minimum
  attainable p is 0.050 (complete separation only), so it cannot reach
  the p criterion and only adds noise.
- Installing `cn` is optional (extra unattended evidence), not required
  for G.

## Protocol (both streams)

- **Arms**: `on` = `analyze_files` available to the model; `off` = same
  model entry and same loaded MCP server, but `analyze_files` excluded at
  send time (see toggle below). Everything else identical.
- **Arm toggle without config edits**: the OFF arm is produced by setting
  the `analyze_files` tool policy to **Excluded** in Continue (no reload
  between trials). Assumed but unverified: excluded tools are not sent to
  the model. **Verify from the tap on the first ON and first OFF trial**:
  ON requests' tools list contains `analyze_files`, OFF requests' does not,
  and `n_tools` differs by exactly 1. If that check fails, stop before any
  scored trial, report, and fall back to config toggle + reload (recording
  which method produced each trial).
- **Invalid-trial rule (symmetric across arms)**: before every trial,
  probe the engine with a real completion; after every trial, check the
  container's `StartedAt` and the tap records. A trial is void **only** if
  the container restarted or the engine was dead during it, judged from
  `StartedAt` and the tap - **never from the outcome**. Void trials are
  rerun and counted in the report. (Docker Desktop restarted itself at
  10:50 and took ~5 min to become ready - hence the probe.) Tool-on
  trials where the model never calls the tool stay in (ITT).
- **Endpoint**: Continue model entry points at the tap
  (`apiBase http://127.0.0.1:18973/v1`, `capabilities: [tool_use]`), tap
  upstream = engine direct `http://127.0.0.1:8000` (no proxy: ~13% cheaper,
  and matches the bench).
- **One prompt, three files, fixed for every trial** (proposal: `README.md`,
  `backend/main.py`, `backend/db.py`; change only before the first trial).
  First line of the user message: `Run ID: <trial-id>`, unique per trial
  (cache-bust for Continue's conversation prefix).
- **New chat / new `cn -p` invocation per trial** - never a second message in
  an existing chat.
- **Order**: pairs, sequence repeats in blocks of 4: `ON ON OFF OFF` -
  trials 1-2 on, 3-4 off, 5-6 on, 7-8 off, ... (n=5/arm look = trials 1-10;
  extension = trials 11-20 continuing the same block). IDE 3+3:
  `ON ON OFF OFF ON OFF`.
- **FANOUT_NONCE=1** in the MCP server env during G (test-only): every
  fan-out call gets its own `Run ID: <hex>` prompt prefix, so fan-out prompts
  miss cache too. Without it, tool-on trials would ride a warm fan-out prefix
  while tool-off gets none - cache-busted is the conservative primary.
- Engine death or stop-rule breach pauses G; the one reserved restart is for
  F, not for G (no restarts during G without asking).

## Metrics (from the tap, never a stopwatch)

- **Primary: wall time per trial** = first request `t_start` -> last request
  `t_end` among tap records carrying that trial's `Run ID`. Includes fan-out
  time spent between turns (fan-out goes direct to :8000, inside the window).
- **Fan-out detail**: fan-out requests do not traverse the tap, so wall time
  from the tap is still correct - the fan-out sits between two tap-visible
  turns. Fan-out timing and concurrency come from `runs.jsonl` (each record
  carries absolute `t_start`/`t_end` epochs), joined to the containing tap
  trial by timestamp.
- **Secondary**: the number of model turns per session (chat/completions
  requests carrying the trial id) is reported for every trial; plus
  tool-call rate (share of `on` trials where the model actually called
  `analyze_files`).
- **Primary effect bar**: median wall ratio **(off / on) >= 1.3**. >= 1.5 is
  pre-declared unrealistic: the tool adds model turns.

## Statistics (exact enumeration, verified)

One-sided exact Mann-Whitney, direction fixed in advance: **tool-on faster**.

- Two looks, Pocock: **p <= 0.029 at each look**, never more than two looks.
  - Look 1: n=5/arm -> pass requires **U >= 22** (p = 0.0278; U=21 is
    p = 0.0476 and fails).
  - Look 2 (only if look 1 fails): n=10/arm -> pass requires **U >= 76**
    (p = 0.0262; U=75 is p = 0.0315 and fails).
  - Both fail -> G fails the p criterion. No third look, no re-runs.
- Smaller designs are impossible by enumeration: n=3+3 min p = 0.050
  (complete separation only); n=4+4 max U = 16 (U>=15 -> p = 0.029).
- **Intention-to-treat**: every `on` trial counts, including trials where the
  model never called the tool. Zero-call trials are failures for speed AND
  reported separately as tool-call rate.
- Effect bar and p are both required at the same look; a p-pass with ratio
  < 1.3 fails G.

## Quality bar

Final answer must address **all 3 files**. Count answers missing any file as
incomplete. **Tool-on must not produce more incomplete answers than
tool-off**, or the speed is not a win.

**Blind scoring**: final answers are saved under neutral trial IDs with all
arm labels stripped (OpenCode produces the stripped set); scoring happens
on that set; labels are reattached only after scoring.

## F criterion (feeds the same decision rule)

A tool call is **correct** iff: arguments parse as JSON, `paths` are non-empty,
each path exists under `FANOUT_ROOT`, `len(paths) <= FANOUT_MAX_PATHS`, and
`instruction` is non-empty. **F >= 90%** = correct calls / all calls, over
every `on` trial in G. Trials with zero calls are reported, not silently
dropped (they count against tool-call rate, not against F).

## Decision order (verbatim)

F first (>=90% correct calls, false positives <=10%, turn-2 coherent >=90%),
then G in the IDE (ratio >=1.3, p <= 0.029 per look, quality not worse).
Any failure leaves the fanout CLI plus a Continue custom command or VS Code
task as the deliverable.

(The correct-call definition above is fixed; the false-positive and turn-2
scoring definitions are fixed before any capture is analysed, never after.)

## H1–H3: Batch demo spec (replaces B, per 2026-10-12)

H1: add a CLI batch mode (same root allowlist, deny-list and gate):
    python -m tools.fanout --glob "<pattern>" --instruction "..." --out-dir <dir>
    writes one output file per input, plus a manifest with status/latency per file.
    --max-paths default stays 16 for MCP/provider; the CLI batch flag may raise it.
    Unit tests with the fake upstream (waves, errors, gate release, no overwrite
    of inputs).

H2: pick 24 real files under ~3.5 KB each (about 1k tokens). If fewer exist,
    split larger files at function boundaries into <=3.5 KB chunks and say so.

H3: bench, same design as before: nonce line first per file, same instruction,
    max_tokens 256, temperature 0, one discarded warmup, heartbeat on, alternating
    arms, n=5 per arm, --max-concurrency 1 vs 8. Metrics: wall per run and
    agg_tok_s from usage.completion_tokens; flag runs where >30% of requests hit
    finish_reason=length. Report peak in-flight real tokens per run.
    Pre-registered bar: median wall ratio (c1/c8) >= 3 and one-sided exact
    p <= 0.05 (U=25 is the max; U>=21 gives p=0.0476).
H4: stop and ask on engine death or a failed probe. No restarts.

---

**Hypotheses (not yet tested):**
- Speculative decoding (A): MTP/Eagle3/DraftTarget may improve single-stream
  latency on copy-heavy tasks, but untested.
- Parallel sampling with verification (B): offline on F1 assets, same bar.
- Qwen3 family (C): new project, new baseline, separate from this deliverable.

## H1–H3 amendments (2026-10-12, before H3 data)

### H3 metric change (amendment 2026-10-12)
Primary metric: **agg_tok_s ratio (c8/c1)**, not wall ratio.
- agg_tok_s = total completion_tokens / wall (removes output-length noise).
- Pre-registered bar: median agg_tok_s ratio (c8/c1) ≥ 3.0 AND one-sided exact p ≤ 0.05.
  - n=5 per arm → U ≥ 21 (p = 0.0476; U=20 is p=0.069).
- Wall ratio is secondary (no gate).
- Sanity band (reported, not gated): c=8 agg_tok_s should be ~290 tok/s
  (Test 3: 929-token prompts × 256 output tokens, c=8).
- If actual c=8 agg_tok_s far lower, report as finding.
- Report absolute agg_tok_s for both arms, not just ratio.

### H3 instruction (amendment 2026-10-12)
Frozen instruction for all files (max_tokens=256, temp=0):
> "Summarize what this file does in 3-4 sentences, then list its public functions."

Report per arm:
- finish_reason=length rate
- mean output tokens per run

### H3 cache-bust (amendment 2026-10-12)
Per-file cache bust: unique nonce line at START of each file's prompt.
Format: `Run ID: <nonce>\n<instruction>\n<file1> <file2> ...`
No two prompts across runs share a prefix. Test: no duplicate prefixes across runs.

### H3 concurrency label (amendment 2026-10-12)
c=8 is cap-limited: 1k-token files × 1.2 ≈ 1.2k tokens × 8 = 9.6k real tokens.
Cap = 8.4k real tokens (10k est) → arm labeled **c=8 (cap-limited)**.
Report per run: peak in-flight real tokens, effective_concurrency, max real prompt_tokens.

### H1 safety (amendment 2026-10-12)
- Outputs only under --out-dir (must resolve under FANOUT_ROOT).
- Preserve relative paths to avoid collisions.
- Never overwrite input files; refuse to overwrite existing outputs without --force.
- Glob goes through same resolve/root/deny-list as explicit paths.
- Tests: .. in pattern, symlink/junction out of root, glob matching --out-dir, file in deny-list.
- --max-paths raise: CLI batch only (MCP/provider keep 16).
- Manifest: path, status, latency, finish_reason, completion_tokens, output file.
- Errors isolated per file; retry only failed paths printed.

### H2 file selection (amendment 2026-10-12)
- Pick naturally small real files < 3.5 KB first (~1k tokens).
- Only chunk larger files at function boundaries if < 24 exist; record which.
- Sort final list by path and freeze. Never repeat identical content.

### H3 run rules (amendment 2026-10-12)
- 1 discarded warmup, then alternating arms, n=5 per arm.
- Heartbeat on; real-completion probe before each run.
- Transient error: mark failed, continue, up to 2 reruns/arm.
- < 5 completed runs in either arm → inconclusive.
- Engine death or failed probe → stop and ask. No restarts.
- Redeploys used: 2/4 (none planned here).

### H3 quality check (amendment 2026-10-12)
Per run, verify output:
- Non-empty
- Mentions file name or function names (grep-verified in file)
- No placeholder text (e.g., "TODO", "placeholder", "..." as sole content)
Report pass rate per arm. Print 5 random outputs (labels stripped) for manual review.

### H3 optional secondary (amendment 2026-10-12)
c=4, n=3, to describe curve between c=1 and c=8. Not gated.

### H3 stats (amendment 2026-10-12)
- Unit: per-prompt median agg_tok_s (paired by prompt).
- Compare variants paired by prompt: one-sided exact Wilcoxon signed-rank (n=10).
- c=4: n=3, same method.

### H3 reporting (amendment 2026-10-12)
Final write-up requires:
1. Measured batch gain with CI-style spread (all per-run values).
2. Cap evidence: safe ~8.4k real tokens, death ~22.7k real, untested between.
3. Open hazards: host stalls, connection drops, Docker restarts.

**Status: CLOSED for Qwen2.5-1.5B in TRT-LLM 1.3.0rc22.**

**Config schema** (`tensorrt_llm/llmapi/llm_args.py` lines 2374–2398):
```python
class DraftTargetDecodingConfig(DecodingBaseConfig):
    decoding_type: Literal["Draft_Target"]
    max_draft_len: int > 0          # required
    speculative_model: str | Path   # required (HF ID or local path)
```
Dry validation with dummy path: **PASS** (config schema accepts it).

**Supported decoding types (PyTorch backend whitelist):**
| Mode | Enum | Supported |
|------|------|-----------|
| Eagle3 one-model | EAGLE3_ONE_MODEL | ✅ |
| MTP-Eagle one-model | MTP_EAGLE_ONE_MODEL | ✅ |
| Vanilla MTP | MTP | ✅ (needs MTP heads in checkpoint) |
| PARD | PARD | ✅ |
| DFlash | DFLASH | ✅ |
| DraftTarget one-model | DRAFT_TARGET_ONE_MODEL | ✅ (needs speculative_model) |
| NGram | NGRAM | ❌ "absent from whitelist" |
| Eagle v1/v2 | EAGLE | ❌ only Eagle3 supported |

**0.5B draft model:** downloaded to `D:\models\Qwen2.5-1.5B-Instruct\_draft_0.5b\`
(Apache-2.0, revision `7ae557604adf67be50417f59c2c2f167def9a775`).
Vocab/tokenizer **match exactly** (tokenizer.json & tokenizer_config.json hashes identical).
`vocab_size=151936` matches. Architecture differences expected.

**Deploy 1 result:** FAILED — `AttributeError: 'Qwen2ForCausalLM' object has no attribute 'draft_config'`
at `model_loader.py:187` (`draft_model_arch = model.draft_config.pretrained_config.architectures[0]`).
Root cause: `DraftTargetOneModelWorker` expects `model.draft_config` set by `SpecDecOneEngineForCausalLM`
wrapper, but Qwen2's raw model (`Qwen2ForCausalLM` → `DecoderModelForCausalLM`) is never wrapped.
**Not a loader bug — Qwen2 is not a spec-dec-capable class in 1.3.0rc22.**
Only these architectures have the wrapper: Eagle3 (Llama3/Mistral), MTP, PARD, DFlash, DSpark.
DraftTarget uses generic `AutoModelForCausalLM.from_config()` but the loader expects
the model to already have `draft_config` set (set by `SpecDecOneEngineForCausalLM.__init__`,
which is never instantiated for Qwen2).

**MTP/Eagle3/DFlash availability:** No public draft models exist for Qwen2.5-1.5B.
MTP needs MTP heads in checkpoint (absent in Qwen2.5 config). Eagle3/PARD/DFlash/DSpark
all require trained draft checkpoints (none public for Qwen2.5).

**Conclusion:** Speculative decoding is **closed for Qwen2.5 in TRT-LLM 1.3.0rc22**.
No viable draft model exists; DraftTarget blocked by model loader bug.
Next steps: document as known limitation; proceed to deterministic paths only.

---

**Hypotheses (not yet tested):**
- Speculative decoding (A): MTP/Eagle3/DraftTarget may improve single-stream
  latency on copy-heavy tasks, but untested.
- Parallel sampling with verification (B): offline on F1 assets, same bar.
- Qwen3 family (C): new project, new baseline, separate from this deliverable.
- Structured output / schema-enforced generation: orthogonal to fan-out.

---

## H3 Invalidation Notice & Clean Rerun Pre-Registration (2026-12-03)

### Invalidated earlier H3 files (kept on disk for audit)
All prior H3 result files are **INVALID: inputs overwritten during runs, batch-path and latency-timer defects**:
- `tests/results/h3_bench_20261012_140230.json`
- `tests/results/h3_bench_20261014_161115.json`
- `tests/results/h3_bench_20261020_162624.json`

Evidence: `tools/fanout/runs.jsonl` entries `1245–1307` (inputs jumped from `820` prompt tokens in entry `1244` to `3,227–3,811` truncated prompt tokens in `1245–1307` after the unhardened batch writer overwrote the 24 source files in place with 33,264-byte summaries; `started` also sat outside `semaphore`, inflating `c=1` `effective_concurrency` to `~2.0`).

### Frozen 24-file list for clean H3 rerun (`2026-12-03`, pre-run)
- **List SHA-256** (`"\n".join(files)` UTF-8): `8aab3c6c40d65eab68a3a3930227eb4862f94925f47dc31643574de1763d3a05`
- **Chunking**: None (`truncated=False` for all 24 files).
- **Deviation 1 (byte guidance vs token rule)**: Largest file is `scripts/REBOOT_TEST_CHECKLIST.md` (`4,661` B), above the `~3.5 KB` byte guidance; **list satisfies the token rule, not the byte guidance** (`max est = 1,323 <= 1,500`, `max real prompt_tokens = 1,319`).
- **Deviation 2 (calibration validation)**: Test 54 checks the same 11 samples used to set `CALIBRATED_CHARS_PER_TOKEN = 3.85` (partly circular). The independent validation is the 24-file dry count (`max_tokens=1`, `CALIBRATED_CHARS_PER_TOKEN=3.85`, `CHAT_TEMPLATE_OVERHEAD_TOKENS=28`): `total_est_tokens=16,049` vs `total_prompt_tokens=15,993` (`ratio=1.0035`), per-file `est/actual` **min `0.7433`** (`lab/test_lab_stats.py`, `915 / 1231`), **max `1.1888`** (`backend/model_manager.py`, `617 / 519`). On the 8 live calibration files, `gate_weight >= actual` holds on `8 / 8`.

### Pre-registered rules for clean H3 rerun (`2026-12-03`, pre-run)
- **Design**: `c=1` vs `c=8`, `n=5` scored runs per arm in alternating order (`c1, c8, ...`), preceded by 1 discarded warmup per arm; unique per-file nonce (`--nonce <run_id> --per-file-nonce`); `max_tokens=256`; frozen instruction; retries up to 2 per arm on failure; pre-run completion probe + 5 sequential `c=1` baseline requests (recorded, not gated); background 1s `GET /v1/models` heartbeat. On engine death or failed probe, stop without restarting.
- **Primary metric**: `median agg_tok_s ratio c8/c1`.
- **Pass bar**: `ratio >= 3.0` AND one-sided exact Mann-Whitney `p <= 0.05` (`U >= 21` at `n=5`).
- **Validity checks (runner marks verdict `inconclusive` if ANY fails)**:
  1. `c=8` runs: `real_overlap_peak >= 6` in every scored run (sweep-line over per-path `t_start`/`t_end`).
  2. `c=1` runs: `effective_concurrency` between `0.9` and `1.1` in every scored run.
  3. `max real prompt_tokens <= 8,000`.
  4. Input SHA-256 hashes unchanged across all runs (scratch inputs read-only via `attrib +R`, checked pre/post every run).
  5. At least 5 completed scored runs per arm.
- **Reported ungated**: absolute `agg_tok_s` per arm, `finish_reason=length` rate, mean output tokens, per-run wall time, heartbeat `max_gap_s` & error count, and pre-run sequential `c=1` median tok/s.
- **Decision rule**: If `c=8` reaches the `3.0` bar, report it; if not, report the measured number and ship anyway.

| # | Path | Bytes | Est tokens | Real prompt tokens |
|---|---|---:|---:|---:|
| 1 | `.gitignore` | 597 | 266 | 269 |
| 2 | `backend/config_manager.py` | 1285 | 450 | 420 |
| 3 | `backend/gpu_monitor.py` | 1820 | 588 | 534 |
| 4 | `backend/model_manager.py` | 1932 | 617 | 519 |
| 5 | `backend/request_tracker.py` | 2901 | 870 | 755 |
| 6 | `backend/settings.py` | 3300 | 971 | 930 |
| 7 | `backend/storage_manager.py` | 1510 | 508 | 462 |
| 8 | `backend/test_request_tracker.py` | 3513 | 1030 | 995 |
| 9 | `backend/test_vram_estimator_phase2.py` | 3669 | 1072 | 1091 |
| 10 | `backend/vram_estimator.py` | 4258 | 1222 | 1200 |
| 11 | `frontend/index.html` | 917 | 352 | 349 |
| 12 | `frontend/style.css` | 1215 | 430 | 497 |
| 13 | `lab/README.md` | 3895 | 1124 | 1110 |
| 14 | `lab/drive_tests.py` | 1995 | 632 | 758 |
| 15 | `lab/run_lab.py` | 1529 | 510 | 510 |
| 16 | `lab/test_lab_stats.py` | 3081 | 915 | 1231 |
| 17 | `requirements.txt` | 495 | 242 | 224 |
| 18 | `run.py` | 127 | 144 | 145 |
| 19 | `scripts/REBOOT_TEST_CHECKLIST.md` | 4661 | 1323 | 1319 |
| 20 | `scripts/uninstall-autostart.ps1` | 604 | 274 | 265 |
| 21 | `tests/test_request_tracker_peak.py` | 2638 | 803 | 745 |
| 22 | `tools/fanout/README.md` | 1796 | 578 | 595 |
| 23 | `tools/fanout/__main__.py` | 48 | 128 | 117 |
| 24 | `tools/fanout/mcp_server.py` | 3404 | 1000 | 953 |
