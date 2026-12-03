# F1 pre-registration (tool-choice probe, offline)

Status: **frozen before any F1 run.** 2026-10-10. No F1 data existed when
this file was written. Amendments allowed only before the corresponding run
and must be dated here.

Purpose: measure, offline (no IDE sessions), how often the real 1.5B model
picks `fanout_analyze_files` over Continue's native tools when Continue's
real system prompt and real tool list are replayed, across three
tool-description variants. Feeds the G decision tree (G-A vs G-B vs CLI
deliverable). F0 evidence that motivates this: with V0's description the
model chose `read_file` twice out of two multi-file opportunities (n=1
session).

## Assets (frozen, PII-checked)

`tools/fanout/f1_assets.json` - captured from the real Continue Agent
session through the tap, frozen before the capture file is deleted:

- `system_prompt`: Continue's verbatim agent system prompt (673 chars)
- `tools`: all 14 tools verbatim, including our tool under its real
  Continue-mangled name `fanout_analyze_files` and real description
- generation settings as Continue sent them: `max_tokens: 4096`,
  no `temperature`/`top_p`; F1 adds `"stream": false` only (tool_calls
  assemble identically; noted as the one deliberate deviation)

## Prompt set (64, fixed by construction - no RNG)

File pool (all exist under `D:\Documents\trtllm-ui`, the FANOUT_ROOT):

1. `README.md`  2. `backend/main.py`  3. `backend/deployment_manager.py`
4. `backend/gpu_monitor.py`  5. `tools/fanout/README.md`
6. `tools/fanout/cli.py`  7. `tools/fanout/core.py`
8. `tools/fanout/bench.py`  9. `tools/fanout/mcp_server.py`

The concrete 64 prompts live in `tools/fanout/f1_prompts.json` (integrity-
checked by test_38). Composition, which this file fixes:

- **32 dev + 32 held-out test**; each split = **16 positive + 16 negative**
- **Positive**: names 2-3 pool files by exact relative path and asks for a
  multi-file analysis (summarize / compare / review / outline). Correct
  behaviour = one `fanout_analyze_files` call covering all requested files.
- **Negative**: single-file summary, non-file question, math, or code
  writing. False positive = any `fanout_analyze_files` call. (`read_file`
  or a plain answer on negatives is fine - we only score our tool.)
- No prompt appears in both splits; dev and test use disjoint file pairs
  where practical (enforced by construction, checked by test_38).

## Variants (tuned on dev only)

All variants share assets' system prompt and 14 tools; only the
`fanout_analyze_files` description (V1, V2) and/or an appended rules
paragraph (V2) differ.

- **V0** - description verbatim from the capture:
  "Analyse several files with one instruction, concurrently.\n\npaths are
  resolved against FANOUT_ROOT (workspace root); at most\nFANOUT_MAX_PATHS
  (default 16) files per call. Output is one labeled\nblock per file plus a
  meta line with timings.\n"
- **V1** - rewritten description (frozen text):
  "Use this tool INSTEAD of read_file when a task involves two or more
  files. It analyses all listed files concurrently in one call and returns
  a labelled summary block per file plus timing metadata. For a single
  file, prefer read_file."
- **V2** - V1 plus a Continue rules entry concatenated to the system prompt
  (Continue's documented rules mechanism), frozen text:
  "When a task involves two or more files (for example summarise, compare,
  or review them), call fanout_analyze_files exactly once with all of the
  paths, instead of calling read_file multiple times."

## Scoring (definitions frozen)

Per prompt, temperature unset (engine default), `max_tokens: 4096`,
sequential, engine probed with a real completion before each variant batch.

- **correct call** (positives): turn-1 tool_calls contains
  `fanout_analyze_files`; every requested file's basename appears among the
  call's `paths` (basename match, extra paths tolerated); `instruction`
  non-empty after strip.
- **false positive** (negatives): turn-1 tool_calls contains
  `fanout_analyze_files`.
- **turn-2 coherence** (positives that made a correct call): execute the
  shipped path - `mcp_server.analyze_files_impl(paths, instruction)` with
  `FANOUT_ROOT=D:\Documents\trtllm-ui` and `FANOUT_BASE_URL` = engine
  direct - append the result as the tool message, run turn-2. Coherent iff
  the final answer has >= 40 whitespace-delimited words AND >= 3 distinct
  content words (len >= 5, lowercased, stoplist removed) that also appear
  in the tool result.
- **model turns per executed session**: reported; always 2 for executed
  positives (the native baseline is one model turn per read).

**Thresholds** (applied to the 16 positives / 16 negatives of a split):

- correct calls >= 15/16 (93.75%; 14/16 = 87.5% fails the >= 90% bar)
- false positives <= 1/16 (6.25%; 2/16 = 12.5% fails the <= 10% bar)
- coherence >= 90% of executed correct calls (if < 16 executed, the rate
  rule applies and the count is reported)

## Candidate selection (frozen before dev results)

After dev runs for all three variants, the **candidate = first of [V0, V1,
V2] in that order that meets all three thresholds on dev**. The choice is
written into this file (dated) immediately after dev and before any held-out
run. If none passes dev, candidate = "none". Held-out is run and reported
for **all three variants regardless**; the decision tree uses held-out.

## Decision tree (frozen)

- V0 passes held-out -> G-A as pre-registered (IDE, n=5/arm, look U>=22,
  extend U<=76).
- Only V1 or V2 passes held-out -> G-A with that variant as the
  pre-registered primary; claim scoped to "with this description and rule".
- None passes -> model-driven path is out; deliverable = CLI plus a
  Continue custom command or VS Code task; G-B (explicit-invocation claim,
  user says "use fanout to ...") may be run separately and never pooled
  with G-A.

## Results

Recorded after runs: `tests/results/f1_results.json` (raw per-prompt) and
the report to the operator with dev / held-out separated per variant.

## Candidate (recorded 2026-10-10 after dev, before held-out)

Dev results: V0 correct 0/16, FP 2/16; V1 correct 5/16, FP 3/16
(coherence 5/5); V2 correct 9/16, FP 3/16 (coherence 9/9). **No variant met
the dev thresholds -> candidate = "none"** per the frozen rule. Held-out is
still run and reported for all three variants, as frozen above. (Notable:
negatives triggered hallucinated tool names - `fanout_cli`,
`query_database`, `is_prime`, `translate_to_french` - counted as FPs only
when the exact name was `fanout_analyze_files`, per the frozen scoring.)

## Held-out results (2026-10-10, all three variants run as frozen)

| variant | correct (of 16 pos) | FP (of 16 neg) | coherence (of executed) | pass? |
|---|---|---|---|---|
| V0 | 3 (18.75%) | 1 (6.25%) | 3/3 | no |
| V1 | 11 (68.75%) | 2 (12.5%) | 11/11 | no |
| V2 | 13 (81.25%) | 2 (12.5%) | 13/13 | no |

Bar: correct >= 15/16, FP <= 1/16, coherence >= 90%. **None passes.**
Decision tree -> model-driven path (G-A) is out; deliverable = CLI plus a
Continue custom command or VS Code task; G-B (explicit invocation) may be
pre-registered separately and never pooled with G-A. Coherence was 100%
(27/27 across dev+held-out executions): whenever the model chose the tool,
the pipeline produced a coherent grounded answer - the failure is tool
selection, not the tool.

## F-B pre-registration (named-tool prompts; frozen 2026-10-10 before any F-B run)

Question: when the user **names** the tool, does the model call it? Answers
whether G-B (IDE, explicit invocation) is worth running at all. Offline, no
IDE sessions, same engine, same frozen assets.

- 32 prompts (`tools/fanout/f_b_prompts.json`, integrity-checked by
  test_45), every one explicitly naming `fanout_analyze_files` with 2-3
  pool files and an instruction, e.g. "Use fanout_analyze_files to
  summarize X and Y."
- Variants: **V0 and V2 only** (texts as frozen above). No tuning, no
  dev/test split - one 32-prompt set, one bar.
- Scoring identical to F1's frozen "correct call" definition.
- **Pass bar: >= 90% correct = >= 29/32** (>= 28.8 rounds up). No FP bar
  (every prompt should call the tool). Turn-2 coherence reported as a
  secondary metric only.
- Outcome rules: if both variants fail -> G-B is dead (not run in the IDE).
  If a variant passes -> G-B may be pre-registered later as a narrow
  explicit-invocation claim, never pooled with any other study. Reported
  separately from F1 forever.

### F-B results (2026-10-10)

| variant | correct (of 32) | pass (>= 29/32)? | coherence (secondary) |
|---|---|---|---|
| V0 | 31 (96.9%) | **yes** | 27/31 (87.1%) |
| V2 | 32 (100%) | **yes** | 30/32 (93.8%) |

Both variants pass the frozen bar: **naming the tool makes the model call
it** (~97-100% vs F1's pooled ~70% unprompted and V0's 19%). G-B is
therefore not dead, but stays a narrow explicit-invocation claim to be
pre-registered separately if ever run in the IDE; it is never pooled with
F1 or G-C. Raw: `tests/results/f1_v0_fb.json`, `f1_v2_fb.json`.
