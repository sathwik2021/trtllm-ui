#!/usr/bin/env python3
"""H3 Rerun Benchmark: c=1 vs c=8 on frozen 24 small files via scratch copies.

Safety & validity invariants:
  - Copies the frozen 24 files into an isolated scratch input directory in %TEMP%,
    marks all scratch copies read-only (`attrib +R`), and verifies SHA-256 of
    both scratch copies and repo source files before and after every run.
  - Invokes the hardened `python -m tools.fanout` CLI as a subprocess reading
    ONLY from the scratch input directory and writing outputs to a separate
    scratch output directory outside the repo.
  - Design: 1 discarded warmup per arm + n=5 alternating pairs (c1, c8),
    unique per-file nonces, max_tokens=256, retries up to 2 per arm on failure.
  - Computes real sweep-line overlap peak from per-path (t_start, t_end),
    exact one-sided Mann-Whitney U (n=5: U>=21 => p<=0.05), and saves to a new
    dated file under tests/results/h3_rerun_<timestamp>.json.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import shutil
import stat
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

from tools.fanout.bench import Heartbeat

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "tests" / "results"

# Frozen 24 natural small files (sorted, <= ~4.6 KB / <= 1.5k est tokens each)
H3_FILES = sorted([
    ".gitignore",
    "backend/config_manager.py",
    "backend/gpu_monitor.py",
    "backend/model_manager.py",
    "backend/request_tracker.py",
    "backend/settings.py",
    "backend/storage_manager.py",
    "backend/test_request_tracker.py",
    "backend/test_vram_estimator_phase2.py",
    "backend/vram_estimator.py",
    "frontend/index.html",
    "frontend/style.css",
    "lab/README.md",
    "lab/drive_tests.py",
    "lab/run_lab.py",
    "lab/test_lab_stats.py",
    "requirements.txt",
    "run.py",
    "scripts/REBOOT_TEST_CHECKLIST.md",
    "scripts/uninstall-autostart.ps1",
    "tests/test_request_tracker_peak.py",
    "tools/fanout/README.md",
    "tools/fanout/__main__.py",
    "tools/fanout/mcp_server.py",
])
H3_LIST_SHA256 = hashlib.sha256("\n".join(H3_FILES).encode("utf-8")).hexdigest()

H3_INSTRUCTION = (
    "Summarize what this file does in 3-4 sentences, then list its public functions."
)
MAX_TOKENS = 256
N_SCORED_PER_ARM = 5
MAX_RETRIES_PER_ARM = 2
PORT = 8000
BASE_URL = f"http://127.0.0.1:{PORT}/v1"
MODEL_NAME = "Qwen2.5-1.5B-Instruct"


def pre_run_engine_check(ts: str) -> dict:
    """Real completion probe + 5 sequential c=1 requests (record only, not gated).

    Aborts immediately on probe/request failure without restarting the engine.
    """
    def _post_chat(prompt: str, max_tokens: int) -> tuple[float, int]:
        payload = json.dumps({
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": False,
        }).encode("utf-8")
        req = Request(
            f"{BASE_URL}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urlopen(req, timeout=60.0) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Engine probe returned HTTP {resp.status}")
            body = json.loads(resp.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        ctok = int((body.get("usage") or {}).get("completion_tokens") or 0)
        return dt, ctok

    probe_dt, probe_ctok = _post_chat("Reply with exactly: OK", 8)
    seq_runs: list[dict] = []
    for i in range(5):
        prompt = (
            f"Run ID: h3-prerunchk-{ts}-{i:02d}\n"
            "Write a concise 4-sentence summary of why continuous batching improves LLM server throughput."
        )
        dt, ctok = _post_chat(prompt, 128)
        tok_s = (ctok / dt) if dt > 0 else 0.0
        seq_runs.append({
            "idx": i,
            "latency_s": round(dt, 4),
            "completion_tokens": ctok,
            "tok_s": round(tok_s, 3),
        })
    med_tok_s = statistics.median(r["tok_s"] for r in seq_runs)
    return {
        "probe_ok": True,
        "probe_latency_s": round(probe_dt, 4),
        "probe_completion_tokens": probe_ctok,
        "sequential_c1_runs": seq_runs,
        "sequential_c1_median_tok_s": round(med_tok_s, 3),
    }


def sha256_tree(base: Path, rels: list[str]) -> dict[str, str]:
    return {
        rel: hashlib.sha256((base / rel).read_bytes()).hexdigest()
        for rel in rels
    }


def verify_hashes(
    scratch_in: Path,
    expected_scratch: dict[str, str],
    expected_repo: dict[str, str],
    phase: str,
) -> None:
    cur_scratch = sha256_tree(scratch_in, H3_FILES)
    if cur_scratch != expected_scratch:
        raise RuntimeError(f"ABORT [{phase}]: scratch input SHA-256 mismatch!")
    cur_repo = sha256_tree(ROOT, H3_FILES)
    if cur_repo != expected_repo:
        raise RuntimeError(f"ABORT [{phase}]: repo source SHA-256 mismatch!")


def real_overlap_peak_from_manifest(manifest: list[dict]) -> int:
    events: list[tuple[float, int]] = []
    for entry in manifest:
        ts = entry.get("t_start")
        te = entry.get("t_end")
        if isinstance(ts, (int, float)) and isinstance(te, (int, float)) and te >= ts:
            events.append((ts, 1))
            events.append((te, -1))
    events.sort(key=lambda x: (x[0], x[1]))
    cur = 0
    peak = 0
    for _t, delta in events:
        cur += delta
        peak = max(peak, cur)
    return peak


def exact_mann_whitney_one_sided(xs_high: list[float], xs_low: list[float]) -> tuple[float, float]:
    """Exact one-sided Mann-Whitney U and permutation p for P(high > low)."""
    n1, n2 = len(xs_high), len(xs_low)
    u_obs = 0.0
    for a in xs_high:
        for b in xs_low:
            if a > b:
                u_obs += 1.0
            elif a == b:
                u_obs += 0.5
    combined = xs_high + xs_low
    total = 0
    ge = 0
    for idx_tuple in itertools.combinations(range(n1 + n2), n1):
        idx_set = set(idx_tuple)
        g1 = [combined[i] for i in range(n1 + n2) if i in idx_set]
        g2 = [combined[i] for i in range(n1 + n2) if i not in idx_set]
        u = 0.0
        for a in g1:
            for b in g2:
                if a > b:
                    u += 1.0
                elif a == b:
                    u += 0.5
        total += 1
        if u >= u_obs - 1e-12:
            ge += 1
    return u_obs, ge / total


def prepare_scratch_inputs(scratch_in: Path) -> dict[str, str]:
    scratch_in.mkdir(parents=True, exist_ok=True)
    for rel in H3_FILES:
        src = ROOT / rel
        dst = scratch_in / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if os.name == "nt":
            subprocess.run(["attrib", "+R", str(dst)], check=True)
        else:
            os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return sha256_tree(scratch_in, H3_FILES)


def build_batch_cmd(
    scratch_in: Path,
    out_dir: Path,
    concurrency: int,
    run_id: str,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "tools.fanout",
        "--glob",
        "**/*",
        "--instruction",
        H3_INSTRUCTION,
        "--root",
        str(scratch_in),
        "--out-dir",
        str(out_dir),
        "--port",
        str(PORT),
        "--max-concurrency",
        str(concurrency),
        "--max-tokens",
        str(MAX_TOKENS),
        "--nonce",
        run_id,
        "--per-file-nonce",
        "--force",
    ]


def execute_one_run(
    *,
    run_id: str,
    arm: str,
    concurrency: int,
    warmup: bool,
    scratch_in: Path,
    scratch_out_base: Path,
    expected_scratch: dict[str, str],
    expected_repo: dict[str, str],
    fanout_log: Path,
) -> dict:
    out_dir = scratch_out_base / run_id
    cmd = build_batch_cmd(scratch_in, out_dir, concurrency, run_id)
    env = os.environ.copy()
    env["FANOUT_LOG"] = str(fanout_log)

    verify_hashes(scratch_in, expected_scratch, expected_repo, f"pre-{run_id}")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    wall_subprocess = time.perf_counter() - t0
    verify_hashes(scratch_in, expected_scratch, expected_repo, f"post-{run_id}")

    manifest_path = out_dir / "manifest.json"
    meta_path = out_dir / "meta.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else []
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    ok_entries = [m for m in manifest if m.get("status") in ("ok", "truncated")]
    finish_reasons: dict[str, int] = {}
    for m in manifest:
        fr = str(m.get("finish_reason") or "")
        finish_reasons[fr] = finish_reasons.get(fr, 0) + 1
    comp_tokens = [m["completion_tokens"] for m in manifest if isinstance(m.get("completion_tokens"), int)]
    prompt_tokens = [m["prompt_tokens"] for m in manifest if isinstance(m.get("prompt_tokens"), int)]
    est_tokens = [m["est_tokens"] for m in manifest if isinstance(m.get("est_tokens"), int)]
    overlap_peak = real_overlap_peak_from_manifest(manifest)

    max_prompt_tok = max(prompt_tokens) if prompt_tokens else 0
    max_est_tok = max(est_tokens) if est_tokens else 0
    if max_prompt_tok > 8000:
        raise RuntimeError(f"ABORT [{run_id}]: max prompt_tokens {max_prompt_tok} > 8000!")

    length_count = finish_reasons.get("length", 0)
    run_ok = (
        proc.returncode == 0
        and len(ok_entries) == len(H3_FILES)
        and not meta.get("engine_dead")
        and not meta.get("rejected")
    )
    return {
        "run_id": run_id,
        "arm": arm,
        "concurrency": concurrency,
        "warmup": warmup,
        "ok": run_ok,
        "returncode": proc.returncode,
        "cmd": cmd,
        "wall_s": meta.get("wall_s"),
        "subprocess_wall_s": round(wall_subprocess, 4),
        "n_ok": len(ok_entries),
        "n_err": meta.get("n_err"),
        "total_completion_tokens": meta.get("total_completion_tokens"),
        "agg_tok_s": meta.get("agg_tok_s"),
        "effective_concurrency": meta.get("effective_concurrency"),
        "real_overlap_peak": overlap_peak,
        "inflight_token_peak": meta.get("inflight_token_peak"),
        "token_admission_waits": meta.get("token_admission_waits"),
        "total_prompt_tokens": meta.get("total_prompt_tokens"),
        "total_est_tokens": meta.get("total_est_tokens"),
        "token_estimate_ratio": meta.get("token_estimate_ratio"),
        "max_prompt_tokens": max_prompt_tok,
        "max_est_tokens": max_est_tok,
        "finish_reasons": finish_reasons,
        "length_rate": (length_count / len(manifest)) if manifest else 0.0,
        "mean_output_tokens": statistics.mean(comp_tokens) if comp_tokens else 0.0,
        "engine_dead": bool(meta.get("engine_dead")),
        "stderr": proc.stderr[-500:] if proc.returncode != 0 else "",
        "output_dir": str(out_dir),
    }


def main() -> int:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    scratch_root = Path(tempfile.mkdtemp(prefix=f"h3_rerun_{ts}_"))
    scratch_in = scratch_root / "inputs"
    scratch_out = scratch_root / "outputs"
    scratch_out.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fanout_log = RESULTS_DIR / f"h3_rerun_{ts}_runs.jsonl"

    expected_repo = sha256_tree(ROOT, H3_FILES)
    expected_scratch = prepare_scratch_inputs(scratch_in)
    assert expected_repo == expected_scratch

    print(f"H3 Rerun {ts}")
    print(f"Frozen files: {len(H3_FILES)} (list sha256={H3_LIST_SHA256})")
    print(f"Scratch inputs (read-only): {scratch_in}")
    print(f"Scratch outputs: {scratch_out}")

    sample_cmd = build_batch_cmd(scratch_in, scratch_out / "<run_id>", 8, "<run_id>")
    print("Batch command:", " ".join(sample_cmd))

    print("Running pre-run engine probe + 5 sequential c=1 requests...", flush=True)
    prerunchk = pre_run_engine_check(ts)
    print(f"Pre-run check OK: sequential c=1 median = {prerunchk['sequential_c1_median_tok_s']} tok/s")

    hb = Heartbeat(f"{BASE_URL}/models")
    hb.start()
    all_runs: list[dict] = []
    try:
        # 1 discarded warmup per arm
        for arm, conc in [("c1", 1), ("c8", 8)]:
            rid = f"h3r-{ts}-{arm}-warmup"
            print(f"Running warmup {rid}...", flush=True)
            res = execute_one_run(
                run_id=rid, arm=arm, concurrency=conc, warmup=True,
                scratch_in=scratch_in, scratch_out_base=scratch_out,
                expected_scratch=expected_scratch, expected_repo=expected_repo,
                fanout_log=fanout_log,
            )
            all_runs.append(res)
            print(f"  ok={res['ok']} wall={res['wall_s']} agg={res['agg_tok_s']} overlap={res['real_overlap_peak']}")
            if res["engine_dead"]:
                raise RuntimeError(f"ABORT: engine died during warmup {rid}; stop without restarting.")

        # n=5 scored alternating pairs, up to MAX_RETRIES_PER_ARM retries per arm
        scored: dict[str, list[dict]] = {"c1": [], "c8": []}
        retries_used = {"c1": 0, "c8": 0}
        attempt = 0
        while len(scored["c1"]) < N_SCORED_PER_ARM or len(scored["c8"]) < N_SCORED_PER_ARM:
            attempt += 1
            for arm, conc in [("c1", 1), ("c8", 8)]:
                if len(scored[arm]) >= N_SCORED_PER_ARM:
                    continue
                idx = len(scored[arm]) + 1
                rid = f"h3r-{ts}-{arm}-r{attempt:02d}"
                print(f"Running {arm} ({idx}/{N_SCORED_PER_ARM}, id={rid})...", flush=True)
                res = execute_one_run(
                    run_id=rid, arm=arm, concurrency=conc, warmup=False,
                    scratch_in=scratch_in, scratch_out_base=scratch_out,
                    expected_scratch=expected_scratch, expected_repo=expected_repo,
                    fanout_log=fanout_log,
                )
                all_runs.append(res)
                print(
                    f"  ok={res['ok']} wall={res['wall_s']}s agg={res['agg_tok_s']} "
                    f"eff_c={res['effective_concurrency']} overlap={res['real_overlap_peak']} "
                    f"ratio={res['token_estimate_ratio']}"
                )
                if res["engine_dead"]:
                    raise RuntimeError(f"ABORT: engine died during {rid}; stop without restarting.")
                if res["ok"]:
                    scored[arm].append(res)
                elif retries_used[arm] < MAX_RETRIES_PER_ARM:
                    retries_used[arm] += 1
                    print(f"  FAILED ({arm}), retry {retries_used[arm]}/{MAX_RETRIES_PER_ARM}")
                else:
                    print(f"  FAILED ({arm}), retry budget exhausted")
                    break
            if any(retries_used[a] >= MAX_RETRIES_PER_ARM and len(scored[a]) < N_SCORED_PER_ARM for a in ("c1", "c8")):
                break
    finally:
        heartbeat_summary = hb.stop()

    has_enough = len(scored["c1"]) >= N_SCORED_PER_ARM and len(scored["c8"]) >= N_SCORED_PER_ARM
    c1_aggs = [r["agg_tok_s"] for r in scored["c1"] if r["agg_tok_s"] is not None]
    c8_aggs = [r["agg_tok_s"] for r in scored["c8"] if r["agg_tok_s"] is not None]

    c8_overlaps = [r["real_overlap_peak"] for r in scored["c8"]]
    c1_effs = [r["effective_concurrency"] for r in scored["c1"]]
    max_est = max((r["max_est_tokens"] for r in scored["c1"] + scored["c8"]), default=0)
    max_prompt = max((r["max_prompt_tokens"] for r in scored["c1"] + scored["c8"]), default=0)

    validity = {
        "c8_overlap_ge_6_all": bool(scored["c8"]) and all(v >= 6 for v in c8_overlaps),
        "c8_overlap_peaks": c8_overlaps,
        "c1_eff_conc_in_0_9_to_1_1_all": bool(scored["c1"]) and all(
            v is not None and 0.9 <= v <= 1.1 for v in c1_effs
        ),
        "c1_eff_concs": c1_effs,
        "max_est_tokens_le_1500": max_est <= 1500,
        "max_est_tokens": max_est,
        "max_prompt_tokens_le_8000": max_prompt <= 8000,
        "max_prompt_tokens": max_prompt,
        "input_hashes_unchanged": True,
        "at_least_5_per_arm": has_enough,
    }
    all_valid = all([
        validity["c8_overlap_ge_6_all"],
        validity["c1_eff_conc_in_0_9_to_1_1_all"],
        validity["max_prompt_tokens_le_8000"],
        validity["input_hashes_unchanged"],
        validity["at_least_5_per_arm"],
    ])

    summary: dict = {
        "verdict": "inconclusive" if not all_valid else "pending",
        "inconclusive": not all_valid,
        "c1_completed": len(scored["c1"]),
        "c8_completed": len(scored["c8"]),
        "retries_used": retries_used,
        "prerunchk_seq_c1_median_tok_s": prerunchk["sequential_c1_median_tok_s"],
        "heartbeat": {
            "n_samples": heartbeat_summary["n_samples"],
            "max_gap_s": heartbeat_summary["max_gap_s"],
            "errors": heartbeat_summary["errors"],
            "gaps_over_3x_interval": heartbeat_summary["gaps_over_3x_interval"],
        },
        "validity": validity,
    }
    if len(c1_aggs) == N_SCORED_PER_ARM and len(c8_aggs) == N_SCORED_PER_ARM:
        c1_med = statistics.median(c1_aggs)
        c8_med = statistics.median(c8_aggs)
        ratio = c8_med / c1_med if c1_med > 0 else 0.0
        u_stat, p_val = exact_mann_whitney_one_sided(c8_aggs, c1_aggs)
        passes_bar = (ratio >= 3.0 and u_stat >= 21 and p_val <= 0.05)
        verdict = (
            "inconclusive" if not all_valid else ("PASS" if passes_bar else "FAIL")
        )
        summary.update({
            "verdict": verdict,
            "c1_agg_tok_s_runs": c1_aggs,
            "c8_agg_tok_s_runs": c8_aggs,
            "c1_wall_s_runs": [r["wall_s"] for r in scored["c1"]],
            "c8_wall_s_runs": [r["wall_s"] for r in scored["c8"]],
            "c1_median_agg_tok_s": c1_med,
            "c8_median_agg_tok_s": c8_med,
            "ratio_c8_c1": ratio,
            "mann_whitney_u": u_stat,
            "one_sided_exact_p": p_val,
            "passes_bar": passes_bar,
            "c1_mean_length_rate": statistics.mean(r["length_rate"] for r in scored["c1"]),
            "c8_mean_length_rate": statistics.mean(r["length_rate"] for r in scored["c8"]),
            "c1_mean_output_tokens": statistics.mean(r["mean_output_tokens"] for r in scored["c1"]),
            "c8_mean_output_tokens": statistics.mean(r["mean_output_tokens"] for r in scored["c8"]),
        })

    out_path = RESULTS_DIR / f"h3_rerun_{ts}.json"
    out_path.write_text(
        json.dumps({
            "timestamp": datetime.now().isoformat(),
            "list_sha256": H3_LIST_SHA256,
            "files": H3_FILES,
            "instruction": H3_INSTRUCTION,
            "max_tokens": MAX_TOKENS,
            "scratch_root": str(scratch_root),
            "sample_command": sample_cmd,
            "input_sha256": expected_repo,
            "pre_run_engine_check": prerunchk,
            "heartbeat": heartbeat_summary,
            "runs": all_runs,
            "summary": summary,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved H3 rerun report to {out_path}")
    print("=== FINAL VERDICT BLOCK ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
