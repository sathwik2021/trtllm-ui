from __future__ import annotations

"""Shared constants + helpers for the black-box test suite in tests/.

Dependency rule for everything in this folder: Python standard library,
httpx, transformers. Nothing else.
"""

import json
import math
from pathlib import Path
from typing import Any
from itertools import combinations

import httpx

RESULTS_DIR = Path(__file__).resolve().parent / "results"

DIRECT_BASE = "http://127.0.0.1:8000/v1"
PROXY_BASE = "http://127.0.0.1:8420/proxy/qwen2-5-1-5b-instruct/v1"
BACKEND_BASE = "http://127.0.0.1:8420"
REQUEST_STATS_URL = "http://127.0.0.1:8420/api/request-stats"

MODEL_NAME = "Qwen2.5-1.5B-Instruct"
MODEL_DIR = r"D:\models\Qwen2.5-1.5B-Instruct"
DEPLOYMENT_ID = "qwen2-5-1-5b-instruct"
CONTAINER_NAME = "trtllm-ui-qwen2-5-1-5b-instruct"

TIMEOUT = httpx.Timeout(300.0, connect=10.0)


def save(name: str, payload: Any) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)


def encode_chat(user_text: str, tokenizer) -> list[int]:
    """Token ids for a single-turn user message as the server would render it."""
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=True,
        add_generation_prompt=True,
    )
    if hasattr(rendered, "keys"):
        rendered = rendered["input_ids"]
    if rendered and isinstance(rendered[0], list):
        rendered = rendered[0]
    return list(rendered)


def build_exact_prompt(target_tokens: int, tokenizer) -> tuple[str, int, int]:
    """Build a user string whose rendered chat prompt is as close as possible
    to exactly `target_tokens` tokens.

    Returns (user_text, rendered_tokens, target_tokens).
    """
    overhead = len(encode_chat("", tokenizer))
    if target_tokens <= overhead:
        return "", overhead, target_tokens

    corpus = (
        "The scheduler batches incoming requests and reclaims KV cache blocks "
        "when a sequence finishes. Throughput depends on how many requests can "
        "share the same forward pass without exceeding the memory budget. "
        "Latency, by contrast, grows once the batch is large because every "
        "extra sequence adds work to each decoding step. Measuring both "
        "together is the only way to know whether a setting helps or hurts."
    ).split()

    parts: list[str] = []
    idx = 0

    def rendered() -> int:
        return len(encode_chat(" ".join(parts), tokenizer))

    while rendered() < target_tokens:
        parts.append(corpus[idx % len(corpus)])
        idx += 1
        if idx > 100000:
            break

    while len(parts) > 1 and rendered() > target_tokens:
        parts.pop()

    pad = "abcdefghijklmnopqrstuvwxyz"
    pi = 0
    while rendered() < target_tokens and pi < 500:
        parts.append(pad[pi % len(pad)])
        pi += 1

    return " ".join(parts), rendered(), target_tokens


# ---------------------------------------------------------------- statistics


def mann_whitney_u(x: list[float], y: list[float]) -> dict[str, Any]:
    """Two-sided Mann-Whitney U test.

    Uses an exact permutation p-value when C(n1+n2, n1) is small enough to
    enumerate, otherwise a normal approximation with tie correction and a
    continuity correction. No scipy/numpy: pure standard library.
    """
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return {"error": "empty group"}

    combined = [(v, 0) for v in x] + [(v, 1) for v in y]
    combined.sort(key=lambda t: t[0])

    ranks = [0.0] * len(combined)
    tie_sizes: list[int] = []
    i = 0
    while i < len(combined):
        j = i
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg = ((i + 1) + j) / 2.0
        for k in range(i, j):
            ranks[k] = avg
        tie_sizes.append(j - i)
        i = j

    r1 = sum(ranks[k] for k in range(len(combined)) if combined[k][1] == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u = min(u1, u2)

    mu = n1 * n2 / 2.0
    n = n1 + n2
    tie_term = sum(t ** 3 - t for t in tie_sizes)
    var = (n1 * n2 / 12.0) * ((n + 1) - tie_term / (n * (n - 1))) if n > 1 else 0.0

    n_choose = math.comb(n, n1)
    if n_choose <= 200_000 and var > 0:
        # exact two-sided p: proportion of label assignments whose |U - mu|
        # is at least as large as the observed one.
        group1_ranks = [
            ranks[k] for k in range(n) if combined[k][1] == 0
        ]
        all_ranks = ranks
        observed = abs(u1 - mu)
        extreme = 0
        total = 0
        idxs = range(n)
        for subset in combinations(idxs, n1):
            s = sum(all_ranks[k] for k in subset)
            uu = s - n1 * (n1 + 1) / 2.0
            total += 1
            if abs(uu - mu) >= observed - 1e-9:
                extreme += 1
        p = extreme / total
        method = "exact"
        _ = group1_ranks
    else:
        z = (abs(u1 - mu) - 0.5) / math.sqrt(var)
        p = 2.0 * (1.0 - _norm_cdf(z))
        method = "normal_approx_tie_corrected"

    return {
        "n1": n1,
        "n2": n2,
        "u1": u1,
        "u2": u2,
        "u": u,
        "p_value_two_sided": p,
        "method": method,
    }


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    if n == 0:
        return float("nan")
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2.0
