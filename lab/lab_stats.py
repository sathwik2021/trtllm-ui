"""Small, dependency-free statistics used by the TRT-LLM lab.

Design rules (why this file exists instead of "just call scipy"):
  * pure stdlib -> nothing extra to install next to trtllm-ui
  * exact permutation p-values for small samples (lab runs have n = 5..12,
    where the normal approximation is unreliable)
  * every comparison returns effect size + CI + p together, never p alone
  * invalid / missing samples are dropped (never turned into 0.0)

All randomness uses a *local* random.Random(seed): results are reproducible.
"""
from __future__ import annotations

import itertools
import math
import random
from typing import Callable, Optional, Sequence

SMALL_N_WARNING = "Inferential tests should be interpreted cautiously at this sample size."


def clean(values: Sequence[Optional[float]]) -> list[float]:
    """Drop None / NaN / inf. Missing data is never coerced to zero."""
    out: list[float] = []
    for v in values:
        if v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return out


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Linear-interpolated percentile, q in [0, 100]."""
    v = sorted(clean(values))
    if not v:
        return None
    if len(v) == 1:
        return v[0]
    pos = (len(v) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def median(values: Sequence[float]) -> Optional[float]:
    return percentile(values, 50)


def summarize(values: Sequence[Optional[float]]) -> dict:
    v = clean(values)
    if not v:
        return {"n": 0}
    mean = sum(v) / len(v)
    sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else None
    return {
        "n": len(v), "min": min(v), "q1": percentile(v, 25), "median": percentile(v, 50),
        "q3": percentile(v, 75), "max": max(v), "mean": mean, "sd": sd,
    }


def midranks(values: Sequence[float]) -> list[float]:
    """1-based ranks with ties replaced by their average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def mann_whitney(a: Sequence[float], b: Sequence[float]) -> dict:
    """Two-sided Mann-Whitney U test of a vs b.

    Exact permutation p-value when n1+n2 <= 20 (correct with ties, because it
    permutes the actual mid-ranks); otherwise normal approximation with tie and
    continuity correction. Returns U for group a.
    """
    a, b = clean(a), clean(b)
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return {"u": None, "p": None, "method": "n/a", "n1": n1, "n2": n2}
    n = n1 + n2
    ranks = midranks(a + b)
    r1 = sum(ranks[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    center = n1 * (n + 1) / 2.0
    if n <= 20:
        obs = abs(r1 - center)
        total = extreme = 0
        for idx in itertools.combinations(range(n), n1):
            s = sum(ranks[i] for i in idx)
            total += 1
            if abs(s - center) >= obs - 1e-9:
                extreme += 1
        p, method = extreme / total, "exact permutation"
        min_p = 2.0 / total if total else None
    else:
        counts: dict[float, int] = {}
        for x in a + b:
            counts[x] = counts.get(x, 0) + 1
        tie_term = sum(t ** 3 - t for t in counts.values())
        var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1)))
        if var <= 0:
            p = 1.0
        else:
            z = (abs(u1 - n1 * n2 / 2.0) - 0.5) / math.sqrt(var)
            p = math.erfc(max(z, 0.0) / math.sqrt(2.0))
        method, min_p = "normal approx (tie+continuity corrected)", None
    return {"u": u1, "p": min(1.0, p), "method": method, "n1": n1, "n2": n2, "min_p": min_p}


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> dict:
    """Cliff's delta = P(a>b) - P(a<b), with the usual small/medium/large label."""
    a, b = clean(a), clean(b)
    if not a or not b:
        return {"delta": None, "label": "n/a"}
    gt = sum(1 for x in a for y in b if x > y)
    lt = sum(1 for x in a for y in b if x < y)
    d = (gt - lt) / (len(a) * len(b))
    m = abs(d)
    label = "negligible" if m < 0.147 else "small" if m < 0.33 else "medium" if m < 0.474 else "large"
    return {"delta": d, "label": label}


def bootstrap_ci(values: Sequence[float], seed: int, stat: Callable[[Sequence[float]], Optional[float]] = median,
                 n_boot: int = 5000, alpha: float = 0.05) -> tuple[Optional[float], Optional[float]]:
    v = clean(values)
    if len(v) < 2:
        return (None, None)
    rng = random.Random(seed)
    k = len(v)
    stats = sorted(s for s in (stat([v[rng.randrange(k)] for _ in range(k)]) for _ in range(n_boot)) if s is not None)
    return (percentile(stats, 100 * alpha / 2), percentile(stats, 100 * (1 - alpha / 2)))


def bootstrap_diff_ci(a: Sequence[float], b: Sequence[float], seed: int,
                      stat: Callable[[Sequence[float]], Optional[float]] = median,
                      n_boot: int = 5000, alpha: float = 0.05) -> tuple[Optional[float], Optional[float]]:
    """CI for stat(a) - stat(b), resampling each group independently."""
    a, b = clean(a), clean(b)
    if len(a) < 2 or len(b) < 2:
        return (None, None)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        sa = stat([a[rng.randrange(len(a))] for _ in range(len(a))])
        sb = stat([b[rng.randrange(len(b))] for _ in range(len(b))])
        if sa is not None and sb is not None:
            diffs.append(sa - sb)
    diffs.sort()
    return (percentile(diffs, 100 * alpha / 2), percentile(diffs, 100 * (1 - alpha / 2)))


def holm(pvals: Sequence[Optional[float]]) -> list[Optional[float]]:
    """Holm-Bonferroni adjusted p-values (None stays None)."""
    idx = [i for i, p in enumerate(pvals) if p is not None]
    order = sorted(idx, key=lambda i: pvals[i])  # type: ignore[index]
    m = len(order)
    adj: list[Optional[float]] = [None] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])  # type: ignore[operator]
        running = max(running, val)
        adj[i] = running
    return adj


def sign_flip_p(x: Sequence[float], seed: int = 0, mc_samples: int = 20000) -> dict:
    """Two-sided sign-flip permutation test of H0: mean(x) == 0 (paired data).

    Exact for n <= 16, Monte-Carlo (seeded) above that.
    """
    v = clean(x)
    n = len(v)
    if n == 0:
        return {"p": None, "method": "n/a", "n": 0}
    obs = abs(sum(v))
    if n <= 16:
        total = extreme = 0
        for signs in itertools.product((1, -1), repeat=n):
            total += 1
            if abs(sum(s * t for s, t in zip(signs, v))) >= obs - 1e-12:
                extreme += 1
        return {"p": extreme / total, "method": "exact sign-flip", "n": n, "min_p": 2.0 / total}
    rng = random.Random(seed)
    ext = sum(1 for _ in range(mc_samples)
              if abs(sum(t if rng.random() < 0.5 else -t for t in v)) >= obs - 1e-12)
    return {"p": (ext + 1) / (mc_samples + 1), "method": f"Monte-Carlo sign-flip ({mc_samples})", "n": n}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Wilson score interval for a proportion -> (p_hat, lo, hi)."""
    if n <= 0:
        return (None, None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) != len(y) or len(x) < 3:
        return None
    rx, ry = midranks(list(x)), midranks(list(y))
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return None if den == 0 else num / den


def compare_groups(a: Sequence[float], b: Sequence[float], seed: int = 0) -> dict:
    """Everything a reviewer wants together: medians, ratio, diff CI, U/p, delta."""
    a, b = clean(a), clean(b)
    ma, mb = median(a), median(b)
    mw = mann_whitney(a, b)
    lo, hi = bootstrap_diff_ci(a, b, seed)
    out = {
        "n_a": len(a), "n_b": len(b), "median_a": ma, "median_b": mb,
        "diff_median": None if ma is None or mb is None else ma - mb,
        "diff_ci95": [lo, hi],
        "ratio_median": None if not mb else (ma / mb if ma is not None else None),
        "mw": mw, "cliffs": cliffs_delta(a, b),
    }
    if min(len(a), len(b)) < 30:
        out["warning"] = SMALL_N_WARNING
    return out
