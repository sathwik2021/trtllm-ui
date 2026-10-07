"""Cross-check lab_stats against scipy (scipy is a test-only dependency)."""
from __future__ import annotations

import math
import random

import pytest

import lab_stats as S

scipy_stats = pytest.importorskip("scipy.stats")


def _rand(n, seed, shift=0.0, ties=False):
    r = random.Random(seed)
    return [round(r.gauss(shift, 1), 1 if ties else 6) for _ in range(n)]


@pytest.mark.parametrize("seed", range(12))
def test_exact_matches_scipy_no_ties(seed):
    a, b = _rand(6, seed), _rand(7, seed + 100, shift=0.8)
    mine = S.mann_whitney(a, b)
    ref = scipy_stats.mannwhitneyu(a, b, alternative="two-sided", method="exact")
    assert mine["method"] == "exact permutation"
    assert math.isclose(mine["u"], ref.statistic, abs_tol=1e-9)
    assert math.isclose(mine["p"], ref.pvalue, rel_tol=1e-9, abs_tol=1e-12)


@pytest.mark.parametrize("seed", range(8))
def test_asymptotic_matches_scipy_with_ties(seed):
    a, b = _rand(25, seed, ties=True), _rand(30, seed + 50, shift=0.4, ties=True)
    mine = S.mann_whitney(a, b)
    ref = scipy_stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic", use_continuity=True)
    assert "normal approx" in mine["method"]
    assert math.isclose(mine["p"], ref.pvalue, rel_tol=1e-9)


def test_exact_with_ties_is_a_valid_permutation_test():
    a, b = [1, 1, 2, 3], [3, 4, 4, 5]
    r = S.mann_whitney(a, b)
    assert 0 < r["p"] <= 1 and r["method"] == "exact permutation"


def test_minimum_achievable_p():
    r = S.mann_whitney([1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12])
    assert math.isclose(r["p"], 2 / 924) and math.isclose(r["min_p"], 2 / 924)


def test_cliffs_delta_extremes_and_labels():
    assert S.cliffs_delta([5, 6], [1, 2])["delta"] == 1.0
    assert S.cliffs_delta([1, 2], [5, 6])["delta"] == -1.0
    assert S.cliffs_delta([1, 2, 3], [1, 2, 3])["delta"] == 0.0
    assert S.cliffs_delta([5, 6], [1, 2])["label"] == "large"


def test_holm_matches_manual():
    adj = S.holm([0.01, 0.04, 0.03])
    assert [round(x, 6) for x in adj] == [0.03, 0.06, 0.06]
    assert S.holm([None, 0.5]) == [None, 0.5]


def test_wilson_matches_reference():
    p, lo, hi = S.wilson(8, 10)
    assert math.isclose(p, 0.8)
    assert math.isclose(lo, 0.4902, abs_tol=1e-3) and math.isclose(hi, 0.9433, abs_tol=1e-3)


def test_spearman_matches_scipy():
    x = [1, 2, 3, 4, 5, 6.5]
    y = [2, 1, 4, 3, 7, 6]
    assert math.isclose(S.spearman(x, y), scipy_stats.spearmanr(x, y).statistic, rel_tol=1e-9)


def test_sign_flip_exact_all_positive():
    r = S.sign_flip_p([1.0] * 8)
    assert math.isclose(r["p"], 2 / 256)


def test_clean_never_turns_missing_into_zero():
    assert S.clean([1, None, float("nan"), float("inf"), "x", 2]) == [1.0, 2.0]


def test_bootstrap_is_reproducible():
    v = [1, 2, 3, 4, 5, 6]
    assert S.bootstrap_ci(v, seed=3) == S.bootstrap_ci(v, seed=3)


def test_compare_groups_flags_small_n():
    out = S.compare_groups([1, 2, 3], [4, 5, 6])
    assert out["warning"] == S.SMALL_N_WARNING
