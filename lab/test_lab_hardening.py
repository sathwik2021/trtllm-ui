"""Lab hardening tests (no scipy needed)."""
from __future__ import annotations

import math

import pytest

import lab_backend as B
import lab_tests as T


def test_num_rejects_non_finite_and_non_numbers():
    assert B._num("5") is None
    assert B._num(True) is None
    assert B._num(float("nan")) is None
    assert B._num(7) == 7


def test_clean_usage_drops_markup_and_non_dicts():
    assert B._clean_usage("<img onerror=x>") == {}
    assert B._clean_usage({"prompt_tokens": "<b>", "completion_tokens": 3}) == {"completion_tokens": 3}


def test_coerce_params_rejects_nan_and_caps_concurrency():
    sp = next(t for t in T.CATALOG if any(p["type"] == "float" for p in t["params"]))
    p = next(p for p in sp["params"] if p["type"] == "float")
    with pytest.raises(Exception):
        T.coerce_params(sp, {p["key"]: float("nan")})
    sp2 = T.spec("rate_ab")
    il = next(p for p in sp2["params"] if p["type"] == "intlist")
    assert il.get("max") == 64
