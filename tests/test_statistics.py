import numpy as np

from orb_capacity.statistics import (
    bootstrap_ci,
    ci_contains_zero,
    describe,
    early_vs_late,
    percentile_interval,
)


def test_describe_basic():
    s = describe([1, 2, 3, 4, 5])
    assert s.n == 5
    assert s.mean == 3.0
    assert s.median == 3.0


def test_percentile_interval_ordered():
    lo, hi = percentile_interval(np.arange(100), 5, 95)
    assert lo < hi


def test_bootstrap_ci_reproducible():
    x = np.random.default_rng(0).normal(size=200)
    r1 = bootstrap_ci(x, np.mean, n_boot=1000, seed=42)
    r2 = bootstrap_ci(x, np.mean, n_boot=1000, seed=42)
    assert r1 == r2


def test_bootstrap_ci_brackets_point():
    x = np.ones(100) * 5.0
    pt, lo, hi = bootstrap_ci(x, np.mean, n_boot=500, seed=1)
    assert lo <= pt <= hi


def test_ci_contains_zero():
    assert ci_contains_zero(-1.0, 1.0)
    assert not ci_contains_zero(0.5, 1.5)


def test_early_vs_late_detects_shift():
    # First half mean 1, second half mean -1 -> difference clearly negative.
    x = np.concatenate([np.ones(100), -np.ones(100)])
    res = early_vs_late(x, seed=0, n_boot=500)
    assert res["diff"] < 0
    assert res["diff_hi"] < 0  # CI excludes zero


def test_block_bootstrap_runs():
    x = np.arange(50.0)
    pt, lo, hi = bootstrap_ci(x, np.mean, n_boot=200, seed=3, block_size=5)
    assert lo <= pt <= hi
