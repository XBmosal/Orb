"""Statistical summaries and resampling-based confidence intervals.

Kept deliberately small and explicit. Confidence intervals are reported with an
honest note when they include zero; nothing here converts a positive average
into a claim of proven alpha.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass
class Summary:
    """Descriptive summary of a 1-D sample."""

    n: int
    mean: float
    median: float
    std: float
    sem: float
    p5: float
    p95: float

    def as_dict(self) -> dict[str, float]:
        return {
            "n": self.n,
            "mean": self.mean,
            "median": self.median,
            "std": self.std,
            "sem": self.sem,
            "p5": self.p5,
            "p95": self.p95,
        }


def describe(x: Sequence[float]) -> Summary:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    n = a.size
    if n == 0:
        nan = float("nan")
        return Summary(0, nan, nan, nan, nan, nan, nan)
    std = float(a.std(ddof=1)) if n > 1 else 0.0
    return Summary(
        n=n,
        mean=float(a.mean()),
        median=float(np.median(a)),
        std=std,
        sem=std / np.sqrt(n) if n > 0 else float("nan"),
        p5=float(np.percentile(a, 5)),
        p95=float(np.percentile(a, 95)),
    )


def percentile_interval(x: Sequence[float], lower: float = 2.5, upper: float = 97.5) -> tuple[float, float]:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return (float("nan"), float("nan"))
    return float(np.percentile(a, lower)), float(np.percentile(a, upper))


def bootstrap_ci(
    x: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
    block_size: int = 1,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI for ``statistic``.

    Returns ``(point_estimate, lo, hi)``. When ``block_size > 1`` a moving-block
    bootstrap preserves short-range temporal dependence (appropriate for a
    time-ordered trade series). Uses a reproducible NumPy Generator.
    """
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    n = a.size
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    point = float(statistic(a))
    stats = np.empty(n_boot)
    if block_size <= 1:
        idx = rng.integers(0, n, size=(n_boot, n))
        for b in range(n_boot):
            stats[b] = statistic(a[idx[b]])
    else:
        n_blocks = int(np.ceil(n / block_size))
        max_start = max(n - block_size, 0)
        for b in range(n_boot):
            starts = rng.integers(0, max_start + 1, size=n_blocks)
            sample = np.concatenate([a[s : s + block_size] for s in starts])[:n]
            stats[b] = statistic(sample)
    lo = float(np.percentile(stats, 100 * alpha / 2))
    hi = float(np.percentile(stats, 100 * (1 - alpha / 2)))
    return point, lo, hi


def ci_contains_zero(lo: float, hi: float) -> bool:
    return lo <= 0.0 <= hi


def early_vs_late(x: Sequence[float], seed: int = 42, n_boot: int = 10_000) -> dict[str, float]:
    """Compare the mean of the first vs second half of a time-ordered sample.

    Returns the two means, their difference, and a bootstrap CI for the
    difference. A CI that excludes zero is *consistent with* a change over time;
    it does not, by itself, establish a cause.
    """
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    n = a.size
    if n < 4:
        return {"early_mean": float("nan"), "late_mean": float("nan"),
                "diff": float("nan"), "diff_lo": float("nan"), "diff_hi": float("nan")}
    half = n // 2
    early, late = a[:half], a[half:]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        e = early[rng.integers(0, early.size, early.size)]
        late_bs = late[rng.integers(0, late.size, late.size)]
        diffs[b] = late_bs.mean() - e.mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "early_mean": float(early.mean()),
        "late_mean": float(late.mean()),
        "diff": float(late.mean() - early.mean()),
        "diff_lo": float(lo),
        "diff_hi": float(hi),
    }
