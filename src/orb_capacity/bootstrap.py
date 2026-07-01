"""Dependence-preserving bootstrap resamplers.

The Monte Carlo engine resamples the *ordered* trade ledger. Because a trade is a
row, resampling by row index automatically preserves each observation's related
variables (gross R, direction, entry/exit volume, regime, OR width, date, ...).

Isolated iid shuffling of trade outcomes is available but discouraged: it ignores
temporal dependence. Block methods preserve short-range dependence; the
regime-conditioned method preserves the regime composition of the sample.

All samplers return integer index arrays into the ordered ledger and use a
supplied :class:`numpy.random.Generator` for reproducibility.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VALID_METHODS = {"iid", "day", "week", "moving_block", "stationary_block", "regime"}


def _target(n: int, target_n: int | None) -> int:
    return n if target_n is None else int(target_n)


def iid_indices(n: int, rng: np.random.Generator, target_n: int | None = None) -> np.ndarray:
    """Independent resampling of single trades (a 'day' block of size 1)."""
    return rng.integers(0, n, size=_target(n, target_n))


def moving_block_indices(
    n: int, block_size: int, rng: np.random.Generator, target_n: int | None = None
) -> np.ndarray:
    """Moving-block bootstrap with fixed block length ``block_size``.

    Blocks are contiguous runs of the ordered ledger, so within-block ordering
    (and hence short-range dependence) is retained exactly.
    """
    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    tgt = _target(n, target_n)
    if n <= block_size:
        return iid_indices(n, rng, tgt)
    n_blocks = int(np.ceil(tgt / block_size))
    max_start = n - block_size
    starts = rng.integers(0, max_start + 1, size=n_blocks)
    idx = np.concatenate([np.arange(s, s + block_size) for s in starts])
    return idx[:tgt]


def stationary_block_indices(
    n: int, expected_block: int, rng: np.random.Generator, target_n: int | None = None
) -> np.ndarray:
    """Politis-Romano stationary bootstrap.

    Block lengths are geometric with mean ``expected_block``; start points are
    uniform; indices wrap around the ledger. This yields a (weakly) stationary
    resample, appropriate when there is no reason to privilege particular
    block boundaries.
    """
    if expected_block < 1:
        raise ValueError("expected_block must be >= 1")
    tgt = _target(n, target_n)
    p = 1.0 / expected_block
    out = np.empty(tgt, dtype=int)
    i = 0
    cur = int(rng.integers(0, n))
    while i < tgt:
        out[i] = cur
        i += 1
        if rng.random() < p:
            cur = int(rng.integers(0, n))  # start a new block
        else:
            cur = (cur + 1) % n            # continue the current block (wrap)
    return out


def regime_indices(
    regimes: np.ndarray, rng: np.random.Generator, target_n: int | None = None
) -> np.ndarray:
    """Regime-conditioned bootstrap: resample within each regime stratum,
    preserving the observed regime proportions.
    """
    n = regimes.shape[0]
    tgt = _target(n, target_n)
    out = np.empty(tgt, dtype=int)
    all_idx = np.arange(n)
    # Assign each output slot to a regime in proportion to the observed counts.
    labels, counts = np.unique(regimes, return_counts=True)
    props = counts / counts.sum()
    slot_labels = rng.choice(labels, size=tgt, p=props)
    for lab in labels:
        pool = all_idx[regimes == lab]
        mask = slot_labels == lab
        out[mask] = rng.choice(pool, size=int(mask.sum()), replace=True)
    return out


def resample_indices(
    trade_log: pd.DataFrame,
    method: str,
    rng: np.random.Generator,
    block_size: int = 5,
    target_n: int | None = None,
    regime_col: str = "vol_regime",
) -> np.ndarray:
    """Dispatch to the requested resampler and return index positions [0..n)."""
    n = len(trade_log)
    if n == 0:
        return np.array([], dtype=int)
    if method not in VALID_METHODS:
        raise ValueError(f"Unknown bootstrap method {method!r}; valid: {sorted(VALID_METHODS)}")
    if method in {"iid", "day"}:
        return iid_indices(n, rng, target_n)
    if method == "week":
        return moving_block_indices(n, 5, rng, target_n)
    if method == "moving_block":
        return moving_block_indices(n, block_size, rng, target_n)
    if method == "stationary_block":
        return stationary_block_indices(n, block_size, rng, target_n)
    if method == "regime":
        if regime_col not in trade_log.columns:
            raise ValueError(f"regime bootstrap needs column {regime_col!r}")
        return regime_indices(trade_log[regime_col].to_numpy(), rng, target_n)
    raise AssertionError("unreachable")
