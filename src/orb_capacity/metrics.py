"""Performance metrics.

Small, independently testable functions operating on 1-D arrays of per-trade
outcomes (R multiples or dollar P&L), plus a ``compute_metrics`` aggregator that
returns the full required metric set as a plain dict. No hidden state.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


def _arr(x: Sequence[float] | np.ndarray | pd.Series) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    return a[np.isfinite(a)]


def win_rate(r: Sequence[float]) -> float:
    a = _arr(r)
    return float((a > 0).mean()) if a.size else float("nan")


def gross_profit(pnl: Sequence[float]) -> float:
    a = _arr(pnl)
    return float(a[a > 0].sum())


def gross_loss(pnl: Sequence[float]) -> float:
    """Absolute value of the sum of losing trades (>= 0)."""
    a = _arr(pnl)
    return float(-a[a < 0].sum())


def profit_factor(pnl: Sequence[float]) -> float:
    """Gross profit / gross loss. ``inf`` if there are no losses and some profit."""
    gp, gl = gross_profit(pnl), gross_loss(pnl)
    if gl == 0:
        return float("inf") if gp > 0 else float("nan")
    return gp / gl


def average_winner(pnl: Sequence[float]) -> float:
    a = _arr(pnl)
    w = a[a > 0]
    return float(w.mean()) if w.size else 0.0


def average_loser(pnl: Sequence[float]) -> float:
    a = _arr(pnl)
    losers = a[a < 0]
    return float(losers.mean()) if losers.size else 0.0


def expectancy(pnl: Sequence[float]) -> float:
    a = _arr(pnl)
    return float(a.mean()) if a.size else float("nan")


def max_drawdown(pnl: Sequence[float]) -> float:
    """Maximum peak-to-trough drawdown of the cumulative equity curve (>= 0).

    Defined on the cumulative sum of per-trade P&L (or R). Returns the largest
    drop from a running maximum; 0 for a monotonically rising curve.
    """
    a = _arr(pnl)
    if a.size == 0:
        return 0.0
    equity = np.cumsum(a)
    running_max = np.maximum.accumulate(equity)
    drawdowns = running_max - equity
    return float(drawdowns.max())


def sharpe_ratio(returns: Sequence[float], periods_per_year: int | None = None) -> float:
    """Sharpe ratio of a return series.

    If ``periods_per_year`` is given, the result is annualized by
    ``sqrt(periods_per_year)``. Only use annualization when the return frequency
    and horizon are well defined and documented (see the paper's Limitations).
    """
    a = _arr(returns)
    if a.size < 2 or a.std(ddof=1) == 0:
        return float("nan")
    sr = a.mean() / a.std(ddof=1)
    if periods_per_year:
        sr *= np.sqrt(periods_per_year)
    return float(sr)


def cumulative_pnl(pnl: Sequence[float]) -> float:
    return float(_arr(pnl).sum())


def compute_metrics(
    df: pd.DataFrame,
    r_col: str = "gross_r_multiple",
    pnl_col: str | None = None,
    direction_col: str = "direction",
) -> dict[str, Any]:
    """Compute the full required metric set from a trade DataFrame.

    ``r_col`` holds per-trade R multiples; ``pnl_col`` (if given) holds per-trade
    dollar P&L used for the dollar-based aggregates. When ``pnl_col`` is None the
    R column doubles as the P&L series (1R = 1 unit), which is appropriate for the
    frozen baseline reported in R.
    """
    r = df[r_col].to_numpy(dtype=float) if len(df) else np.array([])
    pnl = df[pnl_col].to_numpy(dtype=float) if (pnl_col and len(df)) else r

    out: dict[str, Any] = {
        "trade_count": int(len(df)),
        "win_rate": win_rate(r),
        "gross_profit": gross_profit(pnl),
        "gross_loss": gross_loss(pnl),
        "profit_factor": profit_factor(pnl),
        "average_winner": average_winner(pnl),
        "average_loser": average_loser(pnl),
        "expectancy": expectancy(pnl),
        "mean_r": float(np.mean(r)) if r.size else float("nan"),
        "median_r": float(np.median(r)) if r.size else float("nan"),
        "std_r": float(np.std(r, ddof=1)) if r.size > 1 else float("nan"),
        "cumulative_pnl": cumulative_pnl(pnl),
        "max_drawdown": max_drawdown(pnl),
    }

    if direction_col in df.columns and len(df):
        for side in ("long", "short"):
            sub = df[df[direction_col] == side]
            rr = sub[r_col].to_numpy(dtype=float)
            out[f"{side}_trade_count"] = int(len(sub))
            out[f"{side}_mean_r"] = float(np.mean(rr)) if rr.size else float("nan")
            out[f"{side}_win_rate"] = win_rate(rr)
            pp = sub[pnl_col].to_numpy(dtype=float) if pnl_col else rr
            out[f"{side}_profit_factor"] = profit_factor(pp)
    return out


def exit_reason_breakdown(df: pd.DataFrame, col: str = "exit_reason") -> dict[str, int]:
    """Counts per exit reason (target/stop/time/gap...)."""
    if col not in df.columns or not len(df):
        return {}
    return {str(k): int(v) for k, v in df[col].value_counts().items()}
