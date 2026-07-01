"""Market-regime labeling.

Regimes are assigned from simple, pre-registered proxies computed from data that
is available at (or before) trade time, using fixed tercile thresholds so the
categories are not re-tuned to flatter the results:

- volatility regime: relative opening-range width (OR width / OR high),
- volume regime: total session volume,
- gap regime: absolute overnight gap.

Thresholds are the 1/3 and 2/3 sample quantiles, computed ONCE on the
development partition and then applied to all trades (so the out-of-sample set
does not influence the thresholds).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LABELS = ["low", "medium", "high"]


def _tercile_edges(values: pd.Series) -> tuple[float, float]:
    q = values.quantile([1 / 3, 2 / 3])
    return float(q.iloc[0]), float(q.iloc[1])


def _label(values: pd.Series, lo: float, hi: float) -> pd.Series:
    def f(v: float) -> str:
        if v <= lo:
            return "low"
        if v <= hi:
            return "medium"
        return "high"

    return values.map(f)


def add_regimes(
    trade_log: pd.DataFrame,
    fit_partition: str | None = "development",
) -> pd.DataFrame:
    """Return a copy of ``trade_log`` with ``vol_regime``, ``volume_regime`` and
    ``gap_regime`` columns.

    Tercile edges are fit on ``fit_partition`` (default: development) to avoid
    letting the out-of-sample set influence the thresholds. If that partition is
    absent, edges are fit on the whole sample.
    """
    df = trade_log.copy()
    if len(df) == 0:
        for c in ("vol_regime", "volume_regime", "gap_regime"):
            df[c] = pd.Series(dtype=object)
        return df

    df["rel_or_width"] = df["opening_range_width"] / df["opening_range_high"].replace(0, np.nan)
    df["abs_overnight_gap"] = df["overnight_gap"].abs()

    fit = df
    if fit_partition and "development_or_test_partition" in df.columns:
        sub = df[df["development_or_test_partition"] == fit_partition]
        if len(sub) >= 3:
            fit = sub

    vlo, vhi = _tercile_edges(fit["rel_or_width"].dropna())
    ulo, uhi = _tercile_edges(fit["session_volume"].dropna())
    glo, ghi = _tercile_edges(fit["abs_overnight_gap"].dropna())

    df["vol_regime"] = _label(df["rel_or_width"].fillna(vlo), vlo, vhi)
    df["volume_regime"] = _label(df["session_volume"].fillna(ulo), ulo, uhi)
    df["gap_regime"] = _label(df["abs_overnight_gap"].fillna(glo), glo, ghi)
    return df


def regime_summary(
    trade_log: pd.DataFrame, regime_col: str = "vol_regime", r_col: str = "gross_r_multiple"
) -> pd.DataFrame:
    """Per-regime performance summary (count, mean R, win rate, profit factor)."""
    from .metrics import profit_factor

    rows = []
    for label in LABELS:
        sub = trade_log[trade_log[regime_col] == label]
        r = sub[r_col].to_numpy(dtype=float)
        rows.append(
            {
                "regime": label,
                "trade_count": int(len(sub)),
                "mean_r": float(np.mean(r)) if r.size else float("nan"),
                "median_r": float(np.median(r)) if r.size else float("nan"),
                "win_rate": float((r > 0).mean()) if r.size else float("nan"),
                "profit_factor": profit_factor(r) if r.size else float("nan"),
            }
        )
    return pd.DataFrame(rows)
