"""Shared pytest fixtures and deterministic session builders.

The builders construct tiny, hand-specified single-session bar frames so that
strategy/execution outcomes are known exactly and can be asserted without any
randomness.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from orb_capacity.config import load_baseline_config
from orb_capacity.data_loader import normalize_bars

TZ = "America/New_York"


def make_session(
    bars: list[tuple[str, float, float, float, float, float]],
    day: str = "2022-03-01",
) -> pd.DataFrame:
    """Build a normalized single-session frame.

    ``bars`` is a list of ``(hh:mm, open, high, low, close, volume)``.
    """
    rows = []
    for hhmm, o, h, low, c, v in bars:
        hh, mm = hhmm.split(":")
        ts = datetime.fromisoformat(f"{day}T{int(hh):02d}:{int(mm):02d}:00")
        rows.append({"timestamp": ts, "open": o, "high": h, "low": low, "close": c, "volume": v})
    df = pd.DataFrame(rows)
    return normalize_bars(df)


def flat_opening_range(
    high: float = 100.0, low: float = 99.0, vol: float = 10000.0
) -> list[tuple[str, float, float, float, float, float]]:
    """15 opening-range bars (09:30..09:44) bounded by [low, high]."""
    out = []
    mid = (high + low) / 2
    for m in range(15):
        hh, mm = divmod(30 + m, 60)
        out.append((f"{9 + hh}:{mm:02d}", mid, high, low, mid, vol))
    return out


@pytest.fixture(scope="session")
def baseline_cfg():
    return load_baseline_config()


@pytest.fixture(scope="session")
def synthetic_trade_log():
    """A modest real backtest over the deterministic synthetic dataset."""
    from orb_capacity.backtest import run_backtest
    from orb_capacity.data_loader import load_bars
    from orb_capacity.regimes import add_regimes
    from orb_capacity.validation import attach_quality_flags

    cfg = load_baseline_config()
    bars = attach_quality_flags(load_bars(source="synthetic", seed=42))
    return add_regimes(run_backtest(bars, cfg)), bars, cfg
