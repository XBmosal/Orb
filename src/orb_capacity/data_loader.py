"""Loading and normalization of 1-minute OHLCV data.

Responsibilities:

- pull raw bars from a :class:`MarketDataProvider`,
- normalize timestamps to ``America/New_York`` (handling naive/UTC input and
  daylight-saving transitions via pandas tz-aware timestamps),
- sort chronologically and drop exact duplicate timestamps,
- filter to the regular 09:30–16:00 session,
- return a clean, analysis-ready DataFrame.

Normalization is intentionally conservative: it fixes *representational* issues
(tz, ordering, duplicates, session window) but does NOT silently repair bad
prices — that is the job of :mod:`orb_capacity.validation`, which flags them.
"""

from __future__ import annotations

from datetime import time
from pathlib import Path

import pandas as pd

from .data_providers import EXCHANGE_TZ, REQUIRED_COLUMNS, MarketDataProvider, get_provider
from .logging_config import get_logger

log = get_logger(__name__)

REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16, 0)


def _normalize_timestamps(df: pd.DataFrame, tz: str = EXCHANGE_TZ) -> pd.DataFrame:
    """Return a copy with a tz-aware ``timestamp`` column in the exchange tz."""
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"], utc=False)
    if ts.dt.tz is None:
        # Assume naive timestamps are already exchange-local wall clock.
        ts = ts.dt.tz_localize(tz, ambiguous="infer", nonexistent="shift_forward")
    else:
        ts = ts.dt.tz_convert(tz)
    out["timestamp"] = ts
    return out


def normalize_bars(
    df: pd.DataFrame,
    tz: str = EXCHANGE_TZ,
    regular_hours_only: bool = True,
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """Normalize raw bars into a clean, sorted, session-filtered DataFrame.

    The returned frame has columns ``REQUIRED_COLUMNS`` plus a ``session_date``
    column (the exchange-local calendar date), sorted by timestamp with a fresh
    RangeIndex.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input frame missing required columns: {missing}")

    out = _normalize_timestamps(df[REQUIRED_COLUMNS], tz=tz)
    out = out.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    if drop_duplicates:
        before = len(out)
        out = out.drop_duplicates(subset="timestamp", keep="first").reset_index(drop=True)
        if len(out) != before:
            log.warning("Dropped %d duplicate-timestamp bars during normalization.", before - len(out))

    if regular_hours_only:
        t = out["timestamp"].dt.time
        mask = (t >= REGULAR_OPEN) & (t < REGULAR_CLOSE)
        out = out.loc[mask].reset_index(drop=True)

    out["session_date"] = out["timestamp"].dt.date
    return out


def load_bars(
    symbol: str = "SPY",
    source: str = "synthetic",
    data_dir: str | Path = "data/raw",
    seed: int = 42,
    provider: MarketDataProvider | None = None,
) -> pd.DataFrame:
    """Load and normalize bars for ``symbol`` from the chosen source."""
    provider = provider or get_provider(source, data_dir=data_dir, seed=seed)
    raw = provider.get_bars(symbol)
    bars = normalize_bars(raw)
    log.info("Loaded %d normalized bars for %s from source=%s", len(bars), symbol, source)
    return bars


def save_processed(df: pd.DataFrame, path: str | Path, parquet: bool = True) -> Path:
    """Persist a processed frame to CSV (and Parquet if available)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    if parquet:
        try:
            df.to_parquet(p.with_suffix(".parquet"), index=False)
        except Exception as exc:  # pyarrow optional; explicit, not silent
            log.warning("Parquet write skipped (%s): %s", p.with_suffix(".parquet"), exc)
    return p
