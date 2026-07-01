"""Session handling: grouping bars into trading days, extracting the opening
range, and performing the chronological development/test split by trading date.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date, time

import pandas as pd

from .config import BaselineConfig
from .logging_config import get_logger
from .models import OpeningRange

log = get_logger(__name__)


def _parse_hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def iter_sessions(bars: pd.DataFrame) -> Iterator[tuple[date, pd.DataFrame]]:
    """Yield ``(session_date, session_bars)`` in chronological order.

    ``session_bars`` is sorted by timestamp with a fresh RangeIndex.
    """
    if "session_date" not in bars.columns:
        bars = bars.copy()
        bars["session_date"] = pd.to_datetime(bars["timestamp"]).dt.date
    for day, grp in bars.groupby("session_date", sort=True):
        yield day, grp.sort_values("timestamp").reset_index(drop=True)


def extract_opening_range(
    session: pd.DataFrame,
    or_start: str,
    or_end: str,
    require_complete: bool = True,
    min_bars: int = 15,
) -> OpeningRange | None:
    """Extract the opening range from ``or_start``..``or_end`` inclusive.

    Returns ``None`` when the opening range is incomplete/invalid and
    ``require_complete`` is True (e.g. holidays, early data gaps).
    """
    t0 = _parse_hhmm(or_start)
    t1 = _parse_hhmm(or_end)
    ts = pd.to_datetime(session["timestamp"])
    tt = ts.dt.time
    mask = (tt >= t0) & (tt <= t1)
    or_bars = session.loc[mask]
    n = len(or_bars)
    if n == 0:
        return None
    if require_complete and n < min_bars:
        log.debug("Incomplete opening range: %d < %d bars", n, min_bars)
        return None

    high = float(or_bars["high"].max())
    low = float(or_bars["low"].min())
    if not (high > low):
        return None
    start_dt = or_bars["timestamp"].iloc[0].to_pydatetime()
    end_dt = or_bars["timestamp"].iloc[-1].to_pydatetime()
    return OpeningRange(start=start_dt, end=end_dt, high=high, low=low, n_bars=n)


def session_dates(bars: pd.DataFrame) -> list[date]:
    """Sorted unique trading dates present in ``bars``."""
    if "session_date" in bars.columns:
        return sorted(pd.unique(bars["session_date"]).tolist())
    return sorted(pd.unique(pd.to_datetime(bars["timestamp"]).dt.date).tolist())


def chronological_split(
    dates: list[date], development_fraction: float
) -> tuple[set[date], set[date]]:
    """Split trading dates chronologically into (development, test) sets.

    The split is by DATE, never by row, and never shuffled. The first
    ``development_fraction`` of dates are development; the remainder are the
    untouched out-of-sample test set.
    """
    if not 0.0 < development_fraction < 1.0:
        raise ValueError("development_fraction must be in (0, 1).")
    ordered = sorted(dates)
    n = len(ordered)
    cut = int(round(n * development_fraction))
    cut = max(1, min(cut, n - 1)) if n >= 2 else n
    dev = set(ordered[:cut])
    test = set(ordered[cut:])
    log.info(
        "Chronological split: %d dev dates (%s..%s), %d test dates (%s..%s)",
        len(dev), ordered[0], ordered[cut - 1] if cut else None,
        len(test), ordered[cut] if cut < n else None, ordered[-1],
    )
    return dev, test


def partition_label(session_date: date, dev_dates: set[date]) -> str:
    """Return 'development' or 'test' for a session date."""
    return "development" if session_date in dev_dates else "test"


def eod_exit_index(session: pd.DataFrame, eod_time: str) -> int | None:
    """Index (into ``session``) of the first bar at/after the EOD exit time.

    Returns the last bar index if no bar is at/after the exit time (forced exit
    on the final available bar), or ``None`` for an empty session.
    """
    if len(session) == 0:
        return None
    t = _parse_hhmm(eod_time)
    tt = pd.to_datetime(session["timestamp"]).dt.time
    at_or_after = session.index[tt >= t]
    if len(at_or_after):
        return int(at_or_after[0])
    return int(session.index[-1])


def build_split(bars: pd.DataFrame, cfg: BaselineConfig) -> tuple[set[date], set[date]]:
    """Convenience: compute the dev/test split from bars using the baseline config."""
    return chronological_split(session_dates(bars), cfg.development_fraction)
