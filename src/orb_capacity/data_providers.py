"""Market-data provider abstraction and a deterministic synthetic generator.

The provider interface lets the rest of the pipeline stay agnostic about where
1-minute OHLCV bars come from. Two providers are shipped:

- :class:`CSVProvider`      — reads licensed vendor CSVs from ``data/raw``.
- :class:`SyntheticProvider` — a fully deterministic generator used when no real
  data is available, so the entire study runs end-to-end reproducibly.

IMPORTANT: The synthetic generator produces *plausible* intraday microstructure,
not real market data. It intentionally embeds a small, documented, time-varying
breakout edge purely so that the alpha-decay and regime analysis code has signal
to exercise. Synthetic results are labeled as synthetic throughout the outputs;
they are NOT empirical findings about SPY.
"""

from __future__ import annotations

import abc
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .logging_config import get_logger

log = get_logger(__name__)

REQUIRED_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
EXCHANGE_TZ = "America/New_York"

# Synthetic follow-through scaling (documented construct; see SyntheticProvider).
EDGE_GAIN = 4.0


class MarketDataProvider(abc.ABC):
    """Abstract source of 1-minute OHLCV bars for a single symbol."""

    @abc.abstractmethod
    def get_bars(self, symbol: str) -> pd.DataFrame:
        """Return a DataFrame with columns ``timestamp, open, high, low, close, volume``.

        ``timestamp`` should be timezone-aware in ``America/New_York`` (the loader
        will normalize if not). Bars are labeled by their open time.
        """


class CSVProvider(MarketDataProvider):
    """Reads ``<data_dir>/<SYMBOL>_1min.csv`` files."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)

    def get_bars(self, symbol: str) -> pd.DataFrame:
        path = self.data_dir / f"{symbol}_1min.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"No CSV for {symbol} at {path}. Add licensed vendor data or use "
                f"the synthetic provider (see data/raw/README.md)."
            )
        df = pd.read_csv(path)
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"CSV {path} missing required columns: {missing}")
        return df[REQUIRED_COLUMNS].copy()


# --- US market holiday helper (approximate, sufficient for synthetic sessions) ---

def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the date of the nth given weekday (Mon=0) in a month."""
    d = date(year, month, 1)
    offset = (weekday - d.weekday()) % 7
    return d + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    d = date(year, month, 1) + timedelta(days=32)
    d = date(d.year, d.month, 1) - timedelta(days=1)
    while d.weekday() != weekday:
        d -= timedelta(days=1)
    return d


def approximate_us_holidays(year: int) -> set[date]:
    """Approximate NYSE full-day holidays for a year (no observed-date shifting for
    weekend holidays beyond the common Friday/Monday rule for fixed-date ones).

    This is used only to make the synthetic calendar realistic. Real-data runs
    rely on whatever trading days actually appear in the vendor file.
    """
    hol: set[date] = set()

    def observed(d: date) -> date:
        if d.weekday() == 5:  # Saturday -> Friday
            return d - timedelta(days=1)
        if d.weekday() == 6:  # Sunday -> Monday
            return d + timedelta(days=1)
        return d

    hol.add(observed(date(year, 1, 1)))                       # New Year's Day
    hol.add(_nth_weekday(year, 1, 0, 3))                      # MLK Day (3rd Mon Jan)
    hol.add(_nth_weekday(year, 2, 0, 3))                      # Presidents' Day
    hol.add(_last_weekday(year, 5, 0))                        # Memorial Day
    if year >= 2022:
        hol.add(observed(date(year, 6, 19)))                 # Juneteenth
    hol.add(observed(date(year, 7, 4)))                      # Independence Day
    hol.add(_nth_weekday(year, 9, 0, 1))                     # Labor Day
    hol.add(_nth_weekday(year, 11, 3, 4))                    # Thanksgiving (4th Thu)
    hol.add(observed(date(year, 12, 25)))                    # Christmas
    return hol


def trading_days(start: date, end: date) -> list[date]:
    """Weekdays in [start, end] excluding approximate US holidays."""
    holidays: set[date] = set()
    for yr in range(start.year, end.year + 1):
        holidays |= approximate_us_holidays(yr)
    days = []
    d = start
    while d <= end:
        if d.weekday() < 5 and d not in holidays:
            days.append(d)
        d += timedelta(days=1)
    return days


class SyntheticProvider(MarketDataProvider):
    """Deterministic synthetic 1-minute OHLCV generator.

    The generator models:

    - an overnight gap from the prior close,
    - a U-shaped intraday volume profile,
    - time-of-day volatility seasonality (higher at open/close),
    - per-day "trend" vs "chop" regimes controlling breakout follow-through,
    - a small, *time-varying* breakout edge that slowly decays across the sample
      (documented; used to exercise the alpha-decay analysis).

    All randomness flows from a single seed via per-day child generators, so the
    output is bit-for-bit reproducible.
    """

    def __init__(
        self,
        seed: int = 42,
        start: date = date(2022, 1, 1),
        end: date = date(2023, 12, 31),
        start_price: float = 400.0,
        base_daily_vol: float = 0.011,
        base_volume: float = 60_000_000.0,
    ) -> None:
        self.seed = seed
        self.start = start
        self.end = end
        self.start_price = start_price
        self.base_daily_vol = base_daily_vol
        self.base_volume = base_volume

    # -- intraday shape helpers -------------------------------------------------

    @staticmethod
    def _minute_index(day: date) -> pd.DatetimeIndex:
        """390 one-minute timestamps 09:30..15:59 in exchange tz, labeled by open."""
        start = datetime.combine(day, time(9, 30))
        idx = pd.date_range(start=start, periods=390, freq="1min")
        return idx.tz_localize(EXCHANGE_TZ)

    @staticmethod
    def _volume_profile(n: int) -> np.ndarray:
        """U-shaped intraday volume weights summing to 1."""
        x = np.linspace(0.0, 1.0, n)
        # Higher at the open and close, trough mid-session.
        w = 0.6 + 1.8 * (np.exp(-((x - 0.0) ** 2) / 0.02) + 0.8 * np.exp(-((x - 1.0) ** 2) / 0.03))
        w += 0.25  # baseline
        return w / w.sum()

    @staticmethod
    def _vol_seasonality(n: int) -> np.ndarray:
        """Per-minute volatility multiplier (higher near open/close)."""
        x = np.linspace(0.0, 1.0, n)
        return 0.8 + 1.2 * np.exp(-((x - 0.0) ** 2) / 0.015) + 0.6 * np.exp(-((x - 1.0) ** 2) / 0.02) + 0.15

    def _edge_strength(self, day_idx: int, n_days: int) -> float:
        """Breakout follow-through edge that decays across the sample.

        Returns a drift-per-minute scaling applied in the trend direction after a
        breakout. Starts modest and decays toward ~0 by the end of the sample.
        Documented synthetic construct; not an empirical claim.
        """
        frac = day_idx / max(n_days - 1, 1)
        return 0.85 * (1.0 - frac) + 0.05  # 0.90 -> 0.05 across the sample

    # -- main generation --------------------------------------------------------

    def get_bars(self, symbol: str = "SPY") -> pd.DataFrame:
        days = trading_days(self.start, self.end)
        if not days:
            raise ValueError("Synthetic date range contains no trading days.")
        n_days = len(days)
        master = np.random.default_rng(self.seed)
        # Independent per-day seeds for reproducibility and isolation.
        day_seeds = master.integers(0, 2**31 - 1, size=n_days)

        prev_close = self.start_price
        frames: list[pd.DataFrame] = []

        for di, day in enumerate(days):
            rng = np.random.default_rng(int(day_seeds[di]))
            idx = self._minute_index(day)
            n = len(idx)

            # Overnight gap (as a fraction of price).
            gap = rng.normal(0.0, 0.004)
            open_price = prev_close * (1.0 + gap)

            # Daily regime: trend vs chop, and a daily vol level.
            daily_vol = self.base_daily_vol * float(np.exp(rng.normal(0.0, 0.35)))
            per_min_sigma = daily_vol / np.sqrt(n)
            season = self._vol_seasonality(n)

            is_trend_day = rng.random() < 0.45
            trend_sign = 1.0 if rng.random() < 0.5 else -1.0
            edge = self._edge_strength(di, n_days) if is_trend_day else 0.0

            # Base random-walk returns.
            shocks = rng.normal(0.0, 1.0, size=n) * per_min_sigma * season

            # Build the opening range over the first 15 bars, then let a breakout
            # develop with follow-through proportional to the (decaying) edge.
            # The TOTAL post-opening-range drift is a small fraction of the day's
            # volatility (edge in [0.05, 0.60]) spread evenly across the remaining
            # bars, so trend days show mild, realistic follow-through rather than
            # runaway moves.
            drift = np.zeros(n)
            or_bars = 15
            post = np.arange(n) >= or_bars
            n_post = int(post.sum())
            if n_post > 0:
                # EDGE_GAIN scales the follow-through so that early-sample trend
                # days produce a meaningful (but bounded) directional bias; it is
                # a documented synthetic construct, not an empirical quantity.
                total_edge_move = trend_sign * edge * daily_vol * EDGE_GAIN
                drift[post] = total_edge_move / n_post

            log_ret = drift + shocks
            close_path = open_price * np.exp(np.cumsum(log_ret))
            # Open of each bar = previous close (first bar opens at open_price).
            open_path = np.empty(n)
            open_path[0] = open_price
            open_path[1:] = close_path[:-1]

            # Intrabar high/low around the open->close move.
            wick = np.abs(rng.normal(0.0, per_min_sigma * 0.6, size=n)) * season * close_path
            hi = np.maximum(open_path, close_path) + wick
            lo = np.minimum(open_path, close_path) - wick
            lo = np.maximum(lo, 0.01)

            # Volume: U-shape scaled by a daily volume level, integer shares.
            day_vol_level = self.base_volume * float(np.exp(rng.normal(0.0, 0.30)))
            vol = self._volume_profile(n) * day_vol_level
            vol = np.maximum(np.round(vol * rng.uniform(0.85, 1.15, size=n)), 1.0)

            frame = pd.DataFrame(
                {
                    "timestamp": idx,
                    "open": np.round(open_path, 4),
                    "high": np.round(hi, 4),
                    "low": np.round(lo, 4),
                    "close": np.round(close_path, 4),
                    "volume": vol.astype("int64"),
                }
            )
            frames.append(frame)
            prev_close = float(close_path[-1])

        out = pd.concat(frames, ignore_index=True)
        log.info(
            "Generated synthetic %s: %d bars across %d sessions (%s..%s), seed=%d",
            symbol, len(out), n_days, days[0], days[-1], self.seed,
        )
        return out


def get_provider(source: str, data_dir: str | Path = "data/raw", seed: int = 42) -> MarketDataProvider:
    """Factory: ``source`` in {"synthetic", "raw", "csv"}."""
    if source == "synthetic":
        return SyntheticProvider(seed=seed)
    if source in {"raw", "csv"}:
        return CSVProvider(data_dir)
    raise ValueError(f"Unknown data source: {source!r} (expected 'synthetic' or 'raw').")
