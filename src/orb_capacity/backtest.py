"""Event-driven backtester.

Iterates sessions in chronological order, runs the frozen strategy on each, and
assembles the required one-row-per-trade log. Auxiliary per-session fields
(overnight gap, session volume) are computed for later regime/decay analysis.

No future session is ever consulted, and the development/test partition is
assigned by trading date so the out-of-sample set stays untouched.
"""

from __future__ import annotations

import pandas as pd

from .config import BaselineConfig
from .logging_config import get_logger
from .models import TRADE_LOG_COLUMNS, Trade
from .sessions import (
    build_split,
    iter_sessions,
    partition_label,
)
from .strategy import simulate_session
from .validation import attach_quality_flags

log = get_logger(__name__)


def _session_quality_flags(session: pd.DataFrame, idxs: list[int]) -> str:
    """Collect unique data-quality flags across the given bar indices."""
    if "data_quality_flags" not in session.columns:
        return ""
    tags: set[str] = set()
    for i in idxs:
        val = session.at[i, "data_quality_flags"]
        if isinstance(val, str) and val:
            tags.update(val.split(";"))
    return ";".join(sorted(tags))


def run_backtest(bars: pd.DataFrame, cfg: BaselineConfig) -> pd.DataFrame:
    """Run the frozen ORB backtest over all sessions in ``bars``.

    Returns a trade-log DataFrame with :data:`TRADE_LOG_COLUMNS`.
    """
    if "data_quality_flags" not in bars.columns:
        bars = attach_quality_flags(bars)

    dev_dates, _test_dates = build_split(bars, cfg)

    rows: list[Trade] = []
    prev_close: float | None = None

    for day, session in iter_sessions(bars):
        session_open = float(session["open"].iloc[0])
        session_volume = float(session["volume"].sum())
        overnight_gap = 0.0 if prev_close is None else (session_open / prev_close - 1.0)
        prev_close = float(session["close"].iloc[-1])

        st = simulate_session(session, cfg)
        if st is None:
            continue

        orr = st.opening_range
        gross = (
            (st.exit_price - st.entry_price)
            if st.direction.value == "long"
            else (st.entry_price - st.exit_price)
        )
        gross_r = gross / st.risk_per_share if st.risk_per_share > 0 else 0.0

        dq = _session_quality_flags(
            session,
            [st.entry_idx, st.exit_idx, st.signal_idx],
        )

        rows.append(
            Trade(
                date=str(day),
                symbol=cfg.symbol,
                direction=st.direction.value,
                opening_range_start=str(orr.start.time()),
                opening_range_end=str(orr.end.time()),
                opening_range_high=orr.high,
                opening_range_low=orr.low,
                opening_range_width=orr.width,
                signal_time=str(st.signal_time),
                signal_price=st.signal_price,
                entry_time=str(st.entry_time),
                theoretical_entry_price=st.entry_price,
                stop_price=st.stop_price,
                target_price=st.target_price,
                exit_time=str(st.exit_time),
                theoretical_exit_price=st.exit_price,
                exit_reason=st.exit_reason.value,
                entry_bar_volume=float(session.at[st.entry_idx, "volume"]),
                exit_bar_volume=float(session.at[st.exit_idx, "volume"]),
                initial_risk_per_share=st.risk_per_share,
                gross_pnl_per_share=gross,
                gross_r_multiple=gross_r,
                same_bar_ambiguity=st.same_bar_ambiguity,
                gap_flag=st.gap_flag,
                incomplete_fill_flag=False,  # set by the execution layer at a given size
                data_quality_flags=dq,
                development_or_test_partition=partition_label(day, dev_dates),
                session_volume=session_volume,
                overnight_gap=overnight_gap,
            )
        )

    if not rows:
        log.warning("Backtest produced no trades.")
        return pd.DataFrame(columns=TRADE_LOG_COLUMNS)

    df = pd.DataFrame([r.to_dict() for r in rows])
    df = df[TRADE_LOG_COLUMNS]
    log.info(
        "Backtest complete: %d trades (%d dev / %d test), %d long / %d short",
        len(df),
        int((df["development_or_test_partition"] == "development").sum()),
        int((df["development_or_test_partition"] == "test").sum()),
        int((df["direction"] == "long").sum()),
        int((df["direction"] == "short").sum()),
    )
    return df


def save_trade_log(df: pd.DataFrame, path: str, parquet: bool = True) -> None:
    """Persist the trade log to CSV (and Parquet if pyarrow is available)."""
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    if parquet:
        try:
            df.to_parquet(p.with_suffix(".parquet"), index=False)
        except Exception as exc:
            log.warning("Parquet write skipped: %s", exc)
