"""Tests for the real-data (mapped CSV) loader using a tiny in-format fixture.

These exercise the IBKR-style ingestion path (column mapping, Denver->NY timezone
conversion, lot->share volume scaling, exact-duplicate removal, RTH filtering,
malformed-row handling) WITHOUT touching the multi-hundred-MB real dataset. The
deterministic synthetic fixtures remain the basis for all other tests.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from orb_capacity.data_loader import normalize_bars
from orb_capacity.data_providers import MappedCsvProvider, ProcessedParquetProvider

SPEC = {
    "symbol": "SPY",
    "raw_glob": "*.csv",
    "timestamp_column": "date",
    "timestamp_format": "%Y%m%d  %H:%M:%S",
    "source_timezone": "America/Denver",
    "target_timezone": "America/New_York",
    "volume_scale": 100,
    "column_map": {
        "open": "open", "high": "high", "low": "low", "close": "close",
        "volume": "volume", "barCount": "trade_count", "average": "vwap",
    },
}

# Mountain-time rows: 07:30 MT = 09:30 ET (open); 06:00 MT = 08:00 ET (pre-market).
_ROWS = [
    ",date,open,high,low,close,volume,barCount,average",
    "0,20200602  06:00:00,300.0,300.2,299.9,300.1,50,20,300.05",   # pre-market (08:00 ET)
    "1,20200602  07:30:00,301.0,301.5,300.8,301.2,100,40,301.1",    # 09:30 ET open
    "2,20200602  07:31:00,301.2,301.6,301.0,301.4,80,30,301.3",     # 09:31 ET
    "3,20200602  07:30:00,301.0,301.5,300.8,301.2,100,40,301.1",    # EXACT duplicate of row 1
]


def _write_fixture(tmp_path, rows=_ROWS) -> None:
    (tmp_path / "SPY_ibkr.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_provider_maps_columns_and_scales_volume(tmp_path):
    _write_fixture(tmp_path)
    prov = MappedCsvProvider(SPEC, tmp_path)
    df = prov.get_bars("SPY")
    assert {"timestamp", "open", "high", "low", "close", "volume", "trade_count", "vwap"} <= set(df.columns)
    # exact duplicate removed
    assert prov.dropped_exact_duplicates == 1
    # volume scaled lots -> shares
    row = df[df["timestamp"].dt.strftime("%H:%M") == "09:30"].iloc[0]
    assert row["volume"] == 100 * 100
    assert row["trade_count"] == 40


def test_provider_timestamps_converted_to_eastern(tmp_path):
    _write_fixture(tmp_path)
    df = MappedCsvProvider(SPEC, tmp_path).get_bars("SPY")
    assert str(df["timestamp"].dt.tz) in ("America/New_York", "US/Eastern")
    # 07:30 MT -> 09:30 ET
    times = set(df["timestamp"].dt.strftime("%H:%M"))
    assert "09:30" in times
    assert "08:00" in times  # 06:00 MT pre-market present before RTH filter


def test_rth_filter_excludes_extended_hours(tmp_path):
    _write_fixture(tmp_path)
    raw = MappedCsvProvider(SPEC, tmp_path).get_bars("SPY")
    bars = normalize_bars(raw)  # applies RTH filter + dedup
    times = set(bars["timestamp"].dt.strftime("%H:%M"))
    assert "08:00" not in times      # pre-market excluded
    assert "09:30" in times and "09:31" in times
    tt = bars["timestamp"].dt.time
    assert (tt >= dt.time(9, 30)).all() and (tt < dt.time(16, 0)).all()


def test_malformed_price_row_does_not_crash(tmp_path):
    rows = _ROWS + ["4,20200602  07:32:00,notaprice,301.6,301.0,301.4,80,30,301.3"]
    _write_fixture(tmp_path, rows)
    df = MappedCsvProvider(SPEC, tmp_path).get_bars("SPY")
    # malformed price coerced to NaN, row retained for validation to flag
    assert df["open"].isna().any()


def test_missing_raw_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        MappedCsvProvider(SPEC, tmp_path).get_bars("SPY")


def test_processed_parquet_symbol_filter(tmp_path):
    p = tmp_path / "proc.parquet"
    pd.DataFrame({
        "timestamp": pd.to_datetime(["2020-06-02 09:30", "2020-06-02 09:31"]),
        "symbol": ["SPY", "QQQ"],
        "open": [1.0, 2.0], "high": [1, 2], "low": [1, 2], "close": [1, 2], "volume": [1, 2],
    }).to_parquet(p, index=False)
    df = ProcessedParquetProvider(p).get_bars("SPY")
    assert (df["symbol"] == "SPY").all() and len(df) == 1
