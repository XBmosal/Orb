import pandas as pd
import pytest

from conftest import flat_opening_range, make_session
from orb_capacity.data_loader import normalize_bars
from orb_capacity.validation import DataValidationError, validate_bars


def test_required_columns_enforced():
    df = pd.DataFrame({"timestamp": ["2022-01-03 09:30"], "open": [1.0]})
    report, _ = validate_bars(df)
    assert not report.is_ok
    with pytest.raises(DataValidationError):
        validate_bars(df, raise_on_fatal=True)


def test_negative_volume_detected():
    sess = make_session(flat_opening_range() + [("09:45", 100, 101, 99.5, 100.5, -5)])
    report, flags = validate_bars(sess)
    assert report.issues.get("neg_volume", 0) >= 1


def test_zero_volume_detected():
    sess = make_session(flat_opening_range() + [("09:45", 100, 101, 99.5, 100.5, 0)])
    report, _ = validate_bars(sess)
    assert report.issues.get("zero_volume", 0) >= 1


def test_invalid_ohlc_detected():
    # high < low
    sess = make_session([("09:30", 100, 98, 101, 99, 1000)])
    report, _ = validate_bars(sess)
    assert report.issues.get("high_lt_low", 0) >= 1


def test_duplicate_timestamps_detected():
    df = pd.DataFrame({
        "timestamp": ["2022-01-03 09:30", "2022-01-03 09:30"],
        "open": [1, 1], "high": [1, 1], "low": [1, 1], "close": [1, 1], "volume": [1, 1],
    })
    # normalize drops duplicates; validate raw sees them
    report, _ = validate_bars(df)
    assert report.issues.get("duplicate_timestamps", 0) >= 1


def test_normalize_sorts_and_dedupes():
    df = pd.DataFrame({
        "timestamp": ["2022-01-03 09:31", "2022-01-03 09:30", "2022-01-03 09:30"],
        "open": [2, 1, 1], "high": [2, 1, 1], "low": [2, 1, 1], "close": [2, 1, 1], "volume": [2, 1, 1],
    })
    out = normalize_bars(df)
    assert len(out) == 2
    assert out["timestamp"].is_monotonic_increasing


def test_timezone_normalized_to_exchange():
    df = pd.DataFrame({
        "timestamp": ["2022-01-03 14:30:00+00:00"],  # 09:30 ET
        "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1.0],
    })
    out = normalize_bars(df, regular_hours_only=False)
    assert str(out["timestamp"].dt.tz) in ("America/New_York", "US/Eastern")
    assert out["timestamp"].iloc[0].hour == 9


def test_regular_hours_filter():
    df = pd.DataFrame({
        "timestamp": ["2022-01-03 08:00", "2022-01-03 09:30", "2022-01-03 16:30"],
        "open": [1, 1, 1], "high": [1, 1, 1], "low": [1, 1, 1], "close": [1, 1, 1], "volume": [1, 1, 1],
    })
    out = normalize_bars(df)
    assert len(out) == 1
    assert out["timestamp"].iloc[0].hour == 9 and out["timestamp"].iloc[0].minute == 30
