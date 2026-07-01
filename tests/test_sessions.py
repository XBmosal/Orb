from datetime import date

import pytest

from conftest import flat_opening_range, make_session
from orb_capacity.sessions import (
    chronological_split,
    eod_exit_index,
    extract_opening_range,
)


def test_opening_range_uses_930_to_944():
    # 15 OR bars with high=100 low=99, then a 09:45 bar that would move the range.
    bars = flat_opening_range(high=100, low=99) + [("09:45", 100, 105, 95, 104, 1000)]
    sess = make_session(bars)
    orr = extract_opening_range(sess, "09:30", "09:44")
    assert orr is not None
    assert orr.n_bars == 15
    assert orr.high == 100 and orr.low == 99  # 09:45 bar excluded


def test_incomplete_opening_range_rejected():
    bars = [("09:30", 100, 100.5, 99.5, 100, 1000)]  # only 1 OR bar
    sess = make_session(bars)
    orr = extract_opening_range(sess, "09:30", "09:44", require_complete=True)
    assert orr is None


def test_zero_width_opening_range_rejected():
    bars = [(f"9:{30+m:02d}", 100, 100, 100, 100, 1000) for m in range(15)]
    sess = make_session(bars)
    orr = extract_opening_range(sess, "09:30", "09:44")
    assert orr is None


def test_chronological_split_by_date():
    dates = [date(2022, 1, d) for d in range(1, 11)]
    dev, test = chronological_split(dates, 0.7)
    assert len(dev) == 7 and len(test) == 3
    assert max(dev) < min(test)  # no overlap, chronological


def test_chronological_split_no_leakage():
    dates = [date(2022, 1, d) for d in range(1, 11)]
    dev, test = chronological_split(dates, 0.7)
    assert dev.isdisjoint(test)


def test_split_rejects_bad_fraction():
    with pytest.raises(ValueError):
        chronological_split([date(2022, 1, 1)], 1.5)


def test_eod_exit_index_picks_first_at_or_after():
    bars = flat_opening_range() + [
        (f"{h}:{m:02d}", 100, 100.5, 99.5, 100, 1000)
        for h, m in [(15, 54), (15, 55), (15, 56)]
    ]
    sess = make_session(bars)
    idx = eod_exit_index(sess, "15:55")
    assert sess.at[idx, "timestamp"].strftime("%H:%M") == "15:55"
