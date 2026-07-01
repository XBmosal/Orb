"""Strategy-rule tests over hand-specified sessions with known outcomes."""

from conftest import flat_opening_range, make_session
from orb_capacity.models import Direction, ExitReason
from orb_capacity.sessions import extract_opening_range
from orb_capacity.strategy import find_first_signal, simulate_session


def _eod_bar():
    return ("15:55", 100, 100.1, 99.9, 100, 5000)


def test_long_target_and_geometry(baseline_cfg):
    bars = flat_opening_range(high=100, low=99) + [
        ("09:45", 100.0, 100.6, 99.9, 100.5, 8000),   # long signal (close 100.5 > 100)
        ("09:46", 100.5, 104.0, 100.4, 103.6, 9000),  # entry 100.5, target 103.5 hit
        _eod_bar(),
    ]
    sess = make_session(bars)
    tr = simulate_session(sess, baseline_cfg)
    assert tr is not None
    assert tr.direction == Direction.LONG
    assert tr.entry_price == 100.5           # next bar open, not the signal close
    assert tr.stop_price == 99.0             # opening-range low
    assert abs(tr.risk_per_share - 1.5) < 1e-9
    assert abs(tr.target_price - 103.5) < 1e-9  # entry + 2R
    assert tr.exit_reason == ExitReason.TARGET
    assert tr.signal_time.strftime("%H:%M") == "09:45"
    assert tr.entry_time.strftime("%H:%M") == "09:46"


def test_short_target_and_geometry(baseline_cfg):
    bars = flat_opening_range(high=100, low=99) + [
        ("09:45", 99.0, 99.1, 98.4, 98.5, 8000),      # short signal (close 98.5 < 99)
        ("09:46", 98.5, 98.6, 95.0, 95.4, 9000),      # entry 98.5, risk 1.5, target 95.5 hit
        _eod_bar(),
    ]
    sess = make_session(bars)
    tr = simulate_session(sess, baseline_cfg)
    assert tr.direction == Direction.SHORT
    assert tr.entry_price == 98.5
    assert tr.stop_price == 100.0            # opening-range high
    assert abs(tr.risk_per_share - 1.5) < 1e-9
    assert abs(tr.target_price - 95.5) < 1e-9
    assert tr.exit_reason == ExitReason.TARGET


def test_long_stop(baseline_cfg):
    bars = flat_opening_range(high=100, low=99) + [
        ("09:45", 100.0, 100.6, 99.9, 100.5, 8000),
        ("09:46", 100.5, 100.7, 98.5, 98.6, 9000),    # low 98.5 <= stop 99 -> stop
        _eod_bar(),
    ]
    tr = simulate_session(make_session(bars), baseline_cfg)
    assert tr.exit_reason == ExitReason.STOP
    assert tr.exit_price == 99.0


def test_signal_not_before_0945(baseline_cfg):
    orr_bars = flat_opening_range(high=100, low=99)
    sess = make_session(orr_bars + [("09:45", 100.0, 100.6, 99.9, 100.5, 8000), ("09:46", 100.5, 101, 100, 100.5, 8000), _eod_bar()])
    orr = extract_opening_range(sess, "09:30", "09:44")
    sig = find_first_signal(sess, orr, "09:45")
    assert sig is not None
    idx, _ = sig
    assert sess.at[idx, "timestamp"].strftime("%H:%M") >= "09:45"


def test_one_trade_per_day_first_signal(baseline_cfg):
    # Two breakout bars; the FIRST (09:45) must be the signal.
    bars = flat_opening_range(high=100, low=99) + [
        ("09:45", 100.0, 100.6, 99.9, 100.5, 8000),   # first long signal
        ("09:46", 100.5, 100.9, 100.4, 100.7, 9000),  # entry
        ("09:47", 100.7, 101.2, 100.6, 101.0, 9000),  # another breakout (ignored)
        _eod_bar(),
    ]
    tr = simulate_session(make_session(bars), baseline_cfg)
    assert tr.signal_time.strftime("%H:%M") == "09:45"


def test_same_bar_ambiguity_is_conservative(baseline_cfg):
    # Entry bar spans both stop and target -> assume stop first, flag ambiguous.
    bars = flat_opening_range(high=100, low=99) + [
        ("09:45", 100.0, 100.6, 99.9, 100.5, 8000),
        ("09:46", 100.5, 104.0, 98.0, 100.5, 9000),   # high>=target(103.5) AND low<=stop(99)
        _eod_bar(),
    ]
    tr = simulate_session(make_session(bars), baseline_cfg)
    assert tr.same_bar_ambiguity is True
    assert tr.exit_reason == ExitReason.STOP
    assert tr.exit_price == 99.0


def test_gap_through_target_fills_at_open(baseline_cfg):
    bars = flat_opening_range(high=100, low=99) + [
        ("09:45", 100.0, 100.6, 99.9, 100.5, 8000),
        ("09:46", 100.5, 100.7, 100.4, 100.6, 9000),  # entry 100.5, target 103.5
        ("09:47", 104.0, 104.5, 103.9, 104.2, 9000),  # gaps open above target
        _eod_bar(),
    ]
    tr = simulate_session(make_session(bars), baseline_cfg)
    assert tr.exit_reason == ExitReason.GAP_TARGET
    assert tr.gap_flag is True
    assert tr.exit_price == 104.0            # achievable open, not the 103.5 level


def test_gap_through_stop_fills_at_open(baseline_cfg):
    bars = flat_opening_range(high=100, low=99) + [
        ("09:45", 100.0, 100.6, 99.9, 100.5, 8000),
        ("09:46", 100.5, 100.7, 100.4, 100.6, 9000),  # entry 100.5, stop 99
        ("09:47", 98.0, 98.5, 97.5, 97.8, 9000),      # gaps open below stop
        _eod_bar(),
    ]
    tr = simulate_session(make_session(bars), baseline_cfg)
    assert tr.exit_reason == ExitReason.GAP_STOP
    assert tr.gap_flag is True
    assert tr.exit_price == 98.0


def test_time_exit_when_neither_hit(baseline_cfg):
    bars = flat_opening_range(high=100, low=99) + [
        ("09:45", 100.0, 100.6, 99.9, 100.5, 8000),
        ("09:46", 100.5, 100.8, 100.2, 100.5, 9000),  # entry, drifts sideways
        _eod_bar(),                                     # 15:55 forced exit at open 100
    ]
    tr = simulate_session(make_session(bars), baseline_cfg)
    assert tr.exit_reason == ExitReason.TIME
    assert tr.exit_time.strftime("%H:%M") == "15:55"


def test_no_signal_returns_none(baseline_cfg):
    bars = flat_opening_range(high=100, low=99) + [
        ("09:45", 99.5, 99.9, 99.1, 99.5, 8000),      # stays inside range
        _eod_bar(),
    ]
    assert simulate_session(make_session(bars), baseline_cfg) is None


def test_missing_entry_bar_skips(baseline_cfg):
    # Signal on the very last bar -> no next bar to enter on.
    bars = flat_opening_range(high=100, low=99) + [("09:45", 100.0, 100.6, 99.9, 100.5, 8000)]
    assert simulate_session(make_session(bars), baseline_cfg) is None
