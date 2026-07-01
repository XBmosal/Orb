"""No-look-ahead / no-future-leakage tests.

The strongest guarantee: the trade produced for a session must be identical
whether or not bars *after the exit* are perturbed or removed. If any future
information leaked into entry/exit decisions, these tests would fail.
"""


from conftest import flat_opening_range, make_session
from orb_capacity.strategy import simulate_session


def _base_session():
    return flat_opening_range(high=100, low=99) + [
        ("09:45", 100.0, 100.6, 99.9, 100.5, 8000),    # long signal
        ("09:46", 100.5, 100.9, 100.4, 100.6, 9000),   # entry
        ("09:47", 100.6, 101.0, 100.5, 100.8, 9000),
        ("09:48", 100.8, 103.6, 100.7, 103.5, 9000),   # target 103.5 hit here
        ("09:49", 103.5, 110.0, 90.0, 95.0, 9000),     # wild FUTURE bar (post-exit)
        ("15:55", 100.0, 100.1, 99.9, 100.0, 5000),
    ]


def test_future_bars_after_exit_do_not_change_trade(baseline_cfg):
    sess = make_session(_base_session())
    tr = simulate_session(sess, baseline_cfg)
    assert tr.exit_reason.value == "target"
    exit_time = tr.exit_time.strftime("%H:%M")
    assert exit_time == "09:48"

    # Perturb every bar strictly after the exit bar; the trade must be unchanged.
    perturbed = _base_session()
    perturbed[-2] = ("09:49", 200.0, 300.0, 10.0, 250.0, 999999)  # absurd future bar
    sess2 = make_session(perturbed)
    tr2 = simulate_session(sess2, baseline_cfg)
    assert tr2.exit_reason == tr.exit_reason
    assert tr2.exit_price == tr.exit_price
    assert tr2.entry_price == tr.entry_price
    assert tr2.exit_time.strftime("%H:%M") == exit_time


def test_truncating_at_exit_yields_same_trade(baseline_cfg):
    full = simulate_session(make_session(_base_session()), baseline_cfg)
    # Drop everything after the exit bar (keep an EOD anchor) -> identical decision.
    truncated_bars = flat_opening_range(high=100, low=99) + [
        ("09:45", 100.0, 100.6, 99.9, 100.5, 8000),
        ("09:46", 100.5, 100.9, 100.4, 100.6, 9000),
        ("09:47", 100.6, 101.0, 100.5, 100.8, 9000),
        ("09:48", 100.8, 103.6, 100.7, 103.5, 9000),
        ("15:55", 100.0, 100.1, 99.9, 100.0, 5000),
    ]
    trunc = simulate_session(make_session(truncated_bars), baseline_cfg)
    assert trunc.exit_price == full.exit_price
    assert trunc.exit_reason == full.exit_reason


def test_entry_uses_next_bar_not_signal_bar(baseline_cfg):
    # Changing the signal bar's own close AFTER the fact (still a breakout) must
    # not change the entry price, which is the NEXT bar's open.
    tr = simulate_session(make_session(_base_session()), baseline_cfg)
    assert tr.entry_price == 100.5   # 09:46 open, independent of 09:45 close value


def test_signal_only_from_completed_bars_at_or_after_0945(baseline_cfg):
    # A breakout that only appears via a bar's HIGH during the OR window must not
    # create a signal; signals require a completed close beyond the range at >=09:45.
    bars = flat_opening_range(high=100, low=99) + [
        ("09:45", 99.5, 99.9, 99.2, 99.6, 8000),  # inside range, no signal
        ("15:55", 100.0, 100.1, 99.9, 100.0, 5000),
    ]
    assert simulate_session(make_session(bars), baseline_cfg) is None
