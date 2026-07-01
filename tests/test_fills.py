import math

import pytest

from orb_capacity.fills import Bar, advanced_fill, impact_bps, simple_fill


def test_impact_increases_with_participation():
    assert impact_bps(0.01, 10) < impact_bps(0.04, 10)
    # sqrt model: 4x participation -> 2x impact
    assert math.isclose(impact_bps(0.04, 10), 2 * impact_bps(0.01, 10), rel_tol=1e-9)


def test_impact_zero_at_zero_participation():
    assert impact_bps(0.0, 10) == 0.0


def test_simple_fill_respects_participation_cap():
    bar = Bar(price=100.0, volume=10000.0)
    fr = simple_fill(5000, bar, max_participation=0.10, impact_scale_bps=10,
                     half_spread=0.01, is_buy=True)
    assert fr.filled_qty == 1000.0        # 10% of 10000
    assert fr.rejected_qty == 4000.0
    assert fr.fill_rate == pytest.approx(0.2)


def test_simple_fill_buy_costs_more_than_mid():
    bar = Bar(price=100.0, volume=10000.0)
    buy = simple_fill(1000, bar, 0.10, 10, 0.01, is_buy=True)
    sell = simple_fill(1000, bar, 0.10, 10, 0.01, is_buy=False)
    assert buy.vwap > 100.0 > sell.vwap    # buy pays up, sell receives less


def test_zero_volume_bar_is_safe():
    bar = Bar(price=100.0, volume=0.0)
    fr = simple_fill(1000, bar, 0.10, 10, 0.01, is_buy=True)
    assert fr.filled_qty == 0.0
    assert fr.rejected_qty == 1000.0


def test_advanced_fill_multi_bar_vwap():
    # Two bars, cap 10% of 5000 = 500 each; request 1000 -> fills over 2 bars.
    bars = [Bar(100.0, 5000.0), Bar(101.0, 5000.0)]
    fr = advanced_fill(1000, bars, max_participation=0.10, impact_scale_bps=10,
                       half_spread=0.0, is_buy=True)
    assert fr.filled_qty == 1000.0
    assert fr.n_bars_used == 2
    assert fr.n_child_fills == 2
    # VWAP between the two child prices (which are ~100 and ~101 plus impact).
    assert 100.0 < fr.vwap < 101.5


def test_advanced_fill_rejects_remainder_without_force():
    bars = [Bar(100.0, 1000.0)]
    fr = advanced_fill(1000, bars, 0.10, 10, 0.0, is_buy=True)
    assert fr.filled_qty == 100.0
    assert fr.rejected_qty == 900.0


def test_advanced_fill_forced_liquidation_completes():
    bars = [Bar(100.0, 1000.0)]
    fr = advanced_fill(1000, bars, 0.10, 10, 0.0, is_buy=False, force_complete_on_last=True)
    assert fr.filled_qty == 1000.0
    assert fr.rejected_qty == 0.0
    assert fr.forced_liquidation is True


def test_advanced_fill_cannot_use_future_bars_beyond_supplied():
    # Only the supplied (already-occurred) bars can be used; a huge order on a
    # single bar cannot magically fill from nonexistent future bars.
    bars = [Bar(100.0, 1000.0)]
    fr = advanced_fill(10_000, bars, 0.10, 10, 0.0, is_buy=True)
    assert fr.filled_qty <= 0.10 * 1000.0
