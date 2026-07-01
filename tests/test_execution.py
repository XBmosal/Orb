from orb_capacity.execution import execute_trade
from orb_capacity.models import ScenarioSpec


def _long_row(entry=100.0, exit_=103.0, risk=1.5, vol=1_000_000.0):
    return {
        "direction": "long",
        "theoretical_entry_price": entry,
        "theoretical_exit_price": exit_,
        "initial_risk_per_share": risk,
        "entry_bar_volume": vol,
        "exit_bar_volume": vol,
    }


def _short_row(entry=100.0, exit_=97.0, risk=1.5, vol=1_000_000.0):
    return {
        "direction": "short",
        "theoretical_entry_price": entry,
        "theoretical_exit_price": exit_,
        "initial_risk_per_share": risk,
        "entry_bar_volume": vol,
        "exit_bar_volume": vol,
    }


def _scen(order, impact=10.0, part=0.10, hs=0.01, vol_model="simple"):
    return ScenarioSpec(order, impact, hs, part, 0, 0.0, 0.0, vol_model)


def test_larger_order_creates_more_impact():
    row = _long_row(vol=1_000_000.0)
    small = execute_trade(row, _scen(1000))
    large = execute_trade(row, _scen(100000))
    assert large.entry_slippage_per_share > small.entry_slippage_per_share


def test_higher_volume_reduces_impact():
    low_vol = execute_trade(_long_row(vol=100_000.0), _scen(50000))
    high_vol = execute_trade(_long_row(vol=5_000_000.0), _scen(50000))
    assert high_vol.entry_slippage_per_share < low_vol.entry_slippage_per_share


def test_long_costs_reduce_pnl():
    row = _long_row(entry=100.0, exit_=103.0, risk=1.5)
    res = execute_trade(row, _scen(1000, hs=0.02))
    gross = 3.0  # exit-entry
    assert res.net_pnl_per_filled_share < gross


def test_short_costs_reduce_pnl():
    row = _short_row(entry=100.0, exit_=97.0, risk=1.5)  # gross = 3.0
    res = execute_trade(row, _scen(1000, hs=0.02))
    assert res.net_pnl_per_filled_share < 3.0
    # short: entry vwap below theoretical (sold lower), exit vwap above (bought higher)
    assert res.entry_vwap < 100.0 and res.exit_vwap > 97.0


def test_fill_rate_bounded():
    row = _long_row(vol=10000.0)
    res = execute_trade(row, _scen(100000, part=0.10))
    assert 0.0 <= res.fill_rate <= 1.0
    assert res.filled_qty <= 0.10 * 10000.0


def test_zero_volume_bar_safe():
    row = _long_row(vol=0.0)
    res = execute_trade(row, _scen(1000))
    assert res.filled_qty == 0.0
    assert res.incomplete_fill_flag is True
    assert res.net_pnl == 0.0


def test_net_pnl_per_requested_le_filled_when_rejection():
    row = _long_row(entry=100.0, exit_=103.0, vol=10000.0)
    res = execute_trade(row, _scen(100000, part=0.10))
    # With heavy rejection, per-requested economics are worse than per-filled.
    assert res.net_pnl_per_requested_share < res.net_pnl_per_filled_share
