"""Monte Carlo robustness engine.

Resamples the historical (or validated synthetic) trade ledger with a
dependence-preserving bootstrap and perturbs the execution assumptions using
bounded, financially valid distributions. For speed it uses a fully vectorized
implementation of the *simple* single-bar fill model (exact for that model), so
thousands of trials over hundreds of trades run in well under a second per cell —
which is what makes full 3D robustness surfaces tractable.

The engine does NOT replace the backtest and cannot create information absent
from the sample. It estimates the *sensitivity* of profitability and capacity to
uncertain execution assumptions.

Execution-delay is modeled as a small documented per-bar cost penalty
(:data:`DELAY_PENALTY_BPS`) because the vectorized model does not re-run the bar
scan; see the paper's Limitations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .bootstrap import resample_indices
from .logging_config import get_logger

log = get_logger(__name__)

DELAY_PENALTY_BPS = 1.0  # documented modeling choice for entry/exit delay in MC


# --- distribution sampling --------------------------------------------------

def sample_distribution(spec: dict, size: int, rng: np.random.Generator) -> np.ndarray:
    """Sample ``size`` values from a bounded, financially valid distribution.

    Supported ``dist`` values: triangular, lognormal, beta, categorical, normal.
    ``min``/``max`` (or ``min_bps``/``max_bps``) clamp the output where given.
    """
    dist = spec["dist"]
    if dist == "triangular":
        out = rng.triangular(spec["left"], spec["mode"], spec["right"], size=size)
    elif dist == "lognormal":
        if "mu_bps" in spec:  # impact scale expressed via its median in bps
            mu = np.log(spec["mu_bps"])
            out = np.exp(rng.normal(mu, spec["sigma"], size=size))
            out = np.clip(out, spec.get("min_bps", 0.0), spec.get("max_bps", np.inf))
            return out
        mu = spec.get("mu", 0.0)
        out = np.exp(rng.normal(mu, spec["sigma"], size=size))
    elif dist == "beta":
        out = rng.beta(spec["a"], spec["b"], size=size)
    elif dist == "categorical":
        out = rng.choice(spec["values"], size=size, p=spec["probs"]).astype(float)
    elif dist == "normal":
        out = rng.normal(spec["mean"], spec["sd"], size=size)
    else:
        raise ValueError(f"Unknown distribution: {dist!r}")
    lo = spec.get("min", -np.inf)
    hi = spec.get("max", np.inf)
    return np.clip(out, lo, hi)


# --- precomputed ledger arrays ---------------------------------------------

@dataclass
class LedgerArrays:
    """Vectorized per-trade arrays used by the Monte Carlo simple-fill model."""

    entry_ref: np.ndarray
    exit_ref: np.ndarray
    sign: np.ndarray        # +1 long, -1 short
    risk: np.ndarray
    vol_entry: np.ndarray
    vol_exit: np.ndarray
    regime: np.ndarray
    n: int

    @classmethod
    def from_trade_log(cls, tl: pd.DataFrame, regime_col: str = "vol_regime") -> LedgerArrays:
        sign = np.where(tl["direction"].to_numpy() == "long", 1.0, -1.0)
        regime = tl[regime_col].to_numpy() if regime_col in tl.columns else np.array(["all"] * len(tl))
        return cls(
            entry_ref=tl["theoretical_entry_price"].to_numpy(float),
            exit_ref=tl["theoretical_exit_price"].to_numpy(float),
            sign=sign,
            risk=np.maximum(tl["initial_risk_per_share"].to_numpy(float), 1e-9),
            vol_entry=np.maximum(tl["entry_bar_volume"].to_numpy(float), 0.0),
            vol_exit=np.maximum(tl["exit_bar_volume"].to_numpy(float), 0.0),
            regime=regime,
            n=len(tl),
        )


def _profit_factor(net: np.ndarray) -> float:
    gp = net[net > 0].sum()
    gl = -net[net < 0].sum()
    if gl == 0:
        return np.inf if gp > 0 else np.nan
    return gp / gl


def _max_drawdown(net_r: np.ndarray) -> float:
    eq = np.cumsum(net_r)
    return float((np.maximum.accumulate(eq) - eq).max()) if net_r.size else 0.0


def _trial_metrics(
    la: LedgerArrays,
    idx: np.ndarray,
    order: float,
    half_spread: float,
    impact_scale: float,
    vol_mult: float,
    max_part_eff: float,
    commission: float,
    fees: float,
    noise_bps: float,
    delay_bars: float,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Vectorized simple-fill outcome for one resampled trial.

    Returns (total_net_profit, mean_net_r, median_net_r, profit_factor,
    max_drawdown_r, fill_rate, net_per_requested, net_per_filled, avg_slippage).
    """
    E = la.entry_ref[idx]
    X = la.exit_ref[idx]
    sign = la.sign[idx]
    risk = la.risk[idx]
    ve = np.maximum(la.vol_entry[idx] * vol_mult, 1e-9)
    vx = np.maximum(la.vol_exit[idx] * vol_mult, 1e-9)

    cap_e = max_part_eff * ve
    filled = np.minimum(order, cap_e)
    part_e = filled / ve
    imp_e = E * impact_scale * np.sqrt(part_e) / 10_000.0

    part_x = filled / vx           # forced liquidation (participation may exceed cap)
    imp_x = X * impact_scale * np.sqrt(part_x) / 10_000.0

    delay_cost = delay_bars * (E * DELAY_PENALTY_BPS / 10_000.0)
    noise_cost = E * noise_bps / 10_000.0

    entry_adverse = half_spread + imp_e
    exit_adverse = half_spread + imp_x

    # net per filled share (sign handles long/short direction of the cost stack).
    gross_ps = sign * (X - E)
    net_ps = gross_ps - (entry_adverse + exit_adverse) - 2 * (commission + fees) - delay_cost - noise_cost

    net_pnl = net_ps * filled
    total = float(net_pnl.sum())
    net_r = net_ps / risk
    fill_rate = float((filled / order).mean()) if order > 0 else 0.0
    requested_total = order * idx.size
    slip = entry_adverse + exit_adverse
    return (
        total,
        float(np.mean(net_r)),
        float(np.median(net_r)),
        _profit_factor(net_pnl),
        _max_drawdown(net_r),
        fill_rate,
        total / requested_total if requested_total else np.nan,
        float(net_pnl.sum() / filled.sum()) if filled.sum() > 0 else np.nan,
        float(np.mean(slip)),
    )


@dataclass
class MCConfig:
    """Resolved Monte Carlo configuration."""

    seed: int
    n_trials: int
    bootstrap_method: str
    block_size: int
    uncertainty: dict
    confidence: dict

    @classmethod
    def from_yaml(cls, cfg: dict, final: bool = False) -> MCConfig:
        return cls(
            seed=int(cfg["seed"]),
            n_trials=int(cfg["n_trials_final"] if final else cfg["n_trials_dev"]),
            bootstrap_method=cfg["bootstrap"]["method"],
            block_size=int(cfg["bootstrap"]["block_size"]),
            uncertainty=cfg["uncertainty"],
            confidence=cfg["confidence"],
        )


TRIAL_COLUMNS = [
    "total_net_profit", "mean_net_r", "median_net_r", "profit_factor",
    "max_drawdown_r", "fill_rate", "net_per_requested_share",
    "net_per_filled_share", "avg_slippage_per_share",
]


def run_monte_carlo(
    trade_log: pd.DataFrame,
    order_size: float,
    mc: MCConfig,
    n_trials: int | None = None,
    seed: int | None = None,
    impact_scale_override: float | None = None,
    participation_override: float | None = None,
    spread_override: float | None = None,
) -> pd.DataFrame:
    """Run ``n_trials`` Monte Carlo trials at a fixed ``order_size``.

    Returns a DataFrame with one row per trial and :data:`TRIAL_COLUMNS` columns.
    Overrides fix a specific axis (used to build robustness surfaces) while the
    remaining uncertain variables are still sampled from their distributions.
    """
    la = LedgerArrays.from_trade_log(trade_log)
    if la.n == 0:
        return pd.DataFrame(columns=TRIAL_COLUMNS)
    n_trials = int(n_trials or mc.n_trials)
    rng = np.random.default_rng(mc.seed if seed is None else seed)

    u = mc.uncertainty
    half_spread = (np.full(n_trials, spread_override) if spread_override is not None
                   else sample_distribution(u["half_spread_dollars"], n_trials, rng))
    impact = (np.full(n_trials, impact_scale_override) if impact_scale_override is not None
              else sample_distribution(u["impact_scale_bps"], n_trials, rng))
    vol_mult = sample_distribution(u["volume_multiplier"], n_trials, rng)
    fill_prob = sample_distribution(u["fill_probability"], n_trials, rng)
    max_part = (np.full(n_trials, participation_override) if participation_override is not None
                else sample_distribution(u["max_participation"], n_trials, rng))
    commission = sample_distribution(u["commission_per_share"], n_trials, rng)
    entry_delay = sample_distribution(u["entry_delay_bars"], n_trials, rng)
    exit_delay = sample_distribution(u["exit_delay_bars"], n_trials, rng)
    noise = sample_distribution(u["exec_noise_bps"], n_trials, rng)

    max_part_eff = np.clip(max_part * fill_prob, 1e-6, 1.0)
    delay_total = entry_delay + exit_delay

    out = np.empty((n_trials, len(TRIAL_COLUMNS)))
    for t in range(n_trials):
        idx = resample_indices(trade_log, mc.bootstrap_method, rng, block_size=mc.block_size)
        out[t] = _trial_metrics(
            la, idx, order_size, half_spread[t], impact[t], vol_mult[t],
            float(max_part_eff[t]), commission[t], 0.0, noise[t], delay_total[t],
        )
    return pd.DataFrame(out, columns=TRIAL_COLUMNS)


def summarize_trials(trials: pd.DataFrame, confidence: dict) -> dict:
    """Summaries + probabilities for one Monte Carlo cell."""
    if len(trials) == 0:
        return {}
    dd_thresh = confidence.get("drawdown_threshold_r", np.inf)
    net = trials["total_net_profit"].to_numpy()
    pf = trials["profit_factor"].to_numpy()
    out = {
        "n_trials": int(len(trials)),
        "median_total_net_profit": float(np.median(net)),
        "mean_total_net_profit": float(np.mean(net)),
        "p5_total_net_profit": float(np.percentile(net, 5)),
        "p95_total_net_profit": float(np.percentile(net, 95)),
        "median_net_r": float(np.median(trials["mean_net_r"])),
        "p5_net_r": float(np.percentile(trials["mean_net_r"], 5)),
        "p95_net_r": float(np.percentile(trials["mean_net_r"], 95)),
        "median_fill_rate": float(np.median(trials["fill_rate"])),
        "median_net_per_requested_share": float(np.median(trials["net_per_requested_share"])),
        "median_net_per_filled_share": float(np.median(trials["net_per_filled_share"])),
        "median_max_drawdown_r": float(np.median(trials["max_drawdown_r"])),
        "prob_positive_profit": float((net > 0).mean()),
        "prob_positive_mean_r": float((trials["mean_net_r"] > 0).mean()),
        "prob_profit_factor_gt1": float((pf > 1).mean()),
        "prob_drawdown_gt_threshold": float((trials["max_drawdown_r"] > dd_thresh).mean()),
    }
    return out


def capacity_curve(
    trade_log: pd.DataFrame,
    order_sizes: list[float],
    mc: MCConfig,
    n_trials: int | None = None,
) -> pd.DataFrame:
    """Run Monte Carlo across an order-size grid; one summary row per size."""
    rows = []
    for size in order_sizes:
        trials = run_monte_carlo(trade_log, float(size), mc, n_trials=n_trials)
        summary = {"order_size": float(size), **summarize_trials(trials, mc.confidence)}
        rows.append(summary)
    return pd.DataFrame(rows)


def run_surface_grid(
    trade_log: pd.DataFrame,
    order_grid: list[float],
    impact_grid: list[float],
    mc: MCConfig,
    n_trials: int,
    z_axis: str = "impact",
    fixed: dict | None = None,
) -> pd.DataFrame:
    """Run a Monte Carlo trial set at EVERY (order_size, impact_scale) cell and
    return one summary row per cell (long form).

    This is a genuine simulation grid — every returned Z value is computed from
    ``n_trials`` trials at that cell, not interpolated. ``fixed`` may pin the
    spread or participation override applied to all cells.
    """
    fixed = fixed or {}
    rows = []
    total_cells = len(order_grid) * len(impact_grid)
    log.info("Building robustness surface: %d cells x %d trials.", total_cells, n_trials)
    for size in order_grid:
        for imp in impact_grid:
            trials = run_monte_carlo(
                trade_log, float(size), mc, n_trials=n_trials,
                impact_scale_override=float(imp),
                participation_override=fixed.get("participation"),
                spread_override=fixed.get("spread"),
            )
            summary = summarize_trials(trials, mc.confidence)
            rows.append({"order_size": float(size), "impact_scale_bps": float(imp), **summary})
    return pd.DataFrame(rows)


def pivot_surface(surface: pd.DataFrame, value_col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pivot a long-form surface into ``(order_sizes, impact_scales, Z)`` arrays
    suitable for 3D plotting and matching heatmaps.
    """
    piv = surface.pivot(index="impact_scale_bps", columns="order_size", values=value_col)
    piv = piv.sort_index().sort_index(axis=1)
    order_sizes = piv.columns.to_numpy(dtype=float)
    impact_scales = piv.index.to_numpy(dtype=float)
    z = piv.to_numpy(dtype=float)
    return order_sizes, impact_scales, z


def monte_carlo_confidence_capacity(curve: pd.DataFrame, confidence: dict) -> dict:
    """Largest order size satisfying each Monte Carlo confidence condition."""
    g = curve.sort_values("order_size")

    def largest(mask: pd.Series) -> float:
        sub = g[mask]
        return float(sub["order_size"].max()) if len(sub) else float("nan")

    return {
        "capacity_prob_positive_profit": largest(
            g["prob_positive_profit"] >= confidence["prob_positive_profit"]),
        "capacity_prob_positive_mean_r": largest(
            g["prob_positive_mean_r"] >= confidence["prob_positive_mean_r"]),
        "capacity_prob_profit_factor_gt1": largest(
            g["prob_profit_factor_gt1"] >= confidence["prob_profit_factor_gt1"]),
    }
