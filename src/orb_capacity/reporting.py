"""Pipeline orchestration and result-table generation.

Each ``run_*`` function is independently runnable and persists its outputs (with
a config snapshot) so results can be regenerated from CLI commands in any order.
Downstream steps reload the persisted trade log, keeping notebooks and the CLI
thin wrappers over library functions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .backtest import run_backtest, save_trade_log
from .capacity import (
    capacity_estimates,
    run_capacity_grid,
    run_sensitivity_grid,
)
from .config import (
    PROJECT_ROOT,
    config_hash,
    load_baseline_config,
    load_yaml,
    write_config_snapshot,
)
from .data_loader import load_bars, save_processed
from .execution import build_execution_context
from .logging_config import get_logger
from .metrics import compute_metrics, exit_reason_breakdown
from .models import ScenarioSpec
from .monte_carlo import (
    MCConfig,
    capacity_curve,
    monte_carlo_confidence_capacity,
    pivot_surface,
    run_monte_carlo,
    run_surface_grid,
    summarize_trials,
)
from .regimes import add_regimes, regime_summary
from .statistics import bootstrap_ci, early_vs_late
from .validation import attach_quality_flags, validate_bars

log = get_logger(__name__)

RESULTS = PROJECT_ROOT / "results"
CHARTS = PROJECT_ROOT / "charts"
DATA = PROJECT_ROOT / "data"


@dataclass
class Paths:
    deterministic: Path = RESULTS / "deterministic"
    monte_carlo: Path = RESULTS / "monte_carlo"
    final: Path = RESULTS / "final"

    def ensure(self) -> None:
        for p in (self.deterministic, self.monte_carlo, self.final):
            p.mkdir(parents=True, exist_ok=True)


def _json_default(o: object):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)


# --- data + baseline --------------------------------------------------------

def ingest_data(source_name: str | None = None) -> dict:
    """Ingest the real vendor archive into the canonical processed dataset."""
    from .ingest import build_processed_dataset

    df = build_processed_dataset(source_name)
    meta = _load_json(PROJECT_ROOT / "data" / "processed" / "spy_1min_rth.metadata.json")
    return {"n_bars": int(len(df)), "n_trading_days": meta.get("n_trading_days"),
            "date_range": [meta.get("start_date"), meta.get("end_date")],
            "n_early_close_sessions": meta.get("n_early_close_sessions"),
            "processed_path": meta.get("processed_path")}


def generate_synthetic(seed: int = 42) -> Path:
    """Generate and persist the deterministic synthetic dataset."""
    bars = load_bars(source="synthetic", seed=seed)
    out = save_processed(bars, DATA / "synthetic" / "SPY_1min_synthetic.csv")
    # Small human-readable sample of one session for the repo.
    sample = bars[bars["session_date"] == bars["session_date"].iloc[0]]
    save_processed(sample, DATA / "sample" / "SPY_1min_sample_session.csv", parquet=False)
    log.info("Synthetic dataset written to %s", out)
    return out


def load_bars_for(source: str, seed: int) -> pd.DataFrame:
    bars = load_bars(source=source, seed=seed)
    return attach_quality_flags(bars)


def validate_data(source: str = "synthetic", seed: int = 42, symbol: str = "SPY") -> dict:
    bars = load_bars(source=source, seed=seed)
    report, _ = validate_bars(bars)
    d = {"n_bars": report.n_bars, "n_sessions": report.n_sessions,
         "is_ok": report.is_ok, "issues": report.issues, "fatal": report.fatal}
    Paths().ensure()
    _write_json(d, RESULTS / "deterministic" / "data_validation.json")
    return d


def build_trade_log(source: str = "synthetic", seed: int = 42) -> tuple[pd.DataFrame, object]:
    """Backtest and return (trade_log_with_regimes, baseline_config)."""
    cfg = load_baseline_config()
    bars = load_bars_for(source, seed)
    tl = run_backtest(bars, cfg)
    tl = add_regimes(tl)
    return tl, cfg


def run_baseline(source: str = "synthetic", seed: int = 42) -> dict:
    """Run the frozen baseline backtest; persist trade log + metrics."""
    paths = Paths(); paths.ensure()
    cfg = load_baseline_config()
    bars = load_bars_for(source, seed)
    tl = add_regimes(run_backtest(bars, cfg))

    save_trade_log(tl, str(paths.deterministic / "baseline_trade_log.csv"))
    write_config_snapshot(cfg.raw, paths.deterministic, "baseline_trade_log")
    # Canonical requested output location.
    baseline_dir = RESULTS / "baseline"; baseline_dir.mkdir(parents=True, exist_ok=True)
    save_trade_log(tl, str(baseline_dir / "baseline_trades.csv"))

    metrics = compute_metrics(tl)
    metrics["exit_reasons"] = exit_reason_breakdown(tl)
    metrics["ambiguous_trades"] = int(tl["same_bar_ambiguity"].sum())
    metrics["gap_trades"] = int(tl["gap_flag"].sum())
    for part in ("development", "test"):
        sub = tl[tl["development_or_test_partition"] == part]
        metrics[f"{part}_mean_r"] = float(sub["gross_r_multiple"].mean()) if len(sub) else float("nan")
        metrics[f"{part}_trade_count"] = int(len(sub))
    pt, lo, hi = bootstrap_ci(tl["gross_r_multiple"].to_numpy(), np.mean, n_boot=5000,
                              seed=seed, block_size=5)
    metrics["mean_r_bootstrap_ci"] = {"point": pt, "lo": lo, "hi": hi,
                                      "contains_zero": bool(lo <= 0 <= hi)}
    metrics["config_hash"] = config_hash(cfg.raw)
    metrics["source"] = source
    metrics["version"] = __version__
    _write_json(metrics, paths.deterministic / "baseline_metrics.json")
    _write_json(metrics, RESULTS / "baseline" / "baseline_metrics.json")
    log.info("Baseline: %d trades, mean R=%.3f, win=%.3f, PF=%.2f",
             metrics["trade_count"], metrics["mean_r"], metrics["win_rate"], metrics["profit_factor"])
    return metrics


# --- deterministic capacity -------------------------------------------------

def run_capacity(source: str = "synthetic", seed: int = 42) -> dict:
    """Deterministic capacity grid + full assumption sweep + capacity definitions."""
    paths = Paths(); paths.ensure()
    exec_cfg = load_yaml("execution_scenarios.yaml")
    cfg = load_baseline_config()
    bars = load_bars_for(source, seed)
    tl = add_regimes(run_backtest(bars, cfg))
    ctx = build_execution_context(bars, cfg)

    order_grid = [float(x) for x in exec_cfg["order_size_grid"]]
    ds = exec_cfg["default_scenario"]
    base_simple = ScenarioSpec(0, ds["impact_scale_bps"], ds["half_spread_dollars"],
                               ds["max_participation"], 0, exec_cfg["commission_per_share"],
                               exec_cfg["fees_per_share"], "simple")
    base_adv = ScenarioSpec(0, ds["impact_scale_bps"], ds["half_spread_dollars"],
                            ds["max_participation"], 0, exec_cfg["commission_per_share"],
                            exec_cfg["fees_per_share"], "advanced")

    grid_simple = run_capacity_grid(tl, ctx, order_grid, base_simple)
    grid_adv = run_capacity_grid(tl, ctx, order_grid, base_adv)
    grid_simple.to_csv(paths.deterministic / "capacity_grid_simple.csv", index=False)
    grid_adv.to_csv(paths.deterministic / "capacity_grid_advanced.csv", index=False)

    # Multi-impact capacity (simple model) for the multi-line chart.
    per_impact = {}
    for imp in [float(x) for x in exec_cfg["impact_scale_bps"]]:
        scen = ScenarioSpec(0, imp, ds["half_spread_dollars"], ds["max_participation"], 0,
                            exec_cfg["commission_per_share"], exec_cfg["fees_per_share"], "simple")
        per_impact[imp] = run_capacity_grid(tl, ctx, order_grid, scen)
        per_impact[imp].to_csv(paths.deterministic / f"capacity_grid_impact_{imp:g}bps.csv", index=False)

    # Full deterministic sensitivity sweep (all scenarios retained).
    sens = run_sensitivity_grid(
        tl, ctx, order_grid,
        impact_scales=[float(x) for x in exec_cfg["impact_scale_bps"]],
        half_spreads=[float(x) for x in exec_cfg["half_spread_dollars"]],
        participations=[float(x) for x in exec_cfg["max_participation"]],
        commission_per_share=exec_cfg["commission_per_share"],
        fees_per_share=exec_cfg["fees_per_share"], fill_model="simple",
    )
    sens.to_csv(paths.deterministic / "capacity_sensitivity.csv", index=False)
    sens.to_csv(paths.deterministic / "capacity_results.csv", index=False)  # canonical name

    cons = exec_cfg["capacity_constraints"]
    caps_simple = capacity_estimates(grid_simple, cons["min_fill_rate"], cons["min_profit_factor"],
                                     cons["min_mean_net_r"], cons.get("max_drawdown_r"))
    caps_adv = capacity_estimates(grid_adv, cons["min_fill_rate"], cons["min_profit_factor"],
                                  cons["min_mean_net_r"], cons.get("max_drawdown_r"))
    out = {"simple_model": caps_simple.as_dict(), "advanced_model": caps_adv.as_dict(),
           "config_hash": config_hash(exec_cfg), "order_grid": order_grid}
    _write_json(out, paths.deterministic / "capacity_definitions.json")
    write_config_snapshot(exec_cfg, paths.deterministic, "capacity")
    log.info("Capacity definitions (simple): %s", caps_simple.as_dict())
    return out


# --- monte carlo ------------------------------------------------------------

def run_monte_carlo_analysis(source: str = "synthetic", seed: int = 42,
                             final: bool = False) -> dict:
    """Monte Carlo capacity curve + reference-size trial distribution."""
    paths = Paths(); paths.ensure()
    mc_cfg = load_yaml("monte_carlo.yaml")
    mc = MCConfig.from_yaml(mc_cfg, final=final)
    mc.seed = seed
    exec_cfg = load_yaml("execution_scenarios.yaml")
    tl, _cfg = build_trade_log(source, seed)

    order_grid = [float(x) for x in exec_cfg["order_size_grid"]]
    curve = capacity_curve(tl, order_grid, mc)
    curve.to_csv(paths.monte_carlo / "mc_capacity_curve.csv", index=False)
    curve.to_csv(paths.monte_carlo / "monte_carlo_summary.csv", index=False)  # canonical name

    conf_cap = monte_carlo_confidence_capacity(curve, mc.confidence)

    # Reference-size trial distribution for distribution charts.
    ref_size = 10000.0
    trials = run_monte_carlo(tl, ref_size, mc)
    trials.to_csv(paths.monte_carlo / "mc_trials_ref.csv", index=False)
    ref_summary = summarize_trials(trials, mc.confidence)

    out = {"reference_order_size": ref_size, "n_trials": mc.n_trials, "seed": mc.seed,
           "bootstrap_method": mc.bootstrap_method, "block_size": mc.block_size,
           "confidence_capacity": conf_cap, "reference_summary": ref_summary,
           "config_hash": config_hash(mc_cfg)}
    _write_json(out, paths.monte_carlo / "mc_summary.json")
    write_config_snapshot(mc_cfg, paths.monte_carlo, "monte_carlo")
    log.info("Monte Carlo confidence capacity: %s", conf_cap)
    return out


def run_surfaces(source: str = "synthetic", seed: int = 42, final: bool = False) -> dict:
    """Build the 3D Monte Carlo robustness surface grids and persist them."""
    paths = Paths(); paths.ensure()
    mc_cfg = load_yaml("monte_carlo.yaml")
    mc = MCConfig.from_yaml(mc_cfg, final=final)
    mc.seed = seed
    tl, _cfg = build_trade_log(source, seed)

    scfg = mc_cfg["surfaces"]
    order_grid = [float(x) for x in scfg["order_size_grid"]]
    impact_grid = [float(x) for x in scfg["impact_scale_bps_grid"]]
    n_trials = int(scfg["n_trials"])
    part = float(scfg.get("surface_participation", 1.0))

    surface = run_surface_grid(tl, order_grid, impact_grid, mc, n_trials,
                               fixed={"participation": part})
    surface.to_csv(paths.monte_carlo / "surface_grid.csv", index=False)
    # Canonical requested outputs (long form: one row per grid cell).
    surface[["order_size", "impact_scale_bps", "prob_positive_profit"]].to_csv(
        paths.monte_carlo / "robustness_surface_probability.csv", index=False)
    surface[["order_size", "impact_scale_bps", "median_total_net_profit"]].to_csv(
        paths.monte_carlo / "robustness_surface_median_profit.csv", index=False)

    out = {"n_trials": n_trials, "seed": mc.seed, "surface_participation": part,
           "order_grid": order_grid, "impact_grid": impact_grid,
           "config_hash": config_hash(mc_cfg)}
    _write_json(out, paths.monte_carlo / "surface_meta.json")
    write_config_snapshot(mc_cfg, paths.monte_carlo, "surfaces")
    log.info("Surface grid: %d cells x %d trials.", len(surface), n_trials)
    return out


# --- decay + regimes --------------------------------------------------------

def _period_stats(tl: pd.DataFrame) -> pd.DataFrame:
    from .metrics import max_drawdown, profit_factor
    d = tl.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["year"] = d["date"].dt.year
    d["quarter"] = d["date"].dt.to_period("Q").astype(str)
    rows = []
    for key, grp in d.groupby("year"):
        r = grp["gross_r_multiple"].to_numpy(float)
        rows.append({"period_type": "year", "period": str(key), "trade_count": len(grp),
                     "mean_r": float(r.mean()), "median_r": float(np.median(r)),
                     "win_rate": float((r > 0).mean()), "profit_factor": profit_factor(r),
                     "cumulative_r": float(r.sum()), "max_drawdown_r": max_drawdown(r),
                     "target_freq": float((grp["exit_reason"] == "target").mean()),
                     "stop_freq": float((grp["exit_reason"] == "stop").mean()),
                     "time_freq": float((grp["exit_reason"] == "time").mean()),
                     "avg_or_width": float(grp["opening_range_width"].mean())})
    return pd.DataFrame(rows)


def run_decay(source: str = "synthetic", seed: int = 42) -> dict:
    """Historical alpha-decay + regime analysis (frozen low-impact baseline)."""
    paths = Paths(); paths.ensure()
    tl, _cfg = build_trade_log(source, seed)

    period = _period_stats(tl)
    period.to_csv(paths.final / "period_stats.csv", index=False)

    ev = early_vs_late(tl["gross_r_multiple"].to_numpy(), seed=seed)

    reg_vol = regime_summary(tl, "vol_regime")
    reg_vol.to_csv(paths.final / "regime_summary_volatility.csv", index=False)
    reg_volm = regime_summary(tl, "volume_regime")
    reg_volm.to_csv(paths.final / "regime_summary_volume.csv", index=False)

    out = {"early_vs_late": ev,
           "early_vs_late_ci_excludes_zero": bool(not (ev["diff_lo"] <= 0 <= ev["diff_hi"])),
           "regime_volatility": reg_vol.to_dict(orient="records"),
           "regime_volume": reg_volm.to_dict(orient="records"),
           "note": ("A decline over time is consistent with alpha decay under the frozen "
                    "strategy; it does not by itself establish that crowding caused it.")}
    _write_json(out, paths.final / "decay_summary.json")
    log.info("Decay early=%.3f late=%.3f diff=%.3f CI[%.3f,%.3f]",
             ev["early_mean"], ev["late_mean"], ev["diff"], ev["diff_lo"], ev["diff_hi"])
    return out


# --- charts -----------------------------------------------------------------

def generate_charts(source: str = "synthetic", seed: int = 42) -> list[str]:
    """Generate every required chart from persisted results (rebuilding the trade
    log as needed). Returns the list of written paths."""
    from . import plots as P

    style = P.PlotStyle.load()
    paths = Paths(); paths.ensure()
    written: list[Path] = []

    tl, _cfg = build_trade_log(source, seed)
    if source == "real":
        scen_cap = "Real SPY 1-min (2008-2021, IBKR); frozen ORB baseline; RTH only."
    else:
        scen_cap = f"Synthetic SPY ({source}); frozen ORB baseline."

    # Baseline charts.
    b = CHARTS / "baseline"
    written += [
        P.cumulative_curve(tl["gross_r_multiple"], b / "01_cumulative_gross_r.png", style, "gross", scen_cap),
        P.cumulative_curve(tl["gross_r_multiple"], b / "02_cumulative_net_r.png", style, "net",
                           scen_cap + " (R shown; net execution effects analyzed in capacity/MC.)"),
        P.drawdown_curve(tl["gross_r_multiple"], b / "03_drawdown.png", style, scen_cap),
        P.r_distribution(tl["gross_r_multiple"], b / "04_r_distribution.png", style, scen_cap),
        P.long_vs_short(tl, b / "05_long_vs_short.png", style, scen_cap),
        P.results_by_year(tl, b / "06_results_by_year.png", style, scen_cap),
        P.exit_reason_distribution(tl, b / "07_exit_reasons.png", style, scen_cap),
    ]

    # Capacity charts (from persisted grids if available, else recompute default).
    c = CHARTS / "capacity"
    gs_path = paths.deterministic / "capacity_grid_simple.csv"
    if gs_path.exists():
        grid = pd.read_csv(gs_path)
        written += [
            P._line_vs_size(grid, "total_net_profit", "Capacity — total net profit vs order size",
                            "Total net profit ($)", c / "08_total_net_profit.png", style, scen_cap, hline=0),
            P._line_vs_size(grid, "net_profit_per_requested_share",
                            "Capacity — net profit per requested share", "Net $ / requested share",
                            c / "09_net_per_requested_share.png", style, scen_cap, hline=0),
            P._line_vs_size(grid, "net_profit_per_filled_share",
                            "Capacity — net profit per filled share", "Net $ / filled share",
                            c / "10_net_per_filled_share.png", style, scen_cap, hline=0),
            P._line_vs_size(grid, "avg_slippage_per_share", "Capacity — average slippage vs order size",
                            "Avg slippage ($ / share)", c / "11_slippage.png", style, scen_cap),
            P._line_vs_size(grid, "mean_fill_rate", "Capacity — fill rate vs order size",
                            "Mean fill rate (fraction)", c / "12_fill_rate.png", style, scen_cap, hline=1.0),
            P._line_vs_size(grid, "rejection_rate", "Capacity — rejection rate vs order size",
                            "Rejection rate (fraction)", c / "13_rejection_rate.png", style, scen_cap),
            P._line_vs_size(grid, "profit_factor", "Capacity — profit factor vs order size",
                            "Profit factor (net $)", c / "14_profit_factor.png", style, scen_cap, hline=1.0),
        ]
        # Multi-impact capacity.
        per_impact = {}
        for f in sorted(paths.deterministic.glob("capacity_grid_impact_*bps.csv")):
            imp = float(f.stem.split("_")[-1].replace("bps", ""))
            per_impact[imp] = pd.read_csv(f)
        if per_impact:
            written.append(P.capacity_multi_impact(
                per_impact, "net_profit_per_requested_share",
                c / "15_capacity_multi_impact.png", style,
                "Capacity under multiple impact assumptions",
                "Net $ / requested share", scen_cap, hline=0))

    # Historical decay charts.
    h = CHARTS / "historical_decay"
    written += [
        P.rolling_r(tl, 50, h / "16_rolling_50.png", style, scen_cap),
        P.rolling_r(tl, 100, h / "17_rolling_100.png", style, scen_cap),
        P.early_vs_late_bar(early_vs_late(tl["gross_r_multiple"].to_numpy(), seed=seed),
                            h / "18_early_vs_late.png", style, scen_cap),
        P.results_by_year(tl, h / "19_performance_by_year.png", style, scen_cap),
        P.performance_by_regime(regime_summary(tl, "vol_regime"),
                                h / "20_performance_by_vol_regime.png", style, "volatility", scen_cap),
    ]

    # Monte Carlo charts.
    m = CHARTS / "monte_carlo"
    mc_cfg = load_yaml("monte_carlo.yaml")
    seedv = seed
    n_trials_surface = int(mc_cfg["surfaces"]["n_trials"])
    trials_path = paths.monte_carlo / "mc_trials_ref.csv"
    curve_path = paths.monte_carlo / "mc_capacity_curve.csv"
    if trials_path.exists():
        trials = pd.read_csv(trials_path)
        written += [
            P.mc_distribution(trials, "total_net_profit", m / "21_net_profit_distribution.png", style,
                              "Monte Carlo — total net profit distribution (order=10,000)",
                              "Total net profit ($)", scen_cap),
            P.mc_distribution(trials, "max_drawdown_r", m / "25_drawdown_distribution.png", style,
                              "Monte Carlo — max drawdown distribution (order=10,000)",
                              "Max drawdown (R)", scen_cap),
        ]
    if curve_path.exists():
        curve = pd.read_csv(curve_path)
        written += [
            P.mc_distribution(curve, "median_total_net_profit", m / "22_capacity_distribution.png", style,
                              "Monte Carlo — median net profit across order sizes",
                              "Median total net profit ($)", scen_cap),
            P.mc_percentile_bands(curve, m / "23_percentile_bands.png", style, scen_cap),
            P.mc_prob_vs_size(curve, m / "24_prob_positive_vs_size.png", style, scen_cap),
        ]

    # 3D surfaces + heatmaps.
    surf_path = paths.monte_carlo / "surface_grid.csv"
    if surf_path.exists():
        surface = pd.read_csv(surf_path)
        scenario = f"Immediate-execution stress (participation={mc_cfg['surfaces'].get('surface_participation', 1.0)})."
        o, i, zp = pivot_surface(surface, "prob_positive_profit")
        _, _, zm = pivot_surface(surface, "median_total_net_profit")
        written += [
            P.surface_3d(o, i, zp, m / "26_surface_prob_profit.png", style,
                         "P(net profit > 0)", "Monte Carlo robustness surface — probability of profit",
                         n_trials_surface, seedv, scenario, "probability of positive total net profit"),
            P.surface_3d(o, i, zm, m / "27_surface_median_profit.png", style,
                         "Median net profit ($)", "Monte Carlo robustness surface — median net profit",
                         n_trials_surface, seedv, scenario, "median total net profit ($)"),
            P.heatmap(o, i, zp, m / "28_heatmap_prob_profit.png", style,
                      "P(net profit > 0)", "Robustness heatmap — probability of profit",
                      n_trials_surface, seedv, scenario, "probability of positive total net profit"),
            P.heatmap(o, i, zm, m / "29_heatmap_median_profit.png", style,
                      "Median net profit ($)", "Robustness heatmap — median net profit",
                      n_trials_surface, seedv, scenario, "median total net profit ($)"),
        ]
        # Optional interactive HTML.
        html = P.surface_plotly_html(o, i, zp, PROJECT_ROOT / "docs" / "assets" / "surface_prob_profit.html",
                                     "P(net profit > 0)", "Monte Carlo robustness surface — probability of profit")
        if html:
            written.append(html)

    log.info("Generated %d charts.", len(written))
    return [str(p) for p in written]


# --- out-of-sample final ----------------------------------------------------

def run_final(source: str = "synthetic", seed: int = 42) -> dict:
    """Frozen out-of-sample evaluation: development vs untouched test partition."""
    paths = Paths(); paths.ensure()
    cfg = load_baseline_config()
    tl, _ = build_trade_log(source, seed)

    out = {"config_hash": config_hash(cfg.raw), "seed": seed, "version": __version__,
           "development_fraction": cfg.development_fraction}
    for part in ("development", "test"):
        sub = tl[tl["development_or_test_partition"] == part]
        m = compute_metrics(sub)
        m["exit_reasons"] = exit_reason_breakdown(sub)
        if len(sub):
            pt, lo, hi = bootstrap_ci(sub["gross_r_multiple"].to_numpy(), np.mean,
                                      n_boot=5000, seed=seed, block_size=5)
            m["mean_r_ci"] = {"point": pt, "lo": lo, "hi": hi, "contains_zero": bool(lo <= 0 <= hi)}
        out[part] = m
    _write_json(out, paths.final / "final_summary.json")
    log.info("Final OOS: dev mean R=%.3f, test mean R=%.3f",
             out["development"]["mean_r"], out["test"]["mean_r"])
    return out


def _load_json(path: Path) -> dict:
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def build_report(source: str = "synthetic", seed: int = 42) -> dict:
    """Collate persisted results into a single consolidated report table (JSON +
    Markdown) used by the paper and README. Assumes the analysis steps have run.
    """
    paths = Paths(); paths.ensure()
    baseline = _load_json(paths.deterministic / "baseline_metrics.json")
    caps = _load_json(paths.deterministic / "capacity_definitions.json")
    mc = _load_json(paths.monte_carlo / "mc_summary.json")
    decay = _load_json(paths.final / "decay_summary.json")
    final = _load_json(paths.final / "final_summary.json")

    report = {
        "version": __version__, "source": source, "seed": seed,
        "baseline": {k: baseline.get(k) for k in
                     ("trade_count", "win_rate", "mean_r", "median_r", "profit_factor",
                      "max_drawdown", "development_mean_r", "test_mean_r",
                      "ambiguous_trades", "gap_trades", "mean_r_bootstrap_ci", "config_hash")},
        "capacity_definitions": caps,
        "monte_carlo": {k: mc.get(k) for k in
                        ("reference_order_size", "n_trials", "confidence_capacity", "reference_summary")},
        "alpha_decay": decay.get("early_vs_late"),
        "alpha_decay_ci_excludes_zero": decay.get("early_vs_late_ci_excludes_zero"),
        "out_of_sample": {"development_mean_r": (final.get("development") or {}).get("mean_r"),
                          "test_mean_r": (final.get("test") or {}).get("mean_r"),
                          "test_mean_r_ci": (final.get("test") or {}).get("mean_r_ci")},
    }
    _write_json(report, paths.final / "report_tables.json")

    # Human-readable Markdown snapshot.
    md = _report_markdown(report)
    (paths.final / "report_tables.md").write_text(md, encoding="utf-8")
    log.info("Consolidated report written to %s", paths.final / "report_tables.json")
    return report


def _fmt(v, nd: int = 3) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        if v != v:  # NaN
            return "n/a"
        return f"{v:.{nd}g}"
    return str(v)


def _report_markdown(r: dict) -> str:
    b = r.get("baseline", {})
    lines = [
        "# ORB capacity study — consolidated results",
        "",
        f"- Source: `{r['source']}` | seed: {r['seed']} | version: {r['version']}",
        f"- Config hash (frozen baseline): `{b.get('config_hash')}`",
        "",
        "## Baseline (frozen ORB)",
        "",
        "| metric | value |",
        "|---|---|",
        f"| trades | {_fmt(b.get('trade_count'))} |",
        f"| win rate | {_fmt(b.get('win_rate'))} |",
        f"| mean gross R | {_fmt(b.get('mean_r'))} |",
        f"| median R | {_fmt(b.get('median_r'))} |",
        f"| profit factor | {_fmt(b.get('profit_factor'))} |",
        f"| max drawdown (R) | {_fmt(b.get('max_drawdown'))} |",
        f"| development mean R | {_fmt(b.get('development_mean_r'))} |",
        f"| test mean R | {_fmt(b.get('test_mean_r'))} |",
        f"| ambiguous trades | {_fmt(b.get('ambiguous_trades'))} |",
        "",
        "## Deterministic capacity (shares)",
        "",
        "| definition | simple model | advanced model |",
        "|---|---|---|",
    ]
    cd = r.get("capacity_definitions", {})
    sm = cd.get("simple_model", {}); am = cd.get("advanced_model", {})
    for k in ("profit_maximizing_capacity", "zero_alpha_capacity_requested",
              "zero_alpha_capacity_filled", "liquidity_capacity", "risk_adjusted_capacity"):
        lines.append(f"| {k} | {_fmt(sm.get(k), 6)} | {_fmt(am.get(k), 6)} |")
    ad = r.get("alpha_decay") or {}
    lines += [
        "",
        "## Historical alpha decay (early vs late)",
        "",
        f"- Early-half mean R: {_fmt(ad.get('early_mean'))}",
        f"- Late-half mean R: {_fmt(ad.get('late_mean'))}",
        f"- Difference (late-early): {_fmt(ad.get('diff'))}, 95% CI "
        f"[{_fmt(ad.get('diff_lo'))}, {_fmt(ad.get('diff_hi'))}]",
        f"- CI excludes zero: {r.get('alpha_decay_ci_excludes_zero')}",
        "",
        "_A decline is consistent with alpha decay under the frozen strategy; it does not,",
        "by itself, establish that crowding caused it._",
        "",
        "## Out-of-sample",
        "",
        f"- Development mean R: {_fmt((r.get('out_of_sample') or {}).get('development_mean_r'))}",
        f"- Test mean R: {_fmt((r.get('out_of_sample') or {}).get('test_mean_r'))}",
    ]
    return "\n".join(lines) + "\n"


def run_all(source: str = "synthetic", seed: int = 42) -> dict:
    """Full reproduction pipeline end-to-end."""
    log.info("=== ORB capacity study — full pipeline (source=%s seed=%d) ===", source, seed)
    if source == "real":
        # Ensure the canonical processed dataset exists (ingest once if missing).
        _spec, processed_rel, root = __import__(
            "orb_capacity.data_providers", fromlist=["load_data_source_spec"]
        ).load_data_source_spec()
        if not (root / processed_rel).exists():
            ingest_data()
    else:
        generate_synthetic(seed)
    validate_data(source, seed)
    run_baseline(source, seed)
    run_capacity(source, seed)
    run_monte_carlo_analysis(source, seed, final=False)
    run_surfaces(source, seed, final=False)
    run_decay(source, seed)
    run_final(source, seed)
    generate_charts(source, seed)
    report = build_report(source, seed)
    log.info("=== Pipeline complete ===")
    return report
