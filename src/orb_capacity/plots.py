"""Publication-quality chart generators.

Every figure gets a descriptive title, axis labels with units, a legend where
needed, and a scenario caption stating the modeling assumptions. Functions are
small and each returns the path written, so the CLI/reporting layer can compose
them. 3D robustness surfaces are drawn from the actual simulation grid (with the
grid points overlaid) and always ship an accessible matching heatmap.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from .config import load_yaml  # noqa: E402
from .logging_config import get_logger  # noqa: E402

log = get_logger(__name__)


class PlotStyle:
    """Loaded plotting configuration with sane fallbacks."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        cfg = cfg or {}
        self.dpi = int(cfg.get("dpi", 150))
        self.w = float(cfg.get("figure_width", 9.0))
        self.h = float(cfg.get("figure_height", 5.5))
        self.colors = cfg.get("colors", {})
        self.cmap_surface = cfg.get("cmap_surface", "viridis")
        self.cmap_heatmap = cfg.get("cmap_heatmap", "viridis")
        self.caption = cfg.get("default_caption", "Simulation study. Not investment advice.")
        style = cfg.get("style", "seaborn-v0_8-darkgrid")
        if style in plt.style.available:
            plt.style.use(style)

    def color(self, key: str, default: str = "#1f77b4") -> str:
        return self.colors.get(key, default)

    @classmethod
    def load(cls, path: str = "plotting.yaml") -> PlotStyle:
        try:
            return cls(load_yaml(path))
        except Exception as exc:  # config optional
            log.warning("Plotting config unavailable (%s); using defaults.", exc)
            return cls()


def _finish(fig: Figure, style: PlotStyle, caption: str, out: Path) -> Path:
    fig.text(0.01, 0.005, caption, fontsize=7, color="#555555", wrap=True, va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=style.dpi, bbox_inches="tight")
    plt.close(fig)
    return out


# --- baseline ---------------------------------------------------------------

def cumulative_curve(
    r: pd.Series, out: Path, style: PlotStyle, kind: str = "gross", caption: str = ""
) -> Path:
    fig, ax = plt.subplots(figsize=(style.w, style.h))
    eq = np.cumsum(r.to_numpy(dtype=float))
    ax.plot(range(1, len(eq) + 1), eq, color=style.color(kind), lw=1.6, label=f"Cumulative {kind} R")
    ax.axhline(0, color=style.color("neutral", "#888"), lw=0.8, ls="--")
    ax.set_title(f"Baseline ORB — cumulative {kind} R multiple")
    ax.set_xlabel("Trade number (chronological)")
    ax.set_ylabel("Cumulative R (risk multiples)")
    ax.legend(loc="best")
    return _finish(fig, style, caption or style.caption, out)


def drawdown_curve(r: pd.Series, out: Path, style: PlotStyle, caption: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(style.w, style.h))
    eq = np.cumsum(r.to_numpy(dtype=float))
    dd = np.maximum.accumulate(eq) - eq
    ax.fill_between(range(1, len(dd) + 1), -dd, 0, color=style.color("net", "#d62728"), alpha=0.5)
    ax.set_title("Baseline ORB — drawdown (R multiples)")
    ax.set_xlabel("Trade number (chronological)")
    ax.set_ylabel("Drawdown (R, negative)")
    return _finish(fig, style, caption or style.caption, out)


def r_distribution(r: pd.Series, out: Path, style: PlotStyle, caption: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(style.w, style.h))
    a = r.to_numpy(dtype=float)
    ax.hist(a, bins=40, color=style.color("gross", "#1f77b4"), alpha=0.8, edgecolor="white")
    ax.axvline(float(np.mean(a)), color=style.color("highlight", "#ff7f0e"), lw=1.5,
               label=f"mean = {np.mean(a):.2f} R")
    ax.axvline(0, color="#888", lw=0.8, ls="--")
    ax.set_title("Baseline ORB — trade R-multiple distribution")
    ax.set_xlabel("Gross R multiple per trade")
    ax.set_ylabel("Number of trades")
    ax.legend()
    return _finish(fig, style, caption or style.caption, out)


def long_vs_short(df: pd.DataFrame, out: Path, style: PlotStyle, caption: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(style.w, style.h))
    sides, means, wins = [], [], []
    for side in ("long", "short"):
        sub = df[df["direction"] == side]["gross_r_multiple"].to_numpy(float)
        sides.append(f"{side}\n(n={len(sub)})")
        means.append(float(np.mean(sub)) if sub.size else 0.0)
        wins.append(float((sub > 0).mean()) if sub.size else 0.0)
    x = np.arange(len(sides))
    ax.bar(x - 0.2, means, width=0.4, color=style.color("long", "#2ca02c"), label="Mean R")
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, wins, width=0.4, color=style.color("short", "#9467bd"), label="Win rate")
    ax.set_xticks(x); ax.set_xticklabels(sides)
    ax.set_title("Baseline ORB — long vs short performance")
    ax.set_ylabel("Mean gross R"); ax2.set_ylabel("Win rate (fraction)")
    ax.axhline(0, color="#888", lw=0.8, ls="--")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    return _finish(fig, style, caption or style.caption, out)


def results_by_year(df: pd.DataFrame, out: Path, style: PlotStyle, caption: str = "") -> Path:
    d = df.copy()
    d["year"] = pd.to_datetime(d["date"]).dt.year
    grp = d.groupby("year")["gross_r_multiple"]
    means = grp.mean(); counts = grp.count()
    fig, ax = plt.subplots(figsize=(style.w, style.h))
    ax.bar(means.index.astype(str), means.values, color=style.color("gross", "#1f77b4"))
    for x, (m, c) in enumerate(zip(means.values, counts.values, strict=False)):
        ax.text(x, m, f"n={c}", ha="center", va="bottom" if m >= 0 else "top", fontsize=8)
    ax.axhline(0, color="#888", lw=0.8, ls="--")
    ax.set_title("Baseline ORB — mean gross R by year")
    ax.set_xlabel("Year"); ax.set_ylabel("Mean gross R")
    return _finish(fig, style, caption or style.caption, out)


def exit_reason_distribution(df: pd.DataFrame, out: Path, style: PlotStyle, caption: str = "") -> Path:
    counts = df["exit_reason"].value_counts()
    fig, ax = plt.subplots(figsize=(style.w, style.h))
    ax.bar(counts.index.astype(str), counts.values, color=style.color("highlight", "#ff7f0e"))
    ax.set_title("Baseline ORB — exit-reason distribution")
    ax.set_xlabel("Exit reason"); ax.set_ylabel("Number of trades")
    for x, c in enumerate(counts.values):
        ax.text(x, c, str(c), ha="center", va="bottom", fontsize=8)
    return _finish(fig, style, caption or style.caption, out)


# --- capacity ---------------------------------------------------------------

def _line_vs_size(grid: pd.DataFrame, ycol: str, title: str, ylabel: str,
                  out: Path, style: PlotStyle, caption: str, pct: bool = False,
                  hline: float | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(style.w, style.h))
    g = grid.sort_values("order_size")
    y = g[ycol].to_numpy(float) * (100 if pct else 1)
    ax.plot(g["order_size"], y, "o-", color=style.color("net", "#d62728"))
    ax.set_xscale("log")
    if hline is not None:
        ax.axhline(hline, color="#888", lw=0.9, ls="--")
    ax.set_title(title)
    ax.set_xlabel("Requested order size (shares, log scale)")
    ax.set_ylabel(ylabel)
    return _finish(fig, style, caption or style.caption, out)


def capacity_multi_impact(
    grids: dict[float, pd.DataFrame], ycol: str, out: Path, style: PlotStyle,
    title: str, ylabel: str, caption: str = "", hline: float | None = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(style.w, style.h))
    cmap = plt.get_cmap("viridis")
    keys = sorted(grids)
    for i, imp in enumerate(keys):
        g = grids[imp].sort_values("order_size")
        ax.plot(g["order_size"], g[ycol], "o-", color=cmap(i / max(len(keys) - 1, 1)),
                label=f"impact {imp} bps")
    ax.set_xscale("log")
    if hline is not None:
        ax.axhline(hline, color="#888", lw=0.9, ls="--")
    ax.set_title(title)
    ax.set_xlabel("Requested order size (shares, log scale)")
    ax.set_ylabel(ylabel)
    ax.legend(title="Impact scale")
    return _finish(fig, style, caption or style.caption, out)


# --- historical decay -------------------------------------------------------

def rolling_r(df: pd.DataFrame, window: int, out: Path, style: PlotStyle, caption: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(style.w, style.h))
    r = df["gross_r_multiple"].reset_index(drop=True)
    roll = r.rolling(window).mean()
    ax.plot(range(1, len(roll) + 1), roll, color=style.color("gross", "#1f77b4"),
            label=f"rolling {window}-trade mean R")
    ax.axhline(0, color="#888", lw=0.8, ls="--")
    ax.axhline(float(r.mean()), color=style.color("highlight", "#ff7f0e"), lw=1.0, ls=":",
               label=f"full-sample mean = {r.mean():.2f} R")
    ax.set_title(f"Historical decay — rolling {window}-trade average R")
    ax.set_xlabel("Trade number (chronological)")
    ax.set_ylabel("Mean gross R")
    ax.legend(loc="best")
    return _finish(fig, style, caption or style.caption, out)


def early_vs_late_bar(stats: dict, out: Path, style: PlotStyle, caption: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(style.w, style.h))
    labels = ["Early half", "Late half"]
    vals = [stats["early_mean"], stats["late_mean"]]
    ax.bar(labels, vals, color=[style.color("long", "#2ca02c"), style.color("short", "#9467bd")])
    ax.axhline(0, color="#888", lw=0.8, ls="--")
    ax.set_title("Historical decay — early vs late mean R\n"
                 f"(difference {stats['diff']:.3f} R, 95% CI [{stats['diff_lo']:.3f}, {stats['diff_hi']:.3f}])")
    ax.set_ylabel("Mean gross R")
    return _finish(fig, style, caption or style.caption, out)


def performance_by_regime(summary: pd.DataFrame, out: Path, style: PlotStyle,
                          regime_kind: str = "volatility", caption: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(style.w, style.h))
    ax.bar(summary["regime"], summary["mean_r"], color=style.color("gross", "#1f77b4"))
    for x, (m, c) in enumerate(zip(summary["mean_r"], summary["trade_count"], strict=False)):
        ax.text(x, m, f"n={c}", ha="center", va="bottom" if m >= 0 else "top", fontsize=8)
    ax.axhline(0, color="#888", lw=0.8, ls="--")
    ax.set_title(f"Performance by {regime_kind} regime (mean gross R)")
    ax.set_xlabel(f"{regime_kind.capitalize()} regime"); ax.set_ylabel("Mean gross R")
    return _finish(fig, style, caption or style.caption, out)


# --- monte carlo ------------------------------------------------------------

def mc_distribution(trials: pd.DataFrame, col: str, out: Path, style: PlotStyle,
                    title: str, xlabel: str, caption: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(style.w, style.h))
    a = trials[col].to_numpy(float)
    a = a[np.isfinite(a)]
    ax.hist(a, bins=50, color=style.color("gross", "#1f77b4"), alpha=0.8, edgecolor="white")
    for p, c, ls in [(5, style.color("net", "#d62728"), "--"),
                     (50, style.color("highlight", "#ff7f0e"), "-"),
                     (95, style.color("net", "#d62728"), "--")]:
        ax.axvline(float(np.percentile(a, p)), color=c, ls=ls, lw=1.2,
                   label=f"p{p} = {np.percentile(a, p):.3g}")
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel("Number of trials")
    ax.legend()
    return _finish(fig, style, caption or style.caption, out)


def mc_percentile_bands(curve: pd.DataFrame, out: Path, style: PlotStyle, caption: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(style.w, style.h))
    g = curve.sort_values("order_size")
    ax.plot(g["order_size"], g["median_total_net_profit"], "o-",
            color=style.color("net", "#d62728"), label="median")
    ax.fill_between(g["order_size"], g["p5_total_net_profit"], g["p95_total_net_profit"],
                    color=style.color("net", "#d62728"), alpha=0.2, label="p5–p95 band")
    ax.set_xscale("log")
    ax.axhline(0, color="#888", lw=0.8, ls="--")
    ax.set_title("Monte Carlo — total net profit percentile bands by order size")
    ax.set_xlabel("Requested order size (shares, log scale)")
    ax.set_ylabel("Total net profit ($)")
    ax.legend()
    return _finish(fig, style, caption or style.caption, out)


def mc_prob_vs_size(curve: pd.DataFrame, out: Path, style: PlotStyle, caption: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(style.w, style.h))
    g = curve.sort_values("order_size")
    ax.plot(g["order_size"], g["prob_positive_profit"], "o-",
            color=style.color("gross", "#1f77b4"), label="P(total net profit > 0)")
    ax.set_xscale("log"); ax.set_ylim(-0.02, 1.02)
    ax.axhline(0.6, color="#888", lw=0.9, ls="--", label="60% threshold")
    ax.set_title("Monte Carlo — probability of positive profit vs order size")
    ax.set_xlabel("Requested order size (shares, log scale)")
    ax.set_ylabel("Probability")
    ax.legend()
    return _finish(fig, style, caption or style.caption, out)


def _surface_caption(z_desc: str, n_trials: int, seed: int, scenario: str, style: PlotStyle) -> str:
    return (f"Monte Carlo robustness surface. Z = {z_desc}. n_trials={n_trials} per grid cell, "
            f"seed={seed}. {scenario} {style.caption}")


def surface_3d(
    order_sizes: np.ndarray, impact_scales: np.ndarray, z: np.ndarray,
    out: Path, style: PlotStyle, z_label: str, title: str,
    n_trials: int, seed: int, scenario: str = "", z_desc: str = "",
) -> Path:
    """3D Monte Carlo robustness surface with the actual grid points overlaid.

    Uses log10(order size) on X so the wide size range is legible. No smoothing
    or interpolation beyond the plotted mesh between real grid cells.
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)

    fig = plt.figure(figsize=(style.w + 1, style.h + 1.5))
    ax = fig.add_subplot(111, projection="3d")
    X = np.log10(order_sizes)
    XX, YY = np.meshgrid(X, impact_scales)
    surf = ax.plot_surface(XX, YY, z, cmap=style.cmap_surface, edgecolor="k",
                           linewidth=0.3, alpha=0.9, antialiased=True)
    ax.scatter(XX.ravel(), YY.ravel(), z.ravel(), color="k", s=8, depthshade=True)
    ax.set_title(title)
    ax.set_xlabel("log10(order size, shares)")
    ax.set_ylabel("Impact scale (bps)")
    ax.set_zlabel(z_label)
    cb = fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1)
    cb.set_label(z_label)
    cap = _surface_caption(z_desc or z_label, n_trials, seed, scenario, style)
    return _finish(fig, style, cap, out)


def heatmap(
    order_sizes: np.ndarray, impact_scales: np.ndarray, z: np.ndarray,
    out: Path, style: PlotStyle, z_label: str, title: str,
    n_trials: int, seed: int, scenario: str = "", z_desc: str = "",
) -> Path:
    """Accessible heatmap matching a 3D surface (same underlying grid values)."""
    fig, ax = plt.subplots(figsize=(style.w, style.h))
    im = ax.imshow(z, origin="lower", aspect="auto", cmap=style.cmap_heatmap)
    ax.set_xticks(range(len(order_sizes)))
    ax.set_xticklabels([f"{int(s):,}" for s in order_sizes], rotation=45, ha="right")
    ax.set_yticks(range(len(impact_scales)))
    ax.set_yticklabels([f"{s:g}" for s in impact_scales])
    ax.set_xlabel("Requested order size (shares)")
    ax.set_ylabel("Impact scale (bps)")
    ax.set_title(title)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            val = z[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if im.norm(val) < 0.5 else "black")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(z_label)
    cap = _surface_caption(z_desc or z_label, n_trials, seed, scenario, style)
    return _finish(fig, style, cap, out)


def surface_plotly_html(
    order_sizes: np.ndarray, impact_scales: np.ndarray, z: np.ndarray,
    out: Path, z_label: str, title: str,
) -> Path | None:
    """Optional interactive Plotly HTML surface. Returns None if plotly absent."""
    try:
        import plotly.graph_objects as go
    except Exception as exc:  # optional dependency
        log.warning("Plotly unavailable; skipping interactive surface: %s", exc)
        return None
    fig = go.Figure(data=[go.Surface(
        x=np.log10(order_sizes), y=impact_scales, z=z, colorscale="Viridis",
        colorbar=dict(title=z_label))])
    fig.update_layout(
        title=title,
        scene=dict(xaxis_title="log10(order size)", yaxis_title="Impact scale (bps)",
                   zaxis_title=z_label),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out))
    return out
