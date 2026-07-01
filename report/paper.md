# Strategy Crowding, Market Impact, and Capacity: A Simulation Study of the New York Opening-Range Breakout

**Version 1.0.0 — reproducible simulation study.**
*This manuscript has not undergone peer review. It is a research/educational
simulation and is not investment advice.*

---

## Abstract

We build a fully reproducible framework to study how increasing participation,
transaction costs, limited liquidity, partial fills, and market impact affect the
capacity and net profitability of a fixed New York opening-range breakout (ORB)
strategy on SPY. The framework cleanly separates three questions that are often
conflated: **capacity/crowding** (sensitivity to requested order size), **historical
alpha decay** (performance of a frozen strategy through time), and **Monte Carlo
robustness** (sensitivity to uncertain execution assumptions). We implement an
event-driven, look-ahead-free backtester; a transparent square-root market-impact
execution model with simple and advanced (multi-bar VWAP) partial-fill modes; a
deterministic capacity sweep yielding five distinct capacity definitions; and a
vectorized Monte Carlo engine using dependence-preserving bootstraps that produces
genuine three-dimensional robustness surfaces. The primary dataset is **real** SPY 1-minute data (Interactive Brokers, 2008–2021;
1,300,717 regular-hours bars over 3,347 sessions); a deterministic synthetic
generator is retained only for tests and development. On the real data the frozen
2:1 ORB has **no reliable gross edge**: mean −0.022 R per trade (95% bootstrap CI
[−0.062, +0.020], including zero), win rate 38.2%, profit factor 0.96 over 3,340
trades. Consequently every profitability-based capacity definition collapses to
≈ 1 share and the risk-adjusted capacity is undefined; the Monte Carlo probability
of positive net profit is ≈ 0 across the entire order-size × impact grid, because
execution costs can only worsen an already-negative expectancy. We find **no
evidence of alpha decay** (early-vs-late mean-R difference +0.022 R, CI [−0.062,
+0.107], including zero); profitable years are scattered (2008, 2010, 2017, 2020,
2021) and the edge is weakly regime-dependent but negative in every volatility
regime. The methodological contribution — cleanly separating capacity, decay, and
robustness; retaining all scenarios; stamping every result with its configuration;
and inferring the dataset's undocumented timezone from its own volume profile — is
independent of this particular (negative) result.

---

## 1. Introduction

Opening-range breakout strategies are among the most widely described intraday
systems. Their popularity raises a natural set of questions: if many participants
trade the same signal at the same time of day, how much capital can the signal
absorb before execution costs eliminate the edge, and can we distinguish a
genuine change in the underlying edge (alpha decay) from the mechanical erosion of
returns by trading costs (capacity) and from mere sensitivity to modeling
assumptions (robustness)? This study builds an end-to-end simulation system to
address these questions in a disciplined, reproducible way.

## 2. Research question

> How do increasing participation, transaction costs, limited liquidity, partial
> fills, and market impact affect the capacity and net profitability of a New York
> opening-range breakout strategy?

We treat three sub-questions as distinct throughout:

1. **Capacity/crowding** — vary requested order size against a fixed edge.
2. **Historical alpha decay** — hold the strategy fixed and compare periods.
3. **Uncertainty/robustness** — vary execution assumptions via Monte Carlo.

## 3. Hypotheses

- **H1 (capacity):** net profit per requested share is non-increasing in order
  size; beyond some size, marginal net profit turns negative under aggressive
  execution.
- **H2 (decay):** the frozen strategy's mean R is not constant across the sample.
- **H3 (robustness):** the probability of positive profit is decreasing in both
  order size and impact scale.
These are framed as descriptive expectations for a simulation study, not as
tests of a market efficiency claim.

## 4. Related concepts

We draw on standard ideas: square-root market impact (impact growing with the
square root of participation), strategy capacity as the size at which costs offset
alpha, alpha decay as the deterioration of a signal's edge over time, and block
bootstrap methods for dependent time series. We do **not** claim novelty in these
components; the contribution is an integrated, reproducible measurement pipeline
that keeps the three questions separate and honest about assumptions.

## 5. Data

- **Instrument:** SPY. **Frequency:** 1-minute OHLCV. **Timezone:**
  America/New_York. **Session:** 09:30–16:00.
- **Columns (canonical):** `timestamp, symbol, open, high, low, close, volume`
  (plus `trade_count`, `vwap`, `source_file`).
- **Primary sample:** real SPY 1-minute data from Interactive Brokers,
  **2008-01-22 to 2021-05-06**, delivered as a single CSV inside a `.7z` archive.
  After removing exact-duplicate rows (2,070,834 → 1,432,780) and filtering to
  regular hours, the analysis set is **1,300,717 bars over 3,347 sessions** (3,320
  full 390-bar sessions, 25 early closes, 2 incomplete).

The vendor file carries the IBKR-specific `barCount` and `average` (WAP) fields
and **no timezone metadata**. We infer the timezone from the data itself: the
intraday total-volume profile peaks at the minutes that map to 09:30 and 15:59 ET
only under an `America/Denver` → `America/New_York` conversion (a fixed UTC−7
offset breaks in summer), and the raw peak minute is stable across January and
July, confirming DST-aware local time. IBKR reports US-equity historical volume in
**round lots**; scaling by 100 yields a median regular-hours daily volume of
≈ 88 M shares, consistent with SPY's average daily volume in this era. Both the
timezone inference and the lot scaling are documented modeling decisions recorded
in the dataset manifest and metadata.

A deterministic synthetic generator (`SyntheticProvider`, seed 42) is retained
**only** for unit tests, edge-case fixtures, and development when real data is
absent; it is never used for the research findings.

## 6. Data validation

The loader normalizes timestamps to the exchange timezone (handling naive/UTC
input and DST via tz-aware timestamps), sorts chronologically, drops exact
duplicate timestamps, and filters to regular hours. A separate validator
*detects and reports* — without silently mutating prices — negative/zero volume,
non-finite prices, invalid OHLC relationships (`high < low`, body outside
range), non-positive prices, unsorted timestamps, and duplicates, emitting
per-bar quality flags that propagate to the trade log. On the real dataset the
validator reports **no fatal issues** and only **286 zero-volume bars** out of
1.30 M (≈ 0.02%); the full report, cleaning log, and session composition are in
`results/data_validation/validation_report.md`.

## 7. Strategy specification

The frozen rules (config-driven, hash-stamped) are: opening range 09:30–09:44
(15 bars); first eligible signal 09:45; a completed candle closing strictly beyond
the OR triggers a long/short signal; entry at the next bar's open; stop at the
opposite OR side; target at 2R; one trade per day; forced flat at 15:55.
Intrabar stop/target ambiguity resolves to stop-first (flagged); gaps fill at the
achievable open. The configuration is frozen before the out-of-sample test set is
read (§20).

## 8. Backtest methodology

An event-driven backtester iterates sessions chronologically and, within a
session, only ever consults bars up to the current decision point. The
development/test split is **by trading date** (first 70% / final 30%), never by
row and never shuffled. The backtester emits the full required trade log
(one row per trade, 29 columns) in CSV and Parquet. Look-ahead freedom is
enforced by tests that perturb or remove all bars *after* a trade's exit and
assert the trade is unchanged (`tests/test_no_lookahead.py`).

## 9. Execution model

Per-share cost = half-spread + modeled impact + commission + fees + optional
noise, applied with the correct sign for long/short and entry/exit. Impact uses
the transparent square-root-of-participation model
`impact_bps = impact_scale_bps × sqrt(requested/observed_volume)`. Entry child
fills reference the theoretical entry price and exit child fills the theoretical
exit price, isolating modeled execution cost from incidental liquidation drift.
A trade can exit only the quantity it entered; exits use forced end-of-day
liquidation. All assumptions are configurable in `config/execution_scenarios.yaml`.

## 10. Capacity definitions

We report five distinct definitions rather than a single number:

1. **Profit-maximizing** — size maximizing total modeled net profit.
2. **Zero-alpha** — size where net profit per requested (or filled) share reaches
   zero (interpolated in log-size).
3. **Liquidity** — largest size meeting participation and minimum fill-rate
   constraints.
4. **Risk-adjusted** — largest size with profit factor ≥ 1, mean net R ≥ 0, and
   drawdown below threshold.
5. **Monte Carlo confidence** — largest size for which a probability condition
   (e.g. `P(profit>0) ≥ 60%`) holds.

## 11. Deterministic sensitivity analysis

We sweep the order-size grid {1 … 100,000} against impact scale {2.5, 5, 10, 20}
bps, half-spread {\$0.005, \$0.01, \$0.02}, and participation {1%, 5%, 10%, 20%},
retaining **every** scenario (profitable or not) in
`results/deterministic/capacity_results.csv`. The mechanics behave as expected on
the real data — the simple fill model's fill rate falls with size (fill-rate
rejection) while the advanced model spreads size across bars and is bounded by
absorbable daily volume — but because gross expectancy is negative, every scenario
loses money; the sweep quantifies *how fast* losses grow with size and impact, not
a profitable operating region.

## 12. Monte Carlo methodology

The engine resamples the trade ledger and perturbs execution assumptions across
5,000 (development) / 10,000 (final) trials. For tractability it uses a vectorized,
exact implementation of the simple single-bar fill model, enabling full 3D
surfaces in minutes. Reproducibility is guaranteed by a single seeded
`numpy.Generator`; tests confirm identical output for identical seeds and
different output across seeds, probabilities within [0,1], and correctly ordered
percentiles.

## 13. Uncertainty distributions

Each uncertain variable uses a bounded, valid distribution
(`config/monte_carlo.yaml`): half-spread ~ Triangular(0.004, 0.010, 0.025);
impact scale ~ Lognormal (median 5 bps, clipped [1, 40]); volume multiplier ~
Lognormal (median 1, clipped [0.25, 4]); fill probability ~ Beta(12, 2) ∈ [0,1];
participation ~ Triangular; commission ~ Triangular; entry/exit delay ~
Categorical; execution noise ~ Normal. Tests assert no negative spreads or
volumes and probabilities in [0,1].

## 14. Block-bootstrap method

Because trades are time-ordered, we preserve temporal dependence. Resampling by
row index automatically carries each observation's related variables (gross R,
direction, volumes, regime, OR width, date). Supported schemes: day-level,
week-level, moving-block (fixed length), stationary-block (geometric length,
Politis–Romano), and regime-conditioned (stratified by volatility regime). The
default is a moving-block bootstrap with block length 5.

## 15. Three-dimensional Monte Carlo robustness surfaces

For every (order size, impact scale) cell we run a full Monte Carlo trial set and
record `P(total net profit > 0)` and median net profit. The primary surface uses
an **immediate-execution stress** (participation pinned high) so the order-size
axis meaningfully drives participation and hence impact; this produces a genuine
probability transition from 1 to 0 across the grid. Each figure includes labeled
axes with units, a colorbar, the trial count and seed, the scenario description,
the actual grid points overlaid, and an accessible matching heatmap
(`charts/monte_carlo/26–29`). These are robustness surfaces, **not** price
forecasts.

## 16. Historical alpha-decay analysis

Using the frozen low-impact baseline, we compute annual and rolling statistics and
compare early vs late halves with a bootstrap CI for the difference. On the real
data the early-half mean R is **−0.033** and the late-half **−0.011**; the
difference is **+0.022 R**, 95% CI **[−0.062, +0.107]** (**includes zero**).
Profitable years are scattered (2008 +0.09, 2010 +0.01, 2017 +0.03, 2020 +0.05,
2021 +0.08) rather than front-loaded, and the cumulative-R curve actually peaks
early (≈ +26 R during the high-volatility 2008–2010 window) before bleeding lower.
We therefore find **no evidence of alpha decay**: the frozen edge is
indistinguishable from a small negative constant throughout, not a declining one.
Strategy popularity/crowding is not observed and is not invoked.

## 17. Regime analysis

We label each trade's volatility regime by relative opening-range width, and its
volume regime by session volume, using fixed development-set terciles (not re-tuned
to results). On the real data the edge is **negative in every regime**: mean R
−0.033 (low), −0.013 (medium), −0.017 (high). High-volatility days have the best
win rate (40.1% vs 36.4% low) but still a profit factor below 1. So the strategy is
only weakly regime-dependent and never crosses into positive expectancy — there is
no regime in which the fixed 2:1 ORB is reliably profitable on this sample.

## 18. Out-of-sample results

The frozen strategy is evaluated once on the untouched final-30% test set
(2017-05-11 to 2021-05-06): development mean R **−0.037** vs test mean R **+0.014**.
The test point estimate is marginally positive but well within noise (the
full-sample mean-R 95% CI is [−0.062, +0.020], including zero), and it is *higher*
than the development period — the opposite of what alpha decay would predict. We do
not interpret the small positive test figure as evidence of a real edge.

## 19. Deterministic capacity results

Because the real-data baseline has no gross edge, the profitability-based capacity
definitions **collapse to the smallest grid size (≈ 1 share)**: net profit per
requested (and per filled) share is already ≤ 0 at the smallest size, so the
profit-maximizing and zero-alpha capacities are ~1 and the risk-adjusted capacity
is undefined (no size satisfies profit factor ≥ 1). The purely mechanical
*liquidity* capacity (participation and fill-rate constraints only) is large
(10⁴–10⁵ shares) but irrelevant given negative expectancy. The Monte Carlo
`P(profit>0)` is ≈ 0 across the whole order-size × impact grid — a flat floor
rather than a transition — so the informative robustness view is the
**median-net-profit** surface, which deepens monotonically from ≈ −$28 M to
< −$10¹² as size and impact grow under the immediate-execution stress. The
qualitative conclusion is robust to the impact assumptions: with no gross alpha,
larger size and higher impact can only make a negative expectancy worse.

## 20. Reproducibility statement

Every result is produced by versioned CLI commands from a fixed seed (42). Each
result artifact is written alongside a JSON snapshot of the configuration that
produced it and a short config hash, so any table or figure traces to its exact
assumptions. The frozen strategy config hash for this manuscript is `e5c1be2a`.
`python -m orb_capacity.cli ingest-data && python -m orb_capacity.cli run-all
--source real --seed 42` regenerates every real-data result (the synthetic path
drops `--source real`); `make test` runs the deterministic test suite (95 tests,
including the real-data loader). The dataset manifest, processed metadata, and
validation report record the archive SHA-256, cleaning actions, timezone
inference, and split boundaries.

## 21. Limitations

Minute bars do not reconstruct order-book events; intrabar event ordering may be
unknown (handled conservatively); historical spread assumptions may be inaccurate;
**market impact is simplified** (a single square-root term) and **bar volume is not
immediately available liquidity**; partial fills, execution delay, and slippage are
**modeled**, not observed; Monte Carlo results depend entirely on the chosen
distributions, and resampling cannot create information absent from the sample; the
3D surfaces are **robustness surfaces, not forecasts**; **strategy popularity is not
directly observed**, so historical deterioration **does not prove** crowding caused
decay; SPY findings may not generalize to NQ or other instruments; broad parameter
exploration risks data-mining bias; and **capacity estimates are model-dependent**.
Two dataset-specific caveats matter here: (i) the vendor file's **timezone was
inferred** from its volume profile rather than supplied, and although the evidence
is strong (clean 390-bar sessions; peaks at 09:30/15:59 ET; DST-stable), a wrong
timezone would shift the opening range; (ii) IBKR volume was **assumed to be round
lots** and scaled ×100 — the scaling only affects the participation/impact model,
not the gross backtest. The IBKR bars are **not dividend-adjusted**, which is
appropriate for an intraday session-contained strategy. Finally, the frozen 2:1
ORB is a single, deliberately simple specification; its negative result is a
statement about *this* rule on *this* instrument and period, not about
opening-range strategies in general.

## 22. Conclusion

We provide an integrated, reproducible framework that measures capacity, alpha
decay, and robustness for a frozen ORB strategy while keeping those concepts
distinct and explicit about assumptions. On **real SPY 1-minute data (2008–2021)**
the fixed 2:1 opening-range breakout has no reliable gross edge (mean −0.022 R, CI
including zero, profit factor 0.96), so it has **effectively no positive capacity**:
execution costs and larger size only deepen an already-negative expectancy, and the
probability of positive net profit is ≈ 0 across the whole order-size × impact grid.
We find **no evidence of alpha decay** — performance is scattered across years and
weakly regime-dependent but negative throughout — and we explicitly decline to
invoke unobserved crowding. This is an honest negative result, and it is exactly
the case the framework is designed to report faithfully: the methodological
contribution — separating the three questions, retaining all scenarios (including
unprofitable ones), stamping every result with its configuration, inferring the
dataset's undocumented timezone from its own volume profile, and drawing genuine
simulation-based robustness surfaces — stands independently of the sign of the
result.

## 23. Reproducibility statement (commands)

See §20 and the README. Key commands: `make setup`, `make all`, `make test`.

## 24. References

See `report/references.bib`.

## 25. Appendix

- **Trade-log schema:** 29 columns, defined in `src/orb_capacity/models.py`.
- **Config files:** `config/baseline_strategy.yaml`,
  `config/execution_scenarios.yaml`, `config/monte_carlo.yaml`,
  `config/plotting.yaml`.
- **Result tables:** `results/deterministic/`, `results/monte_carlo/`,
  `results/final/` (each with a config snapshot).
- **Figures:** `charts/baseline/`, `charts/capacity/`, `charts/historical_decay/`,
  `charts/monte_carlo/` (29 figures) and `docs/assets/` (interactive HTML surface).
