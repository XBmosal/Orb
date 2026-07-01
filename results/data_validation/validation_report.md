# Data validation report — SPY

- Date range: **2008-01-22 … 2021-05-06**
- RTH bars: **1,300,717** across **3,347** sessions
- Status: **OK**
- Timezone: **America/New_York** (source assumed America/Denver, inferred from the volume profile — see note below)
- Bar label: bar_start; interval 1min; volume units shares (scaled x100)

## Cleaning actions (conservative, documented)

- dropped exact-duplicate rows
- sorted timestamps ascending
- dropped 0 residual duplicate timestamps (keep first)
- localized America/Denver -> America/New_York (DST-aware)
- scaled volume by 100 (lots -> shares)
- filtered to regular trading hours 09:30-16:00 ET

## Session composition

- Full 390-bar sessions: **3,320**
- Early-close sessions: **25** (handled: EOD exit falls back to the last available bar; no 15:55 exit is forced)
- Incomplete sessions (ended 15:59 but < 390 bars): **2** (missing-minute bars; days with an incomplete opening range are skipped by the strategy)
- Extended-hours bars excluded: **132,063**
- Exact-duplicate rows dropped: **638,054**
- Residual duplicate timestamps dropped: **0**
- DST-transition rows dropped: **0**

## Data-quality issues detected (reported, not silently altered)

- `zero_volume`: 286

## Timezone inference note

The vendor file carries no timezone metadata. Interpreting the timestamps as
America/Denver wall-clock and converting to America/New_York places the
intraday volume peaks exactly at 09:30 and 15:59 ET and yields a clean
390-bar regular session (median), while a fixed UTC-7 offset does not and the
raw peak minute (13:59) is stable across January and July — confirming
DST-aware local time. This inference is documented and should be revisited if
provider metadata becomes available.

> Data-quality issues are reported here and flagged per-trade in the trade log;
> no bars were invented, interpolated, or smoothed.
