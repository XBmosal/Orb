"""Real-data ingestion.

Turns the extracted vendor CSV into the project's canonical processed dataset
and writes full provenance: a dataset manifest, processed-data metadata, and a
data-validation report. Everything downstream (``--source real``) reads the
resulting Parquet, so the heavy CSV is parsed exactly once.

Cleaning is conservative and fully documented: drop exact-duplicate rows, sort,
localize the (Mountain wall-clock) timestamps to New York, scale round-lot volume
to shares, and filter to the regular 09:30-16:00 ET session. No bars are invented
or interpolated; invalid rows are reported, not silently altered.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, time
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .config import PROJECT_ROOT
from .data_providers import MappedCsvProvider, load_data_source_spec
from .logging_config import get_logger
from .validation import validate_bars

log = get_logger(__name__)

RTH_OPEN = time(9, 30)
RTH_CLOSE = time(16, 0)
FULL_SESSION_BARS = 390  # 09:30..15:59 inclusive

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"
VALIDATION_DIR = PROJECT_ROOT / "results" / "data_validation"

CANONICAL_COLUMNS = [
    "timestamp", "symbol", "open", "high", "low", "close", "volume",
    "trade_count", "vwap", "source_file", "session_date",
]


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _git_commit() -> str | None:
    try:
        import subprocess

        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:  # git optional
        return None


def _write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return str(o)

    with path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=default)


def build_processed_dataset(source_name: str | None = None, write_sample: bool = True) -> pd.DataFrame:
    """Ingest the active real source into the canonical processed dataset.

    Returns the processed DataFrame and writes:
    ``data/processed/spy_1min_rth.parquet`` (+ ``.metadata.json``),
    ``data/dataset_manifest.json``, and the validation report under
    ``results/data_validation/``.
    """
    spec, processed_rel, root = load_data_source_spec(source_name)
    processed_path = root / processed_rel
    symbol = spec["symbol"]

    provider = MappedCsvProvider(spec, root)
    raw = provider.get_bars(symbol)  # tz-aware ET, all hours, exact-dups dropped, volume scaled
    raw_file = raw["source_file"].iloc[0] if len(raw) else "unknown"

    # Sort chronologically; drop any residual duplicate timestamps (keep first).
    raw = raw.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    dup_ts = int(raw["timestamp"].duplicated().sum())
    raw = raw.drop_duplicates(subset="timestamp", keep="first").reset_index(drop=True)

    # Regular-trading-hours filter (09:30-16:00 ET). Extended hours are excluded
    # from the analysis but remain in the raw archive.
    t = raw["timestamp"].dt.time
    rth_mask = (t >= RTH_OPEN) & (t < RTH_CLOSE)
    n_extended = int((~rth_mask).sum())
    df = raw.loc[rth_mask].reset_index(drop=True)
    df["symbol"] = symbol
    df["session_date"] = df["timestamp"].dt.date

    for col in ("trade_count", "vwap", "source_file"):
        if col not in df.columns:
            df[col] = np.nan
    df = df[CANONICAL_COLUMNS]

    # Validation (OHLC/volume quality) on the RTH bars.
    report, flags = validate_bars(df)

    # Session-level diagnostics.
    per_day = df.groupby("session_date").agg(
        n_bars=("timestamp", "size"),
        last_time=("timestamp", lambda s: s.dt.time.max()),
        first_time=("timestamp", lambda s: s.dt.time.min()),
    )
    early_close = per_day[per_day["last_time"] < time(15, 59)]
    incomplete = per_day[(per_day["n_bars"] < FULL_SESSION_BARS) & (per_day["last_time"] >= time(15, 59))]
    full_sessions = per_day[per_day["n_bars"] == FULL_SESSION_BARS]

    start_date = str(df["session_date"].min())
    end_date = str(df["session_date"].max())
    n_days = int(df["session_date"].nunique())

    # --- write processed parquet + metadata ---
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(processed_path, index=False)

    archive_rel = spec.get("source_archive")
    archive_path = root / archive_rel if archive_rel else None
    archive_sha = spec.get("source_archive_sha256")
    if archive_path and archive_path.exists():
        computed = _sha256(archive_path)
        if archive_sha and computed != archive_sha:
            log.warning("Archive SHA-256 mismatch: config=%s computed=%s", archive_sha, computed)
        archive_sha = computed

    metadata = {
        "symbol": symbol,
        "start_date": start_date,
        "end_date": end_date,
        "n_trading_days": n_days,
        "n_bars": int(len(df)),
        "timezone": spec.get("target_timezone", "America/New_York"),
        "source_timezone_assumed": spec.get("source_timezone"),
        "timezone_inference_note": (
            "Source timezone inferred from the intraday volume profile "
            "(peaks at 09:30/15:59 ET after Denver->NY conversion); not from vendor metadata."
        ),
        "bar_interval": "1min",
        "bar_label": spec.get("timestamp_label", "bar_start"),
        "volume_units": spec.get("volume_units_after_scale", "shares"),
        "volume_scale_applied": spec.get("volume_scale", 1.0),
        "adjusted": spec.get("adjusted", False),
        "extended_hours_excluded_bars": n_extended,
        "cleaning_actions": [
            "dropped exact-duplicate rows",
            "sorted timestamps ascending",
            f"dropped {dup_ts} residual duplicate timestamps (keep first)",
            "localized America/Denver -> America/New_York (DST-aware)",
            f"scaled volume by {spec.get('volume_scale', 1.0)} (lots -> shares)",
            "filtered to regular trading hours 09:30-16:00 ET",
        ],
        "n_full_sessions": int(len(full_sessions)),
        "n_early_close_sessions": int(len(early_close)),
        "n_incomplete_sessions": int(len(incomplete)),
        "early_close_dates": [str(d) for d in early_close.index[:50]],
        "source_archive": archive_rel,
        "source_archive_sha256": archive_sha,
        "provider": spec.get("provider"),
        "license_note": spec.get("license_note"),
        "processing_config_hash": None,
        "code_version": __version__,
        "git_commit": _git_commit(),
        "processed_path": str(processed_rel),
    }
    _write_json(metadata, processed_path.with_suffix(".metadata.json"))

    # --- dataset manifest ---
    manifest = {
        "original_archive": archive_rel,
        "archive_sha256": archive_sha,
        "archive_size_bytes": (archive_path.stat().st_size if archive_path and archive_path.exists() else None),
        "extraction_date": datetime.now(UTC).isoformat(),
        "extracted_files": [raw_file],
        "detected_format": "csv",
        "detected_symbols": [symbol],
        "detected_date_range": [start_date, end_date],
        "detected_bar_frequency": "1min",
        "detected_timezone_assumption": spec.get("source_timezone"),
        "raw_row_count_after_dedup": int(len(raw)),
        "rth_row_count": int(len(df)),
        "column_mapping": spec["column_map"],
        "data_provider": spec.get("provider"),
        "license_notes": spec.get("license_note"),
        "validation_warnings": report.issues,
        "excluded": {
            "extended_hours_bars": n_extended,
            "reason": "analysis restricted to regular trading hours 09:30-16:00 ET",
        },
    }
    _write_json(manifest, root / "data" / "dataset_manifest.json")

    # --- validation report (json + markdown) ---
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    val_summary = {
        "symbol": symbol,
        "n_bars": int(len(df)),
        "n_sessions": n_days,
        "date_range": [start_date, end_date],
        "is_ok": report.is_ok,
        "issues": report.issues,
        "fatal": report.fatal,
        "n_full_sessions": int(len(full_sessions)),
        "n_early_close_sessions": int(len(early_close)),
        "n_incomplete_sessions": int(len(incomplete)),
        "extended_hours_bars_excluded": n_extended,
        "residual_duplicate_timestamps_dropped": dup_ts,
        "exact_duplicate_rows_dropped": provider.dropped_exact_duplicates,
        "dst_rows_dropped": provider.dropped_dst_rows,
    }
    _write_json(val_summary, VALIDATION_DIR / "validation_summary.json")
    (VALIDATION_DIR / "validation_report.md").write_text(
        _validation_markdown(val_summary, metadata), encoding="utf-8"
    )

    # --- committable sample (synthetic if redistribution not permitted) ---
    if write_sample:
        _write_sample(df, symbol)

    log.info(
        "Ingested %s: %d RTH bars, %d sessions (%s..%s); full=%d early_close=%d incomplete=%d",
        symbol, len(df), n_days, start_date, end_date,
        len(full_sessions), len(early_close), len(incomplete),
    )
    return df


def _write_sample(df: pd.DataFrame, symbol: str) -> None:
    """Write a small committable sample. Because redistribution rights for the
    real vendor data are not confirmed, we commit a SYNTHETIC sample session
    instead (clearly named), not real bars."""
    from .data_loader import normalize_bars
    from .data_providers import SyntheticProvider

    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    syn = normalize_bars(SyntheticProvider(seed=42).get_bars(symbol))
    one = syn[syn["session_date"] == syn["session_date"].iloc[0]]
    one.to_csv(SAMPLE_DIR / "spy_1min_sample.csv", index=False)
    note = SAMPLE_DIR / "README.md"
    note.write_text(
        "# data/sample/\n\n"
        "`spy_1min_sample.csv` is a **synthetic** sample session (deterministic, "
        "seed 42). The real vendor dataset is not redistributed here because its "
        "redistribution rights are not confirmed; supply your own licensed file in "
        "`data/raw/` and run `python -m orb_capacity.cli ingest-data`.\n",
        encoding="utf-8",
    )


def _validation_markdown(s: dict, meta: dict) -> str:
    lines = [
        f"# Data validation report — {s['symbol']}",
        "",
        f"- Date range: **{s['date_range'][0]} … {s['date_range'][1]}**",
        f"- RTH bars: **{s['n_bars']:,}** across **{s['n_sessions']:,}** sessions",
        f"- Status: **{'OK' if s['is_ok'] else 'FATAL'}**",
        f"- Timezone: **{meta['timezone']}** (source assumed {meta['source_timezone_assumed']}, "
        "inferred from the volume profile — see note below)",
        f"- Bar label: {meta['bar_label']}; interval {meta['bar_interval']}; "
        f"volume units {meta['volume_units']} (scaled x{meta['volume_scale_applied']})",
        "",
        "## Cleaning actions (conservative, documented)",
        "",
    ]
    lines += [f"- {a}" for a in meta["cleaning_actions"]]
    lines += [
        "",
        "## Session composition",
        "",
        f"- Full 390-bar sessions: **{s['n_full_sessions']:,}**",
        f"- Early-close sessions: **{s['n_early_close_sessions']:,}** "
        "(handled: EOD exit falls back to the last available bar; no 15:55 exit is forced)",
        f"- Incomplete sessions (ended 15:59 but < 390 bars): **{s['n_incomplete_sessions']:,}** "
        "(missing-minute bars; days with an incomplete opening range are skipped by the strategy)",
        f"- Extended-hours bars excluded: **{s['extended_hours_bars_excluded']:,}**",
        f"- Exact-duplicate rows dropped: **{s['exact_duplicate_rows_dropped']:,}**",
        f"- Residual duplicate timestamps dropped: **{s['residual_duplicate_timestamps_dropped']:,}**",
        f"- DST-transition rows dropped: **{s['dst_rows_dropped']:,}**",
        "",
        "## Data-quality issues detected (reported, not silently altered)",
        "",
    ]
    if s["issues"]:
        lines += [f"- `{k}`: {v}" for k, v in sorted(s["issues"].items())]
    else:
        lines.append("- none")
    lines += [
        "",
        "## Timezone inference note",
        "",
        "The vendor file carries no timezone metadata. Interpreting the timestamps as",
        "America/Denver wall-clock and converting to America/New_York places the",
        "intraday volume peaks exactly at 09:30 and 15:59 ET and yields a clean",
        "390-bar regular session (median), while a fixed UTC-7 offset does not and the",
        "raw peak minute (13:59) is stable across January and July — confirming",
        "DST-aware local time. This inference is documented and should be revisited if",
        "provider metadata becomes available.",
        "",
        "> Data-quality issues are reported here and flagged per-trade in the trade log;",
        "> no bars were invented, interpolated, or smoothed.",
    ]
    return "\n".join(lines) + "\n"
