"""Command-line interface for the ORB capacity study.

Every analysis step is a subcommand that persists its outputs, so results and
charts can be regenerated individually or all at once via ``run-all``.

Examples
--------
    python -m orb_capacity.cli generate-synthetic --seed 42
    python -m orb_capacity.cli validate-data
    python -m orb_capacity.cli run-baseline
    python -m orb_capacity.cli run-capacity
    python -m orb_capacity.cli run-monte-carlo --seed 42
    python -m orb_capacity.cli generate-surfaces --seed 42
    python -m orb_capacity.cli run-decay
    python -m orb_capacity.cli generate-charts
    python -m orb_capacity.cli run-all --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from . import reporting as R
from .logging_config import configure_logging, get_logger

log = get_logger(__name__)


def _common(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--source", default="synthetic", choices=["synthetic", "real", "raw", "csv"],
                    help="Data source: 'synthetic' (tests/dev), 'real' (processed vendor "
                         "dataset), or 'raw'/'csv'. Default: synthetic.")
    sp.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="orb-capacity", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"orb-capacity {__version__}")
    p.add_argument("--log-level", default="INFO")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest-data").add_argument(
        "--name", default=None, help="Data-source name from data_sources.yaml (default: active).")

    for name in ["generate-synthetic", "validate-data", "run-baseline", "run-capacity",
                 "run-decay", "run-final", "generate-charts", "build-report", "run-all"]:
        sp = sub.add_parser(name)
        _common(sp)

    for name in ["run-monte-carlo", "generate-surfaces"]:
        sp = sub.add_parser(name)
        _common(sp)
        sp.add_argument("--final", action="store_true",
                        help="Use the final (higher) trial count from monte_carlo.yaml.")
    return p


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=R._json_default))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    cmd = args.command

    if cmd == "ingest-data":
        _print(R.ingest_data(args.name))
    elif cmd == "generate-synthetic":
        print(f"Wrote synthetic dataset: {R.generate_synthetic(args.seed)}")
    elif cmd == "validate-data":
        _print(R.validate_data(args.source, args.seed))
    elif cmd == "run-baseline":
        _print(R.run_baseline(args.source, args.seed))
    elif cmd == "run-capacity":
        _print(R.run_capacity(args.source, args.seed))
    elif cmd == "run-monte-carlo":
        _print(R.run_monte_carlo_analysis(args.source, args.seed, final=args.final))
    elif cmd == "generate-surfaces":
        _print(R.run_surfaces(args.source, args.seed, final=args.final))
    elif cmd == "run-decay":
        _print(R.run_decay(args.source, args.seed))
    elif cmd == "run-final":
        _print(R.run_final(args.source, args.seed))
    elif cmd == "generate-charts":
        written = R.generate_charts(args.source, args.seed)
        print(f"Generated {len(written)} charts.")
    elif cmd == "build-report":
        _print(R.build_report(args.source, args.seed))
    elif cmd == "run-all":
        _print(R.run_all(args.source, args.seed))
    else:  # pragma: no cover
        print(f"Unknown command: {cmd}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
