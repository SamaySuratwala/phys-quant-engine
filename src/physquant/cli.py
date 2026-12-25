"""CLI entry point for phys-quant-engine."""

from __future__ import annotations

import argparse
import json
import sys

from physquant.adapters.institutional import export_summary_table
from physquant.config import Paths, get_compute_profile
from physquant.data.ingest_public import ingest_all_public


def _cmd_info(args: argparse.Namespace) -> int:
    profile = get_compute_profile(args.tier)
    payload = {
        "compute_profile": profile.__dict__,
        "paths": {k: str(v) for k, v in Paths().__dict__.items()},
        "institutional_adapters": export_summary_table(),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_ingest_public(args: argparse.Namespace) -> int:
    manifest = ingest_all_public(force=args.force, start_year_noaa=args.noaa_start_year)
    print(json.dumps(manifest["summary"], indent=2))
    if manifest["summary"]["failed"] > 0:
        print("FAILED KEYS:", manifest["summary"]["failed_keys"], file=sys.stderr)
        return 1
    return 0


def _cmd_build_lake(args: argparse.Namespace) -> int:
    from physquant.data.build_lake import build_duckdb_lake

    report = build_duckdb_lake(tier=args.tier)
    print(json.dumps(report, indent=2))
    return 0


def _cmd_institutional_status(_: argparse.Namespace) -> int:
    print(json.dumps(export_summary_table(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="physquant",
        description="Physical Commodities Quantitative Research, Real-Options & Risk Platform",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show compute profile, paths, and adapter readiness")
    p_info.add_argument("--tier", choices=["local", "colab", "longleaf"], default=None)
    p_info.set_defaults(func=_cmd_info)

    p_ing = sub.add_parser("ingest-public", help="Download SHA-256 verified public primary feeds")
    p_ing.add_argument("--force", action="store_true", help="Re-download cached files")
    p_ing.add_argument("--noaa-start-year", type=int, default=2000)
    p_ing.set_defaults(func=_cmd_ingest_public)

    p_lake = sub.add_parser("build-lake", help="Parse raw archives into PIT-stamped DuckDB lake")
    p_lake.add_argument("--tier", choices=["public", "institutional"], default="public")
    p_lake.set_defaults(func=_cmd_build_lake)

    p_inst = sub.add_parser(
        "institutional-status", help="Inspect optional local .gitignore'd institutional drop folders"
    )
    p_inst.set_defaults(func=_cmd_institutional_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
