"""Turnkey Longleaf / Local ECMWF ERA5 Weather Batch Submitter using ecmwf-datastores-client.

Usage:
  python scripts/pull_era5_weather_longleaf.py --verify-only
  python scripts/pull_era5_weather_longleaf.py --hub North_Sea_Germany --year 2025 --async-submit
  python scripts/pull_era5_weather_longleaf.py --hub North_Sea_Germany --year 2025 --download
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from physquant.config import Paths  # noqa: E402
from physquant.data.era5_weather import (  # noqa: E402
    ERA5_HUB_BOXES,
    ERA5JobSpec,
    submit_async_era5_job,
    verify_ecmwf_connection_and_metadata,
)
from physquant.data.live_physical_feeds import load_dotenv_if_present  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="ECMWF ERA5 advanced async weather puller (ecmwf-datastores-client).")
    parser.add_argument("--verify-only", action="store_true", help="Verify auth & ERA5 metadata without submitting a job.")
    parser.add_argument("--hub", default="North_Sea_Germany", choices=sorted(ERA5_HUB_BOXES.keys()))
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--months", default="01,02,03,04,05,06,07,08,09,10,11,12")
    parser.add_argument("--download", action="store_true", help="Wait for remote job completion and download NetCDF.")
    args = parser.parse_args()

    load_dotenv_if_present(REPO_ROOT / ".env")
    p = Paths()
    p.ensure()

    meta = verify_ecmwf_connection_and_metadata()
    print(json.dumps(meta, indent=2))
    if args.verify_only:
        return

    months = tuple(m.strip().zfill(2) for m in args.months.split(",") if m.strip())
    spec = ERA5JobSpec(hub=args.hub, year=args.year, months=months)
    target = (p.raw_public / "era5" / f"era5_{args.hub.lower()}_{args.year}.nc") if args.download else None
    res = submit_async_era5_job(spec, wait_and_download=target)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
