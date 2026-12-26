"""Institutional data adapters (strictly local / .gitignore'd; ZERO redistribution).

Supports drop-in Parquet or CSV exports pulled by Samay via UNC Chapel Hill access:
  1. ``bloomberg_curves``   — Historical forward curves M1..M36 & physical basis differentials
                              from UNC PNC Capital Markets Lab / campus Bloomberg Terminal.
  2. ``wrds_datastream``    — LSEG Datastream global commodities & futures series via WRDS.
  3. ``wrds_ravenpack``     — RavenPack commodity/energy news-sentiment events via WRDS.
  4. ``wrds_optionmetrics`` — OptionMetrics ETF implied-vol surfaces (USO, UNG, XLE, GLD, COPX).
  5. ``wrds_compustat``     — Compustat energy/metals producer fundamentals (CAPEX, inventories).

Every loaded row is tagged ``data_tier = 'institutional'`` and ``redistributable = False``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from physquant.config import get_institutional_dir


@dataclass(frozen=True)
class InstitutionalSourceSpec:
    name: str
    subdir: str
    required_columns: tuple[str, ...]
    expected_filename_hint: str
    description: str


INSTITUTIONAL_SPECS: dict[str, InstitutionalSourceSpec] = {
    "lseg_curves": InstitutionalSourceSpec(
        name="lseg_curves",
        subdir="lseg",
        required_columns=("trade_date", "commodity", "tenor_rank", "settle"),
        expected_filename_hint="lseg_futures_curves_m1_m36.parquet (or .csv)",
        description=(
            "UNC LSEG Workspace / Datastream full NYMEX/ICE/COMEX/LME M1..M36 forward "
            "curves (CL, BZ, RB, HO, NG, TTF, JKM, HG, GC, ZC, ZS, ZW) + physical basis."
        ),
    ),
    "bloomberg_curves": InstitutionalSourceSpec(
        name="bloomberg_curves",
        subdir="bloomberg",
        required_columns=("trade_date", "commodity", "contract_month", "tenor_rank", "settle"),
        expected_filename_hint="bbg_futures_curves.parquet (or .csv)",
        description=(
            "Full NYMEX/ICE/COMEX/LME historical forward curves M1..M36 "
            "(CL, CO/BZ, NG, RB, HO, HG, ALI, TTF, JKM) + physical basis spreads "
            "(WTI Midland/MEH, WCS, Waha, Algonquin)."
        ),
    ),
    "wrds_datastream": InstitutionalSourceSpec(
        name="wrds_datastream",
        subdir="datastream",
        required_columns=("trade_date", "ds_code", "commodity", "settle"),
        expected_filename_hint="wrds_datastream_commodities.parquet (or .csv)",
        description="WRDS / LSEG Datastream global commodity spot & continuous futures histories.",
    ),
    "wrds_ravenpack": InstitutionalSourceSpec(
        name="wrds_ravenpack",
        subdir="ravenpack",
        required_columns=("timestamp_utc", "entity_name", "commodity_tag", "event_sentiment_score"),
        expected_filename_hint="wrds_ravenpack_commodities.parquet (or .csv)",
        description="WRDS RavenPack news-shock & supply-outage sentiment with exact UTC stamps.",
    ),
    "wrds_optionmetrics": InstitutionalSourceSpec(
        name="wrds_optionmetrics",
        subdir="optionmetrics",
        required_columns=("trade_date", "ticker", "days", "delta", "impl_volatility"),
        expected_filename_hint="wrds_optionmetrics_cmdty_etf.parquet (or .csv)",
        description="WRDS OptionMetrics standardized vol surfaces for USO, UNG, XLE, GLD, SLV, COPX.",
    ),
    "wrds_compustat": InstitutionalSourceSpec(
        name="wrds_compustat",
        subdir="compustat",
        required_columns=("datadate", "rdq", "gvkey", "tic", "invtq", "capxy"),
        expected_filename_hint="wrds_compustat_producers.parquet (or .csv)",
        description="WRDS Compustat quarterly E&P/refiner/miner inventories & CAPEX with PIT rdq.",
    ),
}


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported institutional file format: {path.suffix}")


def validate_columns(df: pd.DataFrame, spec: InstitutionalSourceSpec) -> None:
    cols_lower = {c.strip().lower(): c for c in df.columns}
    missing = [req for req in spec.required_columns if req.lower() not in cols_lower]
    if missing:
        raise ValueError(
            f"[{spec.name}] Missing required columns {missing}. "
            f"Found columns: {list(df.columns)}"
        )


def discover_institutional_files(base_dir: Path | None = None) -> dict[str, list[Path]]:
    """Inspect local .gitignore'd institutional drop folders without modifying anything."""
    root = base_dir or get_institutional_dir()
    found: dict[str, list[Path]] = {}
    for key, spec in INSTITUTIONAL_SPECS.items():
        subdir = root / spec.subdir
        if not subdir.exists():
            found[key] = []
            continue
        files = sorted(
            p for p in subdir.iterdir() if p.is_file() and p.suffix.lower() in {".csv", ".parquet"}
        )
        found[key] = files
    return found


def load_institutional_source(name: str, base_dir: Path | None = None) -> pd.DataFrame | None:
    """Load, schema-validate, and license-tag an optional institutional export.

    Returns ``None`` cleanly when no local export is present so the platform runs seamlessly
    in pure public open-data mode.
    """
    if name not in INSTITUTIONAL_SPECS:
        raise KeyError(f"Unknown institutional source '{name}'. Options: {list(INSTITUTIONAL_SPECS)}")
    spec = INSTITUTIONAL_SPECS[name]
    files = discover_institutional_files(base_dir)[name]
    if not files:
        return None
    frames: list[pd.DataFrame] = []
    for path in files:
        df = _read_table(path)
        validate_columns(df, spec)
        df = df.copy()
        df.columns = [c.strip().lower() for c in df.columns]
        df["source_file"] = path.name
        df["data_tier"] = "institutional"
        df["redistributable"] = False
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def assert_public_only(df: pd.DataFrame, context: str = "export") -> None:
    """Hard firewall: refuse to serialize or publish any institutional row into public output."""
    if "data_tier" in df.columns and (df["data_tier"] == "institutional").any():
        raise PermissionError(
            f"LICENSE FIREWALL BLOCKED {context}: DataFrame contains institutional rows!"
        )
    if "redistributable" in df.columns and (~df["redistributable"].astype(bool)).any():
        raise PermissionError(
            f"LICENSE FIREWALL BLOCKED {context}: DataFrame contains non-redistributable rows!"
        )


def export_summary_table(base_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return human-readable readiness status across all institutional adapters."""
    found = discover_institutional_files(base_dir)
    rows: list[dict[str, Any]] = []
    for key, spec in INSTITUTIONAL_SPECS.items():
        rows.append(
            {
                "adapter": key,
                "folder": str((base_dir or get_institutional_dir()) / spec.subdir),
                "files_found": len(found[key]),
                "required_columns": list(spec.required_columns),
                "expected_hint": spec.expected_filename_hint,
                "description": spec.description,
            }
        )
    return rows
