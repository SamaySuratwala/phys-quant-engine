"""Central configuration, compute tiers, and directory topology (SSOT)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

ComputeTier = Literal["local", "longleaf", "colab"]
DataTier = Literal["public", "institutional"]

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env", override=False)


@dataclass(frozen=True)
class ComputeProfile:
    """Zero-compromise compute budgets scaled dynamically by execution tier."""

    tier: ComputeTier
    lsmc_paths: int
    lsmc_steps: int
    bootstrap_reps: int
    cscv_blocks: int
    mle_restarts: int
    use_numba_parallel: bool


COMPUTE_PROFILES: dict[ComputeTier, ComputeProfile] = {
    "local": ComputeProfile(
        tier="local",
        lsmc_paths=20_000,
        lsmc_steps=252,
        bootstrap_reps=1_000,
        cscv_blocks=10,
        mle_restarts=8,
        use_numba_parallel=False,
    ),
    "colab": ComputeProfile(
        tier="colab",
        lsmc_paths=150_000,
        lsmc_steps=365,
        bootstrap_reps=5_000,
        cscv_blocks=16,
        mle_restarts=40,
        use_numba_parallel=True,
    ),
    "longleaf": ComputeProfile(
        tier="longleaf",
        lsmc_paths=250_000,
        lsmc_steps=365,
        bootstrap_reps=10_000,
        cscv_blocks=16,
        mle_restarts=64,
        use_numba_parallel=True,
    ),
}


@dataclass(frozen=True)
class Paths:
    root: Path = REPO_ROOT
    raw_public: Path = REPO_ROOT / "data" / "raw" / "public"
    raw_institutional: Path = REPO_ROOT / "data" / "raw" / "institutional"
    manifests: Path = REPO_ROOT / "data" / "manifests"
    lake: Path = REPO_ROOT / "data" / "lake"
    lake_db: Path = REPO_ROOT / "data" / "lake" / "physquant.duckdb"
    lake_db_institutional: Path = REPO_ROOT / "data" / "lake" / "physquant_institutional.duckdb"
    outputs: Path = REPO_ROOT / "outputs"
    figures: Path = REPO_ROOT / "outputs" / "figures"
    reports: Path = REPO_ROOT / "outputs" / "reports"

    def ensure(self) -> None:
        for p in (
            self.raw_public,
            self.raw_institutional,
            self.manifests,
            self.lake,
            self.outputs,
            self.figures,
            self.reports,
        ):
            p.mkdir(parents=True, exist_ok=True)


def get_compute_profile(tier: ComputeTier | None = None) -> ComputeProfile:
    selected = (tier or os.getenv("PHYSQUANT_COMPUTE_TIER", "local")).strip().lower()
    if selected not in COMPUTE_PROFILES:
        raise ValueError(f"Unknown compute tier '{selected}'. Choose from {list(COMPUTE_PROFILES)}")
    return COMPUTE_PROFILES[selected]  # type: ignore[index]


def get_institutional_dir() -> Path:
    override = os.getenv("INSTITUTIONAL_DATA_DIR", "").strip()
    if override:
        p = Path(override)
        return p if p.is_absolute() else (REPO_ROOT / p)
    return Paths().raw_institutional


def get_eia_api_key() -> str | None:
    key = os.getenv("EIA_API_KEY", "").strip()
    return key or None
