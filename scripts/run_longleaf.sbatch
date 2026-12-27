#!/usr/bin/env bash
#SBATCH --job-name=physquant-full
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

# ==============================================================================
# UNC Longleaf HPC Runner (#526858) - Full Physical Commodities Quant Sweep
# Executes:
#   - Stages 0-4: 250,000-path x 365-step two-pass LSMC gas storage + refinery swing,
#     16-block CSCV / PBO (12,870 splits), 10,000-rep White's Reality Check
#   - Gen 2-4.3: Kuramoto coupling, 500 MW CCGT Clean Spark, USGC LNG arb,
#     5-Crude Refinery LP, 3-ISO BESS DA+RT+AS Co-Opt, 10Y GIE EU Gas/LNG,
#     CBOT Board Crush, USDA FAS/NASS, NOAA 5-Hub HDD/CDD, UN Comtrade Bilateral
#   - Auto-triggers ENTSO-E EU Power Desk when ENTSOE_API_KEY is configured
#   - Auto-triggers 64-restart Schwartz-Smith Kalman-MLE + Roll-Adj Curve Backtest
#     when UNC LSEG/Datastream M1-M36 curves land in data/raw/institutional/lseg/
#   - Auto-triggers ECMWF ERA5 weather check/download via ecmwf-datastores-client
# NEVER commit licensed exports or .env to Git!
# ==============================================================================
set -euo pipefail

module purge
module load python/3.12 || true

REPO_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${REPO_DIR}"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[ml,weather,dev]"

export PHYSQUANT_COMPUTE_TIER="longleaf"
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="1"

echo "[Longleaf] Host=$(hostname) CPUs=${NUMBA_NUM_THREADS} Mem=128G Start=$(date -u)"
python -m physquant.cli ingest-public
python -m physquant.cli build-lake --tier "${PHYSQUANT_TIER_DATA:-public}"
python scripts/run_stage1b_stage2.py
python scripts/run_stage3b_stage4.py
python scripts/run_gen2_suite.py
python scripts/run_gen3_power_plant.py
python scripts/run_gen4_global_physical.py
if [ -f "scripts/run_gen4_2_live_desk.py" ]; then
  python scripts/run_gen4_2_live_desk.py
fi
python scripts/run_gen4_3_full_api_suite.py
python scripts/run_gen4_4_global_chokepoints.py

if [ -n "${ENTSOE_API_KEY:-}" ]; then
  echo "[Longleaf] ENTSOE_API_KEY detected -> running live European Power Desk (A44/A75/A69/A11)"
  python scripts/run_europe_power_desk.py --days 90
else
  echo "[Longleaf] Running ENTSO-E offline XML verification"
  python scripts/run_europe_power_desk.py --demo-offline
fi

if [ -d "data/raw/institutional/lseg" ] && [ -n "$(ls -A data/raw/institutional/lseg 2>/dev/null)" ]; then
  echo "[Longleaf] Detected LSEG/Datastream M1-M36 curves -> fitting Schwartz-Smith + Roll-Adj Curve Backtest"
  python scripts/pull_institutional_curves.py --mode fit-curves --tier longleaf
  python scripts/pull_institutional_curves.py --mode backtest-curves --tier longleaf
fi

if [ -f "${HOME}/.ecmwfdatastoresrc" ]; then
  if [ "${PULL_ERA5_FULL:-0}" = "1" ]; then
    echo "[Longleaf] PULL_ERA5_FULL=1 -> submitting async ERA5 100m wind/solar/temp retrieval"
    python scripts/pull_era5_weather_longleaf.py --hub North_Sea_Germany --year 2025 --download
  else
    python scripts/pull_era5_weather_longleaf.py --verify-only
  fi
fi

python scripts/build_whitepaper_pdf.py
python -m pytest
echo "[Longleaf] Full Stage 0-4 + Gen 2-4.3 + Turnkey HPC sweep complete at $(date -u)"
