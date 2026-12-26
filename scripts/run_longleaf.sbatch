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
# UNC Longleaf HPC Runner — Full Physical Commodities Quant Sweep (Zero Compromise)
# Runs:
#   - 250,000-path x 365-step two-pass LSMC gas storage + refinery crack swing
#   - 16-block CSCV / PBO (C(16,8) = 12,870 splits)
#   - 10,000 stationary-bootstrap White's Reality Check reps
#   - 64-restart Schwartz-Smith Kalman-MLE (once LSEG/Datastream curves arrive!)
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
pip install -e ".[ml,dev]"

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
if [ -d "data/raw/institutional/lseg" ] && [ -n "$(ls -A data/raw/institutional/lseg 2>/dev/null)" ]; then
  echo "[Longleaf] Detected LSEG/Datastream M1-M36 curves -> fitting 64-restart Schwartz-Smith Kalman-MLE"
  python scripts/pull_institutional_curves.py --mode fit-curves --tier longleaf
fi
python scripts/build_whitepaper_pdf.py
python -m pytest
echo "[Longleaf] Full Stage 0-4 + Gen 2-4 sweep complete at $(date -u)"
