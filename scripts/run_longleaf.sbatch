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
# UNC Longleaf HPC Runner — Physical Commodities Quant Platform (Zero Compromise)
# Adjust --partition=gpu / --gres=gpu:1 if running optional JAX/Torch sweeps.
# Load institutional WRDS/Bloomberg exports into data/raw/institutional/ locally
# (NEVER commit licensed exports to Git!).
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
python -m pytest
echo "[Longleaf] Stage 0 complete at $(date -u)"
