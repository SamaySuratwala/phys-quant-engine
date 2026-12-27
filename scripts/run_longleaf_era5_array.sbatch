#!/usr/bin/env bash
#SBATCH --job-name=physquant-era5-array
#SBATCH --partition=general
#SBATCH --array=0-4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-era5-%A_%a.out
#SBATCH --error=slurm-era5-%A_%a.err

# Parallel 5-Hub ECMWF ERA5 NetCDF Download & Ingestion Slurm Array (UNC Longleaf #526858)
set -euo pipefail

HUBS=("North_Sea_Germany" "ERCOT_West_Houston" "PJM_MidAtlantic" "CAISO_Solar_Belt" "US_Midwest_Gas_Ag")
HUB="${HUBS[$SLURM_ARRAY_TASK_ID]}"
YEAR="${ERA5_YEAR:-2025}"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source .venv/bin/activate
export OPENBLAS_NUM_THREADS="1"

echo "[Longleaf Array ${SLURM_ARRAY_TASK_ID}] Hub=${HUB} Year=${YEAR} Start=$(date -u)"
python scripts/pull_era5_weather_longleaf.py --hub "${HUB}" --year "${YEAR}" --download
python -c "from pathlib import Path; from physquant.data.era5_weather import read_era5_netcdf_to_hub_df; df, s = read_era5_netcdf_to_hub_df(Path('data/raw/public/era5/era5_${HUB,,}_${YEAR}.nc')); print(s)"
echo "[Longleaf Array ${SLURM_ARRAY_TASK_ID}] Completed ${HUB} at $(date -u)"
