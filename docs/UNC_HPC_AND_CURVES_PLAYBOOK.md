# UNC Longleaf, LSEG Workspace & Datastream Turnkey Execution Playbook

This playbook documents the exact single-command execution workflow once UNC Chapel Hill grants access to:
1. **UNC Longleaf HPC** (Ticket `#526858`, 128 GB RAM compute nodes)
2. **UNC LSEG Workspace / Refinitiv Data Library (`lseg-data`)**
3. **UNC Datastream Web Service (`DatastreamPy`)**

> **Strict License Firewall:** Never commit raw LSEG, Datastream, WRDS, or Bloomberg exports to Git. All local institutional files live strictly under `.gitignore`'d `data/raw/institutional/` and are blocked from public outputs by `assert_public_only()`.

---

## 1. API Key Placement & Strict Commercial vs. Academic Firewall

Place optional API keys in a local gitignored `.env` (or an out-of-tree secrets file loaded via environment variables — never commit keys!). See `.env.example` for all 35 source slots split cleanly into:
- **Zone A (Commercial-Safe / Attribution):** `EIA_API_KEY`, `FRED_API_KEY`, `GIE_API_KEY`, `ENTSOE_API_KEY`, `RTE_CLIENT_ID_ALL`/`SECRET_ALL`, `FINGRID_API_KEY`, `ESIOS_API_TOKEN`, `ERCOT_*`, `MISO_*`, `ISONE_*`, `GRIDSTATUS_API_KEY`, `NOAA_CDO_TOKEN`, `USDA_NASS_API_KEY`, `API_DATA_GOV_KEY`, `NASA_FIRMS_MAP_KEY`, `COMTRADE_API_KEY`, `BARENTSWATCH_*`, `ALPHA_VANTAGE_API_KEY`, `TERNA_*` (hold), `TELEGRAM_*`, `RESEND_API_KEY`.
- **Zone B (Strictly Academic / Internal-Use ONLY inside `phys-quant-engine`):** `PJM_SUBSCRIPTION_KEY`, `CDS_API_KEY` (`~/.cdsapirc` / `~/.ecmwfdatastoresrc`), `OPENELECTRICITY_API_KEY`, `WATTTIME_*`, `ELECTRICITY_MAPS_API_KEY`, `OPENWATERS_API_KEY`.

Test live European connectors immediately once keys are configured:

```python
from physquant.data.europe_energy import fetch_gie_agsi_storage, fetch_entsoe_day_ahead_prices

eu_storage = fetch_gie_agsi_storage(country="EU", start_date="2020-01-01")
de_power = fetch_entsoe_day_ahead_prices(zone="DE_LU", start_yyyymmdd="20260101", end_yyyymmdd="20260115")
```

---

## 2. UNC LSEG Workspace: Pull Full `M1-M36` Futures Curves (`CL, BZ, RB, HO, NG, TTF, JKM, HG, GC, ZC, ZS, ZW`)

Once UNC grants your LSEG Workspace desktop or API session (replace `$PY` with your virtualenv `python.exe`, e.g. `$env:USERPROFILE\.motomachi-runtime\venvs\phys-quant-engine\Scripts\python.exe`):

```powershell
# 1. Install official LSEG Data Library inside the active virtualenv
& $PY -m pip install lseg-data

# 2. Pull all 12 core physical commodity forward curves (M1..M36) into .gitignore'd data/raw/institutional/lseg/
& $PY -B scripts\pull_institutional_curves.py --mode lseg --start 2005-01-01

# 3. Verify institutional adapter discovery & run multi-start Schwartz-Smith (2000) Kalman-MLE
& $PY -B -m physquant.cli institutional-status
& $PY -B scripts\pull_institutional_curves.py --mode fit-curves --tier local
```

If using Excel/Workspace CSV export manually instead of Python API:

```powershell
& $PY -B scripts\pull_institutional_curves.py --mode convert-csv --input path\to\wti_m1_m36.csv --commodity CL
```

---

## 3. UNC Datastream Web Service (`DatastreamPy`)

Export credentials in your environment or gitignored local `.env`:

```env
DATASTREAM_USERNAME=your_unc_ds_user
DATASTREAM_PASSWORD=your_unc_ds_password
```

Then run:

```powershell
& $PY -m pip install DatastreamPy
& $PY -B scripts\pull_institutional_curves.py --mode datastream --start 2005-01-01
& $PY -B scripts\pull_institutional_curves.py --mode fit-curves --tier local
```

---

## 4. UNC Longleaf HPC (`#526858`, 128 GB RAM, 16 CPUs) Full Sweep

Once Longleaf access is active (`ssh <onyen>@longleaf.unc.edu`):

```bash
# 1. From your local workstation, sync the repo (and optionally your private data/raw/institutional/lseg/ curves) to /work:
scp -r ./phys-quant-engine <onyen>@longleaf.unc.edu:/work/users/<o>/<n>/<onyen>/phys-quant-engine

# 2. SSH into Longleaf and submit the turnkey 16-CPU / 128 GB Slurm job:
ssh <onyen>@longleaf.unc.edu
cd /work/users/<o>/<n>/<onyen>/phys-quant-engine
sbatch scripts/run_longleaf.sbatch

# 3. Optional: submit parallel 5-hub ECMWF ERA5 NetCDF array job:
sbatch scripts/run_longleaf_era5_array.sbatch

# 4. Monitor job progress:
squeue -u $USER
tail -f slurm-*.out
```

What `scripts/run_longleaf.sbatch` executes automatically in one unattended job:
- `250,000`-path x `365`-step two-pass unbiased LSMC gas storage + refinery crack swing
- `16`-block CSCV / PBO (`C(16,8) = 12,870` splits) + `10,000`-rep stationary bootstrap White's Reality Check
- Full Gen 2–5.2 suite (`run_gen2_suite.py`, `run_gen3_power_plant.py`, `run_gen4_global_physical.py`, `run_gen4_2_live_models.py`, `run_gen4_3_full_api_suite.py`, `run_gen4_4_global_chokepoints.py`, `run_gen5_0_full_api_squeeze.py`, `run_gen5_1_deep_squeeze.py`, `run_gen5_2_cross_project_fusion.py`)
- Automatic **64-restart Schwartz-Smith (2000) Kalman-MLE** across every commodity in `data/raw/institutional/lseg/` (writes ONLY aggregate parameters/RMSE to `outputs/reports/institutional_curves_calibration.json`, zero raw vendor rows!)
- Rebuilds the 15-page Executive Whitepaper PDF (`outputs/reports/PhysQuant_Executive_Whitepaper.pdf`) and verifies `pytest`.
