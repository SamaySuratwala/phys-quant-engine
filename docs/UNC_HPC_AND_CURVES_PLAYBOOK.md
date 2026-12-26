# UNC Longleaf, LSEG Workspace & Datastream Turnkey Execution Playbook

This playbook documents the exact single-command execution workflow once UNC Chapel Hill grants access to:
1. **UNC Longleaf HPC** (Ticket `#526858`, 128 GB RAM compute nodes)
2. **UNC LSEG Workspace / Refinitiv Data Library (`lseg-data`)**
3. **UNC Datastream Web Service (`DatastreamPy`)**

> **Strict License Firewall:** Never commit raw LSEG, Datastream, WRDS, or Bloomberg exports to Git. All local institutional files live strictly under `.gitignore`'d `data/raw/institutional/` and are blocked from public outputs by `assert_public_only()`.

---

## 1. Free Public European Energy & US EIA API Keys (Optional 3-Minute Setup)

Add these keys to local `.env` (never committed):

```env
# US EIA Open Data API v2 (free, instant email key): https://www.eia.gov/opendata/register.php
EIA_API_KEY=...

# GIE AGSI+ European Gas Storage API (free account): https://agsi.gie.eu/account
GIE_API_KEY=...

# ENTSO-E European Power Transparency API (free account): https://transparency.entsoe.eu/
ENTSOE_API_KEY=...
```

Test live European connectors immediately once keys are set:

```python
from physquant.data.europe_energy import fetch_gie_agsi_storage, fetch_entsoe_day_ahead_prices

eu_storage = fetch_gie_agsi_storage(country="EU", start_date="2020-01-01")
de_power = fetch_entsoe_day_ahead_prices(zone="DE_LU", start_yyyymmdd="20260101", end_yyyymmdd="20260115")
```

---

## 2. UNC LSEG Workspace: Pull Full `M1-M36` Futures Curves (`CL, BZ, RB, HO, NG, TTF, JKM, HG, GC, ZC, ZS, ZW`)

Once UNC grants your LSEG Workspace desktop or API session:

```powershell
# 1. Install official LSEG Data Library inside the repo venv
.\.venv\Scripts\pip.exe install lseg-data

# 2. Pull all 12 core physical commodity forward curves (M1..M36) into .gitignore'd data/raw/institutional/lseg/
.\.venv\Scripts\python.exe scripts\pull_institutional_curves.py --mode lseg --start 2005-01-01

# 3. Verify institutional adapter discovery & run multi-start Schwartz-Smith (2000) Kalman-MLE
.\.venv\Scripts\python.exe -m physquant.cli institutional-status
.\.venv\Scripts\python.exe scripts\pull_institutional_curves.py --mode fit-curves --tier local
```

If using Excel/Workspace CSV export manually instead of Python API:

```powershell
.\.venv\Scripts\python.exe scripts\pull_institutional_curves.py --mode convert-csv --input path\to\wti_m1_m36.csv --commodity CL
```

---

## 3. UNC Datastream Web Service (`DatastreamPy`)

Add credentials to local `.env` (gitignored):

```env
DATASTREAM_USERNAME=your_unc_ds_user
DATASTREAM_PASSWORD=your_unc_ds_password
```

Then run:

```powershell
.\.venv\Scripts\pip.exe install DatastreamPy
.\.venv\Scripts\python.exe scripts\pull_institutional_curves.py --mode datastream --start 2005-01-01
.\.venv\Scripts\python.exe scripts\pull_institutional_curves.py --mode fit-curves --tier local
```

---

## 4. UNC Longleaf HPC (`#526858`, 128 GB RAM, 16 CPUs) Full Sweep

Once Longleaf access is active (`ssh <onyen>@longleaf.unc.edu`):

```bash
# 1. From your Windows laptop, sync the repo (and optionally your private data/raw/institutional/lseg/ curves) to /work:
scp -r C:\quant\phys-quant-engine <onyen>@longleaf.unc.edu:/work/users/<o>/<n>/<onyen>/phys-quant-engine

# 2. SSH into Longleaf and submit the turnkey 16-CPU / 128 GB Slurm job:
ssh <onyen>@longleaf.unc.edu
cd /work/users/<o>/<n>/<onyen>/phys-quant-engine
sbatch scripts/run_longleaf.sbatch

# 3. Monitor job progress:
squeue -u $USER
tail -f slurm-*.out
```

What `scripts/run_longleaf.sbatch` executes automatically in one unattended job:
- `250,000`-path x `365`-step two-pass unbiased LSMC gas storage + refinery crack swing
- `16`-block CSCV / PBO (`C(16,8) = 12,870` splits) + `10,000`-rep stationary bootstrap White's Reality Check
- Full Gen 2 (Kuramoto, Power-Gas, Dynamic Delta Hedging), Gen 3 (CCGT Clean Spark), and Gen 4 (Global LNG Arb, 5-Crude Refinery LP, BESS Arbitrage)
- Automatic **64-restart Schwartz-Smith (2000) Kalman-MLE** across every commodity in `data/raw/institutional/lseg/` (writes ONLY aggregate parameters/RMSE to `outputs/reports/institutional_curves_calibration.json`, zero raw vendor rows!)
- Rebuilds the full Executive Whitepaper PDF (`outputs/reports/PhysQuant_Executive_Whitepaper.pdf`) and verifies `pytest`.
