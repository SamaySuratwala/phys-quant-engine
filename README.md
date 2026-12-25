# README — Physical Commodities Quant Platform (`phys-quant-engine`)

An institutional-grade, zero-compromise quantitative research, real-options valuation, and systematic risk platform built for **Physical Energy, Natural Gas, Power, and Metals Desks**.

> **Design Rule — Public Core + Institutional Adapter Split:**
> All code, tests, CI, and public datasets (`EIA`, `CFTC`, `NOAA CPC`, `World Bank Pink Sheet`, `FRED`, `Yahoo continuous futures`, optional `ERCOT/PJM/CAISO` via `gridstatus`) live in the **public tier**.
> Optional exports from licensed university/desk terminals (**UNC WRDS Datastream/LSEG, RavenPack, OptionMetrics, Compustat, and Bloomberg Terminal forward curves `M1..M36`**) drop into `.gitignore`'d folders under `data/raw/institutional/` and are blocked from ever entering public exports by a runtime firewall (`assert_public_only`).

## Architecture (Beyond `CQP Innovation Moat v3`)
- **Stage 0 (Built):** Point-in-Time (`PIT`) DuckDB data lake with DST-aware, federal-holiday-shifted release clocks (`EIA NGS Thu 10:30 ET`, `EIA WPSR Wed 10:30 ET`, `CFTC Fri 15:30 ET -> next NYMEX settlement`, `NOAA`, `World Bank Pink Sheet`), SHA-256 public download manifest, and 5 validated institutional adapters.
- **Stage 1 (Next):** Futures term-structure modeling (Nelson–Siegel / PCA / **Schwartz–Smith 2-Factor & 3-Factor Seasonal Kalman-MLE**), empirical **Kaldor–Working Curve** (storage deficit vs basis/convenience yield), `3:2:1` crack, gas-diesel, Brent–WTI, Henry Hub `H/J` winter/summer widow-maker, metals carry vs real rates/USD, and nonstationary Kuramoto/phase coupling across physical curves.
- **Stage 2:** Expanding-window **EIA Storage-Surprise & Balance Nowcasting** (physical degree-day balance + LightGBM/HistGBM + **Mondrian Winter/Summer Split-Conformal 90% Prediction Intervals**) + optional RavenPack news-shock layer.
- **Stage 3:** **Real-Options Physical Asset Valuation** (Numba-accelerated **Longstaff–Schwartz LSMC** up to `250,000` paths × `365` steps on Longleaf/Colab) for:
  1. Salt-cavern vs. depleted-reservoir **natural gas storage** (ratchet injection/withdrawal limits, fuel loss %, transport, deliverability curves, dynamic delta-hedging P&L).
  2. Stylized **`3:2:1` refinery crack swing option**.
- **Stage 4:** Multi-strategy systematic commodity engine (storage deficit, weather anomalies, CFTC managed-money crowding, term-structure carry, crack mean-reversion), Almgren–Chriss impact, T-bill collateral RF, stress-correlation CVaR QP, **`C(16,8)=12,870` CSCV/PBO, DSR, Romano–Wolf, White's Reality Check**, 5 historical crisis autopsies (`2008`, `2014–16`, `2020 -$37.63 WTI`, `2021–22 Gas`, `2022–26`), Streamlit forensic desk app, and LaTeX whitepaper.
- **Curriculum (`docs/FIELD_MANUAL/`):** First-principles derivations, failure post-mortems, and desk-interview drills written alongside every stage.

## Compute Tiers (Zero 6.36 GB Compromise)
| Tier | Command / Env | LSMC Paths × Steps | Bootstrap Reps | CSCV Blocks | MLE Restarts |
|---|---|---:|---:|---:|---:|
| `local` | default | `20,000 × 252` | `1,000` | `10` | `8` |
| `colab` | `scripts/colab_setup.py` | `150,000 × 365` | `5,000` | `16` | `40` |
| `longleaf` | `sbatch scripts/run_longleaf.sbatch` | `250,000 × 365` | `10,000` | `16` | `64` |

## Quickstart
```bash
python -m pip install -e ".[dev]"
cp .env.example .env   # add free EIA_API_KEY from https://www.eia.gov/opendata/register.php
physquant info
physquant ingest-public
physquant build-lake --tier public
pytest
```
