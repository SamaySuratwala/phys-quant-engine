# `phys-quant-engine` — Physical Commodities Quantitative Research Platform

An institutional-style, zero-compromise quantitative research, real-options valuation, and systematic risk platform built for **Physical Oil, Natural Gas, Refining, Power & Metals Desks**.

> **Public Core + Air-Gapped Institutional Adapter Split:**
> All code, tests, CI, figures, and public government/exchange feeds (`EIA NGS`, `EIA WPSR 1982–2026`, `CFTC Disaggregated COT 2006–2026`, `NOAA CPC HDD/CDD & AO/NAO/PNA/ENSO/MJO 1950–2026`, `World Bank Pink Sheet 1960–2026`, `FRED`, `Yahoo M1`) live in the `public` tier (**`357,374` PIT-stamped rows** in DuckDB).
> Optional licensed exports (**LSEG/Datastream `M1–M36` curves, WRDS OptionMetrics, RavenPack, Compustat, TAQM, Gilje Shale, Bloomberg**) stay strictly inside `.gitignore`d folders and are blocked from public outputs by `assert_public_only()`.

## Built & Verified Modules (`Stages 0–4` Complete)
| Stage | Core Module(s) | Key Verified Result |
|---|---|---|
| **Stage 0** | `clock.py`, `ingest_public.py`, `build_lake.py`, `institutional.py` | `111/111` SHA-256 verified feeds, **`357,374` PIT rows**, holiday-shifted CFTC/EIA clocks, negative-oil guard (`2020-04-20` `-$37.63/bbl`) |
| **Stage 1** | `curves.py`, `spreads.py`, `weather.py` | Numba **Woodbury $O(2^3)$ Schwartz–Smith (2000) Kalman-MLE**, Working curve (`ρ=-0.28, p=1.2e-13`), `3:2:1`/`5:3:2` cracks, Metals HAC OLS, AO blocking (`+3.64 HDD/day`) |
| **Stage 2** | `nowcast.py`, `run_stage1b_stage2.py` | Expanding EIA Gas Storage nowcast: **`RidgeBalance RMSE = 19.23 Bcf, R² = 0.9615`** (`-56%` vs naive); **Mondrian 90% PI** fixes winter under-coverage (`88.0% → 94.4%`); WPSR pre-release `R²=0.142` vs oracle `0.419` |
| **Stage 3** | `gas_storage.py`, `refinery_crack.py` | Two-pass unbiased LSMC: **Salt Cavern `\$0.71M` (`52.9%` extrinsic)** vs **Depleted Reservoir `\$0.19M`** per Bcf; **100 kbpd Refinery `\$239.5M` PV (`\$44.5M` extrinsic, CRN `Δ=\$19.7M/bbl`, `Vega=\$2.45M`)** |
| **Stage 4** | `portfolio/engine.py`, `validation/stats.py`, `desk_dashboard.py` | Almgren–Chriss + `EFFR` + Clarabel CVaR-95 LP + 5 crisis autopsies + honest anti-overfitting gate (`PBO=13.5%`, `RC p=0.119`, `DSR(EW)=0.059`, `Crack_MeanRev SR=0.51`) |
| **Curriculum** | `docs/FIELD_MANUAL/00..04*.md`, `docs/whitepaper/` | 5 first-principles teaching chapters + worked desk interview drills + LaTeX & vector PDF whitepaper |

## Quickstart
```bash
python -m pip install -e ".[dev]"
cp .env.example .env          # add free EIA_API_KEY from https://www.eia.gov/opendata/register.php
physquant ingest-public
physquant build-lake --tier public
python scripts/run_stage1b_stage2.py
python scripts/run_stage3b_stage4.py
python scripts/build_whitepaper_pdf.py
streamlit run app/desk_dashboard.py
pytest
```

## Compute Tiers (Zero 6.36 GB Compromise)
- **`local`:** `20k × 252` LSMC, `10`-block CSCV (`252` splits), `1,000` bootstrap reps, `8` MLE restarts.
- **`colab` (`scripts/colab_setup.py`):** `150k × 365` LSMC, `16`-block CSCV (`12,870` splits), `5,000` bootstrap reps, `40` restarts.
- **`longleaf` (`sbatch scripts/run_longleaf.sbatch`):** `250k × 365` LSMC, `16`-block CSCV (`12,870` splits), `10,000` bootstrap reps, `64` restarts (`128 GB` RAM).
