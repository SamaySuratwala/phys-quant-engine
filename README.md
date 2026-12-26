# `phys-quant-engine`: Physical Commodities Quantitative Research Platform

A quantitative research, real-options valuation, and systematic risk platform built for physical oil, natural gas, refining, power, and metals desks.

> **Public Core + Air-Gapped Institutional Adapter Split:**
> All code, tests, CI, figures, and public government/exchange feeds (`EIA NGS`, `EIA WPSR + Weekly Exports 1982-2026`, `EIA Monthly LNG Exports 2010-2026`, `EIA-930 Daily ISO Grid Generation 2019-2026`, `CFTC Disaggregated COT 2006-2026`, `NOAA CPC HDD/CDD & AO/NAO/PNA/ENSO/MJO 1950-2026`, `World Bank Pink Sheet 1960-2026`, `FRED`, `Yahoo M1`) live in the `public` tier (**452,741 PIT-stamped rows across 11 tables** in DuckDB, `122/122` SHA-256 verified).
> Optional licensed exports (LSEG/Datastream `M1-M36` curves, WRDS OptionMetrics `2.53M` rows, TAQM `2025-2026` `201` EIA `10:30 ET` events `470k` rows, Compustat Quarterly `181.6k` and Business Segments `51.5k`, Gilje Shale `20.6k`) stay strictly inside `.gitignore`d folders and are blocked from public outputs by `assert_public_only()`.

## Built and Verified Modules (`Gen 3`, Stages `0-5`)

| Stage | Core Module(s) | Key Verified Result |
|---|---|---|
| **Stage 0** | `clock.py`, `ingest_public.py`, `build_lake.py`, `institutional.py` | `122/122` SHA-256 verified feeds, **452,741 PIT rows (11 tables)**, holiday-shifted CFTC/EIA clocks, negative-oil guard (`2020-04-20` `-$37.63/bbl`) |
| **Stage 1** | `curves.py`, `spreads.py`, `weather.py`, `basis_carry.py` | Numba Woodbury O(2^3) Schwartz-Smith (2000) Kalman-MLE, Working curve (`rho=-0.28, p=1.2e-13`), `3:2:1`/`5:3:2` cracks, empirical Spot-M1 physical basis, Metals HAC OLS, AO blocking (`+3.64 HDD/day`) |
| **Stage 2** | `nowcast.py`, `power_spark.py` | Gas Storage nowcast: **`RidgeBalance` `RMSE = 19.23 Bcf, R2 = 0.9615`** (`-56%` vs naive); Mondrian 90% PI (`88.0% -> 94.4%` winter); WPSR pre-release `R2=0.142` vs oracle `0.419`; US LNG `0.001 -> 17.75 Bcf/d`; EIA-930 HAC gas displacement **`-0.91` (`CISO`), `-0.85` (`ERCO`), `-0.70` (`PJM`), `-0.60` (`MISO`) GWh NG per +1 GWh Wind+Solar** |
| **Stage 3** | `gas_storage.py`, `refinery_crack.py`, `power_plant.py` | Two-pass unbiased LSMC: Salt Cavern `$0.71M` (`52.9%` extrinsic) vs Depleted Reservoir `$0.19M` per Bcf; exact zero-drift forward delta hedge cuts annual P&L std by **`87.3%`** (`CVaR95 -$1.07M -> +$462k`, `$20.2k` TC, `-$3.0k` drift leak; `77.0%` cut under Uri jumps `lambda=1/yr`); 100 kbpd Refinery `$239.5M` PV (`Delta=$19.7M/bbl`, `Vega=$2.45M`); 500 MW CCGT Clean Spark-Spread Real Option (Margrabe + Bellman switching): **`$55.76M` PV** at `$0/tCO2` dropping to **`$5.16M`** (`25.7%` CF) at `$75/tCO2`, `Delta_Power=$2.85M`, `Delta_Gas=-$19.77M`, `Corr Vega=-$41.5k` per `+0.10 rho` |
| **Stage 4** | `phase_coupling.py`, `portfolio/engine.py`, `validation/stats.py` | Cross-commodity Kuramoto coupling (`Mean R=0.613` vs FFT surrogate null `0.339 +/- 0.015`, `z=+17.7 sigma, p=0.0083`); `EW` vs `InvVol` vs `HRP` vs `Min/Mean-CVaR95` vs causal `KuramotoGate` (`HRP SR +0.012 -> +0.041`, `MDD -15.1% -> -13.5%`); Almgren-Chriss + `EFFR` + anti-overfitting suite (CSCV `PBO=13.5%`, White RC `p=0.119`, Hansen SPA, Diebold-Mariano HAC, `DSR(EW)=0.059`) |
| **Stage 5** *(local-only WRDS)* | `institutional/wrds_analytics.py` *(gitignored)* | **3.26M WRDS rows (94 MB, zero Git leaks):** `TAQM 2025-26` (`201` events): Thu `UNG` **`~21x` burst** (`9.7x` 15s) / Wed `USO` **`~8x` burst** (`4.4x` 15s) vs `GLD` placebo `1.0x`; `OptionMetrics` (`2.51M`): `UNG` call skew `-5.64 pts` (`-7.52` winter) vs `USO` `+2.94` / `XOP` `+4.18`, `USO` VRP -> 21d `CL=F` `t=-4.14 (R2=0.222)`; `Compustat` (`180k` + `51.5k` segments): Energy `CAPEX/OIBDP` `0.36x` Q3-26, exposed Q1-2020 denominator artifact (`ex-2020 t=-0.08`), Refining `4.9%` margin vs E&P `53.3%` |
| **Curriculum** | `docs/FIELD_MANUAL/00..05*.md`, `docs/whitepaper/` | 6 first-principles desk chapters, worked drills, and 6-page vector PDF whitepaper |

## Quickstart
```bash
python -m pip install -e ".[dev]"
cp .env.example .env          # add free EIA_API_KEY from https://www.eia.gov/opendata/register.php
physquant ingest-public
physquant build-lake --tier public
python scripts/run_stage1b_stage2.py
python scripts/run_stage3b_stage4.py
python scripts/run_gen2_suite.py
python scripts/run_gen3_power_plant.py
python scripts/build_whitepaper_pdf.py
streamlit run app/desk_dashboard.py
pytest
```

## Compute Tiers and Known Limitations
- **Yahoo `M1` Roll-Jump Caveat:** Public backtests use Yahoo front-month continuation series; drop-in LSEG/Datastream `M1-M36` adapters are wired for full multi-tenor curve estimation and roll-adjusted total returns.
- **Compute Tiers:** `local` (`20k x 252` LSMC, `10`-block CSCV), `colab` (`scripts/colab_setup.py`), and `longleaf` (`sbatch scripts/run_longleaf.sbatch`, `128 GB` RAM, UNC Ticket `#526858` pending provisioning).

## License
MIT License. See [LICENSE](LICENSE). All licensed institutional data are strictly excluded from version control.
