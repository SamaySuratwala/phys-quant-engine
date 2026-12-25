# `phys-quant-engine` — Physical Commodities Quantitative Research Platform

> *"one indivisible architecture competitors cannot copy, with zero hidden defects, improving cleanly generation by generation"*

An institutional-style, zero-compromise quantitative research, real-options valuation, and systematic risk platform built for **Physical Oil, Natural Gas, Refining, Power & Metals Desks**.

> **Public Core + Air-Gapped Institutional Adapter Split:**
> All code, tests, CI, figures, and public government/exchange feeds (`EIA NGS`, `EIA WPSR + Weekly Exports 1982–2026`, `EIA Monthly LNG Exports 2010–2026`, `EIA-930 Daily ISO Grid Generation 2019–2026`, `CFTC Disaggregated COT 2006–2026`, `NOAA CPC HDD/CDD & AO/NAO/PNA/ENSO/MJO 1950–2026`, `World Bank Pink Sheet 1960–2026`, `FRED`, `Yahoo M1`) live in the `public` tier (**`452,741` PIT-stamped rows across `11` tables** in DuckDB, `122/122` SHA-256 verified).
> Optional licensed exports (**LSEG/Datastream `M1–M36` curves, WRDS OptionMetrics `2.53M` rows, TAQM `2025–2026` `201` EIA `10:30 ET` events `470k` rows, Compustat Quarterly `181.6k` & Business Segments `51.5k`, Gilje Shale `20.6k`**) stay strictly inside `.gitignore`d folders and are blocked from public outputs by `assert_public_only()`.

## Built & Verified Modules (`Gen 2` Complete — Stages `0–5`)
| Stage | Core Module(s) | Key Verified Result |
|---|---|---|
| **Stage 0** | `clock.py`, `ingest_public.py`, `build_lake.py`, `institutional.py` | `122/122` SHA-256 verified feeds, **`452,741` PIT rows (`11` tables)**, holiday-shifted CFTC/EIA clocks, negative-oil guard (`2020-04-20` `-$37.63/bbl`) |
| **Stage 1** | `curves.py`, `spreads.py`, `weather.py`, `basis_carry.py` | Numba **Woodbury $O(2^3)$ Schwartz–Smith (2000) Kalman-MLE**, Working curve (`ρ=-0.28, p=1.2e-13`), `3:2:1`/`5:3:2` cracks, empirical Spot–M1 physical basis, Metals HAC OLS, AO blocking (`+3.64 HDD/day`) |
| **Stage 2** | `nowcast.py`, `power_spark.py` | Gas Storage nowcast: **`RidgeBalance RMSE = 19.23 Bcf, R² = 0.9615`** (`-56%` vs naive); **Mondrian 90% PI** (`88.0% → 94.4%` winter); WPSR pre-release `R²=0.142` vs oracle `0.419`; **US LNG `0.001 → 17.75 Bcf/d`**; EIA-930 HAC gas displacement **`-0.91` (`CISO`), `-0.85` (`ERCO`), `-0.70` (`PJM`), `-0.60` (`MISO`) GWh NG / +1 GWh Wind+Solar** |
| **Stage 3** | `gas_storage.py`, `refinery_crack.py` | Two-pass unbiased LSMC: **Salt Cavern `\$0.71M` (`52.9%` extrinsic)** vs **Depleted `\$0.19M`** per Bcf; **Zero-drift forward delta hedge cuts annual P&L std by `87.3%`** (`CVaR95 -$1.07M → +$462k`, `$20.2k` TC, `-$3.0k` drift leak; **`77.0%`** cut under Uri jumps `λ=1/yr`!); **100 kbpd Refinery `\$239.5M` PV (`Δ=\$19.7M/bbl`, `Vega=\$2.45M`)** |
| **Stage 4** | `phase_coupling.py`, `portfolio/engine.py`, `validation/stats.py` | **Kuramoto cross-commodity coupling unified** (`Mean R=0.613` vs FFT surrogate null `0.339 ± 0.015`, **`z=+17.7σ, p=0.0083`**); `EW` vs `InvVol` vs `HRP` vs `Min/Mean-CVaR95` vs causal `KuramotoGate` (`HRP SR +0.012 → +0.041`, `MDD -15.1% → -13.5%`); Almgren–Chriss + `EFFR` + honest anti-overfitting gate (`PBO=13.5%`, `RC p=0.119`, `DSR(EW)=0.059`) |
| **Stage 5** *(local-only WRDS)* | `institutional/wrds_analytics.py` *(gitignored)* | **`3.26M` WRDS rows (`94 MB`, zero Git leaks):** `TAQM 2025–26` (`201` events): Thu `UNG` **`~21×` burst** (`9.7×` 15s) / Wed `USO` **`~8×` burst** (`4.4×` 15s) vs `GLD` placebo `1.0×`; `OptionMetrics` (`2.51M`): `UNG` call skew **`-5.64 pts`** (`-7.52` winter) vs `USO` `+2.94` / `XOP` `+4.18`, `USO` VRP→21d `CL=F` `t=-4.14 (R²=0.222)`; `Compustat` (`180k` + `51.5k` segments): `Energy` `CAPEX/OIBDP` `0.36×` Q3-26, exposed Q1-2020 denominator artifact (`ex-2020 t=-0.08`), Refining **`4.9%` margin** vs E&P **`53.3%`** |
| **Curriculum** | `docs/FIELD_MANUAL/00..05*.md`, `docs/whitepaper/` | 6 first-principles teaching chapters + worked desk drills + 6-page vector PDF whitepaper |

## Quickstart
```bash
python -m pip install -e ".[dev]"
cp .env.example .env          # add free EIA_API_KEY from https://www.eia.gov/opendata/register.php
physquant ingest-public
physquant build-lake --tier public
python scripts/run_stage1b_stage2.py
python scripts/run_stage3b_stage4.py
python scripts/run_gen2_suite.py
python scripts/build_whitepaper_pdf.py
streamlit run app/desk_dashboard.py
pytest
```

## Compute Tiers & External Upgrade Gates
- **`local`:** `20k × 252` LSMC, `10`-block CSCV (`252` splits), `1,000` bootstrap reps, `8` MLE restarts.
- **`colab` (`scripts/colab_setup.py`):** `150k × 365` LSMC, `16`-block CSCV (`12,870` splits), `5,000` bootstrap reps, `40` restarts.
- **`longleaf` (`sbatch scripts/run_longleaf.sbatch`):** `250k × 365` LSMC, `16`-block CSCV (`12,870` splits), `10,000` bootstrap reps, `64` restarts (`128 GB` RAM; UNC Ticket `#526858` pending provisioning).
- **LSEG / Datastream `M1–M36` Curve Gate:** seamless drop-in to replace Yahoo `M1` roll-jump caveat with true multi-tenor Kalman-MLE curves & calendar-roll total returns.

## License
MIT License — see [LICENSE](LICENSE). All licensed institutional data are strictly excluded from version control.
