# `phys-quant-engine`: Physical Commodities Quantitative Research Platform

A quantitative research, real-options valuation, refinery optimization, global LNG arbitrage, and systematic risk platform built for physical oil, natural gas, LNG, refining, power, storage, and metals desks.

> **Public Core + Air-Gapped Institutional Adapter Split:**
> All code, tests, CI, figures, and public government/exchange feeds (`EIA NGS`, `EIA WPSR + Weekly Exports 1982-2026`, `EIA Monthly LNG Exports 2010-2026`, `EIA-930 Daily ISO Grid Generation 2019-2026`, `CFTC Disaggregated COT 2006-2026`, `NOAA CPC HDD/CDD & AO/NAO/PNA/ENSO/MJO 1950-2026`, `World Bank Pink Sheet 1960-2026`, `FRED`, `Yahoo M1`, plus turnkey `GIE AGSI+` EU gas storage and `ENTSO-E` European power connectors) live in the `public` tier (**452,741 PIT-stamped rows across 11 tables** in DuckDB, `122/122` SHA-256 verified).
> Optional licensed exports (UNC LSEG/Datastream `M1-M36` curves, WRDS OptionMetrics `2.53M` rows, TAQM `2025-2026` `201` EIA `10:30 ET` events `470k` rows, Compustat Quarterly `181.6k` and Business Segments `51.5k`, Gilje Shale `20.6k`) stay strictly inside `.gitignore`d folders and are blocked from public outputs by `assert_public_only()`.

## Built and Verified Modules (`Gen 4`, Stages `0-5`)

| Stage | Core Module(s) | Key Verified Result |
|---|---|---|
| **Stage 0** | `clock.py`, `ingest_public.py`, `build_lake.py`, `europe_energy.py`, `institutional.py` | `122/122` SHA-256 verified feeds, **452,741 PIT rows (11 tables)**, holiday-shifted CFTC/EIA clocks, negative-oil guard (`2020-04-20` `-$37.63/bbl`), turnkey `GIE AGSI+` / `ENTSO-E` European clients, and turnkey UNC `lseg_curves` / `Datastream` M1-M36 puller |
| **Stage 1** | `curves.py`, `spreads.py`, `weather.py`, `basis_carry.py` | Numba Woodbury O(2^3) Schwartz-Smith (2000) Kalman-MLE, Working curve (`rho=-0.28, p=1.2e-13`), `3:2:1`/`5:3:2` cracks, empirical Spot-M1 physical basis, Metals HAC OLS, AO blocking (`+3.64 HDD/day`) |
| **Stage 2** | `nowcast.py`, `power_spark.py` | Gas Storage nowcast: **`RidgeBalance` `RMSE = 19.23 Bcf, R2 = 0.9615`** (`-56%` vs naive); Mondrian 90% PI (`88.0% -> 94.4%` winter); WPSR pre-release `R2=0.142` vs oracle `0.419`; US LNG `0.001 -> 17.75 Bcf/d`; EIA-930 HAC gas displacement **`-0.91` (`CISO`), `-0.85` (`ERCO`), `-0.70` (`PJM`), `-0.60` (`MISO`) GWh NG per +1 GWh Wind+Solar** |
| **Stage 3** | `gas_storage.py`, `refinery_crack.py`, `power_plant.py` | Two-pass unbiased LSMC: Salt Cavern `$0.71M` (`52.9%` extrinsic) vs Depleted Reservoir `$0.19M` per Bcf; exact zero-drift forward delta hedge cuts annual P&L std by **`87.3%`** (`CVaR95 -$1.07M -> +$462k`, `$20.2k` TC, `-$3.0k` drift leak; `77.0%` cut under Uri jumps `lambda=1/yr`); 100 kbpd Refinery `$239.5M` PV (`Delta=$19.7M/bbl`, `Vega=$2.45M`); 500 MW CCGT Clean Spark-Spread Real Option (Margrabe + Bellman switching): **`$55.76M` PV** at `$0/tCO2` dropping to **`$5.16M`** (`25.7%` CF) at `$75/tCO2` |
| **Gen 4 Global Physical** | `lng_arb.py`, `refinery_lp.py`, `bess_arb.py`, `europe_energy.py`, `live_physical_feeds.py` | **Global USGC LNG Arbitrage (`2016-2026`, `n=131m`):** Flexible FOB SRMC **`$9.17/MMBtu`** (`$33.46M/cargo`), **Destination-Flexibility Diversion Option `+$1.54/MMBtu` (`$5.60M/cargo`)**, Aug 2022 EU crisis peak `$58.64/MMBtu` (`$214.0M/cargo`), Cape vs Panama rerouting penalty `$0.42 -> $2.39/MMBtu` across `$65k-$300k/d` charters, EU gas-to-coal switching parity `$15.44/MMBtu`. **250 kbpd 5-Crude Assay Blending LP (`2006-2026`, `247` monthly CVXPY DPP solves):** Optimal margin **`$18.09/bbl`** vs Static WTI `$15.88/bbl` (**Crude-Selection Blending Alpha `+$2.21/bbl` = `$201.8M/yr`**; WCS heavy-sour avg `39.9%` slate, Sulfur SRU shadow `$1.30/%S-bbl`, CDU shadow `$23.62/bbl`). **100 MW / 400 MWh BESS Arbitrage LP (`4,320h` rolling 7d HiGHS on REAL Settled DA Hub LMPs via GridStatus.io, `2026-06-25` to `2026-12-21`):** **PJM Western Hub `$121.28/kW-yr`** (`$12.13M/yr`, `$1,279.45/MWh` peak scarcity spike, `$103.82/MWh` capture spread, `7.1x` above EIA-930 proxy), **CAISO SP15 `$27.12/kW-yr`** (`94` negative-price hours, min `-$40.00/MWh`), **ERCOT HB_HOUSTON `$25.23/kW-yr`** (`$7.81 -> $4.31/kWh-yr` across `1h-8h`). **Live Primary Physical Telemetry:** GIE AGSI+ EU-27 gas storage (`54.79%`, `620.4 TWh`), GIE ALSI EU LNG terminals, BarentsWatch live AIS (`3,748` active North Sea tankers), UN Comtrade US HS-2709 crude exports (`$118.5B`), Electricity Maps academic carbon intensity |
| **Gen 4.2 Live Desk Models** | `eu_gas_regime.py`, `bess_arb.py`, `agri_balances.py`, `maritime_ais.py` | **10Y EU Gas & LNG Regime (`4,012d` GIE AGSI+ & ALSI, `2016-2026`):** Latest EU-27 storage `54.79%` (`620.4 TWh`) vs causal 5Y median `74.88%` (`-20.09%` deficit), EU LNG send-out `3,845 GWh/d` (`46.8%` regas util), HAC regression (`n=119m, R2=0.270`): **LNG regasification utilization drives TTF-HH blowouts (`+0.40 $/MMBtu per +1% util, t=+3.47, p=0.0005`)**. **ERCOT `HB_HOUSTON` BESS Co-Optimization (`4,320h` DA + RT-15m + AS):** DA-only `$25.23/kW-yr` vs RT-15m `$19.26` (`DART +$1.52/MWh`, spike `$344.74`) vs **DA+Ancillary Co-Opt `$31.32/kW-yr` (`1.24x` uplift, `29.4%` AS share: ECRS `$5.47`, RegDn `$5.19`, RegUp `$1.81`)**. **Global Ags & Trade:** USDA NASS 2000-2026 Corn yield elasticity **`-1.10%` May-Nov return per `+1%` causal yield surprise (`t=-1.93, r=-0.424`)**, UN Comtrade 2024 US exports (Crude `$118.5B`, Refined `$117.5B`, Gas/LNG `$62.2B`, Soy `$24.6B`, Corn `$14.3B`). **North Sea Maritime AIS (BarentsWatch IMO-filtered):** `131` IMO tankers (`80-89`, `35.1%` anchored, `10.9 kt` median speed, `18` Arctic/Melkoya) + `1,285` IMO bulk/cargo (`70-79`) |
| **Stage 4** | `phase_coupling.py`, `portfolio/engine.py`, `validation/stats.py` | Cross-commodity Kuramoto coupling (`Mean R=0.613` vs FFT surrogate null `0.339 +/- 0.015`, `z=+17.7 sigma, p=0.0083`); `EW` vs `InvVol` vs `HRP` vs `Min/Mean-CVaR95` vs causal `KuramotoGate` (`HRP SR +0.012 -> +0.041`, `MDD -15.1% -> -13.5%`); Almgren-Chriss + `EFFR` + anti-overfitting suite (CSCV `PBO=13.5%`, White RC `p=0.119`, Hansen SPA, Diebold-Mariano HAC, `DSR(EW)=0.059`) |
| **Stage 5** *(local-only WRDS)* | `institutional/wrds_analytics.py` *(gitignored)* | **3.26M WRDS rows (94 MB, zero Git leaks):** `TAQM 2025-26` (`201` events): Thu `UNG` **`~21x` burst** (`9.7x` 15s) / Wed `USO` **`~8x` burst** (`4.4x` 15s) vs `GLD` placebo `1.0x`; `OptionMetrics` (`2.51M`): `UNG` call skew `-5.64 pts` (`-7.52` winter) vs `USO` `+2.94` / `XOP` `+4.18`, `USO` VRP -> 21d `CL=F` `t=-4.14 (R2=0.222)`; `Compustat` (`180k` + `51.5k` segments): Energy `CAPEX/OIBDP` `0.36x` Q3-26, exposed Q1-2020 denominator artifact (`ex-2020 t=-0.08`), Refining `4.9%` margin vs E&P `53.3%` |
| **Curriculum & Playbooks** | `docs/FIELD_MANUAL/00..05*.md`, `docs/UNC_HPC_AND_CURVES_PLAYBOOK.md` | 6 first-principles desk chapters, UNC LSEG/Datastream/Longleaf turnkey execution guide, and 9-page vector PDF whitepaper (`outputs/reports/PhysQuant_Executive_Whitepaper.pdf`) |

## Quickstart
```bash
python -m pip install -e ".[dev]"
cp .env.example .env          # add free EIA_API_KEY, optional GIE_API_KEY & ENTSOE_API_KEY
physquant ingest-public
physquant build-lake --tier public
python scripts/run_stage1b_stage2.py
python scripts/run_stage3b_stage4.py
python scripts/run_gen2_suite.py
python scripts/run_gen3_power_plant.py
python scripts/run_gen4_global_physical.py
python scripts/run_gen4_2_live_models.py
python scripts/build_whitepaper_pdf.py
streamlit run app/desk_dashboard.py
pytest
```

## Compute Tiers and Known Limitations
- **Yahoo `M1` Roll-Jump Caveat:** Public backtests use Yahoo front-month continuation series; turnkey UNC LSEG/Datastream `M1-M36` curve puller (`scripts/pull_institutional_curves.py`) is wired for full 12-commodity multi-tenor Schwartz-Smith Kalman-MLE calibration and roll-adjusted total returns.
- **BESS Real LMP vs. Offline Proxy:** Live `run_gen4_global_physical.py` pulls real settled Day-Ahead hourly hub LMPs (`ERCOT HB_HOUSTON`, `CAISO TH_SP15_GEN-APND`, `PJM WESTERN HUB`) via `GridStatus.io` when `GRIDSTATUS_API_KEY` is configured (falling back transparently to `eia930_merit_order_proxy` only in offline/CI runs). Raw API pulls stay strictly inside gitignored `data/raw/public/live_feeds/`.
- **Data Attribution & Academic Boundaries:** Published aggregates cite Gas Infrastructure Europe (GIE AGSI+/ALSI/IIP), GridStatus.io / ISO Settlement, BarentsWatch / Norwegian Coastal Administration AIS, UN Comtrade, and Electricity Maps (Academic License strictly for academic research, zero commercial use or raw redistribution).
- **Compute Tiers:** `local` (`20k x 252` LSMC, `10`-block CSCV), `colab` (`scripts/colab_setup.py`), and `longleaf` (`sbatch scripts/run_longleaf.sbatch`, `128 GB` RAM, UNC Ticket `#526858` pending provisioning).

## License
MIT License. See [LICENSE](LICENSE). All licensed institutional data are strictly excluded from version control.
