# Chapter 05 — Gen 2: Unified Phase Coupling, Power-Gas Physics, Dynamic Hedging & Institutional Verification

> *"one indivisible architecture competitors cannot copy, with zero hidden defects, improving cleanly generation by generation"*

## 1. Why Static Storage Valuation Is Only Half the Desk
A physical gas storage desk does not collect `$715k` by holding an unhedged salt cavern for 365 days — unhedged P&L swings by **`±$782k`** (with worst-5% `CVaR-95 = -$1.07M`). The trading desk monetizes *extrinsic optionality* by delta-hedging daily against the forward strip.

**Critical Engineering Lesson (Seasonal Roll-Drift Leak):**
An early naive spot hedge (`-Δ * (S_{t+1} - S_t)`) accidentally paid the seasonal forward drift `F(0, t+1) - F(0, t)`, destroying `$466k` of expected value! Replacing it with the exact risk-neutral 1-day-ahead forward hedge under seasonal OU dynamics:

$$\ln F(t, t+1) = \ln F(0, t+1) + e^{-\kappa \Delta t} x_t - \tfrac{1}{2} e^{-2\kappa\Delta t} \mathrm{Var}(X_t), \qquad h_t = -\frac{\Delta_t}{\phi F(t,t+1)/S_t}$$

eliminates `100%` of seasonal drift leakage (`-$3.0k` = `0.42%` MC noise) and cuts 1-Bcf salt-cavern annual P&L volatility by **`87.3%`** (`CVaR-95` swings from **`-$1.07M` → `+$462k`** for `$20.2k` brokerage friction). Even under Poisson Winter Storm Uri jump stress (`λ = 1/yr`), variance drops **`77.0%`** and `CVaR-95` stays positive (`+$289k`).

## 2. Unifying Cross-Commodity Kuramoto Synchronization
Instead of keeping oscillator mathematics isolated in a separate rates/EEG repository, `models/phase_coupling.py` brings causal state-space phase extraction, trigonometric Ridge coupling ID, and **FFT phase-randomized surrogate null testing** directly into the commodity complex (`CL, BZ, RB, HO, NG, HG, GC`).
- Observed mean `R = 0.613` vs independent FFT null `0.339 ± 0.015` (**`z = +17.7σ, p = 0.0083`**).
- Crisis phase-lock spikes: `2008 GFC (0.80)`, `2020 COVID (0.72, PLV doubled 0.35 → 0.70)`, `2022 Gas Shock (0.68)` vs `2025–26 Tight Refining (0.49)`.
- Used strictly causally at `t-1`, `KuramotoGate` improved `HRP` Sharpe (`+0.012 → +0.041`) and cut MDD (`-15.1% → -13.5%`).

## 3. Power-Gas Linkage & LNG Globalization (`EIA-930` + `N9133US2`)
- **US LNG Exports:** grew from `0.001 Bcf/d` (Jan 2016) to **`17.75 Bcf/d`** (Sep 2026), turning Henry Hub into a global marginal molecule.
- **Renewable Merit-Order Displacement (daily HAC OLS, `R² = 0.92–0.97`):** `+1 GWh` of Wind+Solar displaces **`-0.91 GWh` NG (`CISO`)**, **`-0.85` (`ERCO`)**, **`-0.70` (`PJM`)**, and **`-0.60` (`MISO`)**. Note: EIA-930 battery (`BAT`) generation switched to net charging/discharging reporting in 2025–2026 (ERCOT 2026 mean `-5,698 MWh/d`, reflecting round-trip efficiency losses!).

## 4. Honest Allocation Frontier & Denominator Hygiene
- **Why Min-CVaR95 & Mean-CVaR95 trailed Equal Weight (`+0.17` vs `-0.07`):** lower-vol negative-EV sleeves (`StorageDeficit_NG`, `StorageDeficit_CL`) absorbed excess weight under trailing-252d tail-risk minimization. Disclosing the optimizer trap builds far more credibility than hiding weak sleeves.
- **Stage 5 Local WRDS Summary (aggregate findings only; zero raw licensed rows committed):**
  - `TAQM 2025–26` (`201` EIA `10:30:00 ET` events): `UNG` `~21×` burst trade rate on Thu NGS; `USO` `~8×` on Wed WPSR; `GLD` placebo flat (`1.0×`).
  - `OptionMetrics 2015–25` (`2.51M` rows): `UNG` structural call skew (`-5.64 pts`, `-7.52` winter) vs `USO` `+2.94` / `XOP` `+4.18` put skew; `USO` VRP predicts 21d `CL=F` returns (`t = -4.14, R² = 0.222`).
  - `Compustat` (`180k` quarterly + `51.5k` segments): Energy `CAPEX/OIBDP` fell to `0.36×` by Q3 2026; raw `t = +2.42` predictability was strictly a **Q1-2020 OIBDP-collapse artifact** (ex-2020 `CAPEX/Assets t = -0.08`). Refining earns **`4.9%` OIBDP margin** on `$30.9T` cumulative sales vs Upstream E&P **`53.3%`** — explaining why refinery switching optionality drives merchant valuation!

## 5. Desk Interview Drills (Gen 2)
1. *Why did hedging gas storage with spot `dS` leak `$466k` while hedging with `F(t,t+1)` leaked `$3k`?*
2. *If `UNG` carries `-7.5 pt` winter call skew while `USO` carries `+2.9 pt` put skew, what physical asymmetry in inventory & transport causes each?*
3. *Why can a Min-CVaR95 portfolio underperform `1/N` even when every individual sleeve is volatility-targeted?*
