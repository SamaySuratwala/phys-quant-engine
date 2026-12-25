# Field Manual — Chapter 4: Systematic Commodity Portfolio Construction, CVaR-95 LP, Anti-Overfitting & Crisis Autopsies

---

## 1. Execution & Risk Realism (`src/physquant/portfolio/engine.py`)

A physical commodities backtest is only credible after surviving four brutal checks:
1. **Strict `t → t+1` Execution Lag:** Signals stamped with `tradable_date` at close `t` earn only day `t+1` P&L. Zero same-day signal-to-return overlap.
2. **Negative-Price-Safe P&L:** On `2020-04-20`, front-month `CL=F` settled at **`-\$37.63/bbl`**. Using `pct_change()` explodes. `safe_daily_pct_returns()` scales dollar P&L by trailing positive 60-day median price whenever `prev <= 1.0`.
3. **Almgren–Chriss Market Impact + Bid-Ask:**
   $$\text{cost}_t = \left(c_{\text{bps}} |\Delta w_t| + \eta_{\text{bps}} |\Delta w_t|^{1.5}\right) \times 10^{-4}$$
4. **Collateralized Futures Total Return:** Futures require margin collateral, not full notional cash; spare cash earns the short rate (`EFFR / 252`), separating **excess return** (pure trading alpha) from **total return** (alpha + cash collateral yield).

> **Mandatory Data Caveat:** Yahoo Finance continuous `M1` tickers include expiry-day roll jumps. We explicitly disclose this across every report and figure until **LSEG/Datastream active-contract rolls** drop into `data/raw/institutional/datastream/`.

---

## 2. Rockafellar–Uryasev CVaR-95 Linear Program (Clarabel Solver)

Mean-variance optimization fails violently in commodities because energy returns are **fat-tailed and jump-skewed** (polar vortexes, OPEC shocks, war/embargo spikes). Minimizing **95% Conditional Value-at-Risk (Expected Shortfall)** solves cleanly as a convex LP:
$$\min_{w, \eta, u} \; \eta + \frac{1}{(1-\alpha)T}\sum_{t=1}^{T} u_t + \lambda \|w - w_{\text{prev}}\|_1$$
subject to $u_t \ge -r_t^\top w - \eta$, $u_t \ge 0$, $\sum_i w_i = 1$, $0 \le w_i \le w_{\max}$.
Because it penalizes the **worst 5% tail losses**, CVaR-95 automatically cuts weight to sleeves prone to correlated crisis blowups while controlling rebalancing turnover via the $\ell_1$ penalty.

---

## 3. Anti-Overfitting Firewall (`DSR`, `CSCV / PBO`, `White's Reality Check`)

Whenever a quant tests $M$ strategies or parameter sets, the best-looking Sharpe ratio is **biased upward by selection**. We run all three canonical tests on the full $M$-config grid (`M = 18`):
- **Deflated Sharpe Ratio (`DSR`, Bailey & López de Prado 2014):** Adjusts observed Sharpe for skewness, Pearson kurtosis, sample length $T$, and the expected max null Sharpe $SR_0(M)$ across $M$ trials.
- **Combinatorially Symmetric Cross-Validation (`CSCV / PBO`, 2017):** Splits history into $S$ equal blocks (`10` local = `252` splits; **`16` Longleaf/Colab = `12,870` splits**). Measures how often the in-sample winner ranks **below the median out-of-sample**. `PBO ≈ 0.50` means pure coin-flip overfitting; `PBO < 0.25` shows genuine structural persistence.
- **White's (2000) Reality Check:** Uses **Politis–Romano (1994) stationary block bootstrap** (preserving autocorrelation & volatility clustering!) to test $H_0: \max_{k=1..M} \mathbb{E}[r_k] \le 0$.

**Brutal Honesty Rule:** If `DSR < 0.95` or `Reality Check p > 0.05` on public `M1` data, **we report that directly!** Never tune thresholds until `p < 0.05` — that is *literally* the overfitting sin these tools exist to catch.

---

## 4. Five Canonical Commodity Crisis Autopsies

Every systematic book is stress-tested across five radically different physical regimes:
1. **`2008 GFC Crash`** (`2008-07 → 2009-03`): Global demand collapse, WTI `\$147 → \$32`, super-contango.
2. **`2014–16 OPEC Shale Glut`** (`2014-06 → 2016-02`): Saudi market-share war against US shale, structural oversupply.
3. **`2020 COVID & -\$37.63 WTI`** (`2020-01 → 2020-06`): Lockdown demand crater + Cushing tank-tops expiry squeeze.
4. **`2021–22 Global Gas Shock`** (`2021-06 → 2022-12`): Post-COVID restocking + Europe LNG scramble + distillate tightness.
5. **`2025–26 Tight Refining & El Niño`** (`2025-01 → 2026-12`): Peak `\$81.86/bbl` `3:2:1` crack blowout (`2026-09-25`), strong `SON 2026` El Niño (`+2.73`), bloated gas storage (`+1.50σ`).

---

## 5. Technical Desk Interview Drills (Stage 4)

### Drill 1 (Citadel / Millennium / Balyasny Multi-Strat Quant)
> *Q: "You tested 50 commodity signal variants and found one with a 1.1 Sharpe over 10 years. Should we allocate risk capital?"*

**Worked Answer:** Not yet! Compute **DSR** and **CSCV/PBO**. With $T=10$ years (`SE(SR) ≈ 0.32`), the expected maximum Sharpe of **50 pure-noise uncorrelated strategies** is roughly $0.32 \times 2.25 \approx 0.72$, and under non-normal commodity tails (`kurtosis > 10`) it gets even worse. Only after checking **PBO**, **White's Reality Check**, **roll-adjusted P&L**, and **physical economic rationale** should risk capital touch it.

### Drill 2 (Glencore / Vitol / Engelhart Risk Management)
> *Q: "Why does historical variance miss the true risk of being long prompt WTI futures into April 2020 expiry?"*

**Worked Answer:** Financial volatility measures *normal* daily fluctuations, not **non-linear physical delivery squeezes**. When Cushing working capacity nears 100%, logistics become strictly inelastic: longs who cannot lease a tank or pipe barrels out face forced liquidation at *any* negative price (`-\$37.63/bbl`). Physical desks track **tank-top utilization, Cushing calendar spreads, and delivery-notice concentration** alongside VaR/CVaR!
