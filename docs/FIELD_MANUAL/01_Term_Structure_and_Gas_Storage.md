# Field Manual — Chapter 1: Term Structure (Schwartz–Smith 2000), Working Curve, and LSMC Gas Storage Real Options

---

## 1. Schwartz–Smith (2000) Two-Factor Curve Model (`src/physquant/models/curves.py`)

Physical commodities do **not** behave like equities or zero-coupon bonds. If oil spikes from `\$70` to `\$120` on a hurricane or refinery outage, **M1 shoots up `+\$50` while M36 barely moves `+\$5`**. That is why a single-factor GBM fails catastrophically on energy curves.

Schwartz–Smith decomposes log spot price into two latent states (plus deterministic seasonality $s(t)$ for gas/heating oil/gasoline):
$$\ln S_t = s(t) + \chi_t + \xi_t$$
- **$\chi_t$ (Short-Term Deviation — mean-reverting):** $d\chi_t = -\kappa \chi_t \, dt + \sigma_\chi \, dz_\chi$. Captures physical squeezes, pipeline bottlenecks, outages, and cold snaps. Decays with half-life $t_{1/2} = \ln(2)/\kappa$.
- **$\xi_t$ (Long-Term Equilibrium — random walk):** $d\xi_t = \mu_\xi \, dt + \sigma_\xi \, dz_\xi$. Captures marginal extraction cost, capex inflation, OPEC policy, and long-run demand.
- **Correlation:** $\mathbb{E}[dz_\chi \, dz_\xi] = \rho_{\chi\xi} \, dt$.

Under risk-neutral measure $\mathbb{Q}$ (with market prices of risk $\lambda_\chi$ and $\mu_\xi^* = \mu_\xi - \lambda_\xi$), log futures follow an **exact affine curve**:
$$\ln F(t, T_i) - s(T_i) = e^{-\kappa \tau_i}\chi_t + \xi_t + A(\tau_i)$$
where
$$A(\tau) = \mu_\xi^* \tau - \frac{1 - e^{-\kappa\tau}}{\kappa}\lambda_\chi + \frac{1}{2}\!\left[\frac{1 - e^{-2\kappa\tau}}{2\kappa}\sigma_\chi^2 + \sigma_\xi^2 \tau + \frac{2(1 - e^{-\kappa\tau})}{\kappa}\rho_{\chi\xi}\sigma_\chi\sigma_\xi\right].$$

### Why $\chi_t$ Maps Directly to Backwardation & Convenience Yield
- **$\chi_t > 0$ (Backwardation):** Front month trades rich to back months. Storage is scarce; physical holders earn a high **convenience yield** $\delta_t$ (the benefit of holding barrels/molecules *today* to keep a refinery or power plant running).
- **$\chi_t < 0$ (Contango):** Front month trades cheap to back months. Inventory is bloated; market pays holders of tanks/caverns/floating-storage tankers to carry surplus supply forward (bounded theoretically from below by *full carry* = storage fee + financing rate + insurance).

### Computational Trick Used in `curves.py`: Woodbury $O(2^3)$ Identity
A naive Kalman filter inverts the $M \times M$ innovation covariance matrix $F_t = Z P_t Z^\top + h^2 I_M$ at every day $t$, costing $O(M^3)$ per step ($36^3 = 46{,}656$ ops on a Bloomberg curve!). Using the **Woodbury matrix identity**:
$$\det(F_t) = (h^2)^M \det\!\left(I_2 + h^{-2} P_t Z^\top Z\right), \qquad F_t^{-1}v_t = h^{-2}v_t - h^{-4}Z\!\left(I_2 + h^{-2} P_t Z^\top Z\right)^{-1} P_t Z^\top v_t$$
we invert only a **$2 \times 2$ matrix regardless of whether $M = 6$ or $M = 36$!** Combined with `@njit`, multi-start global MLE runs 50–100× faster.

### Honest Public-vs-Institutional Boundary
- With Yahoo Finance front-month only (`M=1`), $\chi_t$ and $\xi_t$ are **not separately identifiable**.
- True Schwartz–Smith calibration requires **multiple concurrent maturities (`M1..M12+`)** from UNC's **Bloomberg Terminal** or **WRDS Datastream/LSEG** dropped into `data/raw/institutional/`.

---

## 2. The Kaldor–Working Scarcity Curve

Holding physical inventory earns a convenience yield that explodes *nonlinearly* as inventories approach tank-bottoms:
$$\delta(z) \approx \alpha + \beta e^{-\gamma z}, \quad \beta > 0, \gamma > 0$$
where $z$ is the strictly causal 5-year seasonal storage Z-score (or days of supply). Notice the **asymmetry**:
- When inventory is `+2σ` bloated (`z > 0`), convenience yield floors out smoothly near `0` (contango limited by physical storage + cost of money).
- When inventory hits `-2σ` scarcity (`z < 0`), there is **no negative inventory** (you cannot borrow physical gas out of an empty cavern), so prompt spreads explode vertically into super-backwardation!

---

## 3. Boogert–de Jong (2008) LSMC Gas Storage Real Options (`src/physquant/options/gas_storage.py`)

A natural gas storage lease is **not** a single European option — it is a **strip of interacting, inventory-constrained American/swing options** across 365 days!

### Physical Ratchets (Salt Cavern vs. Depleted Reservoir)
- **Salt Cavern:** High pressure, fast cycling (~20–50 days to empty/fill). Earns a **large extrinsic value** from trading daily/weekly weather volatility & mean-reverting spikes!
- **Depleted Reservoir:** Slow seasonal cycling (~100–150 days). Earns mostly **intrinsic value** (buying cheap summer gas, selling expensive winter gas!).
- **Ratchet Physics:**
  - High inventory $\implies$ high back-pressure $\implies$ **injection limit falls** as cavern fills.
  - Low inventory $\implies$ low cavern pressure $\implies$ **withdrawal limit falls** near cushion gas.
  - Compressor burn (**fuel loss** `0.5–1.5%`), variable fees (`$/MMBtu`), and punitive **terminal imbalance penalty** if you miss the lease-end target inventory!

### Intrinsic vs. Extrinsic Value
$$\text{Total Real-Option Value} = \underbrace{\text{Intrinsic}}_{\text{Deterministic DP on } F(0,t)} + \underbrace{\text{Extrinsic}}_{\text{Volatility & Mean-Reversion Optionality}}$$

### Why Two-Pass LSMC Matters (Eliminating In-Sample Upward Bias)
If you fit continuation value polynomials $\hat{C}(t, v', S_t)$ and evaluate the optimal exercise rule on the **same** simulated paths, you suffer Jensen's-inequality **foresight/overfitting bias** (you always look smarter in-sample!). Our engine fits $\beta_{t,j}$ on **Training Batch A** and evaluates realized cashflows on **independent Out-of-Sample Batch B** — producing a **strictly unbiased/low-bias institutional price + standard error**.

---

## 4. Technical Desk Interview Drills (Stage 1 & 3)

### Drill 1 (Vitol / Trafigura / Gunvor Oil Desk)
> *Q: "WTI crude falls from `\$80` to `\$65`, yet `M1 - M6` widens from `+\$1` backwardation to `+\$4` backwardation. What happened physically?"*

**Worked Answer:** That is a **classic curve-state separation** between $\xi_t$ (fell — macro demand/global equilibrium repriced lower) and $\chi_t$ (rose — immediate Cushing/PADD 2 physical tightness, refinery turnaround shift, or pipeline constraint made *prompt* barrels scarce). A single-factor model gets this completely wrong; Schwartz–Smith tracks the divergence cleanly.

### Drill 2 (Mercuria / Constellation / TrailStone Gas Storage Desk)
> *Q: "If implied volatility of Henry Hub doubles, which asset gains more value per Bcf of capacity: a Gulf Coast Salt Cavern or an Appalachian Depleted Reservoir? Why?"*

**Worked Answer:** The **Salt Cavern**. Its fast injection/withdrawal rate gives high *gamma / cycling optionality* — it can inject during a warm-week dip, withdraw during a polar-vortex spike, and cycle multiple times per season. A slow depleted reservoir is nearly locked into a single summer-to-winter intrinsic cycle, so its vega per Bcf is much smaller.

### Drill 3 (Citadel Commodities Quant)
> *Q: "Why is `np.log(F_t / F_{t-1})` a fatal bug in crude oil risk modeling?"*

**Worked Answer:** On **April 20, 2020**, front-month NYMEX WTI (`CL=F`) settled at **`-\$37.63/bbl`** because physical storage at Cushing hit near-capacity constraints for longs unable to take delivery. Log-normal returns crash (`NaN`) at zero/negative prices. Always track dollar P&L ($\Delta F$) and percentage/negative-price-safe Bachelier risk measures alongside any log-return diagnostics — which is why `physquant` explicitly flags `negative_price_flag` and preserves `unadj_dollar_chg`!
