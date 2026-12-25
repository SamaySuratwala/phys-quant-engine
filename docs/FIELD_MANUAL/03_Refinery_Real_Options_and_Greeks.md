# Field Manual — Chapter 3: Refinery `3:2:1` Crack Swing Real Options & Common-Random-Numbers Greeks

---

## 1. A Refinery Is a Strip of Switching-Cost Real Options

On paper, a simple refiner buys `3 bbl` of WTI crude and sells `2 bbl` of RBOB gasoline + `1 bbl` of ULSD diesel. If operating were frictionless, the daily payoff would be a simple European call spread:
$$\pi_t = \text{Cap} \cdot \max(C_t - c_{\text{var}},\, 0) - c_{\text{fix}}$$
Real FCC/hydrocracker units are **NOT** frictionless light switches! Turning a `100 kbpd` unit offline and restarting cold requires days of thermal cycling, flaring, catalyst care, and safety checks. Our engine (`src/physquant/options/refinery_crack.py`) models **4 discrete operating modes** $u_t \in \{0,\; 0.55,\; 0.85,\; 1.00\}$ with an **asymmetric switching-cost matrix** $S(u_{t-1}, u_t)$:
- **Cold startup** ($0 \to >0$): `\$1.2M`
- **Shutdown / flaring** ($>0 \to 0$): `\$400k`
- **Active turndown/ramp** ($0.55 \leftrightarrow 0.85 \leftrightarrow 1.00$): `\$50k`

### Bellman Dynamic Program
$$V(t, i, C_t) = \max_{j \in \{0..3\}} \left\{ u_j \cdot \text{Cap} \cdot (C_t - c_{\text{var}}) - c_{\text{fix}} - S(i, j) + e^{-r\Delta t} \mathbb{E}[V(t+1, j, C_{t+1}) \mid C_t] \right\}$$

### Why We Use Arithmetic (Bachelier) OU Instead of Geometric Brownian Motion
Refinery crack spreads **can go negative** (e.g., demand collapses during lockdowns while refineries must keep minimum runs to fulfill pipeline commitments or produce coproducts). Log-normal GBM crashes at $C_t \le 0$. Arithmetic OU:
$$C_t = F_c(0, t) + X_t, \qquad dX_t = -\kappa X_t \, dt + \sigma_{\$} \, dW_t$$
preserves exact martingale calibration $\mathbb{E}[C_t] = F_c(0, t)$ and handles negative cracks natively.

---

## 2. Common-Random-Numbers (CRN) Finite-Difference Greeks

Monte Carlo Greeks explode in variance if you draw *different* random numbers for $V(F + h)$ and $V(F - h)$:
$$\widehat{\Delta} = \frac{V(F + h; \omega) - V(F - h; \omega)}{2h}, \qquad \widehat{\Gamma} = \frac{V(F + h; \omega) - 2V(F; \omega) + V(F - h; \omega)}{h^2}$$
By fixing the **exact same random paths $\omega$** (same seed!), Monte Carlo sampling noise cancels in the numerator, yielding smooth, low-variance **$\Delta$, $\Gamma$, and Vega**.

### Economic Intuition (`fig_08_refinery_crack_swing.png`)
- **Deep In-the-Money** (crack `\$36/bbl` vs `\$12/bbl` variable cost): Optimal utilization approaches `100%`; shutdown option is worthless -> **extrinsic value collapses**, asset behaves like a static linear swap ($\Delta \approx \text{Cap} \cdot T$, $\Gamma \approx 0$).
- **Near Breakeven** (crack `\$10–16/bbl`): The refinery sits right at the **switch/turndown kink** -> **extrinsic value and Gamma peak!** That is why merchant refiners & tolling desks actively hedge crack Gamma around turnaround thresholds.

---

## 3. Technical Desk Interview Drills (Stage 3B)

### Drill 1 (Valero / Phillips 66 / Trafigura Refinery Commercial Desk)
> *Q: "The `3:2:1` crack drops `\$2/bbl` below variable operating cost for one week. Do you immediately shut the refinery down?"*

**Worked Answer:** **No** — because of **hysteresis** induced by switching costs (`\$1.2M` restart + `\$400k` shutdown). For a `100 kbpd` unit running at `55%` turndown, losing `\$2/bbl` costs `\$110k/day` (`\$770k/week`), which is *less than half* the `\$1.6M` round-trip shutdown/restart cost — plus you preserve the option value if cracks rebound in week 2! Optimal policy holds at minimum turndown until cracks stay deeply negative long enough to cover cycling costs.

### Drill 2 (Physical Options Quant — Citadel / Vitol)
> *Q: "Why does `CRN` matter far more for Gamma than for Delta in LSMC?"*

**Worked Answer:** Delta divides by $h$, so independent MC noise blows up as $O(N^{-1/2} h^{-1})$. Gamma divides by $h^2$, so noise explodes as **$O(N^{-1/2} h^{-2})$** — completely drowning the signal without CRN. Using the same random matrix $\omega$ (and smoothing the dispatch boundary carefully) cancels common path variance.
