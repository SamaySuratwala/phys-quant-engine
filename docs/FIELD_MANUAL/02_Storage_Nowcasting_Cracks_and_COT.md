# Field Manual — Chapter 2: Physical Balance Nowcasting, Mondrian Conformal Prediction, Cracks & CFTC Crowding

---

## 1. Fundamental Natural Gas Balance Equation

Every Thursday at `10:30 AM ET`, EIA prints the weekly Lower-48 working-gas **net change** $\Delta S_t$ (injection $>0$, withdrawal $<0$, in `Bcf`):
$$\Delta S_t = \underbrace{\text{Dry Gas Prod}_t + \text{Canada Net Imports}_t}_{\text{Supply}} - \underbrace{\text{ResComm}_t(\text{HDD}) + \text{PowerBurn}_t(\text{CDD}, P_{\text{gas}}/P_{\text{coal}}) + \text{Industrial}_t + \text{LNG Feedgas}_t + \text{Mexico Exports}_t}_{\text{Demand}} + \varepsilon_t$$

- **Why Regional HDDs Matter More Than National HDDs:** A cold snap in the **Northeast / Midwest** (`New England`, `Middle Atlantic`, `East North Central`) drives massive residential/commercial heating load (`ResComm`), whereas `West South Central` cold triggers **Texas/Permian wellhead freeze-offs** — simultaneously *spiking* demand and *killing* supply!
- **Why `Salt` vs. `NonSalt` Matters:** South Central **Salt caverns** respond fastest to price swings and weather surprises; tracking `salt_net_change_bcf` lagged 1 week helps capture immediate flexibility and cycling behavior.
- **Honest Public-Data Gap:** Our public model captures NOAA realized degree-days, regional splits, lags, seasonality, and `AO/NAO/PNA`. A commercial desk adds **real-time pipeline nominations (`Genscape`/`PointLogic`/`WoodMac`)**, daily **LNG feedgas metering**, and **wind/solar generation forecasts** (which displace gas-fired power burn!).

---

## 2. Why Mondrian Split-Conformal Beats Global Conformal in Gas

Standard **split-conformal prediction** computes a single quantile $\hat{q}_{1-\alpha}$ from past absolute residuals $|y_s - \hat{y}_s|$:
$$\hat{C}(x_t) = \left[\hat{y}_t - \hat{q}_{1-\alpha},\; \hat{y}_t + \hat{q}_{1-\alpha}\right]$$
It guarantees **marginal** coverage $\ge 1 - \alpha$ across *all weeks combined* — **yet fails violently inside winter!**

- **Injection Season (Apr–Oct):** Steady shoulder/summer flows; forecast errors are tight (`~±10–18 Bcf`).
- **Withdrawal Season (Nov–Mar):** Polar vortexes, freeze-offs, holiday load shifts, and heating spikes create **2×–3× larger residual variance**! A *global* 90% PI wastes width in July (`~98%` coverage) while badly **under-covering** in January (`~70–75%` coverage — right when risk blows up!).
- **Mondrian (Group-Conditional) Conformal Fix:** Stratify nonconformity calibration sets by physical regime (`injection` vs. `withdrawal`):
  $$\hat{q}_{1-\alpha}(g) = \text{Quantile}\!\left(\left\{|y_s - \hat{y}_s| : s < t,\; g_s = g\right\},\; \frac{\lceil (n_g + 1)(1 - \alpha)\rceil}{n_g}\right)$$
  Both seasons hit `~90%` *separately* — tighter capital limits in summer, honest fat-tail protection in winter!

---

## 3. Refinery Crack Spreads (`3:2:1`, `5:3:2`) & Utilization Physics

Refineries do not make money on flat crude prices — they earn the **refining margin** (crack spread):
$$\text{Crack}_{3:2:1} = \frac{2 \cdot (42 \cdot P_{\text{RBOB}}) + 1 \cdot (42 \cdot P_{\text{ULSD}}) - 3 \cdot P_{\text{WTI}}}{3} \quad (\$/\text{bbl})$$
Multiply product prices (`$/gal`) by **`42` US gallons per barrel**.
- **Turnaround & Outage Coupling:** When US refinery utilization drops during unplanned outages or tight distillate inventories, crude backs up (cheaper input) while gasoline/diesel tighten (richer output) -> **cracks explode upward** (e.g., `2022`).
- **Crude Balance Identity (`WPSR`):** `Production + Net Imports` (`kbpd × 7 / 1000 = MMbbl/week`) minus refinery runs and exports governs commercial crude stock changes (`WCESTUS1`) and Cushing tank levels (`W_EPC0_SAX_YCUOK_MBBL`).

---

## 4. CFTC Managed-Money Crowding (`COT Index 0–100`)

The **3-Year COT Index** normalizes Managed Money net positioning (`Long - Short`) as `% of Open Interest`:
$$\text{COT}_{t} = 100 \times \frac{\text{MM\%OI}_t - \min_{156w}(\text{MM\%OI})}{\max_{156w}(\text{MM\%OI}) - \min_{156w}(\text{MM\%OI})}$$
- **Brutal Honesty Rule:** Do *not* assume `COT >= 80` is a magical fade signal! Crowded positioning can persist for months during real physical deficits (*trend-following momentum*!). Always test `Short <= 20` vs `Long >= 80` with **strict PIT Monday-after-release alignment** and Welch `t`-tests — and report **null results** honestly when `p > 0.05`!

---

## 5. Technical Desk Interview Drills (Stage 2)

### Drill 1 (Constellation / Mercuria Gas Storage & Trading)
> *Q: "Your EIA gas-storage model has `12 Bcf` RMSE overall, yet your risk manager says it blows through VaR every January. Why?"*

**Worked Answer:** Heteroscedasticity between injection (`Apr–Oct`) and withdrawal (`Nov–Mar`) seasons. A pooled error estimate blends low-variance summer residuals with freeze-off/polar-vortex winter spikes. Replacing a global PI with **season-stratified Mondrian split-conformal intervals** (and regional HDD + freeze-off features) gives valid conditional coverage in *both* seasons.

### Drill 2 (Valero / Phillips 66 / Trafigura Products Desk)
> *Q: "A pipeline fire knocks offline 300 kbpd of PADD 3 refining capacity. What happens to WTI crude, RBOB/ULSD, and the `3:2:1` crack spread?"*

**Worked Answer:** Refinery crude demand drops immediately -> crude builds up in storage (bearish prompt WTI / wider contango). Simultaneously, refined product output drops -> RBOB and ULSD tighten (bullish products / stronger backwardation). Both legs push the **`3:2:1` crack spread violently higher**!

### Drill 3 (Quantitative Research — Anti-Lookahead)
> *Q: "In your weekly EIA crude nowcast using `WCRFPUS2` (production) and `WCRNTUS2` (net imports), what makes it a *contemporaneous balance check* rather than a pure pre-release tradable signal?"*

**Worked Answer:** Those exact same weekly `WPSR` series (`WCRFPUS2`, `WCRNTUS2`, `WPULEUS3`) are published **simultaneously** with `WCESTUS1` on Wednesday `10:30 AM ET`! To trade *prior* to Wednesday `10:30 ET`, you substitute **pre-release proxies**: API Tuesday `4:30 PM ET` estimates, lagged prior-week production/utilization, AIS tanker imports, and `3:2:1` crack/refinery outage news — never contemporaneous `WPSR` inputs!
