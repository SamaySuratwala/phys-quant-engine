# Field Manual — Chapter 0: Data Hygiene, Point-in-Time Release Clocks, and Institutional Data Architecture

> **Desk Reality:** On a physical energy or metals desk, **90% of backtest blowups happen before the first regression runs.** Either you traded Friday's EIA week-ending storage number *before* Thursday 10:30 AM ET, you stitched front-month futures without roll adjustment (inventing fake `-20%` crashes in contango), or you mixed a Bloomberg/WRDS licensed table into a public repo. Chapter 0 makes all three impossible by construction.

---

## 1. The Three-Timestamp Contract (`observation_date`, `available_at_utc`, `tradable_date`)

Every non-market row entering `physquant.duckdb` carries three distinct timestamps implemented in `src/physquant/clock.py`:

| Dataset | Physical Window (`observation_date`) | Release Rule (`available_at_utc`) | Holiday Shift | Earliest NYMEX Settlement (`tradable_date`) |
|---|---|---|---|---|
| **EIA Weekly Natural Gas Storage (`NGS`)** | Week ending **Friday** | Next **Thursday 10:30 AM ET** (DST-aware `America/New_York` -> UTC) | If Thu is a US federal holiday (Thanksgiving, Christmas, Juneteenth), shifts *earlier* to **Wednesday 12:00 PM ET** | Same day close (`10:30 ET < 14:30 ET` cutoff) |
| **EIA Weekly Petroleum Status Report (`WPSR`)** | Week ending **Friday** | Next **Wednesday 10:30 AM ET** | If Mon/Tue/Wed is a federal holiday (MLK, Memorial, Labor, etc.), shifts *later* to **Thursday 11:00 AM ET** | Same day close (`10:30/11:00 ET < 14:30 ET`) |
| **CFTC Disaggregated COT** | Open interest as of **Tuesday close** | Next **Friday 3:30 PM ET** | Rolls to next business day `15:30 ET` | **Monday close** (or **Tuesday** if Mon is a holiday), because `15:30 ET > 14:30 ET` NYMEX close! |
| **NOAA CPC Daily Pop-Weighted HDD/CDD** | Gas-day `t` realized temps | Morning of `t + 1` at **08:00 AM ET** | None | `t + 1` settlement (Note: real desks trade *forecast* revisions from GFS/ECMWF/GEFS 1–15d ahead of realized HDDs — keep that honesty front and center!) |
| **World Bank Pink Sheet** | Calendar month `M` average | **2nd business day of `M + 1`, 12:00 ET** | Skips federal holidays | That 2nd business day close |
| **FRED Daily Market Series** | Market date `t` | Next business day `16:30 ET` (conservative buffer for delayed series) | Skips federal holidays | Following business day |

### Why DST Matters (Common Amateur Bug)
Hardcoding `UTC - 5` is **wrong** for 8 months of the year (March–November in EDT, UTC-4). Using `ZoneInfo("America/New_York")` ensures `10:30 AM ET` maps to `14:30 UTC` in July and `15:30 UTC` in January.

### What Happens If You Ignore Release Lags? (Backtest Autopsy)
Suppose you compute the EIA storage-deficit signal:
$$Z_t^{\text{storage}} = \frac{S_t - \mu_{5\text{Y}}(w(t))}{\sigma_{5\text{Y}}(w(t))}$$
If you join `S_t` onto **Friday** (`observation_date`) instead of **Thursday 10:30 AM ET** (`tradable_date`), your backtest shorts Henry Hub on Friday *before* a shockingly bearish Monday–Thursday warm spell and *before* the market sees the Thursday report. In natural gas, that 6-day peek alone routinely adds **+0.8 to +1.5 fake Sharpe ratio** that evaporates live on day 1.

---

## 2. Continuous Futures vs. True Term Structure (Honest Public-vs-Institutional Gap)

Yahoo Finance (`CL=F`, `NG=F`, `RB=F`, `HO=F`, `HG=F`, ...) gives **unadjusted continuous front-month settlements**. Why is that dangerous if used naively?

1. **Roll Jump Artifact:** On contract expiry day, `CL_M1` (say `\$70.00`) expires and the ticker jumps to `CL_M2` (say `\$71.20` in contango). A naive log-return $\ln(F_{t} / F_{t-1})$ records a fake **+1.70% return** you never earned!
   - **Fix for Futures P&L:** You *must* track total excess return as:
     $$r_{t}^{\text{excess}} = \frac{F_{t}^{\text{held}} - F_{t-1}^{\text{held}}}{F_{t-1}^{\text{held}}}$$
     where both numerator and denominator come from the **same contract expiry**, plus collateral T-bill yield (`EFFR`) for fully collateralized total return.
2. **No Back-Month Tenors (`M2..M36`):** Free public Yahoo feeds do not give the full forward curve `F(t, T_1), F(t, T_2), ..., F(t, T_36)`. Without at least `M1..M12`:
   - You **cannot** measure true convenience yield $\delta(t)$ or the Henry Hub winter/summer widow-maker spread (`March H` minus `April J`) directly from Yahoo alone.
   - **That is exactly why `physquant` has `adapters/institutional.py`:** when you pull `M1..M36` curves from **UNC's Bloomberg Terminals** or **WRDS LSEG/Datastream**, Stage 1 upgrades seamlessly from spot-vs-front-month proxy mode to full 36-tenor Schwartz–Smith Kalman-MLE curves!

---

## 3. UNC Chapel Hill + WRDS Institutional Data Pull Checklist

All exports go ONLY into `.gitignore`'d subdirectories under `data/raw/institutional/`. Zero licensed files are ever committed.

| Priority | Source | Where at UNC | Exact Data to Pull | Adapter Folder |
|---:|---|---|---|---|
| **1 (Highest EV)** | **Bloomberg Terminal** | Kenan-Flagler PNC Capital Markets Lab **or** general campus Bloomberg terminal hardware | Daily settlements `M1..M36` (2005–2026) for `CL`, `CO` (Brent), `NG`, `RB`, `HO`, `HG`, `LME` Alum/Copper, `TTF`, `JKM`; physical basis spreads (`WTI Midland`, `MEH`, `WCS`, `Waha`, `Algonquin`, `Houston Ship Channel`) | `data/raw/institutional/bloomberg/` |
| **2** | **WRDS -> LSEG / Datastream** | WRDS portal (check module access) | Global commodity spot + continuous futures `M1/M2/M3/M6/M12` (oil, gas, coal, base metals, freight proxies) | `data/raw/institutional/datastream/` |
| **3** | **WRDS -> OptionMetrics** | WRDS portal | Standardized implied-vol surfaces (`delta` `10..90`, `days` `30..365`) for `USO`, `UNG`, `XLE`, `GLD`, `SLV`, `COPX` | `data/raw/institutional/optionmetrics/` |
| **4** | **WRDS -> RavenPack** | WRDS portal | Energy/metals news-shock & supply-outage sentiment with UTC timestamps (`timestamp_utc`) | `data/raw/institutional/ravenpack/` |
| **5** | **WRDS -> Compustat** | WRDS portal | Quarterly E&P / refiner / miner inventories (`invtq`), `capxy`, debt, with strict **PIT `rdq` release date** | `data/raw/institutional/compustat/` |
| **Ask Librarian** | **Platts / Argus / PointLogic / BNEF / LSEG Workspace / Kpler** | `guides.lib.unc.edu` / Business Reference Librarian | Check if UNC holds campus seats for physical price assessments, LNG cargo AIS, or gas pipeline flows | Custom CSV export |

> **Current Live Status (Gen 5.2):** The 35-API primary data stack (`EIA`, `CFTC`, `NOAA`, `FRED`, `GIE`, `ENTSO-E`, `RTE`, `ERCOT`, `MISO`, `ISO-NE`, `PJM`, `Fingrid`, `ESIOS`, `CDS ERA5`, `USDA`, `UN Comtrade`, `AIS`, etc.) is active locally with out-of-tree secrets. Remaining external institutional unlocks are **UNC Longleaf HPC (`#526858`)**, **LSEG Workspace / Datastream (`M1–M36` curves)**, and **Terna Italy (`waiting`)** — see `docs/UNC_HPC_AND_CURVES_PLAYBOOK.md`.

---

## 4. Technical Desk Interview Drills (Stage 0)

### Drill 1 (Citadel Commodities / Vitol Quant Screen)
> *Q: "Your analyst hands you a backtest using CFTC Managed Money net length to trade WTI crude daily. It shows a 2.1 Sharpe ratio. What are the first three timestamps you check?"*

**Worked Answer:**
1. **`report_date` vs `release_date`:** CFTC measures Tuesday close positions and releases Friday `15:30 ET` — a **3-day lag**. Merging on Tuesday gives massive lookahead.
2. **Release time vs settlement time:** Friday `15:30 ET` is *after* NYMEX `14:30 ET` crude settlement. Even merging on Friday close leaks information; the earliest executable settlement is **Monday close** (Tuesday after a Monday holiday).
3. **Price series roll alignment:** Confirm Monday's signal trades next-day P&L computed inside the *same* contract month (or roll-adjusted excess return), not across an unadjusted front-month expiry jump.

### Drill 2 (Physical NatGas Desk — Mercuria / Trafigura / Constellation)
> *Q: "Why does Thanksgiving week break a naive `date + 6 days` lag rule for EIA Natural Gas Storage?"*

**Worked Answer:**
Standard release is Thursday `10:30 AM ET` (`week_ending_friday + 6`). When Thursday is a federal holiday (Thanksgiving, Christmas, Juneteenth), EIA **pulls the release forward** to **Wednesday at 12:00 PM ET** — the *opposite* direction of WPSR crude, which *pushes backward* to Thursday `11:00 AM ET` after a Monday holiday (MLK, Memorial, Labor Day). Hardcoding a fixed shift misses both directions.

### Drill 3 (Risk / Compliance)
> *Q: "You built a gas-storage model using NOAA realized HDDs from yesterday. Why is that still optimistic compared to a live trading desk?"*

**Worked Answer:**
Realized HDDs tell you what *already* happened yesterday. On a live Henry Hub desk, price discovery happens on the **1–15 day ECMWF / GFS / GEFS forecast run revisions** (00Z/06Z/12Z/18Z cycles), especially shifts in the 11–15 day forecast window. A model using yesterday's realized HDDs is valid for **storage-injection nowcasting** (predicting Thursday's EIA print) *after* the gas week ends, not as a surprise weather signal before the market sees the ensemble forecast.
