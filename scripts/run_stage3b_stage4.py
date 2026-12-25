"""Stage 3B (Real Options) & Stage 4 (Systematic Commodity Engine + CSCV/DSR/RC + Crisis Autopsies).

Respects compute tiers via ``PHYSQUANT_COMPUTE_TIER`` (local / colab / longleaf):
  - local:    20,000 LSMC paths, 10 CSCV blocks (252 splits), 1,000 bootstrap reps
  - colab:   150,000 LSMC paths, 16 CSCV blocks (12,870 splits), 5,000 bootstrap reps
  - longleaf: 250,000 LSMC paths, 16 CSCV blocks (12,870 splits), 10,000 bootstrap reps

Outputs:
  - ``outputs/reports/stage3b_stage4_summary.json``
  - ``outputs/figures/fig_07_gas_storage_real_options.png``
  - ``outputs/figures/fig_08_refinery_crack_swing.png``
  - ``outputs/figures/fig_09_systematic_backtest_and_cscv.png``
  - ``outputs/figures/fig_10_five_crisis_autopsies.png``
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import duckdb
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from physquant.config import Paths, get_compute_profile  # noqa: E402
from physquant.models.spreads import (  # noqa: E402
    cftc_crowding_metrics,
    crack_spread_321,
    seasonal_5y_zscore,
)
from physquant.options.gas_storage import (  # noqa: E402
    depleted_reservoir_preset,
    salt_cavern_preset,
    value_gas_storage_lsmc,
)
from physquant.options.refinery_crack import (  # noqa: E402
    RefinerySpec,
    refinery_greeks_crn,
    value_refinery_crack_swing,
)
from physquant.portfolio.engine import (  # noqa: E402
    crisis_autopsy_table,
    optimize_cvar95_weights,
    performance_summary,
    safe_daily_pct_returns,
    vol_target_backtest,
)
from physquant.validation.stats import (  # noqa: E402
    cscv_pbo,
    deflated_sharpe_ratio,
    whites_reality_check,
)

mpl.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
    }
)

NAVY = "#1B365D"
TEAL = "#0E7C7B"
RUST = "#C04B2D"
AMBER = "#D98A2B"
SLATE = "#5C6B7A"
PLUM = "#6D3B6E"


def _dt_ns(obj):
    return pd.to_datetime(obj).astype("datetime64[ns]")


def run_stage3b_gas_storage(
    con: duckdb.DuckDBPyConnection,
    profile,
    fig_dir: Path,
) -> dict:
    # Calibrate baseline Henry Hub seasonality & empirical volatility from live lake (2015-2026)
    hh_df = con.execute(
        "SELECT obs_date, value FROM fred_series WHERE series_id = 'DHHNGSP' ORDER BY obs_date"
    ).df()
    hh_df["obs_date"] = _dt_ns(hh_df["obs_date"])
    hh_recent = hh_df[(hh_df["obs_date"] >= "2018-01-01") & (hh_df["value"] > 0) & (hh_df["value"] <= 10.0)].copy()
    hh_recent["month"] = hh_recent["obs_date"].dt.month
    monthly_med = hh_recent.groupby("month")["value"].median()
    # Empirical annualized log-return vol (excluding Uri >$10 print)
    log_r = np.log(hh_recent["value"] / hh_recent["value"].shift(1)).dropna()
    emp_vol = float(np.clip(log_r.std(ddof=1) * np.sqrt(252.0), 0.35, 1.0))

    # Build 365-day stylized Apr 1 -> Mar 31 storage-year curve anchored to empirical monthly medians
    days = pd.date_range("2027-04-01", periods=profile.lsmc_steps, freq="D")
    base_curve = np.array([float(monthly_med.get(d.month, 3.0)) for d in days], dtype=float)
    # Mild seasonal smooth + realistic winter premium ($0.65/MMBtu Jan vs Apr)
    t_frac = np.linspace(0.0, 1.0, days.size)
    fwd_curve = 0.5 * base_curve + 0.5 * (float(np.mean(base_curve)) - 0.55 * np.cos(2.0 * np.pi * t_frac))
    # Cap paths cleanly for local dev speed while honoring full Longleaf/Colab budget
    n_paths = min(profile.lsmc_paths, 250_000)
    n_grid = 21 if profile.tier == "local" else 31

    salt = salt_cavern_preset("Gulf Coast Salt Cavern (1 Bcf)")
    depl = depleted_reservoir_preset("Appalachia Depleted Reservoir (1 Bcf)")

    salt_base = value_gas_storage_lsmc(
        salt, fwd_curve, kappa=4.0, sigma=emp_vol, n_paths=n_paths, n_grid=n_grid, seed=42
    )
    depl_base = value_gas_storage_lsmc(
        depl, fwd_curve, kappa=4.0, sigma=emp_vol, n_paths=n_paths, n_grid=n_grid, seed=42
    )

    # Volatility sweep (Vega profile): 0.25 -> 1.00 annualized vol
    vols = [0.25, 0.45, 0.65, 0.85, 1.05]
    sweep_paths = min(n_paths, 6_000 if profile.tier == "local" else 40_000)
    salt_sweep = []
    depl_sweep = []
    for v in vols:
        sv = value_gas_storage_lsmc(salt, fwd_curve, kappa=4.0, sigma=v, n_paths=sweep_paths, n_grid=19, seed=101)
        dv = value_gas_storage_lsmc(depl, fwd_curve, kappa=4.0, sigma=v, n_paths=sweep_paths, n_grid=19, seed=101)
        salt_sweep.append({"sigma": v, "intrinsic": sv.intrinsic_value, "total": sv.total_value_oos, "extrinsic": sv.extrinsic_value})
        depl_sweep.append({"sigma": v, "intrinsic": dv.intrinsic_value, "total": dv.total_value_oos, "extrinsic": dv.extrinsic_value})

    # Figure 7: Salt vs Depleted Intrinsic/Extrinsic + Vega Curve
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.1))
    ax = axes[0]
    names = ["Gulf Coast\nSalt Cavern (1 Bcf)", "Appalachia Depleted\nReservoir (1 Bcf)"]
    intr = [salt_base.intrinsic_value / 1e6, depl_base.intrinsic_value / 1e6]
    extr = [max(salt_base.extrinsic_value, 0.0) / 1e6, max(depl_base.extrinsic_value, 0.0) / 1e6]
    x = np.arange(2)
    b1 = ax.bar(x, intr, width=0.52, color=NAVY, label="Intrinsic Value (Deterministic DP)")
    b2 = ax.bar(x, extr, width=0.52, bottom=intr, color=TEAL, label="Extrinsic Optionality (OOS LSMC)")
    for i in range(2):
        tot = intr[i] + extr[i]
        ax.text(i, tot + 0.06, f"USD {tot:.2f}M\n({extr[i]/max(tot,1e-9)*100:.0f}% extrinsic)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    _ = (b1, b2)
    ax.set_ylim(0, max(intr[0] + extr[0], intr[1] + extr[1]) * 1.28)
    ax.set_xticks(x, names)
    ax.set_ylabel("Present Value (USD Millions)")
    ax.set_title(f"1-Bcf Gas Storage Value Decomposition\n(sigma={emp_vol*100:.0f}%, kappa=4.0, n={n_paths:,} OOS-split paths)")
    ax.legend(fontsize=8.2, loc="upper right")

    ax2 = axes[1]
    ax2.plot([r["sigma"] * 100 for r in salt_sweep], [r["extrinsic"] / 1e6 for r in salt_sweep], "o-", color=TEAL, lw=2.2, label="Salt Cavern Extrinsic (fast 20d wdr)")
    ax2.plot([r["sigma"] * 100 for r in depl_sweep], [r["extrinsic"] / 1e6 for r in depl_sweep], "s--", color=RUST, lw=2.0, label="Depleted Reservoir Extrinsic (slow 100d wdr)")
    ax2.set_xlabel("Annualized Spot Volatility (%)")
    ax2.set_ylabel("Extrinsic Option Value (USD Millions)")
    ax2.set_title("Storage Vega Asymmetry: Why High Deliverability\nCaptures Exponentially More Volatility")
    ax2.legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_07_gas_storage_real_options.png")
    plt.close(fig)

    return {
        "calibrated_emp_vol_excl_uri": emp_vol,
        "forward_curve_min_max": [float(fwd_curve.min()), float(fwd_curve.max())],
        "salt_cavern": asdict(salt_base),
        "depleted_reservoir": asdict(depl_base),
        "vol_sweep_salt": salt_sweep,
        "vol_sweep_depleted": depl_sweep,
    }


def run_stage3b_refinery_crack(
    con: duckdb.DuckDBPyConnection,
    profile,
    fig_dir: Path,
) -> dict:
    fred = con.execute(
        "SELECT series_id, obs_date, value FROM fred_series WHERE series_id IN ('DCOILWTICO','DGASNYH','DDFUELNYH')"
    ).df()
    fred["obs_date"] = _dt_ns(fred["obs_date"])
    wide = fred.pivot_table(index="obs_date", columns="series_id", values="value", aggfunc="last").dropna()
    cr = crack_spread_321(wide["DCOILWTICO"], wide["DGASNYH"], wide["DDFUELNYH"])
    cr_recent = cr[cr.index >= "2018-01-01"]
    mean_cr = float(cr_recent.median())
    emp_sigma_usd = float(cr_recent.diff().dropna().std(ddof=1) * np.sqrt(252.0))

    # 365-day stylized crack curve anchored to historical median with summer driving hump
    days = np.linspace(0.0, 1.0, profile.lsmc_steps)
    fwd_crack = mean_cr + 4.5 * np.sin(2.0 * np.pi * days)
    spec = RefinerySpec(name="100 kbpd Gulf Coast 3:2:1 Refinery", op_cost_per_bbl=12.0, fixed_cost_per_day=250_000.0)
    n_paths = min(profile.lsmc_paths, 120_000) if profile.tier != "local" else 10_000

    base = value_refinery_crack_swing(spec, fwd_crack, kappa=3.0, sigma_usd=emp_sigma_usd, n_paths=n_paths, seed=42)
    greeks = refinery_greeks_crn(
        spec, fwd_crack, kappa=3.0, sigma_usd=emp_sigma_usd, n_paths=min(n_paths, 8_000 if profile.tier == "local" else 40_000), seed=42
    )

    # Crack-level payoff curve showing convexity (call-like real-option kink around breakeven!)
    levels = [4.0, 10.0, 16.0, 22.0, 28.0, 36.0]
    curve_rows = []
    sw_p = min(n_paths, 4_000 if profile.tier == "local" else 20_000)
    for lvl in levels:
        f_sh = np.full(profile.lsmc_steps, lvl)
        rv = value_refinery_crack_swing(spec, f_sh, kappa=3.0, sigma_usd=emp_sigma_usd, n_paths=sw_p, seed=77)
        curve_rows.append(
            {
                "crack_level_usd_bbl": lvl,
                "intrinsic_m": rv.intrinsic_usd / 1e6,
                "total_oos_m": rv.total_oos_usd / 1e6,
                "extrinsic_m": rv.extrinsic_usd / 1e6,
                "mean_util": rv.mean_utilization,
            }
        )

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    ax = axes[0]
    lv = [r["crack_level_usd_bbl"] for r in curve_rows]
    ax.plot(lv, [r["intrinsic_m"] for r in curve_rows], "s--", color=NAVY, lw=2.0, label="Intrinsic Value (Static DP)")
    ax.plot(lv, [r["total_oos_m"] for r in curve_rows], "o-", color=TEAL, lw=2.3, label="Total OOS LSMC Value (Swing Option)")
    ax.axvline(spec.op_cost_per_bbl, color=RUST, ls=":", lw=1.4, label=f"Variable op-cost (USD {spec.op_cost_per_bbl:.0f}/bbl)")
    ax.axhline(0.0, color=SLATE, lw=0.8)
    ax.set_xlabel("Flat Forward 3:2:1 Crack Level (USD/bbl)")
    ax.set_ylabel("Annual Asset PV (USD Millions)")
    ax.set_title("100 kbpd Refinery Real-Option Payoff\n(Switching-Cost Shutdown/Restart Convexity)")
    ax.legend(fontsize=8.0)

    ax2 = axes[1]
    ax2.bar(lv, [r["extrinsic_m"] for r in curve_rows], width=3.5, color=AMBER, alpha=0.9, label="Extrinsic Time Value (USD M)")
    ax2b = ax2.twinx()
    ax2b.plot(lv, [r["mean_util"] * 100.0 for r in curve_rows], "o-", color=NAVY, lw=2.0, label="Mean Optimal Utilization (%)")
    ax2.set_xlabel("Flat Forward 3:2:1 Crack Level (USD/bbl)")
    ax2.set_ylabel("Extrinsic Option Value (USD Millions)", color=AMBER)
    ax2b.set_ylabel("Optimal Utilization (%)", color=NAVY)
    ax2b.spines["top"].set_visible(False)
    ax2.set_title(
        f"Extrinsic Value Peaks Near Operating Breakeven\n(Base Delta=USD {greeks['delta_usd_per_1bbl_crack']/1e6:.1f}M/bbl, "
        f"Vega=USD {greeks['vega_usd_per_1usd_vol']/1e6:.2f}M)"
    )
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2b.get_legend_handles_labels()
    ax2.set_ylim(0, max(r["extrinsic_m"] for r in curve_rows) * 1.24)
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_08_refinery_crack_swing.png")
    plt.close(fig)

    return {
        "calibrated_median_crack_2018_2026": mean_cr,
        "calibrated_ann_crack_vol_usd": emp_sigma_usd,
        "base_valuation": asdict(base),
        "greeks_crn": greeks,
        "crack_level_sweep": curve_rows,
    }


def run_stage4_systematic_portfolio(
    con: duckdb.DuckDBPyConnection,
    profile,
    fig_dir: Path,
) -> dict:
    # Load daily futures closes (explicitly flagged unadjusted Yahoo front-month!)
    yf = con.execute("SELECT ticker, trade_date, close FROM yahoo_futures_unadj").df()
    yf["trade_date"] = _dt_ns(yf["trade_date"])
    close = yf.pivot_table(index="trade_date", columns="ticker", values="close", aggfunc="last").sort_index()
    close = close.loc["2006-06-01":].ffill()
    rets = safe_daily_pct_returns(close)

    # EFFR collateral risk-free yield
    effr = con.execute("SELECT obs_date, value FROM fred_series WHERE series_id = 'EFFR'").df()
    effr["obs_date"] = _dt_ns(effr["obs_date"])
    rf_daily = (effr.set_index("obs_date")["value"].sort_index() / 100.0 / 252.0).reindex(close.index).ffill().fillna(0.0)

    # FRED spot series for crack spread + macro signals
    fred = con.execute(
        "SELECT series_id, obs_date, value FROM fred_series WHERE series_id IN ('DCOILWTICO','DGASNYH','DDFUELNYH','DFII10','DTWEXBGS')"
    ).df()
    fred["obs_date"] = _dt_ns(fred["obs_date"])
    fw = fred.pivot_table(index="obs_date", columns="series_id", values="value", aggfunc="last").sort_index().ffill()

    idx = close.index

    # 1. StorageDeficit_NG (EIA NGS strictly PIT via tradable_date!)
    ngs = con.execute("SELECT observation_date, tradable_date, lower48_bcf FROM eia_ngs ORDER BY observation_date").df()
    ngs["observation_date"] = _dt_ns(ngs["observation_date"])
    ngs["tradable_date"] = _dt_ns(ngs["tradable_date"])
    z_ng = seasonal_5y_zscore(ngs, "observation_date", "lower48_bcf", window_years=5, min_years=4, min_obs=10)
    ng_sig_df = pd.DataFrame({"tradable_date": ngs["tradable_date"], "sig": -np.clip(z_ng["z_5y"].fillna(0.0), -2.5, 2.5) / 2.5})
    sig_ng_stor = ng_sig_df.drop_duplicates("tradable_date").set_index("tradable_date")["sig"].reindex(idx, method="ffill").fillna(0.0)

    # 2. StorageDeficit_CL (EIA WPSR Cushing strictly PIT via tradable_date!)
    wpsr = con.execute(
        "SELECT period, tradable_date, value FROM eia_wpsr WHERE series_id = 'W_EPC0_SAX_YCUOK_MBBL' ORDER BY period"
    ).df()
    wpsr["period"] = _dt_ns(wpsr["period"])
    wpsr["tradable_date"] = _dt_ns(wpsr["tradable_date"])
    z_cl = seasonal_5y_zscore(wpsr, "period", "value", window_years=5, min_years=4, min_obs=10)
    cl_sig_df = pd.DataFrame({"tradable_date": wpsr["tradable_date"], "sig": -np.clip(z_cl["z_5y"].fillna(0.0), -2.5, 2.5) / 2.5})
    sig_cl_stor = cl_sig_df.drop_duplicates("tradable_date").set_index("tradable_date")["sig"].reindex(idx, method="ffill").fillna(0.0)

    # 3. COT_Momentum (equal-weighted WTI + Gold + Copper Managed Money 3Y crowding momentum!)
    cot = con.execute("SELECT asset_key, tradable_date, open_interest, prod_merc_long, prod_merc_short, m_money_long, m_money_short FROM cftc_disagg").df()
    cot["tradable_date"] = _dt_ns(cot["tradable_date"])
    cot_bt_parts = []
    for key, tkr in [("WTI_NYMEX", "CL=F"), ("GOLD_COMEX", "GC=F"), ("COPPER_COMEX", "HG=F")]:
        sub = cot[cot["asset_key"] == key].sort_values("tradable_date").reset_index(drop=True)
        sub = cftc_crowding_metrics(sub, lookback_weeks=156, min_periods=52)
        s = (sub.set_index("tradable_date")["mm_cot_index_100"] - 50.0) / 50.0
        s = s.groupby(level=0).last().reindex(idx, method="ffill").fillna(0.0)
        cot_bt_parts.append(vol_target_backtest(s, rets[tkr], rf_daily=rf_daily, target_ann_vol=0.10)["net_excess"])
    ret_cot = pd.concat(cot_bt_parts, axis=1).mean(axis=1)

    # 4. Crack_MeanRev (252d rolling Z-score mean-reversion on 3:2:1 crack proxy: RBOB+ULSD vs WTI)
    cr_spot = crack_spread_321(fw["DCOILWTICO"], fw["DGASNYH"], fw["DDFUELNYH"]).dropna()
    cr_z = ((cr_spot - cr_spot.rolling(252, min_periods=120).mean()) / cr_spot.rolling(252, min_periods=120).std()).reindex(idx).ffill().fillna(0.0)
    # Long synthetic crack when cheap (z < -1), short when rich (z > +1)
    crack_ret = (2.0 * rets["RB=F"] + rets["HO=F"] - 3.0 * rets["CL=F"]) / 3.0
    sig_crack = -np.clip(cr_z, -2.5, 2.5) / 2.5
    bt_crack = vol_target_backtest(sig_crack, crack_ret, rf_daily=rf_daily, target_ann_vol=0.10)

    # 5. Weather_AO_NG (winter Nov-Mar AO blocking tilt: short-term 5d AO avg <= -0.5 -> long NG)
    tele = con.execute("SELECT obs_date, tradable_date, ao FROM noaa_teleconnections_daily").df()
    tele["tradable_date"] = _dt_ns(tele["tradable_date"])
    ao_s = tele.drop_duplicates("tradable_date").set_index("tradable_date")["ao"].sort_index().rolling(5, min_periods=1).mean()
    ao_s = ao_s.reindex(idx, method="ffill").fillna(0.0)
    is_win = idx.month.isin([11, 12, 1, 2, 3]).astype(float)
    sig_ao = (-np.clip(ao_s, -2.0, 2.0) / 2.0) * is_win

    # 6. Metals_Macro (Gold long when 60d real yield falling + USD falling; Copper long when USD falling)
    d_usd = fw["DTWEXBGS"].pct_change(60).reindex(idx).ffill().fillna(0.0)
    d_ry = fw["DFII10"].diff(60).reindex(idx).ffill().fillna(0.0)
    sig_gc = -np.sign(d_ry + 5.0 * d_usd)
    sig_hg = -np.sign(d_usd)
    bt_gc = vol_target_backtest(sig_gc, rets["GC=F"], rf_daily=rf_daily, target_ann_vol=0.10)
    bt_hg = vol_target_backtest(sig_hg, rets["HG=F"], rf_daily=rf_daily, target_ann_vol=0.10)
    ret_metals = 0.5 * (bt_gc["net_excess"] + bt_hg["net_excess"])

    bt_ng_stor = vol_target_backtest(sig_ng_stor, rets["NG=F"], rf_daily=rf_daily, target_ann_vol=0.10)
    bt_cl_stor = vol_target_backtest(sig_cl_stor, rets["CL=F"], rf_daily=rf_daily, target_ann_vol=0.10)
    bt_ao_ng = vol_target_backtest(sig_ao, rets["NG=F"], rf_daily=rf_daily, target_ann_vol=0.10)

    sleeves = pd.DataFrame(
        {
            "StorageDeficit_NG": bt_ng_stor["net_excess"],
            "StorageDeficit_CL": bt_cl_stor["net_excess"],
            "COT_Momentum": ret_cot,
            "Crack_MeanRev": bt_crack["net_excess"],
            "Weather_AO_NG": bt_ao_ng["net_excess"],
            "Metals_Macro": ret_metals,
        }
    ).loc["2007-06-01":].fillna(0.0)

    # Equal-Weight Ensemble (zero lookahead)
    ew_ret = sleeves.mean(axis=1)

    # Rolling Quarterly CVaR-95 QP Ensemble (strictly trailing 252d window!)
    rebal_every = 63
    cvar_ret = pd.Series(0.0, index=sleeves.index)
    w_curr = np.full(sleeves.shape[1], 1.0 / sleeves.shape[1])
    arr = sleeves.to_numpy(dtype=float)
    w_hist = []
    for t in range(len(sleeves)):
        if t >= 252 and (t - 252) % rebal_every == 0:
            w_curr = optimize_cvar95_weights(arr[t - 252 : t], alpha=0.95, max_weight=0.40, prev_weights=w_curr)
            w_hist.append({"date": str(sleeves.index[t].date()), "weights": dict(zip(sleeves.columns, [round(float(x), 3) for x in w_curr], strict=False))})
        cvar_ret.iloc[t] = float(np.dot(w_curr, arr[t]))

    # Passive benchmarks for brutal honesty
    ew_comm_bh = rets[["CL=F", "NG=F", "RB=F", "HO=F", "HG=F", "GC=F"]].loc[sleeves.index].mean(axis=1).fillna(0.0)

    all_excess = sleeves.copy()
    all_excess["Ensemble_EW"] = ew_ret
    all_excess["Ensemble_CVaR95"] = cvar_ret
    all_excess["Passive_6Cmdty"] = ew_comm_bh

    rf_sub = rf_daily.reindex(sleeves.index).fillna(0.0)
    scorecard = {
        col: performance_summary(all_excess[col], total_returns=all_excess[col] + rf_sub)
        for col in all_excess.columns
    }

    # Anti-Overfitting Validation Suite across parameter grid (12 trend/carry/reversal configs -> genuine M!)
    grid_rets = []
    for look in [20, 40, 60, 120]:
        for tkr in ["CL=F", "HG=F", "GC=F"]:
            mom_sig = np.sign(close[tkr].pct_change(look)).fillna(0.0)
            grid_rets.append(vol_target_backtest(mom_sig, rets[tkr], rf_daily=rf_daily)["net_excess"].reindex(sleeves.index).fillna(0.0).to_numpy())
    # Combine sleeves + 12 grid configs -> M = 18 strategy configurations tested
    M_mat = np.column_stack([sleeves.to_numpy(), *grid_rets])

    pbo_blocks = profile.cscv_blocks
    pbo_res = cscv_pbo(M_mat, n_blocks=pbo_blocks)
    rc_res = whites_reality_check(M_mat, n_boot=profile.bootstrap_reps, avg_block_len=10.0, seed=42)
    sharpe_across_m = np.array([performance_summary(pd.Series(M_mat[:, j]))["sharpe_excess"] for j in range(M_mat.shape[1])])
    dsr_cvar = deflated_sharpe_ratio(
        cvar_ret.to_numpy(), n_trials=M_mat.shape[1], var_trial_sharpes=float(np.var(sharpe_across_m, ddof=1))
    )
    dsr_ew = deflated_sharpe_ratio(
        ew_ret.to_numpy(), n_trials=M_mat.shape[1], var_trial_sharpes=float(np.var(sharpe_across_m, ddof=1))
    )

    # 5 Crisis Autopsies
    crises = crisis_autopsy_table(all_excess[["Ensemble_EW", "Ensemble_CVaR95", "Passive_6Cmdty", "COT_Momentum", "Crack_MeanRev", "Metals_Macro"]])

    # Figure 9: Equity Curves + Drawdowns + CSCV Summary
    fig, axes = plt.subplots(2, 1, figsize=(12.8, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.55, 1.0]})
    ax = axes[0]
    for col, color, lw, ls in [
        ("Ensemble_CVaR95", NAVY, 2.2, "-"),
        ("Ensemble_EW", TEAL, 1.8, "-"),
        ("Passive_6Cmdty", SLATE, 1.3, "--"),
        ("Metals_Macro", AMBER, 1.1, ":"),
        ("COT_Momentum", PLUM, 1.1, ":"),
    ]:
        eq = np.cumprod(1.0 + all_excess[col].to_numpy())
        sr = scorecard[col]["sharpe_excess"]
        ax.plot(all_excess.index, eq, color=color, lw=lw, ls=ls, label=f"{col} (SR={sr:.2f})")
    ax.set_title(
        f"Systematic Physical Commodities Engine (Excess Return, Net of Almgren-Chriss Costs, 2007-2026)\n"
        f"CSCV PBO={pbo_res['pbo']*100:.1f}% ({pbo_res['n_splits']} splits) | DSR(CVaR)={dsr_cvar['dsr']:.2f} | "
        f"Reality Check p={rc_res['p_value']:.3f} | *Caveat: Yahoo M1 includes roll jumps*",
        fontsize=9.6,
    )
    ax.set_ylabel("Growth of USD 1 (Excess)")
    ax.set_yscale("log")
    ax.legend(loc="upper left", fontsize=8.0, ncol=2)

    ax2 = axes[1]
    for col, color, lw in [("Ensemble_CVaR95", NAVY, 1.8), ("Ensemble_EW", TEAL, 1.3), ("Passive_6Cmdty", RUST, 1.1)]:
        eq = np.cumprod(1.0 + all_excess[col].to_numpy())
        dd = (eq / np.maximum.accumulate(eq) - 1.0) * 100.0
        ax2.plot(all_excess.index, dd, color=color, lw=lw, label=f"{col} (MDD={dd.min():.1f}%)")
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.legend(loc="lower left", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_09_systematic_backtest_and_cscv.png")
    plt.close(fig)

    # Figure 10: 5 Crisis Autopsies Heatmap-style Grouped Bar Chart
    c_names = list(crises.keys())
    fig, ax = plt.subplots(figsize=(12.6, 5.2))
    x = np.arange(len(c_names))
    w = 0.26
    for j, (strat, colr) in enumerate([("Ensemble_CVaR95", NAVY), ("Ensemble_EW", TEAL), ("Passive_6Cmdty", RUST)]):
        vals = [crises[cn].get(strat, {}).get("cum_return_pct", 0.0) for cn in c_names]
        bars = ax.bar(x + (j - 1) * w, vals, width=w, color=colr, label=strat, alpha=0.92)
        for b, v in zip(bars, vals, strict=False):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + (1.2 if v >= 0 else -1.5),
                f"{v:+.0f}%",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=7.6,
            )
    ax.axhline(0.0, color="black", lw=0.9)
    ax.margins(y=0.22)
    ax.set_xticks(x, [cn.replace(" & ", "\n& ") for cn in c_names], fontsize=8.8)
    ax.set_ylabel("Cumulative Excess Return (%)")
    ax.set_title("Five Physical Commodity Crisis Autopsies: Ensemble vs Passive 6-Commodity Basket")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_10_five_crisis_autopsies.png")
    plt.close(fig)

    return {
        "caveat": "Yahoo continuous front-month includes expiry roll jumps; replace with LSEG/Datastream active-contract rolls once approved.",
        "scorecard": scorecard,
        "validation": {
            "n_configs_tested": int(M_mat.shape[1]),
            "cscv_pbo": pbo_res,
            "whites_reality_check": rc_res,
            "dsr_cvar95": dsr_cvar,
            "dsr_ew": dsr_ew,
        },
        "crisis_autopsies": crises,
        "latest_cvar_weights": w_hist[-1] if w_hist else None,
    }


def main() -> None:
    p = Paths()
    p.ensure()
    profile = get_compute_profile()
    print(f"[Stage 3B-4] Running compute tier: {profile.tier} | {profile}")
    con = duckdb.connect(str(p.lake_db), read_only=True)
    try:
        summary = {
            "compute_tier": profile.tier,
            "stage_3b_gas_storage": run_stage3b_gas_storage(con, profile, p.figures),
            "stage_3b_refinery_crack": run_stage3b_refinery_crack(con, profile, p.figures),
            "stage_4_systematic": run_stage4_systematic_portfolio(con, profile, p.figures),
        }
    finally:
        con.close()

    out_path = p.reports / "stage3b_stage4_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Saved summary -> {out_path}")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
