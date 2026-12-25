"""Gen 2 'Beyond-THS' Physical Commodities Analytics Runner.

Runs four unified public-tier research engines (100% reproducible from DuckDB lake):
  1. **Cross-Commodity Kuramoto Phase-Coupling & FFT Surrogate Null**
     (`CL=F, BZ=F, RB=F, HO=F, NG=F, HG=F, GC=F` — uniting Kuramoto v3 inside this engine!)
  2. **Power-Gas Linkage & US Export Balances (`eia_grid_daily` + `eia_lng_exports` + `eia_wpsr`)**
     - Coal-to-gas switching, Wind+Solar displacement elasticity (Newey-West HAC),
       Battery storage ramp (`BAT` MWh 2021->2026), and LNG export surge (`2016->2026`).
  3. **Gas Storage Dynamic Delta-Hedging P&L, Uri Jump Stress & CRN Greeks**
     (`Delta`, `Gamma`, `Vega`, `Theta`, analytical continuation-polynomial delta hedging,
      realized vs implied vol mismatch, and Poisson spike-jump risk).
  4. **Stage 4 Portfolio Frontier & Fixed Turnover Diagnostics**
     (`Equal Weight` vs `InvVol` vs `HRP` vs `Pure Min-CVaR95` vs `Mean-CVaR95` vs
      `Kuramoto-R(t) Risk-Gated EW` — honestly fixing the min-tail-risk trap!).

Outputs (all public-tier):
  - ``outputs/reports/gen2_summary.json``
  - ``outputs/figures/fig_11_kuramoto_commodity_coupling.png``
  - ``outputs/figures/fig_12_power_gas_and_lng_exports.png``
  - ``outputs/figures/fig_13_storage_delta_hedging_pnl.png``
  - ``outputs/figures/fig_14_portfolio_frontier_and_basis.png``
"""

from __future__ import annotations

import json
import sys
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
from physquant.models.basis_carry import spot_m1_basis_panel  # noqa: E402
from physquant.models.phase_coupling import (  # noqa: E402
    extract_causal_commodity_phase,
    kuramoto_risk_scale,
    order_parameter_series,
    phase_randomized_surrogate_test,
    plv_matrix,
    rolling_adaptive_coupling,
)
from physquant.models.power_spark import (  # noqa: E402
    build_daily_grid_panel,
    estimate_renewable_gas_displacement,
)
from physquant.models.spreads import (  # noqa: E402
    cftc_crowding_metrics,
    crack_spread_321,
    seasonal_5y_zscore,
)
from physquant.options.gas_storage import (  # noqa: E402
    backtest_storage_delta_hedge,
    gas_storage_greeks_crn,
    salt_cavern_preset,
)
from physquant.portfolio.engine import (  # noqa: E402
    optimize_cvar95_weights,
    optimize_hrp_weights,
    optimize_inv_vol_weights,
    performance_summary,
    safe_daily_pct_returns,
    vol_target_backtest,
)

mpl.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 9.3,
        "axes.titlesize": 10.6,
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


def run_kuramoto_cross_commodity(rets: pd.DataFrame, fig_dir: Path) -> tuple[dict, pd.Series]:
    tickers = ["CL=F", "BZ=F", "RB=F", "HO=F", "NG=F", "HG=F", "GC=F"]
    sub = rets[tickers].loc["2007-01-01":].dropna(how="all").fillna(0.0)
    ph = extract_causal_commodity_phase(sub)
    r_s = order_parameter_series(ph)
    r_sm = r_s.rolling(63, min_periods=21).mean()
    adapt = rolling_adaptive_coupling(ph, window=63, step=21, ridge_alpha=2e-2)
    surr = phase_randomized_surrogate_test(sub, float(r_s.mean()), n_surrogates=120, seed=42)
    plv_calm = plv_matrix(ph.loc["2017-01-01":"2019-12-31"].to_numpy().T)
    plv_2020 = plv_matrix(ph.loc["2020-02-01":"2020-06-30"].to_numpy().T)
    plv_2022 = plv_matrix(ph.loc["2022-01-01":"2022-12-31"].to_numpy().T)

    # Regime averages
    regimes = {}
    for label, s, e in [
        ("2008 GFC", "2008-07-01", "2009-03-31"),
        ("2014-16 Oil Glut", "2014-06-01", "2016-02-29"),
        ("2017-19 Calm", "2017-01-01", "2019-12-31"),
        ("2020 COVID", "2020-02-01", "2020-06-30"),
        ("2022 Gas Shock", "2022-01-01", "2022-12-31"),
        ("2025-26 Tight Ref", "2025-01-01", "2026-12-24"),
    ]:
        seg = r_s.loc[s:e]
        if len(seg):
            regimes[label] = {"mean_R": float(seg.mean()), "p95_R": float(seg.quantile(0.95))}

    off = ~np.eye(len(tickers), dtype=bool)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.55, 1.0]})
    ax = axes[0]
    ax.plot(r_sm.index, r_sm, color=NAVY, lw=1.6, label="Cross-Commodity R(t) (63d mean)")
    ax.axhline(surr["surrogate_p95_R"], color=RUST, ls="--", lw=1.2, label=f"FFT Surrogate 95th pct ({surr['surrogate_p95_R']:.2f})")
    ax.axhline(surr["surrogate_mean_R"], color=SLATE, ls=":", lw=1.0, label=f"Independent Null Mean ({surr['surrogate_mean_R']:.2f})")
    for lbl, s, e in [("08", "2008-07-01", "2009-03-31"), ("20", "2020-02-01", "2020-06-30"), ("22", "2022-01-01", "2022-12-31")]:
        ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=AMBER, alpha=0.18)
        _ = lbl
    ax.set_ylabel("Kuramoto Order Parameter R(t)")
    ax.set_ylim(0.15, 0.98)
    ax.set_title(
        f"Physical Complex Phase Synchronization (7 Commodities, 2008-2026)\n"
        f"Mean R={surr['observed_mean_R']:.3f} vs Null={surr['surrogate_mean_R']:.3f} "
        f"(z={surr['z_vs_surrogate']:+.1f}, p={surr['p_value']:.4f})"
    )
    ax.legend(loc="lower center", fontsize=7.8, ncol=2)

    ax2 = axes[1]
    diff_plv = plv_2020 - plv_calm
    im = ax2.imshow(diff_plv, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    labels = [t.replace("=F", "") for t in tickers]
    ax2.set_xticks(range(len(labels)), labels)
    ax2.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax2.text(j, i, f"{diff_plv[i, j]:+.2f}", ha="center", va="center", fontsize=6.7, color="black")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="ΔPLV (2020 Shock minus 2017-19 Calm)")
    ax2.set_title("Pairwise Phase-Lock Jump:\n2020 COVID vs 2017-19 Calm")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_11_kuramoto_commodity_coupling.png")
    plt.close(fig)

    summary = {
        "tickers": tickers,
        "surrogate_test": surr,
        "regimes": regimes,
        "mean_offdiag_plv": {
            "calm_2017_19": float(plv_calm[off].mean()),
            "shock_2020": float(plv_2020[off].mean()),
            "shock_2022": float(plv_2022[off].mean()),
        },
        "adaptive_mean_K_latest": float(adapt["mean_K_offdiag"].iloc[-1]) if not adapt.empty else 0.0,
        "adaptive_mean_vel_r2": float(adapt["mean_velocity_r2"].mean()) if not adapt.empty else 0.0,
    }
    return summary, r_s


def run_power_gas_and_exports(con: duckdb.DuckDBPyConnection, fig_dir: Path) -> dict:
    grid = con.execute("SELECT iso, obs_date, fueltype, generation_mwh FROM eia_grid_daily").df()
    panel = build_daily_grid_panel(grid)
    lng = con.execute("SELECT export_type, month_date, bcfd FROM eia_lng_exports ORDER BY month_date").df()
    lng["month_date"] = _dt_ns(lng["month_date"])
    hh = con.execute("SELECT obs_date, value FROM fred_series WHERE series_id='DHHNGSP'").df()
    hh["obs_date"] = _dt_ns(hh["obs_date"])
    hh_s = hh.set_index("obs_date")["value"].sort_index()
    dd = con.execute("SELECT obs_date, hdd, cdd FROM noaa_degree_days WHERE region_code='CONUS'").df()
    dd["obs_date"] = _dt_ns(dd["obs_date"])
    dd = dd.set_index("obs_date").sort_index()

    iso_stats = {}
    for iso in ("ERCO", "PJM", "MISO", "CISO"):
        sub = panel[panel["iso"] == iso]
        iso_stats[iso] = estimate_renewable_gas_displacement(sub, hh_s, dd["hdd"], dd["cdd"])

    # Weekly US crude & product exports latest snapshot
    exp_df = con.execute(
        "SELECT series_id, period, value FROM eia_wpsr "
        "WHERE series_id IN ('WCREXUS2','WDIEXUS2','WTTEXUS2','W_EPM0F_EEX_NUS-Z00_MBBLD','W_EPLLPZ_EEX_NUS-Z00_MBBLD')"
    ).df()
    exp_df["period"] = _dt_ns(exp_df["period"])
    latest_exports = {}
    for sid, g in exp_df.sort_values("period").groupby("series_id"):
        latest_exports[sid] = {"date": str(g["period"].iloc[-1].date()), "kbpd": float(g["value"].iloc[-1])}

    lng_only = lng[lng["export_type"] == "lng_total_nus"].sort_values("month_date")
    pipe_only = lng[lng["export_type"] == "pipeline_total_nus"].sort_values("month_date")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    ax = axes[0]
    ax.fill_between(lng_only["month_date"], 0, lng_only["bcfd"], color=TEAL, alpha=0.72, label="US LNG Exports (Bcf/d)")
    ax.plot(pipe_only["month_date"], pipe_only["bcfd"], color=NAVY, lw=1.8, label="US Pipeline Exports (Bcf/d)")
    ax.set_ylabel("Export Flow (Bcf/d)")
    ax.set_title(
        f"Structural Globalization of Henry Hub Gas\n"
        f"(LNG: {lng_only[lng_only['month_date']>='2016-01-01']['bcfd'].iloc[0]:.2f} Bcf/d Jan 2016 -> "
        f"{lng_only['bcfd'].iloc[-1]:.2f} Bcf/d Sep 2026)"
    )
    ax.legend(loc="upper left", fontsize=8.0)

    ax2 = axes[1]
    isos = ["ERCO", "PJM", "MISO", "CISO"]
    disp = [-iso_stats[i]["ren_displacement_ng_per_1gwh_ren"] for i in isos]
    ng_sh = [iso_stats[i]["mean_ng_share_pct"] for i in isos]
    x = np.arange(len(isos))
    bars = ax2.bar(x, disp, width=0.52, color=RUST, alpha=0.88, label="Gas Displaced (GWh NG / +1 GWh Wind+Solar)")
    for b, v, s in zip(bars, disp, ng_sh, strict=False):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}\n(NG={s:.0f}%)", ha="center", va="bottom", fontsize=7.9)
    ax2.set_ylim(0, max(disp) * 1.32)
    ax2.set_xticks(x, isos)
    ax2.set_ylabel("Gas Generation Displaced per +1 GWh Wind+Solar")
    ax2.set_title("EIA-930 Merit-Order Renewable Displacement\n(Daily ΔNG HAC OLS controlling Load, HDD/CDD, HH)")
    ax2.legend(loc="upper right", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_12_power_gas_and_lng_exports.png")
    plt.close(fig)

    return {
        "iso_power_gas_hac": iso_stats,
        "lng_latest_bcfd": float(lng_only["bcfd"].iloc[-1]),
        "lng_latest_month": str(lng_only["month_date"].iloc[-1].date()),
        "lng_jan2016_bcfd": float(lng_only[lng_only["month_date"] >= "2016-01-01"]["bcfd"].iloc[0]),
        "weekly_petroleum_exports_latest": latest_exports,
    }


def run_storage_hedging_and_greeks(con: duckdb.DuckDBPyConnection, profile, fig_dir: Path) -> dict:
    hh_df = con.execute("SELECT obs_date, value FROM fred_series WHERE series_id='DHHNGSP' ORDER BY obs_date").df()
    hh_df["obs_date"] = _dt_ns(hh_df["obs_date"])
    hh_rec = hh_df[(hh_df["obs_date"] >= "2018-01-01") & (hh_df["value"] > 0) & (hh_df["value"] <= 10.0)].copy()
    hh_rec["month"] = hh_rec["obs_date"].dt.month
    med = hh_rec.groupby("month")["value"].median()
    emp_vol = float(np.clip(np.log(hh_rec["value"] / hh_rec["value"].shift(1)).dropna().std(ddof=1) * np.sqrt(252.0), 0.35, 1.0))

    n_steps = min(profile.lsmc_steps, 252) if profile.tier == "local" else profile.lsmc_steps
    days = pd.date_range("2027-04-01", periods=n_steps, freq="D")
    t_frac = np.linspace(0.0, 1.0, n_steps)
    base_c = np.array([float(med.get(d.month, 3.0)) for d in days], dtype=float)
    fwd = 0.5 * base_c + 0.5 * (float(np.mean(base_c)) - 0.55 * np.cos(2.0 * np.pi * t_frac))

    salt = salt_cavern_preset("Gulf Coast Salt Cavern (1 Bcf)")
    n_tr = 4_000 if profile.tier == "local" else 20_000
    n_ev = 2_000 if profile.tier == "local" else 10_000

    pct_e = int(round(emp_vol * 100))
    scenarios = [
        (f"Matched Vol ({pct_e}/{pct_e})", emp_vol, emp_vol, 0.0),
        (f"Low Realized ({pct_e}/45)", emp_vol, 0.45, 0.0),
        (f"High Realized ({pct_e}/120)", emp_vol, 1.20, 0.0),
        ("Uri Jump Stress (λ=1/yr)", emp_vol, emp_vol, 1.0),
    ]
    hedge_rows = {}
    for lbl, s_imp, s_real, lam in scenarios:
        res = backtest_storage_delta_hedge(
            salt, fwd, kappa=4.0, sigma_implied=s_imp, sigma_realized=s_real,
            jump_intensity_ann=lam, n_train=n_tr, n_eval=n_ev, n_grid=19, seed=42
        )
        hedge_rows[lbl] = res

    greeks = gas_storage_greeks_crn(
        salt, fwd, kappa=4.0, sigma=emp_vol, n_paths=6_000 if profile.tier == "local" else 25_000, n_grid=19, seed=42
    )

    labels = list(hedge_rows.keys())
    x = np.arange(len(labels))
    u_std = [hedge_rows[k]["unhedged_std_usd"] / 1e6 for k in labels]
    h_std = [hedge_rows[k]["hedged_std_usd"] / 1e6 for k in labels]
    red = [hedge_rows[k]["std_reduction_pct"] for k in labels]
    u_cv = [hedge_rows[k]["unhedged_cvar95_usd"] / 1e6 for k in labels]
    h_cv = [hedge_rows[k]["hedged_cvar95_usd"] / 1e6 for k in labels]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    ax = axes[0]
    w = 0.36
    ax.bar(x - w / 2, u_std, width=w, color=RUST, alpha=0.88, label="Unhedged P&L Std Dev")
    b2 = ax.bar(x + w / 2, h_std, width=w, color=TEAL, alpha=0.92, label="Delta-Hedged P&L Std Dev")
    for b, r in zip(b2, red, strict=False):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{r:+.0f}% σ", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x, [s.replace(" (", "\n(") for s in labels], fontsize=8.0)
    ax.set_ylabel("Realized P&L Std Dev (USD Millions)")
    ax.set_ylim(0, max(max(u_std), max(h_std)) * 1.28)
    ax.set_title("1-Bcf Salt Cavern: Dynamic Analytical Delta-Hedge\n(P&L Volatility Reduction Across Vol/Jump Regimes)")
    ax.legend(loc="upper left", fontsize=7.9)

    ax2 = axes[1]
    ax2.bar(x - w / 2, u_cv, width=w, color=NAVY, alpha=0.86, label="Unhedged CVaR-95 (Worst 5% P&L)")
    ax2.bar(x + w / 2, h_cv, width=w, color=AMBER, alpha=0.92, label="Delta-Hedged CVaR-95")
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.set_xticks(x, [s.replace(" (", "\n(") for s in labels], fontsize=8.0)
    ax2.set_ylabel("Mean Worst-5% Annual P&L (USD Millions)")
    ax2.set_title(
        f"Left-Tail Protection (Salt Greeks: Vega=+USD {greeks['vega_usd_per_1vol_pt']/1e3:.1f}k/vol pt,\n"
        f"Theta={greeks['theta_1d_usd']/1e3:+.1f}k/d, Net Hedge TC~USD {hedge_rows[labels[0]]['mean_hedge_tc_usd']/1e3:.0f}k)"
    )
    ax2.legend(loc="lower left", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_13_storage_delta_hedging_pnl.png")
    plt.close(fig)

    return {"emp_vol": emp_vol, "greeks_crn": greeks, "delta_hedge_scenarios": hedge_rows}


def run_portfolio_frontier_and_basis(
    con: duckdb.DuckDBPyConnection,
    r_kuramoto: pd.Series,
    fig_dir: Path,
) -> dict:
    yf = con.execute("SELECT ticker, trade_date, close FROM yahoo_futures_unadj").df()
    yf["trade_date"] = _dt_ns(yf["trade_date"])
    close = yf.pivot_table(index="trade_date", columns="ticker", values="close", aggfunc="last").sort_index().loc["2006-06-01":].ffill()
    rets = safe_daily_pct_returns(close)

    effr = con.execute("SELECT obs_date, value FROM fred_series WHERE series_id='EFFR'").df()
    effr["obs_date"] = _dt_ns(effr["obs_date"])
    rf_daily = (effr.set_index("obs_date")["value"].sort_index() / 100.0 / 252.0).reindex(close.index).ffill().fillna(0.0)

    fred = con.execute(
        "SELECT series_id, obs_date, value FROM fred_series WHERE series_id IN ('DCOILWTICO','DHHNGSP','DGASNYH','DDFUELNYH','DFII10','DTWEXBGS')"
    ).df()
    fred["obs_date"] = _dt_ns(fred["obs_date"])
    fw = fred.pivot_table(index="obs_date", columns="series_id", values="value", aggfunc="last").sort_index().ffill()
    basis_panel = spot_m1_basis_panel(fw, close)
    basis_summary = {
        c: {"median": float(basis_panel[c].median()), "p05": float(basis_panel[c].quantile(0.05)), "p95": float(basis_panel[c].quantile(0.95))}
        for c in basis_panel.columns
        if basis_panel[c].notna().sum() > 200
    }

    idx = close.index
    # Rebuild exact 6 Stage-4 sleeves with turnover captured cleanly!
    ngs = con.execute("SELECT observation_date, tradable_date, lower48_bcf FROM eia_ngs ORDER BY observation_date").df()
    ngs["observation_date"] = _dt_ns(ngs["observation_date"])
    ngs["tradable_date"] = _dt_ns(ngs["tradable_date"])
    z_ng = seasonal_5y_zscore(ngs, "observation_date", "lower48_bcf", window_years=5, min_years=4, min_obs=10)
    sig_ng_stor = pd.DataFrame({"td": ngs["tradable_date"], "s": -np.clip(z_ng["z_5y"].fillna(0.0), -2.5, 2.5) / 2.5}).drop_duplicates("td").set_index("td")["s"].reindex(idx, method="ffill").fillna(0.0)

    wpsr = con.execute("SELECT period, tradable_date, value FROM eia_wpsr WHERE series_id='W_EPC0_SAX_YCUOK_MBBL' ORDER BY period").df()
    wpsr["period"] = _dt_ns(wpsr["period"])
    wpsr["tradable_date"] = _dt_ns(wpsr["tradable_date"])
    z_cl = seasonal_5y_zscore(wpsr, "period", "value", window_years=5, min_years=4, min_obs=10)
    sig_cl_stor = pd.DataFrame({"td": wpsr["tradable_date"], "s": -np.clip(z_cl["z_5y"].fillna(0.0), -2.5, 2.5) / 2.5}).drop_duplicates("td").set_index("td")["s"].reindex(idx, method="ffill").fillna(0.0)

    cot = con.execute("SELECT asset_key, tradable_date, open_interest, prod_merc_long, prod_merc_short, m_money_long, m_money_short FROM cftc_disagg").df()
    cot["tradable_date"] = _dt_ns(cot["tradable_date"])
    cot_rets, cot_tos = [], []
    for key, tkr in [("WTI_NYMEX", "CL=F"), ("GOLD_COMEX", "GC=F"), ("COPPER_COMEX", "HG=F")]:
        sub = cftc_crowding_metrics(cot[cot["asset_key"] == key].sort_values("tradable_date").reset_index(drop=True))
        s = ((sub.set_index("tradable_date")["mm_cot_index_100"] - 50.0) / 50.0).groupby(level=0).last().reindex(idx, method="ffill").fillna(0.0)
        bt = vol_target_backtest(s, rets[tkr], rf_daily=rf_daily, target_ann_vol=0.10)
        cot_rets.append(bt["net_excess"])
        cot_tos.append(bt["turnover"])
    ret_cot = pd.concat(cot_rets, axis=1).mean(axis=1)
    to_cot = pd.concat(cot_tos, axis=1).mean(axis=1)

    cr_spot = crack_spread_321(fw["DCOILWTICO"], fw["DGASNYH"], fw["DDFUELNYH"]).dropna()
    cr_z = ((cr_spot - cr_spot.rolling(252, min_periods=120).mean()) / cr_spot.rolling(252, min_periods=120).std()).reindex(idx).ffill().fillna(0.0)
    crack_ret = (2.0 * rets["RB=F"] + rets["HO=F"] - 3.0 * rets["CL=F"]) / 3.0
    bt_crack = vol_target_backtest(-np.clip(cr_z, -2.5, 2.5) / 2.5, crack_ret, rf_daily=rf_daily, target_ann_vol=0.10)

    tele = con.execute("SELECT tradable_date, ao FROM noaa_teleconnections_daily").df()
    tele["tradable_date"] = _dt_ns(tele["tradable_date"])
    ao_s = tele.drop_duplicates("tradable_date").set_index("tradable_date")["ao"].sort_index().rolling(5, min_periods=1).mean().reindex(idx, method="ffill").fillna(0.0)
    sig_ao = (-np.clip(ao_s, -2.0, 2.0) / 2.0) * idx.month.isin([11, 12, 1, 2, 3]).astype(float)

    d_usd = fw["DTWEXBGS"].pct_change(60).reindex(idx).ffill().fillna(0.0)
    d_ry = fw["DFII10"].diff(60).reindex(idx).ffill().fillna(0.0)
    bt_gc = vol_target_backtest(-np.sign(d_ry + 5.0 * d_usd), rets["GC=F"], rf_daily=rf_daily, target_ann_vol=0.10)
    bt_hg = vol_target_backtest(-np.sign(d_usd), rets["HG=F"], rf_daily=rf_daily, target_ann_vol=0.10)
    bt_ng_stor = vol_target_backtest(sig_ng_stor, rets["NG=F"], rf_daily=rf_daily, target_ann_vol=0.10)
    bt_cl_stor = vol_target_backtest(sig_cl_stor, rets["CL=F"], rf_daily=rf_daily, target_ann_vol=0.10)
    bt_ao_ng = vol_target_backtest(sig_ao, rets["NG=F"], rf_daily=rf_daily, target_ann_vol=0.10)

    sleeves = pd.DataFrame({
        "StorageDeficit_NG": bt_ng_stor["net_excess"],
        "StorageDeficit_CL": bt_cl_stor["net_excess"],
        "COT_Momentum": ret_cot,
        "Crack_MeanRev": bt_crack["net_excess"],
        "Weather_AO_NG": bt_ao_ng["net_excess"],
        "Metals_Macro": 0.5 * (bt_gc["net_excess"] + bt_hg["net_excess"]),
    }).loc["2007-06-01":].fillna(0.0)
    sleeve_to = pd.DataFrame({
        "StorageDeficit_NG": bt_ng_stor["turnover"],
        "StorageDeficit_CL": bt_cl_stor["turnover"],
        "COT_Momentum": to_cot,
        "Crack_MeanRev": bt_crack["turnover"],
        "Weather_AO_NG": bt_ao_ng["turnover"],
        "Metals_Macro": 0.5 * (bt_gc["turnover"] + bt_hg["turnover"]),
    }).loc[sleeves.index].fillna(0.0)

    arr = sleeves.to_numpy(dtype=float)
    T, N = arr.shape
    port_rets = {k: np.zeros(T, dtype=float) for k in ("EW", "InvVol", "HRP", "MinCVaR95", "MeanCVaR95_l2", "MeanCVaR95_l5")}
    port_to = {k: np.zeros(T, dtype=float) for k in port_rets}
    w_state = {k: np.full(N, 1.0 / N) for k in port_rets}
    for t in range(T):
        if t >= 252 and (t - 252) % 63 == 0:
            win = arr[t - 252 : t]
            new_w = {
                "EW": np.full(N, 1.0 / N),
                "InvVol": optimize_inv_vol_weights(win, max_weight=0.40),
                "HRP": optimize_hrp_weights(win),
                "MinCVaR95": optimize_cvar95_weights(win, max_weight=0.40, prev_weights=w_state["MinCVaR95"], return_aversion=0.0),
                "MeanCVaR95_l2": optimize_cvar95_weights(win, max_weight=0.40, prev_weights=w_state["MeanCVaR95_l2"], return_aversion=2.0),
                "MeanCVaR95_l5": optimize_cvar95_weights(win, max_weight=0.40, prev_weights=w_state["MeanCVaR95_l5"], return_aversion=5.0),
            }
            for k, nw in new_w.items():
                port_to[k][t] = float(np.sum(np.abs(nw - w_state[k])))
                w_state[k] = nw
        for k in port_rets:
            port_rets[k][t] = float(np.dot(w_state[k], arr[t]))

    # Strictly causal Kuramoto-R(t) systemic de-risking gate on EW and HRP!
    k_scale = kuramoto_risk_scale(r_kuramoto.reindex(sleeves.index).ffill().fillna(0.5), threshold_z=1.0, min_scale=0.50).shift(1).fillna(1.0)
    rf_sub = rf_daily.reindex(sleeves.index).fillna(0.0)

    port_df = pd.DataFrame({k: v for k, v in port_rets.items()}, index=sleeves.index)
    port_df["EW_KuramotoGate"] = port_df["EW"] * k_scale
    port_df["HRP_KuramotoGate"] = port_df["HRP"] * k_scale

    scorecard = {}
    for col in sleeves.columns:
        scorecard[col] = performance_summary(sleeves[col], total_returns=sleeves[col] + rf_sub, turnover=sleeve_to[col])
    for col in ("EW", "InvVol", "HRP", "MinCVaR95", "MeanCVaR95_l2", "MeanCVaR95_l5"):
        base_to = pd.Series(port_to[col], index=sleeves.index) + sleeve_to.mean(axis=1)
        scorecard[col] = performance_summary(port_df[col], total_returns=port_df[col] + rf_sub, turnover=base_to)
    scorecard["EW_KuramotoGate"] = performance_summary(port_df["EW_KuramotoGate"], total_returns=port_df["EW_KuramotoGate"] + rf_sub, turnover=sleeve_to.mean(axis=1))
    scorecard["HRP_KuramotoGate"] = performance_summary(port_df["HRP_KuramotoGate"], total_returns=port_df["HRP_KuramotoGate"] + rf_sub, turnover=sleeve_to.mean(axis=1))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    ax = axes[0]
    for col, color, lw, ls in [
        ("MeanCVaR95_l5", NAVY, 2.1, "-"),
        ("HRP", TEAL, 1.9, "-"),
        ("HRP_KuramotoGate", PLUM, 1.7, "--"),
        ("EW", AMBER, 1.5, "-"),
        ("MinCVaR95", RUST, 1.4, ":"),
    ]:
        eq = np.cumprod(1.0 + port_df[col].to_numpy())
        sr = scorecard[col]["sharpe_excess"]
        mdd = scorecard[col]["max_dd"] * 100.0
        ax.plot(port_df.index, eq, color=color, lw=lw, ls=ls, label=f"{col} (SR={sr:.2f}, MDD={mdd:.1f}%)")
    ax.set_ylabel("Growth of USD 1 (Excess Return)")
    ax.set_ylim(0.90, 1.24)
    ax.set_title("Fixing the Min-CVaR Trap: Allocation Frontier\n(Strictly Trailing 252d Rebalance, Net of Costs)")
    ax.legend(loc="upper left", fontsize=7.3, ncol=2)

    ax2 = axes[1]
    b_cl = basis_panel["WTI_basis"].dropna().rolling(21).mean()
    b_ng = basis_panel["NG_basis"].dropna().rolling(21).mean()
    ax2.plot(b_cl.index, b_cl, color=NAVY, lw=1.2, label="WTI Spot−M1 Basis ($/bbl, 21d avg)")
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2b = ax2.twinx()
    ax2b.plot(b_ng.index, b_ng, color=TEAL, lw=1.0, alpha=0.75, label="NG Spot−M1 Basis ($/MMBtu)")
    ax2b.spines["top"].set_visible(False)
    ax2.set_ylabel("WTI Spot − M1 ($/bbl)", color=NAVY)
    ax2b.set_ylabel("NG Spot − M1 ($/MMBtu)", color=TEAL)
    ax2.set_ylim(-6, 6)
    ax2b.set_ylim(-1.5, 2.5)
    ax2.set_title("Empirical Spot−M1 Physical Basis\n(>0 = Backwardation / Tight Scarcity)")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2b.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=7.6)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_14_portfolio_frontier_and_basis.png")
    plt.close(fig)

    return {"scorecard": scorecard, "spot_m1_basis_summary": basis_summary}


def main() -> None:
    p = Paths()
    p.ensure()
    profile = get_compute_profile()
    print(f"[Gen 2 Suite] Compute tier: {profile.tier}")
    con = duckdb.connect(str(p.lake_db), read_only=True)
    try:
        yf = con.execute("SELECT ticker, trade_date, close FROM yahoo_futures_unadj").df()
        yf["trade_date"] = _dt_ns(yf["trade_date"])
        close = yf.pivot_table(index="trade_date", columns="ticker", values="close", aggfunc="last").sort_index()
        rets = safe_daily_pct_returns(close)

        k_sum, r_s = run_kuramoto_cross_commodity(rets, p.figures)
        pg_sum = run_power_gas_and_exports(con, p.figures)
        hd_sum = run_storage_hedging_and_greeks(con, profile, p.figures)
        pf_sum = run_portfolio_frontier_and_basis(con, r_s, p.figures)
    finally:
        con.close()

    out = {
        "compute_tier": profile.tier,
        "kuramoto_cross_commodity": k_sum,
        "power_gas_and_exports": pg_sum,
        "storage_hedging_and_greeks": hd_sum,
        "portfolio_frontier_and_basis": pf_sum,
    }
    out_path = p.reports / "gen2_summary.json"
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
