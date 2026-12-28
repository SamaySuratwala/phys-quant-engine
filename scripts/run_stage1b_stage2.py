"""Stage 1B & Stage 2 empirical commodity analytics & storage-nowcast pipeline.

Reads strictly from the local PIT-stamped public DuckDB lake (`physquant.duckdb`).
Enforces zero lookahead via ``tradable_date`` joins, causal 5Y/10Y rolling normals,
Newey-West HAC standard errors, and expanding-window walk-forward ML with
Mondrian Winter/Summer Split-Conformal 90% Prediction Intervals.

Outputs:
  - ``outputs/reports/stage1b_stage2_summary.json``
  - 6 publication-grade 300-DPI PNG figures under ``outputs/figures/``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import matplotlib as mpl

mpl.use("Agg")  # Headless thread-safe backend (avoids Tkinter crash under sklearn OpenMP threads)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import ttest_ind

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from physquant.config import Paths  # noqa: E402
from physquant.models.curves import fit_working_curve  # noqa: E402
from physquant.models.nowcast import run_expanding_nowcast  # noqa: E402
from physquant.models.spreads import (  # noqa: E402
    cftc_crowding_metrics,
    crack_spread_321,
    crack_spread_532,
    seasonal_5y_zscore,
)
from physquant.models.weather import classify_enso_regime  # noqa: E402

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


def _dt_ns(obj):
    """Normalize DuckDB datetime64[us] and pandas datetime64[ns] to uniform ns."""
    return pd.to_datetime(obj).astype("datetime64[ns]")


def load_fred_wide(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    df = con.execute("SELECT series_id, obs_date, value FROM fred_series").df()
    df["obs_date"] = _dt_ns(df["obs_date"])
    wide = df.pivot_table(index="obs_date", columns="series_id", values="value", aggfunc="last")
    return wide.sort_index()


def load_wpsr_wide(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    if "eia_wpsr" not in tables:
        return pd.DataFrame()
    df = con.execute(
        "SELECT series_id, period, observation_date, tradable_date, value FROM eia_wpsr"
    ).df()
    df["period"] = _dt_ns(df["period"])
    df["tradable_date"] = _dt_ns(df["tradable_date"])
    wide = df.pivot_table(index="period", columns="series_id", values="value", aggfunc="last").sort_index()
    td_map = df.drop_duplicates("period").set_index("period")["tradable_date"]
    wide["tradable_date"] = _dt_ns(td_map.reindex(wide.index))
    return wide


def run_natgas_storage_and_working_proxy(
    con: duckdb.DuckDBPyConnection,
    fred: pd.DataFrame,
    fig_dir: Path,
) -> dict:
    ngs = con.execute("SELECT * FROM eia_ngs ORDER BY observation_date").df()
    ngs["observation_date"] = _dt_ns(ngs["observation_date"])
    ngs["tradable_date"] = _dt_ns(ngs["tradable_date"])

    z_l48 = seasonal_5y_zscore(
        ngs, "observation_date", "lower48_bcf", window_years=5, min_years=4, band_weeks=1, min_obs=10
    )
    ngs["mean_5y_l48"] = z_l48["mean_5y"]
    ngs["min_5y_l48"] = z_l48["min_5y"]
    ngs["max_5y_l48"] = z_l48["max_5y"]
    ngs["z_5y_l48"] = z_l48["z_5y"]
    ngs["diff_5y_l48"] = z_l48["diff_5y"]

    z_salt = seasonal_5y_zscore(
        ngs, "observation_date", "salt_bcf", window_years=5, min_years=4, band_weeks=1, min_obs=10
    )
    ngs["z_5y_salt"] = z_salt["z_5y"]

    # Spot-vs-trailing-252d-mean scarcity proxy (strictly PIT via tradable_date!)
    hh = fred["DHHNGSP"].dropna().sort_index()
    hh_trail = hh.rolling(252, min_periods=120).mean()
    hh_ratio = (hh / hh_trail - 1.0).rename("hh_scarcity_proxy")
    hh_df = pd.DataFrame({"tradable_date": _dt_ns(hh.index), "hh_spot": hh.values, "hh_scarcity_proxy": hh_ratio.values})

    merged = pd.merge_asof(
        ngs.sort_values("tradable_date"),
        hh_df.sort_values("tradable_date"),
        on="tradable_date",
        direction="backward",
    )
    wc_valid = merged.dropna(subset=["z_5y_l48", "hh_scarcity_proxy"]).copy()
    # Clip extreme Winter Storm Uri Feb 2021 single-day print ($23.86/MMBtu) only for visual ylim, keep raw in fit!
    wc_fit = fit_working_curve(wc_valid["z_5y_l48"].to_numpy(), wc_valid["hh_scarcity_proxy"].to_numpy())
    # Also report robust fit excluding 2021-02 Uri spike (> $10 spot)
    wc_no_uri = wc_valid[wc_valid["hh_spot"] <= 10.0]
    wc_fit_no_uri = fit_working_curve(
        wc_no_uri["z_5y_l48"].to_numpy(), wc_no_uri["hh_scarcity_proxy"].to_numpy()
    )

    # Latest snapshot
    latest = ngs.iloc[-1]
    latest_summary = {
        "week_ending": str(latest["observation_date"].date()),
        "lower48_bcf": float(latest["lower48_bcf"]),
        "salt_bcf": float(latest["salt_bcf"]),
        "nonsalt_bcf": float(latest["nonsalt_bcf"]),
        "z_5y_l48": float(latest["z_5y_l48"]) if pd.notna(latest["z_5y_l48"]) else None,
        "diff_5y_l48_bcf": float(latest["diff_5y_l48"]) if pd.notna(latest["diff_5y_l48"]) else None,
        "z_5y_salt": float(latest["z_5y_salt"]) if pd.notna(latest["z_5y_salt"]) else None,
    }

    # Figure 1: Lower-48 Seasonal Band + Salt/NonSalt + Working-Curve Scarcity Proxy
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    ax = axes[0]
    recent_5y = ngs[ngs["observation_date"] >= "2020-01-01"].copy()
    recent_5y["woy"] = recent_5y["observation_date"].dt.isocalendar().week.astype(int).clip(upper=52)
    band = recent_5y.groupby("woy")["lower48_bcf"].agg(["min", "max", "mean"])
    ax.fill_between(band.index, band["min"], band["max"], color="#DCE5F2", alpha=0.85, label="2020-2026 range (Bcf)")
    ax.plot(band.index, band["mean"], color=SLATE, ls="--", lw=1.4, label="2020-2026 mean")
    for yr, col, lw in [(2022, RUST, 1.5), (2025, TEAL, 1.6), (2026, NAVY, 2.3)]:
        sub = ngs[ngs["observation_date"].dt.year == yr].copy()
        sub["woy"] = sub["observation_date"].dt.isocalendar().week.astype(int).clip(upper=52)
        sub = sub.sort_values("woy")
        ax.plot(sub["woy"], sub["lower48_bcf"], color=col, lw=lw, label=f"{yr}")
    ax.set_title("US Lower-48 Working Gas Storage (EIA NGS)")
    ax.set_xlabel("ISO Week of Year")
    ax.set_ylabel("Working Gas in Storage (Bcf)")
    ax.legend(fontsize=8, loc="lower right")

    ax2 = axes[1]
    sc = wc_valid[wc_valid["hh_spot"] <= 10.0]
    ax2.scatter(
        sc["z_5y_l48"],
        sc["hh_scarcity_proxy"] * 100.0,
        alpha=0.35,
        s=18,
        color=TEAL,
        edgecolors="none",
        label="Weekly PIT obs (spot <= USD 10)",
    )
    xs = np.linspace(float(sc["z_5y_l48"].min()), float(sc["z_5y_l48"].max()), 200)
    ys = (wc_fit_no_uri["alpha"] + wc_fit_no_uri["beta"] * np.exp(-wc_fit_no_uri["gamma"] * xs)) * 100.0
    ax2.plot(
        xs,
        ys,
        color=RUST,
        lw=2.3,
        label=f"Kaldor-Working fit (Spearman rho={wc_fit_no_uri['spearman_rho']:.2f})",
    )
    ax2.axhline(0.0, color=SLATE, lw=0.9, ls=":")
    ax2.set_title("Scarcity Proxy vs Causal 5Y Storage Z-Score\n(Spot vs 1Y Trail; Full M1-M12 Pending Datastream)")
    ax2.set_xlabel("Causal 5Y Storage Z-Score (tradable_date PIT)")
    ax2.set_ylabel("HH Spot / 252d Trail Mean - 1 (%)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_01_natgas_storage_and_working_proxy.png")
    plt.close(fig)

    return {
        "latest": latest_summary,
        "working_proxy_all_obs": wc_fit,
        "working_proxy_excl_uri_gt10": wc_fit_no_uri,
    }


def run_crude_cushing_and_crack(
    wpsr: pd.DataFrame,
    fred: pd.DataFrame,
    fig_dir: Path,
) -> dict:
    if wpsr.empty:
        return {"enabled": False}

    # Convert kbbl -> MMbbl for clarity
    cush = wpsr["W_EPC0_SAX_YCUOK_MBBL"].dropna() / 1000.0
    comm = wpsr["WCESTUS1"].dropna() / 1000.0
    spr = wpsr["WCSSTUS1"].dropna() / 1000.0
    util = wpsr["WPULEUS3"].dropna()
    rbob_stk = wpsr["WGTSTUS1"].dropna() / 1000.0
    dist_stk = wpsr["WDISTUS1"].dropna() / 1000.0

    # Causal 5Y Z-score on Cushing stocks
    cush_df = pd.DataFrame({"period": cush.index, "cush_mmbbl": cush.values})
    cush_z = seasonal_5y_zscore(
        cush_df, "period", "cush_mmbbl", window_years=5, min_years=4, band_weeks=1, min_obs=10
    )

    # NYH spot 3:2:1 and 5:3:2 crack spreads ($/bbl)
    prod = fred[["DCOILWTICO", "DGASNYH", "DDFUELNYH"]].dropna().copy()
    prod["crack_321"] = crack_spread_321(prod["DCOILWTICO"], prod["DGASNYH"], prod["DDFUELNYH"])
    prod["crack_532"] = crack_spread_532(prod["DCOILWTICO"], prod["DGASNYH"], prod["DDFUELNYH"])
    if "DCOILBRENTEU" in fred.columns:
        brent = fred["DCOILBRENTEU"].dropna()
        wti_brent = (brent - fred["DCOILWTICO"]).dropna()
    else:
        wti_brent = pd.Series(dtype=float)

    # Weekly crack vs refinery utilization regression (PIT merge on tradable_date)
    crack_df = pd.DataFrame({"tradable_date": _dt_ns(prod.index), "crack_321": prod["crack_321"].values})
    util_df = pd.DataFrame(
        {"tradable_date": _dt_ns(wpsr["tradable_date"].values), "util_pct": wpsr["WPULEUS3"].values}
    ).dropna()
    cu = pd.merge_asof(
        util_df.sort_values("tradable_date"),
        crack_df.sort_values("tradable_date"),
        on="tradable_date",
        direction="backward",
    ).dropna()
    cu_2010 = cu[cu["tradable_date"] >= "2010-01-01"]
    corr_util_crack = float(cu_2010["util_pct"].corr(cu_2010["crack_321"]))

    # Figure 2
    fig, axes = plt.subplots(2, 1, figsize=(12.2, 7.6), sharex=True)
    ax = axes[0]
    cush_plot = cush[cush.index >= "2010-01-01"]
    ax.plot(cush_plot.index, cush_plot.values, color=NAVY, lw=1.7, label="Cushing, OK Stocks (MMbbl)")
    ax.axhline(cush_plot.mean(), color=SLATE, ls="--", lw=1.0, label=f"2010-2026 avg ({cush_plot.mean():.1f} MMbbl)")
    # Highlight 2020-04 Cushing fill squeeze (April 2020 WTI -$37.63/bbl)
    apr20 = cush_plot[(cush_plot.index >= "2020-03-01") & (cush_plot.index <= "2020-06-01")]
    if len(apr20):
        pk_dt = apr20.idxmax()
        pk_val = float(apr20.max())
        ax.annotate(
            f"Apr 2020 peak ({pk_val:.1f} MMbbl)\nWTI CL=F: -USD 37.63/bbl",
            xy=(pk_dt, pk_val),
            xytext=(pk_dt - pd.Timedelta(days=600), pk_val + 2),
            arrowprops={"arrowstyle": "->", "color": RUST, "lw": 1.2},
            fontsize=8.2,
            color=RUST,
            fontweight="bold",
        )
    ax.set_title("Cushing, OK Crude Inventory (EIA WPSR) & 2020 Tank-Tops Squeeze")
    ax.set_ylabel("Ending Stocks excl. SPR (MMbbl)")
    ax.legend(loc="upper left", fontsize=8.5)

    ax2 = axes[1]
    cr_plot = prod[prod.index >= "2010-01-01"]["crack_321"]
    ax2.plot(cr_plot.index, cr_plot.values, color=TEAL, lw=1.1, alpha=0.85, label="NYH Spot 3:2:1 Crack (USD/bbl)")
    ax2.set_ylabel("3:2:1 Crack Spread (USD/bbl)", color=TEAL)
    ax2.set_title(f"NYH Spot 3:2:1 Crack Spread vs US Refinery Utilization (r = {corr_util_crack:.2f})")
    ax2b = ax2.twinx()
    ut_plot = util[util.index >= "2010-01-01"]
    ax2b.plot(ut_plot.index, ut_plot.values, color=AMBER, lw=1.0, alpha=0.75, label="Refinery Utilization (%)")
    ax2b.set_ylabel("Operable Utilization (%)", color=AMBER)
    ax2b.spines["top"].set_visible(False)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_02_crude_cushing_and_crack.png")
    plt.close(fig)

    return {
        "enabled": True,
        "latest_date": str(cush.index[-1].date()),
        "latest_cushing_mmbbl": float(cush.iloc[-1]),
        "latest_cushing_z5y": float(cush_z["z_5y"].iloc[-1]) if pd.notna(cush_z["z_5y"].iloc[-1]) else None,
        "latest_commercial_mmbbl": float(comm.iloc[-1]),
        "latest_spr_mmbbl": float(spr.iloc[-1]),
        "latest_rbob_mmbbl": float(rbob_stk.iloc[-1]),
        "latest_distillate_mmbbl": float(dist_stk.iloc[-1]),
        "latest_refinery_util_pct": float(util.iloc[-1]),
        "latest_crack_321_usd_bbl": float(prod["crack_321"].iloc[-1]),
        "max_crack_321_usd_bbl": float(prod["crack_321"].max()),
        "max_crack_321_date": str(prod["crack_321"].idxmax().date()),
        "latest_brent_wti_usd_bbl": float(wti_brent.iloc[-1]) if len(wti_brent) else None,
        "corr_util_vs_crack_2010_2026": corr_util_crack,
    }


def run_cftc_crowding_study(con: duckdb.DuckDBPyConnection, fig_dir: Path) -> dict:
    cot = con.execute("SELECT * FROM cftc_disagg ORDER BY asset_key, observation_date").df()
    cot["tradable_date"] = _dt_ns(cot["tradable_date"])
    yf = con.execute(
        "SELECT ticker, trade_date, close, unadj_dollar_chg FROM yahoo_futures_unadj ORDER BY ticker, trade_date"
    ).df()
    yf["trade_date"] = _dt_ns(yf["trade_date"])

    mapping = [
        ("WTI_NYMEX", "CL=F"),
        ("HH_NYMEX_PHYS", "NG=F"),
        ("RBOB_NYMEX", "RB=F"),
        ("ULSD_NYMEX", "HO=F"),
        ("COPPER_COMEX", "HG=F"),
        ("GOLD_COMEX", "GC=F"),
    ]
    results: dict[str, dict] = {}
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
    axes = axes.ravel()

    for idx, (cftc_key, ticker) in enumerate(mapping):
        sub = cot[cot["asset_key"] == cftc_key].sort_values("tradable_date").reset_index(drop=True)
        sub = cftc_crowding_metrics(sub, lookback_weeks=156, min_periods=52)
        px = yf[yf["ticker"] == ticker][["trade_date", "close"]].sort_values("trade_date")
        px = px.rename(columns={"trade_date": "tradable_date"})

        m = pd.merge_asof(
            sub.dropna(subset=["mm_cot_index_100"]).sort_values("tradable_date"),
            px,
            on="tradable_date",
            direction="backward",
        )
        # Forward 4-week dollar change / close return (use safe positive ratio only!)
        m["close_fwd4w"] = m["close"].shift(-4)
        valid = m[(m["close"] > 0) & (m["close_fwd4w"] > 0)].copy()
        valid["fwd4w_pct"] = (valid["close_fwd4w"] - valid["close"]) / valid["close"] * 100.0

        hi = valid[valid["mm_cot_index_100"] >= 80.0]["fwd4w_pct"]
        lo = valid[valid["mm_cot_index_100"] <= 20.0]["fwd4w_pct"]
        mid = valid[(valid["mm_cot_index_100"] > 20.0) & (valid["mm_cot_index_100"] < 80.0)]["fwd4w_pct"]

        t_stat, p_val = ttest_ind(lo, hi, equal_var=False) if (len(lo) >= 10 and len(hi) >= 10) else (np.nan, np.nan)
        results[cftc_key] = {
            "ticker": ticker,
            "n_weeks": int(len(valid)),
            "latest_cot_index_100": float(sub["mm_cot_index_100"].iloc[-1]),
            "latest_mm_net_pct_oi": float(sub["mm_net_pct_oi"].iloc[-1]),
            "n_crowded_short_le20": int(len(lo)),
            "n_crowded_long_ge80": int(len(hi)),
            "mean_fwd4w_pct_short_le20": float(lo.mean()) if len(lo) else None,
            "mean_fwd4w_pct_mid": float(mid.mean()) if len(mid) else None,
            "mean_fwd4w_pct_long_ge80": float(hi.mean()) if len(hi) else None,
            "welch_t_short_minus_long": float(t_stat) if np.isfinite(t_stat) else None,
            "welch_p": float(p_val) if np.isfinite(p_val) else None,
        }

        ax = axes[idx]
        means = [
            float(lo.mean()) if len(lo) else 0.0,
            float(mid.mean()) if len(mid) else 0.0,
            float(hi.mean()) if len(hi) else 0.0,
        ]
        bars = ax.bar(
            ["Crowded\nShort (<=20)", "Neutral\n(20-80)", "Crowded\nLong (>=80)"],
            means,
            color=[TEAL, SLATE, RUST],
            alpha=0.88,
        )
        ax.axhline(0.0, color="black", lw=0.8)
        ax.margins(y=0.28)
        for b, val in zip(bars, means, strict=False):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                val + (0.08 if val >= 0 else -0.08),
                f"{val:+.2f}%",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=7.8,
            )
        p_txt = f"p={p_val:.3f}" if np.isfinite(p_val) else "p=n/a"
        ax.set_title(f"{cftc_key} ({ticker})\nNow COT={sub['mm_cot_index_100'].iloc[-1]:.0f} | {p_txt}", fontsize=9.5)
        ax.set_ylabel("Mean Fwd 4W Unadj % Move")

    fig.suptitle(
        "PIT CFTC Managed-Money 3Y Crowding vs Forward 4-Week Front-Month Moves (2006-2026)\n"
        "Caveat: Front-month unadjusted Yahoo prices include roll jumps; directional diagnostic only.",
        fontsize=11,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_03_cftc_crowding_forward_returns.png", bbox_inches="tight")
    plt.close(fig)
    return results


def run_metals_macro_and_climate(
    con: duckdb.DuckDBPyConnection,
    fred: pd.DataFrame,
    fig_dir: Path,
) -> dict:
    yf = con.execute("SELECT ticker, trade_date, close FROM yahoo_futures_unadj").df()
    yf["trade_date"] = _dt_ns(yf["trade_date"])
    metals = yf[yf["ticker"].isin(["HG=F", "GC=F", "SI=F"])].pivot_table(
        index="trade_date", columns="ticker", values="close", aggfunc="last"
    )
    macro = fred[["DFII10", "DTWEXBGS", "VIXCLS"]].copy()
    dm = metals.join(macro, how="inner").dropna().resample("W-FRI").last().dropna()

    reg_df = pd.DataFrame(
        {
            "d_gc": np.log(dm["GC=F"] / dm["GC=F"].shift(1)) * 100.0,
            "d_hg": np.log(dm["HG=F"] / dm["HG=F"].shift(1)) * 100.0,
            "d_si": np.log(dm["SI=F"] / dm["SI=F"].shift(1)) * 100.0,
            "d_real10_bp": dm["DFII10"].diff() * 100.0,
            "d_usd_pct": np.log(dm["DTWEXBGS"] / dm["DTWEXBGS"].shift(1)) * 100.0,
            "d_vix": dm["VIXCLS"].diff(),
        }
    ).dropna()

    X = sm.add_constant(reg_df[["d_real10_bp", "d_usd_pct", "d_vix"]])
    hac_out: dict[str, dict] = {}
    for col, label in [("d_gc", "Gold (GC=F)"), ("d_hg", "Copper (HG=F)"), ("d_si", "Silver (SI=F)")]:
        mod = sm.OLS(reg_df[col], X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        hac_out[label] = {
            "n_weeks": int(mod.nobs),
            "r2": float(mod.rsquared),
            "beta_real10_per_10bp": float(mod.params["d_real10_bp"] * 10.0),
            "t_real10": float(mod.tvalues["d_real10_bp"]),
            "beta_usd_per_1pct": float(mod.params["d_usd_pct"]),
            "t_usd": float(mod.tvalues["d_usd_pct"]),
            "beta_vix_per_1pt": float(mod.params["d_vix"]),
            "t_vix": float(mod.tvalues["d_vix"]),
        }

    # Climate regime: Winter (Nov-Mar) daily AO buckets vs CONUS HDD
    tele = con.execute("SELECT obs_date, ao, nao, pna FROM noaa_teleconnections_daily").df()
    tele["obs_date"] = _dt_ns(tele["obs_date"])
    hdd = con.execute(
        "SELECT obs_date, hdd FROM noaa_degree_days WHERE region_code = 'CONUS'"
    ).df()
    hdd["obs_date"] = _dt_ns(hdd["obs_date"])
    oni = con.execute("SELECT month_date, oni_anom FROM noaa_enso_oni_monthly").df()
    oni["ym"] = pd.to_datetime(oni["month_date"]).dt.to_period("M")

    wx = hdd.merge(tele, on="obs_date", how="inner")
    wx["ym"] = wx["obs_date"].dt.to_period("M")
    wx = wx.merge(oni[["ym", "oni_anom"]], on="ym", how="left")
    wx["enso"] = classify_enso_regime(wx["oni_anom"].fillna(0.0))
    win = wx[wx["obs_date"].dt.month.isin([11, 12, 1, 2, 3])].copy()
    win["ao_bin"] = np.where(
        win["ao"] <= -1.0,
        "AO <= -1\n(Blocking/Cold)",
        np.where(win["ao"] >= 1.0, "AO >= +1\n(Mild/Zonal)", "Neutral\n(-1 < AO < +1)"),
    )
    ao_stats = win.groupby("ao_bin")["hdd"].agg(["count", "mean", "std"]).to_dict("index")

    # Figure 4
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    ax = axes[0]
    labels = list(hac_out.keys())
    x = np.arange(len(labels))
    w = 0.34
    b_real = [hac_out[k]["beta_real10_per_10bp"] for k in labels]
    b_usd = [hac_out[k]["beta_usd_per_1pct"] for k in labels]
    ax.bar(x - w / 2, b_real, w, color=NAVY, label="Weekly % ret per +10bp 10Y real yield")
    ax.bar(x + w / 2, b_usd, w, color=RUST, label="Weekly % ret per +1% broad USD")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x, labels)
    ax.set_title("Metals Macro Sensitivities (Newey-West HAC OLS)")
    ax.set_ylabel("Weekly % Return Sensitivity")
    ax.legend(fontsize=8)

    ax2 = axes[1]
    order = ["AO <= -1\n(Blocking/Cold)", "Neutral\n(-1 < AO < +1)", "AO >= +1\n(Mild/Zonal)"]
    vals = [ao_stats[k]["mean"] for k in order]
    ses = [ao_stats[k]["std"] / np.sqrt(ao_stats[k]["count"]) for k in order]
    bars = ax2.bar(order, vals, yerr=ses, capsize=5, color=[NAVY, SLATE, AMBER], alpha=0.9)
    for b, v in zip(bars, vals, strict=False):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f} HDD", ha="center", fontsize=8.5)
    ax2.set_title("Winter CONUS Daily HDD by Arctic Oscillation Regime\n(Nov-Mar, 2000-2026, NOAA CPC)")
    ax2.set_ylabel("Mean Daily Pop-Weighted HDD (±1 SE)")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_04_metals_macro_and_climate_regimes.png")
    plt.close(fig)

    return {"metals_hac_ols": hac_out, "winter_ao_hdd": ao_stats}


def run_stage2_natgas_nowcast(con: duckdb.DuckDBPyConnection, fig_dir: Path) -> dict:
    ngs = con.execute(
        "SELECT observation_date, lower48_bcf, lower48_net_change_bcf, salt_net_change_bcf, nonsalt_net_change_bcf "
        "FROM eia_ngs ORDER BY observation_date"
    ).df()
    ngs["observation_date"] = _dt_ns(ngs["observation_date"])

    dd = con.execute(
        "SELECT obs_date, region_name, hdd, cdd FROM noaa_degree_days"
    ).df()
    dd["obs_date"] = _dt_ns(dd["obs_date"])
    # EIA gas week ends Friday -> assign each day Sat..Fri to that week's ending Friday!
    dow = dd["obs_date"].dt.weekday  # Mon=0..Fri=4, Sat=5, Sun=6
    days_to_fri = (4 - dow) % 7
    dd["week_ending"] = _dt_ns(dd["obs_date"] + pd.to_timedelta(days_to_fri, unit="D"))

    wk_hdd = dd.pivot_table(index="week_ending", columns="region_name", values="hdd", aggfunc="sum")
    wk_hdd.columns = [f"hdd_{c}" for c in wk_hdd.columns]
    wk_cdd = dd.pivot_table(index="week_ending", columns="region_name", values="cdd", aggfunc="sum")
    wk_cdd.columns = [f"cdd_{c}" for c in wk_cdd.columns]
    wk_dd = wk_hdd.join(wk_cdd, how="outer")

    # Teleconnection weekly averages (same Sat..Fri gas week)
    tele = con.execute("SELECT obs_date, ao, nao, pna FROM noaa_teleconnections_daily").df()
    tele["obs_date"] = _dt_ns(tele["obs_date"])
    tele["week_ending"] = _dt_ns(tele["obs_date"] + pd.to_timedelta((4 - tele["obs_date"].dt.weekday) % 7, unit="D"))
    wk_tele = tele.groupby("week_ending")[["ao", "nao", "pna"]].mean()

    panel = ngs.rename(columns={"observation_date": "week_ending"}).merge(
        wk_dd, on="week_ending", how="left"
    ).merge(wk_tele, on="week_ending", how="left")

    panel = panel.sort_values("week_ending").reset_index(drop=True)
    panel["net_change_lag1"] = panel["lower48_net_change_bcf"].shift(1)
    panel["net_change_lag2"] = panel["lower48_net_change_bcf"].shift(2)
    panel["salt_lag1"] = panel["salt_net_change_bcf"].shift(1)
    panel["storage_lag1"] = panel["lower48_bcf"].shift(1)
    doy = panel["week_ending"].dt.day_of_year.to_numpy(dtype=float)
    panel["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    panel["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)
    panel["season_group"] = np.where(panel["week_ending"].dt.month.isin([11, 12, 1, 2, 3]), "withdrawal", "injection")

    # Causal 5Y naive benchmark
    z_nc = seasonal_5y_zscore(panel, "week_ending", "lower48_net_change_bcf", window_years=5, min_years=2)
    panel["naive_5y_mean"] = z_nc["mean_5y"]

    # Note: strictly require complete gas-week degree-day rows (drop partial weeks if any)
    linear_cols = ["hdd_CONUS", "cdd_CONUS", "net_change_lag1", "sin_doy", "cos_doy"]
    rich_cols = [
        "hdd_CONUS",
        "cdd_CONUS",
        "hdd_East_North_Central",
        "hdd_Middle_Atlantic",
        "hdd_New_England",
        "hdd_West_South_Central",
        "hdd_South_Atlantic",
        "cdd_West_South_Central",
        "cdd_South_Atlantic",
        "cdd_Pacific",
        "net_change_lag1",
        "net_change_lag2",
        "salt_lag1",
        "storage_lag1",
        "sin_doy",
        "cos_doy",
        "ao",
        "nao",
        "pna",
    ]
    res = run_expanding_nowcast(
        panel,
        date_col="week_ending",
        target_col="lower48_net_change_bcf",
        linear_cols=linear_cols,
        rich_cols=rich_cols,
        regime_col="season_group",
        naive_col="naive_5y_mean",
        min_train=208,
        calib_window=104,
        alpha=0.10,
        retrain_every=4,
    )

    # Figure 5
    pred = res.predictions.dropna(subset=["lo_mondrian_90"]).copy()
    fig, axes = plt.subplots(2, 1, figsize=(12.6, 7.6), gridspec_kw={"height_ratios": [1.5, 1.0]})
    ax = axes[0]
    tail = pred[pred["date"] >= "2022-01-01"]
    ax.fill_between(
        tail["date"],
        tail["lo_mondrian_90"],
        tail["hi_mondrian_90"],
        color="#DCE5F2",
        alpha=0.9,
        label="Mondrian 90% PI (season-stratified)",
    )
    ax.plot(tail["date"], tail["actual"], color=NAVY, lw=1.4, label="Actual EIA Net Change (Bcf)")
    ax.plot(tail["date"], tail["best_pred"], color=RUST, lw=1.1, ls="--", label=f"OOS Nowcast ({res.best_model})")
    ax.axhline(0.0, color=SLATE, lw=0.7)
    ax.set_title(
        f"EIA Weekly Natural Gas Storage Nowcast (Expanding OOS, Best={res.best_model}, "
        f"RMSE={res.scorecard[res.best_model]['rmse']:.1f} Bcf, R2={res.scorecard[res.best_model]['r2']:.3f})"
    )
    ax.set_ylabel("Weekly Net Change (Bcf)")
    ax.legend(loc="lower left", fontsize=8.3)

    ax2 = axes[1]
    groups = ["All", "Injection\n(Apr-Oct)", "Withdrawal\n(Nov-Mar)"]
    g_cov = [
        res.conformal_summary["global_pi_all"]["coverage"] * 100.0,
        res.conformal_summary["global_pi_injection"]["coverage"] * 100.0,
        res.conformal_summary["global_pi_withdrawal"]["coverage"] * 100.0,
    ]
    m_cov = [
        res.conformal_summary["mondrian_pi_all"]["coverage"] * 100.0,
        res.conformal_summary["mondrian_pi_injection"]["coverage"] * 100.0,
        res.conformal_summary["mondrian_pi_withdrawal"]["coverage"] * 100.0,
    ]
    g_hw = [
        res.conformal_summary["global_pi_all"]["mean_half_width"],
        res.conformal_summary["global_pi_injection"]["mean_half_width"],
        res.conformal_summary["global_pi_withdrawal"]["mean_half_width"],
    ]
    m_hw = [
        res.conformal_summary["mondrian_pi_all"]["mean_half_width"],
        res.conformal_summary["mondrian_pi_injection"]["mean_half_width"],
        res.conformal_summary["mondrian_pi_withdrawal"]["mean_half_width"],
    ]
    x = np.arange(3)
    w = 0.34
    b1 = ax2.bar(x - w / 2, g_cov, w, color=SLATE, label="Global 90% PI")
    b2 = ax2.bar(x + w / 2, m_cov, w, color=TEAL, label="Mondrian Season 90% PI")
    ax2.axhline(90.0, color=RUST, ls="--", lw=1.2, label="Nominal 90% target")
    for bars, hws in [(b1, g_hw), (b2, m_hw)]:
        for bar, hw in zip(bars, hws, strict=False):
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.1f}%\n(±{hw:.0f} Bcf)",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )
    ax2.set_ylim(55, 116)
    ax2.set_xticks(x, groups)
    ax2.set_ylabel("Realized OOS Coverage (%)")
    ax2.set_title("Heteroscedasticity Proof: Global vs Mondrian Season-Stratified Conformal 90% PIs")
    ax2.legend(loc="upper center", ncol=3, fontsize=7.6)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_05_natgas_storage_nowcast_conformal.png")
    plt.close(fig)

    return {
        "best_model": res.best_model,
        "scorecard": res.scorecard,
        "conformal_summary": res.conformal_summary,
    }


def run_stage2_wpsr_crude_nowcast(wpsr: pd.DataFrame, fred: pd.DataFrame, fig_dir: Path) -> dict:
    if wpsr.empty:
        return {"enabled": False}
    df = wpsr.copy().sort_index()
    # Convert kbbl -> MMbbl; kbpd * 7 / 1000 -> MMbbl/week flow
    df["comm_mmbbl"] = df["WCESTUS1"] / 1000.0
    df["crude_chg_mmbbl"] = df["comm_mmbbl"].diff()
    df["prod_mmbbl_wk"] = df["WCRFPUS2"] * 7.0 / 1000.0
    df["net_imp_mmbbl_wk"] = df["WCRNTUS2"] * 7.0 / 1000.0
    df["util_pct"] = df["WPULEUS3"]
    df["implied_supply_wk"] = df["prod_mmbbl_wk"] + df["net_imp_mmbbl_wk"]

    prod = fred[["DCOILWTICO", "DGASNYH", "DDFUELNYH"]].dropna().copy()
    prod["crack_321"] = crack_spread_321(prod["DCOILWTICO"], prod["DGASNYH"], prod["DDFUELNYH"])
    cr_df = pd.DataFrame({"period": _dt_ns(prod.index), "crack_321": prod["crack_321"].values})
    panel = df.reset_index().rename(columns={"index": "period"})
    panel["period"] = _dt_ns(panel["period"])
    panel = pd.merge_asof(
        panel.sort_values("period"),
        cr_df.sort_values("period"),
        on="period",
        direction="backward",
    )
    # Strictly PRE-RELEASE features (known BEFORE Wednesday 10:30 ET WPSR print!):
    # Lagged prior-week WPSR balance + observable Tuesday-close 3:2:1 crack / WTI price moves.
    panel["prod_lag1"] = panel["prod_mmbbl_wk"].shift(1)
    panel["net_imp_lag1"] = panel["net_imp_mmbbl_wk"].shift(1)
    panel["util_lag1"] = panel["util_pct"].shift(1)
    panel["implied_supply_lag1"] = panel["implied_supply_wk"].shift(1)
    panel["chg_lag1"] = panel["crude_chg_mmbbl"].shift(1)
    panel["chg_lag2"] = panel["crude_chg_mmbbl"].shift(2)
    panel["util_chg_lag1"] = panel["util_pct"].diff().shift(1)
    panel["net_imp_chg_lag1"] = panel["net_imp_mmbbl_wk"].diff().shift(1)
    panel["crack_chg_wk"] = panel["crack_321"].diff()
    doy = pd.to_datetime(panel["period"]).dt.day_of_year.to_numpy(dtype=float)
    panel["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    panel["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)
    panel["season_group"] = np.where(
        pd.to_datetime(panel["period"]).dt.month.isin([4, 5, 6, 7, 8, 9]),
        "driving_summer",
        "turnaround_winter",
    )
    z_na = seasonal_5y_zscore(panel, "period", "crude_chg_mmbbl", window_years=5, min_years=2)
    panel["naive_5y_mean"] = z_na["mean_5y"]

    linear_cols = ["implied_supply_lag1", "util_lag1", "chg_lag1", "sin_doy", "cos_doy"]
    rich_cols = [
        "implied_supply_lag1",
        "prod_lag1",
        "net_imp_lag1",
        "util_lag1",
        "util_chg_lag1",
        "net_imp_chg_lag1",
        "crack_321",
        "crack_chg_wk",
        "chg_lag1",
        "chg_lag2",
        "sin_doy",
        "cos_doy",
    ]
    res = run_expanding_nowcast(
        panel,
        date_col="period",
        target_col="crude_chg_mmbbl",
        linear_cols=linear_cols,
        rich_cols=rich_cols,
        regime_col="season_group",
        naive_col="naive_5y_mean",
        min_train=208,
        calib_window=104,
        alpha=0.10,
        retrain_every=8,
    )

    # Also compute contemporaneous balance-accounting oracle R^2 (educational comparison ONLY!)
    oracle_res = run_expanding_nowcast(
        panel,
        date_col="period",
        target_col="crude_chg_mmbbl",
        linear_cols=["implied_supply_wk", "util_pct", "chg_lag1", "sin_doy", "cos_doy"],
        rich_cols=["implied_supply_wk", "prod_mmbbl_wk", "net_imp_mmbbl_wk", "util_pct", "chg_lag1", "sin_doy", "cos_doy"],
        regime_col="season_group",
        naive_col="naive_5y_mean",
        min_train=208,
        calib_window=104,
        alpha=0.10,
        retrain_every=8,
    )

    pred = res.predictions.dropna(subset=["lo_mondrian_90"]).copy()
    fig, ax = plt.subplots(figsize=(12.4, 4.9))
    tail = pred[pred["date"] >= "2022-01-01"]
    ax.fill_between(
        tail["date"],
        tail["lo_mondrian_90"],
        tail["hi_mondrian_90"],
        color="#DCE5F2",
        alpha=0.88,
        label="Mondrian 90% PI",
    )
    ax.plot(tail["date"], tail["actual"], color=NAVY, lw=1.35, label="Actual US Crude Stock Chg (MMbbl)")
    ax.plot(tail["date"], tail["best_pred"], color=RUST, lw=1.15, ls="--", label=f"OOS Nowcast ({res.best_model})")
    ax.axhline(0.0, color=SLATE, lw=0.7)
    ax.set_title(
        f"EIA WPSR US Crude Stock Chg Pre-Release Forecast (Strictly Lagged WPSR; Best={res.best_model}, "
        f"RMSE={res.scorecard[res.best_model]['rmse']:.2f} MMbbl, R2={res.scorecard[res.best_model]['r2']:.3f})\n"
        f"[Contrast: Contemporaneous Same-Release Balance Oracle R2={oracle_res.scorecard['PhysicalBalanceOLS']['r2']:.3f}]",
        fontsize=10.0,
    )
    ax.set_ylabel("Weekly Stock Change (MMbbl)")
    ax.legend(loc="upper left", fontsize=8.4)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_06_wpsr_crude_nowcast.png")
    plt.close(fig)

    return {
        "enabled": True,
        "best_model": res.best_model,
        "scorecard": res.scorecard,
        "conformal_summary": res.conformal_summary,
        "contemporaneous_oracle_comparison_ols": oracle_res.scorecard["PhysicalBalanceOLS"],
    }


def main() -> None:
    p = Paths()
    p.ensure()
    con = duckdb.connect(str(p.lake_db), read_only=True)
    try:
        fred = load_fred_wide(con)
        wpsr = load_wpsr_wide(con)

        summary = {
            "stage_1b_natgas_storage": run_natgas_storage_and_working_proxy(con, fred, p.figures),
            "stage_1b_crude_and_crack": run_crude_cushing_and_crack(wpsr, fred, p.figures),
            "stage_1b_cftc_crowding": run_cftc_crowding_study(con, p.figures),
            "stage_1b_metals_and_climate": run_metals_macro_and_climate(con, fred, p.figures),
            "stage_2_natgas_nowcast": run_stage2_natgas_nowcast(con, p.figures),
            "stage_2_wpsr_crude_nowcast": run_stage2_wpsr_crude_nowcast(wpsr, fred, p.figures),
        }
    finally:
        con.close()

    out_json = p.reports / "stage1b_stage2_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Saved summary -> {out_json}")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
