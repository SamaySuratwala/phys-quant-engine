"""Gen 4.2 Live-API Physical Desk Models: 10Y EU Gas Convexity, ERCOT RT+AS BESS, Ags & Maritime AIS.

Executes 4 institutional physical models on 100% live primary government/exchange/ISO feeds
(cached strictly inside gitignored ``data/raw/public/live_feeds/``):
  1. 10-Year EU Gas Storage Convexity & LNG Send-Out Regime (GIE AGSI+ & ALSI, 2016-2026)
  2. ERCOT HB_HOUSTON Day-Ahead vs. Real-Time 15-min vs. DA+Ancillary Services Co-Opt BESS LP
  3. Global Agriculture: USDA NASS Causal Yield Surprises, Soybean Crush & UN Comtrade Exports
  4. North Sea Maritime AIS Congestion & Floating-Storage Analytics (BarentsWatch IMO-Filtered)

Outputs:
  - ``outputs/reports/gen4_2_summary.json``
  - ``outputs/figures/fig_19_eu_gas_storage_and_lng_regime.png``
  - ``outputs/figures/fig_20_bess_coopt_agri_maritime.png``
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import duckdb
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from physquant.config import Paths  # noqa: E402
from physquant.data.live_physical_feeds import (  # noqa: E402
    fetch_barentswatch_ais_vessels,
    fetch_gie_agsi_cached,
    fetch_gie_alsi_lng,
    fetch_gie_iip_outages,
    fetch_gridstatus_ercot_rt_and_as,
    fetch_gridstatus_hub_lmp,
    fetch_un_comtrade_hs,
    fetch_usda_nass_national_yields,
    load_dotenv_if_present,
)
from physquant.models.agri_balances import (  # noqa: E402
    analyze_agri_crush_and_yield_elasticity,
    compute_causal_yield_surprises,
)
from physquant.models.eu_gas_regime import analyze_eu_gas_storage_convexity  # noqa: E402
from physquant.models.maritime_ais import analyze_barentswatch_ais_snapshot  # noqa: E402
from physquant.options.bess_arb import BESSSpec, optimize_bess_coopt_da_rt_as  # noqa: E402


def _style_dark_axes(fig: plt.Figure, axes: np.ndarray) -> None:
    fig.patch.set_facecolor("#0b0f17")
    for ax in np.ravel(axes):
        ax.set_facecolor("#121826")
        ax.tick_params(colors="#cbd5e1", labelsize=8.3)
        for sp in ax.spines.values():
            sp.set_color("#2a3548")
        ax.grid(alpha=0.18, color="#94a3b8")


def main() -> None:
    t0 = time.perf_counter()
    load_dotenv_if_present(REPO_ROOT / ".env")
    p = Paths()
    p.ensure()
    cache_dir = p.raw_public / "live_feeds"
    cache_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(p.lake_db), read_only=True, config={"threads": 2})
    try:
        wb = con.execute("SELECT * FROM world_bank_monthly ORDER BY month_date").fetchdf()
        rbob_df = con.execute(
            "SELECT obs_date, value FROM fred_series WHERE series_id = 'DGASNYH' ORDER BY obs_date"
        ).fetchdf()
    finally:
        con.close()
    rbob_series = pd.Series(
        rbob_df["value"].to_numpy(dtype=float),
        index=pd.to_datetime(rbob_df["obs_date"]),
    )
    print(f"[Gen4.2] Loaded DuckDB wb={len(wb)}, rbob={len(rbob_series)} in {time.perf_counter()-t0:.2f}s", flush=True)

    summary: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. 10-Year EU Gas Storage Convexity & LNG Regasification (GIE AGSI+ & ALSI)
    # ------------------------------------------------------------------
    print("[Gen4.2] Fetching/loading 10-year GIE AGSI+ & ALSI...", flush=True)
    agsi_df = fetch_gie_agsi_cached(country="EU", start_date="2016-01-01", cache_dir=cache_dir)
    alsi_df = fetch_gie_alsi_lng(country="EU", start_date="2016-01-01", cache_dir=cache_dir)
    banded_eu, eu_summary = analyze_eu_gas_storage_convexity(agsi_df, wb, alsi_df=alsi_df)
    try:
        eu_summary["gie_iip_active_outages"] = fetch_gie_iip_outages(status="active", size=50)
    except Exception as exc:
        print(f"[Gen4.2] GIE IIP optional snapshot skipped: {type(exc).__name__}", flush=True)
    summary["eu_gas_storage_convexity"] = eu_summary
    print(
        f"[Gen4.2] EU Gas done: AGSI={len(agsi_df)}d, ALSI={len(alsi_df)}d, "
        f"Latest={eu_summary['latest_storage']['full_pct']}% (vs 5y med {eu_summary['latest_storage']['seasonal_5y_median_pct']}%), "
        f"HAC R2={eu_summary['hac_convexity_regression']['r2']}",
        flush=True,
    )

    # Figure 19: EU Gas Storage 10Y Seasonal Band, EU LNG Send-Out & Convexity Scatter
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6), dpi=160)
    _style_dark_axes(fig, axes)

    ax = axes[0]
    b_plot = banded_eu[banded_eu["gas_day"] >= pd.Timestamp("2018-01-01")]
    ax.fill_between(
        b_plot["gas_day"],
        b_plot["seasonal_p10_pct"],
        b_plot["seasonal_p90_pct"],
        color="#38bdf8",
        alpha=0.22,
        label="Causal 5Y P10-P90 Band",
    )
    ax.plot(b_plot["gas_day"], b_plot["seasonal_median_pct"], color="#94a3b8", ls="--", lw=1.2, label="Causal 5Y Median")
    ax.plot(b_plot["gas_day"], b_plot["full_pct"], color="#d4aa4f", lw=1.9, label="EU-27 Storage (% Full)")
    ax.set_title("EU-27 Underground Gas Storage vs Causal 5Y Band (GIE AGSI+)", color="#f8fafc", fontsize=9.2)
    ax.set_ylabel("Storage Fullness (%)", color="#94a3b8", fontsize=8.5)
    ax.legend(fontsize=7.3, facecolor="#0b0f17", edgecolor="#2a3548", labelcolor="#e2e8f0")

    ax = axes[1]
    al_p = alsi_df[alsi_df["gas_day"] >= pd.Timestamp("2018-01-01")].copy()
    al_p["so_30d"] = al_p["send_out_gwh_d"].rolling(30, min_periods=5).mean()
    ax.plot(al_p["gas_day"], al_p["so_30d"], color="#34d399", lw=1.9, label="30d Mean LNG Send-Out (GWh/d)")
    ax_r = ax.twinx()
    ax_r.plot(al_p["gas_day"], al_p["lng_inventory_gwh"].rolling(30, min_periods=5).mean() / 1000.0, color="#a78bfa", lw=1.4, ls="--", label="LNG Tank Inv (TWh)")
    ax_r.tick_params(colors="#a78bfa", labelsize=8.0)
    ax_r.set_ylabel("EU LNG Tank Inventory (TWh)", color="#a78bfa", fontsize=8.2)
    ax.set_title("EU LNG Terminal Regasification Send-Out (GIE ALSI)", color="#f8fafc", fontsize=9.4)
    ax.set_ylabel("Send-Out (GWh/day)", color="#34d399", fontsize=8.5)

    ax = axes[2]
    b_m = banded_eu.assign(month_date=banded_eu["gas_day"].dt.to_period("M").dt.to_timestamp()).groupby("month_date", as_index=False)["storage_deficit_pct"].mean()
    wb_m = wb.assign(month_date=pd.to_datetime(wb["month_date"]).dt.to_period("M").dt.to_timestamp())
    sc = b_m.merge(wb_m[["month_date", "natgas_eu_mmbtu", "natgas_us_mmbtu"]].dropna(), on="month_date").dropna()
    sc["ttf_hh"] = sc["natgas_eu_mmbtu"] - sc["natgas_us_mmbtu"]
    ax.scatter(sc["storage_deficit_pct"], sc["ttf_hh"], c=sc["month_date"].dt.year, cmap="plasma", s=26, alpha=0.82)
    xs = np.linspace(0.0, max(float(sc["storage_deficit_pct"].max()), 1.0), 60)
    coefs = eu_summary["hac_convexity_regression"]["coefficients"]
    b0 = coefs["intercept"]["beta"]
    b1 = coefs["storage_deficit_pct"]["beta"]
    b2 = coefs["storage_deficit_sq"]["beta"]
    ax.plot(xs, b0 + b1 * xs + b2 * (xs**2), color="#f87171", lw=2.0, label=f"HAC Convex Fit (R2={eu_summary['hac_convexity_regression']['r2']:.2f})")
    ax.set_title("Storage Deficit vs TTF-HH Spread Convexity", color="#f8fafc", fontsize=9.4)
    ax.set_xlabel("Causal Storage Deficit Below 5Y Median (%)", color="#94a3b8", fontsize=8.4)
    ax.set_ylabel("EU TTF - US HH Spread ($/MMBtu)", color="#94a3b8", fontsize=8.4)
    ax.legend(fontsize=7.4, facecolor="#0b0f17", edgecolor="#2a3548", labelcolor="#e2e8f0")

    fig.tight_layout()
    fig19 = p.figures / "fig_19_eu_gas_storage_and_lng_regime.png"
    fig.savefig(fig19, facecolor=fig.get_facecolor())
    plt.close(fig)

    # ------------------------------------------------------------------
    # 2. ERCOT HB_HOUSTON DA vs RT-15m vs DA + Ancillary Services Co-Opt BESS LP
    # ------------------------------------------------------------------
    print("[Gen4.2] Fetching/loading ERCOT DA, RT-15m & Ancillary Services (GridStatus.io)...", flush=True)
    da_erco, _ = fetch_gridstatus_hub_lmp(
        "ERCO", start_time="2026-06-25T00:00:00Z", end_time="2026-12-22T00:00:00Z", cache_dir=cache_dir
    )
    rt_erco, as_erco = fetch_gridstatus_ercot_rt_and_as(
        start_time="2026-06-25T00:00:00Z", end_time="2026-12-22T00:00:00Z", location="HB_HOUSTON", cache_dir=cache_dir
    )
    coopt_res = optimize_bess_coopt_da_rt_as(da_erco, rt_erco, as_erco, BESSSpec(power_mw=100.0, duration_hours=4.0))
    summary["ercot_bess_da_rt_as_coopt"] = coopt_res
    print(
        f"[Gen4.2] ERCOT BESS Co-Opt done: DA-only=${coopt_res['da_only_usd_per_kw_yr']:.2f}/kW-yr | "
        f"RT-15m=${coopt_res['rt_15m_only_usd_per_kw_yr']:.2f}/kW-yr | "
        f"DA+AS Co-Opt=${coopt_res['coopt_da_plus_as_usd_per_kw_yr']:.2f}/kW-yr "
        f"({coopt_res['as_uplift_multiple_vs_da']:.2f}x DA-only, AS share={coopt_res['ancillary_share_of_gross_pct']}%)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. Global Agriculture & Bilateral UN Comtrade Flows
    # ------------------------------------------------------------------
    print("[Gen4.2] Fetching/loading USDA NASS Corn/Soybean yields & UN Comtrade flows...", flush=True)
    corn_y = fetch_usda_nass_national_yields("CORN", start_year=2000, cache_dir=cache_dir)
    soy_y = fetch_usda_nass_national_yields("SOYBEANS", start_year=2000, cache_dir=cache_dir)
    comtrade_cache = cache_dir / "un_comtrade_us_2024_multi.json"
    if comtrade_cache.exists():
        comtrade_flows = json.loads(comtrade_cache.read_text(encoding="utf-8"))
    else:
        comtrade_flows = {}
        hs_map = {
            "Crude_Oil_HS2709": "2709",
            "Refined_Products_HS2710": "2710",
            "NatGas_LNG_HS2711": "2711",
            "Soybeans_HS1201": "1201",
            "Corn_HS1005": "1005",
        }
        if os.getenv("COMTRADE_API_KEY", "").strip():
            for label, code in hs_map.items():
                try:
                    res_c = fetch_un_comtrade_hs(reporter_code="842", period="2024", cmd_code=code, flow_code="X")
                    comtrade_flows[label] = {
                        "hs_code": code,
                        "export_usd_bn": round(res_c["primary_value_usd"] / 1e9, 2),
                        "net_weight_mt": round(res_c["net_weight_kg"] / 1e9, 2),
                    }
                    time.sleep(0.5)
                except Exception as exc:
                    print(f"[Gen4.2] Comtrade {label} skipped: {type(exc).__name__}", flush=True)
        if comtrade_flows:
            comtrade_cache.write_text(json.dumps(comtrade_flows, indent=2), encoding="utf-8")

    _, agri_summary = analyze_agri_crush_and_yield_elasticity(
        wb, corn_y, soy_y, rbob_monthly=rbob_series, comtrade_flows=comtrade_flows
    )
    summary["global_agriculture_and_trade"] = agri_summary
    print(
        f"[Gen4.2] Ags done: Corn 2026={agri_summary['corn_yield_elasticity'].get('latest_yield_bu_acre')} bu/ac "
        f"(elast={agri_summary['corn_yield_elasticity'].get('elasticity_pct_ret_per_1pct_yield')}), "
        f"Comtrade HS flows={len(comtrade_flows)}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. Live BarentsWatch North Sea Maritime Tanker & Bulk AIS Analytics
    # ------------------------------------------------------------------
    print("[Gen4.2] Fetching live BarentsWatch IMO-filtered AIS snapshot...", flush=True)
    vessels = fetch_barentswatch_ais_vessels()
    ais_df, ais_summary = analyze_barentswatch_ais_snapshot(vessels)
    summary["maritime_north_sea_ais"] = ais_summary
    print(
        f"[Gen4.2] AIS done: total_obs={ais_summary['total_vessels_observed']} | "
        f"IMO Tankers (80-89)={ais_summary['tankers']['total']} (anchored={ais_summary['tankers']['anchored_congestion_ratio_pct']}%) | "
        f"IMO Bulk/Cargo (70-79)={ais_summary['dry_bulk_cargo']['total']}",
        flush=True,
    )

    # Figure 20: 2x2 Panel — ERCOT BESS Co-Opt, USDA Yield Surprises, UN Comtrade Exports & BarentsWatch Tanker AIS
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.2), dpi=155)
    _style_dark_axes(fig, axes)

    # Top-Left: ERCOT BESS Strategy Comparison (DA-Only vs RT-15m vs DA+AS Co-Opt)
    ax = axes[0, 0]
    labels_b = ["DA Energy\nOnly", "RT 15-Min\nEnergy Only", "DA + Ancillary\nCo-Optimized"]
    vals_b = [
        coopt_res["da_only_usd_per_kw_yr"],
        coopt_res["rt_15m_only_usd_per_kw_yr"],
        coopt_res["coopt_da_plus_as_usd_per_kw_yr"],
    ]
    bars = ax.bar(np.arange(3), vals_b, color=["#38bdf8", "#a78bfa", "#34d399"], width=0.52)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(labels_b, fontsize=8.8)
    ax.set_ylabel("Annualized Net Revenue ($/kW-yr)", color="#94a3b8", fontsize=8.6)
    ax.set_title(
        f"ERCOT HB_HOUSTON 100MW/400MWh BESS ({coopt_res['as_uplift_multiple_vs_da']:.2f}x AS Co-Opt Uplift)",
        color="#f8fafc",
        fontsize=9.6,
    )
    for b, v in zip(bars, vals_b, strict=True):
        ax.text(b.get_x() + b.get_width() / 2.0, v + max(vals_b) * 0.025, f"${v:.1f}", ha="center", color="#f8fafc", fontsize=8.5, fontweight="bold")

    # Top-Right: USDA NASS Causal Yield Surprises (Corn & Soybeans)
    ax = axes[0, 1]
    cy = compute_causal_yield_surprises(corn_y).dropna(subset=["yield_surprise_pct"])
    sy = compute_causal_yield_surprises(soy_y).dropna(subset=["yield_surprise_pct"])
    ax.bar(cy["year"] - 0.18, cy["yield_surprise_pct"], width=0.35, color="#d4aa4f", alpha=0.85, label="US Corn Surprise (%)")
    ax.bar(sy["year"] + 0.18, sy["yield_surprise_pct"], width=0.35, color="#34d399", alpha=0.85, label="US Soybean Surprise (%)")
    ax.axhline(0.0, color="#94a3b8", lw=0.9)
    ax.set_title("USDA NASS Causal Expanding-Trend Yield Surprises (2008-2026)", color="#f8fafc", fontsize=9.6)
    ax.set_ylabel("Yield Surprise vs Causal Trend (%)", color="#94a3b8", fontsize=8.6)
    ax.legend(fontsize=7.6, facecolor="#0b0f17", edgecolor="#2a3548", labelcolor="#e2e8f0")

    # Bottom-Left: UN Comtrade 2024 US Physical Exports ($B)
    ax = axes[1, 0]
    if comtrade_flows:
        c_names = [k.replace("_", " ").replace("HS", "HS-") for k in comtrade_flows.keys()]
        c_vals = [v["export_usd_bn"] for v in comtrade_flows.values()]
        order = np.argsort(c_vals)
        ax.barh(np.arange(len(c_names)), [c_vals[i] for i in order], color="#38bdf8", height=0.55)
        ax.set_yticks(np.arange(len(c_names)))
        ax.set_yticklabels([c_names[i] for i in order], fontsize=8.4)
        for idx_y, i in enumerate(order):
            ax.text(c_vals[i] + max(c_vals) * 0.015, idx_y, f"${c_vals[i]:.1f}B", va="center", color="#e2e8f0", fontsize=8.2)
    ax.set_title("UN Comtrade 2024 Official US Physical Commodity Exports ($B)", color="#f8fafc", fontsize=9.6)
    ax.set_xlabel("Annual Export Value ($ Billions USD)", color="#94a3b8", fontsize=8.6)

    # Bottom-Right: Live BarentsWatch North Sea / Norwegian Sea Tankers & Bulk AIS Spatial Map
    ax = axes[1, 1]
    if not ais_df.empty:
        sub_a = ais_df[(ais_df["lon"] >= -10) & (ais_df["lon"] <= 35) & (ais_df["lat"] >= 54) & (ais_df["lat"] <= 74)]
        cargo_p = sub_a[~sub_a["is_tanker"]]
        tank_u = sub_a[sub_a["is_tanker"] & (sub_a["sog_kt"] >= 2.0)]
        tank_a = sub_a[sub_a["is_tanker"] & (sub_a["sog_kt"] < 2.0)]
        ax.scatter(cargo_p["lon"], cargo_p["lat"], s=9, color="#64748b", alpha=0.45, label=f"Dry Bulk/Cargo ({len(cargo_p)})")
        ax.scatter(tank_u["lon"], tank_u["lat"], s=20, color="#34d399", alpha=0.85, label=f"Tankers Underway ({len(tank_u)})")
        ax.scatter(tank_a["lon"], tank_a["lat"], s=22, color="#f87171", alpha=0.85, marker="^", label=f"Tankers Anchored/Moored ({len(tank_a)})")
    ax.set_title(
        f"Live North Sea AIS: {ais_summary['tankers']['total']} Tankers ({ais_summary['tankers']['anchored_congestion_ratio_pct']}% Anchored)",
        color="#f8fafc",
        fontsize=9.4,
    )
    ax.set_xlabel("Longitude (E)", color="#94a3b8", fontsize=8.5)
    ax.set_ylabel("Latitude (N)", color="#94a3b8", fontsize=8.5)
    ax.legend(fontsize=7.3, facecolor="#0b0f17", edgecolor="#2a3548", labelcolor="#e2e8f0")

    fig.tight_layout()
    fig20 = p.figures / "fig_20_bess_coopt_agri_maritime.png"
    fig.savefig(fig20, facecolor=fig.get_facecolor())
    plt.close(fig)

    out_json = p.reports / "gen4_2_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Gen4.2] Saved {out_json}, {fig19.name}, {fig20.name} in {time.perf_counter()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
