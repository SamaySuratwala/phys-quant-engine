"""Gen 4 Global Physical Trading Suite: LNG Arb, Refinery LP, BESS Arbitrage & Europe Gas.

Reads 100% live primary public tables from ``data/lake/physquant.duckdb`` and produces:
  - ``outputs/reports/gen4_summary.json``
  - ``outputs/figures/fig_16_global_lng_arb.png``
  - ``outputs/figures/fig_17_refinery_blending_lp.png``
  - ``outputs/figures/fig_18_bess_battery_arb.png``
"""

from __future__ import annotations

import json
import sys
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
from physquant.data.europe_energy import (  # noqa: E402
    analyze_europe_gas_coal_switching,
    fetch_gie_agsi_storage,
)
from physquant.data.live_physical_feeds import (  # noqa: E402
    fetch_barentswatch_ais_tankers,
    fetch_electricity_maps_carbon,
    fetch_gie_alsi_lng,
    fetch_gie_iip_outages,
    fetch_gridstatus_hub_lmp,
    fetch_un_comtrade_hs,
    load_dotenv_if_present,
)
from physquant.models.lng_arb import (  # noqa: E402
    LNGVoyageSpec,
    charter_rate_sensitivity_grid,
    compute_lng_netback_panel,
    estimate_lng_export_arb_elasticity,
    evaluate_destination_flexibility_option,
)
from physquant.models.power_spark import build_daily_grid_panel  # noqa: E402
from physquant.options.bess_arb import (  # noqa: E402
    BESSSpec,
    duration_sensitivity_sweep,
    optimize_bess_dispatch,
    synthesize_eia930_merit_order_hourly_prices,
)
from physquant.options.refinery_lp import (  # noqa: E402
    ProductPriceDeck,
    backtest_historical_refinery_lp,
    solve_refinery_slate_lp,
)


def _style_dark_axes(fig: plt.Figure, axes: np.ndarray) -> None:
    fig.patch.set_facecolor("#0b0f17")
    for ax in np.ravel(axes):
        ax.set_facecolor("#121826")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#2a3548")
        ax.grid(alpha=0.18, color="#94a3b8")


def main() -> None:
    import os
    import time

    t0 = time.perf_counter()
    load_dotenv_if_present(REPO_ROOT / ".env")
    print("[Gen4] Loading DuckDB lake...", flush=True)
    p = Paths()
    p.ensure()
    con = duckdb.connect(str(p.lake_db), read_only=True, config={"threads": 2})
    try:
        wb = con.execute("SELECT * FROM world_bank_monthly ORDER BY month_date").fetchdf()
        lng_exp = con.execute("SELECT * FROM eia_lng_exports ORDER BY month_date").fetchdf()
        fred = con.execute(
            "SELECT series_id, obs_date, value FROM fred_series "
            "WHERE series_id IN ('DCOILWTICO','DCOILBRENTEU','DGASNYH','DDFUELNYH','DPROPANEMBTX','DHHNGSP')"
        ).fetchdf()
        grid = con.execute(
            "SELECT iso, obs_date, fueltype, generation_mwh FROM eia_grid_daily "
            "WHERE iso IN ('ERCO','CISO','PJM') AND obs_date >= DATE '2025-01-01'"
        ).fetchdf()
    finally:
        con.close()
    print(f"[Gen4] DuckDB loaded in {time.perf_counter()-t0:.2f}s (wb={len(wb)}, fred={len(fred)}, grid={len(grid)})", flush=True)

    # ------------------------------------------------------------------
    # 1. Global LNG Netback Arbitrage & Destination Flexibility Option
    # ------------------------------------------------------------------
    lng_spec = LNGVoyageSpec()
    lng_panel = compute_lng_netback_panel(wb, spec=lng_spec, use_cape_for_asia=False)
    lng_flex = evaluate_destination_flexibility_option(lng_panel, start_date="2016-01-01", spec=lng_spec)
    lng_elast = estimate_lng_export_arb_elasticity(lng_panel, lng_exp, start_date="2018-01-01")
    charter_grid = charter_rate_sensitivity_grid(lng_panel, start_date="2016-01-01")
    eu_switch = analyze_europe_gas_coal_switching(wb, eua_carbon_usd_tco2=72.0, start_date="2015-01-01")

    # Figure 16: Global LNG Netbacks, Inter-Basin Spread & Charter Rerouting
    sub_lng = lng_panel[lng_panel["month_date"] >= pd.Timestamp("2016-01-01")].copy()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), dpi=160)
    _style_dark_axes(fig, axes)

    ax = axes[0]
    ax.plot(sub_lng["month_date"], sub_lng["arb_eu_srmc"], color="#38bdf8", lw=1.8, label="USGC -> NW Europe (TTF)")
    ax.plot(sub_lng["month_date"], sub_lng["arb_asia_srmc"], color="#d4aa4f", lw=1.8, label="USGC -> NE Asia (JKM/Panama)")
    ax.axhline(0.0, color="#f87171", ls="--", lw=1.1, label="SRMC Shut-In Floor ($0)")
    ax.set_title("USGC LNG Export SRMC Netback Arb ($/MMBtu)", color="#f8fafc", fontsize=10.2)
    ax.set_ylabel("SRMC Netback Margin ($/MMBtu)", color="#94a3b8", fontsize=8.8)
    ax.legend(fontsize=7.5, facecolor="#0b0f17", edgecolor="#2a3548", labelcolor="#e2e8f0")

    ax = axes[1]
    spread = sub_lng["asia_minus_eu_netback"]
    ax.fill_between(sub_lng["month_date"], spread, 0.0, where=spread >= 0, color="#d4aa4f", alpha=0.55, label="Asia Pulls USGC")
    ax.fill_between(sub_lng["month_date"], spread, 0.0, where=spread < 0, color="#38bdf8", alpha=0.55, label="Europe Pulls USGC")
    ax.axhline(0.0, color="#94a3b8", lw=0.9)
    ax.set_title(
        f"Inter-Basin Spread (Diversion Opt: +${lng_flex['diversion_option_value_usd_mmbtu']:.2f}/MMBtu)",
        color="#f8fafc",
        fontsize=10.0,
    )
    ax.set_ylabel("Asia - Europe FOB Netback ($/MMBtu)", color="#94a3b8", fontsize=8.8)
    ax.legend(fontsize=7.5, facecolor="#0b0f17", edgecolor="#2a3548", labelcolor="#e2e8f0")

    ax = axes[2]
    rates_k = [r["charter_usd_day"] / 1000.0 for r in charter_grid]
    ax.plot(rates_k, [r["nwe_logistics_usd_mmbtu"] for r in charter_grid], marker="o", color="#38bdf8", lw=2.0, label="USGC -> NW Europe (26d)")
    ax.plot(rates_k, [r["asia_panama_logistics_usd_mmbtu"] for r in charter_grid], marker="s", color="#d4aa4f", lw=2.0, label="USGC -> Asia Panama (49d)")
    ax.plot(rates_k, [r["asia_cape_logistics_usd_mmbtu"] for r in charter_grid], marker="^", color="#f87171", lw=2.0, label="USGC -> Asia Cape (78d)")
    ax.set_title("LNGC Charter Rate vs Delivered Freight + BOG", color="#f8fafc", fontsize=10.2)
    ax.set_xlabel("MEGI LNGC Spot Charter ($k/day)", color="#94a3b8", fontsize=8.8)
    ax.set_ylabel("Freight + BOG + Regas ($/MMBtu)", color="#94a3b8", fontsize=8.8)
    ax.legend(fontsize=7.5, facecolor="#0b0f17", edgecolor="#2a3548", labelcolor="#e2e8f0")

    fig.tight_layout()
    fig16 = p.figures / "fig_16_global_lng_arb.png"
    fig.savefig(fig16, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Gen4] LNG + Europe done at {time.perf_counter()-t0:.2f}s", flush=True)

    # ------------------------------------------------------------------
    # 2. CVXPY Multi-Crude Refinery Assay Blending LP & Shadow Prices
    # ------------------------------------------------------------------
    fred["obs_date"] = pd.to_datetime(fred["obs_date"])
    fred_wide = fred.pivot_table(index="obs_date", columns="series_id", values="value", aggfunc="last").sort_index()
    ref_hist, ref_summary = backtest_historical_refinery_lp(fred_wide, freq="ME")

    # Latest-month snapshot for detailed grade-by-grade breakeven table
    latest_row = fred_wide[["DCOILWTICO", "DCOILBRENTEU", "DGASNYH", "DDFUELNYH", "DPROPANEMBTX"]].dropna().iloc[-1]
    latest_wti = float(latest_row["DCOILWTICO"])
    latest_deck = ProductPriceDeck(
        wti_bbl=latest_wti,
        brent_bbl=float(latest_row["DCOILBRENTEU"]),
        rbob_bbl=float(latest_row["DGASNYH"]) * 42.0,
        ulsd_bbl=float(latest_row["DDFUELNYH"]) * 42.0,
        jet_bbl=float(latest_row["DDFUELNYH"]) * 42.0 * 0.985,
        resid_bbl=latest_wti * 0.80,
        lpg_bbl=float(latest_row["DPROPANEMBTX"]) * 42.0,
    )
    latest_lp = solve_refinery_slate_lp(latest_deck)

    # Figure 17: Refinery Multi-Crude Blending LP
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), dpi=160)
    _style_dark_axes(fig, axes)

    ax = axes[0]
    ax.plot(ref_hist["date"], ref_hist["lp_margin_usd_bbl"], color="#34d399", lw=1.8, label="Optimal 5-Crude LP Margin")
    ax.plot(ref_hist["date"], ref_hist["static_wti_margin_usd_bbl"], color="#94a3b8", lw=1.4, ls="--", label="Static 100% WTI Margin")
    ax.set_title(
        f"250 kbpd USGC LP Margin (+${ref_summary['mean_blending_alpha_usd_bbl']:.2f}/bbl Alpha)",
        color="#f8fafc",
        fontsize=10.0,
    )
    ax.set_ylabel("Net Refining Margin ($/bbl)", color="#94a3b8", fontsize=8.8)
    ax.legend(fontsize=7.5, facecolor="#0b0f17", edgecolor="#2a3548", labelcolor="#e2e8f0")

    ax = axes[1]
    grades = latest_lp["grades"]
    names = [g["crude"].replace("_", "\n") for g in grades]
    indiff = [g["breakeven_value_usd_bbl"] - g["crude_cost_usd_bbl"] for g in grades]
    colors = ["#34d399" if v >= 0 else "#f87171" for v in indiff]
    bars = ax.bar(np.arange(len(names)), indiff, color=colors, width=0.58)
    ax.axhline(0.0, color="#94a3b8", lw=0.9)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, fontsize=8.0)
    ax.set_title("Marginal Cargo Edge: Breakeven - Cost ($/bbl)", color="#f8fafc", fontsize=10.0)
    ax.set_ylabel("Indifference Edge ($/bbl)", color="#94a3b8", fontsize=8.8)
    for b, g in zip(bars, grades, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + (0.25 if b.get_height() >= 0 else -0.65),
            f"{g['intake_kbpd']:.0f}k",
            ha="center",
            color="#e2e8f0",
            fontsize=7.8,
        )

    ax = axes[2]
    ax.plot(ref_hist["date"], ref_hist["coker_shadow_usd_bbl"], color="#d4aa4f", lw=1.7, label="Coker/Resid Shadow ($/bbl)")
    ax.plot(ref_hist["date"], ref_hist["sulfur_shadow_usd_pct"], color="#a78bfa", lw=1.5, label="Sulfur SRU Shadow ($/%S-bbl)")
    ax.set_title("Dual Bottleneck Shadow Prices (2006-2026)", color="#f8fafc", fontsize=10.0)
    ax.set_ylabel("Marginal Constraint Shadow ($/unit)", color="#94a3b8", fontsize=8.8)
    ax.legend(fontsize=7.5, facecolor="#0b0f17", edgecolor="#2a3548", labelcolor="#e2e8f0")

    fig.tight_layout()
    fig17 = p.figures / "fig_17_refinery_blending_lp.png"
    fig.savefig(fig17, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Gen4] Refinery LP done at {time.perf_counter()-t0:.2f}s", flush=True)

    # ------------------------------------------------------------------
    # 3. Grid-Scale 100 MW / 400 MWh BESS Arbitrage LP
    #    Uses REAL Settled Day-Ahead ISO Hub LMPs via GridStatus.io when
    #    GRIDSTATUS_API_KEY is present; falls back transparently to EIA-930 proxy.
    # ------------------------------------------------------------------
    grid_panel = build_daily_grid_panel(grid)
    hh_spot = fred_wide["DHHNGSP"].dropna()
    live_cache_dir = p.raw_public / "live_feeds"
    use_live_lmp = bool(os.getenv("GRIDSTATUS_API_KEY", "").strip())

    iso_results: dict[str, dict] = {}
    erco_hourly_df = None
    erco_opt = None
    erco_dur_sweep = None
    any_settled_lmp = False
    for iso in ("ERCO", "CISO", "PJM"):
        h_df = None
        meta = None
        if use_live_lmp:
            try:
                h_df, meta = fetch_gridstatus_hub_lmp(
                    iso,
                    start_time="2026-06-25T00:00:00Z",
                    end_time="2026-12-22T00:00:00Z",
                    cache_dir=live_cache_dir,
                )
                if len(h_df) >= 24 * 30:
                    any_settled_lmp = True
                    time.sleep(1.3)
                else:
                    h_df = None
            except Exception as exc:
                print(f"[Gen4] GridStatus.io fallback to EIA-930 proxy for {iso}: {type(exc).__name__}", flush=True)
                h_df = None
        if h_df is None or meta is None:
            h_df, meta = synthesize_eia930_merit_order_hourly_prices(grid_panel, hh_spot, iso=iso, n_days=180)
        opt = optimize_bess_dispatch(h_df["lmp_usd_mwh"].to_numpy(dtype=float), BESSSpec(power_mw=100.0, duration_hours=4.0))
        iso_results[iso] = {
            "price_meta": meta,
            "bess_4h": {k: v for k, v in opt.items() if k not in {"charge_mw", "discharge_mw", "soc_mwh"}},
        }
        if iso == "ERCO":
            erco_hourly_df = h_df
            erco_opt = opt
            erco_dur_sweep = duration_sensitivity_sweep(h_df["lmp_usd_mwh"].to_numpy(dtype=float), power_mw=100.0)

    # Figure 18: BESS Arbitrage Dispatch, Duration Curve & ISO Comparison
    assert erco_hourly_df is not None and erco_opt is not None and erco_dur_sweep is not None
    bess_label = "Settled DA LMP (GridStatus.io)" if any_settled_lmp else "EIA-930 Merit-Order Proxy"
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), dpi=160)
    _style_dark_axes(fig, axes)

    # Panel 1: Average 24h diurnal LMP + Charge/Discharge profile in ERCOT
    ax = axes[0]
    tmp = erco_hourly_df.copy()
    tmp["chg_mw"] = erco_opt["charge_mw"]
    tmp["dis_mw"] = erco_opt["discharge_mw"]
    diurnal = tmp.groupby("hour")[["lmp_usd_mwh", "chg_mw", "dis_mw"]].mean()
    ax.bar(diurnal.index, diurnal["dis_mw"], color="#34d399", alpha=0.75, label="Discharge (MW)")
    ax.bar(diurnal.index, -diurnal["chg_mw"], color="#f87171", alpha=0.75, label="Charge (MW)")
    ax2 = ax.twinx()
    ax2.plot(diurnal.index, diurnal["lmp_usd_mwh"], color="#d4aa4f", lw=2.2, label="Hourly LMP ($/MWh)")
    ax2.tick_params(colors="#d4aa4f", labelsize=8.2)
    ax2.set_ylabel("Mean Hourly Price ($/MWh)", color="#d4aa4f", fontsize=8.5)
    ax.set_title("ERCOT HB_HOUSTON 100MW/400MWh Diurnal Dispatch" if any_settled_lmp else "ERCO 100MW/400MWh Optimal Diurnal Dispatch", color="#f8fafc", fontsize=9.6)
    ax.set_xlabel("Hour of Day (Local)", color="#94a3b8", fontsize=8.8)
    ax.set_ylabel("Power (+Discharge / -Charge MW)", color="#94a3b8", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=7.2, facecolor="#0b0f17", edgecolor="#2a3548", labelcolor="#e2e8f0")

    # Panel 2: Duration Sweep (1h..8h)
    ax = axes[1]
    durs = [r["duration_hours"] for r in erco_dur_sweep]
    ax.plot(durs, [r["revenue_usd_per_kw_yr"] for r in erco_dur_sweep], marker="o", color="#38bdf8", lw=2.2, label="$/kW-yr (Power Return)")
    ax_r = ax.twinx()
    ax_r.plot(durs, [r["revenue_usd_per_kwh_yr"] for r in erco_dur_sweep], marker="s", color="#a78bfa", lw=2.0, ls="--", label="$/kWh-yr (Storage Return)")
    ax_r.tick_params(colors="#a78bfa", labelsize=8.2)
    ax_r.set_ylabel("$/kWh-yr Installed Energy", color="#a78bfa", fontsize=8.5)
    ax.set_title("BESS Duration Curve (1h-8h Diminishing Marginal)", color="#f8fafc", fontsize=10.0)
    ax.set_xlabel("Storage Duration (Hours @ 100 MW)", color="#94a3b8", fontsize=8.8)
    ax.set_ylabel("$/kW-yr Installed Power", color="#38bdf8", fontsize=8.5)

    # Panel 3: Cross-ISO 4h BESS Revenue Comparison
    ax = axes[2]
    isos = list(iso_results.keys())
    revs = [iso_results[i]["bess_4h"]["revenue_usd_per_kw_yr"] for i in isos]
    spreads = [iso_results[i]["bess_4h"]["capture_spread_usd_mwh"] for i in isos]
    bars = ax.bar(np.arange(len(isos)), revs, color=["#d4aa4f", "#34d399", "#38bdf8"], width=0.52)
    ax.set_xticks(np.arange(len(isos)))
    ax.set_xticklabels(isos, fontsize=9.0)
    ax.set_title(f"4h BESS Net Arb by ISO ({bess_label})", color="#f8fafc", fontsize=9.4)
    ax.set_ylabel("Annualized Net Revenue ($/kW-yr)", color="#94a3b8", fontsize=8.8)
    for b, sp_v in zip(bars, spreads, strict=True):
        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + max(revs) * 0.03, f"spread ${sp_v:.0f}", ha="center", color="#e2e8f0", fontsize=8.0)

    fig.tight_layout()
    fig18 = p.figures / "fig_18_bess_battery_arb.png"
    fig.savefig(fig18, facecolor=fig.get_facecolor())
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Optional Live Primary-Source Physical Snapshot (Aggregate Scalars Only)
    # ------------------------------------------------------------------
    live_snap: dict[str, Any] = {}
    if os.getenv("GIE_API_KEY", "").strip():
        try:
            agsi_df = fetch_gie_agsi_storage(country="EU", start_date="2026-12-01")
            if not agsi_df.empty:
                last_a = agsi_df.iloc[-1]
                live_snap["gie_agsi_eu_gas_storage"] = {
                    "gas_day": str(last_a["gas_day"].date()),
                    "full_pct": round(float(last_a["full_pct"]), 2),
                    "gas_in_storage_twh": round(float(last_a["gas_in_storage_twh"]), 2),
                    "net_flow_gwh_d": round(float(last_a["net_flow_gwh_d"]), 1),
                    "attribution": "Gas Infrastructure Europe (GIE AGSI+)",
                }
        except Exception as exc:
            print(f"[Gen4] GIE AGSI+ skipped: {type(exc).__name__}", flush=True)
        try:
            alsi_df = fetch_gie_alsi_lng(country="EU", start_date="2026-12-15")
            if not alsi_df.empty:
                last_l = alsi_df.iloc[-1]
                live_snap["gie_alsi_eu_lng_terminals"] = {
                    "gas_day": str(last_l["gas_day"].date()),
                    "lng_inventory_k_m3": round(float(last_l["lng_inventory_k_m3"]), 2),
                    "lng_inventory_gwh": round(float(last_l["lng_inventory_gwh"]), 2),
                    "send_out_gwh_d": round(float(last_l["send_out_gwh_d"]), 1),
                    "attribution": "Gas Infrastructure Europe (GIE ALSI)",
                }
        except Exception as exc:
            print(f"[Gen4] GIE ALSI skipped: {type(exc).__name__}", flush=True)
        try:
            live_snap["gie_iip_remit_outages"] = fetch_gie_iip_outages(status="active", size=50)
        except Exception as exc:
            print(f"[Gen4] GIE IIP skipped: {type(exc).__name__}", flush=True)
    if os.getenv("BARENTSWATCH_CLIENT_ID", "").strip() and os.getenv("BARENTSWATCH_CLIENT_SECRET", "").strip():
        try:
            live_snap["barentswatch_north_sea_tankers"] = fetch_barentswatch_ais_tankers()
        except Exception as exc:
            print(f"[Gen4] BarentsWatch AIS snapshot skipped: {type(exc).__name__}", flush=True)
    if os.getenv("COMTRADE_API_KEY", "").strip():
        try:
            live_snap["un_comtrade_us_crude_exports_2024"] = fetch_un_comtrade_hs(
                reporter_code="842", period="2024", cmd_code="2709", flow_code="X"
            )
        except Exception as exc:
            print(f"[Gen4] UN Comtrade snapshot skipped: {type(exc).__name__}", flush=True)
    if os.getenv("ELECTRICITY_MAPS_API_KEY", "").strip():
        try:
            live_snap["electricity_maps_academic_de"] = fetch_electricity_maps_carbon(zone="DE")
        except Exception as exc:
            print(f"[Gen4] Electricity Maps snapshot skipped: {type(exc).__name__}", flush=True)

    summary = {
        "global_lng_arbitrage": {
            "destination_flexibility": lng_flex,
            "export_volume_elasticity_hac": lng_elast,
            "charter_sensitivity": charter_grid,
        },
        "europe_gas_coal_switching": eu_switch,
        "refinery_crude_blending_lp": {
            "historical_backtest": ref_summary,
            "latest_snapshot": latest_lp,
        },
        "bess_battery_arbitrage": {
            "price_source_summary": bess_label,
            "iso_4h_comparison": iso_results,
            "erco_duration_sweep": erco_dur_sweep,
        },
        "live_primary_feeds_snapshot": live_snap,
    }
    out_json = p.reports / "gen4_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_json}, {fig16.name}, {fig17.name}, {fig18.name}")
    print(
        f"[LNG] Flex FOB SRMC=${lng_flex['mean_flexible_fob_srmc_usd_mmbtu']:.2f}/MMBtu | "
        f"Diversion Option=+${lng_flex['diversion_option_value_usd_mmbtu']:.2f}/MMBtu "
        f"(${lng_flex['diversion_option_per_cargo_musd']:.2f}M/cargo) | "
        f"Peak=${lng_flex['peak_arb_event']['best_basin_srmc_usd_mmbtu']:.2f} ({lng_flex['peak_arb_event']['month']})"
    )
    print(
        f"[Refinery LP] Mean LP Margin=${ref_summary['mean_lp_margin_usd_bbl']:.2f}/bbl vs Static WTI=${ref_summary['mean_static_wti_margin_usd_bbl']:.2f}/bbl "
        f"(Blending Alpha=+${ref_summary['mean_blending_alpha_usd_bbl']:.2f}/bbl = ${ref_summary['annual_blending_alpha_250kbpd_musd']:.1f}M/yr on 250 kbpd)"
    )
    print(
        f"[BESS 4h] ERCO=${iso_results['ERCO']['bess_4h']['revenue_usd_per_kw_yr']:.1f}/kW-yr | "
        f"CISO=${iso_results['CISO']['bess_4h']['revenue_usd_per_kw_yr']:.1f}/kW-yr | "
        f"PJM=${iso_results['PJM']['bess_4h']['revenue_usd_per_kw_yr']:.1f}/kW-yr"
    )


if __name__ == "__main__":
    main()
