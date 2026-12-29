"""Run Gen 5.0 Full-Stack Global Primary API Squeeze & Generate Publication Figures.

Executes every onboarded Wave 1 + Wave 2 + Zero-Key primary physical API across:
  1. RTE France Consolidated 12-Endpoint Institutional Suite (Nuclear Availability, REMIT v7.1,
     Hydro Reserves, Load Error, Wind/Solar Forecast, EPEX FR BESS LP, Balancing ISP, Flows/NTC, EcoWatt/Tempo)
  2. ENTSO-E 8-Zone Pan-European BESS League Table + Cross-Border Spreads + DE-LU Forecast Error
  3. US Direct ISOs: ERCOT (DAM SPP + 5-AS Co-Opt BESS LP), MISO (DART Spread + BESS + LGI),
     ISO-NE (5-min RT LMP + Fuel Mix + Load Fcst), PJM (ready stub)
  4. Fingrid Nordic Deep Imbalance Regression & REE Spain ESIOS 6-Country EU + Iberian Fundamentals
  5. ENTSOG EU Gas Pipelines + UK National Gas MIPI + USDA FAS PSD/ESR + NASA FIRMS VIIRS Corridors + Terna
  6. Academic-ONLY Frontier Models (phys-quant-engine strictly):
     - Open Waters Global Maritime AIS 6-Chokepoint Snapshots
     - WattTime CAISO_NORTH 3-Objective Price x Shadow-Carbon x Health-Damage BESS Pareto LP
     - OpenElectricity Australian NEM + WEM 5-State BESS LP vs. Real AEMO Battery Fleet Dispatch

Outputs:
  - outputs/reports/gen5_0_full_api_squeeze.json
  - outputs/figures/fig_25_global_bess_league_table_eu_us_au.png
  - outputs/figures/fig_26_watttime_pareto_and_nem_battery_benchmark.png
  - outputs/figures/fig_27_rte_remit_firms_openwaters_chokepoints.png
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

for _env_p in (
    REPO_ROOT / ".env",
    REPO_ROOT.parent / ".env.local",
    Path.home() / ".motomachi-runtime" / "secrets" / "phys_quant_engine.env",
    Path.home() / ".motomachi-runtime" / "secrets" / ".env.local",
):
    if _env_p.exists():
        load_dotenv(_env_p, override=False)

from physquant.data.gen5_global_apis import (  # noqa: E402
    fetch_entsog_and_uk_gas_flows,
    fetch_ercot_direct_suite,
    fetch_isone_direct_suite,
    fetch_miso_direct_suite,
    fetch_nasa_firms_commodity_corridors,
    fetch_openwaters_global_ais_chokepoints,
    fetch_pjm_direct_ready,
    fetch_rte_france_full_stack,
    fetch_terna_italy_open_data,
    fetch_usda_fas_global_ag_balances,
    run_entsoe_pan_european_power_study,
    run_esios_iberian_power_study,
    run_fingrid_nordic_imbalance_study,
    run_openelectricity_nem_bess_and_fleet_benchmark,
    run_watttime_caiso_3obj_bess_coopt,
)

FIG_DIR = REPO_ROOT / "outputs" / "figures"
REP_DIR = REPO_ROOT / "outputs" / "reports"
FIG_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)


def _plot_fig25_global_bess(summary: dict) -> str:
    """Figure 25: Unified Global 4-Hour BESS Arbitrage League Table (EU ENTSO-E + US ISOs + AU NEM)."""
    bars: list[tuple[str, float, str]] = []
    entsoe_z = (summary.get("entsoe_pan_europe") or {}).get("zones") or {}
    for z, d in entsoe_z.items():
        if d.get("bess_4h_eur_per_kw_yr") is not None:
            bars.append((f"EU {z} (EUR)", float(d["bess_4h_eur_per_kw_yr"]), "#2563EB"))
    ercot = summary.get("ercot_direct") or {}
    if ercot.get("hb_houston_da_bess_usd_per_kw_yr") is not None:
        bars.append(("US ERCOT DA (USD)", float(ercot["hb_houston_da_bess_usd_per_kw_yr"]), "#059669"))
    coopt = (ercot.get("direct_da_plus_as_coopt") or {}).get("coopt_usd_per_kw_yr")
    if coopt is not None:
        bars.append(("US ERCOT DA+AS (USD)", float(coopt), "#047857"))
    miso_da = ((summary.get("miso_direct") or {}).get("da_stats") or {}).get("bess_4h_usd_per_kw_yr")
    if miso_da is not None:
        bars.append(("US MISO DA (USD)", float(miso_da), "#10B981"))
    miso_rt = ((summary.get("miso_direct") or {}).get("dart_spread") or {}).get("rt_bess_4h_usd_per_kw_yr")
    if miso_rt is not None:
        bars.append(("US MISO RT (USD)", float(miso_rt), "#34D399"))
    nem = (summary.get("openelectricity_nem_academic") or {}).get("nem_regions_bess_and_fleet") or {}
    for reg, d in nem.items():
        if d.get("bess_4h_aud_per_kw_yr") is not None:
            bars.append((f"AU {reg} (AUD)", float(d["bess_4h_aud_per_kw_yr"]), "#D97706"))

    bars.sort(key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=160)
    if bars:
        labels = [b[0] for b in bars]
        vals = [b[1] for b in bars]
        cols = [b[2] for b in bars]
        y_pos = np.arange(len(labels))
        ax.barh(y_pos, vals, color=cols, alpha=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        for i, v in enumerate(vals):
            ax.text(v + max(vals) * 0.012, i, f"{v:,.1f}", va="center", fontsize=8.5, fontweight="bold")
        ax.set_xlim(0, max(vals) * 1.12)
    ax.set_xlabel("Annualized 4-Hour BESS Net Revenue (Local Currency / kW-yr)", fontsize=10)
    ax.set_title(
        "Gen 5.0 Global 4-Hour BESS League Table (ENTSO-E, ERCOT, MISO, AEMO NEM)",
        fontsize=11.0,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out_p = FIG_DIR / "fig_25_global_bess_league_table_eu_us_au.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p.name


def _plot_fig26_watttime_and_nem(summary: dict) -> str:
    """Figure 26: WattTime CAISO_NORTH 3-Objective Pareto LP & AEMO NEM Battery LP vs Real Fleet."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=160)

    # Left: WattTime Pareto Frontier
    pf = (summary.get("watttime_caiso_pareto_academic") or {}).get("pareto_frontier") or []
    if pf:
        co2_vals = [float(x["net_co2_abated_tco2_per_yr"]) / 1000.0 for x in pf]
        rev_vals = [float(x["market_revenue_usd_per_kw_yr"]) for x in pf]
        ax1.plot(co2_vals, rev_vals, marker="o", linewidth=2.2, color="#1D4ED8")
        for x, y, item in zip(co2_vals, rev_vals, pf, strict=False):
            raw_r = item["regime"]
            if "health" in raw_r:
                ax1.annotate("+Health+$100/t", (x, y), textcoords="offset points", xytext=(-76, -2), fontsize=8)
            else:
                lbl = raw_r.replace("carbon_", "").replace("_tCO2", "/t")
                ax1.annotate(lbl, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)
        ax1.set_xlim(min(co2_vals) * 0.94, max(co2_vals) * 1.09)
    ax1.set_xlabel("Annual Net CO2 Abated (ktCO2/yr, 100 MW / 400 MWh BESS)", fontsize=9.5)
    ax1.set_ylabel("Realized Market Arbitrage Revenue (USD / kW-yr)", fontsize=9.5)
    ax1.set_title("CAISO_NORTH 3-Objective BESS Pareto Frontier (WattTime MOER + Health)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: NEM LP vs Real AEMO Battery Fleet Capture Spread
    nem = (summary.get("openelectricity_nem_academic") or {}).get("nem_regions_bess_and_fleet") or {}
    regs, lp_sp, real_sp, corrs = [], [], [], []
    for reg, d in sorted(nem.items()):
        fb = d.get("real_aemo_battery_fleet_benchmark") or {}
        if d.get("bess_capture_spread_aud_mwh") is not None:
            regs.append(reg)
            lp_sp.append(float(d["bess_capture_spread_aud_mwh"]))
            real_sp.append(float(fb.get("real_fleet_capture_spread_aud_mwh") or 0.0))
            corrs.append(fb.get("lp_vs_real_fleet_dispatch_corr"))
    if regs:
        x_idx = np.arange(len(regs))
        w = 0.36
        ax2.bar(x_idx - w / 2, lp_sp, width=w, label="Optimal 4h LP Capture Spread", color="#D97706")
        ax2.bar(x_idx + w / 2, real_sp, width=w, label="Real AEMO Battery Fleet Spread", color="#0F766E")
        ax2.set_xticks(x_idx)
        ax2.set_xticklabels([f"{r}\n(r={c:.2f})" if c is not None else r for r, c in zip(regs, corrs, strict=False)], fontsize=8.5)
        ax2.legend(fontsize=8.5, frameon=False)
    ax2.set_ylabel("Capture Spread (AUD / MWh)", fontsize=9.5)
    ax2.set_title("Australian NEM: Optimal LP vs Real Utility-Scale Battery Fleet", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    out_p = FIG_DIR / "fig_26_watttime_pareto_and_nem_battery_benchmark.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p.name


def _plot_fig27_physical_chokepoints(summary: dict) -> str:
    """Figure 27: Open Waters Global Maritime AIS Chokepoints & NASA FIRMS Thermal Corridors."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)

    # Left: Open Waters AIS
    ow = (summary.get("openwaters_global_ais_academic") or {}).get("chokepoints") or {}
    if ow:
        names = [k.replace("_", " ") for k in ow]
        uniq = [int(v.get("unique_vessels") or 0) for v in ow.values()]
        anch = [int(v.get("anchored_count") or 0) for v in ow.values()]
        y = np.arange(len(names))
        ax1.barh(y, uniq, color="#0284C7", alpha=0.85, label="Unique Vessels (Snapshot)")
        ax1.barh(y, anch, color="#EA580C", alpha=0.9, label="Anchored / Stationary")
        ax1.set_yticks(y)
        ax1.set_yticklabels(names, fontsize=8.5)
        ax1.set_ylim(-0.6, len(names) + 0.55)
        ax1.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax1.set_xlabel("Vessels Observed in Live SSE Snapshot", fontsize=9.5)
    ax1.set_title("Open Waters Global Maritime Chokepoints (Academic AIS)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: NASA FIRMS VIIRS Thermal Hotspots
    firms = (summary.get("nasa_firms_corridors") or {}).get("corridors") or {}
    if firms:
        cnames = [k.replace("_", " ") for k in firms]
        spots = [int(v.get("hotspots") or 0) for v in firms.values()]
        y2 = np.arange(len(cnames))
        ax2.barh(y2, spots, color="#DC2626", alpha=0.88)
        ax2.set_yticks(y2)
        ax2.set_yticklabels(cnames, fontsize=8.5)
        for i, v in enumerate(spots):
            ax2.text(v + max(max(spots), 1) * 0.015, i, f"{v:,}", va="center", fontsize=8.5)
        ax2.set_xlim(0, max(max(spots), 1) * 1.15)
    ax2.set_xlabel("5-Day VIIRS NOAA-20 Thermal Anomalies (375m)", fontsize=9.5)
    ax2.set_title("NASA FIRMS Commodity Thermal Risk (Public Domain)", fontsize=10.2, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    out_p = FIG_DIR / "fig_27_rte_remit_firms_openwaters_chokepoints.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p.name


def main() -> None:
    print("[1/6] Pulling RTE France Consolidated 12-Endpoint Institutional Suite...")
    rte_full = fetch_rte_france_full_stack(days_wholesale=7)
    print(f"      RTE endpoints succeeded: {len(rte_full.get('endpoints_succeeded', []))}/12")

    print("[2/6] Running ENTSO-E 8-Zone Pan-European BESS League Table & DE-LU Forecast Error Study...")
    entsoe_eu = run_entsoe_pan_european_power_study(days_back=7)
    print(f"      ENTSO-E zones live: {len(entsoe_eu.get('zones', {}))}")

    print("[3/6] Pulling Direct US ISOs (ERCOT Co-Opt BESS, MISO DART+BESS+LGI, ISO-NE Mix, PJM Ready)...")
    ercot_dir = fetch_ercot_direct_suite(days_back=7)
    miso_dir = fetch_miso_direct_suite(days_back=7)
    isone_dir = fetch_isone_direct_suite()
    pjm_dir = fetch_pjm_direct_ready()

    print("[4/6] Running Deep Fingrid Nordic Imbalance Regression & REE Spain ESIOS Iberian Study...")
    fingrid_deep = run_fingrid_nordic_imbalance_study(days_back=5)
    esios_deep = run_esios_iberian_power_study(days_back=7)

    print("[5/6] Pulling ENTSOG EU Gas, UK National Gas, USDA FAS PSD/ESR, NASA FIRMS & Terna...")
    gas_flows = fetch_entsog_and_uk_gas_flows()
    fas_ag = fetch_usda_fas_global_ag_balances()
    firms_sat = fetch_nasa_firms_commodity_corridors(days=5)
    terna_it = fetch_terna_italy_open_data()

    print("[6/6] Running Academic-ONLY Frontier Models (Open Waters AIS, WattTime 3-Obj BESS Pareto, OpenElectricity NEM Fleet Benchmark)...")
    openwaters_ais = fetch_openwaters_global_ais_chokepoints()
    watttime_pareto = run_watttime_caiso_3obj_bess_coopt(days_back=14)
    openelec_nem = run_openelectricity_nem_bess_and_fleet_benchmark()

    summary = {
        "edition": "Gen 5.0 Full-Stack Global Primary API Squeeze",
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rte_france_full_12ep": rte_full,
        "entsoe_pan_europe": entsoe_eu,
        "ercot_direct": ercot_dir,
        "miso_direct": miso_dir,
        "isone_direct": isone_dir,
        "pjm_direct": pjm_dir,
        "fingrid_nordic_deep": fingrid_deep,
        "ree_esios_iberian_deep": esios_deep,
        "entsog_and_uk_gas": gas_flows,
        "usda_fas_global_ag": fas_ag,
        "nasa_firms_corridors": firms_sat,
        "terna_italy": terna_it,
        "openwaters_global_ais_academic": openwaters_ais,
        "watttime_caiso_pareto_academic": watttime_pareto,
        "openelectricity_nem_academic": openelec_nem,
    }

    figs = [
        _plot_fig25_global_bess(summary),
        _plot_fig26_watttime_and_nem(summary),
        _plot_fig27_physical_chokepoints(summary),
    ]
    summary["figures"] = figs

    out_json = REP_DIR / "gen5_0_full_api_squeeze.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"[Gen 5.0] Complete! Report -> {out_json} | Figures -> {figs}")


if __name__ == "__main__":
    main()
