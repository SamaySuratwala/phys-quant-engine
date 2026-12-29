"""Run Gen 5.1 Deep Multi-Season Global Power, PJM Direct, ERA5 Physics, Gas/Ag & Frontier Suite.

Executes every Phase 1-5 deep institutional study live:
  1. PJM Data Miner 2 45-Day Direct Suite (12 Hubs DA/RT BESS, Dominion Data-Center Congestion,
     Fuel Merit-Order HAC, Ancillary Services, Wind/Solar Direct)
  2. ENTSO-E 60-Day Multi-Regime Pan-European 8-Zone BESS + Fixed DE-LU Net-Load HAC + A85 Imbalance
  3. Real 60-Day Hourly ERA5 100m Wind-Turbine Capacity Factor Validation vs Settled ENTSO-E DE_LU
  4. ERCOT Direct 30-Day Full Suite (DAM + Direct RT 15m np6-905-cd + 5-AS Co-Opt + Direct STWPF Wind HAC)
  5. MISO Direct 8-Hub North-to-Gulf Congestion Matrix + INDIANA.HUB DART/BESS
  6. ISO-NE Direct 21-Day Winter LMP, BESS & Oil/Dual-Fuel Switching Threshold Study
  7. Fingrid 21-Day Nordic Imbalance Regression & REE Spain ESIOS 21-Day Iberian Study
  8. UK National Gas Real Physical SAP / SMP Buy-Sell Spread / NTS Demand + USDA FAS Weekly ESR & 6-Crop PSD
  9. Academic-ONLY Frontier Deep Squeeze (STRICTLY phys-quant-engine):
     - OpenElectricity Unit-Level Flagship Batteries (Hornsdale, Torrens Island, VBB, Waratah) + SA1 Merit Order
     - WattTime CAISO_NORTH Summer vs Winter Multi-Season 3-Objective BESS Pareto
     - Open Waters Global AIS Persistent Rolling Parquet Chokepoint History

Outputs:
  - outputs/reports/gen5_1_deep_squeeze.json
  - data/ais/openwaters_chokepoint_history.parquet
  - outputs/figures/fig_28_pjm_direct_miso_8hub_isone_winter.png
  - outputs/figures/fig_29_era5_wind_validation_and_entsoe_60d.png
  - outputs/figures/fig_30_watttime_seasonal_pareto_and_hornsdale_vbb.png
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

from physquant.data.gen5_1_deep_squeeze import (  # noqa: E402
    fetch_ercot_direct_30day_full,
    fetch_isone_direct_30day_winter,
    fetch_miso_direct_8hub_study,
    fetch_uk_gas_sap_and_usda_fas_esr,
    persist_openwaters_global_ais_history,
    run_entsoe_60day_multi_regime_study,
    run_era5_physical_wind_validation,
    run_fingrid_and_esios_30day,
    run_openelectricity_flagship_batteries_and_merit_order,
    run_pjm_direct_deep_suite,
    run_watttime_seasonal_and_causal_pareto,
)

FIG_DIR = REPO_ROOT / "outputs" / "figures"
REP_DIR = REPO_ROOT / "outputs" / "reports"
AIS_PARQUET = REPO_ROOT / "data" / "ais" / "openwaters_chokepoint_history.parquet"
ERA5_LOCAL_DIR = REPO_ROOT / "data" / "era5"
FIG_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)


def _plot_fig28_us_isos(summary: dict) -> str:
    """Figure 28: PJM 12-Hub Direct BESS League Table & MISO 8-Hub North-to-Gulf + Congestion."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=160)

    # Left: PJM 12-Hub DA vs RT 4h BESS Revenue ($/kW-yr)
    pjm_h = (summary.get("pjm_direct_45d") or {}).get("hubs_bess_and_dart") or {}
    rows_p = [
        (h.replace(" HUB", ""), float(d.get("da_bess_4h_usd_per_kw_yr") or 0.0), float(d.get("rt_bess_4h_usd_per_kw_yr") or 0.0))
        for h, d in pjm_h.items()
        if d.get("da_bess_4h_usd_per_kw_yr") is not None
    ]
    rows_p.sort(key=lambda x: x[1])
    if rows_p:
        y = np.arange(len(rows_p))
        h_bar = 0.38
        ax1.barh(y - h_bar / 2, [r[1] for r in rows_p], height=h_bar, color="#1D4ED8", label="DA 4h BESS")
        ax1.barh(y + h_bar / 2, [r[2] for r in rows_p], height=h_bar, color="#0D9488", alpha=0.88, label="RT 4h BESS")
        ax1.set_yticks(y)
        ax1.set_yticklabels([r[0] for r in rows_p], fontsize=8.2)
        vmax = max(max(r[1], r[2]) for r in rows_p)
        ax1.set_xlim(0, vmax * 1.18)
        ax1.legend(fontsize=8.5, frameon=False, loc="lower right")
    ax1.set_xlabel("Annualized 4-Hour BESS Revenue (USD / kW-yr)", fontsize=9.5)
    ax1.set_title("PJM Direct 45-Day 12-Hub DA vs RT BESS Arbitrage", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: MISO 8-Hub BESS + ERCOT / ISO-NE Direct Comparison
    miso_h = (summary.get("miso_direct_8hub") or {}).get("hubs_8_summary") or {}
    bars_r: list[tuple[str, float, str]] = []
    for hb, d in miso_h.items():
        if d.get("bess_4h_usd_per_kw_yr") is not None:
            bars_r.append((f"MISO {hb.replace('.HUB', '')}", float(d["bess_4h_usd_per_kw_yr"]), "#059669"))
    erc = summary.get("ercot_direct_30d") or {}
    if erc.get("da_bess_usd_per_kw_yr") is not None:
        bars_r.append(("ERCOT HOU DA", float(erc["da_bess_usd_per_kw_yr"]), "#D97706"))
    if (erc.get("direct_rt_15m") or {}).get("rt_15m_bess_4h_usd_per_kw_yr") is not None:
        bars_r.append(("ERCOT HOU RT-15m", float(erc["direct_rt_15m"]["rt_15m_bess_4h_usd_per_kw_yr"]), "#EA580C"))
    if erc.get("coopt_da_plus_as_usd_per_kw_yr") is not None:
        bars_r.append(("ERCOT DA+AS CoOpt", float(erc["coopt_da_plus_as_usd_per_kw_yr"]), "#B45309"))
    iso = summary.get("isone_direct_21d_winter") or {}
    if iso.get("da_bess_4h_usd_per_kw_yr") is not None:
        bars_r.append(("ISO-NE Winter DA", float(iso["da_bess_4h_usd_per_kw_yr"]), "#7C3AED"))
    if (iso.get("rt_and_dart") or {}).get("rt_bess_4h_usd_per_kw_yr") is not None:
        bars_r.append(("ISO-NE Winter RT", float(iso["rt_and_dart"]["rt_bess_4h_usd_per_kw_yr"]), "#9333EA"))

    bars_r.sort(key=lambda x: x[1])
    if bars_r:
        y2 = np.arange(len(bars_r))
        vals2 = [b[1] for b in bars_r]
        ax2.barh(y2, vals2, color=[b[2] for b in bars_r], alpha=0.9)
        ax2.set_yticks(y2)
        ax2.set_yticklabels([b[0] for b in bars_r], fontsize=8.2)
        for i, v in enumerate(vals2):
            ax2.text(v + max(vals2) * 0.015, i, f"${v:,.0f}", va="center", fontsize=8.0, fontweight="bold")
        ax2.set_xlim(0, max(vals2) * 1.18)
    ax2.set_xlabel("Annualized 4-Hour BESS Revenue (USD / kW-yr)", fontsize=9.5)
    ax2.set_title("MISO 8-Hub, ERCOT 30d RT-15m/AS & ISO-NE Winter BESS", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    out_p = FIG_DIR / "fig_28_pjm_direct_miso_8hub_isone_winter.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p.name


def _plot_fig29_era5_and_entsoe60d(summary: dict) -> str:
    """Figure 29: Real 60d ERA5 100m Wind CF Merit-Order Curve vs ENTSO-E DE_LU + 60d 8-Zone EU BESS."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), dpi=160)

    # Left: Empirical ERA5 100m Wind CF Decile Curve vs Settled DE_LU Price
    val = (summary.get("era5_60d_wind_validation") or {}).get("de_lu_physical_validation") or {}
    curve = val.get("wind_cf_decile_curve") or []
    if curve:
        x_cf = [c["cf_mid_pct"] for c in curve]
        y_mean = [c["mean_de_eur_mwh"] for c in curve]
        y_p90 = [c["p90_de_eur_mwh"] for c in curve]
        ax1.plot(x_cf, y_mean, marker="o", linewidth=2.3, color="#1D4ED8", label="Mean DE_LU DA Price")
        ax1.plot(x_cf, y_p90, marker="s", linestyle="--", linewidth=1.8, color="#DC2626", label="P90 Scarcity Price")
        ax1.fill_between(x_cf, y_mean, y_p90, color="#DC2626", alpha=0.08)
        r_corr = val.get("corr_era5_wind_cf_vs_de_price")
        prem = val.get("era5_dunkelflaute_premium_eur_mwh")
        if r_corr is not None:
            note = f"r(ERA5 CF, DE DA) = {r_corr:+.2f}"
            if prem is not None:
                note += f"\nDunkelflaute (<10% CF): +{prem:.1f} EUR/MWh"
            ax1.text(0.97, 0.94, note, transform=ax1.transAxes, ha="right", va="top", fontsize=8.5, bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"})
        ax1.legend(fontsize=8.5, frameon=False, loc="lower left")
    ax1.set_xlabel("ERA5 100m North Sea Wind-Turbine Capacity Factor (%)", fontsize=9.5)
    ax1.set_ylabel("Settled ENTSO-E DE_LU Day-Ahead Price (EUR / MWh)", fontsize=9.5)
    ax1.set_title("60-Day Physical ERA5 100m Wind Validation vs DE_LU Prices", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: 60-Day Pan-European 8-Zone BESS League Table
    z60 = (summary.get("entsoe_60d_multi_regime") or {}).get("zones_60d") or {}
    rows_e = [(z, float(d["bess_4h_eur_per_kw_yr"]), int(d.get("neg_hours") or 0)) for z, d in z60.items() if d.get("bess_4h_eur_per_kw_yr") is not None]
    rows_e.sort(key=lambda x: x[1])
    if rows_e:
        y2 = np.arange(len(rows_e))
        vals2 = [r[1] for r in rows_e]
        ax2.barh(y2, vals2, color="#2563EB", alpha=0.88)
        ax2.set_yticks(y2)
        ax2.set_yticklabels([f"{r[0]} ({r[2]}h neg)" for r in rows_e], fontsize=8.5)
        for i, v in enumerate(vals2):
            ax2.text(v + max(vals2) * 0.015, i, f"EUR {v:,.0f}", va="center", fontsize=8.2, fontweight="bold")
        ax2.set_xlim(0, max(vals2) * 1.22)
    ax2.set_xlabel("Annualized 4-Hour BESS Revenue (EUR / kW-yr)", fontsize=9.5)
    ax2.set_title("ENTSO-E 60-Day Pan-European 8-Zone BESS League Table", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    out_p = FIG_DIR / "fig_29_era5_wind_validation_and_entsoe_60d.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p.name


def _plot_fig30_watttime_seasonal_and_flagship_batteries(summary: dict) -> str:
    """Figure 30: WattTime Summer vs Winter CAISO_NORTH Pareto & Flagship NEM Batteries Unit Revenue."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), dpi=160)

    # Left: WattTime Multi-Season Pareto (Summer Peak Solar vs Winter Dec 2026)
    wt = summary.get("watttime_multi_season_academic") or {}
    for key, label, col, mk in (
        ("summer_regime", "Summer Jul 2026 (Peak Solar Duck Curve)", "#EA580C", "o"),
        ("winter_regime", "Winter Dec 2026 (Low Solar)", "#1D4ED8", "s"),
    ):
        pf = (wt.get(key) or {}).get("pareto_frontier") or []
        if pf:
            xs = [float(p["net_co2_abated_tco2_per_yr"]) / 1000.0 for p in pf]
            ys = [float(p["market_revenue_usd_per_kw_yr"]) for p in pf]
            ax1.plot(xs, ys, marker=mk, linewidth=2.2, color=col, label=label)
    ax1.legend(fontsize=8.5, frameon=False, loc="best")
    ax1.set_xlabel("Annual Net CO2 Abated (ktCO2/yr, 100 MW / 400 MWh BESS)", fontsize=9.5)
    ax1.set_ylabel("Realized Market Revenue (USD / kW-yr)", fontsize=9.5)
    ax1.set_title("WattTime CAISO_NORTH: Summer vs Winter 3-Obj Pareto", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Flagship Unit-Level AEMO Batteries (Hornsdale, Torrens Island, VBB, Waratah)
    fb = (summary.get("openelectricity_flagship_batteries_academic") or {}).get("flagship_batteries") or {}
    if fb:
        items = sorted(fb.items(), key=lambda kv: float(kv[1].get("realized_capture_spread_aud_mwh") or 0.0))
        labels = [f"{v['name']}\n({v['region']}, {v['peak_discharge_mw']:.0f} MW)" for _, v in items]
        dis_px = [float(v.get("realized_discharge_aud_mwh") or 0.0) for _, v in items]
        chg_px = [float(v.get("realized_charge_aud_mwh") or 0.0) for _, v in items]
        spr = [float(v.get("realized_capture_spread_aud_mwh") or 0.0) for _, v in items]
        y2 = np.arange(len(items))
        h_b = 0.36
        ax2.barh(y2 + h_b / 2, dis_px, height=h_b, color="#0F766E", label="Realized Discharge Price")
        ax2.barh(y2 - h_b / 2, chg_px, height=h_b, color="#64748B", alpha=0.85, label="Realized Charge Price")
        ax2.set_yticks(y2)
        ax2.set_yticklabels(labels, fontsize=8.2)
        vmax = max(max(dis_px), max(chg_px), 1.0)
        for i, (dp, sp) in enumerate(zip(dis_px, spr, strict=False)):
            ax2.text(max(dp, chg_px[i]) + vmax * 0.02, i, f"+{sp:.0f} spread", va="center", fontsize=8.0, fontweight="bold", color="#0F766E")
        ax2.set_xlim(min(0.0, min(chg_px) * 1.15), vmax * 1.28)
        ax2.legend(fontsize=8.3, frameon=False, loc="lower right")
    ax2.set_xlabel("Volume-Weighted Realized Energy Price (AUD / MWh)", fontsize=9.5)
    ax2.set_title("AEMO Flagship Utility-Scale Batteries: Realized Unit Spreads", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    out_p = FIG_DIR / "fig_30_watttime_seasonal_pareto_and_hornsdale_vbb.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p.name


def main() -> None:
    print("[1/9] Running PJM Data Miner 2 45-Day Direct 12-Hub Institutional Suite (polite 6 req/min pacing)...", flush=True)
    pjm_45d = run_pjm_direct_deep_suite(days_back=45)
    print(f"      PJM ok={pjm_45d.get('ok')} | hubs={pjm_45d.get('n_hubs')} | spreads={list((pjm_45d.get('congestion_spreads') or {}).keys())}", flush=True)

    print("[2/9] Running ENTSO-E 60-Day Pan-European 8-Zone BESS + Fixed DE-LU Net-Load HAC + A85...", flush=True)
    entsoe_60d, de_da_60d, de_gen_14d = run_entsoe_60day_multi_regime_study(days_back=60)
    print(f"      ENTSO-E 60d zones={len(entsoe_60d.get('zones_60d', {}))} | DE net-load n={entsoe_60d.get('de_lu_net_load_study', {}).get('n_hours')}", flush=True)

    print("[3/9] Running Real 60-Day Hourly ERA5 100m Wind-Turbine Capacity Factor Validation vs DE_LU...", flush=True)
    era5_val = run_era5_physical_wind_validation(de_da_df=de_da_60d, de_gen_df=de_gen_14d, days_back=60, era5_local_dir=ERA5_LOCAL_DIR)
    print(f"      ERA5 ok={era5_val.get('ok')} | corr(CF, DE DA)={era5_val.get('de_lu_physical_validation', {}).get('corr_era5_wind_cf_vs_de_price')}", flush=True)

    print("[4/9] Running ERCOT Direct 30-Day Full Suite (DAM + RT-15m + 5-AS Co-Opt + Direct STWPF Wind HAC)...", flush=True)
    ercot_30d = fetch_ercot_direct_30day_full(days_back=30)
    print(f"      ERCOT ok={ercot_30d.get('ok')} | RT-15m intervals={ercot_30d.get('direct_rt_15m', {}).get('n_intervals_15m')}", flush=True)

    print("[5/9] Running MISO Direct 8-Hub North-to-Gulf Congestion Matrix & INDIANA.HUB DART...", flush=True)
    miso_8h = fetch_miso_direct_8hub_study(days_back=14)
    print(f"      MISO ok={miso_8h.get('ok')} | hubs={len(miso_8h.get('hubs_8_summary', {}))}", flush=True)

    print("[6/9] Running ISO-NE Direct 21-Day Winter LMP, BESS & Oil/Dual-Fuel Switching Study...", flush=True)
    isone_21d = fetch_isone_direct_30day_winter(days_back=21)
    print(f"      ISO-NE ok={isone_21d.get('ok')} | da_hours={isone_21d.get('da_hours')}", flush=True)

    print("[7/9] Running Fingrid 21d Nordic Imbalance & REE Spain ESIOS 21d Multi-Country Study...", flush=True)
    fg_es = run_fingrid_and_esios_30day()

    print("[8/9] Pulling UK National Gas Real Physical SAP/SMP/Demand & USDA FAS Live MY26 Weekly ESR + 6-Crop PSD...", flush=True)
    uk_fas = fetch_uk_gas_sap_and_usda_fas_esr(days_uk=30)

    print("[9/9] Running Academic-ONLY Frontier Deep Squeeze (Hornsdale/TIB/VBB/Waratah + WattTime Multi-Season + OpenWaters Parquet)...", flush=True)
    nem_flagship = run_openelectricity_flagship_batteries_and_merit_order()
    wt_seasonal = run_watttime_seasonal_and_causal_pareto()
    ow_parquet = persist_openwaters_global_ais_history(AIS_PARQUET)

    summary = {
        "edition": "Gen 5.1 Deep Multi-Season Global Power, PJM Direct, ERA5 Physics, Gas/Ag & Frontier Suite",
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pjm_direct_45d": pjm_45d,
        "entsoe_60d_multi_regime": entsoe_60d,
        "era5_60d_wind_validation": era5_val,
        "ercot_direct_30d": ercot_30d,
        "miso_direct_8hub": miso_8h,
        "isone_direct_21d_winter": isone_21d,
        "fingrid_and_esios_21d": fg_es,
        "uk_gas_and_usda_fas": uk_fas,
        "openelectricity_flagship_batteries_academic": nem_flagship,
        "watttime_multi_season_academic": wt_seasonal,
        "openwaters_ais_parquet_academic": ow_parquet,
    }

    figs = [
        _plot_fig28_us_isos(summary),
        _plot_fig29_era5_and_entsoe60d(summary),
        _plot_fig30_watttime_seasonal_and_flagship_batteries(summary),
    ]
    summary["figures"] = figs

    out_json = REP_DIR / "gen5_1_deep_squeeze.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"[Gen 5.1] Complete! Report -> {out_json} | Figures -> {figs}", flush=True)


if __name__ == "__main__":
    main()
