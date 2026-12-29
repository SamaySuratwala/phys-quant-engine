"""Run Gen 5.2 Final API Squeeze & 4-Repo Cross-Project Fusion Suite + Publication Figure 31.

Outputs:
  - outputs/reports/gen5_2_cross_project_fusion.json
  - outputs/figures/fig_31_cross_project_fusion_kuramoto_ev_macro.png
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

from physquant.data.gen5_2_cross_project_fusion import (  # noqa: E402
    fetch_cross_sector_edgar_moat_vs_energy,
    fetch_ercot_direct_full_netload_suite,
    fetch_rte_expansion_and_pjm_7d_load,
    run_fusion_epa_ev_era5_grid_matrix,
    run_fusion_factor_commodity_macro_regime,
    run_fusion_kuramoto_global_power,
    validate_live_cds_netcdf4_against_markets,
)

FIG_DIR = REPO_ROOT / "outputs" / "figures"
REP_DIR = REPO_ROOT / "outputs" / "reports"
ERA5_DIR = REPO_ROOT / "data" / "era5"
FIG_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)


def _plot_fig31_cross_project_fusion(summary: dict) -> str:
    """Figure 31: 4-Panel Cross-Project Fusion (Kuramoto PJM, EPAxERA5 EV Breakeven, FactorxComm Macro, EDGAR)."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14.0, 9.2), dpi=160)

    # Panel 1: Kuramoto-v2 x 3 Continental Power Grids (PJM 12-Hub, ENTSO-E 8-Zone EU, MISO 8-Hub)
    fus_a = summary.get("fusion_a_kuramoto_power") or {}
    kp = fus_a.get("pjm_12hub_kuramoto") or {}
    ke = fus_a.get("entsoe_8zone_kuramoto") or {}
    km = fus_a.get("miso_8hub_kuramoto") or {}
    curve = kp.get("daily_R_curve") or []
    if curve:
        pjm_map = {c["date"]: c["R"] for c in curve}
        eu_map = {c["date"]: c["R"] for c in (ke.get("daily_R_curve") or [])}
        miso_map = {c["date"]: c["R"] for c in (km.get("daily_R_curve") or [])}
        dates = sorted(set(pjm_map) | set(eu_map) | set(miso_map))
        xs = np.arange(len(dates))
        ax1.plot(xs, [pjm_map.get(d, np.nan) for d in dates], marker="o", linewidth=2.1, markersize=3.8, color="#1D4ED8", label=f"PJM 12-Hub (R={kp.get('observed_mean_R',0):.2f})")
        if eu_map:
            ax1.plot(xs, [eu_map.get(d, np.nan) for d in dates], marker="s", linewidth=2.0, markersize=3.6, color="#059669", label=f"ENTSO-E 8-Zone EU (R={ke.get('observed_mean_R',0):.2f})")
        if miso_map:
            ax1.plot(xs, [miso_map.get(d, np.nan) for d in dates], marker="^", linewidth=1.9, markersize=3.6, color="#D97706", label=f"MISO 8-Hub (R={km.get('observed_mean_R',0):.2f})")
        if kp.get("fft_null_mean_R") is not None:
            ax1.axhline(float(kp["fft_null_mean_R"]), color="#DC2626", linestyle="--", linewidth=1.3, label=f"FFT Null R={kp['fft_null_mean_R']:.2f}")
        step = max(1, len(dates) // 5)
        ax1.set_xticks(xs[::step])
        ax1.set_xticklabels([dates[i][5:] for i in range(0, len(dates), step)], fontsize=8)
        dec = kp.get("dominion_congestion_decoupling") or {}
        txt = f"PJM z={kp.get('z_vs_null',0):+.1f} | Dom>$15 R={dec.get('mean_R_during_congestion_gt_15usd',0):.2f}"
        if ke.get("z_vs_null") is not None:
            txt += f"\nEU z={ke['z_vs_null']:+.1f} (PLV={ke.get('offdiag_plv',0):.2f})"
        if km.get("z_vs_null") is not None:
            txt += f" | MISO z={km['z_vs_null']:+.1f}"
        ax1.text(0.03, 0.06, txt, transform=ax1.transAxes, fontsize=7.6, bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"})
        ax1.set_ylim(0.18, 1.14)
        ax1.legend(fontsize=7.2, frameon=False, loc="upper right", ncol=2)
    ax1.set_ylabel("Kuramoto Order Parameter R(t)", fontsize=9)
    ax1.set_title("A. kuramoto-v2 x Global Power Grids (PJM, EU, MISO)", fontsize=10.2, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: EPA-fuel-v2 x Live CDS ERA5 x Global Grids Winter WTW Carbon
    mat = (summary.get("fusion_b_epa_ev_era5_grids") or {}).get("grid_breakeven_matrix") or []
    if mat:
        labels = [m["grid"].replace("_", " ") for m in mat]
        mild = [m["bev_wtw_gco2_mi_mild"] for m in mat]
        wint = [m["bev_wtw_gco2_mi_winter"] for m in mat]
        hev_ref = mat[0]["hev_wtw_gco2_mi"]
        y = np.arange(len(labels))
        h = 0.36
        ax2.barh(y - h / 2, mild, height=h, color="#059669", label="BEV Mild (68F)")
        ax2.barh(y + h / 2, wint, height=h, color="#0284C7", label="BEV Actual Winter ERA5")
        ax2.axvline(hev_ref, color="#DC2626", linestyle="--", linewidth=1.6, label=f"50.9 MPG HEV ({hev_ref:.0f} g/mi)")
        ax2.set_yticks(y)
        ax2.set_yticklabels(labels, fontsize=8.0)
        ax2.set_xlim(0, 260)
        ax2.set_ylim(-0.6, len(labels) + 0.65)
        ax2.legend(fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1", loc="upper right", ncol=1)
    ax2.set_xlabel("Well-to-Wheels Emissions (gCO2 / mile)", fontsize=9)
    ax2.set_title("B. epa-fuel-v2 x CDS ERA5 Winter BEV vs HEV Carbon", fontsize=10.2, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel 3: factor-lifecycle-lab x phys-quant-engine High-CPI Multi-Asset Regime
    sc = (summary.get("fusion_c_factor_commodity_macro") or {}).get("scorecard") or {}
    if sc:
        names = [k.replace("_", " ") for k in sc]
        hi_r = [v["high_cpi_ann_pct"] for v in sc.values()]
        lo_r = [v["anchored_cpi_ann_pct"] for v in sc.values()]
        y3 = np.arange(len(names))
        h3 = 0.36
        ax3.barh(y3 + h3 / 2, hi_r, height=h3, color="#EA580C", label="High CPI (>=3.5% YoY)")
        ax3.barh(y3 - h3 / 2, lo_r, height=h3, color="#2563EB", label="Anchored CPI (<3.5%)")
        ax3.axvline(0.0, color="#334155", linewidth=0.9)
        ax3.set_yticks(y3)
        ax3.set_yticklabels(names, fontsize=8.0)
        ax3.set_ylim(-0.6, len(names) + 0.6)
        ax3.legend(fontsize=7.8, frameon=False, loc="upper left", ncol=2)
    ax3.set_xlabel("Annualized Real Return (% / yr)", fontsize=9)
    ax3.set_title("C. factor-lifecycle-lab x Commodities by CPI Regime", fontsize=10.2, fontweight="bold")
    ax3.grid(axis="x", linestyle="--", alpha=0.35)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # Panel 4: cqp-moat x phys-quant-engine Live SEC EDGAR XBRL Cross-Sector
    peers = (summary.get("fusion_d_edgar_moat_vs_energy") or {}).get("peers") or {}
    if peers:
        items = sorted(peers.items(), key=lambda kv: float(kv[1].get("ocf_to_assets_pct") or 0.0))
        tkrs = [k for k, _ in items]
        ocf_at = [float(v.get("ocf_to_assets_pct") or 0.0) for _, v in items]
        cols = ["#7C3AED" if v["sector"] == "Tech_Moat" else "#D97706" for _, v in items]
        y4 = np.arange(len(tkrs))
        ax4.barh(y4, ocf_at, color=cols, alpha=0.9)
        ax4.set_yticks(y4)
        ax4.set_yticklabels([f"{t} ({peers[t]['sector'].split('_')[0]})" for t in tkrs], fontsize=8.2)
        for i, v in enumerate(ocf_at):
            cap = peers[tkrs[i]].get("capex_to_ocf_pct")
            lbl = f"{v:.1f}% (Capex {cap:.0f}%)" if cap is not None else f"{v:.1f}%"
            ax4.text(v + max(ocf_at) * 0.015, i, lbl, va="center", fontsize=7.8)
        ax4.set_xlim(0, max(ocf_at) * 1.38)
    ax4.set_xlabel("Live 10-K Operating Cash Flow / Total Assets (%)", fontsize=9)
    ax4.set_title("D. cqp-moat x Energy Majors: Live SEC EDGAR XBRL", fontsize=10.2, fontweight="bold")
    ax4.grid(axis="x", linestyle="--", alpha=0.35)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)

    fig.tight_layout()
    out_p = FIG_DIR / "fig_31_cross_project_fusion_kuramoto_ev_macro.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p.name


def main() -> None:
    print("[1/6] Phase 1: ERCOT Direct Full Net-Load Suite (Solar STPPF + 8-Zone Load + Wind STWPF)...", flush=True)
    erc_nl = fetch_ercot_direct_full_netload_suite(days_back=14)
    erc_px_df = erc_nl.pop("ercot_px_df", None)
    print(f"      ERCOT Net-Load ok={erc_nl.get('ok')} | solar_peak={erc_nl.get('solar_stppf_direct',{}).get('peak_solar_gw')} GW | load_peak={erc_nl.get('load_8zone_forecast_direct',{}).get('peak_sys_load_fcst_gw')} GW", flush=True)

    print("[2/6] Phase 1: RTE France 4 New Live Endpoints (EcoWatt/ConsCons/DR/Reactor Registry) + PJM 7d Forward Load...", flush=True)
    rte_pjm = fetch_rte_expansion_and_pjm_7d_load()
    print(f"      RTE ok={rte_pjm['rte_france_15ep_expansion'].get('ok')} | PJM 7d areas={rte_pjm['pjm_7d_forward_load'].get('n_areas')}", flush=True)

    print("[3/6] Phase 1: Live Downloaded Copernicus CDS ERA5 NetCDF4 Validation vs DE_LU & ERCOT West...", flush=True)
    cds_val = validate_live_cds_netcdf4_against_markets(ERA5_DIR, ercot_px_df=erc_px_df)
    print(f"      CDS NetCDF4 ok={cds_val.get('ok')}", flush=True)

    print("[4/6] Phase 2A: kuramoto-v2 x 3 Global Power Grids (PJM 12-Hub, ENTSO-E 8-Zone EU, MISO 8-Hub)...", flush=True)
    fus_a = run_fusion_kuramoto_global_power(days_pjm=21, days_eu=14, days_miso=10)
    print(
        f"      Kuramoto ok={fus_a.get('ok')} | PJM R={fus_a.get('pjm_12hub_kuramoto',{}).get('observed_mean_R')} "
        f"| EU R={fus_a.get('entsoe_8zone_kuramoto',{}).get('observed_mean_R')} "
        f"| MISO R={fus_a.get('miso_8hub_kuramoto',{}).get('observed_mean_R')}",
        flush=True,
    )

    print("[5/6] Phase 2B & 2C: epa-fuel-v2 x CDS ERA5 EV Matrix & factor-lifecycle-lab x Commodity CPI Regimes...", flush=True)
    fus_b = run_fusion_epa_ev_era5_grid_matrix(era5_dir=ERA5_DIR)
    fus_c = run_fusion_factor_commodity_macro_regime()
    print(f"      EPAxERA5 grids={len(fus_b.get('grid_breakeven_matrix',[]))} | FactorxComm ok={fus_c.get('ok')} n_mos={fus_c.get('n_months')}", flush=True)

    print("[6/6] Phase 2D: cqp-moat x phys-quant-engine Live SEC EDGAR XBRL Cross-Sector Discipline...", flush=True)
    fus_d = fetch_cross_sector_edgar_moat_vs_energy()
    print(f"      EDGAR peers={fus_d.get('n_peers')}", flush=True)

    summary = {
        "edition": "Gen 5.2 Final API Squeeze & 4-Repo Cross-Project Fusion",
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "phase1_ercot_full_netload": erc_nl,
        "phase1_rte_expansion_and_pjm_load": rte_pjm,
        "phase1_cds_netcdf4_market_validation": cds_val,
        "fusion_a_kuramoto_power": fus_a,
        "fusion_b_epa_ev_era5_grids": fus_b,
        "fusion_c_factor_commodity_macro": fus_c,
        "fusion_d_edgar_moat_vs_energy": fus_d,
    }
    fig_name = _plot_fig31_cross_project_fusion(summary)
    summary["figures"] = [fig_name]

    out_p = REP_DIR / "gen5_2_cross_project_fusion.json"
    out_p.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"[Gen 5.2] Complete! Report -> {out_p} | Figure -> {fig_name}", flush=True)


if __name__ == "__main__":
    main()
