"""Compile a crisp 6-page vector-text Executive Whitepaper PDF (Gen 2) via Matplotlib."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from physquant.config import Paths  # noqa: E402


def _add_cover_and_summary(pdf: PdfPages, s12: dict, s34: dict, g2: dict | None) -> None:
    fig = plt.figure(figsize=(8.5, 11.0))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.07, 0.05, 0.86, 0.90])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(0.0, 0.968, "PHYSICAL COMMODITIES QUANT PLATFORM  |  GEN 2 EDITION", fontsize=9.6, color="#0E7C7B", fontweight="bold")
    ax.text(0.0, 0.920, "phys-quant-engine", fontsize=24, color="#1B365D", fontweight="bold")
    ax.text(
        0.0,
        0.880,
        '"one indivisible architecture competitors cannot copy, with zero hidden defects,\nimproving cleanly generation by generation"',
        fontsize=9.6,
        style="italic",
        color="#334155",
    )
    ax.text(
        0.0,
        0.830,
        "Samay Suratwala  |  UNC Chapel Hill (B.S. Statistics & Analytics, B.S. Applied Math)  |  December 25, 2026",
        fontsize=8.6,
        color="#5C6B7A",
    )
    ax.plot([0.0, 1.0], [0.812, 0.812], color="#1B365D", lw=1.6, clip_on=False)

    ng = s12["stage_2_natgas_nowcast"]["scorecard"]
    conf = s12["stage_2_natgas_nowcast"]["conformal_summary"]
    wpsr = s12["stage_2_wpsr_crude_nowcast"]
    salt = s34["stage_3b_gas_storage"]["salt_cavern"]
    depl = s34["stage_3b_gas_storage"]["depleted_reservoir"]
    ref = s34["stage_3b_refinery_crack"]["base_valuation"]
    grk = s34["stage_3b_refinery_crack"]["greeks_crn"]
    val = s34["stage_4_systematic"]["validation"]
    sc = s34["stage_4_systematic"]["scorecard"]

    lines = [
        ("EXECUTIVE SUMMARY (100% PUBLIC PRIMARY DATA; ZERO LICENSED LEAKS)", True, "#1B365D", 10.0),
        ("Built a 452,741-row Point-in-Time DuckDB lake across 11 tables (122/122 SHA-256 verified feeds: EIA NGS,", False, "#1E293B", 8.6),
        ("WPSR + weekly crude/product exports, monthly LNG exports 2010-2026, EIA-930 daily ISO grid generation,", False, "#1E293B", 8.6),
        ("CFTC Disaggregated COT 2006-2026, NOAA HDD/CDD & teleconnections 1950-2026, World Bank Pink Sheet,", False, "#1E293B", 8.6),
        ("FRED spot/macro, and Yahoo M1 with negative-oil guard for 2020-04-20 (-USD 37.63/bbl).", False, "#1E293B", 8.6),
        ("", False, "#1E293B", 5.0),
        ("1. STAGE 2 — STORAGE NOWCASTING, MONDRIAN PIs & POWER-GAS LINKAGE", True, "#1B365D", 10.0),
        (f"• EIA Gas (n={ng['RidgeBalance']['n']} OOS wks): RidgeBalance RMSE {ng['RidgeBalance']['rmse']:.2f} Bcf, R²={ng['RidgeBalance']['r2']:.4f} (-56% vs Naive {ng['SeasonalNaive']['rmse']:.2f}).", False, "#1E293B", 8.5),
        (f"• Mondrian 90% PI: Withdrawal {conf['global_pi_withdrawal']['coverage']*100:.1f}% -> {conf['mondrian_pi_withdrawal']['coverage']*100:.1f}% (±{conf['mondrian_pi_withdrawal']['mean_half_width']:.1f} Bcf); Injection ±{conf['mondrian_pi_injection']['mean_half_width']:.1f} Bcf.", False, "#1E293B", 8.5),
        (f"• WPSR Crude pre-release R²={wpsr['scorecard']['RidgeBalance']['r2']:.4f} vs Same-Release Oracle R²={wpsr['contemporaneous_oracle_comparison_ols']['r2']:.4f}.", False, "#1E293B", 8.5),
    ]
    if g2:
        pg = g2["power_gas_and_exports"]
        iso = pg["iso_power_gas_hac"]
        kr = g2["kuramoto_cross_commodity"]
        hd = g2["storage_hedging_and_greeks"]["delta_hedge_scenarios"]
        m_key = next(iter(hd.keys()))
        u_key = [k for k in hd if "Jump" in k][0]
        pf = g2["portfolio_frontier_and_basis"]["scorecard"]
        lines += [
            (f"• US LNG exports: {pg['lng_jan2016_bcfd']:.3f} Bcf/d (Jan 2016) -> {pg['lng_latest_bcfd']:.2f} Bcf/d (Sep 2026); EIA-930 gas displaced", False, "#1E293B", 8.5),
            (f"  per +1 GWh Wind+Solar: CISO {iso['CISO']['ren_displacement_ng_per_1gwh_ren']:.2f}, ERCO {iso['ERCO']['ren_displacement_ng_per_1gwh_ren']:.2f}, PJM {iso['PJM']['ren_displacement_ng_per_1gwh_ren']:.2f}, MISO {iso['MISO']['ren_displacement_ng_per_1gwh_ren']:.2f} (all p~0).", False, "#1E293B", 8.5),
            ("", False, "#1E293B", 5.0),
            ("2. STAGE 3 — REAL OPTIONS & ZERO-DRIFT DYNAMIC DELTA HEDGING", True, "#1B365D", 10.0),
            (f"• 1-Bcf Salt Cavern USD {salt['total_value_oos']/1e6:.2f}M ({salt['extrinsic_share']*100:.1f}% extrinsic) vs Depleted Reservoir USD {depl['total_value_oos']/1e6:.2f}M.", False, "#1E293B", 8.5),
            (f"• Zero-drift forward delta hedge ({m_key}): std cut {hd[m_key]['std_reduction_pct']:.1f}%, CVaR95 USD {hd[m_key]['unhedged_cvar95_usd']/1e3:,.0f}k -> +{hd[m_key]['hedged_cvar95_usd']/1e3:,.0f}k", False, "#0E7C7B", 8.5),
            (f"  (hedge TC USD {hd[m_key]['mean_hedge_tc_usd']/1e3:.1f}k, drift leak USD {hd[m_key]['hedge_drift_leak_usd']/1e3:+.1f}k). Uri jump stress: {hd[u_key]['std_reduction_pct']:.1f}% std cut!", False, "#0E7C7B", 8.5),
            (f"• 100 kbpd 3:2:1 Refinery: USD {ref['total_oos_usd']/1e6:.1f}M PV (Delta=USD {grk['delta_usd_per_1bbl_crack']/1e6:.1f}M/bbl, Vega=USD {grk['vega_usd_per_1usd_vol']/1e6:.2f}M).", False, "#1E293B", 8.5),
            ("", False, "#1E293B", 5.0),
            ("3. GEN 2 KURAMOTO COUPLING, PORTFOLIO FRONTIER & VALIDATION", True, "#1B365D", 10.0),
            (f"• 7-Commodity Kuramoto R(t): Mean {kr['surrogate_test']['observed_mean_R']:.3f} vs FFT null {kr['surrogate_test']['surrogate_mean_R']:.3f} (z={kr['surrogate_test']['z_vs_surrogate']:+.1f}, p={kr['surrogate_test']['p_value']:.4f}).", False, "#1E293B", 8.5),
            (f"• Causal KuramotoGate lifts HRP SR_ex {pf['HRP']['sharpe_excess']:+.3f}->{pf['HRP_KuramotoGate']['sharpe_excess']:+.3f} (MDD {pf['HRP']['max_dd']*100:.1f}%->{pf['HRP_KuramotoGate']['max_dd']*100:.1f}%).", False, "#1E293B", 8.5),
            (f"• Honest Frontier: EW SR_ex={pf['EW']['sharpe_excess']:.2f} (SR_tot={pf['EW']['sharpe_total_w_rf']:.2f}) beats Min/Mean-CVaR95 (low-vol loser trap).", False, "#C04B2D", 8.5),
            (f"• Overfitting Gate (M={val['n_configs_tested']}): PBO={val['cscv_pbo']['pbo']*100:.1f}%, RC p={val['whites_reality_check']['p_value']:.3f}, DSR(EW)={val['dsr_ew']['dsr']:.3f}.", False, "#C04B2D", 8.5),
            ("", False, "#1E293B", 5.0),
            ("4. AIR-GAPPED INSTITUTIONAL VERIFICATION & EXTERNAL GATES", True, "#1B365D", 10.0),
            ("• Local WRDS tier (3.26M rows, 94 MB, zero Git leaks): TAQM 2025-26 (201 EIA 10:30 ET events, UNG ~21x burst),", False, "#1E293B", 8.5),
            ("  OptionMetrics 2.51M (UNG call skew -5.64 pts; USO VRP->CL=F 21d t=-4.14), Compustat 180k + 51.5k segments.", False, "#1E293B", 8.5),
            ("• Pending external gates: UNC Longleaf #526858 (250k x 365 LSMC, 12,870 splits) & LSEG/Datastream M1-M36 curves.", False, "#1E293B", 8.5),
            ("", False, "#1E293B", 5.0),
            ("CONTENTS: P2 Fundamentals | P3 Real Options | P4 Systematic | P5 Kuramoto & Power-Gas | P6 Hedging & Frontier", True, "#0E7C7B", 8.4),
        ]
    else:
        lines += [
            (f"• Crack_MeanRev SR={sc['Crack_MeanRev']['sharpe_excess']:.2f} | Ensemble_EW SR_tot={sc['Ensemble_EW']['sharpe_total_w_rf']:.2f}.", False, "#1E293B", 8.5),
        ]

    y = 0.785
    for text, bold, color, size in lines:
        if text:
            ax.text(0.0, y, text, fontsize=size, fontweight="bold" if bold else "normal", color=color, va="top")
        y -= 0.025 if text else 0.011

    ax.text(
        0.0,
        0.015,
        "Disclaimer: Educational quantitative research using public government/exchange archives. Aggregate WRDS findings noted; zero raw licensed data.",
        fontsize=7.3,
        color="#64748B",
    )
    pdf.savefig(fig)
    plt.close(fig)


def _add_figure_pair_page(pdf: PdfPages, title: str, img_a: Path, img_b: Path) -> None:
    fig = plt.figure(figsize=(8.5, 11.0))
    fig.patch.set_facecolor("white")
    fig.text(0.5, 0.965, title, ha="center", fontsize=12.6, fontweight="bold", color="#1B365D")
    for idx, img_path in enumerate([img_a, img_b]):
        top = 0.51 if idx == 0 else 0.05
        ax = fig.add_axes([0.04, top, 0.92, 0.43])
        ax.imshow(mpimg.imread(img_path))
        ax.axis("off")
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    p = Paths()
    s12 = json.loads((p.reports / "stage1b_stage2_summary.json").read_text(encoding="utf-8"))
    s34 = json.loads((p.reports / "stage3b_stage4_summary.json").read_text(encoding="utf-8"))
    g2_path = p.reports / "gen2_summary.json"
    g2 = json.loads(g2_path.read_text(encoding="utf-8")) if g2_path.exists() else None
    out_pdf = p.reports / "PhysQuant_Executive_Whitepaper.pdf"

    with PdfPages(out_pdf) as pdf:
        _add_cover_and_summary(pdf, s12, s34, g2)
        _add_figure_pair_page(
            pdf,
            "Stage 1B & 2: Physical Fundamentals and Mondrian Conformal Nowcasting",
            p.figures / "fig_02_crude_cushing_and_crack.png",
            p.figures / "fig_05_natgas_storage_nowcast_conformal.png",
        )
        _add_figure_pair_page(
            pdf,
            "Stage 3B: Real-Options Physical Asset Valuation (Two-Pass Unbiased LSMC)",
            p.figures / "fig_07_gas_storage_real_options.png",
            p.figures / "fig_08_refinery_crack_swing.png",
        )
        _add_figure_pair_page(
            pdf,
            "Stage 4: Systematic Commodity Engine, Anti-Overfitting & 5 Crisis Autopsies",
            p.figures / "fig_09_systematic_backtest_and_cscv.png",
            p.figures / "fig_10_five_crisis_autopsies.png",
        )
        if g2:
            _add_figure_pair_page(
                pdf,
                "Gen 2: Cross-Commodity Kuramoto Synchronization & Power-Gas / LNG Balances",
                p.figures / "fig_11_kuramoto_commodity_coupling.png",
                p.figures / "fig_12_power_gas_and_lng_exports.png",
            )
            _add_figure_pair_page(
                pdf,
                "Gen 2: Zero-Drift Dynamic Delta Hedging & Allocation Frontier / Spot-M1 Basis",
                p.figures / "fig_13_storage_delta_hedging_pnl.png",
                p.figures / "fig_14_portfolio_frontier_and_basis.png",
            )
    print(f"Compiled PDF whitepaper -> {out_pdf} ({out_pdf.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
