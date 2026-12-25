"""Compile a crisp multi-page vector-text Executive Whitepaper PDF via Matplotlib."""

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


def _add_cover_and_summary(pdf: PdfPages, s12: dict, s34: dict) -> None:
    fig = plt.figure(figsize=(8.5, 11.0))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.07, 0.05, 0.86, 0.90])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(0.0, 0.965, "PHYSICAL COMMODITIES QUANT PLATFORM", fontsize=10, color="#0E7C7B", fontweight="bold")
    ax.text(0.0, 0.915, "phys-quant-engine", fontsize=24, color="#1B365D", fontweight="bold")
    ax.text(
        0.0,
        0.875,
        "Point-in-Time Fundamentals, Real-Options Valuation, and Anti-Overfitting Risk Validation",
        fontsize=11.0,
        color="#334155",
    )
    ax.text(
        0.0,
        0.842,
        "Samay Suratwala  |  UNC Chapel Hill (B.S. Statistics & Analytics, B.S. Applied Math)  |  December 25, 2026",
        fontsize=8.8,
        color="#5C6B7A",
    )
    ax.plot([0.0, 1.0], [0.822, 0.822], color="#1B365D", lw=1.6, clip_on=False)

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
        ("EXECUTIVE SUMMARY (100% PUBLIC PRIMARY DATA; ZERO LICENSED LEAKS)", True, "#1B365D", 10.5),
        ("Built a 357,374-row Point-in-Time DuckDB lake across 9 primary feeds (EIA NGS, EIA WPSR 1982-2026,", False, "#1E293B", 9.0),
        ("CFTC Disaggregated COT 2006-2026, NOAA HDD/CDD & AO/NAO/PNA/ENSO/MJO 1950-2026, World Bank Pink", False, "#1E293B", 9.0),
        ("Sheet 1960-2026, FRED spot/macro, and Yahoo M1 futures with negative-oil guard for 2020-04-20 (-USD 37.63).", False, "#1E293B", 9.0),
        ("Every non-market row carries DST-aware, federal-holiday-shifted release UTC & first tradable NYMEX close.", False, "#1E293B", 9.0),
        ("", False, "#1E293B", 6.0),
        ("1. STAGE 2 — STORAGE NOWCASTING & MONDRIAN CONFORMAL 90% PIs", True, "#1B365D", 10.5),
        (f"• EIA Lower-48 Gas (n={ng['RidgeBalance']['n']} OOS wks): RidgeBalance RMSE {ng['RidgeBalance']['rmse']:.2f} Bcf, R²={ng['RidgeBalance']['r2']:.4f} (vs Naive {ng['SeasonalNaive']['rmse']:.2f} Bcf, -56%).", False, "#1E293B", 8.8),
        (f"• Mondrian 90% PI eliminates winter under-coverage: Global Withdrawal {conf['global_pi_withdrawal']['coverage']*100:.1f}% (±{conf['global_pi_withdrawal']['mean_half_width']:.1f} Bcf)", False, "#1E293B", 8.8),
        (f"  -> Mondrian Withdrawal {conf['mondrian_pi_withdrawal']['coverage']*100:.1f}% (±{conf['mondrian_pi_withdrawal']['mean_half_width']:.1f} Bcf); Injection tightened to ±{conf['mondrian_pi_injection']['mean_half_width']:.1f} Bcf ({conf['mondrian_pi_injection']['coverage']*100:.1f}%).", False, "#1E293B", 8.8),
        (f"• EIA WPSR Crude pre-release Ridge R²={wpsr['scorecard']['RidgeBalance']['r2']:.4f} (RMSE {wpsr['scorecard']['RidgeBalance']['rmse']:.2f} MMbbl) vs Same-Release Oracle R²={wpsr['contemporaneous_oracle_comparison_ols']['r2']:.4f}.", False, "#1E293B", 8.8),
        ("", False, "#1E293B", 6.0),
        ("2. STAGE 3B — TWO-PASS UNBIASED LSMC REAL OPTIONS", True, "#1B365D", 10.5),
        (f"• 1-Bcf Gulf Coast Salt Cavern: USD {salt['total_value_oos']/1e6:.2f}M (Intrinsic {salt['intrinsic_value']/1e6:.2f}M + Extrinsic {salt['extrinsic_value']/1e6:.2f}M, {salt['extrinsic_share']*100:.1f}%).", False, "#1E293B", 8.8),
        (f"• 1-Bcf Appalachia Depleted Reservoir: USD {depl['total_value_oos']/1e6:.2f}M (Intrinsic {depl['intrinsic_value']/1e6:.2f}M + Extrinsic {depl['extrinsic_value']/1e6:.2f}M, {depl['extrinsic_share']*100:.1f}%).", False, "#1E293B", 8.8),
        (f"• 100 kbpd 3:2:1 Refinery (switching costs): USD {ref['total_oos_usd']/1e6:.1f}M PV ({ref['extrinsic_usd']/1e6:.1f}M extrinsic, {ref['mean_utilization']*100:.1f}% util).", False, "#1E293B", 8.8),
        (f"• CRN Greeks: Delta=USD {grk['delta_usd_per_1bbl_crack']/1e6:.1f}M/bbl | Gamma=USD {grk['gamma_usd_per_1bbl2']/1e3:.0f}k/bbl² | Vega=USD {grk['vega_usd_per_1usd_vol']/1e6:.2f}M/USD vol.", False, "#1E293B", 8.8),
        ("", False, "#1E293B", 6.0),
        ("3. STAGE 4 — SYSTEMATIC PORTFOLIO & ANTI-OVERFITTING AUDIT (HONEST RESULT)", True, "#1B365D", 10.5),
        (f"• Strongest sleeves (excess, net of Almgren-Chriss): Crack_MeanRev SR={sc['Crack_MeanRev']['sharpe_excess']:.2f} (MDD {sc['Crack_MeanRev']['max_dd']*100:.1f}%), Metals_Macro SR={sc['Metals_Macro']['sharpe_excess']:.2f}.", False, "#1E293B", 8.8),
        (f"• Ensemble_EW cuts MDD from {sc['Passive_6Cmdty']['max_dd']*100:.1f}% (Passive) to {sc['Ensemble_EW']['max_dd']*100:.1f}% (+{sc['Ensemble_EW']['cagr_total_w_rf']*100:.2f}% w/ EFFR, SR_tot={sc['Ensemble_EW']['sharpe_total_w_rf']:.2f}).", False, "#1E293B", 8.8),
        (f"• Multiple-testing audit (M={val['n_configs_tested']} configs): CSCV PBO={val['cscv_pbo']['pbo']*100:.1f}% ({val['cscv_pbo']['n_splits']} splits), Reality Check p={val['whites_reality_check']['p_value']:.3f},", False, "#C04B2D", 8.8),
        (f"  DSR(EW)={val['dsr_ew']['dsr']:.3f}, DSR(CVaR95)={val['dsr_cvar95']['dsr']:.3f}. Public M1 roll-jump caveat explicitly disclosed!", False, "#C04B2D", 8.8),
        ("", False, "#1E293B", 6.0),
        ("4. UPGRADE PATH (HPC & INSTITUTIONAL ADAPTERS)", True, "#1B365D", 10.5),
        ("• UNC Longleaf Ticket #526858 (250k x 365 LSMC, 16-block CSCV = 12,870 splits, 10,000 bootstrap reps).", False, "#1E293B", 8.8),
        ("• LSEG / Datastream 1-semester request pending -> full M1-M36 Schwartz-Smith Kalman-MLE curves & basis.", False, "#1E293B", 8.8),
        ("• Live WRDS scripts staged locally: OptionMetrics (IvyDB US), TAQM 2026 EIA 10:30 ET jumps, Gilje Shale.", False, "#1E293B", 8.8),
        ("", False, "#1E293B", 8.0),
        ("CONTENTS: Page 2: Fundamentals & Conformal Nowcast | Page 3: Real Options | Page 4: Systematic & Crises", True, "#0E7C7B", 9.0),
    ]

    y = 0.785
    for text, bold, color, size in lines:
        if text:
            ax.text(0.0, y, text, fontsize=size, fontweight="bold" if bold else "normal", color=color, va="top")
        y -= 0.0255 if text else 0.012

    ax.text(
        0.0,
        0.015,
        "Disclaimer: Educational quantitative research using public government/exchange archives. Not investment advice.",
        fontsize=7.6,
        color="#64748B",
    )
    pdf.savefig(fig)
    plt.close(fig)


def _add_figure_pair_page(pdf: PdfPages, title: str, img_a: Path, img_b: Path) -> None:
    fig = plt.figure(figsize=(8.5, 11.0))
    fig.patch.set_facecolor("white")
    fig.text(0.5, 0.965, title, ha="center", fontsize=13, fontweight="bold", color="#1B365D")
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
    out_pdf = p.reports / "PhysQuant_Executive_Whitepaper.pdf"

    with PdfPages(out_pdf) as pdf:
        _add_cover_and_summary(pdf, s12, s34)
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
    print(f"Compiled PDF whitepaper -> {out_pdf} ({out_pdf.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
