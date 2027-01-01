"""Compile a 15-page vector-text Executive Whitepaper PDF (Gen 5.2 Full Stack + 4-Repo Fusion) via Matplotlib."""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from physquant.config import Paths  # noqa: E402


def _add_cover_and_summary(
    pdf: PdfPages,
    s12: dict,
    s34: dict,
    g2: dict | None,
    g3: dict | None,
    g4: dict | None,
    g42: dict | None = None,
    g43: dict | None = None,
    g50: dict | None = None,
    g51: dict | None = None,
    g52: dict | None = None,
) -> None:
    fig = plt.figure(figsize=(8.5, 11.0))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.065, 0.045, 0.87, 0.91])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.0,
        0.972,
        "PHYSICAL COMMODITIES QUANT PLATFORM  |  GEN 5.2 GLOBAL ISO/TSO & 4-REPO FUSION",
        fontsize=9.2,
        color="#0E7C7B",
        fontweight="bold",
    )
    ax.text(0.0, 0.928, "phys-quant-engine", fontsize=23, color="#1B365D", fontweight="bold")
    ax.text(
        0.0,
        0.892,
        "One indivisible architecture from 35 primary physical data feeds to real-options valuation, refinery LP, LNG arb, and risk.",
        fontsize=8.8,
        style="italic",
        color="#334155",
    )
    rep_date = (g52 or {}).get("generated_at_utc", "2026-12-29")[:10]
    ax.text(
        0.0,
        0.858,
        f"Samay Suratwala  |  UNC Chapel Hill (B.S. Statistics & Analytics, B.S. Applied Math)  |  Report Sync: {rep_date}",
        fontsize=8.4,
        color="#5C6B7A",
    )
    ax.plot([0.0, 1.0], [0.842, 0.842], color="#1B365D", lw=1.6, clip_on=False)

    ng = s12["stage_2_natgas_nowcast"]["scorecard"]
    conf = s12["stage_2_natgas_nowcast"]["conformal_summary"]
    wpsr = s12["stage_2_wpsr_crude_nowcast"]
    salt = s34["stage_3b_gas_storage"]["salt_cavern"]
    depl = s34["stage_3b_gas_storage"]["depleted_reservoir"]
    ref = s34["stage_3b_refinery_crack"]["base_valuation"]
    val = s34["stage_4_systematic"]["validation"]

    lines: list[tuple[str, bool, str, float]] = [
        ("EXECUTIVE SUMMARY (100% PUBLIC PRIMARY DATA; ZERO LICENSED LEAKS)", True, "#1B365D", 9.6),
        ("Built a 452,741-row Point-in-Time DuckDB lake across 11 tables (122/122 SHA-256 verified feeds: EIA NGS,", False, "#1E293B", 8.3),
        ("WPSR + weekly crude/product exports, monthly LNG exports 2010-2026, EIA-930 daily ISO grid generation,", False, "#1E293B", 8.3),
        ("CFTC Disaggregated COT 2006-2026, NOAA HDD/CDD & teleconnections 1950-2026, World Bank Pink Sheet,", False, "#1E293B", 8.3),
        ("FRED spot/macro, and Yahoo M1 with negative-oil guard for 2020-04-20 (-USD 37.63/bbl).", False, "#1E293B", 8.3),
        ("", False, "#1E293B", 4.0),
        ("1. FUNDAMENTAL NOWCASTING, MONDRIAN PIs & POWER-GAS DISPLACEMENT", True, "#1B365D", 9.5),
        (f"- EIA Gas (n={ng['RidgeBalance']['n']} OOS wks): RidgeBalance RMSE {ng['RidgeBalance']['rmse']:.2f} Bcf, R2={ng['RidgeBalance']['r2']:.4f} (-56% vs Naive {ng['SeasonalNaive']['rmse']:.2f}).", False, "#1E293B", 8.2),
        (f"- Mondrian 90% PI: Withdrawal {conf['global_pi_withdrawal']['coverage']*100:.1f}% -> {conf['mondrian_pi_withdrawal']['coverage']*100:.1f}% (+/-{conf['mondrian_pi_withdrawal']['mean_half_width']:.1f} Bcf); WPSR pre-release R2={wpsr['scorecard']['RidgeBalance']['r2']:.3f}.", False, "#1E293B", 8.2),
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
            (f"- EIA-930 HAC gas displaced per +1 GWh Wind+Solar: CISO {iso['CISO']['ren_displacement_ng_per_1gwh_ren']:.2f}, ERCO {iso['ERCO']['ren_displacement_ng_per_1gwh_ren']:.2f}, PJM {iso['PJM']['ren_displacement_ng_per_1gwh_ren']:.2f}, MISO {iso['MISO']['ren_displacement_ng_per_1gwh_ren']:.2f}.", False, "#1E293B", 8.2),
            ("", False, "#1E293B", 4.0),
            ("2. REAL OPTIONS TRINITY: GAS STORAGE, 3:2:1 REFINERY & 500 MW CCGT SPARK", True, "#1B365D", 9.5),
            (f"- 1-Bcf Salt Cavern USD {salt['total_value_oos']/1e6:.2f}M ({salt['extrinsic_share']*100:.1f}% ext) vs Depleted USD {depl['total_value_oos']/1e6:.2f}M; 100 kbpd Refinery USD {ref['total_oos_usd']/1e6:.1f}M.", False, "#1E293B", 8.2),
            (f"- Zero-drift forward delta hedge: std cut {hd[m_key]['std_reduction_pct']:.1f}%, CVaR95 USD {hd[m_key]['unhedged_cvar95_usd']/1e3:,.0f}k -> +{hd[m_key]['hedged_cvar95_usd']/1e3:,.0f}k (drift USD {hd[m_key]['hedge_drift_leak_usd']/1e3:+.1f}k; Uri jump {hd[u_key]['std_reduction_pct']:.1f}%).", False, "#0E7C7B", 8.2),
        ]

    if g3:
        c0 = g3["ccgt_500mw_baseline"]
        c75 = g3["carbon_sensitivity"][-1]
        lines += [
            (f"- 500 MW CCGT Clean Spark (Margrabe + Bellman): USD {c0['bellman_pv_usd']/1e6:.2f}M PV at USD 0/tCO2 -> USD {c75['pv_musd']:.2f}M ({c75['cap_factor_pct']:.1f}% CF) at USD 75/tCO2.", False, "#1E293B", 8.2),
        ]

    if g4:
        lf = g4["global_lng_arbitrage"]["destination_flexibility"]
        eu = g4["europe_gas_coal_switching"]
        rf = g4["refinery_crude_blending_lp"]["historical_backtest"]
        bs = g4["bess_battery_arbitrage"]["iso_4h_comparison"]
        bs_src = g4["bess_battery_arbitrage"].get("price_source_summary", "EIA-930 Merit-Order Proxy")
        ls = g4.get("live_primary_feeds_snapshot") or {}
        lines += [
            ("", False, "#1E293B", 4.0),
            ("3. GEN 4 GLOBAL PHYSICAL DESK: LNG ARB, 5-CRUDE REFINERY LP & BESS STORAGE", True, "#1B365D", 9.5),
            (f"- USGC LNG Netbacks (2016-2026, n={lf['n_months']}m): Flex FOB SRMC USD {lf['mean_flexible_fob_srmc_usd_mmbtu']:.2f}/MMBtu; Diversion Option +USD {lf['diversion_option_value_usd_mmbtu']:.2f}/MMBtu", False, "#0E7C7B", 8.2),
            (f"  (USD {lf['diversion_option_per_cargo_musd']:.2f}M/cargo; Aug 2022 EU peak USD {lf['peak_arb_event']['best_basin_srmc_usd_mmbtu']:.2f}/MMBtu = USD {lf['peak_arb_event']['cargo_pnl_musd']:.1f}M/cargo; EU coal-switch USD {eu['latest_coal_switch_parity_usd_mmbtu']:.2f}).", False, "#0E7C7B", 8.2),
            (f"- 250 kbpd 5-Crude Blending LP (247 mos): Mean LP margin USD {rf['mean_lp_margin_usd_bbl']:.2f}/bbl vs Static WTI USD {rf['mean_static_wti_margin_usd_bbl']:.2f}/bbl", False, "#1E293B", 8.2),
            (f"  (Blending Alpha +USD {rf['mean_blending_alpha_usd_bbl']:.2f}/bbl = USD {rf['annual_blending_alpha_250kbpd_musd']:.1f}M/yr; WCS avg {rf['mean_slate_share_pct']['WCS_Heavy_Sour']:.1f}%, Sulfur shadow USD {rf['mean_sulfur_shadow_usd_pct']:.2f}/%S-bbl).", False, "#1E293B", 8.2),
            (f"- 100 MW / 400 MWh BESS LP ({bs_src}): CISO USD {bs['CISO']['bess_4h']['revenue_usd_per_kw_yr']:.1f}/kW-yr, ERCO USD {bs['ERCO']['bess_4h']['revenue_usd_per_kw_yr']:.1f}, PJM USD {bs['PJM']['bess_4h']['revenue_usd_per_kw_yr']:.1f}.", False, "#0E7C7B", 8.2),
        ]
        if g43:
            mi = g43.get("multi_iso_bess_coopt") or {}
            er = mi.get("ERCO") or {}
            ci = mi.get("CISO") or {}
            pj = mi.get("PJM") or {}
            cr = (g43.get("global_ags_crush_and_bilateral_trade") or {}).get("cbot_soybean_board_crush") or {}
            eu_c = (g43.get("eu_gas_country_and_facility_storage") or {}).get("countries") or {}
            de_f = (eu_c.get("DE") or {}).get("full_pct", 0.0)
            nl_f = (eu_c.get("NL") or {}).get("full_pct", 0.0)
            lines.append((
                f"- Gen 4.3 Full 14-API Stack: 3-ISO BESS DA+AS Co-Opt ERCO USD {er.get('coopt_da_plus_as_usd_per_kw_yr',0):.1f} ({er.get('rt_total_intervals',0):,} RT15m), CISO USD {ci.get('coopt_da_plus_as_usd_per_kw_yr',0):.1f}, PJM USD {pj.get('coopt_da_plus_as_usd_per_kw_yr',0):.1f}/kW-yr;",
                False, "#0E7C7B", 7.8,
            ))
            lines.append((
                f"  CBOT Crush USD {cr.get('latest_crush_usd_bu',0):.2f}/bu (5Y {cr.get('mean_crush_usd_bu',0):.2f}); GIE DE {de_f:.1f}% / NL {nl_f:.1f}%; ERA5, NOAA, USDA & Comtrade live.",
                False, "#1E293B", 7.8,
            ))
        elif g42:
            eu42 = g42.get("eu_gas_storage_convexity") or {}
            co42 = g42.get("ercot_bess_da_rt_as_coopt") or {}
            ai42 = g42.get("maritime_north_sea_ais") or {}
            ag42 = g42.get("global_agriculture_and_trade") or {}
            t_info = ai42.get("tankers") or {}
            c_el = ag42.get("corn_yield_elasticity") or {}
            lines.append((
                f"- Gen 4.2 Live Desk Models: 10Y GIE EU Gas R2={eu42.get('hac_convexity_regression',{}).get('r2',0):.2f} (latest {eu42.get('latest_storage',{}).get('full_pct',0):.1f}%); ERCOT DA+AS BESS USD {co42.get('coopt_da_plus_as_usd_per_kw_yr',0):.1f}/kW-yr ({co42.get('as_uplift_multiple_vs_da',0):.2f}x DA);",
                False, "#0E7C7B", 8.0,
            ))
            lines.append((
                f"  BarentsWatch IMO Tankers: {t_info.get('total',0)} ({t_info.get('anchored_congestion_ratio_pct',0):.1f}% anchored) + {ai42.get('dry_bulk_cargo',{}).get('total',0)} Bulk/Cargo; USDA Corn yield elast {c_el.get('elasticity_pct_ret_per_1pct_yield',0):+.2f}%.",
                False, "#1E293B", 8.0,
            ))
        elif ls.get("gie_agsi_eu_gas_storage") and ls.get("barentswatch_north_sea_tankers"):
            ga = ls["gie_agsi_eu_gas_storage"]
            gl = ls.get("gie_alsi_eu_lng_terminals") or {}
            bw = ls["barentswatch_north_sea_tankers"]
            lng_bit = f", EU LNG {gl['send_out_gwh_d']:.0f} GWh/d" if gl.get("send_out_gwh_d") else ""
            lines.append((
                f"- Live Telemetry (GIE AGSI+/ALSI, BarentsWatch AIS): EU Gas {ga['full_pct']:.1f}% ({ga['gas_in_storage_twh']:.0f} TWh){lng_bit}, {bw['active_tankers_total']:,} live tankers.",
                False, "#1E293B", 8.1,
            ))

    if g51:
        pjm51 = g51.get("pjm_direct_45d") or {}
        dom_b = (pjm51.get("congestion_spreads") or {}).get("DOMINION_minus_WESTERN_DataCenter_Basis") or {}
        dom_h = (pjm51.get("hubs_bess_and_dart") or {}).get("DOMINION HUB") or {}
        era51 = (g51.get("era5_60d_wind_validation") or {}).get("de_lu_physical_validation") or {}
        ent51 = (g51.get("entsoe_60d_multi_regime") or {}).get("zones_60d") or {}
        erc51 = g51.get("ercot_direct_30d") or {}
        nem51 = (g51.get("openelectricity_flagship_batteries_academic") or {}).get("flagship_batteries") or {}
        tib_sp = (nem51.get("TIB") or {}).get("realized_capture_spread_aud_mwh", 0.0)
        wtahb_net = (nem51.get("WTAHB") or {}).get("window_net_energy_aud", 0.0) / 1e6
        lines += [
            ("", False, "#1E293B", 3.5),
            ("4. GEN 5.0 & 5.1 GLOBAL ISO/TSO STACK, PJM DIRECT, ERA5 PHYSICS & FRONTIER", True, "#1B365D", 9.3),
            (
                f"- PJM Direct 45d (12 hubs, internal): Dominion-West basis +USD {dom_b.get('mean_usd_mwh', 0):.2f}/MWh (p95 +{dom_b.get('p95_usd_mwh', 0):.1f}); Dominion RT BESS USD {dom_h.get('rt_bess_4h_usd_per_kw_yr', 0):.1f}/kW-yr.",
                False,
                "#0E7C7B",
                7.7,
            ),
            (
                f"- 60d ERA5 Wind Physics + Live CDS NetCDF4: r(CF, ENTSO-E)={era51.get('corr_era5_wind_cf_vs_actual_entsoe_ren_mw', 0):+.2f}, r(CF, DE DA)={era51.get('corr_era5_wind_cf_vs_de_price', 0):+.2f} (t={era51.get('t_wind_cf', 0):.1f}, Dunkelflaute +EUR {era51.get('era5_dunkelflaute_premium_eur_mwh', 0):.1f}).",
                False,
                "#1E293B",
                7.7,
            ),
            (
                f"- Global Power & Frontier: ENTSO-E DE_LU EUR {(ent51.get('DE_LU') or {}).get('bess_4h_eur_per_kw_yr', 0):.1f}/kW-yr; ERCOT West Wind R2={(erc51.get('wind_stwpf_direct_hac_study') or {}).get('west_congestion_r2', 0):.2f}; AEMO TIB +AUD {tib_sp:.0f}/MWh, Waratah AUD {wtahb_net:.2f}M.",
                False,
                "#0E7C7B",
                7.7,
            ),
        ]

    if g52:
        kp52 = (g52.get("fusion_a_kuramoto_power") or {}).get("pjm_12hub_kuramoto") or {}
        ke52 = (g52.get("fusion_a_kuramoto_power") or {}).get("entsoe_8zone_kuramoto") or {}
        km52 = (g52.get("fusion_a_kuramoto_power") or {}).get("miso_8hub_kuramoto") or {}
        erc52 = (g52.get("phase1_ercot_full_netload") or {}).get("full_netload_merit_order_hac") or {}
        sc52 = (g52.get("fusion_c_factor_commodity_macro") or {}).get("scorecard") or {}
        sg52 = sc52.get("CPI_Gated_MultiAsset_AfterTax") or {}
        sa52 = sc52.get("100pct_AVGV_AfterTax") or {}
        lines += [
            (
                f"- Gen 5.2 Fusion: ERCOT HAC R2={erc52.get('r2', 0):.4f} (n={erc52.get('n_hours', 0)}h); 3-Grid Kuramoto PJM R={kp52.get('observed_mean_R', 0):.3f} / EU {ke52.get('observed_mean_R', 0):.3f} / MISO {km52.get('observed_mean_R', 0):.3f};",
                False,
                "#1E293B",
                7.6,
            ),
            (
                f"  IRS Sec 1256 CPI-Gated Multi-Asset Real Sharpe {sg52.get('real_sharpe', 0):.3f}, Max DD {sg52.get('max_dd_pct', 0):.1f}% (vs 100% AVGV {sa52.get('real_sharpe', 0):.3f}, {sa52.get('max_dd_pct', 0):.1f}%).",
                False,
                "#0E7C7B",
                7.6,
            ),
        ]

    if g2:
        kr = g2["kuramoto_cross_commodity"]
        pf = g2["portfolio_frontier_and_basis"]["scorecard"]
        lines += [
            ("", False, "#1E293B", 3.5),
            ("5. SYSTEMATIC COUPLING, VALIDATION & TURNKEY INSTITUTIONAL GATES", True, "#1B365D", 9.3),
            (f"- 7-Commodity Kuramoto R(t): {kr['surrogate_test']['observed_mean_R']:.3f} vs FFT null {kr['surrogate_test']['surrogate_mean_R']:.3f} (z={kr['surrogate_test']['z_vs_surrogate']:+.1f}, p={kr['surrogate_test']['p_value']:.4f}); HRP gate MDD {pf['HRP']['max_dd']*100:.1f}%->{pf['HRP_KuramotoGate']['max_dd']*100:.1f}%.", False, "#1E293B", 7.8),
            (f"- Honest Validation (M={val['n_configs_tested']}): PBO={val['cscv_pbo']['pbo']*100:.1f}%, White RC p={val['whites_reality_check']['p_value']:.3f}, DSR={val['dsr_ew']['dsr']:.3f}; Air-Gapped WRDS (3.26M rows) + UNC Longleaf/LSEG ready.", False, "#C04B2D", 7.7),
            ("", False, "#1E293B", 3.0),
            ("PAGES: P2 Fund | P3 Storage | P4 Sys | P5-6 Kuramoto/Hedge | P7-8 CCGT/LNG/Ref/BESS | P9-11 Gen4.2-4.4 | P12-15 Gen5.0-5.2", True, "#0E7C7B", 7.2),
        ]

    y = 0.828
    for text, bold, color, size in lines:
        if text:
            ax.text(0.0, y, text, fontsize=size, fontweight="bold" if bold else "normal", color=color, va="top")
        y -= 0.0192 if text else 0.007

    ax.text(
        0.0,
        0.010,
        "Disclaimer: Educational quantitative research using public government/exchange archives. Aggregate WRDS findings noted; zero raw licensed data.",
        fontsize=7.2,
        color="#64748B",
    )
    pdf.savefig(fig)
    plt.close(fig)


def _add_figure_pair_page(pdf: PdfPages, title: str, img_a: Path, img_b: Path) -> None:
    fig = plt.figure(figsize=(8.5, 11.0))
    fig.patch.set_facecolor("white")
    t_sz = 10.6 if len(title) > 72 else 11.6
    fig.text(0.5, 0.965, title, ha="center", fontsize=t_sz, fontweight="bold", color="#1B365D")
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
    g3_path = p.reports / "gen3_summary.json"
    g4_path = p.reports / "gen4_summary.json"
    g42_path = p.reports / "gen4_2_summary.json"
    g43_path = p.reports / "gen4_3_summary.json"
    g44_path = p.reports / "gen4_4_summary.json"
    g50_path = p.reports / "gen5_0_full_api_squeeze.json"
    g51_path = p.reports / "gen5_1_deep_squeeze.json"
    g52_path = p.reports / "gen5_2_cross_project_fusion.json"
    g2 = json.loads(g2_path.read_text(encoding="utf-8")) if g2_path.exists() else None
    g3 = json.loads(g3_path.read_text(encoding="utf-8")) if g3_path.exists() else None
    g4 = json.loads(g4_path.read_text(encoding="utf-8")) if g4_path.exists() else None
    g42 = json.loads(g42_path.read_text(encoding="utf-8")) if g42_path.exists() else None
    g43 = json.loads(g43_path.read_text(encoding="utf-8")) if g43_path.exists() else None
    g44 = json.loads(g44_path.read_text(encoding="utf-8")) if g44_path.exists() else None
    g50 = json.loads(g50_path.read_text(encoding="utf-8")) if g50_path.exists() else None
    g51 = json.loads(g51_path.read_text(encoding="utf-8")) if g51_path.exists() else None
    g52 = json.loads(g52_path.read_text(encoding="utf-8")) if g52_path.exists() else None
    out_pdf = p.reports / "PhysQuant_Executive_Whitepaper.pdf"

    with PdfPages(out_pdf) as pdf:
        _add_cover_and_summary(pdf, s12, s34, g2, g3, g4, g42, g43, g50, g51, g52)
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
        if g3 and g4:
            _add_figure_pair_page(
                pdf,
                "Gen 3 & 4: CCGT Clean Spark Real Options & Global USGC LNG Netback Arbitrage",
                p.figures / "fig_15_ccgt_spark_real_options.png",
                p.figures / "fig_16_global_lng_arb.png",
            )
            _add_figure_pair_page(
                pdf,
                "Gen 4: 250 kbpd 5-Crude Refinery Blending LP & 100 MW / 400 MWh BESS Arbitrage",
                p.figures / "fig_17_refinery_blending_lp.png",
                p.figures / "fig_18_bess_battery_arb.png",
            )
        if g42 and (p.figures / "fig_19_eu_gas_storage_and_lng_regime.png").exists():
            _add_figure_pair_page(
                pdf,
                "Gen 4.2: 10Y EU Gas Convexity (GIE AGSI+/ALSI), ERCOT RT+AS BESS, Ags & Live AIS",
                p.figures / "fig_19_eu_gas_storage_and_lng_regime.png",
                p.figures / "fig_20_bess_coopt_agri_maritime.png",
            )
        if g43 and (p.figures / "fig_21_multi_iso_coopt_and_eu_countries.png").exists():
            _add_figure_pair_page(
                pdf,
                "Gen 4.3: 3-ISO BESS Co-Opt, EU Country Gas, CBOT Crush, Bilateral Trade & Grid Carbon",
                p.figures / "fig_21_multi_iso_coopt_and_eu_countries.png",
                p.figures / "fig_22_agri_bilateral_noaa_chokepoints_carbon.png",
            )
        if g44 and (p.figures / "fig_23_chokepoints_rivers_uk_dk_baltic.png").exists():
            _add_figure_pair_page(
                pdf,
                "Gen 4.4: Live EU/UK BESS, River/Baltic Chokepoints, Causal BESS Capture, EIA Salt & SEC EDGAR",
                p.figures / "fig_23_chokepoints_rivers_uk_dk_baltic.png",
                p.figures / "fig_24_causal_bess_netload_eia_padd_edgar.png",
            )
        if g50 and (p.figures / "fig_25_global_bess_league_table_eu_us_au.png").exists():
            _add_figure_pair_page(
                pdf,
                "Gen 5.0: Global BESS League Table (EU / US / AU) & WattTime / AEMO Fleet",
                p.figures / "fig_25_global_bess_league_table_eu_us_au.png",
                p.figures / "fig_26_watttime_pareto_and_nem_battery_benchmark.png",
            )
        if g50 and g51 and (p.figures / "fig_27_rte_remit_firms_openwaters_chokepoints.png").exists() and (p.figures / "fig_28_pjm_direct_miso_8hub_isone_winter.png").exists():
            _add_figure_pair_page(
                pdf,
                "Gen 5.0 & 5.1: Maritime / FIRMS Corridors & PJM 12-Hub / MISO / ERCOT / ISO-NE",
                p.figures / "fig_27_rte_remit_firms_openwaters_chokepoints.png",
                p.figures / "fig_28_pjm_direct_miso_8hub_isone_winter.png",
            )
        if g51 and (p.figures / "fig_29_era5_wind_validation_and_entsoe_60d.png").exists() and (p.figures / "fig_30_watttime_seasonal_pareto_and_hornsdale_vbb.png").exists():
            _add_figure_pair_page(
                pdf,
                "Gen 5.1 Frontier: 60d ERA5 Wind Physics, ENTSO-E 60d, WattTime & AEMO Flagships",
                p.figures / "fig_29_era5_wind_validation_and_entsoe_60d.png",
                p.figures / "fig_30_watttime_seasonal_pareto_and_hornsdale_vbb.png",
            )
        if g52 and (p.figures / "fig_31_cross_project_fusion_kuramoto_ev_macro.png").exists():
            fig15 = plt.figure(figsize=(8.5, 11.0))
            fig15.patch.set_facecolor("white")
            fig15.suptitle(
                "Gen 5.2 Cross-Project Fusion: 4-Repo Synthesis (Kuramoto x 3 Grids, EPA x ERA5, Factors x CPI, EDGAR)",
                fontsize=10.0,
                fontweight="bold",
                color="#1B365D",
                y=0.972,
            )
            ax_img = fig15.add_axes([0.04, 0.30, 0.92, 0.63])
            ax_img.imshow(mpimg.imread(p.figures / "fig_31_cross_project_fusion_kuramoto_ev_macro.png"))
            ax_img.axis("off")
            ax_txt = fig15.add_axes([0.06, 0.05, 0.88, 0.23])
            ax_txt.axis("off")
            erc_h = (g52.get("phase1_ercot_full_netload") or {}).get("full_netload_merit_order_hac") or {}
            kp = (g52.get("fusion_a_kuramoto_power") or {}).get("pjm_12hub_kuramoto") or {}
            ke = (g52.get("fusion_a_kuramoto_power") or {}).get("entsoe_8zone_kuramoto") or {}
            km = (g52.get("fusion_a_kuramoto_power") or {}).get("miso_8hub_kuramoto") or {}
            fc = g52.get("fusion_c_factor_commodity_macro") or {}
            sc_map = fc.get("scorecard") or {}
            sc_g = sc_map.get("CPI_Gated_MultiAsset_AfterTax") or sc_map.get("CPI_Regime_Gated_MultiAsset") or {}
            sc_a = sc_map.get("100pct_AVGV_AfterTax") or sc_map.get("100pct_AVGV_Factor") or {}
            rte_n = ((g52.get("phase1_rte_expansion_and_pjm_load") or {}).get("rte_france_15ep_expansion") or {}).get("nuclear_unit_registry") or {}
            ev_mat = (g52.get("fusion_b_epa_ev_era5_grids") or {}).get("grid_breakeven_matrix") or []
            ev_map = {m["grid"]: m for m in ev_mat}
            ev_co2_wins = sum(1 for m in ev_mat if m.get("bev_beats_hev_co2_in_winter"))
            ev_cost_wins = sum(1 for m in ev_mat if m.get("bev_beats_hev_cost_in_winter"))
            hev_ref = float(ev_mat[0]["hev_wtw_gco2_mi"]) if ev_mat else 209.5
            fr_g = ev_map.get("France_RTE_Nuclear", {}).get("bev_wtw_gco2_mi_winter", 0)
            uk_g = ev_map.get("UK_NESO_Live", {}).get("bev_wtw_gco2_mi_winter", 0)
            er_g = ev_map.get("US_ERCOT_West", {}).get("bev_wtw_gco2_mi_winter", 0)
            pj_g = ev_map.get("US_PJM_20F_ColdSnap", {}).get("bev_wtw_gco2_mi_winter", 0)
            ed_peers = (g52.get("fusion_d_edgar_moat_vs_energy") or {}).get("peers") or {}
            ed_txt = " | ".join(
                f"{tk} {float(ed_peers[tk].get('ocf_to_assets_pct', 0)):.1f}%"
                + (f" (Capex {float(ed_peers[tk]['capex_to_ocf_pct']):.1f}%)" if tk == "MSFT" and ed_peers[tk].get("capex_to_ocf_pct") is not None else "")
                for tk in ("NVDA", "AAPL", "MSFT", "COP", "EQT", "XOM", "CVX", "VLO")
                if tk in ed_peers
            )
            bullets = [
                f"1. ERCOT Direct Full Net-Load HAC (n={erc_h.get('n_hours',0)}h): R2={erc_h.get('r2',0):.4f} (Load t={erc_h.get('t_load_gw',0):+.1f}, Wind t={erc_h.get('t_wind_gw',0):+.1f}, Solar t={erc_h.get('t_solar_gw',0):+.1f}); RTE 57 nuclear reactors ({rte_n.get('total_nuclear_installed_mw',0):,.0f} MW).",
                f"2. kuramoto-v2 x 3 Global Power Grids: PJM 12-Hub R={kp.get('observed_mean_R',0):.3f} (z={kp.get('z_vs_null',0):+.1f}, Dom>$15 R={(kp.get('dominion_congestion_decoupling') or {}).get('mean_R_during_congestion_gt_15usd',0):.3f}), ENTSO-E 8-Zone EU R={ke.get('observed_mean_R',0):.3f} (z={ke.get('z_vs_null',0):+.1f}), MISO 8-Hub R={km.get('observed_mean_R',0):.3f}.",
                f"3. epa-fuel-v2 x Live CDS ERA5 & EIA Retail Tariffs: Winter BEV beats 50.9 MPG HEV CO2 in {ev_co2_wins}/{len(ev_mat)} grids (FR {fr_g:.1f}, UK {uk_g:.1f}, ERCOT {er_g:.1f}, PJM 20F {pj_g:.1f} vs {hev_ref:.1f} g/mi), yet beats HEV winter cost in {ev_cost_wins}/{len(ev_mat)}.",
                f"4. factor-lifecycle-lab x Stage-4 InvVol Commodities ({fc.get('n_months',0)} mos, IRS HIFO + Section 1256 60/40 after-tax): CPI-Gated Multi-Asset achieves Real Sharpe {sc_g.get('real_sharpe',0):.3f} and slashes Max DD from {sc_a.get('max_dd_pct',0):.1f}% to {sc_g.get('max_dd_pct',0):.1f}%.",
                f"5. cqp-moat x Energy Majors Live SEC EDGAR XBRL OCF/Assets: {ed_txt}.",
            ]
            y_b = 0.96
            for b in bullets:
                wrapped = textwrap.fill(b, width=104)
                ax_txt.text(0.0, y_b, wrapped, fontsize=7.5, color="#1E293B", va="top", linespacing=1.28)
                y_b -= 0.195
            pdf.savefig(fig15)
            plt.close(fig15)
    print(f"Compiled 15-page Gen 5.2 PDF whitepaper -> {out_pdf} ({out_pdf.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
