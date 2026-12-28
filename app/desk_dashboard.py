"""Interactive 10-Tab Institutional Desk Dashboard for phys-quant-engine (Gen 5.1 Full Stack).

Covers all 13 research generations:
  1. Live Fundamentals & Inventories (EIA, CFTC, NOAA, World Bank)
  2. Nowcasting & Mondrian Conformal PIs
  3. Real-Options Lab (Interactive Gas Storage LSMC, Refinery Swing & 500 MW CCGT Clean Spark)
  4. Global LNG Netback Arbitrage & 5-Crude Refinery Blending LP (Interactive Sandboxes)
  5. 3-ISO BESS Co-Optimization (DA/RT/AS) & Causal Forecast Capture Ratio
  6. 10Y EU Gas Storage (GIE AGSI+/ALSI/Salt-vs-Depleted) & Live DE/DK/UK Power
  7. Global Agriculture, Daily CBOT Board Crush & UN Comtrade Bilateral Trade
  8. Physical Chokepoints (Rhine Kaub, Mississippi NWPS, North Sea & Baltic AIS, Grid Carbon & SEC EDGAR)
  9. Systematic Engine, Kuramoto Coupling, Zero-Drift Hedging & Crisis Autopsies
  10. Global ISO/TSO & Gen 5.1 Frontier (PJM 12-Hub, ENTSO-E 60d, ERA5 Physics, RTE, ERCOT/MISO/ISO-NE, Hornsdale/VBB, WattTime)

Run locally:
    streamlit run app/desk_dashboard.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from physquant.config import Paths  # noqa: E402
from physquant.models.lng_arb import LNGVoyageSpec, compute_voyage_unit_cost  # noqa: E402
from physquant.options.gas_storage import (  # noqa: E402
    depleted_reservoir_preset,
    salt_cavern_preset,
    value_gas_storage_lsmc,
)
from physquant.options.refinery_crack import RefinerySpec, value_refinery_crack_swing  # noqa: E402


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _show_figs(paths: Paths, names: list[str]) -> None:
    for fn in names:
        fp = paths.figures / fn
        if fp.exists():
            st.image(str(fp), use_container_width=True)


st.set_page_config(page_title="phys-quant-engine | Institutional Physical Commodities Desk", layout="wide")
st.title("Physical Commodities Quant Desk (`phys-quant-engine` Gen 5.1)")
st.caption(
    "35-source primary physical data stack (PJM, ERCOT, MISO, ISO-NE, ENTSO-E, RTE, Fingrid, REE ESIOS, "
    "ERA5, EIA, CFTC, NOAA, FRED, GIE AGSI+/ALSI/IIP, ENTSOG, National Gas UK, GridStatus.io, "
    "BarentsWatch + Digitraffic + Open Waters AIS, WSV Kaub, NWPS, Elexon, Energinet, USDA FAS/NASS, "
    "UN Comtrade, NASA FIRMS, SEC EDGAR, WattTime, OpenElectricity) | Zero licensed leaks"
)

paths = Paths()
s12 = _load_json(paths.reports / "stage1b_stage2_summary.json")
s34 = _load_json(paths.reports / "stage3b_stage4_summary.json")
g2 = _load_json(paths.reports / "gen2_summary.json")
g3 = _load_json(paths.reports / "gen3_summary.json")
g4 = _load_json(paths.reports / "gen4_summary.json")
g42 = _load_json(paths.reports / "gen4_2_summary.json")
g43 = _load_json(paths.reports / "gen4_3_summary.json")
g44 = _load_json(paths.reports / "gen4_4_summary.json")
g50 = _load_json(paths.reports / "gen5_0_full_api_squeeze.json")
g51 = _load_json(paths.reports / "gen5_1_deep_squeeze.json")
eu_desk = _load_json(paths.reports / "europe_power_desk_summary.json")

tabs = st.tabs(
    [
        "1. Fundamentals",
        "2. Nowcasting",
        "3. Real-Options Lab",
        "4. LNG & Refinery LP",
        "5. BESS Co-Opt & Causal",
        "6. EU Gas & Live Power",
        "7. Ags & Bilateral Trade",
        "8. Chokepoints & Carbon",
        "9. Systematic & Hedging",
        "10. Global ISO/TSO & Gen 5.1",
    ]
)

with tabs[0]:
    st.subheader("Physical Inventory, Regional Salt/PADD & Spread Snapshot")
    c1, c2, c3, c4 = st.columns(4)
    ng = s12.get("stage_1b_natgas_storage", {}).get("latest", {})
    cr = s12.get("stage_1b_crude_and_crack", {})
    eia44 = g44.get("eia_regional_salt_and_padd") or {}
    c1.metric("Lower-48 Gas (Bcf)", f"{ng.get('lower48_bcf', 0):,.0f}", f"{ng.get('z_5y_l48', 0):+.2f} sigma vs 5Y")
    c2.metric("Cushing Crude (MMbbl)", f"{cr.get('latest_cushing_mmbbl', 0):.2f}", f"{cr.get('latest_cushing_z5y', 0):+.2f} sigma vs 5Y")
    c3.metric("South Central Salt (Bcf)", f"{(eia44.get('natgas_regional_storage') or {}).get('South_Central_Salt_Bcf', 0):,.0f}", f"{eia44.get('salt_share_of_south_central_pct', 0)}% of SC")
    c4.metric("NYH 3:2:1 Crack ($/bbl)", f"${cr.get('latest_crack_321_usd_bbl', 0):.2f}")
    if eia44.get("padd_stocks_mbbl"):
        st.dataframe(pd.DataFrame([eia44["padd_stocks_mbbl"]]), use_container_width=True)
    _show_figs(paths, ["fig_01_natgas_storage_and_working_proxy.png", "fig_02_crude_cushing_and_crack.png", "fig_03_cftc_crowding_forward_returns.png", "fig_04_metals_macro_and_climate_regimes.png"])

with tabs[1]:
    st.subheader("Expanding-Window Storage Nowcasting & Mondrian Conformal 90% PIs")
    if s12.get("stage_2_natgas_nowcast"):
        st.dataframe(pd.DataFrame(s12["stage_2_natgas_nowcast"]["scorecard"]).T.round(3), use_container_width=True)
        st.dataframe(pd.DataFrame(s12["stage_2_natgas_nowcast"]["conformal_summary"]).T.round(3), use_container_width=True)
    _show_figs(paths, ["fig_05_natgas_storage_nowcast_conformal.png", "fig_06_wpsr_crude_nowcast.png"])

with tabs[2]:
    st.subheader("Interactive Real-Options Sandbox (Two-Pass Unbiased LSMC & 500 MW CCGT Clean Spark)")
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("#### 1-Bcf Natural Gas Storage")
        hh_vol = st.slider("Annualized Gas Vol (%)", 20, 120, 65, step=5) / 100.0
        winter_prem = st.slider("Winter-Summer Spread ($/MMBtu)", 0.2, 2.5, 1.1, step=0.1)
        if st.button("Price Salt Cavern vs Depleted Reservoir"):
            t = np.linspace(0.0, 1.0, 181)
            fwd = 3.2 - 0.5 * winter_prem * np.cos(2.0 * np.pi * t)
            sv = value_gas_storage_lsmc(salt_cavern_preset(), fwd, kappa=4.0, sigma=hh_vol, n_paths=4_000, n_grid=19)
            dv = value_gas_storage_lsmc(depleted_reservoir_preset(), fwd, kappa=4.0, sigma=hh_vol, n_paths=4_000, n_grid=19)
            st.success(f"Salt Cavern: Total ${sv.total_value_oos/1e6:.2f}M (Intrinsic ${sv.intrinsic_value/1e6:.2f}M, Extrinsic ${sv.extrinsic_value/1e6:.2f}M)")
            st.info(f"Depleted Reservoir: Total ${dv.total_value_oos/1e6:.2f}M (Intrinsic ${dv.intrinsic_value/1e6:.2f}M, Extrinsic ${dv.extrinsic_value/1e6:.2f}M)")
    with col_r:
        st.markdown("#### 100 kbpd 3:2:1 Refinery Crack Swing")
        cr_lvl = st.slider("Flat Forward 3:2:1 Crack ($/bbl)", 4.0, 40.0, 20.0, step=1.0)
        cr_vol = st.slider("Annualized Crack Vol ($/bbl)", 5.0, 40.0, 18.0, step=1.0)
        if st.button("Price Refinery Swing Option"):
            rv = value_refinery_crack_swing(RefinerySpec(op_cost_per_bbl=12.0), np.full(181, cr_lvl), kappa=3.0, sigma_usd=cr_vol, n_paths=4_000)
            st.success(f"Total OOS PV: ${rv.total_oos_usd/1e6:.2f}M | Intrinsic ${rv.intrinsic_usd/1e6:.2f}M | Util {rv.mean_utilization*100:.1f}%")
    if g3.get("ccgt_500mw_baseline"):
        st.markdown("#### 500 MW CCGT Clean Spark Real Option (Margrabe + Bellman Switching)")
        st.dataframe(pd.DataFrame(g3.get("carbon_sensitivity") or []), use_container_width=True)
    _show_figs(paths, ["fig_07_gas_storage_real_options.png", "fig_08_refinery_crack_swing.png", "fig_15_ccgt_spark_real_options.png"])

with tabs[3]:
    st.subheader("Global USGC LNG Cargo Netback Arbitrage & 250 kbpd 5-Crude Refinery Blending LP")
    c1, c2, c3, c4 = st.columns(4)
    hh_in = c1.number_input("Henry Hub ($/MMBtu)", value=3.20, step=0.25)
    ttf_in = c2.number_input("EU TTF ($/MMBtu)", value=13.50, step=0.50)
    jkm_in = c3.number_input("Asia JKM ($/MMBtu)", value=14.20, step=0.50)
    charter_in = c4.number_input("LNG Charter ($k/day)", value=85.0, step=10.0)
    spec_lng = LNGVoyageSpec(charter_rate_usd_day=charter_in * 1000.0)
    c_eu = float(compute_voyage_unit_cost(spec_lng, route="nwe", hh_price_usd_mmbtu=hh_in)["unit_shipping_and_regas_usd_mmbtu"])
    c_pan = float(compute_voyage_unit_cost(spec_lng, route="asia_panama", hh_price_usd_mmbtu=hh_in)["unit_shipping_and_regas_usd_mmbtu"])
    c_cap = float(compute_voyage_unit_cost(spec_lng, route="asia_cape", hh_price_usd_mmbtu=hh_in)["unit_shipping_and_regas_usd_mmbtu"])
    srmc_fob = spec_lng.feedgas_multiplier * hh_in + spec_lng.srmc_variable_liq_usd_mmbtu
    nb_eu = ttf_in - c_eu - srmc_fob
    nb_pan = jkm_in - c_pan - srmc_fob
    nb_cap = jkm_in - c_cap - srmc_fob
    best_nb = max(nb_eu, nb_pan)
    best_basin = "Europe (NWE / TTF)" if nb_eu >= nb_pan else "Asia (JKM via Panama)"
    st.info(
        f"Optimal Basin: **{best_basin}** | EU SRMC Margin `${nb_eu:.2f}/MMBtu` | "
        f"Asia (Panama) `${nb_pan:.2f}/MMBtu` | Asia (Cape) `${nb_cap:.2f}/MMBtu` | "
        f"Cargo SRMC P&L `${best_nb * spec_lng.cargo_mmbtu / 1e6:.2f}M`"
    )
    if g4.get("refinery_crude_blending_lp"):
        st.json(g4["refinery_crude_blending_lp"]["historical_backtest"])
    _show_figs(paths, ["fig_16_global_lng_arb.png", "fig_17_refinery_blending_lp.png"])

with tabs[4]:
    st.subheader("3-ISO 100 MW / 400 MWh BESS Co-Optimization (DA / RT / AS) & Causal Forecast Capture Ratio")
    mi = g43.get("multi_iso_bess_coopt") or {}
    cb = g44.get("us_3iso_causal_vs_perfect_bess") or {}
    if mi:
        rows = []
        for iso, d in mi.items():
            c_rec = cb.get(iso) or {}
            rows.append(
                {
                    "ISO": iso,
                    "RT Intervals": d.get("rt_total_intervals"),
                    "DA Only ($/kW-yr)": d.get("da_only_usd_per_kw_yr"),
                    "DA + AS Co-Opt ($/kW-yr)": d.get("coopt_da_plus_as_usd_per_kw_yr"),
                    "RT Only ($/kW-yr)": d.get("rt_only_usd_per_kw_yr"),
                    "Causal Forecast ($/kW-yr)": c_rec.get("causal_forecast_usd_per_kw_yr"),
                    "Causal Capture (%)": c_rec.get("causal_capture_ratio_pct"),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    if g44.get("ercot_net_load_and_west_congestion"):
        st.markdown("#### ERCOT Net-Load Forecast Error & West Texas (`HB_HOUSTON - HB_WEST`) Wind Congestion Basis")
        st.json(g44["ercot_net_load_and_west_congestion"])
    _show_figs(paths, ["fig_18_bess_battery_arb.png", "fig_21_multi_iso_coopt_and_eu_countries.png", "fig_24_causal_bess_netload_eia_padd_edgar.png"])

with tabs[5]:
    st.subheader("10Y EU Gas Storage Convexity (GIE AGSI+/ALSI/Salt-vs-Depleted) & Live Settled DE/DK/UK Power")
    eu_c = (g43.get("eu_gas_country_and_facility_storage") or {}).get("countries") or {}
    if eu_c:
        st.dataframe(pd.DataFrame(eu_c).T, use_container_width=True)
    eu_p = (g44.get("europe_live_power_and_bess") or {}).get("bess_4h_live_eu_uk") or {}
    if eu_p:
        st.markdown("#### Live Settled European 4h BESS LP (Energinet DE/DK1/DK2 + Elexon UK Balancing)")
        st.dataframe(pd.DataFrame(eu_p).T, use_container_width=True)
    _show_figs(paths, ["fig_19_eu_gas_storage_and_lng_regime.png", "fig_23_chokepoints_rivers_uk_dk_baltic.png"])

with tabs[6]:
    st.subheader("Global Agriculture, Real Daily CBOT Board Crush (ZS/ZM/ZL) & UN Comtrade Bilateral Trade")
    ag = g43.get("global_ags_crush_and_bilateral_trade") or {}
    if ag.get("cbot_soybean_board_crush"):
        st.json(ag["cbot_soybean_board_crush"])
    if ag.get("usda_fas_global_psd_balances"):
        st.dataframe(pd.DataFrame(ag["usda_fas_global_psd_balances"]).T, use_container_width=True)
    if g44.get("un_comtrade_monthly_lng_2024"):
        st.markdown("#### UN Comtrade Monthly US LNG Exports (HS 271111, 2024)")
        st.dataframe(pd.DataFrame(g44["un_comtrade_monthly_lng_2024"].get("monthly") or []), use_container_width=True)
    _show_figs(paths, ["fig_20_bess_coopt_agri_maritime.png", "fig_22_agri_bilateral_noaa_chokepoints_carbon.png"])

with tabs[7]:
    st.subheader("Physical Chokepoints (Rhine Kaub, Mississippi NWPS, North Sea & Baltic AIS), Grid Carbon & SEC EDGAR")
    c1, c2, c3, c4 = st.columns(4)
    kb = g44.get("rhine_kaub_chokepoint") or {}
    ms = ((g44.get("mississippi_river_gauges") or {}).get("gauges") or {}).get("MEMT1") or {}
    ba = g44.get("baltic_sea_digitraffic_ais") or {}
    ns = g43.get("maritime_north_sea_chokepoints") or {}
    c1.metric("Rhine Kaub (cm)", f"{kb.get('current_cm', 0):.0f} cm", f"30d min {kb.get('hist_30d_min_cm', 0):.0f} cm")
    c2.metric("Mississippi Memphis", f"{ms.get('observed_ft', 0):.2f} ft", ms.get("barge_regime", ""))
    c3.metric("North Sea IMO Tankers", f"{ns.get('live_tankers_total', 0)}", f"{ns.get('total_chokepoint_vessel_transits_window', 0)} 7d transits")
    c4.metric("Baltic IMO Tankers", f"{ba.get('tankers_total', 0)}", f"{ba.get('anchored_ratio_pct', 0)}% anchored")
    if (g44.get("sec_edgar_energy_fundamentals") or {}).get("peers"):
        st.markdown("#### SEC EDGAR XBRL Live 10-K Capex & OCF Discipline")
        st.dataframe(pd.DataFrame(g44["sec_edgar_energy_fundamentals"]["peers"]).T, use_container_width=True)
    if (g43.get("macro_weather_and_grid_carbon") or {}).get("grid_carbon_analytics"):
        st.markdown("#### Grid Carbon Parity (Open Commercial Feeds vs. Academic Benchmark)")
        st.json(g43["macro_weather_and_grid_carbon"]["grid_carbon_analytics"]["commercial_vs_academic_parity_checks"])

with tabs[8]:
    st.subheader("Systematic Engine, Kuramoto Coupling, Zero-Drift Hedging & Crisis Autopsies")
    if s34.get("stage_4_systematic"):
        st.warning(s34["stage_4_systematic"]["caveat"])
        st.dataframe(pd.DataFrame(s34["stage_4_systematic"]["scorecard"]).T.round(4), use_container_width=True)
    if g2.get("storage_hedging_and_greeks"):
        st.json(g2["storage_hedging_and_greeks"]["delta_hedge_scenarios"])
    _show_figs(paths, ["fig_09_systematic_backtest_and_cscv.png", "fig_10_five_crisis_autopsies.png", "fig_11_kuramoto_commodity_coupling.png", "fig_13_storage_delta_hedging_pnl.png", "fig_14_portfolio_frontier_and_basis.png"])

with tabs[9]:
    st.subheader("Global Primary ISO/TSO Stack & Gen 5.0 / 5.1 Institutional Frontier")
    pjm51 = g51.get("pjm_direct_45d") or {}
    ent51 = g51.get("entsoe_60d_multi_regime") or {}
    era51 = (g51.get("era5_60d_wind_validation") or {}).get("de_lu_physical_validation") or {}
    rte50 = g50.get("rte_france_full_12ep") or {}
    uk51 = (g51.get("uk_gas_and_usda_fas") or {}).get("uk_national_gas_physical") or {}

    c1, c2, c3, c4 = st.columns(4)
    dom_basis = ((pjm51.get("congestion_spreads") or {}).get("DOMINION_minus_WESTERN_DataCenter_Basis") or {})
    c1.metric(
        "PJM Dominion-West Basis",
        f"${dom_basis.get('mean_usd_mwh', 0):+.2f}/MWh" if dom_basis else "n/a",
        f"p95 ${dom_basis.get('p95_usd_mwh', 0):+.1f}/MWh" if dom_basis else "",
    )
    c2.metric(
        "ERA5 Wind CF vs DE DA",
        f"r = {era51.get('corr_era5_wind_cf_vs_de_price', 0):+.2f}" if era51 else "n/a",
        f"+EUR {era51.get('era5_dunkelflaute_premium_eur_mwh', 0):.1f} Dunkelflaute" if era51.get("era5_dunkelflaute_premium_eur_mwh") is not None else "",
    )
    c3.metric(
        "France Nuclear (RTE)",
        f"{(rte50.get('nuclear_availability') or {}).get('availability_pct', 0):.1f}%",
        f"{(rte50.get('remit_unavailabilities_v7') or {}).get('active_outages', 0)} REMIT UMMs",
    )
    c4.metric(
        "UK Gas SAP (National Gas)",
        f"{uk51.get('sap_latest_p_kwh', 0):.2f} p/kWh" if uk51.get("sap_latest_p_kwh") is not None else "n/a",
        f"SMP spread {uk51.get('smp_imbalance_spread_mean_p_kwh', 0):.2f} p/kWh" if uk51.get("smp_imbalance_spread_mean_p_kwh") is not None else "",
    )

    if pjm51.get("hubs_bess_and_dart"):
        st.markdown("#### PJM Direct 45-Day 12-Hub DA/RT BESS & DART Table (Internal/Academic)")
        st.dataframe(pd.DataFrame(pjm51["hubs_bess_and_dart"]).T, use_container_width=True)
    if ent51.get("zones_60d"):
        st.markdown("#### ENTSO-E 60-Day Pan-European 8-Zone BESS League Table")
        st.dataframe(pd.DataFrame(ent51["zones_60d"]).T, use_container_width=True)
    if (g51.get("openelectricity_flagship_batteries_academic") or {}).get("flagship_batteries"):
        st.markdown("#### AEMO NEM Flagship Utility-Scale Batteries (Hornsdale / Torrens / VBB / Waratah — Academic)")
        st.dataframe(pd.DataFrame(g51["openelectricity_flagship_batteries_academic"]["flagship_batteries"]).T, use_container_width=True)
    if eu_desk.get("ccgt_500mw_de_clean_spark"):
        st.markdown("#### Live German 500 MW CCGT Clean Spark & Dunkelflaute Desk")
        st.json({"ccgt": eu_desk.get("ccgt_500mw_de_clean_spark"), "dunkelflaute": eu_desk.get("dunkelflaute_regime")})

    _show_figs(
        paths,
        [
            "fig_25_global_bess_league_table_eu_us_au.png",
            "fig_26_watttime_pareto_and_nem_battery_benchmark.png",
            "fig_27_rte_remit_firms_openwaters_chokepoints.png",
            "fig_28_pjm_direct_miso_8hub_isone_winter.png",
            "fig_29_era5_wind_validation_and_entsoe_60d.png",
            "fig_30_watttime_seasonal_pareto_and_hornsdale_vbb.png",
        ],
    )
