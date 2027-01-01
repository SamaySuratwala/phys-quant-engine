"""Interactive 11-Tab Institutional Desk Dashboard for phys-quant-engine (Gen 5.2 Full Stack).

Motomachi Obsidian & Gold institutional UI with zero raw JSON dumps, full Plotly interactivity,
7 live quantitative solver sandboxes, and 1-click 15-page Executive Whitepaper PDF export:
  1. Fundamentals & Regional Storage (EIA, CFTC, NOAA, World Bank, PADD)
  2. Nowcasting & Mondrian Conformal 90% PIs
  3. Real-Options Trinity Lab (Live Gas Storage LSMC, Refinery Swing & 500 MW CCGT Clean Spark)
  4. Global LNG Netback Arbitrage & Live 250 kbpd 5-Crude Refinery Blending LP (CVXPY/Clarabel)
  5. 3-ISO BESS Co-Optimization, Causal Capture & Live Sparse HiGHS BESS Dispatch Sandbox
  6. 10Y EU Gas Storage (GIE AGSI+/ALSI/Salt-vs-Depleted) & Live DE/DK/UK Power
  7. Global Agriculture, Daily CBOT Board Crush & UN Comtrade Bilateral Trade
  8. Physical Chokepoints (Rhine Kaub, Mississippi NWPS, AIS), Grid Carbon & SEC EDGAR
  9. Systematic Engine, Kuramoto Coupling, Zero-Drift Hedging & Crisis Autopsies
  10. Global ISO/TSO & Gen 5.1 Frontier (PJM 12-Hub, ENTSO-E 60d, Live CDS ERA5 Wind Sandbox, RTE, AEMO)
  11. Cross-Project Fusion Gen 5.2 (kuramoto-v2 x PJM, epa-fuel-v2 x ERA5, factor-lifecycle-lab x CPI, cqp-moat x EDGAR)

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
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from physquant.config import Paths  # noqa: E402
from physquant.data.era5_weather import read_era5_netcdf_to_hub_df  # noqa: E402
from physquant.models.lng_arb import LNGVoyageSpec, compute_voyage_unit_cost  # noqa: E402
from physquant.options.bess_arb import BESSSpec, optimize_bess_dispatch  # noqa: E402
from physquant.options.gas_storage import (  # noqa: E402
    depleted_reservoir_preset,
    salt_cavern_preset,
    value_gas_storage_lsmc,
)
from physquant.options.power_plant import CCGTPlantSpec, value_ccgt_spark_real_option  # noqa: E402
from physquant.options.refinery_crack import RefinerySpec, value_refinery_crack_swing  # noqa: E402
from physquant.options.refinery_lp import (  # noqa: E402
    DEFAULT_USGC_ASSAYS,
    ProductPriceDeck,
    RefineryUnitLimits,
    solve_refinery_slate_lp,
)

PLOTLY_LAYOUT: dict[str, Any] = {
    "template": "plotly_dark",
    "paper_bgcolor": "#0F141D",
    "plot_bgcolor": "#0F141D",
    "font": {"family": "system-ui, -apple-system, sans-serif", "color": "#E2E8F0", "size": 12},
    "margin": {"l": 48, "r": 24, "t": 44, "b": 42},
    "hoverlabel": {"bgcolor": "#161D2A", "font_color": "#F8FAFC", "bordercolor": "#D4A853"},
}

MOTOMACHI_CSS = """
<style>
  .stApp { background: radial-gradient(ellipse at top, #111927 0%, #080B10 64%); }
  h1, h2, h3 { font-family: Georgia, 'Palatino Linotype', serif !important; letter-spacing: -0.01em; }
  [data-testid="stMetric"] {
    background: linear-gradient(180deg, #0F141D, rgba(15, 20, 29, 0.88));
    border: 1px solid rgba(212, 168, 83, 0.25);
    border-top: 2px solid #D4A853;
    border-radius: 10px;
    padding: 12px 14px;
  }
  [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; color: #F8FAFC; }
  [data-testid="stMetricLabel"] { color: #94A3B8; text-transform: uppercase; letter-spacing: 0.05em; font-size: 0.76rem; }
  .stTabs [data-baseweb="tab-list"] { gap: 5px; flex-wrap: wrap; border-bottom: 1px solid rgba(255,255,255,0.08); }
  .stTabs [data-baseweb="tab"] {
    background: #0F141D; border: 1px solid rgba(255,255,255,0.08); border-radius: 8px;
    padding: 6px 12px; color: #CBD5E1; font-weight: 600; font-size: 0.82rem;
  }
  .stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(212,168,83,0.22), rgba(212,168,83,0.06)) !important;
    border-color: rgba(212,168,83,0.5) !important; color: #D4A853 !important;
  }
  .kicker { font-size: 11px; letter-spacing: 0.2em; text-transform: uppercase; color: #D4A853; font-weight: 700; margin-bottom: 2px; }
</style>
"""


@st.cache_data(show_spinner=False)
def _cached_era5(path_str: str):
    return read_era5_netcdf_to_hub_df(Path(path_str))


@st.cache_data(show_spinner=False)
def _cached_refinery_lp(wti: float, crack: float, wcs_disc: float, max_sulf: float) -> dict[str, Any]:
    deck = ProductPriceDeck(
        wti_bbl=wti,
        brent_bbl=wti + 3.4,
        rbob_bbl=wti + crack * 0.96,
        ulsd_bbl=wti + crack * 1.12,
        jet_bbl=wti + crack * 1.05,
        resid_bbl=wti - 9.5,
        lpg_bbl=wti * 0.48,
    )
    return solve_refinery_slate_lp(
        deck,
        assays=DEFAULT_USGC_ASSAYS,
        limits=RefineryUnitLimits(max_blend_sulfur_wt_pct=max_sulf),
        crude_price_overrides={"WCS_Heavy_Sour": wti + wcs_disc},
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _show_figs(paths: Paths, names: list[str], *, cols: int = 1) -> None:
    existing = [paths.figures / fn for fn in names if (paths.figures / fn).exists()]
    if not existing:
        return
    if cols == 2 and len(existing) >= 2:
        for i in range(0, len(existing), 2):
            c1, c2 = st.columns(2)
            c1.image(str(existing[i]), width="stretch")
            if i + 1 < len(existing):
                c2.image(str(existing[i + 1]), width="stretch")
    else:
        for fp in existing:
            st.image(str(fp), width="stretch")


def _style_fig(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(**PLOTLY_LAYOUT, title=title, height=height)
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.12)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.12)")
    return fig


st.set_page_config(
    page_title="phys-quant-engine | Institutional Physical Commodities Desk",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(MOTOMACHI_CSS, unsafe_allow_html=True)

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
g52 = _load_json(paths.reports / "gen5_2_cross_project_fusion.json")
eu_desk = _load_json(paths.reports / "europe_power_desk_summary.json")

with st.sidebar:
    st.markdown("<div class='kicker'>Motomachi Research Terminal</div>", unsafe_allow_html=True)
    st.markdown("### `phys-quant-engine` Gen 5.2")
    st.caption("35+ primary physical APIs | Zero licensed leaks | 11-tab institutional desk")
    wp_path = paths.reports / "PhysQuant_Executive_Whitepaper.pdf"
    if wp_path.exists():
        st.download_button(
            label="Download Executive Whitepaper (PDF)",
            data=wp_path.read_bytes(),
            file_name="PhysQuant_Executive_Whitepaper.pdf",
            mime="application/pdf",
            width="stretch",
        )
    st.divider()
    era5_dir = REPO_ROOT / "data" / "era5"
    cds_files = sorted(p.name for p in era5_dir.glob("*.zip")) if era5_dir.exists() else []
    st.markdown(f"**Live CDS ERA5 Bundles:** `{len(cds_files)}`")
    st.markdown(f"**Gen 5.2 Timestamp:** `{g52.get('generated_at_utc', 'n/a')}`")
    st.markdown("**License Boundary:** Public / Academic research only. PJM, WattTime & OpenElectricity isolated from commercial apps.")

st.markdown("<div class='kicker'>Physical Commodities Quantitative Research Platform &middot; Gen 5.2</div>", unsafe_allow_html=True)
st.title("Physical Commodities Quant Desk")
st.caption(
    "35+ primary physical data sources (PJM, ERCOT, MISO, ISO-NE, ENTSO-E, RTE 15-ep, Fingrid, REE ESIOS, "
    "Copernicus CDS ERA5 NetCDF4, EIA, CFTC, NOAA, FRED, GIE AGSI+/ALSI/IIP, ENTSOG, National Gas UK, GridStatus.io, "
    "BarentsWatch + Digitraffic + Open Waters AIS, WSV Kaub, NWPS, Elexon, Energinet, USDA FAS/NASS, "
    "UN Comtrade, NASA FIRMS, SEC EDGAR, WattTime, OpenElectricity) | 7 Interactive Solvers"
)

tabs = st.tabs(
    [
        "1. Fundamentals",
        "2. Nowcasting",
        "3. Real-Options Lab",
        "4. LNG & Refinery LP",
        "5. BESS Co-Opt & Sandbox",
        "6. EU Gas & Live Power",
        "7. Ags & Trade",
        "8. Chokepoints & Carbon",
        "9. Systematic & Hedging",
        "10. Global ISO & ERA5 Lab",
        "11. Cross-Project Fusion",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: FUNDAMENTALS
# ---------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Physical Inventory, Regional Salt/PADD & Spread Snapshot")
    c1, c2, c3, c4 = st.columns(4)
    ng = s12.get("stage_1b_natgas_storage", {}).get("latest", {})
    cr = s12.get("stage_1b_crude_and_crack", {})
    eia44 = g44.get("eia_regional_salt_and_padd") or {}
    c1.metric("Lower-48 Gas (Bcf)", f"{ng.get('lower48_bcf', 0):,.0f}", f"{ng.get('z_5y_l48', 0):+.2f} sigma vs 5Y")
    c2.metric("Cushing Crude (MMbbl)", f"{cr.get('latest_cushing_mmbbl', 0):.2f}", f"{cr.get('latest_cushing_z5y', 0):+.2f} sigma vs 5Y")
    c3.metric("South Central Salt (Bcf)", f"{(eia44.get('natgas_regional_storage') or {}).get('South_Central_Salt_Bcf', 0):,.0f}", f"{eia44.get('salt_share_of_south_central_pct', 0)}% of SC")
    c4.metric("NYH 3:2:1 Crack ($/bbl)", f"${cr.get('latest_crack_321_usd_bbl', 0):.2f}", "USGC / NYH 3:2:1", delta_color="off")

    padd = eia44.get("padd_stocks_mbbl") or {}
    if padd:
        padd_df = pd.DataFrame([{"PADD District": k.replace("_", " ").replace(" Mbbl", ""), "Stocks (MMbbl)": float(v)} for k, v in padd.items() if isinstance(v, (int, float))])
        if not padd_df.empty:
            fig_padd = px.bar(padd_df, x="PADD District", y="Stocks (MMbbl)", color="Stocks (MMbbl)", color_continuous_scale="YlOrBr")
            st.plotly_chart(_style_fig(fig_padd, "US EIA Regional PADD Crude & Product Stocks (MMbbl)", height=340), width="stretch")
    _show_figs(paths, ["fig_01_natgas_storage_and_working_proxy.png", "fig_02_crude_cushing_and_crack.png", "fig_03_cftc_crowding_forward_returns.png", "fig_04_metals_macro_and_climate_regimes.png"], cols=2)

# ---------------------------------------------------------------------------
# TAB 2: NOWCASTING & MONDRIAN CONFORMAL
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Expanding-Window Storage Nowcasting & Mondrian Conformal 90% PIs")
    if s12.get("stage_2_natgas_nowcast"):
        sc_df = pd.DataFrame(s12["stage_2_natgas_nowcast"]["scorecard"]).T.round(3)
        cf_df = pd.DataFrame(s12["stage_2_natgas_nowcast"]["conformal_summary"]).T.round(3)
        col_a, col_b = st.columns(2)
        with col_a:
            if "rmse" in sc_df.columns:
                fig_rmse = go.Figure(
                    go.Bar(
                        x=sc_df.index.tolist(),
                        y=sc_df["rmse"].astype(float),
                        marker_color=["#D4A853" if "Ridge" in m else "#3B82F6" for m in sc_df.index],
                        text=[f"{v:.2f} Bcf" for v in sc_df["rmse"].astype(float)],
                        textposition="outside",
                    )
                )
                st.plotly_chart(_style_fig(fig_rmse, "OOS Weekly EIA Gas Storage Nowcast RMSE (Bcf)", height=340), width="stretch")
        with col_b:
            if "coverage" in cf_df.columns:
                fig_cov = go.Figure(
                    go.Bar(
                        x=cf_df.index.tolist(),
                        y=cf_df["coverage"].astype(float) * 100.0,
                        marker_color=["#34D399" if "mondrian" in m.lower() else "#60A5FA" for m in cf_df.index],
                        text=[f"{v*100:.1f}%" for v in cf_df["coverage"].astype(float)],
                        textposition="outside",
                    )
                )
                fig_cov.add_hline(y=90.0, line_dash="dash", line_color="#D4A853", annotation_text="90% Target")
                st.plotly_chart(_style_fig(fig_cov, "Global vs Mondrian Regime-Conditional Conformal Coverage (%)", height=340), width="stretch")
        st.dataframe(sc_df, width="stretch")
        st.dataframe(cf_df, width="stretch")
    _show_figs(paths, ["fig_05_natgas_storage_nowcast_conformal.png", "fig_06_wpsr_crude_nowcast.png"], cols=2)

# ---------------------------------------------------------------------------
# TAB 3: REAL-OPTIONS TRINITY LAB (3 LIVE SOLVERS)
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Interactive Real-Options Trinity (Gas Storage LSMC, Refinery Swing & 500 MW CCGT Clean Spark)")
    col_l, col_m, col_r = st.columns(3)
    with col_l:
        st.markdown("#### 1. 1-Bcf Natural Gas Storage LSMC")
        hh_vol = st.slider("Annualized Gas Vol (%)", 20, 120, 65, step=5) / 100.0
        winter_prem = st.slider("Winter-Summer Spread ($/MMBtu)", 0.2, 2.5, 1.1, step=0.1)
        if st.button("Solve Salt vs Depleted LSMC", width="stretch"):
            t = np.linspace(0.0, 1.0, 181)
            fwd = 3.2 - 0.5 * winter_prem * np.cos(2.0 * np.pi * t)
            sv = value_gas_storage_lsmc(salt_cavern_preset(), fwd, kappa=4.0, sigma=hh_vol, n_paths=3_000, n_grid=19)
            dv = value_gas_storage_lsmc(depleted_reservoir_preset(), fwd, kappa=4.0, sigma=hh_vol, n_paths=3_000, n_grid=19)
            st.success(f"Salt Cavern: **${sv.total_value_oos/1e6:.2f}M** (Ext ${sv.extrinsic_value/1e6:.2f}M)")
            st.info(f"Depleted Res: **${dv.total_value_oos/1e6:.2f}M** (Ext ${dv.extrinsic_value/1e6:.2f}M)")

    with col_m:
        st.markdown("#### 2. 100 kbpd 3:2:1 Refinery Swing")
        cr_lvl = st.slider("Flat Forward 3:2:1 Crack ($/bbl)", 6.0, 40.0, 20.0, step=1.0)
        cr_vol = st.slider("Annualized Crack Vol ($/bbl)", 5.0, 35.0, 18.0, step=1.0)
        if st.button("Solve Refinery Swing Option", width="stretch"):
            rv = value_refinery_crack_swing(RefinerySpec(op_cost_per_bbl=12.0), np.full(181, cr_lvl), kappa=3.0, sigma_usd=cr_vol, n_paths=3_000)
            st.success(f"OOS PV: **${rv.total_oos_usd/1e6:.2f}M** | Intrinsic ${rv.intrinsic_usd/1e6:.2f}M | Util {rv.mean_utilization*100:.1f}%")

    with col_r:
        st.markdown("#### 3. 500 MW CCGT Clean Spark (Live Bellman)")
        p_fwd = st.slider("Power Forward ($/MWh)", 25.0, 120.0, 52.0, step=2.0)
        g_fwd = st.slider("Gas Forward ($/MMBtu)", 1.5, 10.0, 3.6, step=0.2)
        c_px = st.slider("Carbon Shadow Price ($/tCO2)", 0, 120, 35, step=5)
        if st.button("Solve CCGT Bellman + CRN Greeks", width="stretch"):
            cc = value_ccgt_spark_real_option(
                CCGTPlantSpec(carbon_price_usd_tco2=float(c_px)),
                power_fwd_usd_mwh=float(p_fwd),
                gas_fwd_usd_mmbtu=float(g_fwd),
                n_paths=2_500,
            )
            st.success(
                f"Bellman PV: **${cc['bellman_pv_usd']/1e6:.2f}M** | CF: **{cc['mean_capacity_factor_pct']:.1f}%** | "
                f"Power Delta: ${cc['delta_power_usd_per_mwh']/1e6:.2f}M/($/MWh)"
            )

    if g3.get("carbon_sensitivity"):
        cs_df = pd.DataFrame(g3["carbon_sensitivity"])
        fig_cs = go.Figure()
        fig_cs.add_trace(go.Bar(x=cs_df["carbon_usd_tco2"], y=cs_df["pv_musd"], name="Bellman PV ($M)", marker_color="#D4A853"))
        fig_cs.add_trace(go.Scatter(x=cs_df["carbon_usd_tco2"], y=cs_df["cap_factor_pct"], name="Capacity Factor (%)", yaxis="y2", line={"color": "#34D399", "width": 3}))
        fig_cs.update_layout(
            **PLOTLY_LAYOUT,
            title="500 MW CCGT Clean Spark Valuation & Dispatch Factor Across Carbon Prices ($/tCO2)",
            height=350,
            yaxis={"title": "Bellman PV ($M)"},
            yaxis2={"title": "Capacity Factor (%)", "overlaying": "y", "side": "right"},
        )
        st.plotly_chart(fig_cs, width="stretch")
    _show_figs(paths, ["fig_07_gas_storage_real_options.png", "fig_08_refinery_crack_swing.png", "fig_15_ccgt_spark_real_options.png"], cols=2)

# ---------------------------------------------------------------------------
# TAB 4: LNG ARBITRAGE & LIVE 5-CRUDE REFINERY BLENDING LP
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Global USGC LNG Cargo Netback Arbitrage")
    c1, c2, c3, c4 = st.columns(4)
    hh_in = c1.number_input("Henry Hub ($/MMBtu)", value=3.20, step=0.25)
    ttf_in = c2.number_input("EU TTF ($/MMBtu)", value=13.50, step=0.50)
    jkm_in = c3.number_input("Asia JKM ($/MMBtu)", value=14.20, step=0.50)
    charter_in = c4.number_input("LNG Charter ($k/day)", value=85.0, step=10.0)
    spec_lng = LNGVoyageSpec(charter_rate_usd_day=charter_in * 1000.0)
    c_eu = float(compute_voyage_unit_cost(spec_lng, route="nwe", hh_price_usd_mmbtu=hh_in)["total_logistics_usd_mmbtu"])
    c_pan = float(compute_voyage_unit_cost(spec_lng, route="asia_panama", hh_price_usd_mmbtu=hh_in)["total_logistics_usd_mmbtu"])
    c_cap = float(compute_voyage_unit_cost(spec_lng, route="asia_cape", hh_price_usd_mmbtu=hh_in)["total_logistics_usd_mmbtu"])
    srmc_fob = spec_lng.feedgas_multiplier * hh_in + spec_lng.srmc_variable_liq_usd_mmbtu
    nb_eu, nb_pan, nb_cap = ttf_in - c_eu - srmc_fob, jkm_in - c_pan - srmc_fob, jkm_in - c_cap - srmc_fob
    best_nb = max(nb_eu, nb_pan, nb_cap)
    best_basin = "Europe (NWE / TTF)" if nb_eu == best_nb else ("Asia (Panama)" if nb_pan == best_nb else "Asia (Cape)")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Optimal Destination", best_basin)
    m2.metric("EU TTF Netback", f"${nb_eu:.2f}/MMBtu")
    m3.metric("Asia Panama Netback", f"${nb_pan:.2f}/MMBtu")
    m4.metric("Cargo SRMC P&L (3.4 TBtu)", f"${best_nb * spec_lng.cargo_mmbtu / 1e6:.2f}M")

    st.divider()
    st.subheader("Live 250 kbpd 5-Crude USGC Refinery Blending LP (CVXPY / Clarabel)")
    rc1, rc2, rc3, rc4 = st.columns(4)
    wti_s = rc1.slider("WTI Cushing ($/bbl)", 45.0, 110.0, 72.0, step=1.0)
    crack_s = rc2.slider("3:2:1 Crack Spread ($/bbl)", 8.0, 40.0, 22.0, step=1.0)
    wcs_disc = rc3.slider("WCS Heavy-Sour Discount ($/bbl)", -25.0, -4.0, -13.5, step=0.5)
    max_sulf = rc4.slider("Hydrotreater Max Blend Sulfur (%)", 1.0, 2.4, 1.65, step=0.05)

    lp_sol = _cached_refinery_lp(wti_s, crack_s, wcs_disc, max_sulf)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Optimal LP Margin", f"${lp_sol['net_margin_usd_bbl']:.2f}/bbl", f"${lp_sol['annual_margin_musd']:.1f}M/yr EBITDA")
    k2.metric("CDU Utilization", f"{lp_sol['total_throughput_kbpd']:.0f} / 250 kbpd")
    k3.metric("Sulfur SRU Shadow Price", f"${lp_sol['shadow_prices']['sulfur_sru_usd_per_pct_bbl']:.2f}/%S-bbl")
    k4.metric("Coker Resid Shadow Price", f"${lp_sol['shadow_prices']['coker_resid_usd_bbl']:.2f}/bbl")

    grades_df = pd.DataFrame(lp_sol["grades"])
    fig_ref = px.bar(grades_df, x="crude", y="intake_kbpd", color="unconstrained_margin_usd_bbl", color_continuous_scale="Viridis", text="intake_kbpd")
    fig_ref.update_traces(texttemplate="%{text:.1f} kbpd", textposition="outside")
    st.plotly_chart(_style_fig(fig_ref, "Optimal Physical Crude Intake Slate (kbpd) Colored by Unit Net Margin ($/bbl)", height=360), width="stretch")

    hb = (g4.get("refinery_crude_blending_lp") or {}).get("historical_backtest") or {}
    if hb:
        st.caption(
            f"20-Year Historical Backtest (n={hb.get('n_months', 247)} mos): Mean LP Margin **${hb.get('mean_lp_margin_usd_bbl', 0):.2f}/bbl** "
            f"vs Static WTI **${hb.get('mean_static_wti_margin_usd_bbl', 0):.2f}/bbl** "
            f"(Blending Alpha **+${hb.get('mean_blending_alpha_usd_bbl', 0):.2f}/bbl** = **${hb.get('annual_blending_alpha_250kbpd_musd', 0):.1f}M/yr**)"
        )
    _show_figs(paths, ["fig_16_global_lng_arb.png", "fig_17_refinery_blending_lp.png"], cols=2)

# ---------------------------------------------------------------------------
# TAB 5: BESS CO-OPT & LIVE HIGHS BESS DISPATCH SANDBOX
# ---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("3-ISO 100 MW / 400 MWh BESS Co-Optimization & Causal Forecast Capture")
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
        b_df = pd.DataFrame(rows)
        fig_b = go.Figure()
        for col_n, clr in [("DA Only ($/kW-yr)", "#60A5FA"), ("DA + AS Co-Opt ($/kW-yr)", "#D4A853"), ("RT Only ($/kW-yr)", "#34D399"), ("Causal Forecast ($/kW-yr)", "#A78BFA")]:
            if col_n in b_df.columns:
                fig_b.add_trace(go.Bar(name=col_n, x=b_df["ISO"], y=b_df[col_n], marker_color=clr))
        fig_b.update_layout(barmode="group")
        st.plotly_chart(_style_fig(fig_b, "US 3-ISO Utility-Scale BESS Revenue Stacking & Causal Capture ($/kW-yr)", height=360), width="stretch")
        st.dataframe(b_df, width="stretch")

    st.divider()
    st.subheader("Live 100 MW BESS Dispatch LP Sandbox (Sparse HiGHS Solver)")
    bc1, bc2, bc3, bc4 = st.columns(4)
    b_dur = bc1.slider("Storage Duration (hours)", 1.0, 6.0, 4.0, step=0.5)
    b_rte = bc2.slider("Round-Trip Efficiency (%)", 76, 94, 86, step=1) / 100.0
    b_deg = bc3.slider("Cycling Degradation ($/MWh)", 0.0, 25.0, 10.0, step=1.0)
    b_amp = bc4.slider("Intraday Scarcity Spread ($/MWh)", 25.0, 220.0, 95.0, step=5.0)
    hrs = np.arange(168, dtype=float)
    syn_px = 38.0 - 0.35 * b_amp * np.sin(2.0 * np.pi * (hrs - 8.0) / 24.0) + 0.50 * b_amp * np.exp(-0.5 * (((hrs % 24) - 19.0) / 2.2) ** 2)
    syn_px = np.where((hrs % 48 == 19), syn_px + b_amp * 0.45, syn_px)
    b_res = optimize_bess_dispatch(syn_px, BESSSpec(power_mw=100.0, duration_hours=b_dur, round_trip_eff=b_rte, degradation_usd_mwh=b_deg))
    bm1, bm2, bm3 = st.columns(3)
    bm1.metric("Annualized Arbitrage Rev", f"${b_res['revenue_usd_per_kw_yr']:.1f}/kW-yr")
    bm2.metric("Annual Gross EBITDA (100 MW)", f"${b_res['revenue_usd_per_kw_yr'] * 100.0 / 1000.0:.2f}M/yr")
    bm3.metric("Mean Daily Cycles (FCE)", f"{b_res['fce_per_day']:.2f} FCE/d")

    enw = g44.get("ercot_net_load_and_west_congestion") or {}
    if enw:
        st.markdown("#### ERCOT Net-Load Forecast Error & West Texas (`HB_HOUSTON - HB_WEST`) Congestion")
        ec1, ec2, ec3 = st.columns(3)
        reg_c = enw.get("hac_net_load_regression") or {}
        hw_b = enw.get("houston_minus_west_congestion_basis") or {}
        n_hw = max(int(hw_b.get("n_hours") or 0), 1)
        neg_west_n = int(hw_b.get("west_neg_price_hours") or 0)
        ec1.metric("Net-Load HAC R2", f"{reg_c.get('r2', 0):.4f}")
        ec2.metric("Mean HOU-WEST Basis", f"${hw_b.get('mean_basis_usd_mwh', 0):+.2f}/MWh", f"p95 ${hw_b.get('p95_basis_usd_mwh', 0):+.2f}/MWh")
        ec3.metric("Negative West Hours", f"{100.0 * neg_west_n / n_hw:.1f}%", f"{neg_west_n} / {int(hw_b.get('n_hours') or 0)} hrs")
    _show_figs(paths, ["fig_18_bess_battery_arb.png", "fig_21_multi_iso_coopt_and_eu_countries.png", "fig_24_causal_bess_netload_eia_padd_edgar.png"], cols=2)

# ---------------------------------------------------------------------------
# TAB 6: EU GAS & LIVE POWER
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("10Y EU Gas Storage Convexity (GIE AGSI+/ALSI) & Live Settled DE/DK/UK Power")
    eu_c = (g43.get("eu_gas_country_and_facility_storage") or {}).get("countries") or {}
    if eu_c:
        euc_df = pd.DataFrame(eu_c).T.reset_index().rename(columns={"index": "Country"})
        if "full_pct" in euc_df.columns:
            fig_eug = px.bar(euc_df, x="Country", y="full_pct", color="full_pct", color_continuous_scale="Tealgrn", text="full_pct")
            fig_eug.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            st.plotly_chart(_style_fig(fig_eug, "European Underground Gas Storage Fill Levels (% Full — GIE AGSI+)", height=340), width="stretch")
        st.dataframe(euc_df, width="stretch")
    eu_p = (g44.get("europe_live_power_and_bess") or {}).get("bess_4h_live_eu_uk") or {}
    if eu_p:
        st.markdown("#### Live Settled European 4h BESS LP (Energinet DE/DK1/DK2 + Elexon UK Balancing)")
        st.dataframe(pd.DataFrame(eu_p).T, width="stretch")
    _show_figs(paths, ["fig_19_eu_gas_storage_and_lng_regime.png", "fig_23_chokepoints_rivers_uk_dk_baltic.png"], cols=2)

# ---------------------------------------------------------------------------
# TAB 7: AGS & BILATERAL TRADE
# ---------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Global Agriculture, Real Daily CBOT Board Crush (ZS/ZM/ZL) & UN Comtrade Trade")
    ag = g43.get("global_ags_crush_and_bilateral_trade") or {}
    cr_ag = ag.get("cbot_soybean_board_crush") or {}
    if cr_ag:
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Latest CBOT Crush", f"${cr_ag.get('latest_crush_usd_bu', 0):.2f}/bu")
        a2.metric("5Y Mean Crush", f"${cr_ag.get('mean_crush_usd_bu', 0):.2f}/bu")
        a3.metric("5Y Min / Max", f"${cr_ag.get('min_crush_usd_bu', 0):.2f} / ${cr_ag.get('max_crush_usd_bu', 0):.2f}")
        a4.metric("Daily Obs (5Y)", f"{cr_ag.get('n_days', 0):,}")
    if ag.get("usda_fas_global_psd_balances"):
        st.dataframe(pd.DataFrame(ag["usda_fas_global_psd_balances"]).T, width="stretch")
    if g44.get("un_comtrade_monthly_lng_2024"):
        lng_m = pd.DataFrame(g44["un_comtrade_monthly_lng_2024"].get("monthly") or [])
        if not lng_m.empty and "period" in lng_m.columns:
            ycol = next((c for c in lng_m.columns if "usd" in c.lower() or "val" in c.lower() or "qty" in c.lower()), lng_m.columns[-1])
            fig_cm = px.bar(lng_m, x="period", y=ycol, color_discrete_sequence=["#D4A853"])
            st.plotly_chart(_style_fig(fig_cm, "UN Comtrade Monthly US LNG Exports (HS 271111, 2024)", height=330), width="stretch")
        st.dataframe(lng_m, width="stretch")
    _show_figs(paths, ["fig_20_bess_coopt_agri_maritime.png", "fig_22_agri_bilateral_noaa_chokepoints_carbon.png"], cols=2)

# ---------------------------------------------------------------------------
# TAB 8: CHOKEPOINTS, AIS & CARBON
# ---------------------------------------------------------------------------
with tabs[7]:
    st.subheader("Physical Chokepoints (Rhine Kaub, Mississippi NWPS, AIS), Grid Carbon & SEC EDGAR")
    c1, c2, c3, c4 = st.columns(4)
    kb = g44.get("rhine_kaub_chokepoint") or {}
    ms = ((g44.get("mississippi_river_gauges") or {}).get("gauges") or {}).get("MEMT1") or {}
    ba = g44.get("baltic_sea_digitraffic_ais") or {}
    ns = g43.get("maritime_north_sea_chokepoints") or {}
    c1.metric("Rhine Kaub (cm)", f"{kb.get('current_cm', 0):.0f} cm", f"30d min {kb.get('hist_30d_min_cm', 0):.0f} cm")
    c2.metric("Mississippi Memphis", f"{ms.get('observed_ft', 0):.2f} ft", ms.get("barge_regime", ""))
    c3.metric("North Sea IMO Tankers", f"{ns.get('live_tankers_total', 0)}", f"{ns.get('total_chokepoint_vessel_transits_window', 0)} 7d transits")
    c4.metric("Baltic IMO Tankers", f"{ba.get('tankers_total', 0)}", f"{ba.get('anchored_ratio_pct', 0)}% anchored")

    peers_e = (g44.get("sec_edgar_energy_fundamentals") or {}).get("peers") or {}
    if peers_e:
        pe_df = pd.DataFrame(peers_e).T.reset_index().rename(columns={"index": "Ticker"})
        if {"ocf_usd_bn", "capex_usd_bn"}.issubset(pe_df.columns):
            fig_ed = go.Figure()
            fig_ed.add_trace(go.Bar(name="Operating Cash Flow ($B)", x=pe_df["Ticker"], y=pe_df["ocf_usd_bn"], marker_color="#34D399"))
            fig_ed.add_trace(go.Bar(name="Capex ($B)", x=pe_df["Ticker"], y=pe_df["capex_usd_bn"], marker_color="#D4A853"))
            fig_ed.update_layout(barmode="group")
            st.plotly_chart(_style_fig(fig_ed, "SEC EDGAR XBRL Live 10-K Energy Majors OCF vs Capex ($B)", height=350), width="stretch")
        st.dataframe(pe_df, width="stretch")

    gc_p = ((g43.get("macro_weather_and_grid_carbon") or {}).get("grid_carbon_analytics") or {}).get("commercial_vs_academic_parity_checks")
    if gc_p:
        st.markdown("#### Grid Carbon Parity (Open Commercial Feeds vs Academic Benchmark)")
        st.dataframe(pd.DataFrame(gc_p).T if isinstance(gc_p, dict) else pd.DataFrame(gc_p), width="stretch")

# ---------------------------------------------------------------------------
# TAB 9: SYSTEMATIC & ZERO-DRIFT HEDGING
# ---------------------------------------------------------------------------
with tabs[8]:
    st.subheader("Systematic Engine, Kuramoto Coupling, Zero-Drift Hedging & Crisis Autopsies")
    if s34.get("stage_4_systematic"):
        st.warning(s34["stage_4_systematic"]["caveat"])
        st.dataframe(pd.DataFrame(s34["stage_4_systematic"]["scorecard"]).T.round(4), width="stretch")
    hd = (g2.get("storage_hedging_and_greeks") or {}).get("delta_hedge_scenarios") or {}
    if hd:
        hd_df = pd.DataFrame(hd).T.reset_index().rename(columns={"index": "Scenario"})
        if "std_reduction_pct" in hd_df.columns:
            fig_hd = px.bar(hd_df, x="Scenario", y="std_reduction_pct", color_discrete_sequence=["#34D399"], text="std_reduction_pct")
            fig_hd.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            st.plotly_chart(_style_fig(fig_hd, "Zero-Drift Forward Delta Hedge Volatility Reduction (%)", height=330), width="stretch")
        st.dataframe(hd_df, width="stretch")
    _show_figs(paths, ["fig_09_systematic_backtest_and_cscv.png", "fig_10_five_crisis_autopsies.png", "fig_11_kuramoto_commodity_coupling.png", "fig_13_storage_delta_hedging_pnl.png", "fig_14_portfolio_frontier_and_basis.png"], cols=2)

# ---------------------------------------------------------------------------
# TAB 10: GLOBAL ISO/TSO, GEN 5.1 & LIVE CDS ERA5 WIND PHYSICS SANDBOX
# ---------------------------------------------------------------------------
with tabs[9]:
    st.subheader("Global Primary ISO/TSO Stack & Gen 5.1 Institutional Frontier")
    pjm51 = g51.get("pjm_direct_45d") or {}
    ent51 = g51.get("entsoe_60d_multi_regime") or {}
    era51 = (g51.get("era5_60d_wind_validation") or {}).get("de_lu_physical_validation") or {}
    rte50 = g50.get("rte_france_full_12ep") or {}
    uk51 = (g51.get("uk_gas_and_usda_fas") or {}).get("uk_national_gas_physical") or {}

    c1, c2, c3, c4 = st.columns(4)
    dom_basis = (pjm51.get("congestion_spreads") or {}).get("DOMINION_minus_WESTERN_DataCenter_Basis") or {}
    c1.metric("PJM Dominion-West Basis", f"${dom_basis.get('mean_usd_mwh', 0):+.2f}/MWh" if dom_basis else "n/a", f"p95 ${dom_basis.get('p95_usd_mwh', 0):+.1f}/MWh" if dom_basis else "")
    c2.metric("ERA5 Wind CF vs DE DA", f"r = {era51.get('corr_era5_wind_cf_vs_de_price', 0):+.2f}" if era51 else "n/a", f"+EUR {era51.get('era5_dunkelflaute_premium_eur_mwh', 0):.1f} Dunkelflaute" if era51.get("era5_dunkelflaute_premium_eur_mwh") is not None else "")
    c3.metric("France Nuclear (RTE)", f"{float(rte50.get('nuclear_fleet_availability_pct') or 0.0):.1f}%", f"{int((rte50.get('remit_unavailabilities_v7') or {}).get('active_events') or 0)} REMIT UMMs")
    c4.metric("UK Gas SAP (National Gas)", f"{uk51.get('sap_latest_p_kwh', 0):.2f} p/kWh" if uk51.get("sap_latest_p_kwh") is not None else "n/a", f"SMP spread {uk51.get('smp_imbalance_spread_mean_p_kwh', 0):.2f} p/kWh" if uk51.get("smp_imbalance_spread_mean_p_kwh") is not None else "")

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        if pjm51.get("hubs_bess_and_dart"):
            pj_df = pd.DataFrame(pjm51["hubs_bess_and_dart"]).T.reset_index().rename(columns={"index": "Hub"})
            if "rt_bess_4h_usd_per_kw_yr" in pj_df.columns:
                fig_pj = px.bar(pj_df.sort_values("rt_bess_4h_usd_per_kw_yr"), x="rt_bess_4h_usd_per_kw_yr", y="Hub", orientation="h", color="rt_bess_4h_usd_per_kw_yr", color_continuous_scale="YlOrBr")
                st.plotly_chart(_style_fig(fig_pj, "PJM 45-Day 12-Hub RT 4h BESS ($/kW-yr)", height=390), width="stretch")
    with col_p2:
        if ent51.get("zones_60d"):
            en_df = pd.DataFrame(ent51["zones_60d"]).T.reset_index().rename(columns={"index": "Zone"})
            if "bess_4h_eur_per_kw_yr" in en_df.columns:
                fig_en = px.bar(en_df.sort_values("bess_4h_eur_per_kw_yr"), x="bess_4h_eur_per_kw_yr", y="Zone", orientation="h", color="bess_4h_eur_per_kw_yr", color_continuous_scale="Tealgrn")
                st.plotly_chart(_style_fig(fig_en, "ENTSO-E 60-Day Pan-European 8-Zone 4h BESS (EUR/kW-yr)", height=390), width="stretch")

    # Live Copernicus CDS ERA5 NetCDF4 Wind-Turbine Physics Explorer
    st.divider()
    st.subheader("Live Copernicus CDS ERA5 NetCDF4 Wind-Turbine Physics Sandbox")
    avail_bundles = {
        "North Sea (Dec 2026 Live CDS)": REPO_ROOT / "data" / "era5" / "era5_north_sea_dec2026_cds.zip",
        "ERCOT West (Dec 2026 Live CDS)": REPO_ROOT / "data" / "era5" / "era5_ercot_west_dec2026_cds.zip",
    }
    present_bundles = {k: v for k, v in avail_bundles.items() if v.exists()}
    if present_bundles:
        ec1, ec2, ec3 = st.columns(3)
        chosen = ec1.selectbox("Live CDS NetCDF4 Region", list(present_bundles.keys()))
        v_cutin = ec2.slider("Turbine Cut-In Speed (m/s)", 2.0, 4.5, 3.0, step=0.5)
        v_rated = ec3.slider("Turbine Rated Speed (m/s)", 10.0, 15.0, 12.0, step=0.5)
        df_era, summ_era = _cached_era5(str(present_bundles[chosen]))
        df_era = df_era.copy()
        ws = df_era["wind_speed_100m_ms"].to_numpy(dtype=float)
        cf_custom = np.where(ws < v_cutin, 0.0, np.where(ws >= v_rated, 1.0, ((ws**3 - v_cutin**3) / max(v_rated**3 - v_cutin**3, 1e-6))))
        df_era["custom_cf_pct"] = cf_custom * 100.0
        dk_pct = float(np.mean(cf_custom < 0.15) * 100.0)
        ek1, ek2, ek3 = st.columns(3)
        ek1.metric("Mean 100m Wind", f"{summ_era['mean_wind_100m_ms']:.2f} m/s")
        ek2.metric("Custom Turbine CF", f"{float(np.mean(cf_custom)*100):.1f}%", f"Rated {v_rated:.1f} m/s")
        ek3.metric("Dunkelflaute Share (<15% CF)", f"{dk_pct:.1f}%")
        fig_er = go.Figure()
        fig_er.add_trace(go.Scatter(x=df_era["timestamp_utc"], y=df_era["custom_cf_pct"], name="Wind Power CF (%)", line={"color": "#34D399", "width": 2}))
        fig_er.add_hline(y=15.0, line_dash="dash", line_color="#F87171", annotation_text="Dunkelflaute Threshold (15%)")
        st.plotly_chart(_style_fig(fig_er, f"Live Copernicus CDS ERA5 Hourly Wind Capacity Factor — {chosen}", height=340), width="stretch")
    else:
        st.info("Download CDS ERA5 bundles to `data/era5/` (`era5_north_sea_dec2026_cds.zip`) to activate the live NetCDF4 explorer.")

    if (g51.get("openelectricity_flagship_batteries_academic") or {}).get("flagship_batteries"):
        st.markdown("#### AEMO NEM Flagship Utility-Scale Batteries (Hornsdale / Torrens / VBB / Waratah — Academic)")
        st.dataframe(pd.DataFrame(g51["openelectricity_flagship_batteries_academic"]["flagship_batteries"]).T, width="stretch")
    if eu_desk.get("de_500mw_ccgt_clean_spark"):
        cc_de = eu_desk["de_500mw_ccgt_clean_spark"]
        dk_de = eu_desk.get("germany_dunkelflaute_regime") or {}
        d1, d2, d3 = st.columns(3)
        d1.metric("DE 500 MW CCGT Clean Spark", f"EUR {cc_de.get('mean_clean_spark_eur_mwh', 0):+.2f}/MWh")
        d2.metric("DE CCGT In-the-Money Hours", f"{cc_de.get('in_the_money_cf_pct', 0):.1f}%")
        d3.metric("DE Dunkelflaute Price Premium", f"+EUR {dk_de.get('dunkelflaute_premium_eur_mwh', 0):.1f}/MWh")

    _show_figs(paths, ["fig_25_global_bess_league_table_eu_us_au.png", "fig_26_watttime_pareto_and_nem_battery_benchmark.png", "fig_27_rte_remit_firms_openwaters_chokepoints.png", "fig_28_pjm_direct_miso_8hub_isone_winter.png", "fig_29_era5_wind_validation_and_entsoe_60d.png", "fig_30_watttime_seasonal_pareto_and_hornsdale_vbb.png"], cols=2)

# ---------------------------------------------------------------------------
# TAB 11: CROSS-PROJECT FUSION (GEN 5.2 — 4 REPOS POOLED TOGETHER)
# ---------------------------------------------------------------------------
with tabs[10]:
    st.subheader("Gen 5.2 Cross-Project Fusion: Pooling All 4 Quant Repos & Live Global APIs")
    if not g52:
        st.info("Run `python scripts/run_gen5_2_cross_project_fusion.py` to populate Gen 5.2 Cross-Project Fusion analytics.")
    else:
        kp = (g52.get("fusion_a_kuramoto_power") or {}).get("pjm_12hub_kuramoto") or {}
        erc52 = g52.get("phase1_ercot_full_netload") or {}
        rte52 = (g52.get("phase1_rte_expansion_and_pjm_load") or {}).get("rte_france_15ep_expansion") or {}
        pjm_ld = (g52.get("phase1_rte_expansion_and_pjm_load") or {}).get("pjm_7d_forward_load") or {}

        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Kuramoto PJM 12-Hub Mean R", f"{kp.get('observed_mean_R', 0):.4f}", f"z = {kp.get('z_vs_null', 0):+.1f} vs FFT Null")
        f2.metric("ERCOT Direct Solar / Load Peak", f"{(erc52.get('solar_stppf_direct') or {}).get('peak_solar_gw', 0):.1f} / {(erc52.get('load_8zone_forecast_direct') or {}).get('peak_sys_load_fcst_gw', 0):.1f} GW")
        f3.metric("RTE French Nuclear Fleet", f"{(rte52.get('nuclear_unit_registry') or {}).get('nuclear_reactors_count', 0)} reactors", f"{(rte52.get('nuclear_unit_registry') or {}).get('total_nuclear_installed_mw', 0):,.0f} MW")
        f4.metric("PJM 7d RTO / Dominion Peak", f"{((pjm_ld.get('areas_7d_forecast') or {}).get('RTO_COMBINED') or {}).get('peak_gw', 0):.1f} GW", f"Dom {((pjm_ld.get('areas_7d_forecast') or {}).get('DOMINION') or {}).get('peak_gw', 0):.1f} GW")

        r1c1, r1c2 = st.columns(2)
        with r1c1:
            fus_a = g52.get("fusion_a_kuramoto_power") or {}
            ke = fus_a.get("entsoe_8zone_kuramoto") or {}
            km = fus_a.get("miso_8hub_kuramoto") or {}
            curve = kp.get("daily_R_curve") or []
            if curve:
                fig_k = go.Figure()
                cdf = pd.DataFrame(curve)
                fig_k.add_trace(go.Scatter(x=cdf["date"], y=cdf["R"], mode="lines+markers", name=f"PJM 12-Hub (R={kp.get('observed_mean_R',0):.2f})", line={"color": "#60A5FA", "width": 2.5}))
                if ke.get("daily_R_curve"):
                    edf = pd.DataFrame(ke["daily_R_curve"])
                    fig_k.add_trace(go.Scatter(x=edf["date"], y=edf["R"], mode="lines+markers", name=f"ENTSO-E 8-Zone EU (R={ke.get('observed_mean_R',0):.2f})", line={"color": "#34D399", "width": 2.2}))
                if km.get("daily_R_curve"):
                    mdf_k = pd.DataFrame(km["daily_R_curve"])
                    fig_k.add_trace(go.Scatter(x=mdf_k["date"], y=mdf_k["R"], mode="lines+markers", name=f"MISO 8-Hub (R={km.get('observed_mean_R',0):.2f})", line={"color": "#D4A853", "width": 2.1}))
                if kp.get("fft_null_mean_R") is not None:
                    fig_k.add_hline(y=float(kp["fft_null_mean_R"]), line_dash="dash", line_color="#F87171", annotation_text=f"FFT Null ({kp['fft_null_mean_R']:.2f})")
                st.plotly_chart(_style_fig(fig_k, "A. kuramoto-v2 x Global Power Grids (PJM, ENTSO-E EU, MISO)", height=360), width="stretch")
        with r1c2:
            mat = (g52.get("fusion_b_epa_ev_era5_grids") or {}).get("grid_breakeven_matrix") or []
            if mat:
                mdf = pd.DataFrame(mat)
                fig_ev = go.Figure()
                fig_ev.add_trace(go.Bar(name="BEV Mild (68F)", y=mdf["grid"], x=mdf["bev_wtw_gco2_mi_mild"], orientation="h", marker_color="#34D399"))
                fig_ev.add_trace(go.Bar(name="BEV Actual Winter ERA5", y=mdf["grid"], x=mdf["bev_wtw_gco2_mi_winter"], orientation="h", marker_color="#60A5FA"))
                hev_ref = float(mdf["hev_wtw_gco2_mi"].iloc[0])
                fig_ev.add_vline(x=hev_ref, line_dash="dash", line_color="#F87171", annotation_text=f"50.9 MPG HEV ({hev_ref:.1f} g/mi)")
                fig_ev.update_layout(barmode="group")
                st.plotly_chart(_style_fig(fig_ev, "B. epa-fuel-v2 x Live CDS ERA5 Winter BEV vs HEV Carbon (gCO2/mi)", height=360), width="stretch")

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            fc_sc = (g52.get("fusion_c_factor_commodity_macro") or {}).get("scorecard") or {}
            if fc_sc:
                fdf = pd.DataFrame(fc_sc).T.reset_index().rename(columns={"index": "Portfolio"})
                fig_fc = go.Figure()
                fig_fc.add_trace(go.Bar(name="High CPI (>=3.5% YoY)", y=fdf["Portfolio"], x=fdf["high_cpi_ann_pct"], orientation="h", marker_color="#F59E0B"))
                fig_fc.add_trace(go.Bar(name="Anchored CPI (<3.5%)", y=fdf["Portfolio"], x=fdf["anchored_cpi_ann_pct"], orientation="h", marker_color="#60A5FA"))
                fig_fc.update_layout(barmode="group")
                st.plotly_chart(_style_fig(fig_fc, "C. factor-lifecycle-lab x Commodity TSMOM by CPI Regime (%/yr Real)", height=360), width="stretch")
        with r2c2:
            ed_p = (g52.get("fusion_d_edgar_moat_vs_energy") or {}).get("peers") or {}
            if ed_p:
                ed_df = pd.DataFrame(ed_p).T.reset_index().rename(columns={"index": "Ticker"}).sort_values("ocf_to_assets_pct")
                fig_ed2 = px.bar(
                    ed_df,
                    x="ocf_to_assets_pct",
                    y="Ticker",
                    color="sector",
                    orientation="h",
                    color_discrete_map={"Tech_Moat": "#A78BFA", "Energy_Major": "#D4A853", "Refining_Major": "#34D399", "Gas_Producer": "#60A5FA"},
                    text="ocf_to_assets_pct",
                )
                fig_ed2.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                st.plotly_chart(_style_fig(fig_ed2, "D. cqp-moat x Energy Majors: Live SEC EDGAR 10-K OCF/Assets (%)", height=360), width="stretch")

        _show_figs(paths, ["fig_31_cross_project_fusion_kuramoto_ev_macro.png"], cols=1)
