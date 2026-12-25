"""Interactive Streamlit Forensic Desk Dashboard for phys-quant-engine.

Run locally:
    streamlit run app/desk_dashboard.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from physquant.config import Paths  # noqa: E402
from physquant.options.gas_storage import (  # noqa: E402
    depleted_reservoir_preset,
    salt_cavern_preset,
    value_gas_storage_lsmc,
)
from physquant.options.refinery_crack import RefinerySpec, value_refinery_crack_swing  # noqa: E402

st.set_page_config(page_title="Physical Commodities Quant Desk", layout="wide")
st.title("Physical Commodities Quant Desk (`phys-quant-engine`)")
st.caption("Public primary-data tier (EIA, CFTC, NOAA, FRED, World Bank, Yahoo M1 unadjusted) | Zero licensed data exposed")

paths = Paths()
s12_path = paths.reports / "stage1b_stage2_summary.json"
s34_path = paths.reports / "stage3b_stage4_summary.json"
s12 = json.loads(s12_path.read_text(encoding="utf-8")) if s12_path.exists() else {}
s34 = json.loads(s34_path.read_text(encoding="utf-8")) if s34_path.exists() else {}

tab_snap, tab_now, tab_opt, tab_sys = st.tabs(
    ["Live Fundamentals", "Nowcasting & Conformal", "Real-Options Lab", "Systematic & Crises"]
)

with tab_snap:
    st.subheader("Physical Inventory & Spread Snapshot")
    c1, c2, c3, c4 = st.columns(4)
    ng = s12.get("stage_1b_natgas_storage", {}).get("latest", {})
    cr = s12.get("stage_1b_crude_and_crack", {})
    c1.metric("Lower-48 Gas (Bcf)", f"{ng.get('lower48_bcf', 0):,.0f}", f"{ng.get('z_5y_l48', 0):+.2f}σ vs 5Y")
    c2.metric("Cushing Crude (MMbbl)", f"{cr.get('latest_cushing_mmbbl', 0):.2f}", f"{cr.get('latest_cushing_z5y', 0):+.2f}σ vs 5Y")
    c3.metric("Refinery Utilization", f"{cr.get('latest_refinery_util_pct', 0):.1f}%")
    c4.metric("NYH 3:2:1 Crack (USD/bbl)", f"${cr.get('latest_crack_321_usd_bbl', 0):.2f}")

    for fn in [
        "fig_01_natgas_storage_and_working_proxy.png",
        "fig_02_crude_cushing_and_crack.png",
        "fig_03_cftc_crowding_forward_returns.png",
        "fig_04_metals_macro_and_climate_regimes.png",
    ]:
        fp = paths.figures / fn
        if fp.exists():
            st.image(str(fp), use_container_width=True)

with tab_now:
    st.subheader("Expanding-Window Storage Nowcasting & Mondrian Conformal 90% PIs")
    if s12.get("stage_2_natgas_nowcast"):
        st.markdown("**EIA Weekly Lower-48 Gas Storage (`Bcf`)**")
        st.dataframe(pd.DataFrame(s12["stage_2_natgas_nowcast"]["scorecard"]).T.round(3))
        st.dataframe(pd.DataFrame(s12["stage_2_natgas_nowcast"]["conformal_summary"]).T.round(3))
    for fn in ["fig_05_natgas_storage_nowcast_conformal.png", "fig_06_wpsr_crude_nowcast.png"]:
        fp = paths.figures / fn
        if fp.exists():
            st.image(str(fp), use_container_width=True)

with tab_opt:
    st.subheader("Interactive Real-Options Sandbox (Two-Pass Unbiased LSMC)")
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("#### 1-Bcf Natural Gas Storage")
        hh_vol = st.slider("Annualized Gas Vol (%)", 20, 120, 65, step=5) / 100.0
        winter_prem = st.slider("Winter-Summer Spread (USD/MMBtu)", 0.2, 2.5, 1.1, step=0.1)
        if st.button("Price Salt Cavern vs Depleted Reservoir"):
            t = np.linspace(0.0, 1.0, 181)
            fwd = 3.2 - 0.5 * winter_prem * np.cos(2.0 * np.pi * t)
            sv = value_gas_storage_lsmc(salt_cavern_preset(), fwd, kappa=4.0, sigma=hh_vol, n_paths=4_000, n_grid=19)
            dv = value_gas_storage_lsmc(depleted_reservoir_preset(), fwd, kappa=4.0, sigma=hh_vol, n_paths=4_000, n_grid=19)
            st.write(f"**Salt Cavern:** Total `${sv.total_value_oos/1e6:.2f}M` | Intrinsic `${sv.intrinsic_value/1e6:.2f}M` | Extrinsic `${sv.extrinsic_value/1e6:.2f}M`")
            st.write(f"**Depleted Reservoir:** Total `${dv.total_value_oos/1e6:.2f}M` | Intrinsic `${dv.intrinsic_value/1e6:.2f}M` | Extrinsic `${dv.extrinsic_value/1e6:.2f}M`")
    with col_r:
        st.markdown("#### 100 kbpd 3:2:1 Refinery Crack Swing")
        cr_lvl = st.slider("Flat Forward 3:2:1 Crack (USD/bbl)", 4.0, 40.0, 20.0, step=1.0)
        cr_vol = st.slider("Annualized Crack Vol (USD/bbl)", 5.0, 40.0, 18.0, step=1.0)
        if st.button("Price Refinery Swing Option"):
            rv = value_refinery_crack_swing(RefinerySpec(op_cost_per_bbl=12.0), np.full(181, cr_lvl), kappa=3.0, sigma_usd=cr_vol, n_paths=4_000)
            st.write(f"**Total OOS PV:** `${rv.total_oos_usd/1e6:.2f}M` | Intrinsic `${rv.intrinsic_usd/1e6:.2f}M` | Extrinsic `${rv.extrinsic_usd/1e6:.2f}M` | Util `{rv.mean_utilization*100:.1f}%`")

    for fn in ["fig_07_gas_storage_real_options.png", "fig_08_refinery_crack_swing.png"]:
        fp = paths.figures / fn
        if fp.exists():
            st.image(str(fp), use_container_width=True)

with tab_sys:
    st.subheader("Systematic Engine, Anti-Overfitting Audit & 5 Crisis Autopsies")
    if s34.get("stage_4_systematic"):
        st.warning(s34["stage_4_systematic"]["caveat"])
        st.dataframe(pd.DataFrame(s34["stage_4_systematic"]["scorecard"]).T.round(4))
        st.json(s34["stage_4_systematic"]["validation"])
    for fn in ["fig_09_systematic_backtest_and_cscv.png", "fig_10_five_crisis_autopsies.png"]:
        fp = paths.figures / fn
        if fp.exists():
            st.image(str(fp), use_container_width=True)
