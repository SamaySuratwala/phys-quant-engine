"""Gen 4.3 Full 14-API + 3 Commercial-Safe Grid Stack Runner (Zero Unvarnished Gaps).

Executes every single primary API end-to-end with polite rate limiting & local caching:
  1. GridStatus.io (pagination fixed -> full 180d 15-min intervals!):
     - 3-ISO BESS DA-Only vs RT-Only vs DA+AS Co-Optimization (ERCO, CISO, PJM)
     - ERCOT Wind/Solar Forecast Error -> RT-DA Scarcity HAC Regression
  2. GIE AGSI+ / ALSI / IIP:
     - Country-Level DE, NL, FR, IT daily storage anomalies vs 5Y seasonal band
     - EU Salt Cavern (Fast-Cycle) vs Depleted/Aquifer (Seasonal) facility split
     - Historical REMIT IIP outages (status='all', size=300)
  3. Global Agriculture & Bilateral Physical Trade:
     - Exact Daily CBOT Board Crush (ZS=F / ZM=F / ZL=F) in $/bu & $/mt + Oil Share %
     - USDA FAS Weekly Export Sales (Soybeans 801, Corn 401, China share %)
     - USDA FAS Global PSD/WASDE Balances (Soybeans, Corn, Wheat stocks-to-use %)
     - USDA NASS Weekly Crop Condition (G/E %) & Quarterly Grain Stocks
     - US EIA Weekly Fuel Ethanol Production & Stocks
     - UN Comtrade Bilateral Trade Matrices (China Soybeans Brazil vs US, US Crude EU vs Asia, China Copper)
  4. North Sea Maritime AIS (Live IMO Tankers + 7D Historic Chokepoint Geofences, NLOD)
  5. Macro, Trading-Hub Weather, Academic Grid Carbon & Commercial-Safe Replacements:
     - NOAA NCEI CDO 5-Hub Gas-Weighted HDD & Power-Weighted CDD
     - FRED Macro Regime Panel (DTWEXBGS, T10YIE, T10Y2Y, HY OAS)
     - Academic Electricity Maps 24h Panel (phys-quant-engine academic research ONLY)
     - Commercial-Safe UK NESO (CC BY 4.0) + Fraunhofer Energy-Charts (CC BY 4.0) + US EIA-930 (Public Domain)
     - Alpha Vantage Spot & EUR/USD FX Backup
  6. ECMWF Copernicus CDS ``ecmwf-datastores-client`` live auth & ERA5 metadata verification

Outputs:
  - outputs/reports/gen4_3_summary.json
  - outputs/figures/fig_21_multi_iso_coopt_and_eu_countries.png
  - outputs/figures/fig_22_agri_bilateral_noaa_chokepoints_carbon.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from physquant.config import Paths  # noqa: E402
from physquant.data.era5_weather import verify_ecmwf_connection_and_metadata  # noqa: E402
from physquant.data.live_physical_feeds import (  # noqa: E402
    fetch_alpha_vantage_spot_and_fx,
    fetch_barentswatch_ais_vessels,
    fetch_barentswatch_historic_chokepoints,
    fetch_cbot_soybean_crush_futures,
    fetch_commercial_safe_eu_uk_carbon,
    fetch_eia930_commercial_us_carbon,
    fetch_eia_weekly_ethanol,
    fetch_electricity_maps_academic_panel,
    fetch_fred_macro_panel,
    fetch_gie_country_storage_panel,
    fetch_gie_facility_type_snapshot,
    fetch_gie_iip_outages,
    fetch_gridstatus_caiso_rt_and_as,
    fetch_gridstatus_ercot_rt_and_as,
    fetch_gridstatus_ercot_wind_solar_forecast,
    fetch_gridstatus_hub_lmp,
    fetch_gridstatus_pjm_rt_and_as,
    fetch_noaa_cdo_hub_hdd_cdd,
    fetch_un_comtrade_bilateral_matrix,
    fetch_usda_fas_esr_export_pace,
    fetch_usda_fas_psd_world_balances,
    fetch_usda_nass_crop_condition_and_stocks,
    load_dotenv_if_present,
)
from physquant.models.agri_balances import analyze_cbot_board_crush_and_global_ags  # noqa: E402
from physquant.models.eu_gas_regime import analyze_eu_country_and_facility_storage  # noqa: E402
from physquant.models.macro_weather_carbon import analyze_macro_weather_and_grid_carbon  # noqa: E402
from physquant.models.maritime_ais import (  # noqa: E402
    analyze_barentswatch_ais_snapshot,
    summarize_chokepoint_historic_traffic,
)
from physquant.options.bess_arb import (  # noqa: E402
    BESSSpec,
    analyze_ercot_renewable_forecast_error_scarcity,
    optimize_bess_coopt_multi_iso,
)


def _plot_fig21(
    multi_iso: dict[str, Any],
    eu_countries: dict[str, Any],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=180)
    fig.patch.set_facecolor("white")

    # Left: 3-ISO BESS DA-Only vs RT-Only vs DA+AS Co-Opt ($/kW-yr)
    isos = [k for k in ("ERCO", "CISO", "PJM") if k in multi_iso]
    x = np.arange(len(isos))
    w = 0.25
    da_v = [multi_iso[k]["da_only_usd_per_kw_yr"] for k in isos]
    rt_v = [multi_iso[k]["rt_only_usd_per_kw_yr"] for k in isos]
    co_v = [multi_iso[k]["coopt_da_plus_as_usd_per_kw_yr"] for k in isos]

    b1 = ax1.bar(x - w, da_v, width=w, color="#1B365D", label="DA Energy Only")
    b2 = ax1.bar(x, rt_v, width=w, color="#C04B2D", label="RT Energy Only")
    b3 = ax1.bar(x + w, co_v, width=w, color="#0E7C7B", label="DA + Ancillary Co-Opt")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.8, f"${h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{k}\n({multi_iso[k]['rt_total_intervals']:,} RT pts)" for k in isos], fontsize=9.0)
    ax1.set_ylabel("Annualized Net Revenue ($/kW-yr)", fontsize=9.5)
    ax1.set_title("3-ISO 100 MW / 400 MWh BESS Co-Optimization (Settled 180d)", fontsize=10.5, fontweight="bold", color="#1B365D")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(frameon=False, fontsize=8.5)

    # Right: EU Country Gas Storage vs 5Y Seasonal Median (GIE AGSI+)
    c_dict = eu_countries.get("countries") or {}
    ccs = [k for k in ("DE", "NL", "FR", "IT") if k in c_dict]
    xc = np.arange(len(ccs))
    cur_f = [c_dict[k]["full_pct"] for k in ccs]
    med_f = [c_dict[k].get("seasonal_5y_median_pct") or 0.0 for k in ccs]
    ax2.bar(xc - 0.18, cur_f, width=0.36, color="#0E7C7B", label="Latest Fill (%)")
    ax2.bar(xc + 0.18, med_f, width=0.36, color="#94A3B8", label="Causal 5Y Median (%)")
    for i, cc in enumerate(ccs):
        anom = c_dict[cc].get("anomaly_vs_5y_pct")
        lbl = f"{cur_f[i]:.1f}%\n({anom:+.1f}pp)" if anom is not None else f"{cur_f[i]:.1f}%"
        ax2.text(i - 0.18, cur_f[i] + 1.2, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0E7C7B")
    mult = eu_countries.get("salt_vs_depleted_speed_multiple")
    sub_note = f" (Salt Cavern {mult:.1f}x Faster)" if mult else ""
    ax2.set_xticks(xc)
    ax2.set_xticklabels(ccs, fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Underground Storage Full (%)", fontsize=9.5)
    ax2.set_title(f"EU Country Storage vs 5Y Band (GIE AGSI+){sub_note}", fontsize=9.8, fontweight="bold", color="#1B365D")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_fig22(
    crush_df: pd.DataFrame,
    comtrade_bi: dict[str, Any],
    chokepoints: dict[str, Any],
    carbon_analytics: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), dpi=180)
    fig.patch.set_facecolor("white")

    # (0,0) Daily CBOT Board Crush ($/bu)
    ax = axes[0, 0]
    cdf = crush_df.dropna(subset=["board_crush_usd_bu"]).sort_values("trade_date")
    ax.plot(pd.to_datetime(cdf["trade_date"]), cdf["board_crush_usd_bu"], color="#1B365D", lw=1.1, label="CBOT Board Crush ($/bu)")
    ax.axhline(float(cdf["board_crush_usd_bu"].mean()), color="#C04B2D", ls="--", lw=1.0, label=f"5Y Mean (${cdf['board_crush_usd_bu'].mean():.2f}/bu)")
    ax.set_title("Real Daily CBOT Soybean Board Crush (ZS / ZM / ZL)", fontsize=10.0, fontweight="bold", color="#1B365D")
    ax.set_ylabel("Gross Crush Margin ($/bushel)", fontsize=8.8)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.0)

    # (0,1) UN Comtrade China Soybean Imports: Brazil vs USA (MMT)
    ax = axes[0, 1]
    cn_soy = comtrade_bi.get("china_soybean_imports_hs1201") or {}
    yrs = sorted(cn_soy.keys())
    if yrs:
        xv = np.arange(len(yrs))
        br_v = [(cn_soy[y].get("Brazil") or {}).get("weight_mmt", 0.0) for y in yrs]
        us_v = [(cn_soy[y].get("USA") or {}).get("weight_mmt", 0.0) for y in yrs]
        ax.bar(xv - 0.18, br_v, width=0.35, color="#0E7C7B", label="Brazil -> China (MMT)")
        ax.bar(xv + 0.18, us_v, width=0.35, color="#1B365D", label="USA -> China (MMT)")
        ax.set_xticks(xv)
        ax.set_xticklabels(yrs, fontsize=8.8)
        ax.legend(frameon=False, fontsize=8.0)
    ax.set_title("UN Comtrade Bilateral Soybeans (HS 1201): Brazil vs US", fontsize=10.0, fontweight="bold", color="#1B365D")
    ax.set_ylabel("Physical Volume (Million Metric Tons)", fontsize=8.8)
    ax.grid(axis="y", alpha=0.25)

    # (1,0) BarentsWatch 7D Historic North Sea Chokepoint Transits (NLOD)
    ax = axes[1, 0]
    ranking = chokepoints.get("chokepoint_ranking") or []
    if ranking:
        names = [r["chokepoint"].replace("_", " ") for r in ranking][::-1]
        vals = [r["unique_vessels"] for r in ranking][::-1]
        ax.barh(names, vals, color="#0E7C7B", height=0.58)
        for i, v in enumerate(vals):
            ax.text(v + max(vals) * 0.02, i, f"{v:,}", va="center", fontsize=8.2, fontweight="bold")
    ax.set_title("BarentsWatch 7D North Sea Energy Chokepoints (NLOD)", fontsize=10.0, fontweight="bold", color="#1B365D")
    ax.set_xlabel("Unique Vessels Transiting Geofence (7 Days)", fontsize=8.8)
    ax.grid(axis="x", alpha=0.25)

    # (1,1) Commercial-Safe vs Academic Grid Carbon Intensity Parity
    ax = axes[1, 1]
    parity = carbon_analytics.get("commercial_vs_academic_parity_checks") or {}
    if parity:
        p_keys = list(parity.keys())
        xp = np.arange(len(p_keys))
        comm_v = [parity[k]["commercial_safe_gco2_kwh"] for k in p_keys]
        acad_v = [parity[k]["academic_em_gco2_kwh"] for k in p_keys]
        ax.bar(xp - 0.18, comm_v, width=0.35, color="#0E7C7B", label="Commercial-Safe (NESO / EIA-930)")
        ax.bar(xp + 0.18, acad_v, width=0.35, color="#C04B2D", label="Academic Benchmark (Elec. Maps)")
        ax.set_xticks(xp)
        ax.set_xticklabels([k.replace("_vs_", "\nvs ") for k in p_keys], fontsize=8.2)
        ax.legend(frameon=False, fontsize=7.8)
    ax.set_title("Grid Carbon Parity: Open Commercial Feeds vs Academic", fontsize=10.0, fontweight="bold", color="#1B365D")
    ax.set_ylabel("Carbon Intensity (gCO2 / kWh)", fontsize=8.8)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> int:
    load_dotenv_if_present()
    p = Paths()
    cache_dir = p.raw_public / "live_feeds"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Clear stale 5,000-row truncated ERCOT RT-15m cache if present so fixed pagination pulls full 180d!
    for stale in cache_dir.glob("gridstatus_erco_rt15_*.parquet"):
        try:
            df_chk = pd.read_parquet(stale)
            if len(df_chk) <= 5005:
                stale.unlink()
                print(f"[Gen 4.3] Removed truncated 5,000-row ERCOT RT cache: {stale.name}")
        except Exception:
            pass

    start_iso = "2026-06-25T00:00:00Z"
    end_iso = "2026-12-22T00:00:00Z"
    bess_spec = BESSSpec(power_mw=100.0, duration_hours=4.0, degradation_usd_mwh=10.0)

    print("[1/6] Running 3-ISO BESS RT+AS Co-Opt & ERCOT Renewable Forecast Error Regression (GridStatus.io)...")
    erco_da, _ = fetch_gridstatus_hub_lmp("ERCO", start_time=start_iso, end_time=end_iso, cache_dir=cache_dir)
    erco_rt, erco_as = fetch_gridstatus_ercot_rt_and_as(start_time=start_iso, end_time=end_iso, cache_dir=cache_dir)
    time.sleep(1.35)
    erco_wind, erco_solar = fetch_gridstatus_ercot_wind_solar_forecast(start_time=start_iso, end_time=end_iso, cache_dir=cache_dir)
    time.sleep(1.35)
    ciso_da, _ = fetch_gridstatus_hub_lmp("CISO", start_time=start_iso, end_time=end_iso, cache_dir=cache_dir)
    ciso_rt, ciso_as = fetch_gridstatus_caiso_rt_and_as(start_time=start_iso, end_time=end_iso, cache_dir=cache_dir)
    time.sleep(1.35)
    pjm_da, _ = fetch_gridstatus_hub_lmp("PJM", start_time=start_iso, end_time=end_iso, cache_dir=cache_dir)
    pjm_rt, pjm_as = fetch_gridstatus_pjm_rt_and_as(start_time=start_iso, end_time=end_iso, cache_dir=cache_dir)

    multi_iso_coopt = {
        "ERCO": optimize_bess_coopt_multi_iso("ERCO", erco_da, erco_rt, erco_as, bess_spec, rt_dt_hours=0.25),
        "CISO": optimize_bess_coopt_multi_iso("CISO", ciso_da, ciso_rt, ciso_as, bess_spec, rt_dt_hours=0.25),
        "PJM": optimize_bess_coopt_multi_iso("PJM", pjm_da, pjm_rt, pjm_as, bess_spec, rt_dt_hours=1.0),
    }
    ercot_ren_scarcity = analyze_ercot_renewable_forecast_error_scarcity(erco_da, erco_rt, erco_wind, erco_solar)

    print("[2/6] Running GIE AGSI+ Country (DE/NL/FR/IT), Salt vs Depleted Facility Split & Historical IIP...")
    country_frames = fetch_gie_country_storage_panel(countries=("DE", "NL", "FR", "IT"), start_date="2020-01-01", cache_dir=cache_dir)
    fac_split = fetch_gie_facility_type_snapshot(cache_dir=cache_dir)
    iip_hist = fetch_gie_iip_outages(status="all", size=300)
    eu_country_facility = analyze_eu_country_and_facility_storage(country_frames, fac_split, iip_hist)

    print("[3/6] Running CBOT Board Crush, USDA FAS ESR/PSD, USDA NASS Condition/Stocks, EIA Ethanol & UN Comtrade Bilateral...")
    crush_df = fetch_cbot_soybean_crush_futures(range_str="5y", cache_dir=cache_dir)
    fas_soy = fetch_usda_fas_esr_export_pace(commodity_code=801, market_year=2026, cache_dir=cache_dir)
    fas_corn = fetch_usda_fas_esr_export_pace(commodity_code=401, market_year=2026, cache_dir=cache_dir)
    fas_psd = {
        "Soybeans": fetch_usda_fas_psd_world_balances(commodity_code="2222000", market_year=2025, cache_dir=cache_dir),
        "Corn": fetch_usda_fas_psd_world_balances(commodity_code="0440000", market_year=2025, cache_dir=cache_dir),
        "Wheat": fetch_usda_fas_psd_world_balances(commodity_code="0410000", market_year=2025, cache_dir=cache_dir),
    }
    nass_extra = {
        "CORN": fetch_usda_nass_crop_condition_and_stocks(commodity="CORN", start_year=2019, cache_dir=cache_dir),
        "SOYBEANS": fetch_usda_nass_crop_condition_and_stocks(commodity="SOYBEANS", start_year=2019, cache_dir=cache_dir),
    }
    eth_df = fetch_eia_weekly_ethanol(limit=260, cache_dir=cache_dir)
    comtrade_bi = fetch_un_comtrade_bilateral_matrix(cache_dir=cache_dir)
    global_ags_v2 = analyze_cbot_board_crush_and_global_ags(
        crush_df,
        fas_esr_soy=fas_soy,
        fas_esr_corn=fas_corn,
        fas_psd_world=fas_psd,
        nass_cond_stocks=nass_extra,
        eia_ethanol_df=eth_df,
        comtrade_bilateral=comtrade_bi,
    )

    print("[4/6] Running BarentsWatch Live + 7D Historic Energy Chokepoint AIS (NLOD)...")
    live_vessels = fetch_barentswatch_ais_vessels()
    _, live_ais_summary = analyze_barentswatch_ais_snapshot(live_vessels)
    hist_cp = fetch_barentswatch_historic_chokepoints(days=7, cache_dir=cache_dir)
    maritime_chokepoints = summarize_chokepoint_historic_traffic(live_ais_summary, hist_cp)

    print("[5/6] Running NOAA 5-Hub HDD/CDD, FRED Macro, Academic EM + Commercial NESO/Fraunhofer/EIA Carbon & Alpha Vantage...")
    noaa_df, noaa_meta = fetch_noaa_cdo_hub_hdd_cdd(days=90, cache_dir=cache_dir)
    _, fred_meta = fetch_fred_macro_panel(start_date="2016-01-01", cache_dir=cache_dir)
    academic_em = fetch_electricity_maps_academic_panel(cache_dir=cache_dir)
    comm_eu_uk = fetch_commercial_safe_eu_uk_carbon()
    comm_us_eia = fetch_eia930_commercial_us_carbon()
    av_snap = fetch_alpha_vantage_spot_and_fx(cache_dir=cache_dir)
    macro_weather_carbon = analyze_macro_weather_and_grid_carbon(
        noaa_df, noaa_meta, fred_meta, academic_em, comm_eu_uk, comm_us_eia, av_snap
    )

    print("[6/6] Verifying ECMWF Copernicus CDS (ecmwf-datastores-client) & plotting Figs 21-22...")
    ecmwf_status = verify_ecmwf_connection_and_metadata()

    fig21_path = p.figures / "fig_21_multi_iso_coopt_and_eu_countries.png"
    fig22_path = p.figures / "fig_22_agri_bilateral_noaa_chokepoints_carbon.png"
    _plot_fig21(multi_iso_coopt, eu_country_facility, fig21_path)
    _plot_fig22(
        crush_df,
        comtrade_bi,
        maritime_chokepoints,
        macro_weather_carbon["grid_carbon_analytics"],
        fig22_path,
    )

    summary: dict[str, Any] = {
        "edition": "Gen 4.3 Full 14-API + 3 Commercial-Safe Grid Stack",
        "multi_iso_bess_coopt": multi_iso_coopt,
        "ercot_renewable_forecast_error_scarcity": ercot_ren_scarcity,
        "eu_gas_country_and_facility_storage": eu_country_facility,
        "global_ags_crush_and_bilateral_trade": global_ags_v2,
        "maritime_north_sea_chokepoints": maritime_chokepoints,
        "macro_weather_and_grid_carbon": macro_weather_carbon,
        "ecmwf_copernicus_era5": ecmwf_status,
        "figures": [str(fig21_path.name), str(fig22_path.name)],
    }
    out_json = p.reports / "gen4_3_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Gen 4.3] Complete! Summary -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
