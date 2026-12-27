"""Macro, Trading-Hub Weather (NOAA CDO), Academic Grid Carbon & Commercial Replacement Model (Gen 4.3).

Unifies the outer macro, weather, and grid-decarbonization layer across 5 primary feeds:
  1. NOAA NCEI CDO 5-hub GHCND station temperatures -> Gas-weighted HDD & Power-weighted CDD indices.
  2. FRED macro regime panel -> Broad USD (DTWEXBGS), 10Y Breakeven (T10YIE), 2s10s curve, HY Credit OAS.
  3. Academic Electricity Maps 24h carbon panel (STRICTLY phys-quant-engine academic research ONLY;
     never commercialized or redistributed) -> dynamic diurnal marginal abatement calibration (tCO2/MWh)
     for 4h BESS charging/discharging and CCGT clean spark valuation.
  4. Commercial-Safe Open-License Carbon & Renewable Stack (UK NESO CC BY 4.0, Fraunhofer ISE
     Energy-Charts CC BY 4.0 public generation/renewable share, US EIA-930 Federal Public Domain) ->
     direct empirical validation proving zero reliance on academic-restricted feeds for commercial dashboards.
  5. Alpha Vantage spot & EUR/USD FX backup verification.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

GAS_HDD_HUB_WEIGHTS: dict[str, float] = {
    "Chicago_ORD": 0.35,
    "NYC_JFK": 0.30,
    "Atlanta_ATL": 0.15,
    "Dallas_DFW": 0.10,
    "Houston_IAH": 0.10,
}

POWER_CDD_HUB_WEIGHTS: dict[str, float] = {
    "Houston_IAH": 0.35,
    "Dallas_DFW": 0.30,
    "Atlanta_ATL": 0.15,
    "NYC_JFK": 0.10,
    "Chicago_ORD": 0.10,
}


def compute_weighted_hub_degree_days(noaa_df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate 5 US NOAA station HDD/CDD series into gas-weighted HDD and power-weighted CDD indices."""
    if noaa_df is None or noaa_df.empty:
        return {"n_days": 0}
    piv_hdd = noaa_df.pivot_table(index="obs_date", columns="hub", values="hdd65", aggfunc="mean").sort_index()
    piv_cdd = noaa_df.pivot_table(index="obs_date", columns="hub", values="cdd65", aggfunc="mean").sort_index()

    gas_w = {k: v for k, v in GAS_HDD_HUB_WEIGHTS.items() if k in piv_hdd.columns}
    pwr_w = {k: v for k, v in POWER_CDD_HUB_WEIGHTS.items() if k in piv_cdd.columns}
    if not gas_w or not pwr_w:
        return {"n_days": int(len(piv_hdd))}

    w_gas_sum = sum(gas_w.values())
    w_pwr_sum = sum(pwr_w.values())
    gas_hdd = sum(piv_hdd[h].fillna(0.0) * (w / w_gas_sum) for h, w in gas_w.items())
    pwr_cdd = sum(piv_cdd[h].fillna(0.0) * (w / w_pwr_sum) for h, w in pwr_w.items())

    return {
        "n_days": int(len(piv_hdd)),
        "window_start": str(pd.to_datetime(piv_hdd.index[0]).date()),
        "window_end": str(pd.to_datetime(piv_hdd.index[-1]).date()),
        "gas_weighted_hdd65_total": round(float(gas_hdd.sum()), 1),
        "gas_weighted_hdd65_mean_daily": round(float(gas_hdd.mean()), 2),
        "gas_weighted_hdd65_latest": round(float(gas_hdd.iloc[-1]), 2),
        "power_weighted_cdd65_total": round(float(pwr_cdd.sum()), 1),
        "power_weighted_cdd65_mean_daily": round(float(pwr_cdd.mean()), 2),
        "power_weighted_cdd65_latest": round(float(pwr_cdd.iloc[-1]), 2),
        "hub_weights_gas_hdd": GAS_HDD_HUB_WEIGHTS,
        "hub_weights_power_cdd": POWER_CDD_HUB_WEIGHTS,
    }


def classify_fred_macro_regime(fred_meta: dict[str, Any]) -> dict[str, Any]:
    """Translate latest FRED USD, inflation breakeven, 2s10s, and HY OAS into commodity macro regime tags."""
    s = fred_meta.get("series") or {}
    usd = (s.get("usd_broad_index") or {}).get("latest")
    usd_mean = (s.get("usd_broad_index") or {}).get("mean")
    be10 = (s.get("breakeven_10y_pct") or {}).get("latest")
    c2s10 = (s.get("yield_curve_2s10s_pct") or {}).get("latest")
    hy = (s.get("hy_credit_oas_pct") or {}).get("latest")

    return {
        "n_rows": fred_meta.get("n_rows", 0),
        "usd_regime": "Strong_USD_Headwind" if (usd is not None and usd_mean is not None and usd > usd_mean) else "Neutral_Soft_USD",
        "inflation_regime": "Elevated_Breakeven_Gt_2.3pct" if (be10 is not None and be10 >= 2.30) else "Anchored_Breakeven",
        "curve_regime": "Inverted_2s10s" if (c2s10 is not None and c2s10 < 0.0) else "Positive_Slope_2s10s",
        "credit_regime": "Stress_HY_Gt_500bps" if (hy is not None and hy >= 5.0) else "Benign_Credit_Spread",
        "latest_values": {
            "usd_broad_index": usd,
            "breakeven_10y_pct": be10,
            "yield_curve_2s10s_pct": c2s10,
            "hy_credit_oas_pct": hy,
        },
        "attribution": fred_meta.get("attribution", "Federal Reserve Bank of St. Louis (FRED API)"),
    }


def analyze_grid_carbon_and_commercial_parity(
    academic_em_panel: dict[str, Any],
    commercial_eu_uk: dict[str, Any],
    commercial_us_eia930: dict[str, Any],
    *,
    eua_price_usd_tco2: float = 72.0,
) -> dict[str, Any]:
    """Calibrate BESS/CCGT carbon abatement (Academic EM) & validate commercial-safe parity (NESO/Fraunhofer/EIA)."""
    em_zones = academic_em_panel.get("zones") or {}
    bess_abatement: dict[str, Any] = {}
    for z, stats in em_zones.items():
        spread_g = float(stats.get("diurnal_spread_gco2_kwh") or 0.0)
        mean_g = float(stats.get("mean_24h_gco2_kwh") or 0.0)
        # 100 MW / 400 MWh BESS cycling 1 FCE/day at 86% RTE abates ~(spread_tco2_mwh) per MWh shifted
        spread_t_mwh = spread_g / 1000.0
        annual_abated_tco2 = spread_t_mwh * 400.0 * 365.0 * 0.65
        implied_carbon_value_kw_yr = (annual_abated_tco2 * eua_price_usd_tco2) / 100_000.0
        ccgt_advantage_t_mwh = (mean_g / 1000.0) - 0.37  # >0 means grid avg dirtier than 55% CCGT
        bess_abatement[z] = {
            "mean_24h_gco2_kwh": stats.get("mean_24h_gco2_kwh"),
            "diurnal_spread_gco2_kwh": stats.get("diurnal_spread_gco2_kwh"),
            "est_bess_4h_annual_abated_tco2": round(annual_abated_tco2, 0),
            "implied_eua_carbon_value_usd_kw_yr": round(implied_carbon_value_kw_yr, 2),
            "grid_minus_ccgt_tco2_mwh": round(ccgt_advantage_t_mwh, 3),
        }

    # Direct parity check: Academic Electricity Maps vs Commercial-Safe Open Feeds (UK NESO + US EIA-930)
    parity_checks: dict[str, Any] = {}
    uk_comm = (commercial_eu_uk.get("uk_neso") or {}).get("actual_gco2_kwh") or (
        commercial_eu_uk.get("uk_neso") or {}
    ).get("forecast_gco2_kwh")
    if uk_comm is not None and "GB" in em_zones:
        em_gb = float(em_zones["GB"]["latest_gco2_kwh"])
        parity_checks["GB_vs_UK_NESO"] = {
            "commercial_safe_gco2_kwh": round(float(uk_comm), 1),
            "academic_em_gco2_kwh": round(em_gb, 1),
            "delta_gco2_kwh": round(float(uk_comm) - em_gb, 1),
            "commercial_source": "UK NESO Carbon Intensity API (CC BY 4.0)",
        }

    us_map = [("ERCO", "US-TEX-ERCO"), ("CISO", "US-CAL-CISO"), ("PJM", "US-MIDA-PJM")]
    eia_zones = commercial_us_eia930.get("zones") or {}
    for iso, em_z in us_map:
        if iso in eia_zones and em_z in em_zones:
            c_val = float(eia_zones[iso]["carbon_intensity_gco2_kwh"])
            a_val = float(em_zones[em_z]["latest_gco2_kwh"])
            parity_checks[f"{iso}_vs_EIA930"] = {
                "commercial_safe_gco2_kwh": round(c_val, 1),
                "academic_em_gco2_kwh": round(a_val, 1),
                "delta_gco2_kwh": round(c_val - a_val, 1),
                "commercial_source": "US EIA-930 Hourly Fuel Mix + EPA/IPCC Factors (Public Domain)",
            }

    return {
        "academic_electricity_maps_calibration": {
            "license": academic_em_panel.get("license"),
            "attribution": academic_em_panel.get("attribution"),
            "bess_and_ccgt_carbon_metrics": bess_abatement,
        },
        "commercial_safe_global_grid_telemetry": {
            "uk_neso": commercial_eu_uk.get("uk_neso") or {},
            "fraunhofer_eu_ren_share": commercial_eu_uk.get("fraunhofer_eu_ren_share") or {},
            "us_eia930_carbon": commercial_us_eia930.get("zones") or {},
            "licenses": [
                "UK NESO Carbon Intensity API (CC BY 4.0)",
                "Fraunhofer ISE Energy-Charts Public Generation/Ren Share (CC BY 4.0)",
                "US EIA-930 Hourly Electric Grid Monitor (Federal Public Domain)",
            ],
        },
        "commercial_vs_academic_parity_checks": parity_checks,
    }


def analyze_macro_weather_and_grid_carbon(
    noaa_df: pd.DataFrame,
    noaa_meta: dict[str, Any],
    fred_meta: dict[str, Any],
    academic_em_panel: dict[str, Any],
    commercial_eu_uk: dict[str, Any],
    commercial_us_eia930: dict[str, Any],
    alpha_vantage_snap: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build unified Gen 4.3 Macro, Weather, Carbon & Backup Feed summary."""
    return {
        "noaa_cdo_5hub_weather": {
            "hub_summaries": noaa_meta.get("hubs") or {},
            "weighted_degree_days": compute_weighted_hub_degree_days(noaa_df),
            "attribution": noaa_meta.get("attribution"),
        },
        "fred_macro_regime": classify_fred_macro_regime(fred_meta),
        "grid_carbon_analytics": analyze_grid_carbon_and_commercial_parity(
            academic_em_panel, commercial_eu_uk, commercial_us_eia930
        ),
        "alpha_vantage_spot_fx_backup": alpha_vantage_snap or {},
    }
