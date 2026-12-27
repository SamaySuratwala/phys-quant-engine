"""Offline unit tests for Gen 4.3 full stack: ERA5, 3-ISO BESS Co-Opt, CBOT Crush, ENTSO-E A75/A69/A11 & LSEG curves."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from pull_institutional_curves import (  # noqa: E402
    backtest_institutional_curves_df,
    compute_curve_pca_and_samuelson,
    compute_roll_adjusted_excess_returns,
)
from run_europe_power_desk import _build_demo_entsoe_xmls, run_europe_power_desk_analysis  # noqa: E402

from physquant.data.era5_weather import (  # noqa: E402
    ERA5JobSpec,
    compute_era5_hdd_cdd_from_kelvin,
    compute_wind_power_capacity_factor,
)
from physquant.data.europe_energy import (  # noqa: E402
    parse_entsoe_cross_border_flows_xml,
    parse_entsoe_da_prices_xml,
    parse_entsoe_generation_xml,
    parse_entsoe_wind_solar_forecast_xml,
)
from physquant.models.agri_balances import analyze_cbot_board_crush_and_global_ags  # noqa: E402
from physquant.models.macro_weather_carbon import (  # noqa: E402
    analyze_grid_carbon_and_commercial_parity,
    compute_weighted_hub_degree_days,
)
from physquant.options.bess_arb import (  # noqa: E402
    BESSSpec,
    analyze_ercot_renewable_forecast_error_scarcity,
    optimize_bess_coopt_multi_iso,
)


def test_era5_wind_capacity_factor_and_hdd() -> None:
    u = np.array([0.0, 3.0, 7.5, 13.0, 26.0])
    v = np.zeros_like(u)
    res = compute_wind_power_capacity_factor(u, v)
    cf = res["capacity_factor_series"]
    assert cf[0] == 0.0
    assert 0.0 < cf[2] < 1.0
    assert cf[3] == 1.0
    assert cf[4] == 0.0
    assert res["dunkelflaute_share_pct"] >= 40.0

    # 273.15 K = 32 F -> HDD65 = 33.0, CDD65 = 0.0; 300.15 K = 80.6 F -> CDD65 = 15.6
    dd = compute_era5_hdd_cdd_from_kelvin(np.array([273.15, 300.15]))
    assert abs(float(dd["hdd65"].iloc[0]) - 33.0) < 0.1
    assert abs(float(dd["cdd65"].iloc[1]) - 15.6) < 0.1

    spec = ERA5JobSpec(hub="North_Sea_Germany", year=2025)
    req = spec.to_request_dict()
    assert req["year"] == ["2025"]
    assert len(req["area"]) == 4


def test_multi_iso_bess_coopt_and_ercot_scarcity_offline() -> None:
    ts_h = pd.date_range("2026-07-01", periods=168, freq="h", tz="UTC")
    hod = ts_h.hour.to_numpy()
    p_da = 25.0 + 55.0 * np.exp(-0.5 * ((hod - 18.0) / 2.2) ** 2) - 12.0 * np.exp(-0.5 * ((hod - 12.0) / 2.0) ** 2)
    da_df = pd.DataFrame({"timestamp": ts_h, "lmp_usd_mwh": p_da})

    ts_15 = pd.date_range("2026-07-01", periods=168 * 4, freq="15min", tz="UTC")
    p_rt = np.repeat(p_da, 4) + np.tile([-4.0, 2.0, 6.0, -3.0], 168)
    rt_15 = pd.DataFrame({"timestamp": ts_15, "lmp_usd_mwh": p_rt})

    # CAISO
    ciso_as = pd.DataFrame(
        {
            "timestamp": ts_h,
            "regulation_up": np.full(168, 6.5),
            "regulation_down": np.full(168, 4.0),
            "spinning_reserves": np.full(168, 3.0),
            "non_spinning_reserves": np.full(168, 1.5),
        }
    )
    res_ciso = optimize_bess_coopt_multi_iso("CISO", da_df, rt_15, ciso_as, BESSSpec(), rt_dt_hours=0.25)
    assert res_ciso["coopt_da_plus_as_usd_per_kw_yr"] > res_ciso["da_only_usd_per_kw_yr"]
    assert res_ciso["rt_total_intervals"] == 168 * 4

    # PJM
    pjm_as = pd.DataFrame(
        {
            "timestamp": ts_h,
            "regulation": np.full(168, 14.0),
            "synchronized_reserve": np.full(168, 4.5),
            "primary_reserve": np.full(168, 2.5),
        }
    )
    res_pjm = optimize_bess_coopt_multi_iso("PJM", da_df, da_df, pjm_as, BESSSpec(), rt_dt_hours=1.0)
    assert res_pjm["coopt_da_plus_as_usd_per_kw_yr"] > res_pjm["da_only_usd_per_kw_yr"]

    # Wind/Solar Forecast Error Scarcity Regression
    rng = np.random.default_rng(7)
    w_err = rng.normal(0.0, 1800.0, 168)
    s_err = rng.normal(0.0, 900.0, 168)
    wind_df = pd.DataFrame({"timestamp": ts_h, "wind_actual_mw": 10000.0 + w_err, "wind_forecast_mw": 10000.0})
    solar_df = pd.DataFrame({"timestamp": ts_h, "solar_actual_mw": 5000.0 + s_err, "solar_forecast_mw": 5000.0})
    rt_shock = pd.DataFrame({"timestamp": ts_15, "lmp_usd_mwh": np.repeat(p_da - 0.012 * w_err, 4)})
    sc = analyze_ercot_renewable_forecast_error_scarcity(da_df, rt_shock, wind_df, solar_df)
    assert sc["n_hours"] == 168
    assert sc["hac_rt_da_regression"]["coefficients"]["wind_err_gw"]["beta_usd_mwh_per_gw"] < 0.0


def test_cbot_board_crush_and_macro_carbon_parity() -> None:
    # Textbook CBOT Board Crush check: ZS=1276 c/bu, ZM=346.2 $/ston, ZL=58.6 c/lb -> +$1.302/bu
    df = pd.DataFrame(
        {
            "trade_date": pd.date_range("2026-01-01", periods=5, freq="B"),
            "soy_usd_bu": [12.76] * 5,
            "zm_usd_ston": [346.2] * 5,
            "zl_cents_lb": [58.6] * 5,
            "board_crush_usd_bu": [0.022 * 346.2 + 0.11 * 58.6 - 12.76] * 5,
            "board_crush_usd_mt": [(0.022 * 346.2 + 0.11 * 58.6 - 12.76) * 36.7437] * 5,
            "oil_share_pct": [100.0 * (0.11 * 58.6) / (0.022 * 346.2 + 0.11 * 58.6)] * 5,
        }
    )
    ag = analyze_cbot_board_crush_and_global_ags(df)
    assert abs(ag["cbot_soybean_board_crush"]["latest_crush_usd_bu"] - 1.302) < 0.01

    noaa_df = pd.DataFrame(
        {
            "obs_date": [pd.Timestamp("2026-12-20")] * 2,
            "hub": ["Chicago_ORD", "Houston_IAH"],
            "hdd65": [40.0, 10.0],
            "cdd65": [0.0, 5.0],
        }
    )
    dd = compute_weighted_hub_degree_days(noaa_df)
    assert dd["gas_weighted_hdd65_total"] > 30.0

    par = analyze_grid_carbon_and_commercial_parity(
        {"zones": {"GB": {"latest_gco2_kwh": 70.0, "mean_24h_gco2_kwh": 80.0, "diurnal_spread_gco2_kwh": 60.0}}},
        {"uk_neso": {"actual_gco2_kwh": 65.0}, "fraunhofer_eu_ren_share": {"DE": {"latest_ren_share_pct": 58.0}}},
        {"zones": {}},
    )
    assert par["commercial_vs_academic_parity_checks"]["GB_vs_UK_NESO"]["delta_gco2_kwh"] == -5.0


def test_entsoe_xml_parsers_and_europe_power_desk_offline() -> None:
    xmls = _build_demo_entsoe_xmls(n_days=7)
    da = {
        "DE_LU": parse_entsoe_da_prices_xml(xmls["DE_LU_A44"], "DE_LU"),
        "FR": parse_entsoe_da_prices_xml(xmls["FR_A44"], "FR"),
        "NL": parse_entsoe_da_prices_xml(xmls["NL_A44"], "NL"),
    }
    gen = parse_entsoe_generation_xml(xmls["DE_LU_A75"], "DE_LU")
    fcst = parse_entsoe_wind_solar_forecast_xml(xmls["DE_LU_A69"], "DE_LU")
    flow = parse_entsoe_cross_border_flows_xml(xmls["FR_DE_A11"], "FR", "DE_LU")
    assert len(da["DE_LU"]) == 168
    assert "wind_solar_mw" in gen.columns
    assert "total_ren_fcst_mw" in fcst.columns
    assert len(flow) == 168

    res = run_europe_power_desk_analysis(da, gen, fcst, flow, mode_tag="offline_xml_verification")
    assert res["eu_bess_4h_by_zone"]["DE_LU"]["bess_4h_eur_per_kw_yr"] > 0.0
    assert res["germany_dunkelflaute_regime"]["dunkelflaute_premium_eur_mwh"] > 20.0


def test_institutional_curve_backtest_pca_samuelson_and_widowmaker() -> None:
    rng = np.random.default_rng(123)
    dates = pd.date_range("2025-01-02", periods=120, freq="B")
    rows = []
    # Construct 12-tenor NG curve with Samuelson vol decay & winter H/J spread
    base_path = 3.5 * np.exp(np.cumsum(rng.normal(0.0002, 0.025, len(dates))))
    for t, d in enumerate(dates):
        for k in range(1, 13):
            decay = np.exp(-0.08 * (k - 1))
            winter_bump = 0.65 if (d.month in (1, 2) and k == 2) else 0.0
            px = max(1.0, base_path[t] * (1.0 - 0.005 * (k - 1)) + winter_bump + rng.normal(0.0, 0.03 * decay))
            rows.append({"trade_date": d.date(), "commodity": "NG", "tenor_rank": k, "settle": px})
    df = pd.DataFrame(rows)
    piv = df.pivot_table(index="trade_date", columns="tenor_rank", values="settle")
    exc = compute_roll_adjusted_excess_returns(piv)
    assert len(exc) == len(dates)

    pca = compute_curve_pca_and_samuelson(piv)
    assert pca["pca_explained_variance_pct"]["Top3_Cumulative"] > 90.0
    assert pca["samuelson_back_to_front_vol_ratio"] <= 1.05

    bt = backtest_institutional_curves_df(df)
    assert "NG" in bt["commodities"]
    assert bt["commodities"]["NG"]["widowmaker_hj_spread"]["mean_hj_spread"] > 0.2
