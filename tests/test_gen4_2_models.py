"""Offline deterministic unit tests for Gen 4.2 models: EU Gas Convexity, BESS RT+AS Co-Opt, Ags & Maritime AIS."""

from __future__ import annotations

import numpy as np
import pandas as pd

from physquant.models.agri_balances import (
    analyze_agri_crush_and_yield_elasticity,
    compute_causal_yield_surprises,
)
from physquant.models.eu_gas_regime import (
    analyze_eu_gas_storage_convexity,
    compute_causal_seasonal_storage_band,
)
from physquant.models.maritime_ais import (
    analyze_barentswatch_ais_snapshot,
    classify_imo_vessel_class,
)
from physquant.options.bess_arb import BESSSpec, optimize_bess_coopt_da_rt_as


def test_eu_gas_causal_band_and_convexity_regression() -> None:
    # Build 7 years of synthetic daily EU storage (year 6 has a sharp deficit shock)
    dates = pd.date_range("2018-01-01", "2024-12-31", freq="D")
    doy = dates.day_of_year.to_numpy(dtype=float)
    base_full = 65.0 - 25.0 * np.cos(2.0 * np.pi * (doy - 90.0) / 365.0)
    deficit_shock = np.where(dates.year == 2023, -18.0, 0.0)
    agsi = pd.DataFrame(
        {
            "gas_day": dates,
            "full_pct": np.clip(base_full + deficit_shock, 10.0, 99.0),
            "gas_in_storage_twh": 10.0 * np.clip(base_full + deficit_shock, 10.0, 99.0),
            "net_flow_gwh_d": np.zeros(len(dates)),
        }
    )
    banded = compute_causal_seasonal_storage_band(agsi)
    # Year 2018 must have NaN seasonal median (strictly causal: zero lookahead!)
    assert banded[banded["year"] == 2018]["seasonal_median_pct"].isna().all()
    assert banded[banded["year"] == 2023]["storage_deficit_pct"].mean() > 10.0

    months = pd.date_range("2018-01-01", "2024-12-01", freq="MS")
    wb = pd.DataFrame(
        {
            "month_date": months,
            "natgas_us_mmbtu": np.full(len(months), 3.0),
            "natgas_eu_mmbtu": np.where(months.year == 2023, 35.0, 8.0),
        }
    )
    _, summ = analyze_eu_gas_storage_convexity(agsi, wb)
    assert summ["regime_comparison"]["mean_ttf_hh_deficit_regime_usd_mmbtu"] > summ["regime_comparison"]["mean_ttf_hh_normal_regime_usd_mmbtu"]
    assert summ["hac_convexity_regression"]["r2"] > 0.5


def test_bess_coopt_da_rt_as_dominates_da_only() -> None:
    ts = pd.date_range("2026-07-01", periods=72, freq="h", tz="UTC")
    h = np.arange(72, dtype=float)
    da_px = 35.0 - 20.0 * np.sin(2.0 * np.pi * (h - 7.0) / 24.0) + 40.0 * np.exp(-0.5 * ((h % 24 - 18.0) / 1.5) ** 2)
    da_df = pd.DataFrame({"timestamp": ts, "lmp_usd_mwh": da_px})

    ts15 = pd.date_range("2026-07-01", periods=72 * 4, freq="15min", tz="UTC")
    rt_px = np.repeat(da_px, 4) + 12.0 * np.sin(np.arange(72 * 4))
    rt_df = pd.DataFrame({"timestamp": ts15, "lmp_usd_mwh": rt_px})

    as_df = pd.DataFrame(
        {
            "timestamp": ts,
            "regulation_up": np.full(72, 12.0),
            "regulation_down": np.full(72, 8.0),
            "responsive_reserves": np.full(72, 6.0),
            "ercot_contingency_reserve_service": np.full(72, 10.0),
            "non_spinning_reserves": np.full(72, 2.0),
        }
    )
    res = optimize_bess_coopt_da_rt_as(da_df, rt_df, as_df, BESSSpec(power_mw=100.0, duration_hours=4.0))
    # Adding non-negative ancillary revenue streams must strictly dominate DA-only energy arbitrage
    assert res["coopt_da_plus_as_usd_per_kw_yr"] > res["da_only_usd_per_kw_yr"]
    assert res["as_uplift_multiple_vs_da"] > 1.0
    assert res["ancillary_share_of_gross_pct"] > 0.0
    assert res["dart_spread_stats"]["n_hours"] == 72


def test_agri_causal_yield_surprise_and_elasticity() -> None:
    yrs = np.arange(2000, 2025)
    # Linear yield trend + sharp drought dip in 2012 & bumper crop in 2016
    yld = 140.0 + 1.8 * (yrs - 2000)
    yld[12] -= 28.0
    yld[16] += 14.0
    corn_y = pd.DataFrame({"year": yrs, "commodity": "CORN", "yield_bu_acre": yld})
    sur = compute_causal_yield_surprises(corn_y)
    assert sur.loc[sur["year"] == 2012, "yield_surprise_pct"].iloc[0] < -10.0

    # Synthetic May->Nov returns moving opposite to yield surprise (drought = price rally!)
    rows = []
    for i, yr in enumerate(yrs):
        shock = -0.015 * (yld[i] - (140.0 + 1.8 * (yr - 2000)))
        rows.append({"month_date": pd.Timestamp(f"{yr}-05-01"), "maize_mt": 200.0, "soybeans_mt": 400.0, "soybean_meal_mt": 360.0, "soybean_oil_mt": 950.0})
        rows.append({"month_date": pd.Timestamp(f"{yr}-11-01"), "maize_mt": 200.0 * np.exp(shock), "soybeans_mt": 400.0, "soybean_meal_mt": 360.0, "soybean_oil_mt": 950.0})
    wb = pd.DataFrame(rows)
    _, summ = analyze_agri_crush_and_yield_elasticity(wb, corn_y, corn_y)
    assert summ["corn_yield_elasticity"]["elasticity_pct_ret_per_1pct_yield"] < 0.0
    assert summ["soybean_crush_margin"]["mean_usd_mt"] > 0.0


def test_maritime_ais_strict_imo_filtering() -> None:
    assert classify_imo_vessel_class(80) == "Tanker_Oil_Product"
    assert classify_imo_vessel_class(84) == "Tanker_Hazmat_LNG_Chem"
    assert classify_imo_vessel_class(70) == "DryBulk_Cargo"
    assert classify_imo_vessel_class(30) == "Other"

    vessels = [
        {"mmsi": 1, "name": "CRUDE_A", "shipType": 80, "latitude": 60.5, "longitude": 4.2, "speedOverGround": 12.1, "navigationalStatus": 0, "stream": "satellite"},
        {"mmsi": 2, "name": "LNG_B", "shipType": 84, "latitude": 70.6, "longitude": 23.6, "speedOverGround": 0.1, "navigationalStatus": 1, "stream": "terrestrial"},
        {"mmsi": 3, "name": "BULK_C", "shipType": 70, "latitude": 64.0, "longitude": 8.0, "speedOverGround": 9.5, "navigationalStatus": 0, "stream": "satellite"},
        {"mmsi": 4, "name": "FISHING_NOISE", "shipType": 30, "latitude": 61.0, "longitude": 4.5, "speedOverGround": 4.0, "navigationalStatus": 0, "stream": "terrestrial"},
    ]
    df, summ = analyze_barentswatch_ais_snapshot(vessels)
    assert len(df) == 3  # Fishing vessel excluded!
    assert summ["tankers"]["total"] == 2
    assert summ["tankers"]["anchored_congestion_ratio_pct"] == 50.0
    assert summ["dry_bulk_cargo"]["total"] == 1
