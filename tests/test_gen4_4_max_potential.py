"""Offline unit tests for Gen 4.4: ERA5 NetCDF I/O, Causal BESS capture, Net-Load/HB_WEST, ENTSO-E A65/A80/A85 & LSEG LSMC."""

from __future__ import annotations

import py_compile
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import netcdf_file

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from pull_institutional_curves import (  # noqa: E402
    LSEG_PHYSICAL_BASIS_UNIVERSE,
    backtest_institutional_curves_df,
)

from physquant.data.era5_weather import read_era5_netcdf_to_hub_df  # noqa: E402
from physquant.data.europe_energy import (  # noqa: E402
    parse_entsoe_imbalance_prices_xml,
    parse_entsoe_load_xml,
    parse_entsoe_outages_xml,
)
from physquant.options.bess_arb import (  # noqa: E402
    BESSSpec,
    analyze_ercot_net_load_forecast_error_scarcity,
    optimize_bess_causal_forecast_dispatch,
)


def test_era5_netcdf_roundtrip_reader() -> None:
    with tempfile.TemporaryDirectory() as td:
        nc_path = Path(td) / "era5_test.nc"
        with netcdf_file(str(nc_path), "w") as nc:
            nc.createDimension("time", 24)
            nc.createDimension("lat", 2)
            nc.createDimension("lon", 2)
            t = nc.createVariable("time", "d", ("time",))
            t[:] = np.arange(24, dtype=float) + 1_095_744.0
            u = nc.createVariable("u100", "d", ("time", "lat", "lon"))
            u[:] = 8.0
            v = nc.createVariable("v100", "d", ("time", "lat", "lon"))
            v[:] = 6.0
            t2m = nc.createVariable("t2m", "d", ("time", "lat", "lon"))
            t2m[:] = 278.15  # 5 C = 41 F -> HDD65 = 24
            ssrd = nc.createVariable("ssrd", "d", ("time", "lat", "lon"))
            ssrd[:] = 3600.0 * 250.0  # 250 W/m2
        df, summ = read_era5_netcdf_to_hub_df(nc_path)
        assert len(df) == 24
        assert abs(summ["mean_wind_100m_ms"] - 10.0) < 0.05
        assert abs(summ["mean_hdd65"] - 24.0) < 0.1
        assert abs(summ["mean_solar_wm2"] - 250.0) < 0.1


def test_causal_bess_capture_and_net_load_west_basis() -> None:
    rng = np.random.default_rng(11)
    n_days = 20
    hrs = np.arange(n_days * 24)
    hod = hrs % 24
    prices = 30.0 + 45.0 * np.exp(-0.5 * ((hod - 18.0) / 2.0) ** 2) - 10.0 * np.exp(-0.5 * ((hod - 12.0) / 2.0) ** 2) + rng.normal(0, 4.0, len(hrs))
    res = optimize_bess_causal_forecast_dispatch(prices, BESSSpec(), lookback_days=7)
    assert res["n_eval_days"] == 13
    assert 40.0 <= res["causal_capture_ratio_pct"] <= 100.5

    ts = pd.date_range("2026-07-01", periods=120, freq="h", tz="UTC")
    da = pd.DataFrame({"timestamp": ts, "lmp_usd_mwh": prices[:120]})
    west = pd.DataFrame({"timestamp": ts, "lmp_usd_mwh": prices[:120] - 12.0})
    load_err = rng.normal(0.0, 1500.0, 120)
    rt = pd.DataFrame({"timestamp": ts, "lmp_usd_mwh": prices[:120] + 0.01 * load_err})
    la = pd.DataFrame({"timestamp": ts, "load_actual_mw": 50000.0 + load_err})
    lf = pd.DataFrame({"timestamp": ts, "load_forecast_mw": np.full(120, 50000.0)})
    wd = pd.DataFrame({"timestamp": ts, "wind_actual_mw": np.full(120, 10000.0), "wind_forecast_mw": np.full(120, 10000.0)})
    sd = pd.DataFrame({"timestamp": ts, "solar_actual_mw": np.full(120, 4000.0), "solar_forecast_mw": np.full(120, 4000.0)})
    nl = analyze_ercot_net_load_forecast_error_scarcity(da, rt, la, lf, wd, sd, west_da_df=west)
    assert nl["n_hours"] == 120
    assert abs(nl["houston_minus_west_congestion_basis"]["mean_basis_usd_mwh"] - 12.0) < 0.01


def test_entsoe_a65_a80_a85_and_lseg_basis_lsmc_and_dashboard() -> None:
    load_xml = (
        '<GL_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0">'
        "<TimeSeries><Period><timeInterval><start>2026-11-01T00:00Z</start></timeInterval>"
        "<resolution>PT60M</resolution><Point><position>1</position><quantity>52000</quantity></Point>"
        "</Period></TimeSeries></GL_MarketDocument>"
    )
    outage_xml = (
        '<Unavailability_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:outagedocument:3:0">'
        "<TimeSeries><businessType>A54</businessType>"
        "<production_RegisteredResource.name>Flamanville 1</production_RegisteredResource.name>"
        "<production_RegisteredResource.pSRType.psrType>B14</production_RegisteredResource.pSRType.psrType>"
        "<production_RegisteredResource.pSRType.powerSystemResources.nominalP>1330</production_RegisteredResource.pSRType.powerSystemResources.nominalP>"
        "<Available_Period><timeInterval><start>2026-11-01T00:00Z</start><end>2026-11-02T00:00Z</end></timeInterval>"
        "<Point><position>1</position><quantity>0</quantity></Point></Available_Period>"
        "</TimeSeries></Unavailability_MarketDocument>"
    )
    imb_xml = (
        '<Balancing_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:balancingdocument:3:0">'
        "<TimeSeries><Period><timeInterval><start>2026-11-01T00:00Z</start></timeInterval>"
        "<resolution>PT60M</resolution><Point><position>1</position><imbalance_Price.amount>145.5</imbalance_Price.amount></Point>"
        "</Period></TimeSeries></Balancing_MarketDocument>"
    )
    assert len(parse_entsoe_load_xml(load_xml, "DE_LU")) == 1
    out_df = parse_entsoe_outages_xml(outage_xml, "FR")
    assert out_df["psr_type"].iloc[0] == "nuclear"
    assert out_df["unavailable_mw"].iloc[0] == 1330.0
    assert parse_entsoe_imbalance_prices_xml(imb_xml, "DE_LU")["imbalance_eur_mwh"].iloc[0] == 145.5

    assert "WCS_WTI_DIFF" in LSEG_PHYSICAL_BASIS_UNIVERSE
    assert "LME_CU_3M" in LSEG_PHYSICAL_BASIS_UNIVERSE

    # Verify direct LSMC real-curve feed inside backtest_institutional_curves_df
    dates = pd.date_range("2025-01-02", periods=60, freq="B")
    rows = []
    for d in dates:
        for k in range(1, 13):
            rows.append({"trade_date": d.date(), "commodity": "NG", "tenor_rank": k, "settle": 3.2 + 0.6 * np.cos(2 * np.pi * k / 12.0)})
    bt = backtest_institutional_curves_df(pd.DataFrame(rows))
    assert bt["commodities"]["NG"]["lsmc_real_forward_curve_storage"]["salt_cavern_total_oos_usd"] > 0.0

    # Verify 11-tab Streamlit dashboard compiles cleanly
    py_compile.compile(str(REPO_ROOT / "app" / "desk_dashboard.py"), doraise=True)
