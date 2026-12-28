"""Deterministic offline unit tests for Gen 5.0 Global Primary API & Frontier Models."""

from __future__ import annotations

import os
from unittest.mock import patch

import numpy as np

from physquant.data.gen5_global_apis import (
    decode_openwaters_sse_events,
    fetch_pjm_direct_ready,
    parse_nasa_firms_csv,
    solve_bess_carbon_health_pareto,
)


def test_watttime_3obj_pareto_monotonicity() -> None:
    """Raising shadow carbon price must monotonically raise/hold net CO2 abated and weakly reduce pure market P&L."""
    rng = np.random.default_rng(42)
    t = np.arange(168, dtype=float)
    # Anti-correlated midday solar trough vs evening peak, plus orthogonal marginal carbon noise
    prices = 45.0 - 25.0 * np.sin(2 * np.pi * (t - 6) / 24.0) + rng.normal(0.0, 5.0, size=168)
    moer_lbs = 900.0 + 350.0 * np.cos(2 * np.pi * (t - 2) / 24.0) + rng.normal(0.0, 60.0, size=168)
    health = 12.0 + 6.0 * np.cos(2 * np.pi * (t - 2) / 24.0)

    pf = solve_bess_carbon_health_pareto(
        prices,
        moer_lbs,
        health,
        carbon_prices_usd_tco2=(0.0, 50.0, 200.0),
    )
    assert len(pf) == 4
    c0, c50, c200 = pf[0], pf[1], pf[2]
    assert c0["market_revenue_usd_per_kw_yr"] >= c50["market_revenue_usd_per_kw_yr"] - 0.05
    assert c50["market_revenue_usd_per_kw_yr"] >= c200["market_revenue_usd_per_kw_yr"] - 0.05
    assert c200["net_co2_abated_tco2_per_yr"] >= c0["net_co2_abated_tco2_per_yr"] - 1e-3


def test_openwaters_sse_decoder_counts_tankers_and_anchored() -> None:
    lines = [
        'data: {"type": "welcome", "version": 1}',
        'data: {"type": "event", "mmsi": 211000001, "msg_type": "PositionReport", "message": {"Sog": 12.4, "NavigationalStatus": 0}}',
        'data: {"type": "event", "mmsi": 211000001, "msg_type": "ShipStaticData", "message": {"Name": "KEY MARMARA", "Type": 80}}',
        'data: {"type": "event", "mmsi": 211000002, "sog": 0.1, "ship_type": 82, "nav_status": 1}',
        'data: {"type": "event", "mmsi": 211000003, "sog": 9.8, "ship_type": 70, "nav_status": 0}',
        "not-a-data-line",
    ]
    res = decode_openwaters_sse_events(lines)
    assert res["unique_vessels"] == 3
    assert res["tankers_identified"] == 2
    assert res["cargo_identified"] == 1
    assert res["underway_count"] == 2
    assert res["anchored_count"] == 1
    assert res["median_sog_kt"] == 11.1
    assert "KEY MARMARA" in res["sample_tanker_names"]


def test_nasa_firms_csv_parser_aggregates_frp_and_confidence() -> None:
    csv_txt = (
        "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight\n"
        "-12.5,-55.2,340.1,0.4,0.4,2026-12-27,1700,N20,VIIRS,h,2.0NRT,295.0,45.5,D\n"
        "-12.6,-55.1,320.0,0.4,0.4,2026-12-27,1700,N20,VIIRS,n,2.0NRT,293.0,14.5,D\n"
    )
    res = parse_nasa_firms_csv(csv_txt)
    assert res["hotspots"] == 2
    assert res["high_conf_hotspots"] == 1
    assert res["total_frp_mw"] == 60.0
    assert res["max_frp_mw"] == 45.5


def test_pjm_direct_ready_graceful_when_key_unset() -> None:
    with patch.dict(os.environ, {"PJM_SUBSCRIPTION_KEY": ""}, clear=False):
        res = fetch_pjm_direct_ready()
    assert res["ok"] is False
    assert res["status"] == "awaiting_pjm_approval"
