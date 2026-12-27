"""Unit tests for Gen 4 Global Physical Trading modules & UNC LSEG/Datastream adapters."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from physquant.adapters.institutional import INSTITUTIONAL_SPECS, assert_public_only
from physquant.data.europe_energy import (
    analyze_europe_gas_coal_switching,
    parse_entsoe_da_prices_xml,
)
from physquant.models.lng_arb import (
    LNGVoyageSpec,
    compute_lng_netback_panel,
    compute_voyage_unit_cost,
    evaluate_destination_flexibility_option,
)
from physquant.options.bess_arb import (
    BESSSpec,
    duration_sensitivity_sweep,
    optimize_bess_dispatch,
)
from physquant.options.refinery_lp import (
    DEFAULT_USGC_ASSAYS,
    ProductPriceDeck,
    compute_gross_product_worth,
    solve_refinery_slate_lp,
)


def test_lng_voyage_and_destination_flexibility_option() -> None:
    spec = LNGVoyageSpec()
    eu = compute_voyage_unit_cost(spec, route="nwe", hh_price_usd_mmbtu=3.0)
    asia_pan = compute_voyage_unit_cost(spec, route="asia_panama", hh_price_usd_mmbtu=3.0)
    asia_cape = compute_voyage_unit_cost(spec, route="asia_cape", hh_price_usd_mmbtu=3.0)

    # Longer voyage -> higher delivered logistics cost & slightly lower delivered fraction
    assert eu["total_logistics_usd_mmbtu"] < asia_pan["total_logistics_usd_mmbtu"] < asia_cape["total_logistics_usd_mmbtu"]
    assert 0.94 < asia_cape["delivered_frac"] < eu["delivered_frac"] < 1.0

    # Synthetic regime alternating Europe premium, Asia premium, and COVID shut-in
    df = pd.DataFrame(
        {
            "month_date": pd.date_range("2020-01-01", periods=6, freq="MS"),
            "natgas_us_mmbtu": [2.0, 2.0, 3.0, 3.0, 6.0, 3.0],
            "natgas_eu_mmbtu": [1.8, 15.0, 9.0, 25.0, 40.0, 12.0],
            "lng_jp_mmbtu": [2.1, 10.0, 16.0, 18.0, 35.0, 14.5],
        }
    )
    panel = compute_lng_netback_panel(df, spec=spec)
    assert panel.loc[0, "optimal_destination"] == "SHUT_IN"
    assert panel.loc[1, "optimal_destination"] == "EUROPE"
    assert panel.loc[2, "optimal_destination"] == "ASIA"

    flex = evaluate_destination_flexibility_option(panel, start_date="2020-01-01", spec=spec)
    assert flex["diversion_option_value_usd_mmbtu"] > 0.0
    assert flex["total_flexibility_option_usd_mmbtu"] >= flex["diversion_option_value_usd_mmbtu"]


def test_refinery_blending_lp_beats_single_crude_and_shadow_prices_valid() -> None:
    deck = ProductPriceDeck(
        wti_bbl=75.0,
        brent_bbl=79.0,
        rbob_bbl=96.0,
        ulsd_bbl=102.0,
        jet_bbl=100.5,
        resid_bbl=60.0,
        lpg_bbl=36.0,
    )
    sol = solve_refinery_slate_lp(deck)
    assert sol["total_throughput_kbpd"] == pytest.approx(250.0, abs=0.5)
    assert sol["blend_sulfur_wt_pct"] <= 1.651
    assert 27.99 <= sol["blend_api"] <= 41.01
    assert sol["coker_resid_kbpd"] <= 52.01

    # Optimal multi-crude LP must weakly dominate static 100% WTI Midland
    wti_assay = DEFAULT_USGC_ASSAYS[0]
    static_wti = (
        compute_gross_product_worth(wti_assay, deck)
        - (deck.wti_bbl + wti_assay.diff_vs_wti_usd_bbl)
        - wti_assay.variable_opex_usd_bbl
    )
    assert sol["net_margin_usd_bbl"] >= static_wti - 1e-6
    # Shadow prices on upper-bound physical constraints must be non-negative
    for v in sol["shadow_prices"].values():
        assert v >= -1e-6


def test_bess_arbitrage_lp_constraints_and_duration_monotonicity() -> None:
    # 72-hour diurnal sine + scarcity spike curve
    h = np.arange(72, dtype=float)
    prices = 35.0 - 25.0 * np.sin(2.0 * np.pi * (h - 7.0) / 24.0) + 45.0 * np.exp(-0.5 * ((h % 24 - 18.0) / 1.5) ** 2)
    spec = BESSSpec(power_mw=100.0, duration_hours=4.0)
    res = optimize_bess_dispatch(prices, spec)

    assert res["net_arb_usd"] > 0.0
    assert res["avg_discharge_price_usd_mwh"] > res["avg_charge_price_usd_mwh"]
    assert res["soc_mwh"][0] == pytest.approx(spec.initial_soc_frac * spec.energy_mwh, abs=1e-4)
    assert res["soc_mwh"][-1] == pytest.approx(spec.initial_soc_frac * spec.energy_mwh, abs=1e-4)
    assert float(np.min(res["soc_mwh"])) >= spec.soc_min_frac * spec.energy_mwh - 1e-3
    assert float(np.max(res["soc_mwh"])) <= spec.soc_max_frac * spec.energy_mwh + 1e-3

    sweep = duration_sensitivity_sweep(prices, durations_hours=[1.0, 2.0, 4.0], power_mw=100.0)
    assert sweep[0]["annualized_net_musd"] <= sweep[1]["annualized_net_musd"] <= sweep[2]["annualized_net_musd"]


def test_europe_entsoe_xml_parser_and_coal_switching() -> None:
    sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <Publication_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:0">
      <TimeSeries>
        <Period>
          <timeInterval><start>2026-01-01T00:00Z</start><end>2026-01-01T03:00Z</end></timeInterval>
          <resolution>PT60M</resolution>
          <Point><position>1</position><price.amount>65.50</price.amount></Point>
          <Point><position>2</position><price.amount>58.20</price.amount></Point>
          <Point><position>3</position><price.amount>72.10</price.amount></Point>
        </Period>
      </TimeSeries>
    </Publication_MarketDocument>"""
    df = parse_entsoe_da_prices_xml(sample_xml, "DE_LU")
    assert len(df) == 3
    assert list(df["price_eur_mwh"]) == [65.50, 58.20, 72.10]

    wb = pd.DataFrame(
        {
            "month_date": pd.date_range("2022-01-01", periods=4, freq="MS"),
            "natgas_eu_mmbtu": [28.0, 32.0, 12.0, 11.0],
            "natgas_us_mmbtu": [4.5, 5.0, 2.8, 3.0],
            "coal_aus_mt": [220.0, 300.0, 140.0, 130.0],
        }
    )
    sw = analyze_europe_gas_coal_switching(wb, eua_carbon_usd_tco2=72.0, start_date="2022-01-01")
    assert sw["n_months"] == 4
    assert sw["latest_coal_switch_parity_usd_mmbtu"] > 5.0


def test_lseg_curve_converter_and_institutional_firewall() -> None:
    assert "lseg_curves" in INSTITUTIONAL_SPECS
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "pull_institutional_curves.py"
    spec = importlib.util.spec_from_file_location("pull_institutional_curves", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    raw = pd.DataFrame(
        {
            "Date": ["2026-01-02", "2026-01-05"],
            "CLc1": [72.5, 73.1],
            "CLc6": [70.2, 70.8],
            "CLc12": [68.4, 68.9],
        }
    )
    norm = mod.normalize_wide_export_to_curve_parquet(raw, commodity="CL")
    assert len(norm) == 6
    assert set(norm["tenor_rank"]) == {1, 6, 12}

    # Verify license firewall rejects institutional rows from public export
    norm["data_tier"] = "institutional"
    norm["redistributable"] = False
    with pytest.raises(PermissionError):
        assert_public_only(norm, context="unit_test")


def test_live_physical_feeds_normalizer_and_readiness() -> None:
    from physquant.data.live_physical_feeds import (
        ISO_HUB_SPECS,
        check_live_api_readiness,
        normalize_gridstatus_lmp_records,
    )

    sample = [
        {"interval_start_utc": "2026-06-01T00:00:00+00:00", "location": "HB_HOUSTON", "spp": 48.42},
        {"interval_start_utc": "2026-06-01T01:00:00+00:00", "location": "HB_HOUSTON", "spp": -5.10},
    ]
    df = normalize_gridstatus_lmp_records(sample, iso="ERCO", price_col="spp", local_tz="America/Chicago")
    assert len(df) == 2
    assert list(df["lmp_usd_mwh"]) == [48.42, -5.10]
    assert set(ISO_HUB_SPECS.keys()) == {"ERCO", "CISO", "PJM"}
    flags = check_live_api_readiness()
    assert "GRIDSTATUS_API_KEY" in flags and "GIE_API_KEY" in flags and "BARENTSWATCH_CLIENT_ID" in flags
