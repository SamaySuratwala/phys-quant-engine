"""Unit tests for Gen 3 CCGT Spark-Spread Real Options, Diebold-Mariano HAC, and Hansen SPA."""

from __future__ import annotations

import math

import numpy as np

from physquant.options.power_plant import (
    CCGTPlantSpec,
    margrabe_spark_option,
    value_ccgt_spark_real_option,
)
from physquant.validation.stats import diebold_mariano_hac, hansen_spa_test


def test_margrabe_matches_monte_carlo_exchange_option() -> None:
    p0, g0, hr = 52.0, 4.0, 7.0
    sig_p, sig_g, rho, T, r = 0.50, 0.40, 0.60, 0.5, 0.04
    exact = margrabe_spark_option(
        p0, g0, heat_rate=hr, sigma_p=sig_p, sigma_g=sig_g, rho=rho, maturity_yr=T, discount_rate=r
    )
    rng = np.random.default_rng(12345)
    z1 = rng.standard_normal(120_000)
    z2 = rho * z1 + math.sqrt(1.0 - rho**2) * rng.standard_normal(120_000)
    z1 = np.concatenate([z1, -z1])
    z2 = np.concatenate([z2, -z2])
    pt = p0 * np.exp(-0.5 * sig_p**2 * T + sig_p * math.sqrt(T) * z1)
    gt = g0 * np.exp(-0.5 * sig_g**2 * T + sig_g * math.sqrt(T) * z2)
    mc = float(math.exp(-r * T) * np.mean(np.maximum(pt - hr * gt, 0.0)))
    assert abs(mc - exact["price_usd_mwh"]) / exact["price_usd_mwh"] < 0.01
    assert 0.0 < exact["delta_power"] < 1.0
    assert -hr < exact["delta_gas_mmbtu"] < 0.0


def test_ccgt_bellman_real_option_monotone_in_carbon_and_startup() -> None:
    base_spec = CCGTPlantSpec(capacity_mw=500.0, heat_rate_mmbtu_mwh=7.0, startup_cost_usd=18_000.0, carbon_price_usd_tco2=0.0)
    carb_spec = CCGTPlantSpec(capacity_mw=500.0, heat_rate_mmbtu_mwh=7.0, startup_cost_usd=18_000.0, carbon_price_usd_tco2=45.0)
    res_base = value_ccgt_spark_real_option(base_spec, n_paths=1_000, n_days=90, seed=7)
    res_carb = value_ccgt_spark_real_option(carb_spec, n_paths=1_000, n_days=90, seed=7)

    assert res_base["bellman_pv_usd"] >= res_base["intrinsic_pv_usd"]
    assert res_base["strip_pv_no_startup_usd"] >= res_base["bellman_pv_usd"]
    assert res_base["bellman_pv_usd"] > res_carb["bellman_pv_usd"]
    assert res_base["delta_power_usd_per_mwh"] > 0.0
    assert res_base["delta_gas_usd_per_mmbtu"] < 0.0
    assert res_base["corr_vega_per_10pct_rho_usd"] < 0.0  # Higher correlation compresses spread volatility


def test_diebold_mariano_and_hansen_spa() -> None:
    rng = np.random.default_rng(99)
    e_good = rng.normal(0.0, 1.0, size=300)
    e_bad = rng.normal(0.0, 2.2, size=300)
    dm = diebold_mariano_hac(e_good, e_bad)
    assert dm["dm_stat"] < -4.0
    assert dm["p_value"] < 0.001

    null_mat = rng.normal(0.0, 0.01, size=(250, 5))
    spa_null = hansen_spa_test(null_mat, n_boot=200, seed=11)
    assert 0.0 <= spa_null["p_value_consistent"] <= 1.0

    sig_mat = null_mat.copy()
    sig_mat[:, 0] += 0.004
    spa_sig = hansen_spa_test(sig_mat, n_boot=200, seed=11)
    assert spa_sig["p_value_consistent"] < 0.05
