"""Unit tests for Gen 2 core modules: Kuramoto coupling, dynamic storage delta-hedging,
power-gas linkage, Spot-M1 basis, and HRP / Mean-CVaR-95 portfolio optimizers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from physquant.models.basis_carry import calendar_roll_yield, spot_m1_basis_panel
from physquant.models.phase_coupling import (
    extract_causal_commodity_phase,
    fit_kuramoto_ridge_snapshot,
    kuramoto_risk_scale,
    order_parameter_series,
)
from physquant.models.power_spark import build_daily_grid_panel, spark_spread_usd_mwh
from physquant.options.gas_storage import (
    backtest_storage_delta_hedge,
    gas_storage_greeks_crn,
    salt_cavern_preset,
)
from physquant.portfolio.engine import (
    optimize_cvar95_weights,
    optimize_hrp_weights,
    optimize_inv_vol_weights,
)


def test_kuramoto_phase_causality_and_ridge_recovery() -> None:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2020-01-01", periods=500, freq="B")
    # Correlated commodity complex with common shock + idiosyncratic noise
    common = rng.normal(0, 0.01, size=500)
    rets = pd.DataFrame({f"C{i}": common + rng.normal(0, 0.005, size=500) for i in range(4)}, index=idx)
    ph1 = extract_causal_commodity_phase(rets)
    ph2 = extract_causal_commodity_phase(rets.iloc[:350])
    # Strictly causal: altering future data must NOT alter earlier phases!
    pd.testing.assert_frame_equal(ph1.loc[ph2.index], ph2, atol=1e-12)
    r_s = order_parameter_series(ph1)
    assert float(r_s.min()) >= 0.0 and float(r_s.max()) <= 1.0 + 1e-12
    assert float(r_s.mean()) > 0.55  # strongly coupled synthetic complex

    snap = fit_kuramoto_ridge_snapshot(ph1.to_numpy().T[:, -120:], ridge_alpha=1e-2)
    assert snap["K"].shape == (4, 4)
    assert np.all(np.diag(snap["K"]) == 0.0)
    scale = kuramoto_risk_scale(r_s)
    assert float(scale.min()) >= 0.5 - 1e-12 and float(scale.max()) <= 1.0 + 1e-12


def test_storage_delta_hedge_reduces_variance_and_greeks_signs() -> None:
    t = np.linspace(0.0, 1.0, 90)
    fwd = 3.0 - 0.5 * np.cos(2.0 * np.pi * t)
    spec = salt_cavern_preset("Test Salt")
    res = backtest_storage_delta_hedge(
        spec,
        fwd,
        kappa=4.0,
        sigma_implied=0.55,
        n_train=400,
        n_eval=300,
        n_grid=13,
        seed=11,
    )
    assert res["hedged_std_usd"] < res["unhedged_std_usd"]
    assert res["std_reduction_pct"] > 5.0
    # Zero-drift forward hedge must preserve expected option value (no seasonal roll leak!)
    se_u = res["unhedged_std_usd"] / np.sqrt(300.0)
    assert abs(res["hedge_drift_leak_usd"]) < 4.0 * se_u

    gr = gas_storage_greeks_crn(spec, fwd, kappa=4.0, sigma=0.55, n_paths=600, n_grid=13, seed=11)
    assert gr["vega_usd_per_1vol_pt"] > 0.0


def test_power_grid_panel_and_basis_helpers() -> None:
    df = pd.DataFrame(
        {
            "iso": ["ERCO"] * 4,
            "obs_date": ["2025-01-01"] * 4,
            "fueltype": ["NG", "COL", "WND", "SUN"],
            "generation_mwh": [400.0, 100.0, 300.0, 200.0],
        }
    )
    p = build_daily_grid_panel(df)
    assert abs(float(p["ng_share"].iloc[0]) - 0.40) < 1e-9
    assert abs(float(p["ng_over_thermal"].iloc[0]) - 0.80) < 1e-9
    assert abs(float(p["renew_share"].iloc[0]) - 0.50) < 1e-9
    sp = spark_spread_usd_mwh(pd.Series([45.0]), pd.Series([3.0]), heat_rate_mmbtu_mwh=7.0)
    assert abs(float(sp.iloc[0]) - 24.0) < 1e-9

    idx = pd.date_range("2024-01-01", periods=5, freq="B")
    spot = pd.DataFrame({"DCOILWTICO": [70.0, 72.0, -5.0, 71.0, 73.0]}, index=idx)
    fut = pd.DataFrame({"CL=F": [69.0, 71.0, 10.0, 70.0, 72.0]}, index=idx)
    basis = spot_m1_basis_panel(spot, fut)
    assert abs(float(basis["WTI_basis"].iloc[0]) - 1.0) < 1e-9
    assert np.isnan(basis["WTI_basis"].iloc[2])  # guards negative oil cleanly
    ry = calendar_roll_yield(pd.Series([72.0, -1.0]), pd.Series([70.0, 70.0]))
    assert float(ry.iloc[0]) > 0.0 and np.isnan(ry.iloc[1])


def test_portfolio_optimizers_feasible_and_hrp_sums_to_one() -> None:
    rng = np.random.default_rng(19)
    R = rng.normal(0.0005, 0.01, size=(250, 5))
    w_iv = optimize_inv_vol_weights(R, max_weight=0.45)
    w_hrp = optimize_hrp_weights(R)
    w_mcvar = optimize_cvar95_weights(R, max_weight=0.40, return_aversion=2.0)
    for w in (w_iv, w_hrp, w_mcvar):
        assert np.all(np.isfinite(w))
        assert np.all(w >= -1e-9)
        assert abs(float(w.sum()) - 1.0) < 1e-6
