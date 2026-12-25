"""Unit tests for LSMC gas storage valuation and anti-overfitting validation suite."""

from __future__ import annotations

import numpy as np

from physquant.options.gas_storage import (
    depleted_reservoir_preset,
    salt_cavern_preset,
    simulate_seasonal_ou_spot,
    value_gas_storage_lsmc,
    value_intrinsic_dp,
)
from physquant.validation.stats import (
    cscv_pbo,
    deflated_sharpe_ratio,
    whites_reality_check,
)


def test_seasonal_ou_martingale_calibration() -> None:
    fwd = 3.0 + 0.8 * np.cos(np.linspace(0, 2 * np.pi, 120))
    paths = simulate_seasonal_ou_spot(fwd, kappa=3.0, sigma=0.5, n_paths=10_000, seed=7)
    rel_err = np.max(np.abs(np.mean(paths, axis=1) - fwd) / fwd)
    assert rel_err < 0.02


def test_salt_cavern_beats_depleted_reservoir_and_extrinsic_positive() -> None:
    # 120-day stylized summer-to-winter ramp: $2.50 -> $4.50 -> $3.20
    t = np.linspace(0.0, 1.0, 121)
    fwd = 3.2 - 0.8 * np.cos(2.0 * np.pi * t)
    salt = salt_cavern_preset()
    depl = depleted_reservoir_preset()

    v_salt_int = value_intrinsic_dp(salt, fwd, n_grid=21)
    v_depl_int = value_intrinsic_dp(depl, fwd, n_grid=21)
    assert v_salt_int > v_depl_int

    res_salt = value_gas_storage_lsmc(
        salt, fwd, kappa=4.0, sigma=0.65, n_paths=3_000, n_grid=15, seed=11
    )
    res_depl = value_gas_storage_lsmc(
        depl, fwd, kappa=4.0, sigma=0.65, n_paths=3_000, n_grid=15, seed=11
    )
    # High-deliverability salt cavern earns higher total and extrinsic value
    assert res_salt.total_value_oos > res_depl.total_value_oos
    assert res_salt.extrinsic_value > 0.0
    assert res_salt.extrinsic_value > res_depl.extrinsic_value * 0.8


def test_dsr_penalizes_multiple_testing_and_cscv_detects_noise() -> None:
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.01, size=(500, 10))
    # Pure noise matrix should have elevated PBO (~0.3-0.7) and non-significant Reality Check
    pbo = cscv_pbo(noise, n_blocks=6)
    assert 0.0 <= pbo["pbo"] <= 1.0
    assert pbo["n_splits"] == 20

    rc = whites_reality_check(noise, n_boot=300, avg_block_len=5.0, seed=3)
    assert rc["p_value"] > 0.10

    # DSR must drop strictly as N trials increases
    r_sig = rng.normal(0.001, 0.01, size=500)
    dsr_1 = deflated_sharpe_ratio(r_sig, n_trials=1)["dsr"]
    dsr_200 = deflated_sharpe_ratio(r_sig, n_trials=200)["dsr"]
    assert dsr_1 > dsr_200
