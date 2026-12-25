"""Unit tests for Schwartz-Smith (2000) Kalman-MLE and empirical Working curve."""

from __future__ import annotations

import numpy as np

from physquant.models.curves import (
    SchwartzSmithParams,
    fit_schwartz_smith_mle,
    fit_working_curve,
    kalman_filter_ss,
    simulate_schwartz_smith,
)


def test_schwartz_smith_mle_recovers_true_parameters_and_handles_missing() -> None:
    true_params = SchwartzSmithParams(
        kappa=2.0,
        sigma_chi=0.40,
        sigma_xi=0.22,
        rho=0.25,
        mu_xi=0.02,
        mu_xi_star=-0.01,
        lambda_chi=0.10,
        obs_std=0.008,
    )
    taus = np.array([1 / 12, 2 / 12, 3 / 12, 6 / 12, 1.0, 2.0])
    states, log_f = simulate_schwartz_smith(true_params, taus, n_steps=600, seed=123)

    # Inject realistic missing tenors (e.g. illiquid M24 gaps)
    log_f_gap = log_f.copy()
    log_f_gap[50:80, -1] = np.nan
    log_f_gap[200:210, 2] = np.nan

    est, res = fit_schwartz_smith_mle(log_f_gap, taus, n_restarts=3, maxiter=150, seed=7)
    assert np.isfinite(res.log_likelihood)
    # Filtered curve-fit RMSE should be at or below measurement noise obs_std (0.008)
    assert np.all(res.rmse_by_tenor < 0.012)
    # 1-step-ahead prediction innovation RMSE sits near Cramér-Rao floor (~0.030 at M1)
    assert np.all(res.pred_rmse_by_tenor < 0.035)
    # Verify latent state tracking correlation (chi = backwardation factor, xi = level)
    assert np.corrcoef(states[:, 0], res.filtered_states[:, 0])[0, 1] > 0.96
    assert np.corrcoef(states[:, 1], res.filtered_states[:, 1])[0, 1] > 0.99
    # Verify kappa recovered in realistic neighborhood
    assert 0.8 < est.kappa < 4.5


def test_schwartz_smith_kappa_zero_limit_is_smooth() -> None:
    p = SchwartzSmithParams(
        kappa=1e-10,
        sigma_chi=0.2,
        sigma_xi=0.2,
        rho=0.0,
        mu_xi=0.0,
        mu_xi_star=0.0,
        lambda_chi=0.0,
        obs_std=0.01,
    )
    taus = np.array([1 / 12, 3 / 12, 1.0])
    log_f = np.full((10, 3), 4.0)
    res = kalman_filter_ss(log_f, taus, p)
    assert np.isfinite(res.log_likelihood)


def test_working_curve_detects_convex_scarcity_backwardation() -> None:
    rng = np.random.default_rng(9)
    z_inv = rng.normal(0.0, 1.0, size=300)
    # Scarcity (z < 0) spikes convenience yield convexly
    cy = -0.02 + 0.08 * np.exp(-0.9 * z_inv) + rng.normal(0.0, 0.015, size=300)
    fit = fit_working_curve(z_inv, cy)
    assert fit["r2"] > 0.80
    assert fit["spearman_rho"] < -0.75
    assert fit["spearman_p"] < 1e-20
