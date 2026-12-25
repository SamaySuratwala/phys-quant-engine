"""Schwartz-Smith (2000) 2-factor Kalman-MLE term-structure model & Working Curve.

Mathematical specification (exact discrete-time transition, Joseph-form PSD covariance):
    ln S_t = s(t) + chi_t + xi_t
    d(chi_t) = -kappa * chi_t dt + sigma_chi dz_chi        (P-measure)
    d(xi_t)  =  mu_xi dt         + sigma_xi  dz_xi         (P-measure)
    E[dz_chi dz_xi] = rho * dt

Under risk-neutral measure Q (market prices of risk lambda_chi, mu_xi_star = mu_xi - lambda_xi):
    ln F(t, tau) - s(t + tau) = exp(-kappa * tau) * chi_t + xi_t + A(tau)

Handles missing maturities natively on each trade date and supports multi-start global MLE
scaled automatically by ``ComputeProfile.mle_restarts`` (8 local / 40 colab / 64 longleaf).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy import optimize
from scipy.stats import spearmanr


@njit(cache=True)
def _kalman_loglik_const_tau_kernel(
    y: np.ndarray,
    c: np.ndarray,
    G: np.ndarray,
    W: np.ndarray,
    d: np.ndarray,
    Z: np.ndarray,
    h2: float,
    x0: np.ndarray,
    p0: np.ndarray,
) -> float:
    """Fast Numba-compiled Kalman marginal log-likelihood for constant-maturity curves."""
    T, M = y.shape
    x_pred = x0.copy()
    p_pred = p0.copy()
    filt_x = x0.copy()
    filt_p = p0.copy()
    ll = 0.0
    log_2pi = np.log(2.0 * np.pi)

    obs_idx = np.empty(M, dtype=np.int64)
    for t in range(T):
        if t > 0:
            x_pred[0] = c[0] + G[0, 0] * filt_x[0] + G[0, 1] * filt_x[1]
            x_pred[1] = c[1] + G[1, 0] * filt_x[0] + G[1, 1] * filt_x[1]
            # p_pred = G @ filt_p @ G.T + W (2x2 manual)
            t00 = G[0, 0] * filt_p[0, 0] + G[0, 1] * filt_p[1, 0]
            t01 = G[0, 0] * filt_p[0, 1] + G[0, 1] * filt_p[1, 1]
            t10 = G[1, 0] * filt_p[0, 0] + G[1, 1] * filt_p[1, 0]
            t11 = G[1, 0] * filt_p[0, 1] + G[1, 1] * filt_p[1, 1]
            p_pred[0, 0] = t00 * G[0, 0] + t01 * G[0, 1] + W[0, 0]
            p_pred[0, 1] = t00 * G[1, 0] + t01 * G[1, 1] + W[0, 1]
            p_pred[1, 0] = t10 * G[0, 0] + t11 * G[0, 1] + W[1, 0]
            p_pred[1, 1] = t10 * G[1, 0] + t11 * G[1, 1] + W[1, 1]

        mo = 0
        for j in range(M):
            if np.isfinite(y[t, j]):
                obs_idx[mo] = j
                mo += 1
        if mo == 0:
            filt_x[0] = x_pred[0]
            filt_x[1] = x_pred[1]
            filt_p[0, 0] = p_pred[0, 0]
            filt_p[0, 1] = p_pred[0, 1]
            filt_p[1, 0] = p_pred[1, 0]
            filt_p[1, 1] = p_pred[1, 1]
            continue

        # Fast Woodbury identity: F = Z P Z^T + h2 I (only 2x2 matrix solve regardless of M!)
        inv_h2 = 1.0 / h2
        # Build v (mo) and Z_o (mo, 2)
        v = np.empty(mo, dtype=np.float64)
        ztz00 = 0.0
        ztz01 = 0.0
        ztz11 = 0.0
        ztv0 = 0.0
        ztv1 = 0.0
        vtv = 0.0
        for a in range(mo):
            j = obs_idx[a]
            z0 = Z[j, 0]
            z1 = Z[j, 1]
            va = y[t, j] - (d[j] + z0 * x_pred[0] + z1 * x_pred[1])
            v[a] = va
            vtv += va * va
            ztz00 += z0 * z0
            ztz01 += z0 * z1
            ztz11 += z1 * z1
            ztv0 += z0 * va
            ztv1 += z1 * va

        # Matrix B = P^{-1} + inv_h2 * Z^T Z (or direct S = I_2 + inv_h2 * P Z^T Z)
        # det(F) = (h2^mo) * det(I_2 + inv_h2 * P Z^T Z)
        s00 = 1.0 + inv_h2 * (p_pred[0, 0] * ztz00 + p_pred[0, 1] * ztz01)
        s01 = inv_h2 * (p_pred[0, 0] * ztz01 + p_pred[0, 1] * ztz11)
        s10 = inv_h2 * (p_pred[1, 0] * ztz00 + p_pred[1, 1] * ztz01)
        s11 = 1.0 + inv_h2 * (p_pred[1, 0] * ztz01 + p_pred[1, 1] * ztz11)
        det_s = s00 * s11 - s01 * s10
        if det_s <= 1e-18:
            return -1e18

        log_det = mo * np.log(h2) + np.log(det_s)
        # F^{-1} v = inv_h2 * v - inv_h2^2 * Z (S^{-1} P) Z^T v
        # First compute w = P (Z^T v)
        w0 = p_pred[0, 0] * ztv0 + p_pred[0, 1] * ztv1
        w1 = p_pred[1, 0] * ztv0 + p_pred[1, 1] * ztv1
        # Solve S u = w
        inv_det_s = 1.0 / det_s
        u0 = (s11 * w0 - s01 * w1) * inv_det_s
        u1 = (-s10 * w0 + s00 * w1) * inv_det_s

        quad = inv_h2 * vtv - (inv_h2 * inv_h2) * (ztv0 * u0 + ztv1 * u1)
        ll += -0.5 * (mo * log_2pi + log_det + quad)

        # Updated state: x_upd = x_pred + inv_h2 * u
        filt_x[0] = x_pred[0] + inv_h2 * u0
        filt_x[1] = x_pred[1] + inv_h2 * u1

        # Updated covariance: P_upd = S^{-1} P (exact algebraic identity!)
        np00 = (s11 * p_pred[0, 0] - s01 * p_pred[1, 0]) * inv_det_s
        np01 = (s11 * p_pred[0, 1] - s01 * p_pred[1, 1]) * inv_det_s
        np10 = (-s10 * p_pred[0, 0] + s00 * p_pred[1, 0]) * inv_det_s
        np11 = (-s10 * p_pred[0, 1] + s00 * p_pred[1, 1]) * inv_det_s
        filt_p[0, 0] = np00
        filt_p[0, 1] = 0.5 * (np01 + np10)
        filt_p[1, 0] = filt_p[0, 1]
        filt_p[1, 1] = np11
    return ll


@dataclass(frozen=True)
class SchwartzSmithParams:
    kappa: float
    sigma_chi: float
    sigma_xi: float
    rho: float
    mu_xi: float
    mu_xi_star: float
    lambda_chi: float
    obs_std: float  # homoscedastic measurement noise std (in log-price units)

    def to_array(self) -> np.ndarray:
        return np.array(
            [
                np.log(max(self.kappa, 1e-6)),
                np.log(max(self.sigma_chi, 1e-6)),
                np.log(max(self.sigma_xi, 1e-6)),
                np.arctanh(np.clip(self.rho, -0.98, 0.98)),
                self.mu_xi,
                self.mu_xi_star,
                self.lambda_chi,
                np.log(max(self.obs_std, 1e-6)),
            ],
            dtype=float,
        )

    @classmethod
    def from_array(cls, theta: np.ndarray) -> SchwartzSmithParams:
        return cls(
            kappa=float(np.exp(np.clip(theta[0], -10.0, 4.0))),
            sigma_chi=float(np.exp(np.clip(theta[1], -10.0, 2.5))),
            sigma_xi=float(np.exp(np.clip(theta[2], -10.0, 2.0))),
            rho=float(np.tanh(np.clip(theta[3], -3.0, 3.0))),
            mu_xi=float(theta[4]),
            mu_xi_star=float(theta[5]),
            lambda_chi=float(theta[6]),
            obs_std=float(np.exp(np.clip(theta[7], -12.0, 0.0))),
        )


def _phi_1(kappa: float, tau: np.ndarray | float) -> np.ndarray | float:
    """(1 - exp(-kappa * tau)) / kappa with smooth limit at kappa -> 0."""
    if abs(kappa) < 1e-8:
        return tau
    return (1.0 - np.exp(-kappa * tau)) / kappa


def _phi_2(kappa: float, tau: np.ndarray | float) -> np.ndarray | float:
    """(1 - exp(-2 * kappa * tau)) / (2 * kappa) with smooth limit at kappa -> 0."""
    if abs(kappa) < 1e-8:
        return tau
    return (1.0 - np.exp(-2.0 * kappa * tau)) / (2.0 * kappa)


def compute_A(params: SchwartzSmithParams, taus: np.ndarray) -> np.ndarray:
    """Exact Schwartz-Smith (2000) affine intercept A(tau)."""
    taus = np.asarray(taus, dtype=float)
    p1 = _phi_1(params.kappa, taus)
    p2 = _phi_2(params.kappa, taus)
    var_term = (
        p2 * (params.sigma_chi**2)
        + (params.sigma_xi**2) * taus
        + 2.0 * p1 * params.rho * params.sigma_chi * params.sigma_xi
    )
    return params.mu_xi_star * taus - p1 * params.lambda_chi + 0.5 * var_term


def state_transition(params: SchwartzSmithParams, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (c, G, W) for x_{t+dt} = c + G x_t + eta, cov(eta) = W."""
    ek = np.exp(-params.kappa * dt)
    c = np.array([0.0, params.mu_xi * dt], dtype=float)
    G = np.array([[ek, 0.0], [0.0, 1.0]], dtype=float)
    w_cc = _phi_2(params.kappa, dt) * (params.sigma_chi**2)
    w_xx = (params.sigma_xi**2) * dt
    w_cx = _phi_1(params.kappa, dt) * params.rho * params.sigma_chi * params.sigma_xi
    W = np.array([[w_cc, w_cx], [w_cx, w_xx]], dtype=float)
    return c, G, W


@dataclass
class KalmanResult:
    log_likelihood: float
    filtered_states: np.ndarray  # (T, 2): [chi_t, xi_t]
    filtered_covs: np.ndarray  # (T, 2, 2)
    fitted_log_futures: np.ndarray  # (T, M)
    innovations: np.ndarray  # (T, M): 1-step-ahead prediction errors v_t
    rmse_by_tenor: np.ndarray  # (M,): curve-fit RMSE y_t - fitted_t
    pred_rmse_by_tenor: np.ndarray  # (M,): 1-step-ahead innovation RMSE


def kalman_filter_ss(
    log_futures: np.ndarray,
    taus: np.ndarray,
    params: SchwartzSmithParams,
    dt: float = 1.0 / 252.0,
    x0: np.ndarray | None = None,
    p0: np.ndarray | None = None,
) -> KalmanResult:
    """Exact Kalman filter for Schwartz-Smith (2000) with Joseph-form covariance updates.

    ``log_futures`` shape: (T, M). NaNs allowed (missing tenors skipped per step).
    ``taus`` shape: (M,) constant maturities in years OR (T, M) dynamic time-to-expiry.
    """
    y = np.asarray(log_futures, dtype=float)
    if y.ndim != 2:
        raise ValueError("log_futures must have shape (T, M)")
    T, M = y.shape
    tau_arr = np.asarray(taus, dtype=float)
    tau_is_matrix = tau_arr.ndim == 2
    if tau_is_matrix and tau_arr.shape != (T, M):
        raise ValueError("If 2D, taus must match log_futures shape (T, M)")
    if not tau_is_matrix and tau_arr.shape != (M,):
        raise ValueError("If 1D, taus must have length M")

    c, G, W = state_transition(params, dt)
    h2 = params.obs_std**2

    # Stationary variance for chi_0, diffuse-but-proper prior for random walk xi_0
    if x0 is None:
        first_valid = y[0, np.isfinite(y[0])]
        xi_init = float(np.nanmean(first_valid)) if first_valid.size else 0.0
        x_pred = np.array([0.0, xi_init], dtype=float)
    else:
        x_pred = np.asarray(x0, dtype=float).copy()

    if p0 is None:
        stat_var_chi = (params.sigma_chi**2) / max(2.0 * params.kappa, 1e-4)
        p_pred = np.array([[stat_var_chi, 0.0], [0.0, 1.0]], dtype=float)
    else:
        p_pred = np.asarray(p0, dtype=float).copy()

    eye2 = np.eye(2, dtype=float)
    filt_x = np.empty((T, 2), dtype=float)
    filt_p = np.empty((T, 2, 2), dtype=float)
    fitted = np.full((T, M), np.nan, dtype=float)
    innov = np.full((T, M), np.nan, dtype=float)
    ll = 0.0

    # Precompute constant Z, d if constant maturities
    if not tau_is_matrix:
        d_const = compute_A(params, tau_arr)
        Z_const = np.column_stack([np.exp(-params.kappa * tau_arr), np.ones(M, dtype=float)])

    log_2pi = np.log(2.0 * np.pi)

    for t in range(T):
        if t > 0:
            x_pred = c + G @ filt_x[t - 1]
            p_pred = G @ filt_p[t - 1] @ G.T + W

        if tau_is_matrix:
            tau_t = tau_arr[t]
            d_t = compute_A(params, tau_t)
            Z_t = np.column_stack([np.exp(-params.kappa * tau_t), np.ones(M, dtype=float)])
        else:
            d_t = d_const
            Z_t = Z_const

        obs_mask = np.isfinite(y[t])
        if tau_is_matrix:
            obs_mask &= np.isfinite(tau_t)
        if not obs_mask.any():
            filt_x[t] = x_pred
            filt_p[t] = p_pred
            continue

        yo = y[t, obs_mask]
        do = d_t[obs_mask]
        Zo = Z_t[obs_mask]
        mo = yo.size

        pred_y = do + Zo @ x_pred
        v = yo - pred_y
        F = Zo @ p_pred @ Zo.T
        F[np.diag_indices(mo)] += h2

        try:
            chol = np.linalg.cholesky(F)
        except np.linalg.LinAlgError:
            return KalmanResult(
                log_likelihood=-1e18,
                filtered_states=filt_x,
                filtered_covs=filt_p,
                fitted_log_futures=fitted,
                innovations=innov,
                rmse_by_tenor=np.full(M, np.inf),
                pred_rmse_by_tenor=np.full(M, np.inf),
            )

        log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
        alpha = np.linalg.solve(chol, v)
        quad = float(np.dot(alpha, alpha))
        ll += -0.5 * (mo * log_2pi + log_det + quad)

        # Kalman gain K = P Z^T F^{-1} via Cholesky
        rhs = Zo @ p_pred  # (mo, 2)
        tmp = np.linalg.solve(chol, rhs)
        K_t = np.linalg.solve(chol.T, tmp)  # (mo, 2)
        K = K_t.T  # (2, mo)

        x_upd = x_pred + K @ v
        # Joseph-form PSD covariance update: (I-KZ) P (I-KZ)^T + K H K^T
        IKZ = eye2 - K @ Zo
        p_upd = IKZ @ p_pred @ IKZ.T + h2 * (K @ K.T)
        p_upd = 0.5 * (p_upd + p_upd.T)

        filt_x[t] = x_upd
        filt_p[t] = p_upd
        innov[t, obs_mask] = v
        fitted[t, obs_mask] = do + Zo @ x_upd

    fit_rmse = np.sqrt(np.nanmean((y - fitted) ** 2, axis=0))
    pred_rmse = np.sqrt(np.nanmean(innov**2, axis=0))
    return KalmanResult(
        log_likelihood=float(ll),
        filtered_states=filt_x,
        filtered_covs=filt_p,
        fitted_log_futures=fitted,
        innovations=innov,
        rmse_by_tenor=fit_rmse,
        pred_rmse_by_tenor=pred_rmse,
    )


def simulate_schwartz_smith(
    params: SchwartzSmithParams,
    taus: np.ndarray,
    n_steps: int,
    *,
    dt: float = 1.0 / 252.0,
    x0: tuple[float, float] = (0.0, 4.0),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate exact Schwartz-Smith latent states and log-futures curves."""
    rng = np.random.default_rng(seed)
    c, G, W = state_transition(params, dt)
    L = np.linalg.cholesky(W + 1e-15 * np.eye(2))
    states = np.empty((n_steps, 2), dtype=float)
    states[0] = np.array(x0, dtype=float)
    for t in range(1, n_steps):
        states[t] = c + G @ states[t - 1] + L @ rng.standard_normal(2)

    taus = np.asarray(taus, dtype=float)
    d = compute_A(params, taus)
    Z = np.column_stack([np.exp(-params.kappa * taus), np.ones(taus.size)])
    log_f = d[None, :] + states @ Z.T + rng.normal(0.0, params.obs_std, size=(n_steps, taus.size))
    return states, log_f


def fit_schwartz_smith_mle(
    log_futures: np.ndarray,
    taus: np.ndarray,
    *,
    dt: float = 1.0 / 252.0,
    n_restarts: int = 8,
    maxiter: int = 250,
    seed: int = 42,
) -> tuple[SchwartzSmithParams, KalmanResult]:
    """Multi-start global MLE for Schwartz-Smith (2000) via L-BFGS-B."""
    rng = np.random.default_rng(seed)
    bounds = [
        (-5.0, 2.5),  # log kappa (~0.007 to ~12.2 yr^-1)
        (-5.0, 1.5),  # log sigma_chi
        (-5.5, 1.0),  # log sigma_xi
        (-2.2, 2.2),  # atanh rho
        (-1.5, 1.5),  # mu_xi
        (-1.5, 1.5),  # mu_xi_star
        (-3.0, 3.0),  # lambda_chi
        (-9.0, -1.5),  # log obs_std
    ]

    tau_arr = np.asarray(taus, dtype=np.float64)
    y_arr = np.ascontiguousarray(log_futures, dtype=np.float64)
    use_fast_kernel = tau_arr.ndim == 1

    def neg_ll(theta: np.ndarray) -> float:
        p = SchwartzSmithParams.from_array(theta)
        if use_fast_kernel:
            c, G, W = state_transition(p, dt)
            d = compute_A(p, tau_arr)
            Z = np.column_stack([np.exp(-p.kappa * tau_arr), np.ones(tau_arr.size, dtype=np.float64)])
            first_valid = y_arr[0, np.isfinite(y_arr[0])]
            xi_init = float(np.nanmean(first_valid)) if first_valid.size else 0.0
            x0 = np.array([0.0, xi_init], dtype=np.float64)
            stat_var_chi = (p.sigma_chi**2) / max(2.0 * p.kappa, 1e-4)
            p0 = np.array([[stat_var_chi, 0.0], [0.0, 1.0]], dtype=np.float64)
            ll = _kalman_loglik_const_tau_kernel(y_arr, c, G, W, d, Z, p.obs_std**2, x0, p0)
            return -float(ll) if np.isfinite(ll) else 1e18
        res = kalman_filter_ss(y_arr, tau_arr, p, dt=dt)
        if not np.isfinite(res.log_likelihood):
            return 1e18
        return -res.log_likelihood

    # Anchor start + randomized multi-starts
    starts = [
        SchwartzSmithParams(
            kappa=1.5,
            sigma_chi=0.35,
            sigma_xi=0.20,
            rho=0.2,
            mu_xi=0.0,
            mu_xi_star=0.0,
            lambda_chi=0.05,
            obs_std=0.01,
        ).to_array()
    ]
    for _ in range(max(n_restarts - 1, 0)):
        starts.append(
            np.array(
                [
                    rng.uniform(-1.5, 1.5),
                    rng.uniform(-2.0, -0.2),
                    rng.uniform(-2.5, -0.8),
                    rng.uniform(-1.0, 1.0),
                    rng.uniform(-0.2, 0.2),
                    rng.uniform(-0.2, 0.2),
                    rng.uniform(-0.5, 0.5),
                    rng.uniform(-6.0, -3.5),
                ],
                dtype=float,
            )
        )

    best_val = np.inf
    best_theta = starts[0]
    for th0 in starts:
        sol = optimize.minimize(
            neg_ll,
            th0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": maxiter, "ftol": 1e-9},
        )
        if sol.fun < best_val:
            best_val = float(sol.fun)
            best_theta = sol.x

    best_params = SchwartzSmithParams.from_array(best_theta)
    best_res = kalman_filter_ss(log_futures, taus, best_params, dt=dt)
    return best_params, best_res


def fit_deseasonalizer(dates: np.ndarray, values: np.ndarray, n_harmonics: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Fit harmonic seasonal curve s(t) = c + sum_{k=1}^K [a_k cos(2 pi k doy/365.25) + b_k sin(...)]."""
    doy = np.asarray(dates, dtype=float)
    y = np.asarray(values, dtype=float)
    mask = np.isfinite(y)
    cols = [np.ones(doy.size)]
    for k in range(1, n_harmonics + 1):
        ang = 2.0 * np.pi * k * doy / 365.25
        cols.extend([np.cos(ang), np.sin(ang)])
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X[mask], y[mask], rcond=None)
    return beta, X @ beta


def fit_working_curve(
    inventory_metric: np.ndarray,
    spread_or_cy: np.ndarray,
) -> dict[str, float]:
    """Fit nonlinear Kaldor-Working scarcity curve: y = alpha - beta * exp(-gamma * z).

    Negative inventory Z-score (deficit) drives convex upward spikes in convenience yield
    / backwardation. Reports Spearman monotonicity test alongside curve R^2.
    """
    z = np.asarray(inventory_metric, dtype=float)
    y = np.asarray(spread_or_cy, dtype=float)
    mask = np.isfinite(z) & np.isfinite(y)
    z, y = z[mask], y[mask]
    if z.size < 20:
        raise ValueError("Need at least 20 valid observations for Working curve fit")

    def model(xv: np.ndarray, alpha: float, beta: float, gamma: float) -> np.ndarray:
        return alpha + beta * np.exp(-gamma * xv)

    popt, _ = optimize.curve_fit(
        model,
        z,
        y,
        p0=[float(np.median(y)), float(max(np.std(y), 0.01)), 0.5],
        bounds=([-np.inf, 0.0, 0.01], [np.inf, np.inf, 5.0]),
        maxfev=5000,
    )
    yhat = model(z, *popt)
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    rho_s, p_val = spearmanr(z, y)
    return {
        "n": int(z.size),
        "alpha": float(popt[0]),
        "beta": float(popt[1]),
        "gamma": float(popt[2]),
        "r2": float(r2),
        "spearman_rho": float(rho_s),
        "spearman_p": float(p_val),
    }
