"""Cross-commodity nonstationary Kuramoto phase-coupling & surrogate-null engine.

Unifies Samay Suratwala's modified Kuramoto ODE architecture (exact trigonometric
Ridge system identification, causal state-space phase extraction, circular order
parameter ``R(t)``, and phase-randomized FFT surrogate null testing) directly into
the physical commodities platform.

Physical intuition:
  - In normal markets, crude refining, Henry Hub gas, copper, and gold oscillate on
    partially decoupled physical fundamentals (weather vs OPEC vs China PMI vs real rates).
  - During acute inventory, funding, or macro liquidity shocks (2008, 2014-16, 2020,
    2022, 2025-26), the complex synchronizes: ``R(t)`` surges toward 1.0 even before
    simple rolling correlations stabilize.
  - Strictly causal: zero forward-looking bandpass filters, zero future z-scores.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def wrap_to_pi(x: np.ndarray) -> np.ndarray:
    """Wrap angles into [-pi, pi)."""
    return (np.asarray(x, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


def extract_causal_commodity_phase(
    returns_df: pd.DataFrame,
    *,
    ema_fast: int = 10,
    ema_slow: int = 63,
    norm_window: int = 252,
    min_periods: int = 126,
) -> pd.DataFrame:
    """Extract strictly causal full-circle phase ``theta_i(t) in [-pi, pi)`` from asset returns.

    Builds cumulative log/safe return index -> causal EMA bandpass cycle ``x_i(t)`` and
    smoothed causal velocity ``v_i(t)`` -> trailing z-score normalization -> ``atan2(-z_v, z_x)``.
    """
    cum_idx = returns_df.fillna(0.0).cumsum()
    cyc = cum_idx.ewm(span=ema_fast, adjust=False, min_periods=1).mean() - cum_idx.ewm(
        span=ema_slow, adjust=False, min_periods=1
    ).mean()
    vel = cyc.diff().ewm(span=ema_fast, adjust=False, min_periods=1).mean()

    zx = (cyc - cyc.rolling(norm_window, min_periods=min_periods).mean()) / (
        cyc.rolling(norm_window, min_periods=min_periods).std(ddof=1).replace(0.0, np.nan)
    )
    zv = (vel - vel.rolling(norm_window, min_periods=min_periods).mean()) / (
        vel.rolling(norm_window, min_periods=min_periods).std(ddof=1).replace(0.0, np.nan)
    )
    phase = np.arctan2(-zv.to_numpy(dtype=np.float64), zx.to_numpy(dtype=np.float64))
    return pd.DataFrame(phase, index=returns_df.index, columns=returns_df.columns).dropna(how="any")


def order_parameter_series(phase_df: pd.DataFrame) -> pd.Series:
    """Instantaneous Kuramoto order parameter ``R(t) = |(1/N) sum_j exp(i theta_j(t))|``."""
    z = np.exp(1j * phase_df.to_numpy(dtype=np.float64))
    return pd.Series(np.abs(np.mean(z, axis=1)), index=phase_df.index, name="kuramoto_R")


def plv_matrix(phase_nt: np.ndarray) -> np.ndarray:
    """Pairwise Phase-Locking Value matrix on array of shape ``(N, T)``."""
    z = np.exp(1j * np.asarray(phase_nt, dtype=np.float64))
    return np.abs((z @ z.conj().T) / max(float(z.shape[1]), 1.0))


def fit_kuramoto_ridge_snapshot(
    theta_nt: np.ndarray,
    *,
    dt: float = 1.0,
    ridge_alpha: float = 1e-2,
) -> dict[str, np.ndarray]:
    """Exact trigonometric Ridge system ID for directed coupling ``K_ij`` and lag ``delta_ij``."""
    arr = np.asarray(theta_nt, dtype=np.float64)
    n, _ = arr.shape
    fwd = wrap_to_pi(arr[:, 2:] - arr[:, 1:-1])
    bwd = wrap_to_pi(arr[:, 1:-1] - arr[:, :-2])
    dth = (fwd + bwd) / (2.0 * dt)
    th = arr[:, 1:-1]
    t_len = th.shape[1]

    omega = np.zeros(n, dtype=np.float64)
    K = np.zeros((n, n), dtype=np.float64)
    delta = np.zeros((n, n), dtype=np.float64)
    r2_vel = np.zeros(n, dtype=np.float64)

    for i in range(n):
        others = [j for j in range(n) if j != i]
        diffs = th[others, :] - th[i : i + 1, :]
        X = np.hstack([np.ones((t_len, 1)), np.sin(diffs).T, np.cos(diffs).T])
        pen = np.diag([0.0] + [ridge_alpha * t_len] * (2 * len(others)))
        y = dth[i]
        beta = np.linalg.solve(X.T @ X + pen, X.T @ y)
        omega[i] = float(beta[0])
        y_hat = X @ beta
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2_vel[i] = 1.0 - float(np.sum((y - y_hat) ** 2)) / ss_tot if ss_tot > 1e-18 else 0.0
        m = len(others)
        for idx, j in enumerate(others):
            c_ij = float(beta[1 + idx])
            s_ij = float(beta[1 + m + idx])
            K[i, j] = float(np.hypot(c_ij, s_ij))
            delta[i, j] = float(np.arctan2(s_ij, c_ij))

    return {"omega": omega, "K": K, "delta": delta, "velocity_r2": r2_vel}


def rolling_adaptive_coupling(
    phase_df: pd.DataFrame,
    *,
    window: int = 63,
    step: int = 21,
    ridge_alpha: float = 2e-2,
) -> pd.DataFrame:
    """Rolling causal adaptive Kuramoto coupling ``mean(K_offdiag)`` and velocity ``R^2``."""
    arr = phase_df.to_numpy(dtype=np.float64).T  # (N, T)
    n, t_len = arr.shape
    rows = []
    offdiag = ~np.eye(n, dtype=bool)
    for end in range(window, t_len + 1, step):
        snap = fit_kuramoto_ridge_snapshot(arr[:, end - window : end], ridge_alpha=ridge_alpha)
        r_mean = float(np.abs(np.mean(np.exp(1j * arr[:, end - window : end]), axis=0)).mean())
        rows.append(
            {
                "date": phase_df.index[end - 1],
                "mean_K_offdiag": float(snap["K"][offdiag].mean()),
                "max_K_pair": float(snap["K"][offdiag].max()),
                "mean_velocity_r2": float(snap["velocity_r2"].mean()),
                "mean_R_window": r_mean,
            }
        )
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()


def phase_randomized_surrogate_test(
    returns_df: pd.DataFrame,
    observed_mean_r: float,
    *,
    n_surrogates: int = 200,
    seed: int = 42,
    ema_fast: int = 10,
    ema_slow: int = 63,
    norm_window: int = 252,
    min_periods: int = 126,
) -> dict[str, float]:
    """FFT phase-randomized surrogate null test (independent oscillators, same PSD!).

    Randomizes Fourier phases independently per commodity so each series retains its
    exact autocorrelation spectrum and variance while destroying cross-commodity phase
    synchronization. Yields an honest empirical p-value against spurious locking.
    """
    rng = np.random.default_rng(seed)
    X = returns_df.fillna(0.0).to_numpy(dtype=np.float64)
    T, N = X.shape
    freqs = np.fft.rfft(X, axis=0)
    mags = np.abs(freqs)
    n_freq = freqs.shape[0]
    surr_means = np.empty(n_surrogates, dtype=float)

    for b in range(n_surrogates):
        rand_phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_freq, N))
        rand_phases[0, :] = np.angle(freqs[0, :])
        if T % 2 == 0:
            rand_phases[-1, :] = np.angle(freqs[-1, :])
        sim = np.fft.irfft(mags * np.exp(1j * rand_phases), n=T, axis=0)
        sim_df = pd.DataFrame(sim, index=returns_df.index, columns=returns_df.columns)
        ph = extract_causal_commodity_phase(
            sim_df, ema_fast=ema_fast, ema_slow=ema_slow, norm_window=norm_window, min_periods=min_periods
        )
        surr_means[b] = float(order_parameter_series(ph).mean()) if not ph.empty else np.nan

    valid = surr_means[np.isfinite(surr_means)]
    p_val = float((np.sum(valid >= observed_mean_r) + 1) / (valid.size + 1)) if valid.size else 1.0
    return {
        "observed_mean_R": float(observed_mean_r),
        "surrogate_mean_R": float(np.mean(valid)),
        "surrogate_p95_R": float(np.quantile(valid, 0.95)),
        "surrogate_std_R": float(np.std(valid, ddof=1)),
        "z_vs_surrogate": float((observed_mean_r - np.mean(valid)) / max(np.std(valid, ddof=1), 1e-12)),
        "p_value": p_val,
        "n_surrogates": int(valid.size),
    }


def kuramoto_risk_scale(
    r_series: pd.Series,
    *,
    lookback: int = 252,
    min_periods: int = 126,
    threshold_z: float = 1.0,
    min_scale: float = 0.50,
) -> pd.Series:
    """Strictly causal cross-commodity synchronization de-risking multiplier in [min_scale, 1.0].

    When smoothed ``R(t)`` exceeds its trailing 1Y mean by ``> threshold_z`` std devs,
    scales portfolio exposure down linearly toward ``min_scale`` (hedging systemic phase lock!).
    """
    r_sm = r_series.rolling(21, min_periods=5).mean()
    mu = r_sm.rolling(lookback, min_periods=min_periods).mean()
    sd = r_sm.rolling(lookback, min_periods=min_periods).std(ddof=1).replace(0.0, np.nan)
    z = ((r_sm - mu) / sd).fillna(0.0)
    excess = np.clip((z - threshold_z) / 1.5, 0.0, 1.0)
    return (1.0 - (1.0 - min_scale) * excess).rename("kuramoto_scale")
