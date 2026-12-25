"""Stylized 3:2:1 Refinery Crack Swing Real Option & Finite-Difference Greeks.

Models a merchant refiner (or tolling agreement) choosing operating utilization
``u_t in {0 (offline), 0.55 (turndown), 0.85 (normal), 1.00 (full)}`` daily over
a horizon ``T`` under mean-reverting OU crack-spread dynamics (allowing negative
cracks — e.g. spring 2020!), with realistic:
  - Fixed + variable operating cost ($/bbl processed),
  - **Switching / startup & shutdown cost** (thermal cycling penalty when changing
    utilization state — capturing real FCC/hydrocracker operational rigidity!),
  - Intrinsic value (deterministic DP on initial forward crack strip) vs.
  - **Unbiased out-of-sample LSMC total value** (two-pass train/eval regression),
  - **Extrinsic optionality** = Total - Intrinsic, plus central finite-difference
    Greeks (Delta, Gamma, Vega) with respect to initial crack level and volatility!
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass(frozen=True)
class RefinerySpec:
    name: str = "100 kbpd Gulf Coast 3:2:1 Refinery"
    capacity_bpd: float = 100_000.0  # bbl/day nameplate
    op_cost_per_bbl: float = 9.50  # variable + energy + catalyst $/bbl processed
    fixed_cost_per_day: float = 250_000.0  # fixed O&M $/day regardless of run rate
    startup_cost_usd: float = 1_200_000.0  # cold restart cost when moving 0 -> >0
    shutdown_cost_usd: float = 400_000.0  # ramp-down / flaring cost when moving >0 -> 0
    ramp_cost_per_step_usd: float = 50_000.0  # minor operational cost between active modes
    rate: float = 0.04


MODES = np.array([0.0, 0.55, 0.85, 1.00], dtype=np.float64)


def simulate_ou_crack_paths(
    forward_crack: np.ndarray,
    *,
    kappa: float = 3.0,
    sigma_usd: float = 18.0,
    dt: float = 1.0 / 365.0,
    n_paths: int = 20_000,
    seed: int = 42,
    antithetic: bool = True,
) -> np.ndarray:
    """Arithmetic (Bachelier) OU crack-spread simulation allowing negative margins!

    C_t = F_c(0, t) + X_t,  dX_t = -kappa * X_t dt + sigma_usd dW_t.
    Guarantees E[C_t] = F_c(0, t) and never breaks at negative crack spreads.
    """
    fwd = np.asarray(forward_crack, dtype=np.float64)
    n_steps = fwd.size
    rng = np.random.default_rng(seed)
    half = (n_paths + 1) // 2 if antithetic else n_paths
    z = rng.standard_normal((n_steps - 1, half))
    if antithetic:
        z = np.concatenate([z, -z], axis=1)[:, :n_paths]

    phi = np.exp(-kappa * dt)
    step_std = sigma_usd * np.sqrt((1.0 - np.exp(-2.0 * kappa * dt)) / (2.0 * kappa))
    paths = np.empty((n_steps, n_paths), dtype=np.float64)
    x = np.zeros(n_paths, dtype=np.float64)
    paths[0] = fwd[0]
    for t in range(1, n_steps):
        x = phi * x + step_std * z[t - 1]
        paths[t] = fwd[t] + x
    return paths


@njit(cache=True)
def _switching_cost_matrix(
    modes: np.ndarray,
    startup_cost: float,
    shutdown_cost: float,
    ramp_cost: float,
) -> np.ndarray:
    m = modes.size
    S = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            if modes[i] == 0.0 and modes[j] > 0.0:
                S[i, j] = startup_cost
            elif modes[i] > 0.0 and modes[j] == 0.0:
                S[i, j] = shutdown_cost
            else:
                S[i, j] = ramp_cost
    return S


@njit(cache=True)
def _refinery_intrinsic_dp(
    fwd: np.ndarray,
    modes: np.ndarray,
    capacity: float,
    op_cost: float,
    fixed_cost: float,
    switch_mat: np.ndarray,
    df: float,
) -> np.ndarray:
    n_steps = fwd.size
    n_modes = modes.size
    V_next = np.zeros(n_modes, dtype=np.float64)
    V_cur = np.zeros(n_modes, dtype=np.float64)

    for t in range(n_steps - 1, -1, -1):
        c = fwd[t]
        for i in range(n_modes):
            best = -1e30
            for j in range(n_modes):
                cf = modes[j] * capacity * (c - op_cost) - fixed_cost - switch_mat[i, j]
                val = cf + (df * V_next[j] if t < n_steps - 1 else 0.0)
                if val > best:
                    best = val
            V_cur[i] = best
        for i in range(n_modes):
            V_next[i] = V_cur[i]
    return V_next


@njit(cache=True)
def _poly3_crack_basis(c: np.ndarray, center: float, scale: float) -> np.ndarray:
    n = c.size
    X = np.empty((n, 4), dtype=np.float64)
    inv_s = 1.0 / max(scale, 1.0)
    for i in range(n):
        x = (c[i] - center) * inv_s
        X[i, 0] = 1.0
        X[i, 1] = x
        X[i, 2] = x * x
        X[i, 3] = x * x * x
    return X


def _solve_ridge(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    XtX = X.T @ X
    XtX[np.diag_indices(XtX.shape[0])] += 1e-6
    return np.linalg.solve(XtX, X.T @ y)


@dataclass
class RefineryValuation:
    name: str
    intrinsic_usd: float
    total_oos_usd: float
    total_oos_se_usd: float
    extrinsic_usd: float
    extrinsic_share: float
    mean_utilization: float
    mean_switches_per_yr: float
    n_paths: int
    n_steps: int


def value_refinery_crack_swing(
    spec: RefinerySpec,
    forward_crack: np.ndarray,
    *,
    kappa: float = 3.0,
    sigma_usd: float = 18.0,
    init_mode_idx: int = 2,
    n_paths: int = 10_000,
    dt: float = 1.0 / 365.0,
    seed: int = 42,
) -> RefineryValuation:
    """Two-pass unbiased LSMC valuation of a switching-cost refinery crack swing option."""
    fwd = np.asarray(forward_crack, dtype=np.float64)
    n_steps = fwd.size
    n_modes = MODES.size
    df = float(np.exp(-spec.rate * dt))
    switch_mat = _switching_cost_matrix(
        MODES, spec.startup_cost_usd, spec.shutdown_cost_usd, spec.ramp_cost_per_step_usd
    )

    v_int_all = _refinery_intrinsic_dp(
        fwd, MODES, spec.capacity_bpd, spec.op_cost_per_bbl, spec.fixed_cost_per_day, switch_mat, df
    )
    intrinsic = float(v_int_all[init_mode_idx])

    n_train = max(n_paths // 2, 200)
    n_eval = max(n_paths - n_train, 200)
    train_c = simulate_ou_crack_paths(fwd, kappa=kappa, sigma_usd=sigma_usd, dt=dt, n_paths=n_train, seed=seed)
    eval_c = simulate_ou_crack_paths(
        fwd, kappa=kappa, sigma_usd=sigma_usd, dt=dt, n_paths=n_eval, seed=seed + 20_000
    )

    # Backward induction on training batch
    betas = np.zeros((n_steps - 1, n_modes, 4), dtype=np.float64)
    c_last = train_c[-1]
    V_next = np.empty((n_modes, n_train), dtype=np.float64)
    for i in range(n_modes):
        best = np.full(n_train, -1e30, dtype=np.float64)
        for j in range(n_modes):
            cf = MODES[j] * spec.capacity_bpd * (c_last - spec.op_cost_per_bbl) - spec.fixed_cost_per_day - switch_mat[i, j]
            best = np.maximum(best, cf)
        V_next[i] = best

    for t in range(n_steps - 2, -1, -1):
        c_t = train_c[t]
        X = _poly3_crack_basis(c_t, float(fwd[t]), max(sigma_usd, 5.0))
        cont = np.empty((n_modes, n_train), dtype=np.float64)
        for j in range(n_modes):
            beta = _solve_ridge(X, df * V_next[j])
            betas[t, j] = beta
            cont[j] = X @ beta

        V_cur = np.empty((n_modes, n_train), dtype=np.float64)
        for i in range(n_modes):
            best_score = np.full(n_train, -1e30, dtype=np.float64)
            best_realized = np.zeros(n_train, dtype=np.float64)
            for j in range(n_modes):
                cf = MODES[j] * spec.capacity_bpd * (c_t - spec.op_cost_per_bbl) - spec.fixed_cost_per_day - switch_mat[i, j]
                score = cf + cont[j]
                better = score > best_score
                if np.any(better):
                    best_score[better] = score[better]
                    best_realized[better] = cf[better] + df * V_next[j, better]
            V_cur[i] = best_realized
        V_next = V_cur

    # Independent out-of-sample forward dispatch pass
    mode_state = np.full(n_eval, init_mode_idx, dtype=np.int64)
    pv = np.zeros(n_eval, dtype=np.float64)
    util_sum = 0.0
    switch_cnt = np.zeros(n_eval, dtype=np.float64)

    for t in range(n_steps - 1):
        c_t = eval_c[t]
        disc = float(np.exp(-spec.rate * t * dt))
        X = _poly3_crack_basis(c_t, float(fwd[t]), max(sigma_usd, 5.0))
        cont_all = X @ betas[t].T  # (n_eval, n_modes)

        new_mode = mode_state.copy()
        step_cf = np.zeros(n_eval, dtype=np.float64)
        for i in range(n_modes):
            p_mask = np.nonzero(mode_state == i)[0]
            if p_mask.size == 0:
                continue
            c_sub = c_t[p_mask]
            best_score = np.full(p_mask.size, -1e30, dtype=np.float64)
            best_cf = np.zeros(p_mask.size, dtype=np.float64)
            best_j = np.full(p_mask.size, i, dtype=np.int64)
            for j in range(n_modes):
                cf = MODES[j] * spec.capacity_bpd * (c_sub - spec.op_cost_per_bbl) - spec.fixed_cost_per_day - switch_mat[i, j]
                score = cf + cont_all[p_mask, j]
                better = score > best_score
                if np.any(better):
                    best_score[better] = score[better]
                    best_cf[better] = cf[better]
                    best_j[better] = j
            step_cf[p_mask] = best_cf
            new_mode[p_mask] = best_j

        switch_cnt += (new_mode != mode_state).astype(np.float64)
        util_sum += float(np.mean(MODES[new_mode]))
        pv += disc * step_cf
        mode_state = new_mode

    # Terminal day cashflow
    disc_T = float(np.exp(-spec.rate * (n_steps - 1) * dt))
    c_end = eval_c[-1]
    term_cf = np.full(n_eval, -1e30, dtype=np.float64)
    for j in range(n_modes):
        sw = switch_mat[mode_state, j]
        cf = MODES[j] * spec.capacity_bpd * (c_end - spec.op_cost_per_bbl) - spec.fixed_cost_per_day - sw
        term_cf = np.maximum(term_cf, cf)
    pv += disc_T * term_cf

    total_oos = float(np.mean(pv))
    se_oos = float(np.std(pv, ddof=1) / np.sqrt(n_eval))
    extrinsic = total_oos - intrinsic
    years = max((n_steps - 1) * dt, 1e-6)
    return RefineryValuation(
        name=spec.name,
        intrinsic_usd=intrinsic,
        total_oos_usd=total_oos,
        total_oos_se_usd=se_oos,
        extrinsic_usd=extrinsic,
        extrinsic_share=float(extrinsic / total_oos) if abs(total_oos) > 1e-6 else 0.0,
        mean_utilization=util_sum / max(n_steps - 1, 1),
        mean_switches_per_yr=float(np.mean(switch_cnt) / years),
        n_paths=n_paths,
        n_steps=n_steps,
    )


def refinery_greeks_crn(
    spec: RefinerySpec,
    forward_crack: np.ndarray,
    *,
    kappa: float = 3.0,
    sigma_usd: float = 18.0,
    bump_crack: float = 1.0,
    bump_vol: float = 2.0,
    n_paths: int = 8_000,
    seed: int = 42,
) -> dict[str, float]:
    """Common-Random-Numbers (CRN) central finite-difference Delta, Gamma, and Vega."""
    v0 = value_refinery_crack_swing(spec, forward_crack, kappa=kappa, sigma_usd=sigma_usd, n_paths=n_paths, seed=seed)
    vu = value_refinery_crack_swing(
        spec, forward_crack + bump_crack, kappa=kappa, sigma_usd=sigma_usd, n_paths=n_paths, seed=seed
    )
    vd = value_refinery_crack_swing(
        spec, forward_crack - bump_crack, kappa=kappa, sigma_usd=sigma_usd, n_paths=n_paths, seed=seed
    )
    vv = value_refinery_crack_swing(
        spec, forward_crack, kappa=kappa, sigma_usd=sigma_usd + bump_vol, n_paths=n_paths, seed=seed
    )
    delta = (vu.total_oos_usd - vd.total_oos_usd) / (2.0 * bump_crack)
    gamma = (vu.total_oos_usd - 2.0 * v0.total_oos_usd + vd.total_oos_usd) / (bump_crack**2)
    vega = (vv.total_oos_usd - v0.total_oos_usd) / bump_vol
    return {
        "base_total_usd": v0.total_oos_usd,
        "base_intrinsic_usd": v0.intrinsic_usd,
        "base_extrinsic_usd": v0.extrinsic_usd,
        "delta_usd_per_1bbl_crack": float(delta),
        "gamma_usd_per_1bbl2": float(gamma),
        "vega_usd_per_1usd_vol": float(vega),
    }
