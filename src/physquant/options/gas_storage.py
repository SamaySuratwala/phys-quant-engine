"""Boogert-de Jong (2008) Longstaff-Schwartz Monte Carlo (LSMC) Gas Storage Valuer.

Separates:
  - **Intrinsic value** (deterministic DP along the initial forward curve F(0, t)),
  - **Total real-option value** (unbiased out-of-sample LSMC forward pass using fitted
    continuation regressions from an independent training batch — eliminating LSMC
    in-sample upward bias!),
  - **Extrinsic value** = Total - Intrinsic (pure volatility & mean-reversion optionality).

Models realistic physical salt-cavern vs. depleted-reservoir ratchet deliverability curves,
compressor fuel loss (shrinkage), variable injection/withdrawal fees, and terminal penalties.
Numba accelerates the discrete-inventory backward-induction and forward-dispatch kernels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass(frozen=True)
class GasStorageSpec:
    name: str
    v_min: float = 0.0  # MMBtu
    v_max: float = 1_000_000.0  # Working gas capacity (MMBtu)
    v_init: float = 0.0
    v_terminal_target: float = 0.0
    terminal_penalty_per_mmbtu: float = 10.0
    # Base daily cycling limits (MMBtu/day)
    base_inj_max: float = 20_000.0  # Salt cavern ~50d fill; depleted reservoir ~150d fill
    base_wdr_max: float = 50_000.0  # Salt cavern ~20d empty; depleted reservoir ~100d empty
    # Physical ratchet slopes: capacity scales linearly with pressure state
    inj_ratchet_min_frac: float = 0.40  # at V_max, high back-pressure cuts injection rate to 40%
    wdr_ratchet_min_frac: float = 0.35  # at V_min, low pressure cuts withdrawal rate to 35%
    # Economics
    fuel_loss_inj: float = 0.01  # 1.0% compressor burn on injection
    fuel_loss_wdr: float = 0.005  # 0.5% loss on withdrawal
    fee_inj: float = 0.02  # $/MMBtu variable injection fee
    fee_wdr: float = 0.02  # $/MMBtu variable withdrawal fee
    rate: float = 0.04  # annual risk-free discount rate


def salt_cavern_preset(name: str = "Gulf Coast Salt Cavern") -> GasStorageSpec:
    """High-deliverability salt cavern (~50d inject, ~20d withdraw)."""
    return GasStorageSpec(name=name, base_inj_max=20_000.0, base_wdr_max=50_000.0)


def depleted_reservoir_preset(name: str = "Appalachia Depleted Reservoir") -> GasStorageSpec:
    """Slow seasonal depleted reservoir (~150d inject, ~100d withdraw)."""
    return GasStorageSpec(
        name=name,
        base_inj_max=6_667.0,
        base_wdr_max=10_000.0,
        inj_ratchet_min_frac=0.50,
        wdr_ratchet_min_frac=0.30,
        fuel_loss_inj=0.015,
        fuel_loss_wdr=0.008,
    )


def simulate_seasonal_ou_spot(
    forward_curve: np.ndarray,
    *,
    kappa: float = 4.0,
    sigma: float = 0.65,
    dt: float = 1.0 / 365.0,
    n_paths: int = 20_000,
    seed: int = 42,
    antithetic: bool = True,
) -> np.ndarray:
    """Simulate risk-neutral seasonal OU log-spot calibrated EXACTLY to E[S_t] = F(0, t).

    ln S_t = ln F(0, t) - 0.5 * Var(X_t) + X_t, where dX_t = -kappa X_t dt + sigma dW_t.
    Guarantees martingale calibration at every step t in the initial forward curve.
    """
    fwd = np.asarray(forward_curve, dtype=float)
    n_steps = fwd.size
    if np.any(fwd <= 0):
        raise ValueError("forward_curve must be strictly positive")

    rng = np.random.default_rng(seed)
    half = (n_paths + 1) // 2 if antithetic else n_paths
    z = rng.standard_normal((n_steps - 1, half))
    if antithetic:
        z = np.concatenate([z, -z], axis=1)[:, :n_paths]

    phi = np.exp(-kappa * dt)
    step_std = sigma * np.sqrt((1.0 - np.exp(-2.0 * kappa * dt)) / (2.0 * kappa))

    paths = np.empty((n_steps, n_paths), dtype=float)
    x = np.zeros(n_paths, dtype=float)
    paths[0] = fwd[0]
    for t in range(1, n_steps):
        x = phi * x + step_std * z[t - 1]
        var_x = (sigma**2 / (2.0 * kappa)) * (1.0 - np.exp(-2.0 * kappa * t * dt))
        paths[t] = fwd[t] * np.exp(x - 0.5 * var_x)
    return paths


@njit(cache=True)
def _inj_limit(frac: float, base_inj: float, min_frac: float) -> float:
    return base_inj * (1.0 - (1.0 - min_frac) * frac)


@njit(cache=True)
def _wdr_limit(frac: float, base_wdr: float, min_frac: float) -> float:
    return base_wdr * (min_frac + (1.0 - min_frac) * frac)


@njit(cache=True)
def _terminal_value_vec(v: float, target: float, penalty: float, s_term: np.ndarray) -> np.ndarray:
    diff = v - target
    if abs(diff) <= 1e-9:
        return np.zeros_like(s_term)
    # Short gas at expiry must buy at spot + penalty; excess gas valued at salvage minus penalty
    if diff < 0.0:
        return diff * (s_term + penalty)  # negative cost
    return np.full_like(s_term, -abs(diff) * penalty)


@njit(cache=True)
def _step_cashflow_scalar(
    s: float,
    dv: float,
    fuel_inj: float,
    fuel_wdr: float,
    fee_inj: float,
    fee_wdr: float,
) -> float:
    """Cashflow for moving inventory by ``dv = v_next - v`` (MMBtu net inside cavern)."""
    if dv > 0.0:
        gross_buy = dv / (1.0 - fuel_inj)
        return -gross_buy * (s + fee_inj)
    if dv < 0.0:
        gross_wdr = -dv
        delivered = gross_wdr * (1.0 - fuel_wdr)
        return delivered * s - gross_wdr * fee_wdr
    return 0.0


@njit(cache=True)
def _basis_features(s: np.ndarray, scale: float) -> np.ndarray:
    """Degree-3 scaled polynomial basis [1, x, x^2, x^3] with numerical stabilization."""
    n = s.size
    X = np.empty((n, 4), dtype=np.float64)
    for i in range(n):
        x = (s[i] / scale) - 1.0
        X[i, 0] = 1.0
        X[i, 1] = x
        X[i, 2] = x * x
        X[i, 3] = x * x * x
    return X


@njit(cache=True)
def _interp_1d_uniform(grid: np.ndarray, vals: np.ndarray, x: float) -> float:
    """Fast O(1) linear interpolation on a uniform ascending inventory grid."""
    n = grid.size
    if x <= grid[0]:
        return vals[0]
    if x >= grid[n - 1]:
        return vals[n - 1]
    step = grid[1] - grid[0]
    pos = (x - grid[0]) / step
    idx = int(pos)
    if idx >= n - 1:
        return vals[n - 1]
    w = pos - idx
    return (1.0 - w) * vals[idx] + w * vals[idx + 1]


@njit(cache=True)
def _intrinsic_dp_kernel(
    fwd: np.ndarray,
    grid: np.ndarray,
    v_min: float,
    v_max: float,
    v_target: float,
    penalty: float,
    base_inj: float,
    base_wdr: float,
    inj_min_frac: float,
    wdr_min_frac: float,
    fuel_inj: float,
    fuel_wdr: float,
    fee_inj: float,
    fee_wdr: float,
    df: float,
) -> np.ndarray:
    """Continuous-control DP with linear continuation interpolation (exact bang-bang bounds)."""
    n_steps = fwd.size
    n_grid = grid.size
    span = max(v_max - v_min, 1e-12)
    V_next = np.empty(n_grid, dtype=np.float64)
    for i in range(n_grid):
        diff = grid[i] - v_target
        if diff < -1e-9:
            V_next[i] = diff * (fwd[n_steps - 1] + penalty)
        elif diff > 1e-9:
            V_next[i] = -diff * penalty
        else:
            V_next[i] = 0.0

    V_cur = np.empty(n_grid, dtype=np.float64)
    for t in range(n_steps - 2, -1, -1):
        s = fwd[t]
        for i in range(n_grid):
            v = grid[i]
            frac = (v - v_min) / span
            max_dv_inj = _inj_limit(frac, base_inj, inj_min_frac) * (1.0 - fuel_inj)
            max_dv_wdr = _wdr_limit(frac, base_wdr, wdr_min_frac)
            v_lo = max(v_min, v - max_dv_wdr)
            v_hi = min(v_max, v + max_dv_inj)

            # Evaluate bang-bang endpoints + hold (v) + 2 interior fractions (exact for piecewise-linear V)
            best = -1e30
            cands = (v_lo, 0.5 * (v_lo + v), v, 0.5 * (v + v_hi), v_hi)
            for k in range(5):
                v_nxt = cands[k]
                dv = v_nxt - v
                cf = _step_cashflow_scalar(s, dv, fuel_inj, fuel_wdr, fee_inj, fee_wdr)
                val = cf + df * _interp_1d_uniform(grid, V_next, v_nxt)
                if val > best:
                    best = val
            V_cur[i] = best
        for i in range(n_grid):
            V_next[i] = V_cur[i]
    return V_next


def _solve_beta(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ridge-stabilized least squares for LSMC continuation regression."""
    XtX = X.T @ X
    XtX[np.diag_indices(XtX.shape[0])] += 1e-8
    return np.linalg.solve(XtX, X.T @ y)


def value_intrinsic_dp(
    spec: GasStorageSpec,
    forward_curve: np.ndarray,
    *,
    n_grid: int = 41,
    dt: float = 1.0 / 365.0,
) -> float:
    """Exact deterministic dynamic program along the initial forward curve F(0, t)."""
    fwd = np.asarray(forward_curve, dtype=np.float64)
    grid = np.linspace(spec.v_min, spec.v_max, n_grid, dtype=np.float64)
    df = float(np.exp(-spec.rate * dt))
    v0 = _intrinsic_dp_kernel(
        fwd,
        grid,
        spec.v_min,
        spec.v_max,
        spec.v_terminal_target,
        spec.terminal_penalty_per_mmbtu,
        spec.base_inj_max,
        spec.base_wdr_max,
        spec.inj_ratchet_min_frac,
        spec.wdr_ratchet_min_frac,
        spec.fuel_loss_inj,
        spec.fuel_loss_wdr,
        spec.fee_inj,
        spec.fee_wdr,
        df,
    )
    return float(np.interp(spec.v_init, grid, v0))


@dataclass
class GasStorageValuation:
    name: str
    intrinsic_value: float
    total_value_oos: float
    total_value_se: float
    extrinsic_value: float
    extrinsic_share: float
    mean_final_inventory: float
    n_train_paths: int
    n_eval_paths: int
    n_steps: int
    n_grid: int


def _interp_continuation_batch(
    grid: np.ndarray,
    cont_all: np.ndarray,
    v_target: float,
) -> np.ndarray:
    """Vectorized linear interpolation of continuation value across uniform inventory grid.

    ``cont_all`` has shape (n_grid, n_paths) or (n_paths, n_grid) — here (n_paths, n_grid).
    """
    n_grid = grid.size
    if v_target <= grid[0]:
        return cont_all[:, 0]
    if v_target >= grid[n_grid - 1]:
        return cont_all[:, n_grid - 1]
    step = grid[1] - grid[0]
    pos = (v_target - grid[0]) / step
    idx = int(pos)
    if idx >= n_grid - 1:
        return cont_all[:, n_grid - 1]
    w = pos - idx
    return (1.0 - w) * cont_all[:, idx] + w * cont_all[:, idx + 1]


def _interp_value_batch(
    grid: np.ndarray,
    V_next: np.ndarray,
    v_target: float,
) -> np.ndarray:
    """Linear interpolation of realized future value matrix V_next (n_grid, n_paths)."""
    n_grid = grid.size
    if v_target <= grid[0]:
        return V_next[0]
    if v_target >= grid[n_grid - 1]:
        return V_next[n_grid - 1]
    step = grid[1] - grid[0]
    pos = (v_target - grid[0]) / step
    idx = int(pos)
    if idx >= n_grid - 1:
        return V_next[n_grid - 1]
    w = pos - idx
    return (1.0 - w) * V_next[idx] + w * V_next[idx + 1]


def value_gas_storage_lsmc(
    spec: GasStorageSpec,
    forward_curve: np.ndarray,
    *,
    kappa: float = 4.0,
    sigma: float = 0.65,
    n_paths: int = 10_000,
    n_grid: int = 21,
    dt: float = 1.0 / 365.0,
    seed: int = 42,
) -> GasStorageValuation:
    """Two-pass unbiased LSMC valuation with continuous bang-bang ratchet bounds.

    Training batch fits polynomial continuation regressions ``betas[t, j]`` at each grid
    node ``j``; independent evaluation batch runs optimal forward dispatch with continuous
    inventory tracking (eliminating both LSMC in-sample upward bias and coarse-grid lockup!).
    """
    fwd = np.asarray(forward_curve, dtype=float)
    n_steps = fwd.size
    grid = np.linspace(spec.v_min, spec.v_max, n_grid)
    span = max(spec.v_max - spec.v_min, 1e-12)
    df = np.exp(-spec.rate * dt)

    intrinsic = value_intrinsic_dp(spec, fwd, n_grid=max(n_grid, 41), dt=dt)

    n_train = max(n_paths // 2, 200)
    n_eval = max(n_paths - n_train, 200)

    train_spot = simulate_seasonal_ou_spot(fwd, kappa=kappa, sigma=sigma, dt=dt, n_paths=n_train, seed=seed)
    eval_spot = simulate_seasonal_ou_spot(fwd, kappa=kappa, sigma=sigma, dt=dt, n_paths=n_eval, seed=seed + 10_000)

    # Precompute continuous feasible targets (max withdraw, hold, max inject) per grid node
    node_cands: list[tuple[float, float, float]] = []
    for v in grid:
        frac = (v - spec.v_min) / span
        max_dv_inj = float(_inj_limit(frac, spec.base_inj_max, spec.inj_ratchet_min_frac)) * (1.0 - spec.fuel_loss_inj)
        max_dv_wdr = float(_wdr_limit(frac, spec.base_wdr_max, spec.wdr_ratchet_min_frac))
        v_lo = max(spec.v_min, float(v) - max_dv_wdr)
        v_hi = min(spec.v_max, float(v) + max_dv_inj)
        node_cands.append((v_lo, float(v), v_hi))

    betas = np.zeros((n_steps - 1, n_grid, 4), dtype=float)

    V_next = np.empty((n_grid, n_train), dtype=float)
    s_term = train_spot[-1]
    for j, v in enumerate(grid):
        V_next[j] = _terminal_value_vec(v, spec.v_terminal_target, spec.terminal_penalty_per_mmbtu, s_term)

    for t in range(n_steps - 2, -1, -1):
        s_t = train_spot[t]
        scale = max(float(fwd[t]), 1e-4)
        X = _basis_features(s_t, scale)

        cont = np.empty((n_train, n_grid), dtype=float)
        for j in range(n_grid):
            y = df * V_next[j]
            beta = _solve_beta(X, y)
            betas[t, j] = beta
            cont[:, j] = X @ beta

        V_cur = np.empty((n_grid, n_train), dtype=float)
        for i in range(n_grid):
            v = float(grid[i])
            best_score = np.full(n_train, -1e30, dtype=float)
            best_realized = np.zeros(n_train, dtype=float)
            for v_nxt in node_cands[i]:
                dv = v_nxt - v
                if dv > 1e-9:
                    cf = -(dv / (1.0 - spec.fuel_loss_inj)) * (s_t + spec.fee_inj)
                elif dv < -1e-9:
                    cf = (-dv * (1.0 - spec.fuel_loss_wdr)) * s_t - (-dv) * spec.fee_wdr
                else:
                    cf = np.zeros(n_train, dtype=float)
                score = cf + _interp_continuation_batch(grid, cont, v_nxt)
                better = score > best_score
                if np.any(better):
                    best_score[better] = score[better]
                    v_fut = _interp_value_batch(grid, V_next, v_nxt)
                    best_realized[better] = cf[better] + df * v_fut[better]
            V_cur[i] = best_realized
        V_next = V_cur

    # Independent out-of-sample forward dispatch pass with continuous inventory!
    v_state = np.full(n_eval, spec.v_init, dtype=float)
    pv = np.zeros(n_eval, dtype=float)
    step_g = grid[1] - grid[0]

    for t in range(n_steps - 1):
        s_t = eval_spot[t]
        scale = max(float(fwd[t]), 1e-4)
        X = _basis_features(s_t, scale)
        disc = np.exp(-spec.rate * t * dt)
        cont_all = X @ betas[t].T  # (n_eval, n_grid)

        frac = (v_state - spec.v_min) / span
        max_dv_inj = spec.base_inj_max * (1.0 - (1.0 - spec.inj_ratchet_min_frac) * frac) * (1.0 - spec.fuel_loss_inj)
        max_dv_wdr = spec.base_wdr_max * (spec.wdr_ratchet_min_frac + (1.0 - spec.wdr_ratchet_min_frac) * frac)
        v_lo = np.maximum(spec.v_min, v_state - max_dv_wdr)
        v_hi = np.minimum(spec.v_max, v_state + max_dv_inj)

        best_score = np.full(n_eval, -1e30, dtype=float)
        best_cf = np.zeros(n_eval, dtype=float)
        best_v = v_state.copy()

        for v_nxt in (v_lo, v_state, v_hi):
            dv = v_nxt - v_state
            cf = np.where(
                dv > 1e-9,
                -(dv / (1.0 - spec.fuel_loss_inj)) * (s_t + spec.fee_inj),
                np.where(dv < -1e-9, (-dv * (1.0 - spec.fuel_loss_wdr)) * s_t - (-dv) * spec.fee_wdr, 0.0),
            )
            pos = np.clip((v_nxt - grid[0]) / step_g, 0.0, n_grid - 1 - 1e-9)
            idx = pos.astype(np.int64)
            w = pos - idx
            rows = np.arange(n_eval)
            c_est = (1.0 - w) * cont_all[rows, idx] + w * cont_all[rows, idx + 1]
            score = cf + c_est
            better = score > best_score
            if np.any(better):
                best_score[better] = score[better]
                best_cf[better] = cf[better]
                best_v[better] = v_nxt[better]

        pv += disc * best_cf
        v_state = best_v

    disc_T = np.exp(-spec.rate * (n_steps - 1) * dt)
    s_end = eval_spot[-1]
    diff = v_state - spec.v_terminal_target
    term_cf = np.where(
        diff < -1e-9,
        diff * (s_end + spec.terminal_penalty_per_mmbtu),
        np.where(diff > 1e-9, -diff * spec.terminal_penalty_per_mmbtu, 0.0),
    )
    pv += disc_T * term_cf

    total_oos = float(np.mean(pv))
    se_oos = float(np.std(pv, ddof=1) / np.sqrt(n_eval))
    extrinsic = total_oos - intrinsic
    return GasStorageValuation(
        name=spec.name,
        intrinsic_value=intrinsic,
        total_value_oos=total_oos,
        total_value_se=se_oos,
        extrinsic_value=extrinsic,
        extrinsic_share=float(extrinsic / total_oos) if abs(total_oos) > 1e-9 else 0.0,
        mean_final_inventory=float(np.mean(v_state)),
        n_train_paths=n_train,
        n_eval_paths=n_eval,
        n_steps=n_steps,
        n_grid=n_grid,
    )
