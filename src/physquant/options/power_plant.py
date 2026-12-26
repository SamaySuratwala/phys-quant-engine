"""CCGT Power-Plant Clean Spark-Spread Real-Option Valuation & Dispatch Engine.

Completes the physical energy real-options trinity alongside:
  - Natural Gas Storage LSMC + zero-drift forward delta hedge (``gas_storage.py``)
  - 3:2:1 Refinery Crack-Spread Swing Valuation (``refinery_crack.py``)

Implements:
  1. Closed-form Margrabe (1978) exchange-option benchmark for a single-hour spark
     spread option max(P - HR * G - C_var, 0) with exact analytical Greeks.
  2. Correlated two-factor mean-reverting Monte Carlo strip valuation across a full
     delivery year (365 daily blocks) with antithetic variates and Common Random Numbers
     (CRN) for low-variance Power Delta, Gas Delta, Cross-Gamma, and Correlation Vega.
  3. Dynamic-programming (Bellman) operational dispatch with start-up costs and
     carbon-cost sensitivity (clean spark spread: $/tCO2 * 0.37 tCO2/MWh for CCGT).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

CCGT_CO2_TONS_PER_MWH = 0.37  # EPA / EIA typical modern CCGT emission intensity


@dataclass(frozen=True)
class CCGTPlantSpec:
    """Physical and economic parameters of a Combined-Cycle Gas Turbine (CCGT) plant."""

    capacity_mw: float = 500.0
    heat_rate_mmbtu_mwh: float = 7.0
    variable_om_usd_mwh: float = 3.50
    startup_cost_usd: float = 18_000.0
    carbon_price_usd_tco2: float = 0.0
    co2_intensity_t_mwh: float = CCGT_CO2_TONS_PER_MWH
    hours_per_block: float = 16.0  # 5x16 / peak-block daily dispatch


def margrabe_spark_option(
    power_fwd: float,
    gas_fwd: float,
    *,
    heat_rate: float = 7.0,
    sigma_p: float = 0.55,
    sigma_g: float = 0.45,
    rho: float = 0.65,
    maturity_yr: float = 0.5,
    discount_rate: float = 0.045,
) -> dict[str, float]:
    """Closed-form Margrabe (1978) exchange option value for max(P_T - HR * G_T, 0).

    Exact analytical benchmark (zero strike/VOM) used both as a desk sanity check and
    for Monte Carlo convergence verification.
    """
    if maturity_yr <= 0.0:
        intrinsic = max(power_fwd - heat_rate * gas_fwd, 0.0)
        return {
            "price_usd_mwh": intrinsic,
            "delta_power": 1.0 if power_fwd > heat_rate * gas_fwd else 0.0,
            "delta_gas_mmbtu": -heat_rate if power_fwd > heat_rate * gas_fwd else 0.0,
            "sigma_spread": 0.0,
        }
    f_p = float(power_fwd)
    f_g_eff = float(heat_rate * gas_fwd)
    sigma_eff = math.sqrt(max(sigma_p**2 + sigma_g**2 - 2.0 * rho * sigma_p * sigma_g, 1e-12))
    sqrt_t = math.sqrt(maturity_yr)
    d1 = (math.log(f_p / f_g_eff) + 0.5 * sigma_eff**2 * maturity_yr) / (sigma_eff * sqrt_t)
    d2 = d1 - sigma_eff * sqrt_t
    df = math.exp(-discount_rate * maturity_yr)
    nd1 = float(norm.cdf(d1))
    nd2 = float(norm.cdf(d2))
    val = df * (f_p * nd1 - f_g_eff * nd2)
    return {
        "price_usd_mwh": float(val),
        "delta_power": float(df * nd1),
        "delta_gas_mmbtu": float(-df * heat_rate * nd2),
        "sigma_spread": float(sigma_eff),
    }


def _simulate_correlated_mr_paths(
    p0: float,
    g0: float,
    *,
    n_paths: int,
    n_days: int,
    kappa_p: float,
    kappa_g: float,
    sigma_p: float,
    sigma_g: float,
    rho: float,
    seed: int,
    seasonal_power_amp: float = 0.18,
    seasonal_gas_amp: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Antithetic two-factor correlated Ornstein-Uhlenbeck log-price simulation."""
    half = max(n_paths // 2, 1)
    rng = np.random.default_rng(seed)
    z1 = rng.standard_normal((half, n_days))
    z2_ind = rng.standard_normal((half, n_days))
    z2 = rho * z1 + math.sqrt(max(1.0 - rho**2, 0.0)) * z2_ind

    z1_all = np.vstack([z1, -z1])
    z2_all = np.vstack([z2, -z2])

    dt = 1.0 / 365.0
    m = z1_all.shape[0]
    t_grid = np.arange(1, n_days + 1, dtype=float) / 365.0

    # Seasonal forward curve anchor (summer peak power + winter peak gas)
    s_p = seasonal_power_amp * np.cos(2.0 * math.pi * (t_grid - 0.55))
    s_g = seasonal_gas_amp * np.cos(2.0 * math.pi * (t_grid - 0.05))

    x_p = np.zeros((m, n_days), dtype=float)
    x_g = np.zeros((m, n_days), dtype=float)

    ep = math.exp(-kappa_p * dt)
    eg = math.exp(-kappa_g * dt)
    sp_step = sigma_p * math.sqrt((1.0 - ep**2) / (2.0 * max(kappa_p, 1e-6)))
    sg_step = sigma_g * math.sqrt((1.0 - eg**2) / (2.0 * max(kappa_g, 1e-6)))

    xp_prev = np.zeros(m, dtype=float)
    xg_prev = np.zeros(m, dtype=float)
    for t in range(n_days):
        xp_prev = ep * xp_prev + sp_step * z1_all[:, t]
        xg_prev = eg * xg_prev + sg_step * z2_all[:, t]
        x_p[:, t] = xp_prev
        x_g[:, t] = xg_prev

    # Convexity-adjusted forward-consistent prices
    var_p = (sigma_p**2 / (2.0 * max(kappa_p, 1e-6))) * (1.0 - np.exp(-2.0 * kappa_p * t_grid))
    var_g = (sigma_g**2 / (2.0 * max(kappa_g, 1e-6))) * (1.0 - np.exp(-2.0 * kappa_g * t_grid))

    P = p0 * np.exp(s_p[None, :] + x_p - 0.5 * var_p[None, :])
    G = g0 * np.exp(s_g[None, :] + x_g - 0.5 * var_g[None, :])
    return P, G


def _bellman_dispatch_pv(
    payoff_usd: np.ndarray,
    startup_cost_usd: float,
    discount_factors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2-state (OFF=0, ON=1) backward Bellman DP per path with start-up switching cost."""
    n_paths, n_days = payoff_usd.shape
    v_off = np.zeros(n_paths, dtype=float)
    v_on = np.zeros(n_paths, dtype=float)
    on_days = np.zeros(n_paths, dtype=float)

    # Forward greedy-exact path value via backward induction (exact for deterministic-given-path hindsight
    # benchmark; we also return strip intrinsic & no-startup real-option value for clean comparison)
    for t in range(n_days - 1, -1, -1):
        df = float(discount_factors[t])
        cf = payoff_usd[:, t] * df
        sc = startup_cost_usd * df
        # If ON today: stay ON (collect cf) vs turn OFF (0)
        stay_on = cf + v_on
        turn_off = v_off
        new_on = np.maximum(stay_on, turn_off)
        # If OFF today: stay OFF vs start up (pay sc, collect cf)
        start_up = cf - sc + v_on
        new_off = np.maximum(v_off, start_up)
        on_days += (stay_on > turn_off).astype(float)
        v_on = new_on
        v_off = new_off
    return v_off, on_days / max(n_days, 1)


def value_ccgt_spark_real_option(
    spec: CCGTPlantSpec,
    *,
    power_fwd_usd_mwh: float = 48.0,
    gas_fwd_usd_mmbtu: float = 3.60,
    kappa_p: float = 6.0,
    kappa_g: float = 2.5,
    sigma_p: float = 0.65,
    sigma_g: float = 0.48,
    rho: float = 0.62,
    n_paths: int = 8_000,
    n_days: int = 365,
    discount_rate: float = 0.045,
    seed: int = 42,
) -> dict[str, float]:
    """Value a 1-year CCGT tolling / clean-spark-spread real option with CRN Greeks."""
    t_grid = np.arange(1, n_days + 1, dtype=float) / 365.0
    dfs = np.exp(-discount_rate * t_grid)
    mwh_per_block = spec.capacity_mw * spec.hours_per_block
    carbon_cost_mwh = spec.carbon_price_usd_tco2 * spec.co2_intensity_t_mwh
    non_fuel_cost_mwh = spec.variable_om_usd_mwh + carbon_cost_mwh

    def _eval(p0: float, g0: float, rho_val: float) -> tuple[float, float, float, float]:
        P, G = _simulate_correlated_mr_paths(
            p0,
            g0,
            n_paths=n_paths,
            n_days=n_days,
            kappa_p=kappa_p,
            kappa_g=kappa_g,
            sigma_p=sigma_p,
            sigma_g=sigma_g,
            rho=rho_val,
            seed=seed,
        )
        # Clean spark spread ($/MWh)
        css = P - spec.heat_rate_mmbtu_mwh * G - non_fuel_cost_mwh
        # Intrinsic strip (deterministic forward curve mean)
        p_mean = P.mean(axis=0)
        g_mean = G.mean(axis=0)
        intrinsic_daily = np.maximum(p_mean - spec.heat_rate_mmbtu_mwh * g_mean - non_fuel_cost_mwh, 0.0)
        intrinsic_pv = float(np.sum(intrinsic_daily * mwh_per_block * dfs))

        # Frictionless daily option strip (zero startup cost)
        strip_pv_paths = np.sum(np.maximum(css, 0.0) * mwh_per_block * dfs[None, :], axis=1)
        strip_pv = float(strip_pv_paths.mean())

        # Start-up constrained Bellman dispatch
        bellman_paths, cap_factor = _bellman_dispatch_pv(
            css * mwh_per_block,
            spec.startup_cost_usd,
            dfs,
        )
        return float(bellman_paths.mean()), strip_pv, intrinsic_pv, float(cap_factor.mean())

    base_pv, strip_pv, intrinsic_pv, mean_cf = _eval(power_fwd_usd_mwh, gas_fwd_usd_mmbtu, rho)

    # CRN finite-difference Greeks (same seed -> low variance)
    dp = max(0.02 * power_fwd_usd_mwh, 0.50)
    dg = max(0.02 * gas_fwd_usd_mmbtu, 0.05)
    drho = 0.05

    pv_p_up, _, _, _ = _eval(power_fwd_usd_mwh + dp, gas_fwd_usd_mmbtu, rho)
    pv_p_dn, _, _, _ = _eval(power_fwd_usd_mwh - dp, gas_fwd_usd_mmbtu, rho)
    pv_g_up, _, _, _ = _eval(power_fwd_usd_mwh, gas_fwd_usd_mmbtu + dg, rho)
    pv_g_dn, _, _, _ = _eval(power_fwd_usd_mwh, gas_fwd_usd_mmbtu - dg, rho)
    pv_rho_up, _, _, _ = _eval(power_fwd_usd_mwh, gas_fwd_usd_mmbtu, min(rho + drho, 0.98))
    pv_rho_dn, _, _, _ = _eval(power_fwd_usd_mwh, gas_fwd_usd_mmbtu, max(rho - drho, -0.98))

    delta_power = (pv_p_up - pv_p_dn) / (2.0 * dp)
    gamma_power = (pv_p_up - 2.0 * base_pv + pv_p_dn) / (dp**2)
    delta_gas = (pv_g_up - pv_g_dn) / (2.0 * dg)
    corr_vega_per_10pct = (pv_rho_up - pv_rho_dn) / (2.0 * drho) * 0.10

    extrinsic_pv = max(base_pv - intrinsic_pv, 0.0)
    startup_drag = max(strip_pv - base_pv, 0.0)
    return {
        "bellman_pv_usd": base_pv,
        "strip_pv_no_startup_usd": strip_pv,
        "intrinsic_pv_usd": intrinsic_pv,
        "extrinsic_pv_usd": extrinsic_pv,
        "extrinsic_share_pct": float(100.0 * extrinsic_pv / max(base_pv, 1e-6)),
        "startup_cost_drag_usd": startup_drag,
        "mean_capacity_factor_pct": float(mean_cf * 100.0),
        "delta_power_usd_per_mwh": float(delta_power),
        "gamma_power_usd_per_mwh2": float(gamma_power),
        "delta_gas_usd_per_mmbtu": float(delta_gas),
        "corr_vega_per_10pct_rho_usd": float(corr_vega_per_10pct),
        "carbon_cost_usd_mwh": float(carbon_cost_mwh),
    }
