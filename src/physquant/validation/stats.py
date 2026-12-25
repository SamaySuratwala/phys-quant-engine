"""Institutional anti-overfitting validation suite (beyond CQP Innovation Moat v3).

Implements:
  1. **Deflated Sharpe Ratio (DSR)** — Bailey & Lopez de Prado (2014), adjusting for
     skewness, excess kurtosis, track-record length, and multiple testing N.
  2. **Combinatorially Symmetric Cross-Validation (CSCV) / PBO** — Bailey, Borwein,
     Lopez de Prado & Zhu (2017): exact C(S, S/2) probability of backtest overfitting
     and IS-vs-OOS rank degradation slope.
  3. **Politis-Romano (1994) Stationary Block Bootstrap** & **White's (2000) Reality Check**
     for testing whether the best strategy among M genuinely beats zero/benchmark after
     full data-snooping adjustment.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.stats import kurtosis as sp_kurtosis
from scipy.stats import norm, skew

EULER_GAMMA = 0.5772156649015329


def annualized_sharpe(returns: np.ndarray, periods_per_year: float = 252.0) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < 2:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-15:
        return 0.0
    return float(np.mean(r) / sd * math.sqrt(periods_per_year))


def expected_max_sharpe(n_trials: int, var_sharpe: float) -> float:
    """Euler-Mascheroni approximation of E[max_{k=1..N} SR_k] under i.i.d. null."""
    if n_trials <= 1 or var_sharpe <= 0.0:
        return 0.0
    sd = math.sqrt(var_sharpe)
    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(sd * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe_ratio(
    returns: np.ndarray,
    *,
    n_trials: int,
    var_trial_sharpes: float | None = None,
    periods_per_year: float = 252.0,
) -> dict[str, float]:
    """Deflated Sharpe Ratio (non-annualized internal algebra matching Bailey & LdP 2014)."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    t = r.size
    if t < 10:
        return {"dsr": 0.0, "sr_ann": 0.0, "sr0_ann": 0.0, "skew": 0.0, "excess_kurt": 0.0}

    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-15:
        return {"dsr": 0.0, "sr_ann": 0.0, "sr0_ann": 0.0, "skew": 0.0, "excess_kurt": 0.0}

    sr = mu / sd
    g3 = float(skew(r, bias=False))
    # Fisher excess kurtosis (normal = 0); formula uses Pearson kurtosis g4 = excess + 3
    g4_pearson = float(sp_kurtosis(r, fisher=False, bias=False))

    var_sr = (var_trial_sharpes / periods_per_year) if var_trial_sharpes is not None else (1.0 / t)
    sr0 = expected_max_sharpe(n_trials, var_sr)

    denom_inner = 1.0 - g3 * sr + 0.25 * (g4_pearson - 1.0) * (sr**2)
    denom = math.sqrt(max(denom_inner, 1e-12))
    z = (sr - sr0) * math.sqrt(t - 1.0) / denom
    dsr = float(norm.cdf(z))
    return {
        "dsr": dsr,
        "sr_ann": float(sr * math.sqrt(periods_per_year)),
        "sr0_ann": float(sr0 * math.sqrt(periods_per_year)),
        "z_stat": float(z),
        "skew": g3,
        "kurtosis_pearson": g4_pearson,
        "n_obs": int(t),
    }


def cscv_pbo(
    strategy_returns: np.ndarray,
    *,
    n_blocks: int = 10,
    periods_per_year: float = 252.0,
) -> dict[str, float]:
    """Exact CSCV Probability of Backtest Overfitting across C(n_blocks, n_blocks/2) splits.

    ``strategy_returns`` shape: (T, M) where M >= 2 candidate configurations.
    """
    R = np.asarray(strategy_returns, dtype=float)
    if R.ndim != 2 or R.shape[1] < 2:
        raise ValueError("strategy_returns must have shape (T, M) with M >= 2")
    if n_blocks % 2 != 0 or n_blocks < 4:
        raise ValueError("n_blocks must be an even integer >= 4")

    T, M = R.shape
    block_len = T // n_blocks
    if block_len < 5:
        raise ValueError("Too few observations per CSCV block")

    R_trim = R[: block_len * n_blocks]
    blocks = R_trim.reshape(n_blocks, block_len, M)

    half = n_blocks // 2
    logits: list[float] = []
    is_best_sr: list[float] = []
    oos_best_sr: list[float] = []
    oos_loss_count = 0

    for comb in itertools.combinations(range(n_blocks), half):
        is_idx = np.array(comb, dtype=int)
        oos_mask = np.ones(n_blocks, dtype=bool)
        oos_mask[is_idx] = False
        oos_idx = np.nonzero(oos_mask)[0]

        R_is = blocks[is_idx].reshape(-1, M)
        R_oos = blocks[oos_idx].reshape(-1, M)

        sd_is = np.std(R_is, axis=0, ddof=1)
        sd_oos = np.std(R_oos, axis=0, ddof=1)
        sr_is = np.where(sd_is > 1e-15, np.mean(R_is, axis=0) / sd_is * math.sqrt(periods_per_year), -1e9)
        sr_oos = np.where(sd_oos > 1e-15, np.mean(R_oos, axis=0) / sd_oos * math.sqrt(periods_per_year), -1e9)

        n_star = int(np.argmax(sr_is))
        oos_val = float(sr_oos[n_star])
        is_best_sr.append(float(sr_is[n_star]))
        oos_best_sr.append(oos_val)

        # Relative rank w in (0, 1); clipped cleanly for logit
        rank = float(np.sum(sr_oos <= oos_val))
        w = float(np.clip(rank / (M + 1.0), 1e-6, 1.0 - 1e-6))
        lam = math.log(w / (1.0 - w))
        logits.append(lam)
        if lam <= 0.0:
            oos_loss_count += 1

    n_splits = len(logits)
    x = np.array(is_best_sr)
    y = np.array(oos_best_sr)
    slope = float(np.cov(x, y)[0, 1] / max(np.var(x, ddof=1), 1e-12)) if np.var(x) > 1e-12 else 0.0
    return {
        "pbo": float(oos_loss_count / n_splits),
        "n_splits": int(n_splits),
        "median_logit": float(np.median(logits)),
        "prob_oos_loss": float(np.mean(y < 0.0)),
        "degradation_slope": slope,
        "mean_is_sharpe": float(np.mean(x)),
        "mean_oos_sharpe": float(np.mean(y)),
    }


def stationary_bootstrap_indices(
    t: int,
    avg_block_len: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Politis-Romano (1994) stationary block bootstrap index draw of length T."""
    p = 1.0 / max(avg_block_len, 1.0)
    idx = np.empty(t, dtype=np.int64)
    idx[0] = int(rng.integers(0, t))
    u = rng.random(t)
    jumps = rng.integers(0, t, size=t)
    for i in range(1, t):
        if u[i] < p:
            idx[i] = jumps[i]
        else:
            idx[i] = (idx[i - 1] + 1) % t
    return idx


def whites_reality_check(
    excess_returns: np.ndarray,
    *,
    n_boot: int = 1_000,
    avg_block_len: float = 10.0,
    seed: int = 42,
) -> dict[str, float]:
    """White's (2000) Reality Check p-value for H0: max_k E[r_k] <= 0."""
    R = np.asarray(excess_returns, dtype=float)
    if R.ndim != 2:
        raise ValueError("excess_returns must have shape (T, M)")
    T, _ = R.shape
    means = np.mean(R, axis=0)
    centered = R - means[None, :]
    t_obs = math.sqrt(T) * float(np.max(means))

    rng = np.random.default_rng(seed)
    t_boot = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = stationary_bootstrap_indices(T, avg_block_len, rng)
        t_boot[b] = math.sqrt(T) * float(np.max(np.mean(centered[idx], axis=0)))

    p_val = float((np.sum(t_boot >= t_obs) + 1) / (n_boot + 1))
    return {
        "t_obs": float(t_obs),
        "p_value": p_val,
        "best_col_index": int(np.argmax(means)),
        "best_mean_daily": float(np.max(means)),
        "n_boot": int(n_boot),
    }
