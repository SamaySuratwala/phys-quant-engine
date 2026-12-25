"""Unit tests for switching-cost refinery crack swing real options and systematic portfolio."""

from __future__ import annotations

import numpy as np
import pandas as pd

from physquant.options.refinery_crack import (
    RefinerySpec,
    refinery_greeks_crn,
    value_refinery_crack_swing,
)
from physquant.portfolio.engine import (
    optimize_cvar95_weights,
    safe_daily_pct_returns,
    vol_target_backtest,
)


def test_refinery_crack_swing_extrinsic_and_crn_greeks() -> None:
    spec = RefinerySpec(op_cost_per_bbl=12.0, fixed_cost_per_day=250_000.0)
    # Near operating breakeven ($14/bbl crack): optionality should be strongly positive!
    fwd = np.full(91, 14.0)
    res = value_refinery_crack_swing(spec, fwd, kappa=3.0, sigma_usd=18.0, n_paths=2_000, seed=5)
    assert res.total_oos_usd > res.intrinsic_usd
    assert 0.0 <= res.mean_utilization <= 1.0

    greeks = refinery_greeks_crn(spec, fwd, kappa=3.0, sigma_usd=18.0, n_paths=2_000, seed=5)
    # Higher crack raises refinery value (Delta > 0); higher vol raises option value (Vega > 0)
    assert greeks["delta_usd_per_1bbl_crack"] > 0.0
    assert greeks["vega_usd_per_1usd_vol"] > 0.0


def test_negative_oil_returns_finite_and_backtest_is_strictly_causal() -> None:
    dates = pd.date_range("2020-04-01", periods=25, freq="B")
    prices = np.full(25, 22.0)
    prices[13] = -37.63  # Historical 2020-04-20 CL=F negative settlement!
    prices[14] = 10.01
    df_px = pd.DataFrame({"CL=F": prices}, index=dates)
    rets = safe_daily_pct_returns(df_px)
    assert np.all(np.isfinite(rets["CL=F"].iloc[1:].to_numpy()))
    assert rets["CL=F"].iloc[13] < -0.5

    # Anti-lookahead mutation test on vol_target_backtest
    rng = np.random.default_rng(1)
    d_bt = pd.date_range("2020-01-01", periods=150, freq="B")
    r = pd.Series(rng.normal(0.0, 0.015, 150), index=d_bt)
    sig1 = pd.Series(rng.choice([-1.0, 0.0, 1.0], 150), index=d_bt)
    sig2 = sig1.copy()
    sig2.iloc[-5:] = -sig2.iloc[-5:]
    r2 = r.copy()
    r2.iloc[-5:] = 0.5

    bt1 = vol_target_backtest(sig1, r)
    bt2 = vol_target_backtest(sig2, r2)
    # Everything strictly BEFORE last 5 days must be bit-for-bit identical!
    np.testing.assert_allclose(
        bt1["net_excess"].iloc[:-5].to_numpy(),
        bt2["net_excess"].iloc[:-5].to_numpy(),
    )


def test_cvar95_lp_returns_valid_simplex_weights() -> None:
    rng = np.random.default_rng(19)
    # 3 strategies: col 0 is calm, col 1 has massive left tail crashes, col 2 calm
    R = rng.normal(0.0005, 0.01, size=(252, 3))
    R[::15, 1] = -0.10
    w = optimize_cvar95_weights(R, alpha=0.95, max_weight=0.60)
    assert np.isclose(np.sum(w), 1.0, atol=1e-6)
    assert np.all(w >= -1e-8) and np.all(w <= 0.60 + 1e-6)
    # Optimizer should drastically underweight the crash-prone sleeve!
    assert w[1] < w[0] and w[1] < w[2]
