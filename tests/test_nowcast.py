"""Unit tests for strictly causal expanding-window nowcasting and Mondrian conformal PIs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from physquant.models.nowcast import run_expanding_nowcast


def test_expanding_nowcast_is_strictly_causal_and_mondrian_adapts_width() -> None:
    rng = np.random.default_rng(7)
    n = 320
    dates = pd.date_range("2018-01-05", periods=n, freq="7D")
    hdd = np.maximum(0.0, 20.0 + 18.0 * np.cos(2.0 * np.pi * dates.day_of_year / 365.0) + rng.normal(0, 4, n))
    cdd = np.maximum(0.0, 10.0 - 10.0 * np.cos(2.0 * np.pi * dates.day_of_year / 365.0) + rng.normal(0, 2, n))
    season = np.where(dates.month.isin([11, 12, 1, 2, 3]), "withdrawal", "injection")
    # Heteroscedastic physical gas storage: winter withdrawal noise = 3x summer injection noise!
    noise = np.where(season == "withdrawal", rng.normal(0, 24.0, n), rng.normal(0, 8.0, n))
    y = 75.0 - 4.5 * hdd + 1.8 * cdd + noise

    panel = pd.DataFrame(
        {
            "date": dates,
            "y": y,
            "hdd": hdd,
            "cdd": cdd,
            "season_group": season,
            "naive": np.zeros(n),
        }
    )

    res = run_expanding_nowcast(
        panel,
        date_col="date",
        target_col="y",
        linear_cols=["hdd", "cdd"],
        rich_cols=["hdd", "cdd"],
        regime_col="season_group",
        naive_col="naive",
        min_train=100,
        calib_window=104,
        alpha=0.10,
        retrain_every=4,
    )
    assert res.scorecard["PhysicalBalanceOLS"]["r2"] > 0.70
    # Mondrian withdrawal interval must be strictly wider than injection interval!
    hw_w = res.conformal_summary["mondrian_pi_withdrawal"]["mean_half_width"]
    hw_i = res.conformal_summary["mondrian_pi_injection"]["mean_half_width"]
    assert hw_w > hw_i * 1.5
    # Marginal coverage should sit close to nominal 90%
    cov_all = res.conformal_summary["mondrian_pi_all"]["coverage"]
    assert 0.80 <= cov_all <= 0.98

    # Anti-lookahead mutation test: spike final 10 observations -> earlier predictions identical!
    panel_mut = panel.copy()
    panel_mut.loc[panel_mut.index[-10:], "y"] += 5000.0
    res_mut = run_expanding_nowcast(
        panel_mut,
        date_col="date",
        target_col="y",
        linear_cols=["hdd", "cdd"],
        rich_cols=["hdd", "cdd"],
        regime_col="season_group",
        naive_col="naive",
        min_train=100,
        calib_window=104,
        alpha=0.10,
        retrain_every=4,
    )
    np.testing.assert_allclose(
        res.predictions["PhysicalBalanceOLS"].iloc[:-10].to_numpy(),
        res_mut.predictions["PhysicalBalanceOLS"].iloc[:-10].to_numpy(),
        equal_nan=True,
    )
