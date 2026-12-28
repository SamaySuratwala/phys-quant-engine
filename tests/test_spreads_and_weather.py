"""Unit tests for physical spreads, causal 5Y storage Z-scores, CFTC crowding, and weather."""

from __future__ import annotations

import numpy as np
import pandas as pd

from physquant.models.spreads import (
    cftc_crowding_metrics,
    crack_spread_321,
    crack_spread_532,
    seasonal_5y_zscore,
)
from physquant.models.weather import causal_daily_dd_anomaly, classify_enso_regime


def test_crack_spread_exact_arithmetic() -> None:
    # WTI = $70/bbl, RBOB = $2.00/gal ($84/bbl), ULSD = $2.20/gal ($92.40/bbl)
    wti = pd.Series([70.0])
    rb = pd.Series([2.00])
    ho = pd.Series([2.20])
    # 3:2:1 = (2*84 + 92.40 - 210) / 3 = 50.40 / 3 = 16.80
    assert np.isclose(crack_spread_321(wti, rb, ho).iloc[0], 16.80)
    # 5:3:2 = (3*84 + 2*92.40 - 350) / 5 = 86.80 / 5 = 17.36
    assert np.isclose(crack_spread_532(wti, rb, ho).iloc[0], 17.36)


def test_seasonal_5y_zscore_is_strictly_causal() -> None:
    # Build 8 years of identical weekly storage curves, then spike year 2026 massively
    dates = pd.date_range("2018-01-05", periods=8 * 52, freq="7D")
    vals = 2500.0 + 500.0 * np.sin(2.0 * np.pi * np.arange(len(dates)) / 52.0)
    df1 = pd.DataFrame({"d": dates, "s": vals})
    df2 = df1.copy()
    # Mutate ONLY future year 2025 — past 2023 Z-scores MUST be bit-for-bit identical!
    df2.loc[df2["d"] >= "2025-01-01", "s"] += 9999.0

    z1 = seasonal_5y_zscore(df1, "d", "s")
    z2 = seasonal_5y_zscore(df2, "d", "s")
    past = z1["d"] < "2025-01-01"
    np.testing.assert_allclose(
        z1.loc[past, "z_5y"].to_numpy(),
        z2.loc[past, "z_5y"].to_numpy(),
        equal_nan=True,
    )


def test_cftc_crowding_and_weather_causality() -> None:
    df = pd.DataFrame(
        {
            "m_money_long": np.linspace(100, 200, 80),
            "m_money_short": np.linspace(120, 60, 80),
            "prod_merc_long": np.full(80, 150.0),
            "prod_merc_short": np.full(80, 250.0),
            "open_interest": np.full(80, 1000.0),
        }
    )
    out = cftc_crowding_metrics(df, lookback_weeks=52, min_periods=20)
    assert np.isclose(out["mm_cot_index_100"].iloc[-1], 100.0)
    assert out["prod_net_pct_oi"].iloc[-1] < 0.0

    # Weather causal anomaly ignores future extreme cold wave
    d_w = pd.date_range("2015-01-01", periods=8 * 365, freq="D")
    rng = np.random.default_rng(5)
    hdd = np.maximum(0.0, 20.0 + 18.0 * np.cos(2.0 * np.pi * d_w.day_of_year / 365.0) + rng.normal(0, 3, len(d_w)))
    w1 = pd.DataFrame({"d": d_w, "hdd": hdd})
    w2 = w1.copy()
    w2.loc[w2["d"] >= "2022-01-01", "hdd"] += 100.0
    a1 = causal_daily_dd_anomaly(w1, "d", "hdd", normal_years=5, min_years=3)
    a2 = causal_daily_dd_anomaly(w2, "d", "hdd", normal_years=5, min_years=3)
    m = a1["d"] < "2022-01-01"
    np.testing.assert_allclose(a1.loc[m, "anomaly"].to_numpy(), a2.loc[m, "anomaly"].to_numpy(), equal_nan=True)

    assert list(classify_enso_regime(pd.Series([-1.0, 0.0, 0.8]))) == ["la_nina", "neutral", "el_nino"]
