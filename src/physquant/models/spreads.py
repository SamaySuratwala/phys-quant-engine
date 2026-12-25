"""Physical commodity spread, seasonal storage Z-score, and CFTC crowding analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def crack_spread_321(
    wti_bbl: pd.Series,
    rbob_gal: pd.Series,
    ulsd_gal: pd.Series,
) -> pd.Series:
    """Exact NYMEX 3:2:1 crack spread ($/bbl of crude processed).

    3 bbl crude -> 2 bbl gasoline + 1 bbl ULSD (42 US gal/bbl).
    """
    return (2.0 * 42.0 * rbob_gal + 42.0 * ulsd_gal - 3.0 * wti_bbl) / 3.0


def crack_spread_532(
    wti_bbl: pd.Series,
    rbob_gal: pd.Series,
    ulsd_gal: pd.Series,
) -> pd.Series:
    """Exact 5:3:2 refinery crack spread ($/bbl)."""
    return (3.0 * 42.0 * rbob_gal + 2.0 * 42.0 * ulsd_gal - 5.0 * wti_bbl) / 5.0


def seasonal_5y_zscore(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    *,
    window_years: int = 5,
    min_years: int = 3,
    band_weeks: int = 1,
    min_obs: int = 1,
) -> pd.DataFrame:
    """Strictly causal (expanding/rolling past-only!) 5-year seasonal storage Z-score.

    For each week ``t`` in week-of-year ``w``, compares ``value[t]`` ONLY against strictly
    prior years ``[year-window_years, year-1]`` within ``+-band_weeks`` of ``w`` (never peeking
    at future years' same-week readings!).
    """
    out = df[[date_col, value_col]].copy().sort_values(date_col).reset_index(drop=True)
    dt = pd.to_datetime(out[date_col])
    out["year"] = dt.dt.year
    out["woy"] = dt.dt.isocalendar().week.astype(int).clip(upper=52)

    vals = out[value_col].to_numpy(dtype=float)
    yrs = out["year"].to_numpy(dtype=int)
    woys = out["woy"].to_numpy(dtype=int)

    n = len(out)
    mean_5y = np.full(n, np.nan, dtype=float)
    std_5y = np.full(n, np.nan, dtype=float)
    z_5y = np.full(n, np.nan, dtype=float)
    diff_5y = np.full(n, np.nan, dtype=float)
    min_5y = np.full(n, np.nan, dtype=float)
    max_5y = np.full(n, np.nan, dtype=float)

    for i in range(n):
        yr = yrs[i]
        w = woys[i]
        lo_yr = yr - window_years
        # Circular week distance across year boundary (e.g. week 52 vs week 1)
        wdist = np.minimum(np.abs(woys - w), 52 - np.abs(woys - w))
        mask = (yrs >= lo_yr) & (yrs < yr) & (wdist <= band_weeks) & np.isfinite(vals)
        ref = vals[mask]
        distinct_yrs = np.unique(yrs[mask]).size
        if distinct_yrs >= min_years and ref.size >= min_obs and np.isfinite(vals[i]):
            mu = float(np.mean(ref))
            sd = float(np.std(ref, ddof=1)) if ref.size > 1 else np.nan
            mean_5y[i] = mu
            std_5y[i] = sd
            diff_5y[i] = vals[i] - mu
            min_5y[i] = float(np.min(ref))
            max_5y[i] = float(np.max(ref))
            if sd and sd > 1e-12:
                z_5y[i] = (vals[i] - mu) / sd

    out["mean_5y"] = mean_5y
    out["std_5y"] = std_5y
    out["diff_5y"] = diff_5y
    out["min_5y"] = min_5y
    out["max_5y"] = max_5y
    out["z_5y"] = z_5y
    return out


def cftc_crowding_metrics(
    df: pd.DataFrame,
    *,
    lookback_weeks: int = 156,
    min_periods: int = 52,
) -> pd.DataFrame:
    """Compute causal CFTC Managed Money Net % OI, Producer Hedging %, and 3Y Crowding Index.

    Strictly uses only past rows up to and including row ``t`` (zero lookahead).
    Requires columns: ``m_money_long``, ``m_money_short``, ``prod_merc_long``,
    ``prod_merc_short``, ``open_interest``.
    """
    out = df.copy()
    oi = out["open_interest"].replace(0.0, np.nan)
    out["mm_net"] = out["m_money_long"] - out["m_money_short"]
    out["mm_net_pct_oi"] = out["mm_net"] / oi * 100.0
    out["prod_net"] = out["prod_merc_long"] - out["prod_merc_short"]
    out["prod_net_pct_oi"] = out["prod_net"] / oi * 100.0

    roll_min = out["mm_net_pct_oi"].rolling(lookback_weeks, min_periods=min_periods).min()
    roll_max = out["mm_net_pct_oi"].rolling(lookback_weeks, min_periods=min_periods).max()
    roll_mu = out["mm_net_pct_oi"].rolling(lookback_weeks, min_periods=min_periods).mean()
    roll_sd = out["mm_net_pct_oi"].rolling(lookback_weeks, min_periods=min_periods).std(ddof=1)

    denom = (roll_max - roll_min).replace(0.0, np.nan)
    out["mm_cot_index_100"] = (out["mm_net_pct_oi"] - roll_min) / denom * 100.0
    out["mm_zscore_3y"] = (out["mm_net_pct_oi"] - roll_mu) / roll_sd.replace(0.0, np.nan)
    return out
