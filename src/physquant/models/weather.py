"""Causal NOAA degree-day anomalies and climate teleconnection regime features."""

from __future__ import annotations

import numpy as np
import pandas as pd


def causal_daily_dd_anomaly(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    *,
    normal_years: int = 10,
    min_years: int = 5,
    half_window_days: int = 3,
) -> pd.DataFrame:
    """Compute strictly causal daily HDD/CDD anomaly vs prior N-year calendar-day normal."""
    out = df[[date_col, value_col]].copy().sort_values(date_col).reset_index(drop=True)
    dt = pd.to_datetime(out[date_col])
    out["year"] = dt.dt.year
    out["doy"] = dt.dt.day_of_year.clip(upper=365)

    vals = out[value_col].to_numpy(dtype=float)
    yrs = out["year"].to_numpy(dtype=int)
    doys = out["doy"].to_numpy(dtype=int)

    n = len(out)
    norm_mu = np.full(n, np.nan, dtype=float)
    norm_sd = np.full(n, np.nan, dtype=float)
    anom = np.full(n, np.nan, dtype=float)
    z = np.full(n, np.nan, dtype=float)

    for i in range(n):
        yr = yrs[i]
        d = doys[i]
        ddist = np.minimum(np.abs(doys - d), 365 - np.abs(doys - d))
        mask = (yrs >= yr - normal_years) & (yrs < yr) & (ddist <= half_window_days) & np.isfinite(vals)
        ref = vals[mask]
        if ref.size >= min_years * 3 and np.isfinite(vals[i]):
            mu = float(np.mean(ref))
            sd = float(np.std(ref, ddof=1))
            norm_mu[i] = mu
            norm_sd[i] = sd
            anom[i] = vals[i] - mu
            if sd > 1e-12:
                z[i] = (vals[i] - mu) / sd

    out["normal_mean"] = norm_mu
    out["normal_std"] = norm_sd
    out["anomaly"] = anom
    out["zscore"] = z
    return out


def classify_enso_regime(oni: pd.Series) -> pd.Series:
    """Standard NOAA ONI classification: El Nino (>= +0.5), La Nina (<= -0.5), Neutral."""
    return pd.Series(
        np.where(oni >= 0.5, "el_nino", np.where(oni <= -0.5, "la_nina", "neutral")),
        index=oni.index,
        dtype="object",
    )
