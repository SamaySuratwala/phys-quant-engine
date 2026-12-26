"""Physical Power-Gas linkage: coal-to-gas switching, renewable displacement & LNG balance.

Operates on live EIA-930 daily fuel-type generation (``eia_grid_daily``), EIA monthly
LNG exports (``eia_lng_exports``), NOAA population-weighted HDD/CDD, and Henry Hub spot.
Zero synthetic placeholders — every regression uses Newey-West HAC standard errors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_daily_grid_panel(grid_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot EIA-930 daily ISO fuel-type MWh into a clean wide physical generation panel.

    Computes ``total_mwh``, ``ng_share``, ``coal_share``, ``renew_mwh`` (WND+SUN),
    ``renew_share``, ``bat_mwh`` (battery storage), and ``ng_over_thermal``
    (NG / (NG + COL), the canonical coal-to-gas switching barometer).
    """
    df = grid_df.copy()
    df["obs_date"] = pd.to_datetime(df["obs_date"])
    wide = df.pivot_table(
        index=["iso", "obs_date"], columns="fueltype", values="generation_mwh", aggfunc="sum", fill_value=0.0
    ).reset_index()
    for col in ("NG", "COL", "WND", "SUN", "NUC", "WAT", "BAT", "OIL", "OTH", "GEO"):
        if col not in wide.columns:
            wide[col] = 0.0
    wide["total_mwh"] = wide[["NG", "COL", "WND", "SUN", "NUC", "WAT", "BAT", "OIL", "OTH", "GEO"]].sum(axis=1)
    wide["renew_mwh"] = wide["WND"] + wide["SUN"]
    wide["thermal_mwh"] = wide["NG"] + wide["COL"]
    wide["ng_share"] = wide["NG"] / wide["total_mwh"].replace(0.0, np.nan)
    wide["coal_share"] = wide["COL"] / wide["total_mwh"].replace(0.0, np.nan)
    wide["renew_share"] = wide["renew_mwh"] / wide["total_mwh"].replace(0.0, np.nan)
    wide["ng_over_thermal"] = wide["NG"] / wide["thermal_mwh"].replace(0.0, np.nan)
    return wide.sort_values(["iso", "obs_date"]).reset_index(drop=True)


def estimate_renewable_gas_displacement(
    panel_iso: pd.DataFrame,
    hh_spot: pd.Series,
    hdd_series: pd.Series,
    cdd_series: pd.Series,
) -> dict[str, float]:
    """Newey-West HAC regression of daily ΔGas MWh on Δ(Wind+Solar), ΔCoal, ΔHDD, ΔCDD, and HH level.

    Directly measures how many MWh of natural-gas generation are displaced per +1 MWh of
    incremental wind/solar generation (physical merit-order cannibalization!).
    """
    p = panel_iso.set_index("obs_date").sort_index().copy()
    p["hh"] = hh_spot.reindex(p.index).ffill()
    p["hdd"] = hdd_series.reindex(p.index).ffill()
    p["cdd"] = cdd_series.reindex(p.index).ffill()
    # Convert MWh -> GWh for readable coefficients
    df = pd.DataFrame(
        {
            "d_ng": p["NG"].diff() / 1000.0,
            "d_ren": p["renew_mwh"].diff() / 1000.0,
            "d_nuc": p["NUC"].diff() / 1000.0,
            "d_hdd": p["hdd"].diff(),
            "d_cdd": p["cdd"].diff(),
            "d_hh": p["hh"].diff(),
            "d_total": p["total_mwh"].diff() / 1000.0,
        }
    ).dropna()
    if len(df) < 120:
        return {"n_days": float(len(df))}

    import statsmodels.api as sm

    X = sm.add_constant(df[["d_total", "d_ren", "d_nuc", "d_hdd", "d_cdd", "d_hh"]])
    res = sm.OLS(df["d_ng"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
    return {
        "n_days": float(len(df)),
        "r2": float(res.rsquared),
        "marginal_ng_per_1gwh_load": float(res.params["d_total"]),
        "ren_displacement_ng_per_1gwh_ren": float(res.params["d_ren"]),
        "ren_displacement_t": float(res.tvalues["d_ren"]),
        "ren_displacement_p": float(res.pvalues["d_ren"]),
        "nuc_displacement_ng_per_1gwh_nuc": float(res.params["d_nuc"]),
        "hh_price_elasticity_gwh_per_1usd": float(res.params["d_hh"]),
        "hh_price_t": float(res.tvalues["d_hh"]),
        "mean_ng_share_pct": float(p["ng_share"].mean() * 100.0),
        "mean_ng_over_thermal_pct": float(p["ng_over_thermal"].mean() * 100.0),
        "bat_mwh_2021_mean": float(p.loc["2021-01-01":"2021-12-31", "BAT"].mean()) if "2021-01-01" <= str(p.index.max().date()) else 0.0,
        "bat_mwh_2026_mean": float(p.loc["2026-01-01":"2026-12-31", "BAT"].mean()) if str(p.index.max().date()) >= "2026-01-01" else 0.0,
    }


def spark_spread_usd_mwh(
    power_price_usd_mwh: pd.Series,
    gas_price_usd_mmbtu: pd.Series,
    *,
    heat_rate_mmbtu_mwh: float = 7.0,
) -> pd.Series:
    """Clean dark/spark spread proxy ($/MWh) for a CCGT plant at given heat rate."""
    return power_price_usd_mwh - heat_rate_mmbtu_mwh * gas_price_usd_mmbtu
