"""European TTF Gas Storage Convexity & LNG Regasification Regime Model (Gen 4.2).

Quantifies the core Geneva gas/LNG desk relationship using 10-year daily GIE AGSI+
underground storage (2016-2026) and GIE ALSI LNG terminal send-out paired with
EU TTF and US Henry Hub benchmark prices:
  1. Strictly causal trailing 5-year day-of-year seasonal storage band (p10, median, p90)
     so zero future information leaks into storage anomaly or deficit signals.
  2. Monthly EU LNG terminal regasification utilization (sendOut / dtrs) and tank fullness.
  3. Pure-NumPy Bartlett Newey-West HAC piecewise convexity regression testing whether
     sub-normal EU storage drives nonlinear TTF-HH blowout risk.

Source Attribution: Gas Infrastructure Europe (GIE AGSI+ & ALSI Transparency Platforms).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def _newey_west_ols(y: np.ndarray, X: np.ndarray, maxlags: int = 3) -> dict[str, Any]:
    """Exact OLS with Bartlett Newey-West HAC standard errors (zero statsmodels overhead)."""
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / max(ss_tot, 1e-12)

    S = np.zeros((k, k), dtype=float)
    for t in range(n):
        xt = X[t : t + 1].T
        S += (resid[t] ** 2) * (xt @ xt.T)
    for lag in range(1, min(maxlags, n - 1) + 1):
        w = 1.0 - lag / (maxlags + 1.0)
        gamma = np.zeros((k, k), dtype=float)
        for t in range(lag, n):
            gamma += resid[t] * resid[t - lag] * (X[t : t + 1].T @ X[t - lag : t - lag + 1])
        S += w * (gamma + gamma.T)
    cov = xtx_inv @ S @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    t_stats = beta / se
    p_vals = [float(math.erfc(abs(float(t)) / math.sqrt(2.0))) for t in t_stats]
    return {"beta": beta, "se": se, "t_stats": t_stats, "p_vals": p_vals, "r2": r2, "n": n}


def compute_causal_seasonal_storage_band(
    agsi_df: pd.DataFrame,
    *,
    lookback_years: int = 5,
    doy_window: int = 7,
) -> pd.DataFrame:
    """Compute strictly causal trailing 5-year seasonal band (p10/median/p90) for EU gas storage."""
    df = agsi_df.copy()
    df["gas_day"] = pd.to_datetime(df["gas_day"])
    df = df.dropna(subset=["gas_day", "full_pct"]).sort_values("gas_day").drop_duplicates("gas_day").reset_index(drop=True)
    df["year"] = df["gas_day"].dt.year
    df["doy"] = df["gas_day"].dt.day_of_year.clip(upper=365)

    med_arr = np.full(len(df), np.nan, dtype=float)
    p10_arr = np.full(len(df), np.nan, dtype=float)
    p90_arr = np.full(len(df), np.nan, dtype=float)

    years = df["year"].to_numpy()
    doys = df["doy"].to_numpy()
    fulls = df["full_pct"].to_numpy(dtype=float)

    for i in range(len(df)):
        yr = years[i]
        d = doys[i]
        # Circular day-of-year distance within +/- doy_window over strictly PRIOR years [yr - lookback, yr - 1]
        doy_dist = np.minimum(np.abs(doys - d), 365 - np.abs(doys - d))
        mask = (years < yr) & (years >= yr - lookback_years) & (doy_dist <= doy_window)
        hist_vals = fulls[mask]
        if hist_vals.size >= 10:
            med_arr[i] = float(np.median(hist_vals))
            p10_arr[i] = float(np.quantile(hist_vals, 0.10))
            p90_arr[i] = float(np.quantile(hist_vals, 0.90))

    df["seasonal_median_pct"] = med_arr
    df["seasonal_p10_pct"] = p10_arr
    df["seasonal_p90_pct"] = p90_arr
    df["storage_anomaly_pct"] = df["full_pct"] - df["seasonal_median_pct"]
    df["storage_deficit_pct"] = np.maximum(0.0, -df["storage_anomaly_pct"])
    df["storage_surplus_pct"] = np.maximum(0.0, df["storage_anomaly_pct"])
    return df


def analyze_eu_gas_storage_convexity(
    agsi_df: pd.DataFrame,
    wb_df: pd.DataFrame,
    alsi_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Estimate nonlinear European TTF-HH blowout convexity on causal EU storage deficits & LNG send-out."""
    banded = compute_causal_seasonal_storage_band(agsi_df)
    banded["month_date"] = banded["gas_day"].dt.to_period("M").dt.to_timestamp()
    m_stor = (
        banded.groupby("month_date", as_index=False)
        .agg(
            full_pct=("full_pct", "mean"),
            gas_in_storage_twh=("gas_in_storage_twh", "mean"),
            net_flow_gwh_d=("net_flow_gwh_d", "mean"),
            seasonal_median_pct=("seasonal_median_pct", "mean"),
            storage_anomaly_pct=("storage_anomaly_pct", "mean"),
            storage_deficit_pct=("storage_deficit_pct", "mean"),
        )
    )

    wb_sub = wb_df.copy()
    wb_sub["month_date"] = pd.to_datetime(wb_sub["month_date"]).dt.to_period("M").dt.to_timestamp()
    panel = m_stor.merge(
        wb_sub[["month_date", "natgas_eu_mmbtu", "natgas_us_mmbtu"]].dropna(),
        on="month_date",
        how="inner",
    )
    panel["ttf_minus_hh"] = panel["natgas_eu_mmbtu"] - panel["natgas_us_mmbtu"]

    has_alsi = False
    if alsi_df is not None and not alsi_df.empty:
        al = alsi_df.copy()
        al["gas_day"] = pd.to_datetime(al["gas_day"])
        al["month_date"] = al["gas_day"].dt.to_period("M").dt.to_timestamp()
        al["regas_util_pct"] = 100.0 * al["send_out_gwh_d"] / al["dtrs_gwh_d"].replace(0, np.nan)
        al["lng_tank_full_pct"] = 100.0 * al["lng_inventory_k_m3"] / al["dtmi_k_m3"].replace(0, np.nan)
        m_al = al.groupby("month_date", as_index=False).agg(
            lng_send_out_gwh_d=("send_out_gwh_d", "mean"),
            lng_inventory_gwh=("lng_inventory_gwh", "mean"),
            regas_util_pct=("regas_util_pct", "mean"),
            lng_tank_full_pct=("lng_tank_full_pct", "mean"),
        )
        panel = panel.merge(m_al, on="month_date", how="left")
        has_alsi = panel["lng_send_out_gwh_d"].notna().sum() >= 24

    reg_df = panel.dropna(subset=["storage_deficit_pct", "ttf_minus_hh"]).copy()
    reg_df["deficit_sq"] = reg_df["storage_deficit_pct"] ** 2

    y = reg_df["ttf_minus_hh"].to_numpy(dtype=float)
    X_cols = [np.ones(len(reg_df)), reg_df["storage_deficit_pct"].to_numpy(dtype=float), reg_df["deficit_sq"].to_numpy(dtype=float)]
    col_names = ["intercept", "storage_deficit_pct", "storage_deficit_sq"]
    if has_alsi and reg_df["regas_util_pct"].notna().sum() >= 24:
        reg_df = reg_df.dropna(subset=["regas_util_pct"]).copy()
        y = reg_df["ttf_minus_hh"].to_numpy(dtype=float)
        X_cols = [
            np.ones(len(reg_df)),
            reg_df["storage_deficit_pct"].to_numpy(dtype=float),
            (reg_df["storage_deficit_pct"] ** 2).to_numpy(dtype=float),
            reg_df["regas_util_pct"].to_numpy(dtype=float),
        ]
        col_names.append("regas_util_pct")
    X = np.column_stack(X_cols)
    hac = _newey_west_ols(y, X, maxlags=3)

    deficit_months = reg_df[reg_df["storage_deficit_pct"] >= 5.0]
    normal_months = reg_df[reg_df["storage_deficit_pct"] < 5.0]
    latest_d = banded.iloc[-1]

    summary: dict[str, Any] = {
        "attribution": "Gas Infrastructure Europe (GIE AGSI+ & ALSI Transparency Platforms)",
        "daily_rows_agsi": int(len(banded)),
        "date_range": [str(banded["gas_day"].min().date()), str(banded["gas_day"].max().date())],
        "latest_storage": {
            "gas_day": str(latest_d["gas_day"].date()),
            "full_pct": round(float(latest_d["full_pct"]), 2),
            "gas_in_storage_twh": round(float(latest_d["gas_in_storage_twh"]), 2),
            "seasonal_5y_median_pct": round(float(latest_d["seasonal_median_pct"]), 2)
            if pd.notna(latest_d["seasonal_median_pct"])
            else None,
            "anomaly_vs_5y_pct": round(float(latest_d["storage_anomaly_pct"]), 2)
            if pd.notna(latest_d["storage_anomaly_pct"])
            else None,
        },
        "regime_comparison": {
            "n_months_total": int(len(reg_df)),
            "n_deficit_months_ge_5pct": int(len(deficit_months)),
            "mean_ttf_hh_deficit_regime_usd_mmbtu": round(float(deficit_months["ttf_minus_hh"].mean()), 2)
            if not deficit_months.empty
            else None,
            "mean_ttf_hh_normal_regime_usd_mmbtu": round(float(normal_months["ttf_minus_hh"].mean()), 2)
            if not normal_months.empty
            else None,
            "max_deficit_pct": round(float(reg_df["storage_deficit_pct"].max()), 2),
        },
        "hac_convexity_regression": {
            "n_months": int(hac["n"]),
            "r2": round(float(hac["r2"]), 4),
            "coefficients": {
                name: {
                    "beta": round(float(hac["beta"][i]), 4),
                    "t_hac": round(float(hac["t_stats"][i]), 2),
                    "p_hac": round(float(hac["p_vals"][i]), 4),
                }
                for i, name in enumerate(col_names)
            },
        },
    }
    if alsi_df is not None and not alsi_df.empty:
        al_last = alsi_df.sort_values("gas_day").iloc[-1]
        dtrs = float(al_last.get("dtrs_gwh_d") or 0.0)
        so = float(al_last.get("send_out_gwh_d") or 0.0)
        summary["latest_eu_lng_alsi"] = {
            "gas_day": str(pd.to_datetime(al_last["gas_day"]).date()),
            "daily_rows_alsi": int(len(alsi_df)),
            "lng_inventory_k_m3": round(float(al_last["lng_inventory_k_m3"]), 2),
            "lng_inventory_gwh": round(float(al_last["lng_inventory_gwh"]), 2),
            "send_out_gwh_d": round(so, 1),
            "regas_utilization_pct": round(100.0 * so / dtrs, 1) if dtrs > 0 else None,
        }
    return banded, summary


def analyze_eu_country_and_facility_storage(
    country_frames: dict[str, pd.DataFrame],
    facility_snapshot: dict[str, Any] | None = None,
    iip_all_outages: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize DE/NL/FR/IT country storage anomalies, Salt vs Depleted deliverability, and REMIT outages."""
    countries_out: dict[str, Any] = {}
    for cc, df in country_frames.items():
        if df is None or df.empty:
            continue
        banded = compute_causal_seasonal_storage_band(df)
        last = banded.iloc[-1]
        countries_out[cc.upper()] = {
            "daily_rows": int(len(banded)),
            "gas_day": str(pd.to_datetime(last["gas_day"]).date()),
            "full_pct": round(float(last["full_pct"]), 2),
            "gas_in_storage_twh": round(float(last["gas_in_storage_twh"]), 2),
            "working_gas_vol_twh": round(float(last["working_gas_vol_twh"]), 2)
            if pd.notna(last.get("working_gas_vol_twh"))
            else None,
            "seasonal_5y_median_pct": round(float(last["seasonal_median_pct"]), 2)
            if pd.notna(last.get("seasonal_median_pct"))
            else None,
            "anomaly_vs_5y_pct": round(float(last["storage_anomaly_pct"]), 2)
            if pd.notna(last.get("storage_anomaly_pct"))
            else None,
            "net_flow_gwh_d": round(float(last["net_flow_gwh_d"]), 1),
        }

    deliverability_ratio = None
    if facility_snapshot and "facility_groups" in facility_snapshot:
        fg = facility_snapshot["facility_groups"]
        salt = fg.get("Salt_Cavern_FastCycle") or {}
        depl = fg.get("Depleted_Aquifer_Seasonal") or {}
        s_days = float(salt.get("days_to_empty_at_peak") or 0.0)
        d_days = float(depl.get("days_to_empty_at_peak") or 0.0)
        if s_days > 0 and d_days > 0:
            deliverability_ratio = round(d_days / s_days, 2)

    return {
        "attribution": "Gas Infrastructure Europe (GIE AGSI+ Country & Facility Transparency + IIP REMIT)",
        "countries": countries_out,
        "facility_type_split": facility_snapshot or {},
        "salt_vs_depleted_speed_multiple": deliverability_ratio,
        "remit_historical_outages": iip_all_outages or {},
    }
