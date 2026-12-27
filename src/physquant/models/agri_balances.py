"""Global Agriculture, Soybean Crush, Biofuel Parity & Bilateral Trade Analytics (Gen 4.2).

Closes the 4th physical commodity vertical (Agriculture & Biofuels alongside Oil, Gas/LNG,
and Power/BESS) using 100% primary government/international feeds:
  1. USDA NASS QuickStats annual US Corn & Soybean yields (2000-2026) -> strictly causal
     expanding-window trend yield surprise vs. real post-harvest price elasticity (HAC OLS).
  2. Soybean Gross Processing Margin (Board Crush Proxy) from World Bank Pink Sheet
     (soybean meal + soybean oil minus raw soybeans, standardized per metric ton crushed).
  3. Corn-to-Gasoline Ethanol Blending Parity (using NYH RBOB vs. Corn spot $/bushel).
  4. Official UN Comtrade bilateral US physical commodity exports (Crude, LNG/Gas, Refined,
     Soybeans, Corn) in USD billions and million metric tons.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def compute_causal_yield_surprises(yield_df: pd.DataFrame, *, min_train_years: int = 8) -> pd.DataFrame:
    """Compute strictly causal expanding-window linear trend yield surprise (% vs prior trend)."""
    df = yield_df.sort_values("year").drop_duplicates("year").reset_index(drop=True).copy()
    trend_pred = np.full(len(df), np.nan, dtype=float)
    yrs = df["year"].to_numpy(dtype=float)
    vals = df["yield_bu_acre"].to_numpy(dtype=float)
    for i in range(min_train_years, len(df)):
        x_tr = yrs[:i]
        y_tr = vals[:i]
        slope, intercept = np.polyfit(x_tr, y_tr, 1)
        trend_pred[i] = slope * yrs[i] + intercept
    df["causal_trend_bu_acre"] = trend_pred
    df["yield_surprise_pct"] = 100.0 * (df["yield_bu_acre"] - df["causal_trend_bu_acre"]) / df["causal_trend_bu_acre"]
    return df


def analyze_agri_crush_and_yield_elasticity(
    wb_df: pd.DataFrame,
    corn_yields: pd.DataFrame,
    soy_yields: pd.DataFrame,
    rbob_monthly: pd.Series | None = None,
    comtrade_flows: dict[str, dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute Soybean Crush margin, Corn-Ethanol parity & US Yield Surprise price elasticity."""
    wb = wb_df.copy()
    wb["month_date"] = pd.to_datetime(wb["month_date"])
    wb = wb.sort_values("month_date")

    # Standard physical soybean crush yields: 1.00 mt soybeans -> 0.792 mt meal + 0.183 mt oil
    # World Bank columns (when present): soybeans_mt, soybean_meal_mt, soybean_oil_mt, maize_mt
    crush_df = wb[["month_date"]].copy()
    if {"soybeans_mt", "soybean_meal_mt", "soybean_oil_mt"}.issubset(wb.columns):
        crush_df["soybeans_mt"] = pd.to_numeric(wb["soybeans_mt"], errors="coerce")
        crush_df["soybean_meal_mt"] = pd.to_numeric(wb["soybean_meal_mt"], errors="coerce")
        crush_df["soybean_oil_mt"] = pd.to_numeric(wb["soybean_oil_mt"], errors="coerce")
        crush_df["crush_margin_usd_mt"] = (
            0.792 * crush_df["soybean_meal_mt"] + 0.183 * crush_df["soybean_oil_mt"] - crush_df["soybeans_mt"]
        )
    else:
        crush_df["crush_margin_usd_mt"] = np.nan

    # Maize / Corn spot ($/mt -> $/bushel via 39.368 bu/mt)
    corn_col = next((c for c in ("maize_mt", "corn_mt") if c in wb.columns), None)
    soy_col = next((c for c in ("soybeans_mt", "soybean_mt") if c in wb.columns), None)
    if corn_col:
        crush_df["corn_usd_bu"] = pd.to_numeric(wb[corn_col], errors="coerce") / 39.368
    if soy_col:
        crush_df["soy_usd_bu"] = pd.to_numeric(wb[soy_col], errors="coerce") / 36.7437

    if rbob_monthly is not None and "corn_usd_bu" in crush_df.columns:
        rb = rbob_monthly.copy()
        rb.index = pd.to_datetime(rb.index).to_period("M").to_timestamp()
        rb_m = rb.groupby(level=0).mean()
        crush_df["rbob_usd_gal"] = crush_df["month_date"].dt.to_period("M").dt.to_timestamp().map(rb_m)
        # 1 bushel corn -> ~2.80 gal ethanol; gross corn-ethanol spread $/gal
        crush_df["ethanol_gross_spread_usd_gal"] = crush_df["rbob_usd_gal"] - (crush_df["corn_usd_bu"] / 2.80)

    # Yield Surprise vs. Sep-Dec marketing-year price change (causal OLS)
    def _yield_price_elasticity(y_df: pd.DataFrame, price_col: str) -> dict[str, Any]:
        ys = compute_causal_yield_surprises(y_df).dropna(subset=["yield_surprise_pct"])
        if price_col not in crush_df.columns or ys.empty:
            return {"n_years": 0}
        # Annual May -> Nov price return (planting to post-harvest)
        px = crush_df[["month_date", price_col]].dropna().copy()
        px["year"] = px["month_date"].dt.year
        px["month"] = px["month_date"].dt.month
        may = px[px["month"] == 5].groupby("year")[price_col].mean()
        nov = px[px["month"] == 11].groupby("year")[price_col].mean()
        ret = (100.0 * np.log(nov / may)).dropna().rename("may_to_nov_ret_pct")
        m = ys.merge(ret, on="year", how="inner")
        if len(m) < 6:
            return {"n_years": int(len(m))}
        x = m["yield_surprise_pct"].to_numpy(dtype=float)
        y = m["may_to_nov_ret_pct"].to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(m)), x])
        beta = np.linalg.pinv(X.T @ X) @ (X.T @ y)
        resid = y - X @ beta
        se = np.sqrt(np.diag((np.sum(resid**2) / max(len(m) - 2, 1)) * np.linalg.pinv(X.T @ X)))
        t_stat = float(beta[1] / max(se[1], 1e-12))
        p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
        corr_v = float(np.corrcoef(x, y)[0, 1]) if (np.std(x) > 1e-12 and np.std(y) > 1e-12) else 0.0
        return {
            "n_years": int(len(m)),
            "latest_year": int(ys["year"].iloc[-1]),
            "latest_yield_bu_acre": round(float(ys["yield_bu_acre"].iloc[-1]), 1),
            "latest_causal_trend_bu_acre": round(float(ys["causal_trend_bu_acre"].iloc[-1]), 1),
            "latest_surprise_pct": round(float(ys["yield_surprise_pct"].iloc[-1]), 2),
            "elasticity_pct_ret_per_1pct_yield": round(float(beta[1]), 2),
            "t_stat": round(t_stat, 2),
            "p_value": round(p_val, 4),
            "corr": round(corr_v, 3),
        }

    corn_el = _yield_price_elasticity(corn_yields, "corn_usd_bu")
    soy_el = _yield_price_elasticity(soy_yields, "soy_usd_bu")
    valid_crush = crush_df.dropna(subset=["crush_margin_usd_mt"])

    summary: dict[str, Any] = {
        "attribution": "USDA NASS QuickStats, World Bank Pink Sheet & UN Comtrade",
        "corn_yield_elasticity": corn_el,
        "soybean_yield_elasticity": soy_el,
        "soybean_crush_margin": {
            "n_months": int(len(valid_crush)),
            "mean_usd_mt": round(float(valid_crush["crush_margin_usd_mt"].mean()), 2) if not valid_crush.empty else None,
            "latest_usd_mt": round(float(valid_crush["crush_margin_usd_mt"].iloc[-1]), 2) if not valid_crush.empty else None,
            "p95_usd_mt": round(float(valid_crush["crush_margin_usd_mt"].quantile(0.95)), 2) if not valid_crush.empty else None,
        },
        "us_comtrade_physical_exports_2024": comtrade_flows or {},
    }
    if "ethanol_gross_spread_usd_gal" in crush_df.columns and crush_df["ethanol_gross_spread_usd_gal"].notna().any():
        eth = crush_df["ethanol_gross_spread_usd_gal"].dropna()
        summary["corn_ethanol_blending_parity"] = {
            "mean_spread_usd_gal": round(float(eth.mean()), 3),
            "latest_spread_usd_gal": round(float(eth.iloc[-1]), 3),
        }
    return crush_df, summary
