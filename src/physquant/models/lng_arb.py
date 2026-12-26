"""Global LNG Netback, Inter-Basin Physical Arbitrage & Destination-Flexibility Real Option.

Models the physical US Gulf Coast (USGC) LNG export supply chain into Northwest Europe
(TTF / Gate Terminal) and Northeast Asia (JKM / Tokyo Bay via Panama Canal or Cape of Good
Hope), grounded in real primary data from ``physquant.duckdb``:
  - World Bank Pink Sheet monthly ``natgas_us_mmbtu``, ``natgas_eu_mmbtu``, ``lng_jp_mmbtu``
  - FRED ``DHHNGSP`` (Henry Hub), ``PNGASEUUSDM`` (EU Gas), ``PNGASJPUSDM`` (Japan LNG)
  - EIA monthly US LNG export volumes (``eia_lng_exports`` in Bcf/d)

Captures the exact physical economics used by portfolio LNG desks (Vitol, Shell, TotalEnergies,
Cheniere, Trafigura):
  1. 115% Henry Hub SPA feedgas formula (15% liquefaction fuel-gas retention).
  2. Full-cycle (including liquefaction toll) vs Short-Run Marginal Cost (SRMC, sunk toll)
     shut-in triggers (captures the 2020 COVID US LNG cargo cancellation wave and the
     2022 European gas crisis windfall).
  3. 174,000 m^3 MEGI/X-DF LNG carrier voyage physics: laden & ballast days, charter hire,
     boil-off gas (BOG) losses, Panama Canal tolls vs Cape of Good Hope rerouting, and
     regasification fees.
  4. Destination-Flexibility Real Option: value of an FOB USGC cargo with diversion rights
     between Atlantic (EU) and Pacific (Asia) basins relative to a fixed-destination SPA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


def _ols_newey_west_hac(y: np.ndarray, X: np.ndarray, maxlags: int = 3) -> dict[str, np.ndarray | float]:
    """Exact Newey-West (1987) Bartlett-kernel HAC OLS in pure NumPy/SciPy (zero bloat)."""
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    # Bartlett-weighted meat matrix S = sum_{l=-L}^{L} w_l * Gamma_l
    xu = X * resid[:, None]
    S = xu.T @ xu
    for lag in range(1, min(maxlags, n - 1) + 1):
        w = 1.0 - lag / (maxlags + 1.0)
        gamma = xu[lag:].T @ xu[:-lag]
        S = S + w * (gamma + gamma.T)

    cov = xtx_inv @ S @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    tvals = beta / se
    pvals = 2.0 * (1.0 - scipy_stats.norm.cdf(np.abs(tvals)))
    return {"beta": beta, "se": se, "tvals": tvals, "pvals": pvals, "r2": r2}


@dataclass(frozen=True)
class LNGVoyageSpec:
    """Physical parameters for a 174,000 m^3 MEGI/X-DF LNG carrier from US Gulf Coast."""

    cargo_mmbtu: float = 3_650_000.0  # ~174,000 m^3 LNG (~3.65M MMBtu loaded)
    feedgas_multiplier: float = 1.15  # Standard Cheniere-style 115% Henry Hub SPA
    liquefaction_toll_usd_mmbtu: float = 2.50  # Full-cycle fixed capacity fee
    srmc_variable_liq_usd_mmbtu: float = 0.25  # Sunk-capacity marginal liquefaction opex
    charter_rate_usd_day: float = 65_000.0  # Spot TFDE/MEGI daily charter hire
    bog_rate_per_day: float = 0.00085  # 0.085%/day natural boil-off rate
    bunker_cost_usd_day: float = 18_000.0  # Auxiliary fuel / heel cost
    # Route distances & round-trip days (including loading/discharge port days)
    rt_days_usgc_nwe: float = 26.0  # Sabine Pass -> Gate (Rotterdam) round trip
    rt_days_usgc_asia_panama: float = 49.0  # Sabine Pass -> Tokyo via Panama Canal
    rt_days_usgc_asia_cape: float = 78.0  # Sabine Pass -> Tokyo via Cape of Good Hope
    panama_canal_toll_usd_rt: float = 1_150_000.0  # Round-trip Panama slot + transit fee
    port_and_regas_eu_usd_mmbtu: float = 0.35
    port_and_regas_asia_usd_mmbtu: float = 0.40


def compute_voyage_unit_cost(
    spec: LNGVoyageSpec,
    *,
    route: str,
    hh_price_usd_mmbtu: float | np.ndarray,
    charter_rate_usd_day: float | None = None,
) -> dict[str, Any]:
    """Compute exact shipping + boil-off + canal + regas unit cost ($/MMBtu delivered)."""
    charter = spec.charter_rate_usd_day if charter_rate_usd_day is None else float(charter_rate_usd_day)
    if route == "nwe":
        rt_days = spec.rt_days_usgc_nwe
        canal_usd = 0.0
        regas = spec.port_and_regas_eu_usd_mmbtu
    elif route == "asia_panama":
        rt_days = spec.rt_days_usgc_asia_panama
        canal_usd = spec.panama_canal_toll_usd_rt
        regas = spec.port_and_regas_asia_usd_mmbtu
    elif route == "asia_cape":
        rt_days = spec.rt_days_usgc_asia_cape
        canal_usd = 0.0
        regas = spec.port_and_regas_asia_usd_mmbtu
    else:
        raise ValueError(f"Unknown LNG route '{route}'. Choose nwe | asia_panama | asia_cape.")

    laden_days = 0.5 * (rt_days - 4.0)  # Subtract ~4 days loading/discharge in port
    delivered_frac = float(np.exp(-spec.bog_rate_per_day * max(laden_days, 1.0)))
    delivered_mmbtu = spec.cargo_mmbtu * delivered_frac

    charter_and_bunker_usd = rt_days * (charter + spec.bunker_cost_usd_day)
    freight_cash_usd_mmbtu = (charter_and_bunker_usd + canal_usd) / delivered_mmbtu

    # Boil-off economic shrinkage: loaded gas lost en route valued at USGC FOB feedgas cost
    bog_loss_ratio = (1.0 / delivered_frac) - 1.0
    hh = np.asarray(hh_price_usd_mmbtu, dtype=float)
    bog_cost_usd_mmbtu = bog_loss_ratio * (spec.feedgas_multiplier * hh)

    total_logistics = freight_cash_usd_mmbtu + bog_cost_usd_mmbtu + regas
    return {
        "route": route,
        "rt_days": rt_days,
        "delivered_frac": delivered_frac,
        "freight_cash_usd_mmbtu": float(freight_cash_usd_mmbtu),
        "regas_usd_mmbtu": float(regas),
        "bog_cost_usd_mmbtu": bog_cost_usd_mmbtu,
        "total_logistics_usd_mmbtu": total_logistics,
    }


def compute_lng_netback_panel(
    prices_df: pd.DataFrame,
    spec: LNGVoyageSpec | None = None,
    *,
    use_cape_for_asia: bool = False,
) -> pd.DataFrame:
    """Compute historical USGC LNG netbacks, inter-basin arb, and shut-in signals.

    Expects ``prices_df`` with columns: ``month_date``, ``natgas_us_mmbtu`` (Henry Hub),
    ``natgas_eu_mmbtu`` (EU TTF/border benchmark), ``lng_jp_mmbtu`` (Japan/NE Asia LNG).
    """
    sp = spec or LNGVoyageSpec()
    df = prices_df.copy()
    df["month_date"] = pd.to_datetime(df["month_date"])
    df = df.dropna(subset=["natgas_us_mmbtu", "natgas_eu_mmbtu", "lng_jp_mmbtu"]).sort_values("month_date")
    df = df.reset_index(drop=True)

    hh = df["natgas_us_mmbtu"].to_numpy(dtype=float)
    eu = df["natgas_eu_mmbtu"].to_numpy(dtype=float)
    asia = df["lng_jp_mmbtu"].to_numpy(dtype=float)

    eu_log = compute_voyage_unit_cost(sp, route="nwe", hh_price_usd_mmbtu=hh)
    asia_pan = compute_voyage_unit_cost(sp, route="asia_panama", hh_price_usd_mmbtu=hh)
    asia_cape = compute_voyage_unit_cost(sp, route="asia_cape", hh_price_usd_mmbtu=hh)
    asia_log = asia_cape if use_cape_for_asia else asia_pan

    # Delivered USGC FOB marginal cost (SRMC, sunk liquefaction toll) & Full-Cycle cost
    fob_srmc = sp.feedgas_multiplier * hh + sp.srmc_variable_liq_usd_mmbtu
    fob_full = sp.feedgas_multiplier * hh + sp.liquefaction_toll_usd_mmbtu

    # Netback at USGC liquefaction flange ($/MMBtu) = Destination Price - Shipping - BOG - Regas
    df["usgc_fob_srmc"] = fob_srmc
    df["usgc_fob_full_cycle"] = fob_full
    df["logistics_eu"] = eu_log["total_logistics_usd_mmbtu"]
    df["logistics_asia_panama"] = asia_pan["total_logistics_usd_mmbtu"]
    df["logistics_asia_cape"] = asia_cape["total_logistics_usd_mmbtu"]

    df["netback_eu_fob"] = eu - df["logistics_eu"]
    df["netback_asia_fob"] = asia - asia_log["total_logistics_usd_mmbtu"]
    df["netback_asia_cape_fob"] = asia - df["logistics_asia_cape"]

    # SRMC arbitrage margin ($/MMBtu): positive -> cargo flows; negative -> economic shut-in!
    df["arb_eu_srmc"] = df["netback_eu_fob"] - fob_srmc
    df["arb_asia_srmc"] = df["netback_asia_fob"] - fob_srmc
    df["arb_eu_full_cycle"] = df["netback_eu_fob"] - fob_full
    df["arb_asia_full_cycle"] = df["netback_asia_fob"] - fob_full

    # Optimal basin choice with optionality to shut in (floor at 0 on sunk-toll SRMC)
    df["best_basin_srmc"] = np.maximum(0.0, np.maximum(df["arb_eu_srmc"], df["arb_asia_srmc"]))
    df["best_basin_full"] = np.maximum(df["arb_eu_full_cycle"], df["arb_asia_full_cycle"])
    df["asia_minus_eu_netback"] = df["netback_asia_fob"] - df["netback_eu_fob"]
    df["optimal_destination"] = np.where(
        np.maximum(df["arb_eu_srmc"], df["arb_asia_srmc"]) <= 0.0,
        "SHUT_IN",
        np.where(df["netback_asia_fob"] >= df["netback_eu_fob"], "ASIA", "EUROPE"),
    )
    # Cargo-level net profit ($M per 3.65M MMBtu vessel, SRMC basis)
    df["cargo_pnl_musd_srmc"] = df["best_basin_srmc"] * sp.cargo_mmbtu / 1e6
    return df


def evaluate_destination_flexibility_option(
    panel: pd.DataFrame,
    *,
    start_date: str = "2016-01-01",
    spec: LNGVoyageSpec | None = None,
) -> dict[str, Any]:
    """Quantify historical value of FOB destination-flexibility & shut-in optionality.

    Compares a portfolio player owning an FOB USGC strip with diversion + shut-in rights
    against a rigid fixed-destination buyer locked exclusively into Europe or Asia.
    """
    sp = spec or LNGVoyageSpec()
    sub = panel[panel["month_date"] >= pd.Timestamp(start_date)].copy()
    if sub.empty:
        raise ValueError(f"No LNG observations on or after {start_date}")

    mean_eu_fixed = float(sub["arb_eu_srmc"].mean())
    mean_asia_fixed = float(sub["arb_asia_srmc"].mean())
    mean_eu_shutin = float(np.maximum(sub["arb_eu_srmc"], 0.0).mean())
    mean_asia_shutin = float(np.maximum(sub["arb_asia_srmc"], 0.0).mean())
    mean_flex_diversion = float(sub["best_basin_srmc"].mean())

    best_single_fixed = max(mean_eu_fixed, mean_asia_fixed)
    best_single_shutin = max(mean_eu_shutin, mean_asia_shutin)
    diversion_option_usd_mmbtu = mean_flex_diversion - best_single_shutin
    total_flex_over_fixed_usd_mmbtu = mean_flex_diversion - best_single_fixed

    dest_counts = sub["optimal_destination"].value_counts().to_dict()
    n_months = int(len(sub))
    shutin_months = int(dest_counts.get("SHUT_IN", 0))
    eu_months = int(dest_counts.get("EUROPE", 0))
    asia_months = int(dest_counts.get("ASIA", 0))

    # Peak crisis & COVID shut-in diagnostics
    peak_idx = sub["best_basin_srmc"].idxmax()
    trough_idx = sub[["arb_eu_srmc", "arb_asia_srmc"]].max(axis=1).idxmin()
    peak_row = sub.loc[peak_idx]
    trough_row = sub.loc[trough_idx]

    return {
        "window_start": str(sub["month_date"].min().date()),
        "window_end": str(sub["month_date"].max().date()),
        "n_months": n_months,
        "mean_eu_srmc_usd_mmbtu": round(mean_eu_fixed, 3),
        "mean_asia_srmc_usd_mmbtu": round(mean_asia_fixed, 3),
        "mean_eu_full_cycle_usd_mmbtu": round(float(sub["arb_eu_full_cycle"].mean()), 3),
        "mean_asia_full_cycle_usd_mmbtu": round(float(sub["arb_asia_full_cycle"].mean()), 3),
        "mean_flexible_fob_srmc_usd_mmbtu": round(mean_flex_diversion, 3),
        "diversion_option_value_usd_mmbtu": round(diversion_option_usd_mmbtu, 3),
        "total_flexibility_option_usd_mmbtu": round(total_flex_over_fixed_usd_mmbtu, 3),
        "diversion_option_per_cargo_musd": round(diversion_option_usd_mmbtu * sp.cargo_mmbtu / 1e6, 3),
        "mean_cargo_srmc_pnl_musd": round(float(sub["cargo_pnl_musd_srmc"].mean()), 2),
        "optimal_basin_share_pct": {
            "EUROPE": round(100.0 * eu_months / max(n_months, 1), 1),
            "ASIA": round(100.0 * asia_months / max(n_months, 1), 1),
            "SHUT_IN": round(100.0 * shutin_months / max(n_months, 1), 1),
        },
        "peak_arb_event": {
            "month": str(peak_row["month_date"].date()),
            "best_basin_srmc_usd_mmbtu": round(float(peak_row["best_basin_srmc"]), 2),
            "destination": str(peak_row["optimal_destination"]),
            "cargo_pnl_musd": round(float(peak_row["cargo_pnl_musd_srmc"]), 2),
        },
        "worst_shutin_event": {
            "month": str(trough_row["month_date"].date()),
            "best_unfloored_srmc_usd_mmbtu": round(
                float(max(trough_row["arb_eu_srmc"], trough_row["arb_asia_srmc"])), 2
            ),
            "eu_price": round(float(trough_row["natgas_eu_mmbtu"]), 2),
            "hh_price": round(float(trough_row["natgas_us_mmbtu"]), 2),
        },
    }


def estimate_lng_export_arb_elasticity(
    panel: pd.DataFrame,
    lng_exports_df: pd.DataFrame,
    *,
    start_date: str = "2018-01-01",
) -> dict[str, float]:
    """Newey-West HAC test: do US LNG export volume swings respond to lagged USGC netback arb?

    Regresses monthly % change in US LNG exports (``dlog_bcfd``) on lagged SRMC arb level and
    shut-in indicator (capturing physical cargo cancellations when netback turns negative).
    """
    exp = lng_exports_df.copy()
    exp["month_date"] = pd.to_datetime(exp["month_date"])
    if "export_type" in exp.columns:
        vessel = exp[exp["export_type"].str.contains("vessel|total|lng", case=False, na=False)]
        if not vessel.empty:
            # Prefer total vessel LNG exports if multiple series exist
            top_type = vessel.groupby("export_type")["bcfd"].mean().idxmax()
            exp = vessel[vessel["export_type"] == top_type]
    exp = exp.groupby("month_date", as_index=False)["bcfd"].sum().sort_values("month_date")
    m = panel.merge(exp, on="month_date", how="inner")
    m = m[(m["month_date"] >= pd.Timestamp(start_date)) & (m["bcfd"] > 0.5)].copy()
    m["dlog_bcfd"] = np.log(m["bcfd"]).diff()
    m["lag_best_arb"] = m[["arb_eu_srmc", "arb_asia_srmc"]].max(axis=1).shift(1)
    m["lag_best_full"] = m[["arb_eu_full_cycle", "arb_asia_full_cycle"]].max(axis=1).shift(1)
    m["lag_shutin_flag"] = (m["lag_best_full"] <= 0.0).astype(float)
    m = m.dropna(subset=["dlog_bcfd", "lag_best_arb"])
    if len(m) < 24:
        return {"n_months": float(len(m))}

    cols = ["lag_best_arb"]
    has_shutin = int(m["lag_shutin_flag"].nunique()) >= 2
    if has_shutin:
        cols.append("lag_shutin_flag")
    X = np.column_stack([np.ones(len(m), dtype=float), m[cols].to_numpy(dtype=float)])
    y = m["dlog_bcfd"].to_numpy(dtype=float)
    fit = _ols_newey_west_hac(y, X, maxlags=3)
    beta = np.asarray(fit["beta"])
    tvals = np.asarray(fit["tvals"])
    pvals = np.asarray(fit["pvals"])
    return {
        "n_months": float(len(m)),
        "r2": float(fit["r2"]),
        "n_shutin_months": int(m["lag_shutin_flag"].sum()),
        "coef_lag_shutin_dlog": float(beta[2]) if has_shutin else 0.0,
        "t_lag_shutin": float(tvals[2]) if has_shutin else 0.0,
        "p_lag_shutin": float(pvals[2]) if has_shutin else 1.0,
        "coef_lag_arb_dlog": float(beta[1]),
        "t_lag_arb": float(tvals[1]),
        "latest_bcfd": float(m["bcfd"].iloc[-1]),
    }


def charter_rate_sensitivity_grid(
    panel: pd.DataFrame,
    charter_rates_usd_day: list[float] | None = None,
    *,
    start_date: str = "2016-01-01",
) -> list[dict[str, float]]:
    """Evaluate Panama vs Cape rerouting breakeven across spot LNGC charter rates."""
    rates = charter_rates_usd_day or [30_000.0, 65_000.0, 120_000.0, 200_000.0, 300_000.0]
    out: list[dict[str, float]] = []
    for rate in rates:
        sp = LNGVoyageSpec(charter_rate_usd_day=rate)
        p_pan = compute_lng_netback_panel(panel, spec=sp, use_cape_for_asia=False)
        p_cape = compute_lng_netback_panel(panel, spec=sp, use_cape_for_asia=True)
        sub_p = p_pan[p_pan["month_date"] >= pd.Timestamp(start_date)]
        sub_c = p_cape[p_cape["month_date"] >= pd.Timestamp(start_date)]
        out.append(
            {
                "charter_usd_day": float(rate),
                "nwe_logistics_usd_mmbtu": round(float(sub_p["logistics_eu"].mean()), 3),
                "asia_panama_logistics_usd_mmbtu": round(float(sub_p["logistics_asia_panama"].mean()), 3),
                "asia_cape_logistics_usd_mmbtu": round(float(sub_c["logistics_asia_cape"].mean()), 3),
                "cape_vs_panama_penalty_usd_mmbtu": round(
                    float((sub_c["logistics_asia_cape"] - sub_p["logistics_asia_panama"]).mean()), 3
                ),
                "mean_flex_srmc_usd_mmbtu": round(float(sub_p["best_basin_srmc"].mean()), 3),
            }
        )
    return out
