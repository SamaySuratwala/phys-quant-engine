"""CVXPY Multi-Crude Assay Blending & Refinery Slate Optimization Linear Program.

Models a 250,000 bbl/day US Gulf Coast Complex Coking Refinery optimizing a 5-crude
physical assay slate subject to real refining bottlenecks:
  - Atmospheric Crude Distillation Unit (CDU) capacity (min turndown & max nameplate)
  - Vacuum / Delayed Coker Heavy-Resid processing cap
  - Hydrotreater / Desulfurization (SRU) total sulfur load cap
  - Metallurgical API gravity operating envelope [API_min, API_max]
  - Pipeline / marine dock takeaway caps per crude grade (e.g., WCS pipeline limit)

Solves cleanly via CVXPY + Clarabel and extracts:
  1. Optimal physical crude slate (kbpd per grade) & product output slate (RBOB, ULSD,
     Jet-A, Resid/Fuel Oil, LPG).
  2. Exact Dual Shadow Prices ($/bbl on CDU, Coker/Resid, Sulfur SRU, Grade caps).
  3. Gross Product Worth (GPW) and Breakeven / Indifference Crude Values ($/bbl) — the
     exact methodology physical crude traders use to bid cargoes against Brent/WTI.
  4. Historical rolling LP backtest (2006-2026) driven by live FRED/DuckDB spot cracks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CrudeAssay:
    """Distillation assay & quality specs for a physical crude grade."""

    name: str
    api_gravity: float  # degrees API (higher = lighter)
    sulfur_wt_pct: float  # weight % sulfur (higher = sourer, consumes hydrotreater)
    # Fractional barrel yields (sum slightly > 1.00 due to refinery volumetric processing gain ~3%)
    yield_rbob: float
    yield_ulsd: float
    yield_jet: float
    yield_resid: float
    yield_lpg: float
    diff_vs_wti_usd_bbl: float  # Typical delivered USGC differential vs WTI Cushing ($/bbl)
    max_supply_kbpd: float  # Pipeline / terminal receipt limit (kbpd)
    variable_opex_usd_bbl: float = 2.40  # Energy + catalyst + utilities ($/bbl)


DEFAULT_USGC_ASSAYS: tuple[CrudeAssay, ...] = (
    CrudeAssay(
        name="WTI_Midland",
        api_gravity=42.0,
        sulfur_wt_pct=0.22,
        yield_rbob=0.47,
        yield_ulsd=0.31,
        yield_jet=0.11,
        yield_resid=0.07,
        yield_lpg=0.07,
        diff_vs_wti_usd_bbl=0.85,
        max_supply_kbpd=180.0,
        variable_opex_usd_bbl=2.10,
    ),
    CrudeAssay(
        name="Brent_Dated",
        api_gravity=38.3,
        sulfur_wt_pct=0.37,
        yield_rbob=0.43,
        yield_ulsd=0.34,
        yield_jet=0.11,
        yield_resid=0.10,
        yield_lpg=0.05,
        diff_vs_wti_usd_bbl=3.20,  # Overridden live by Brent - WTI when available
        max_supply_kbpd=150.0,
        variable_opex_usd_bbl=2.20,
    ),
    CrudeAssay(
        name="Mars_USGC",
        api_gravity=29.5,
        sulfur_wt_pct=1.95,
        yield_rbob=0.36,
        yield_ulsd=0.33,
        yield_jet=0.09,
        yield_resid=0.21,
        yield_lpg=0.04,
        diff_vs_wti_usd_bbl=-2.25,
        max_supply_kbpd=160.0,
        variable_opex_usd_bbl=2.85,
    ),
    CrudeAssay(
        name="WCS_Heavy_Sour",
        api_gravity=20.5,
        sulfur_wt_pct=3.50,
        yield_rbob=0.28,
        yield_ulsd=0.30,
        yield_jet=0.06,
        yield_resid=0.35,
        yield_lpg=0.03,
        diff_vs_wti_usd_bbl=-13.50,  # Deep heavy-sour discount (Hardisty + pipe to USGC)
        max_supply_kbpd=110.0,
        variable_opex_usd_bbl=3.60,
    ),
    CrudeAssay(
        name="Bonny_Light",
        api_gravity=35.4,
        sulfur_wt_pct=0.14,
        yield_rbob=0.40,
        yield_ulsd=0.39,  # Middle-distillate rich West African grade!
        yield_jet=0.12,
        yield_resid=0.08,
        yield_lpg=0.04,
        diff_vs_wti_usd_bbl=4.40,
        max_supply_kbpd=120.0,
        variable_opex_usd_bbl=2.15,
    ),
)


@dataclass(frozen=True)
class RefineryUnitLimits:
    """Physical processing unit constraints for a 250 kbpd USGC Complex Coking Refinery."""

    cdu_max_kbpd: float = 250.0
    cdu_min_kbpd: float = 150.0
    coker_resid_max_kbpd: float = 52.0  # Max heavy vacuum resid feed into coker
    max_blend_sulfur_wt_pct: float = 1.65  # Hydrotreater / SRU sulfur ceiling
    min_blend_api: float = 28.0  # Metallurgy / fouling lower API bound
    max_blend_api: float = 41.0  # Overhead vapor condenser upper API bound


@dataclass(frozen=True)
class ProductPriceDeck:
    """Market prices ($/bbl) for crude benchmarks and refined products."""

    wti_bbl: float
    brent_bbl: float
    rbob_bbl: float
    ulsd_bbl: float
    jet_bbl: float
    resid_bbl: float
    lpg_bbl: float


def compute_gross_product_worth(assay: CrudeAssay, deck: ProductPriceDeck) -> float:
    """Gross Product Worth ($/bbl) before crude cost and unit processing opex."""
    return float(
        assay.yield_rbob * deck.rbob_bbl
        + assay.yield_ulsd * deck.ulsd_bbl
        + assay.yield_jet * deck.jet_bbl
        + assay.yield_resid * deck.resid_bbl
        + assay.yield_lpg * deck.lpg_bbl
    )


def solve_refinery_slate_lp(
    deck: ProductPriceDeck,
    *,
    assays: tuple[CrudeAssay, ...] = DEFAULT_USGC_ASSAYS,
    limits: RefineryUnitLimits | None = None,
    crude_price_overrides: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Solve the multi-crude physical refinery LP and extract dual shadow prices."""
    lim = limits or RefineryUnitLimits()
    n = len(assays)
    overrides = crude_price_overrides or {}

    gpw = np.array([compute_gross_product_worth(a, deck) for a in assays], dtype=float)
    crude_cost = np.zeros(n, dtype=float)
    for i, a in enumerate(assays):
        if a.name in overrides:
            crude_cost[i] = float(overrides[a.name])
        elif a.name == "Brent_Dated":
            crude_cost[i] = float(deck.brent_bbl + 1.10)  # Delivered USGC freight
        else:
            crude_cost[i] = float(deck.wti_bbl + a.diff_vs_wti_usd_bbl)

    opex = np.array([a.variable_opex_usd_bbl for a in assays], dtype=float)
    net_unit_margin = gpw - crude_cost - opex

    resid_yields = np.array([a.yield_resid for a in assays], dtype=float)
    sulfur_pcts = np.array([a.sulfur_wt_pct for a in assays], dtype=float)
    apis = np.array([a.api_gravity for a in assays], dtype=float)
    supply_caps = np.array([a.max_supply_kbpd for a in assays], dtype=float)

    x = cp.Variable(n, nonneg=True)  # kbpd intake per crude grade

    c_cdu_max = cp.sum(x) <= lim.cdu_max_kbpd
    c_cdu_min = cp.sum(x) >= lim.cdu_min_kbpd
    c_coker = resid_yields @ x <= lim.coker_resid_max_kbpd
    # Linearized blend quality constraints: sum(s_i * x_i) <= S_max * sum(x_i)
    c_sulfur = (sulfur_pcts - lim.max_blend_sulfur_wt_pct) @ x <= 0.0
    c_api_min = (lim.min_blend_api - apis) @ x <= 0.0
    c_api_max = (apis - lim.max_blend_api) @ x <= 0.0
    c_supply = x <= supply_caps

    constraints = [c_cdu_max, c_cdu_min, c_coker, c_sulfur, c_api_min, c_api_max, c_supply]
    # Maximize daily net margin ($k/day = kbpd * $/bbl)
    prob = cp.Problem(cp.Maximize(net_unit_margin @ x), constraints)
    prob.solve(solver=cp.CLARABEL)

    if prob.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or x.value is None:
        raise RuntimeError(f"Refinery LP failed with status={prob.status}")

    xv = np.maximum(np.asarray(x.value, dtype=float), 0.0)
    total_kbpd = float(np.sum(xv))
    daily_margin_kusd = float(net_unit_margin @ xv)
    margin_per_bbl = daily_margin_kusd / max(total_kbpd, 1e-6)
    annual_ebitda_musd = daily_margin_kusd * 365.0 / 1000.0

    # Dual shadow prices ($/bbl of constraint relaxation)
    lam_cdu = float(c_cdu_max.dual_value or 0.0)
    lam_coker = float(c_coker.dual_value or 0.0)
    lam_sulfur = float(c_sulfur.dual_value or 0.0)
    lam_api_min = float(c_api_min.dual_value or 0.0)
    lam_api_max = float(c_api_max.dual_value or 0.0)
    lam_supply = np.asarray(c_supply.dual_value if c_supply.dual_value is not None else np.zeros(n), dtype=float)

    # Indifference / breakeven crude value ($/bbl): max price refinery would pay for 1 marginal bbl
    # accounting for bottleneck shadow costs!
    breakeven_values: dict[str, float] = {}
    grade_rows: list[dict[str, float | str]] = []
    for i, a in enumerate(assays):
        bottleneck_charge = (
            lam_cdu
            + lam_coker * a.yield_resid
            + lam_sulfur * (a.sulfur_wt_pct - lim.max_blend_sulfur_wt_pct)
            + lam_api_min * (lim.min_blend_api - a.api_gravity)
            + lam_api_max * (a.api_gravity - lim.max_blend_api)
        )
        indiff_price = float(gpw[i] - opex[i] - bottleneck_charge)
        breakeven_values[a.name] = indiff_price
        grade_rows.append(
            {
                "crude": a.name,
                "intake_kbpd": round(float(xv[i]), 2),
                "share_pct": round(100.0 * float(xv[i]) / max(total_kbpd, 1e-6), 1),
                "gpw_usd_bbl": round(float(gpw[i]), 2),
                "crude_cost_usd_bbl": round(float(crude_cost[i]), 2),
                "unconstrained_margin_usd_bbl": round(float(net_unit_margin[i]), 2),
                "breakeven_value_usd_bbl": round(indiff_price, 2),
                "supply_cap_shadow_usd_bbl": round(float(lam_supply[i]), 2),
            }
        )

    blend_api = float(np.dot(apis, xv) / max(total_kbpd, 1e-6))
    blend_sulfur = float(np.dot(sulfur_pcts, xv) / max(total_kbpd, 1e-6))
    resid_kbpd = float(np.dot(resid_yields, xv))

    return {
        "status": str(prob.status),
        "total_throughput_kbpd": round(total_kbpd, 2),
        "cdu_utilization_pct": round(100.0 * total_kbpd / lim.cdu_max_kbpd, 1),
        "net_margin_usd_bbl": round(margin_per_bbl, 3),
        "daily_margin_kusd": round(daily_margin_kusd, 1),
        "annual_margin_musd": round(annual_ebitda_musd, 2),
        "blend_api": round(blend_api, 2),
        "blend_sulfur_wt_pct": round(blend_sulfur, 3),
        "coker_resid_kbpd": round(resid_kbpd, 2),
        "shadow_prices": {
            "cdu_capacity_usd_bbl": round(lam_cdu, 3),
            "coker_resid_usd_bbl": round(lam_coker, 3),
            "sulfur_sru_usd_per_pct_bbl": round(lam_sulfur, 3),
            "api_min_usd_per_deg_bbl": round(lam_api_min, 3),
            "api_max_usd_per_deg_bbl": round(lam_api_max, 3),
        },
        "grades": grade_rows,
        "breakeven_values": breakeven_values,
    }


def backtest_historical_refinery_lp(
    fred_wide: pd.DataFrame,
    *,
    limits: RefineryUnitLimits | None = None,
    freq: str = "ME",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run rolling multi-crude refinery LP on live historical FRED spot product & crude series.

    Expects ``fred_wide`` indexed by date with columns ``DCOILWTICO``, ``DCOILBRENTEU``,
    ``DGASNYH`` ($/gal), ``DDFUELNYH`` ($/gal), ``DPROPANEMBTX`` ($/gal).
    Compares optimal multi-crude LP margin vs a static 100% WTI Midland base case to
    quantify the exact physical **Crude-Selection & Blending Optionality Alpha ($/bbl)**.
    """
    req = ["DCOILWTICO", "DCOILBRENTEU", "DGASNYH", "DDFUELNYH", "DPROPANEMBTX"]
    df = fred_wide[req].dropna().resample(freq).mean().dropna()
    # Build ONE Disciplined Parametrized Program (DPP) in CVXPY so 300+ monthly solves
    # compile once and execute in <0.5s with minimal memory footprint!
    lim = limits or RefineryUnitLimits()
    assays = DEFAULT_USGC_ASSAYS
    n = len(assays)
    resid_yields = np.array([a.yield_resid for a in assays], dtype=float)
    sulfur_pcts = np.array([a.sulfur_wt_pct for a in assays], dtype=float)
    apis = np.array([a.api_gravity for a in assays], dtype=float)
    supply_caps = np.array([a.max_supply_kbpd for a in assays], dtype=float)
    opex = np.array([a.variable_opex_usd_bbl for a in assays], dtype=float)

    x_var = cp.Variable(n, nonneg=True)
    margin_param = cp.Parameter(n)
    c_cdu_max = cp.sum(x_var) <= lim.cdu_max_kbpd
    c_cdu_min = cp.sum(x_var) >= lim.cdu_min_kbpd
    c_coker = resid_yields @ x_var <= lim.coker_resid_max_kbpd
    c_sulfur = (sulfur_pcts - lim.max_blend_sulfur_wt_pct) @ x_var <= 0.0
    c_api_min = (lim.min_blend_api - apis) @ x_var <= 0.0
    c_api_max = (apis - lim.max_blend_api) @ x_var <= 0.0
    c_supply = x_var <= supply_caps
    prob = cp.Problem(
        cp.Maximize(margin_param @ x_var),
        [c_cdu_max, c_cdu_min, c_coker, c_sulfur, c_api_min, c_api_max, c_supply],
    )

    rows: list[dict[str, Any]] = []
    for dt, r in df.iterrows():
        wti = float(r["DCOILWTICO"])
        brent = float(r["DCOILBRENTEU"])
        if wti <= 5.0 or brent <= 5.0:
            continue
        rbob = float(r["DGASNYH"]) * 42.0
        ulsd = float(r["DDFUELNYH"]) * 42.0
        jet = ulsd * 0.985  # Jet-A historical USGC basis (~98.5% ULSD)
        resid = wti * 0.80  # HSFO 3.5% resid (~80% of crude)
        lpg = float(r["DPROPANEMBTX"]) * 42.0
        deck = ProductPriceDeck(
            wti_bbl=wti,
            brent_bbl=brent,
            rbob_bbl=rbob,
            ulsd_bbl=ulsd,
            jet_bbl=jet,
            resid_bbl=resid,
            lpg_bbl=lpg,
        )
        gpw = np.array([compute_gross_product_worth(a, deck) for a in assays], dtype=float)
        crude_cost = np.array(
            [deck.brent_bbl + 1.10 if a.name == "Brent_Dated" else deck.wti_bbl + a.diff_vs_wti_usd_bbl for a in assays],
            dtype=float,
        )
        net_u = gpw - crude_cost - opex
        margin_param.value = net_u
        prob.solve(solver=cp.CLARABEL)
        if prob.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or x_var.value is None:
            continue
        xv = np.maximum(np.asarray(x_var.value, dtype=float), 0.0)
        tot = max(float(np.sum(xv)), 1e-6)
        lp_m = float(net_u @ xv) / tot
        # Benchmark: static 100% WTI Midland run (no crude blending optionality)
        wti_assay = assays[0]
        static_wti_margin = float(net_u[0])
        _ = wti_assay
        grade_map = {assays[i].name: round(100.0 * float(xv[i]) / tot, 1) for i in range(n)}
        rows.append(
            {
                "date": dt,
                "wti_bbl": wti,
                "brent_wti_spread": brent - wti,
                "crack_321_usd_bbl": (2.0 * rbob + ulsd) / 3.0 - wti,
                "lp_margin_usd_bbl": round(lp_m, 3),
                "static_wti_margin_usd_bbl": round(static_wti_margin, 3),
                "blending_alpha_usd_bbl": round(lp_m - static_wti_margin, 3),
                "coker_shadow_usd_bbl": round(float(c_coker.dual_value or 0.0), 3),
                "sulfur_shadow_usd_pct": round(float(c_sulfur.dual_value or 0.0), 3),
                "share_wti": grade_map.get("WTI_Midland", 0.0),
                "share_brent": grade_map.get("Brent_Dated", 0.0),
                "share_mars": grade_map.get("Mars_USGC", 0.0),
                "share_wcs": grade_map.get("WCS_Heavy_Sour", 0.0),
                "share_bonny": grade_map.get("Bonny_Light", 0.0),
            }
        )

    hist = pd.DataFrame(rows)
    if hist.empty:
        raise ValueError("No valid historical refinery LP periods")

    summary = {
        "n_periods": int(len(hist)),
        "start_date": str(hist["date"].min().date()),
        "end_date": str(hist["date"].max().date()),
        "mean_lp_margin_usd_bbl": round(float(hist["lp_margin_usd_bbl"].mean()), 2),
        "mean_static_wti_margin_usd_bbl": round(float(hist["static_wti_margin_usd_bbl"].mean()), 2),
        "mean_blending_alpha_usd_bbl": round(float(hist["blending_alpha_usd_bbl"].mean()), 2),
        "annual_blending_alpha_250kbpd_musd": round(
            float(hist["blending_alpha_usd_bbl"].mean()) * 250.0 * 365.0 / 1000.0, 1
        ),
        "mean_coker_shadow_usd_bbl": round(float(hist["coker_shadow_usd_bbl"].mean()), 2),
        "mean_sulfur_shadow_usd_pct": round(float(hist["sulfur_shadow_usd_pct"].mean()), 2),
        "mean_slate_share_pct": {
            "WTI_Midland": round(float(hist["share_wti"].mean()), 1),
            "Brent_Dated": round(float(hist["share_brent"].mean()), 1),
            "Mars_USGC": round(float(hist["share_mars"].mean()), 1),
            "WCS_Heavy_Sour": round(float(hist["share_wcs"].mean()), 1),
            "Bonny_Light": round(float(hist["share_bonny"].mean()), 1),
        },
        "peak_margin_event": {
            "date": str(hist.loc[hist["lp_margin_usd_bbl"].idxmax(), "date"].date()),
            "lp_margin_usd_bbl": round(float(hist["lp_margin_usd_bbl"].max()), 2),
            "crack_321_usd_bbl": round(float(hist.loc[hist["lp_margin_usd_bbl"].idxmax(), "crack_321_usd_bbl"]), 2),
        },
    }
    return hist, summary
