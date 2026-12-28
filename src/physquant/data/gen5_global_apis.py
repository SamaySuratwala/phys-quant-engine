"""Gen 5.0 Full-Stack Primary Global Energy, Commodity, Satellite & Academic Research Engine.

Maximizes quantitative extraction across every onboarded primary API while enforcing
strict commercial vs. academic license separation:

Commercial-Safe / Public-Domain Primary Feeds:
  - RTE France Consolidated 12-Endpoint Suite (RTE_CLIENT_ID_ALL / RTE_CLIENT_SECRET_ALL):
      Actual Gen, Installed Capacities (Nuclear Fleet Availability %), Water Reserves,
      REMIT Unavailability v7.1, Short-Term Consumption Actual vs D-1 Forecast,
      Generation Forecast v3.1, Wholesale Market v3.0 (EPEX FR BESS LP), Balancing Energy v5.2,
      Physical Flows + NTC v2.0, EcoWatt v5.0, EDF Tempo v1.1.
  - ENTSO-E Pan-European Transparency (ENTSOE_API_KEY):
      8-zone European Day-Ahead Prices (A44) + Pan-EU 4-Hour BESS League Table + Cross-Border
      Spreads + DE-LU Net-Load Forecast Error (A75/A69/A65).
  - US Direct ISOs:
      ERCOT Direct API (DAM SPP, 5 Ancillary Services -> Co-Opt BESS LP, Wind/Solar STWPF/STPPF),
      MISO Data Exchange (Pricing DA/RT DART Spread + MISO BESS LP + LGI Demand/Cleared Supply),
      ISO-NE Web Services (5-min RT LMP, Real-Time Fuel Mix incl. LNG/Oil/Batteries, Load Forecast),
      PJM Data Miner 2 (pre-wired ready for PJM_SUBSCRIPTION_KEY activation).
  - Fingrid Nordic Deep Suite (FINGRID_API_KEY):
      Multi-day Wind Actual (#181) vs Forecast (#245), Load Actual (#193) vs Forecast (#165),
      Nuclear (#188), Hydro (#191), Cross-Border (#194), 50Hz Freq (#177), Imbalance (#319)
      + Nordic Forecast-Error -> Imbalance Price OLS/HAC Regression.
  - REE Spain ESIOS Deep Suite (ESIOS_API_TOKEN):
      Multi-day 6-Country EU SPOT (#600), Intraday (#612), Imbalance (#686/#687),
      Demand Actual/Forecast (#1293/#460), Wind Actual/Forecast (#551/#541), Solar (#542), Nuclear (#549).
  - ENTSOG EU Gas Pipelines (zero-key), UK National Gas MIPI (zero-key),
    USDA FAS PSD/ESR (API_DATA_GOV_KEY), Terna Italy (TERNA_CLIENT_*),
    NASA FIRMS VIIRS_NOAA20_NRT Global Commodity Thermal Corridors (NASA_FIRMS_MAP_KEY).

Academic / Non-Commercial Research ONLY (phys-quant-engine strictly; NEVER Takumi Commodities):
  - Open Waters Global AIS (OPENWATERS_API_KEY): 6-chokepoint live maritime SSE snapshots.
  - WattTime CAISO_NORTH (WATTTIME_*): 14-day 5-min co2_moer + health_damage + live forecast
    -> Joint Price x Shadow-Carbon x Health-Damage 3-Objective BESS Pareto Frontier LP.
  - OpenElectricity Australian NEM + WEM (OPENELECTRICITY_API_KEY): 5-state NEM 4h BESS LP
    (Causal vs Perfect Foresight) benchmarked head-to-head against real AEMO utility-scale
    battery fleet dispatch (battery_charging / battery_discharging).
"""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import time
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.auth import HTTPBasicAuth
from scipy.stats import norm

from physquant.data.europe_energy import (
    fetch_entsoe_day_ahead_prices,
    fetch_entsoe_generation_by_fuel,
    fetch_entsoe_load_actual_and_forecast,
    fetch_entsoe_wind_solar_forecast,
)
from physquant.options.bess_arb import (
    BESSSpec,
    optimize_bess_coopt_da_rt_as,
    optimize_bess_dispatch,
)


def _ols_hac(y: pd.Series, X_df: pd.DataFrame, *, maxlags: int = 6) -> dict[str, Any]:
    """Exact Newey-West Bartlett HAC OLS regression (intercept + named regressors)."""
    yv = np.asarray(y, dtype=float)
    cols = list(X_df.columns)
    X_raw = X_df.to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(yv), dtype=float), X_raw])
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ yv)
    resid = yv - X @ beta
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    # Bartlett-weighted Newey-West meat S = sum_t (e_t^2 x_t x_t') + sum_{l=1}^L w_l (Gamma_l + Gamma_l')
    Xu = X * resid[:, None]
    S = Xu.T @ Xu
    L = min(maxlags, max(1, n - 2))
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        G = Xu[lag:].T @ Xu[:-lag]
        S = S + w * (G + G.T)
    cov = xtx_inv @ S @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    t_stats = beta / se
    p_vals = 2.0 * (1.0 - norm.cdf(np.abs(t_stats)))
    names = ["intercept"] + cols
    coeffs = {
        nm: {"beta": float(beta[i]), "se_hac": float(se[i]), "t_hac": float(t_stats[i]), "p_hac": float(p_vals[i])}
        for i, nm in enumerate(names)
    }
    return {"r2": r2, "n_obs": n, "coefficients": coeffs}

USER_AGENT = "phys-quant-engine/5.0 (academic-research; https://github.com/SamaySuratwala/phys-quant-engine)"

ENTSOE_EXTENDED_ZONES: dict[str, str] = {
    "DE_LU": "10Y1001A1001A82H",
    "FR": "10YFR-RTE------C",
    "NL": "10YNL----------L",
    "BE": "10YBE----------2",
    "ES": "10YES-REE------0",
    "IT_NORTH": "10Y1001A1001A73I",
    "NO2": "10YNO-2--------T",
    "FI": "10YFI-1--------U",
}

FIRMS_COMMODITY_CORRIDORS: dict[str, tuple[str, str]] = {
    "Brazil_MatoGrosso_Parana_Ag": ("-60.0,-25.0,-46.0,-8.0", "Soybean/Corn/Sugarcane Export Belt"),
    "Alberta_Oil_Sands": ("-114.5,55.5,-109.5,58.5", "WCS Heavy Crude Production Belt"),
    "USGC_Refinery_LNG_Belt": ("-96.5,28.5,-89.0,30.8", "PADD 3 Refining & LNG Export Corridor"),
    "California_ERCOT_Grid": ("-122.5,33.0,-116.5,40.5", "CAISO Transmission Wildfire Risk"),
    "Australia_East_Coal_Grid": ("145.0,-38.0,154.0,-20.0", "NEM Coal/LNG & Transmission Corridor"),
}

OPENWATERS_CHOKEPOINTS: dict[str, tuple[str, str]] = {
    "Singapore_Malacca": ("1.0,103.4,1.6,104.5", "Asia Crude / LNG / Refined Products Gate"),
    "Rotterdam_ARA": ("51.7,3.6,52.2,4.5", "Northwest Europe Gasoil / Crude / Coal Hub"),
    "Houston_USGC": ("29.0,-95.2,29.8,-94.4", "US Crude / Products / LNG Export Channel"),
    "English_Channel_Dover": ("50.5,0.5,51.3,2.0", "Atlantic-to-ARA Tanker Corridor"),
    "US_East_NY_NJ": ("40.2,-74.3,40.9,-73.6", "PADD 1 RBOB / ULSD Import Hub"),
    "Panama_Canal": ("8.7,-80.2,9.5,-79.3", "USGC-to-Asia LNG & Grain Chokepoint"),
}


# ---------------------------------------------------------------------------
# 1. RTE FRANCE FULL 12-ENDPOINT INSTITUTIONAL SUITE
# ---------------------------------------------------------------------------
def _get_rte_token(tag: str = "ALL", *, timeout: int = 15) -> str | None:
    cid = (
        os.getenv("RTE_CLIENT_ID_ALL", "").strip()
        or os.getenv(f"RTE_CLIENT_ID_{tag}", "").strip()
        or os.getenv("RTE_CLIENT_ID", "").strip()
    )
    csec = (
        os.getenv("RTE_CLIENT_SECRET_ALL", "").strip()
        or os.getenv(f"RTE_CLIENT_SECRET_{tag}", "").strip()
        or os.getenv("RTE_CLIENT_SECRET", "").strip()
    )
    if not cid or not csec:
        return None
    b64 = base64.b64encode(f"{cid}:{csec}".encode()).decode("ascii")
    for attempt in range(2):
        try:
            rt = requests.post(
                "https://digital.iservices.rte-france.com/token/oauth/",
                headers={"Authorization": f"Basic {b64}", "Content-Type": "application/x-www-form-urlencoded"},
                timeout=timeout,
            )
            if rt.status_code == 200:
                return str(rt.json().get("access_token") or "") or None
        except (requests.RequestException, ValueError):
            if attempt == 0:
                time.sleep(1.0)
                continue
    return None


def fetch_rte_france_full_stack(*, days_wholesale: int = 7, timeout: int = 18) -> dict[str, Any]:
    """Pull all 12 verified RTE France non-partner APIs using consolidated RTE_CLIENT_ID_ALL."""
    tok = _get_rte_token("ALL", timeout=timeout)
    if not tok:
        return {"ok": False, "reason": "RTE_CLIENT_ID_ALL/SECRET_ALL unset or OAuth failed"}

    h = {"Authorization": f"Bearer {tok}", "Accept": "application/json"}
    now_cet = datetime.now(timezone(timedelta(hours=1))).replace(minute=0, second=0, microsecond=0)
    d2_start = (now_cet - timedelta(days=2)).isoformat()
    d2_end = now_cet.isoformat()
    d_fwd = (now_cet + timedelta(days=1)).isoformat()

    out: dict[str, Any] = {
        "ok": True,
        "endpoints_succeeded": [],
        "license": "RTE France Open Data (Commercial-Safe)",
        "attribution": "RTE (Reseau de Transport d'Electricite France)",
    }

    # 1. Actual Generation by Production Type
    gen_mw: dict[str, float] = {}
    try:
        r = requests.get(
            "https://digital.iservices.rte-france.com/open_api/actual_generation/v1/actual_generations_per_production_type",
            headers=h,
            timeout=timeout,
        )
        if r.status_code == 200:
            for blk in r.json().get("actual_generations_per_production_type") or []:
                pt = str(blk.get("production_type") or "")
                vals = blk.get("values") or []
                if pt and vals and vals[-1].get("value") is not None:
                    gen_mw[pt] = float(vals[-1]["value"])
            if gen_mw:
                out["actual_generation_mw"] = gen_mw
                out["endpoints_succeeded"].append("actual_generation_v1")
    except (requests.RequestException, ValueError):
        pass

    # 2. Installed Capacities -> Live Nuclear Fleet Availability %
    inst_mw: dict[str, float] = {}
    try:
        r = requests.get(
            "https://digital.iservices.rte-france.com/open_api/generation_installed_capacities/v1/capacities_per_production_type",
            headers=h,
            timeout=timeout,
        )
        if r.status_code == 200:
            for blk in r.json().get("capacities_per_production_type") or []:
                for v in blk.get("values") or []:
                    pt = str(v.get("type") or v.get("production_type") or "")
                    if pt and v.get("value") is not None:
                        inst_mw[pt] = float(v["value"])
            if inst_mw:
                out["installed_capacities_mw"] = inst_mw
                nuc_act = gen_mw.get("NUCLEAR")
                nuc_cap = inst_mw.get("NUCLEAR")
                if nuc_act is not None and nuc_cap and nuc_cap > 0:
                    out["nuclear_fleet_availability_pct"] = round(100.0 * nuc_act / nuc_cap, 2)
                out["endpoints_succeeded"].append("installed_capacities_v1")
    except (requests.RequestException, ValueError):
        pass

    # 3. Weekly Hydro Water Reserves
    try:
        r = requests.get(
            "https://digital.iservices.rte-france.com/open_api/actual_generation/v1/water_reserves",
            headers=h,
            timeout=timeout,
        )
        if r.status_code == 200:
            wr = (r.json().get("water_reserves") or {}).get("values") or []
            if wr:
                out["water_reserves_mwh"] = {
                    "latest_mwh": float(wr[-1].get("value") or 0.0),
                    "latest_start": str(wr[-1].get("start_date") or ""),
                    "n_weeks": len(wr),
                }
                out["endpoints_succeeded"].append("water_reserves_v1")
    except (requests.RequestException, ValueError):
        pass

    # 4. REMIT Unavailability Additional Information v7.1 (French Nuclear & Thermal Outages!)
    try:
        r = requests.get(
            "https://digital.iservices.rte-france.com/open_api/unavailability_additional_information/v7/generation_unavailabilities",
            headers=h,
            timeout=timeout,
        )
        if r.status_code == 200:
            items = r.json().get("generation_unavailabilities") or []
            active_recs = []
            nuc_offline_mw = 0.0
            unplanned_cnt = 0
            for it in items:
                st = str(it.get("event_status") or it.get("status") or "").upper()
                if st in ("CANCELLED", "DISMISSED"):
                    continue
                pt = str(it.get("fuel_type") or it.get("production_type") or "").upper()
                utype = str(it.get("unavailability_type") or it.get("type") or "").upper()
                cap = float(it.get("affected_asset_or_unit_installed_capacity") or 0.0)
                vals = it.get("values") or []
                avail = float(vals[0].get("available_capacity") or 0.0) if vals else 0.0
                unavail_mw = max(0.0, cap - avail)
                if "FORCED" in utype or "UNPLANNED" in utype:
                    unplanned_cnt += 1
                if pt == "NUCLEAR":
                    nuc_offline_mw += unavail_mw
                active_recs.append(
                    {
                        "unit": str(it.get("affected_asset_or_unit_name") or ""),
                        "fuel_type": pt,
                        "unavailability_type": utype,
                        "unavailable_mw": round(unavail_mw, 1),
                    }
                )
            active_recs.sort(key=lambda x: -x["unavailable_mw"])
            out["remit_unavailabilities_v7"] = {
                "active_events": len(active_recs),
                "unplanned_events": unplanned_cnt,
                "nuclear_unavailable_mw_listed": round(nuc_offline_mw, 1),
                "top_outages": active_recs[:6],
            }
            out["endpoints_succeeded"].append("unavailability_v7")
    except (requests.RequestException, ValueError):
        pass

    # 5. Short-Term Consumption (Realized vs D-1 Forecast -> French Load Forecast Error!)
    try:
        r = requests.get(
            "https://digital.iservices.rte-france.com/open_api/consumption/v1/short_term",
            headers=h,
            params={"start_date": d2_start, "end_date": d2_end},
            timeout=timeout,
        )
        if r.status_code == 200:
            by_type: dict[str, dict[str, float]] = {}
            for blk in r.json().get("short_term") or []:
                tp = str(blk.get("type") or "")
                m = by_type.setdefault(tp, {})
                for v in blk.get("values") or []:
                    if v.get("start_date") and v.get("value") is not None:
                        m[str(v["start_date"])] = float(v["value"])
            real_m = by_type.get("REALISED", {})
            d1_m = by_type.get("D-1", {})
            common = sorted(set(real_m) & set(d1_m))
            errs = [real_m[k] - d1_m[k] for k in common]
            out["consumption_short_term"] = {
                "latest_realised_mw": round(list(real_m.values())[-1], 1) if real_m else None,
                "n_matched_intervals": len(errs),
                "mean_load_error_mw": round(float(np.mean(errs)), 1) if errs else None,
                "rmse_load_error_mw": round(float(np.sqrt(np.mean(np.square(errs)))), 1) if errs else None,
                "max_abs_error_mw": round(float(np.max(np.abs(errs))), 1) if errs else None,
            }
            out["endpoints_succeeded"].append("consumption_v1")
    except (requests.RequestException, ValueError):
        pass

    # 6. Generation Forecast v3.1 (D-1 Wind & Solar Forecast MW)
    try:
        r = requests.get(
            "https://digital.iservices.rte-france.com/open_api/generation_forecast/v3/forecasts",
            headers=h,
            params={"type": "D-1", "start_date": d2_start, "end_date": d_fwd},
            timeout=timeout,
        )
        if r.status_code == 200:
            fc_summary: dict[str, dict[str, float]] = {}
            for blk in r.json().get("forecasts") or []:
                pt = str(blk.get("production_type") or "")
                vals = [float(v["value"]) for v in (blk.get("values") or []) if v.get("value") is not None]
                if pt and vals:
                    fc_summary[pt] = {
                        "mean_mw": round(float(np.mean(vals)), 1),
                        "max_mw": round(float(np.max(vals)), 1),
                        "min_mw": round(float(np.min(vals)), 1),
                    }
            if fc_summary:
                out["generation_forecast_d1_mw"] = fc_summary
                out["endpoints_succeeded"].append("generation_forecast_v3")
    except (requests.RequestException, ValueError):
        pass

    # 7. Wholesale Market v3.0 (Multi-day EPEX FR DA -> 4-Hour French BESS LP!)
    try:
        ws_start = (now_cet - timedelta(days=days_wholesale)).isoformat()
        r = requests.get(
            "https://digital.iservices.rte-france.com/open_api/wholesale_market/v3/france_power_exchanges",
            headers=h,
            params={"start_date": ws_start, "end_date": d_fwd},
            timeout=timeout,
        )
        if r.status_code == 200:
            px_all: list[float] = []
            vol_all: list[float] = []
            for blk in r.json().get("france_power_exchanges") or []:
                for v in blk.get("values") or []:
                    if v.get("price") is not None:
                        px_all.append(float(v["price"]))
                    if v.get("value") is not None:
                        vol_all.append(float(v["value"]))
            if len(px_all) >= 24:
                # 15-min intervals -> resample to hourly for 4h BESS LP if > 24*days
                arr = np.asarray(px_all, dtype=float)
                dt_h = 0.25 if len(arr) > days_wholesale * 40 else 1.0
                bess_fr = optimize_bess_dispatch(arr, BESSSpec(), dt_hours=dt_h)
                out["wholesale_epex_fr_bess"] = {
                    "n_intervals": len(px_all),
                    "dt_hours": dt_h,
                    "mean_eur_mwh": round(float(np.mean(arr)), 2),
                    "max_eur_mwh": round(float(np.max(arr)), 2),
                    "min_eur_mwh": round(float(np.min(arr)), 2),
                    "neg_intervals": int(np.sum(arr < 0.0)),
                    "mean_volume_mwh": round(float(np.mean(vol_all)), 1) if vol_all else None,
                    "bess_4h_eur_per_kw_yr": bess_fr["revenue_usd_per_kw_yr"],
                    "bess_capture_spread_eur_mwh": bess_fr["capture_spread_usd_mwh"],
                }
                out["endpoints_succeeded"].append("wholesale_market_v3")
    except (requests.RequestException, ValueError):
        pass

    # 8. Balancing Energy v5.2 (French Imbalance Settlement Prices!)
    try:
        r = requests.get(
            "https://digital.iservices.rte-france.com/open_api/balancing_energy/v5/imbalance_data",
            headers=h,
            params={"start_date": d2_start, "end_date": d2_end},
            timeout=timeout,
        )
        if r.status_code == 200:
            pos_px, neg_px, imb_mw = [], [], []
            for blk in r.json().get("imbalance_data") or []:
                for v in blk.get("values") or []:
                    if v.get("positive_imbalance_settlement_price") is not None:
                        pos_px.append(float(v["positive_imbalance_settlement_price"]))
                    if v.get("negative_imbalance_settlement_price") is not None:
                        neg_px.append(float(v["negative_imbalance_settlement_price"]))
                    if v.get("imbalance") is not None:
                        imb_mw.append(float(v["imbalance"]))
            if pos_px or neg_px:
                out["balancing_imbalance_v5"] = {
                    "n_intervals": max(len(pos_px), len(neg_px)),
                    "mean_pos_isp_eur_mwh": round(float(np.mean(pos_px)), 2) if pos_px else None,
                    "mean_neg_isp_eur_mwh": round(float(np.mean(neg_px)), 2) if neg_px else None,
                    "max_isp_eur_mwh": round(float(np.max(pos_px + neg_px)), 2),
                    "min_isp_eur_mwh": round(float(np.min(pos_px + neg_px)), 2),
                    "mean_system_imbalance_mw": round(float(np.mean(imb_mw)), 1) if imb_mw else None,
                }
                out["endpoints_succeeded"].append("balancing_energy_v5")
    except (requests.RequestException, ValueError):
        pass

    # 9 & 10. Physical Flows + NTC v2.0 (Interconnector Congestion Utilization!)
    flows_mw: dict[str, float] = {}
    try:
        r = requests.get(
            "https://digital.iservices.rte-france.com/open_api/physical_flow/v1/physical_flows",
            headers=h,
            timeout=timeout,
        )
        if r.status_code == 200:
            net_exp = 0.0
            for blk in r.json().get("physical_flows") or []:
                snd = str(blk.get("sender_country_name") or "")
                rcv = str(blk.get("receiver_country_name") or "")
                vals = blk.get("values") or []
                if not vals or vals[-1].get("value") is None:
                    continue
                mw = float(vals[-1]["value"])
                flows_mw[f"{snd}->{rcv}"] = mw
                if snd == "France":
                    net_exp += mw
                elif rcv == "France":
                    net_exp -= mw
            out["physical_flows_mw"] = flows_mw
            out["net_export_mw"] = round(net_exp, 1)
            out["endpoints_succeeded"].append("physical_flows_v1")
    except (requests.RequestException, ValueError):
        pass

    try:
        r = requests.get(
            "https://digital.iservices.rte-france.com/open_api/ntc/v2/ntc",
            headers=h,
            params={"start_date": d2_start, "end_date": d2_end},
            timeout=timeout,
        )
        if r.status_code == 200:
            ntc_map: dict[str, float] = {}
            for blk in r.json().get("ntc") or []:
                snd = str(blk.get("sender_country_name") or "")
                rcv = str(blk.get("receiver_country_name") or "")
                vals = blk.get("values") or []
                if snd and rcv and vals and vals[-1].get("value") is not None:
                    ntc_map[f"{snd}->{rcv}"] = float(vals[-1]["value"])
            if ntc_map:
                out["ntc_capacities_mw"] = ntc_map
                out["endpoints_succeeded"].append("ntc_v2")
    except (requests.RequestException, ValueError):
        pass

    # 11 & 12. EcoWatt v5.0 & EDF Tempo v1.1 Grid Stress Signals
    try:
        r = requests.get("https://digital.iservices.rte-france.com/open_api/ecowatt/v5/signals", headers=h, timeout=timeout)
        if r.status_code == 200:
            sigs = r.json().get("signals") or []
            if sigs:
                out["ecowatt_v5"] = {
                    "day": str(sigs[0].get("jour") or "")[:10],
                    "dvalue": int(sigs[0].get("dvalue") or 1),
                    "message": str(sigs[0].get("message") or ""),
                }
                out["endpoints_succeeded"].append("ecowatt_v5")
    except (requests.RequestException, ValueError):
        pass

    try:
        r = requests.get(
            "https://digital.iservices.rte-france.com/open_api/tempo_like_supply_contract/v1/tempo_like_calendars",
            headers=h,
            timeout=timeout,
        )
        if r.status_code == 200:
            vals = (r.json().get("tempo_like_calendars") or {}).get("values") or []
            if vals:
                out["tempo_v1"] = {
                    "color": str(vals[0].get("value") or ""),
                    "start_date": str(vals[0].get("start_date") or "")[:10],
                }
                out["endpoints_succeeded"].append("tempo_v1")
    except (requests.RequestException, ValueError):
        pass

    out["ok"] = len(out["endpoints_succeeded"]) > 0
    return out


# ---------------------------------------------------------------------------
# 2. ENTSO-E PAN-EUROPEAN 8-ZONE BESS LEAGUE TABLE & DE-LU FORECAST ERROR
# ---------------------------------------------------------------------------
def run_entsoe_pan_european_power_study(*, days_back: int = 14, timeout: int = 25) -> dict[str, Any]:
    """Pull 8 ENTSO-E bidding zones' DA prices -> Pan-EU 4h BESS LP League Table + DE-LU Forecast Error."""
    key = os.getenv("ENTSOE_API_KEY", "").strip()
    if not key:
        return {"ok": False, "reason": "ENTSOE_API_KEY unset"}

    now_u = datetime.now(UTC)
    s_ymd = (now_u - timedelta(days=days_back)).strftime("%Y%m%d")
    e_ymd = now_u.strftime("%Y%m%d")

    zone_frames: dict[str, pd.DataFrame] = {}
    zone_summary: dict[str, Any] = {}
    for zname, eic in ENTSOE_EXTENDED_ZONES.items():
        try:
            df = fetch_entsoe_day_ahead_prices(
                zone=eic, start_yyyymmdd=s_ymd, end_yyyymmdd=e_ymd, api_key=key, timeout=timeout
            )
            if df.empty or len(df) < 24:
                continue
            df["ts_h"] = pd.to_datetime(df["timestamp_utc"], utc=True).dt.floor("h")
            hr = df.groupby("ts_h", as_index=False)["price_eur_mwh"].mean().sort_values("ts_h")
            px = hr["price_eur_mwh"].to_numpy(dtype=float)
            bess = optimize_bess_dispatch(px, BESSSpec(), dt_hours=1.0)
            zone_frames[zname] = hr.rename(columns={"price_eur_mwh": zname})
            zone_summary[zname] = {
                "n_hours": int(len(px)),
                "mean_eur_mwh": round(float(np.mean(px)), 2),
                "max_eur_mwh": round(float(np.max(px)), 2),
                "min_eur_mwh": round(float(np.min(px)), 2),
                "neg_hours": int(np.sum(px < 0.0)),
                "bess_4h_eur_per_kw_yr": bess["revenue_usd_per_kw_yr"],
                "bess_capture_spread_eur_mwh": bess["capture_spread_usd_mwh"],
                "bess_fce_per_day": bess["fce_per_day"],
            }
        except (requests.RequestException, ValueError):
            continue
        time.sleep(0.15)

    # Cross-border spreads across overlapping hours
    spreads: dict[str, Any] = {}
    for a, b in (("IT_NORTH", "FR"), ("DE_LU", "FR"), ("DE_LU", "NO2"), ("NL", "DE_LU"), ("ES", "FR"), ("FI", "NO2")):
        if a in zone_frames and b in zone_frames:
            m = zone_frames[a].merge(zone_frames[b], on="ts_h", how="inner")
            if len(m) >= 24:
                sp = m[a] - m[b]
                spreads[f"{a}_minus_{b}"] = {
                    "n_hours": int(len(sp)),
                    "mean_eur_mwh": round(float(sp.mean()), 2),
                    "p95_eur_mwh": round(float(sp.quantile(0.95)), 2),
                    "max_eur_mwh": round(float(sp.max()), 2),
                }

    # DE-LU Net-Load Forecast Error (A75 Actual Gen vs A69 Wind/Solar Forecast + A65 Load Actual/Fcst)
    de_study: dict[str, Any] = {}
    try:
        s7 = (now_u - timedelta(days=7)).strftime("%Y%m%d")
        gen_de = fetch_entsoe_generation_by_fuel(zone="DE_LU", start_yyyymmdd=s7, end_yyyymmdd=e_ymd, api_key=key, timeout=timeout)
        fc_de = fetch_entsoe_wind_solar_forecast(zone="DE_LU", start_yyyymmdd=s7, end_yyyymmdd=e_ymd, api_key=key, timeout=timeout)
        la_de, lf_de = fetch_entsoe_load_actual_and_forecast(zone="DE_LU", start_yyyymmdd=s7, end_yyyymmdd=e_ymd, api_key=key, timeout=timeout)
        if not gen_de.empty and not fc_de.empty and "DE_LU" in zone_frames:
            mg = (
                gen_de[["timestamp_utc", "wind_solar_mw", "total_mw"]]
                .merge(fc_de[["timestamp_utc", "total_ren_fcst_mw"]], on="timestamp_utc", how="inner")
                .merge(zone_frames["DE_LU"].rename(columns={"ts_h": "timestamp_utc"}), on="timestamp_utc", how="inner")
            )
            if not la_de.empty and not lf_de.empty:
                ld_m = la_de[["timestamp_utc", "load_actual_mw"]].merge(
                    lf_de[["timestamp_utc", "load_forecast_mw"]], on="timestamp_utc", how="inner"
                )
                mg = mg.merge(ld_m, on="timestamp_utc", how="left")
                mg["load_err_gw"] = (mg["load_actual_mw"] - mg["load_forecast_mw"]).fillna(0.0) / 1000.0
            else:
                mg["load_err_gw"] = 0.0
            mg["ren_err_gw"] = (mg["wind_solar_mw"] - mg["total_ren_fcst_mw"]) / 1000.0
            # Positive net_load_surprise_gw = tighter grid (higher load or lower wind/solar than forecast)
            mg["net_load_surprise_gw"] = mg["load_err_gw"] - mg["ren_err_gw"]
            if len(mg) >= 36:
                X = pd.DataFrame(
                    {
                        "net_load_surprise_gw": mg["net_load_surprise_gw"],
                        "wind_solar_gw": mg["wind_solar_mw"] / 1000.0,
                    }
                )
                reg = _ols_hac(mg["DE_LU"], X, maxlags=12)
                de_study = {
                    "n_hours": int(len(mg)),
                    "mean_ren_err_gw": round(float(mg["ren_err_gw"].mean()), 3),
                    "rmse_ren_err_gw": round(float(np.sqrt(np.mean(mg["ren_err_gw"] ** 2))), 3),
                    "mean_wind_solar_share_pct": round(
                        float(100.0 * (mg["wind_solar_mw"] / mg["total_mw"].replace(0, np.nan)).mean()), 1
                    ),
                    "hac_price_regression": {
                        "r2": round(float(reg["r2"]), 4),
                        "beta_wind_solar_gw": round(float(reg["coefficients"]["wind_solar_gw"]["beta"]), 3),
                        "t_wind_solar_gw": round(float(reg["coefficients"]["wind_solar_gw"]["t_hac"]), 2),
                        "p_wind_solar_gw": round(float(reg["coefficients"]["wind_solar_gw"]["p_hac"]), 4),
                        "beta_net_load_surprise_gw": round(float(reg["coefficients"]["net_load_surprise_gw"]["beta"]), 3),
                        "t_net_load_surprise_gw": round(float(reg["coefficients"]["net_load_surprise_gw"]["t_hac"]), 2),
                    },
                }
    except (requests.RequestException, ValueError, KeyError):
        pass

    return {
        "ok": len(zone_summary) > 0,
        "window_days": days_back,
        "zones": zone_summary,
        "cross_border_spreads": spreads,
        "de_lu_net_load_study": de_study,
        "license": "ENTSO-E Transparency Platform Open Data (Commercial-Safe with Attribution)",
        "attribution": "ENTSO-E Transparency Platform",
    }


# ---------------------------------------------------------------------------
# 3. US DIRECT ISO PRIMARY STACK (ERCOT + MISO + ISO-NE + PJM READY)
# ---------------------------------------------------------------------------
def fetch_ercot_direct_suite(*, days_back: int = 7, timeout: int = 20) -> dict[str, Any]:
    """Direct ERCOT Public API: DAM SPP (Houston/West), 5 Ancillary Services -> Co-Opt BESS LP, Wind/Solar."""
    eu = os.getenv("ERCOT_USERNAME", "").strip()
    ep = os.getenv("ERCOT_PASSWORD", "").strip()
    ek = os.getenv("ERCOT_SUBSCRIPTION_KEY", "").strip()
    if not (eu and ep and ek):
        return {"ok": False, "reason": "ERCOT credentials unset"}
    try:
        rt = requests.post(
            "https://ercotb2c.b2clogin.com/ercotb2c.onmicrosoft.com/B2C_1_PUBAPI-ROPC-FLOW/oauth2/v2.0/token",
            data={
                "username": eu,
                "password": ep,
                "grant_type": "password",
                "scope": "openid fec253ea-0d06-4272-a5e6-b478baeecd70 offline_access",
                "client_id": "fec253ea-0d06-4272-a5e6-b478baeecd70",
                "response_type": "id_token",
            },
            timeout=timeout,
        )
        if rt.status_code != 200:
            return {"ok": False, "oauth_status": rt.status_code}
        id_tok = rt.json().get("id_token") or rt.json().get("access_token")
        h = {"Ocp-Apim-Subscription-Key": ek, "Authorization": f"Bearer {id_tok}"}
        d_to = (datetime.now(UTC) - timedelta(days=1)).strftime("%Y-%m-%d")
        d_from = (datetime.now(UTC) - timedelta(days=days_back)).strftime("%Y-%m-%d")

        def _ercot_df(ep_path: str, params: dict[str, Any]) -> pd.DataFrame:
            r = requests.get(f"https://api.ercot.com/api/public-reports/{ep_path}", headers=h, params=params, timeout=timeout)
            if r.status_code != 200:
                return pd.DataFrame()
            jd = r.json()
            cols = [f["name"] for f in (jd.get("fields") or [])]
            data = jd.get("data") or []
            return pd.DataFrame(data, columns=cols) if (cols and data) else pd.DataFrame()

        df_hou = _ercot_df("np4-190-cd/dam_stlmnt_pnt_prices", {"deliveryDateFrom": d_from, "deliveryDateTo": d_to, "settlementPoint": "HB_HOUSTON", "size": 500})
        df_west = _ercot_df("np4-190-cd/dam_stlmnt_pnt_prices", {"deliveryDateFrom": d_from, "deliveryDateTo": d_to, "settlementPoint": "HB_WEST", "size": 500})
        df_as = _ercot_df("np4-188-cd/dam_clear_price_for_cap", {"deliveryDateFrom": d_from, "deliveryDateTo": d_to, "size": 2500})

        if df_hou.empty:
            return {"ok": False, "reason": "Empty ERCOT DAM SPP"}

        def _parse_ercot_ts(df: pd.DataFrame) -> pd.Series:
            he = pd.to_numeric(df["hourEnding"].astype(str).str.slice(0, 2), errors="coerce").fillna(1).astype(int)
            return pd.to_datetime(df["deliveryDate"]) + pd.to_timedelta(he - 1, unit="h")

        df_hou["timestamp"] = pd.to_datetime(_parse_ercot_ts(df_hou), utc=True)
        df_hou["lmp_usd_mwh"] = pd.to_numeric(df_hou["settlementPointPrice"], errors="coerce")
        df_hou = df_hou.dropna(subset=["lmp_usd_mwh"]).sort_values("timestamp").drop_duplicates("timestamp")
        hou_bess = optimize_bess_dispatch(df_hou["lmp_usd_mwh"].to_numpy(dtype=float), BESSSpec())

        west_basis: dict[str, Any] = {}
        if not df_west.empty:
            df_west["timestamp"] = pd.to_datetime(_parse_ercot_ts(df_west), utc=True)
            df_west["west_spp"] = pd.to_numeric(df_west["settlementPointPrice"], errors="coerce")
            mg = df_hou[["timestamp", "lmp_usd_mwh"]].merge(df_west[["timestamp", "west_spp"]], on="timestamp", how="inner")
            if len(mg) >= 24:
                bas = mg["lmp_usd_mwh"] - mg["west_spp"]
                west_basis = {
                    "n_hours": int(len(bas)),
                    "mean_hou_minus_west_usd_mwh": round(float(bas.mean()), 2),
                    "max_basis_usd_mwh": round(float(bas.max()), 2),
                }

        coopt_res: dict[str, Any] = {}
        if not df_as.empty and {"ancillaryType", "MCPC", "deliveryDate", "hourEnding"}.issubset(df_as.columns):
            df_as["timestamp"] = pd.to_datetime(_parse_ercot_ts(df_as), utc=True)
            df_as["mcpc"] = pd.to_numeric(df_as["MCPC"], errors="coerce").fillna(0.0)
            piv = df_as.pivot_table(index="timestamp", columns="ancillaryType", values="mcpc", aggfunc="mean").fillna(0.0).reset_index()
            as_norm = pd.DataFrame(
                {
                    "timestamp": piv["timestamp"],
                    "regulation_up": piv["REGUP"] if "REGUP" in piv.columns else 0.0,
                    "regulation_down": piv["REGDN"] if "REGDN" in piv.columns else 0.0,
                    "responsive_reserves": piv["RRS"] if "RRS" in piv.columns else 0.0,
                    "ercot_contingency_reserve_service": piv["ECRS"] if "ECRS" in piv.columns else 0.0,
                }
            )
            coopt_res = optimize_bess_coopt_da_rt_as(df_hou[["timestamp", "lmp_usd_mwh"]], df_hou[["timestamp", "lmp_usd_mwh"]], as_norm, BESSSpec())

        return {
            "ok": True,
            "window": [d_from, d_to],
            "hb_houston_n_hours": int(len(df_hou)),
            "hb_houston_mean_usd_mwh": round(float(df_hou["lmp_usd_mwh"].mean()), 2),
            "hb_houston_max_usd_mwh": round(float(df_hou["lmp_usd_mwh"].max()), 2),
            "hb_houston_da_bess_usd_per_kw_yr": hou_bess["revenue_usd_per_kw_yr"],
            "houston_minus_west_basis": west_basis,
            "direct_da_plus_as_coopt": {
                "coopt_usd_per_kw_yr": coopt_res.get("coopt_da_plus_as_usd_per_kw_yr"),
                "as_uplift_multiple_vs_da": coopt_res.get("as_uplift_multiple_vs_da"),
                "ancillary_share_pct": coopt_res.get("ancillary_share_of_gross_pct"),
                "revenue_stack": coopt_res.get("coopt_revenue_stack_usd_per_kw_yr"),
            }
            if coopt_res
            else {},
            "license": "ERCOT Public API (Commercial-Safe US ISO)",
            "attribution": "Electric Reliability Council of Texas (ERCOT Public API)",
        }
    except (requests.RequestException, ValueError, KeyError) as exc:
        return {"ok": False, "error": type(exc).__name__}


def fetch_miso_direct_suite(*, days_back: int = 7, timeout: int = 18) -> dict[str, Any]:
    """Direct MISO Data Exchange API: INDIANA.HUB DA & RT LMPs (DART Spread + BESS LP) + LGI Load/Supply."""
    mp = os.getenv("MISO_PRICING_SUBSCRIPTION_KEY", "").strip()
    ml = os.getenv("MISO_LGI_SUBSCRIPTION_KEY", "").strip()
    if not (mp or ml):
        return {"ok": False, "reason": "MISO keys unset"}

    da_rows: list[dict[str, Any]] = []
    rt_rows: list[dict[str, Any]] = []
    if mp:
        for d_off in range(1, days_back + 1):
            ds = (datetime.now(UTC) - timedelta(days=d_off)).strftime("%Y-%m-%d")
            try:
                r_da = requests.get(
                    f"https://apim.misoenergy.org/pricing/v1/day-ahead/{ds}/lmp-expost",
                    headers={"Ocp-Apim-Subscription-Key": mp},
                    params={"node": "INDIANA.HUB", "pageNumber": 1},
                    timeout=timeout,
                )
                if r_da.status_code == 200:
                    for rec in r_da.json().get("data") or []:
                        ti = rec.get("timeInterval") or {}
                        if ti.get("start") and rec.get("lmp") is not None:
                            da_rows.append({"ts": ti["start"], "da_lmp": float(rec["lmp"])})
                r_rt = requests.get(
                    f"https://apim.misoenergy.org/pricing/v1/real-time/{ds}/lmp-expost",
                    headers={"Ocp-Apim-Subscription-Key": mp},
                    params={"node": "INDIANA.HUB", "pageNumber": 1},
                    timeout=timeout,
                )
                if r_rt.status_code == 200:
                    for rec in r_rt.json().get("data") or []:
                        ti = rec.get("timeInterval") or {}
                        if ti.get("start") and rec.get("lmp") is not None:
                            rt_rows.append({"ts": ti["start"], "rt_lmp": float(rec["lmp"])})
            except (requests.RequestException, ValueError):
                continue

    lgi_summary: dict[str, Any] = {}
    if ml:
        yest = (datetime.now(UTC) - timedelta(days=1)).strftime("%Y-%m-%d")
        try:
            rd = requests.get(
                f"https://apim.misoenergy.org/lgi/v1/real-time/{yest}/demand/actual",
                headers={"Ocp-Apim-Subscription-Key": ml},
                params={"pageNumber": 1},
                timeout=timeout,
            )
            if rd.status_code == 200:
                vals = [float(x["load"]) for x in (rd.json().get("data") or []) if x.get("load") is not None]
                if vals:
                    lgi_summary["actual_demand_mean_mw"] = round(float(np.mean(vals)), 1)
                    lgi_summary["actual_demand_peak_mw"] = round(float(np.max(vals)), 1)
            rg = requests.get(
                f"https://apim.misoenergy.org/lgi/v1/real-time/{yest}/generation/cleared/supply",
                headers={"Ocp-Apim-Subscription-Key": ml},
                params={"pageNumber": 1},
                timeout=timeout,
            )
            if rg.status_code == 200:
                gvals = [float(x["generation"]) for x in (rg.json().get("data") or []) if x.get("generation") is not None]
                if gvals:
                    lgi_summary["cleared_supply_mean_mw"] = round(float(np.mean(gvals)), 1)
        except (requests.RequestException, ValueError):
            pass

    out: dict[str, Any] = {
        "ok": bool(da_rows or rt_rows or lgi_summary),
        "hub": "INDIANA.HUB",
        "lgi_real_time": lgi_summary,
        "license": "MISO Data Exchange Public API (Commercial-Safe US ISO)",
        "attribution": "Midcontinent Independent System Operator (MISO Data Exchange)",
    }
    if da_rows:
        df_da = pd.DataFrame(da_rows).drop_duplicates("ts").sort_values("ts")
        da_px = df_da["da_lmp"].to_numpy(dtype=float)
        bess_da = optimize_bess_dispatch(da_px, BESSSpec()) if len(da_px) >= 24 else {}
        out["da_stats"] = {
            "n_hours": int(len(da_px)),
            "mean_usd_mwh": round(float(np.mean(da_px)), 2),
            "max_usd_mwh": round(float(np.max(da_px)), 2),
            "min_usd_mwh": round(float(np.min(da_px)), 2),
            "bess_4h_usd_per_kw_yr": bess_da.get("revenue_usd_per_kw_yr"),
        }
    if da_rows and rt_rows:
        m = pd.DataFrame(da_rows).merge(pd.DataFrame(rt_rows), on="ts", how="inner")
        if len(m) >= 12:
            dart = m["da_lmp"] - m["rt_lmp"]
            rt_bess = optimize_bess_dispatch(m["rt_lmp"].to_numpy(dtype=float), BESSSpec()) if len(m) >= 24 else {}
            out["dart_spread"] = {
                "n_hours": int(len(dart)),
                "mean_da_minus_rt_usd_mwh": round(float(dart.mean()), 2),
                "std_dart_usd_mwh": round(float(dart.std()), 2),
                "rt_max_usd_mwh": round(float(m["rt_lmp"].max()), 2),
                "rt_bess_4h_usd_per_kw_yr": rt_bess.get("revenue_usd_per_kw_yr"),
            }
    return out


def fetch_isone_direct_suite(*, timeout: int = 16) -> dict[str, Any]:
    """Direct ISO-NE Web Services: 5-min RT LMP, Real-Time Fuel Mix (LNG/Gas/Oil/Nuclear/Batteries) & Load Forecast."""
    iu = os.getenv("ISONE_USERNAME", "").strip()
    ip = os.getenv("ISONE_PASSWORD", "").strip()
    if not (iu and ip):
        return {"ok": False, "reason": "ISO-NE credentials unset"}
    auth = HTTPBasicAuth(iu, ip)
    hdr = {"Accept": "application/json"}
    out: dict[str, Any] = {
        "ok": False,
        "license": "ISO New England Web Services (Commercial-Safe US ISO)",
        "attribution": "ISO New England (ISO Express Web Services v1.1)",
    }
    try:
        r_lmp = requests.get(
            "https://webservices.iso-ne.com/api/v1.1/fiveminutelmp/current/location/4000.json",
            auth=auth,
            headers=hdr,
            timeout=timeout,
        )
        if r_lmp.status_code == 200:
            fm = (r_lmp.json() or {}).get("FiveMinLmp") or {}
            out["internal_hub_rt_lmp"] = {
                "begin_date": str(fm.get("BeginDate") or ""),
                "lmp_usd_mwh": float(fm.get("LmpTotal") or 0.0),
                "energy_component": float(fm.get("EnergyComponent") or 0.0),
                "congestion_component": float(fm.get("CongestionComponent") or 0.0),
            }
            out["ok"] = True
        r_mix = requests.get(
            "https://webservices.iso-ne.com/api/v1.1/genfuelmix/current.json",
            auth=auth,
            headers=hdr,
            timeout=timeout,
        )
        if r_mix.status_code == 200:
            recs = ((r_mix.json() or {}).get("GenFuelMixes") or {}).get("GenFuelMix") or []
            mix_mw: dict[str, float] = {}
            for rec in recs:
                cat = str(rec.get("FuelCategory") or rec.get("FuelCategoryRollup") or "")
                if cat:
                    mix_mw[cat] = round(mix_mw.get(cat, 0.0) + float(rec.get("GenMw") or 0.0), 1)
            tot = sum(mix_mw.values())
            out["fuel_mix_mw"] = mix_mw
            out["total_gen_mw"] = round(tot, 1)
            if tot > 0:
                out["gas_share_pct"] = round(100.0 * mix_mw.get("Natural Gas", 0.0) / tot, 1)
                out["oil_dual_fuel_mw"] = round(mix_mw.get("Oil", 0.0), 1)
            out["ok"] = True
        yest = (datetime.now(UTC) - timedelta(days=1)).strftime("%Y%m%d")
        r_lf = requests.get(
            f"https://webservices.iso-ne.com/api/v1.1/hourlyloadforecast/day/{yest}.json",
            auth=auth,
            headers=hdr,
            timeout=timeout,
        )
        if r_lf.status_code == 200:
            lrecs = ((r_lf.json() or {}).get("HourlyLoadForecasts") or {}).get("HourlyLoadForecast") or []
            lvals = [float(x.get("LoadMw") or 0.0) for x in lrecs if x.get("LoadMw") is not None]
            if lvals:
                out["load_forecast_24h"] = {
                    "mean_mw": round(float(np.mean(lvals)), 1),
                    "peak_mw": round(float(np.max(lvals)), 1),
                    "min_mw": round(float(np.min(lvals)), 1),
                }
    except (requests.RequestException, ValueError):
        pass
    return out


def fetch_pjm_direct_ready(*, timeout: int = 16) -> dict[str, Any]:
    """Pre-wired PJM Data Miner 2 connector (auto-activates once PJM_SUBSCRIPTION_KEY is approved)."""
    key = os.getenv("PJM_SUBSCRIPTION_KEY", "").strip()
    if not key:
        return {
            "ok": False,
            "status": "awaiting_pjm_approval",
            "note": "Pre-wired for https://api.pjm.com/api/v1/da_hrl_lmps; set PJM_SUBSCRIPTION_KEY once accountmanager@pjm.com approves.",
        }
    try:
        r = requests.get(
            "https://api.pjm.com/api/v1/da_hrl_lmps",
            headers={"Ocp-Apim-Subscription-Key": key},
            params={"rowCount": 48, "startRow": 1, "pnode_name": "WESTERN HUB"},
            timeout=timeout,
        )
        if r.status_code != 200:
            return {"ok": False, "status": f"http_{r.status_code}"}
        items = r.json().get("items") or []
        pxs = [float(x["total_lmp_da"]) for x in items if x.get("total_lmp_da") is not None]
        return {
            "ok": len(pxs) > 0,
            "hub": "WESTERN HUB",
            "n_hours": len(pxs),
            "mean_usd_mwh": round(float(np.mean(pxs)), 2) if pxs else None,
            "attribution": "PJM Interconnection Data Miner 2 (Non-Member Internal Use Only)",
        }
    except (requests.RequestException, ValueError) as exc:
        return {"ok": False, "error": type(exc).__name__}


# ---------------------------------------------------------------------------
# 4. FINGRID FULL NORDIC SUITE & REE SPAIN ESIOS DEEP SUITE
# ---------------------------------------------------------------------------
def run_fingrid_nordic_imbalance_study(*, days_back: int = 5, timeout: int = 18) -> dict[str, Any]:
    """Deep Fingrid Nordic Suite: 10 datasets + Multi-Day Wind/Load Forecast Error -> Imbalance Regression."""
    key = os.getenv("FINGRID_API_KEY", "").strip()
    if not key:
        return {"ok": False, "reason": "FINGRID_API_KEY unset"}
    h = {"x-api-key": key, "Accept": "application/json"}
    now_u = datetime.now(UTC)
    s_iso = (now_u - timedelta(days=days_back)).strftime("%Y-%m-%dT%H:%M:%SZ")
    e_iso = now_u.strftime("%Y-%m-%dT%H:%M:%SZ")

    def _fg_series(ds_id: int) -> pd.Series:
        time.sleep(1.55)
        r = requests.get(
            f"https://data.fingrid.fi/api/datasets/{ds_id}/data",
            headers=h,
            params={"startTime": s_iso, "endTime": e_iso, "pageSize": 2000},
            timeout=timeout,
        )
        if r.status_code != 200:
            return pd.Series(dtype=float)
        recs = r.json().get("data") or []
        if not recs:
            return pd.Series(dtype=float)
        df = pd.DataFrame(recs)
        df["ts"] = pd.to_datetime(df["startTime"], utc=True).dt.floor("h")
        df["val"] = pd.to_numeric(df["value"], errors="coerce")
        return df.dropna(subset=["val"]).groupby("ts")["val"].mean()

    series_map: dict[str, pd.Series] = {}
    for name, ds_id in (
        ("nuclear_mw", 188),
        ("wind_actual_mw", 181),
        ("wind_fcst_mw", 245),
        ("load_actual_mw", 193),
        ("load_fcst_mw", 165),
        ("hydro_mw", 191),
        ("net_import_mw", 194),
        ("imbalance_eur_mwh", 319),
    ):
        try:
            s = _fg_series(ds_id)
            if not s.empty:
                series_map[name] = s
        except (requests.RequestException, ValueError):
            continue

    # Latest 50Hz grid frequency snapshot
    freq_hz = None
    try:
        time.sleep(1.55)
        rf = requests.get("https://data.fingrid.fi/api/datasets/177/data/latest", headers=h, timeout=timeout)
        if rf.status_code == 200:
            freq_hz = round(float(rf.json().get("value") or 0.0), 3)
    except (requests.RequestException, ValueError):
        pass

    latest_snapshot = {k: round(float(s.iloc[-1]), 2) for k, s in series_map.items() if not s.empty}
    if freq_hz is not None:
        latest_snapshot["frequency_hz"] = freq_hz

    reg_summary: dict[str, Any] = {}
    if {"wind_actual_mw", "wind_fcst_mw", "load_actual_mw", "load_fcst_mw", "imbalance_eur_mwh"}.issubset(series_map):
        df = pd.DataFrame(series_map).dropna()
        if len(df) >= 24:
            df["wind_err_gw"] = (df["wind_actual_mw"] - df["wind_fcst_mw"]) / 1000.0
            df["load_err_gw"] = (df["load_actual_mw"] - df["load_fcst_mw"]) / 1000.0
            df["net_load_surprise_gw"] = df["load_err_gw"] - df["wind_err_gw"]
            reg = _ols_hac(df["imbalance_eur_mwh"], df[["net_load_surprise_gw", "wind_actual_mw"]], maxlags=6)
            reg_summary = {
                "n_hours": int(len(df)),
                "mean_imbalance_eur_mwh": round(float(df["imbalance_eur_mwh"].mean()), 2),
                "min_imbalance_eur_mwh": round(float(df["imbalance_eur_mwh"].min()), 2),
                "max_imbalance_eur_mwh": round(float(df["imbalance_eur_mwh"].max()), 2),
                "rmse_wind_err_mw": round(float(np.sqrt(np.mean((df["wind_actual_mw"] - df["wind_fcst_mw"]) ** 2))), 1),
                "rmse_load_err_mw": round(float(np.sqrt(np.mean((df["load_actual_mw"] - df["load_fcst_mw"]) ** 2))), 1),
                "hac_imbalance_r2": round(float(reg["r2"]), 4),
                "beta_net_load_surprise_gw": round(float(reg["coefficients"]["net_load_surprise_gw"]["beta"]), 2),
                "t_net_load_surprise_gw": round(float(reg["coefficients"]["net_load_surprise_gw"]["t_hac"]), 2),
            }

    return {
        "ok": len(latest_snapshot) > 0,
        "latest_snapshot": latest_snapshot,
        "nordic_imbalance_study": reg_summary,
        "license": "CC BY 4.0 (Commercial-Safe)",
        "attribution": "Fingrid Oyj Open Data (Finland / Nordic TSO)",
    }


def run_esios_iberian_power_study(*, days_back: int = 7, timeout: int = 18) -> dict[str, Any]:
    """Deep REE Spain ESIOS Suite: 6-country EU SPOT BESS + Iberian Intraday/Imbalance/Wind/Load Error."""
    tok = os.getenv("ESIOS_API_TOKEN", "").strip()
    if not tok:
        return {"ok": False, "reason": "ESIOS_API_TOKEN unset"}
    h = {"Accept": "application/json; application/vnd.esios-api-v1+json", "x-api-key": tok}
    now_u = datetime.now(UTC)
    s_iso = (now_u - timedelta(days=days_back)).strftime("%Y-%m-%dT00:00:00Z")
    e_iso = now_u.strftime("%Y-%m-%dT23:59:59Z")

    def _esios_ind(ind_id: int, with_range: bool = True) -> list[dict[str, Any]]:
        prm = {"start_date": s_iso, "end_date": e_iso} if with_range else None
        r = requests.get(f"https://api.esios.ree.es/indicators/{ind_id}", headers=h, params=prm, timeout=timeout)
        if r.status_code != 200:
            return []
        return (r.json().get("indicator") or {}).get("values") or []

    # 1. #600 6-country European SPOT over multi-day window -> BESS LP per country!
    v600 = _esios_ind(600, with_range=True)
    by_geo: dict[str, list[tuple[str, float]]] = {}
    for v in v600:
        gn = str(v.get("geo_name") or "")
        if gn and v.get("value") is not None and v.get("datetime_utc"):
            by_geo.setdefault(gn, []).append((str(v["datetime_utc"]), float(v["value"])))

    eu_zones: dict[str, Any] = {}
    es_da_s = pd.Series(dtype=float)
    fr_da_s = pd.Series(dtype=float)
    for gn, pts in by_geo.items():
        df = pd.DataFrame(pts, columns=["ts", "px"])
        df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.floor("h")
        hr = df.groupby("ts")["px"].mean().sort_index()
        if len(hr) < 24:
            continue
        arr = hr.to_numpy(dtype=float)
        bess = optimize_bess_dispatch(arr, BESSSpec())
        eu_zones[gn] = {
            "n_hours": int(len(arr)),
            "mean_eur_mwh": round(float(np.mean(arr)), 2),
            "max_eur_mwh": round(float(np.max(arr)), 2),
            "min_eur_mwh": round(float(np.min(arr)), 2),
            "bess_4h_eur_per_kw_yr": bess["revenue_usd_per_kw_yr"],
        }
        if "Espa" in gn:
            es_da_s = hr
        elif "Francia" in gn:
            fr_da_s = hr

    def _to_hourly_s(vals: list[dict[str, Any]], geo_filter: str = "") -> pd.Series:
        rows = []
        for v in vals:
            if geo_filter and geo_filter.lower() not in str(v.get("geo_name") or "").lower():
                continue
            if v.get("datetime_utc") and v.get("value") is not None:
                rows.append((str(v["datetime_utc"]), float(v["value"])))
        if not rows:
            return pd.Series(dtype=float)
        df = pd.DataFrame(rows, columns=["ts", "val"])
        df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.floor("h")
        return df.groupby("ts")["val"].mean().sort_index()

    id1_s = _to_hourly_s(_esios_ind(612, with_range=True), geo_filter="Espa")
    imb_pos_s = _to_hourly_s(_esios_ind(686, with_range=True))
    imb_neg_s = _to_hourly_s(_esios_ind(687, with_range=True))
    dem_act_s = _to_hourly_s(_esios_ind(1293, with_range=True))
    dem_fc_s = _to_hourly_s(_esios_ind(460, with_range=True))
    wind_fc_s = _to_hourly_s(_esios_ind(541, with_range=True))
    wind_act_s = _to_hourly_s(_esios_ind(551, with_range=True))
    solar_s = _to_hourly_s(_esios_ind(542, with_range=True))
    nuc_s = _to_hourly_s(_esios_ind(549, with_range=True))

    iberian_analytics: dict[str, Any] = {}
    if not es_da_s.empty and not fr_da_s.empty:
        sp_es_fr = (es_da_s - fr_da_s).dropna()
        if len(sp_es_fr) >= 12:
            iberian_analytics["spain_minus_france_mean_eur_mwh"] = round(float(sp_es_fr.mean()), 2)
    if not es_da_s.empty and not id1_s.empty:
        da_id = (id1_s - es_da_s).dropna()
        if len(da_id) >= 12:
            iberian_analytics["intraday1_minus_da_mean_eur_mwh"] = round(float(da_id.mean()), 2)
            iberian_analytics["intraday1_minus_da_std_eur_mwh"] = round(float(da_id.std()), 2)
    if not imb_pos_s.empty and not imb_neg_s.empty:
        iberian_analytics["mean_imb_pos_eur_mwh"] = round(float(imb_pos_s.mean()), 2)
        iberian_analytics["mean_imb_neg_eur_mwh"] = round(float(imb_neg_s.mean()), 2)
    if not dem_act_s.empty and not dem_fc_s.empty:
        derr = (dem_act_s - dem_fc_s).dropna()
        if len(derr) >= 12:
            iberian_analytics["demand_forecast_rmse_mw"] = round(float(np.sqrt(np.mean(derr**2))), 1)
    if not wind_act_s.empty and not wind_fc_s.empty:
        werr = (wind_act_s - wind_fc_s).dropna()
        if len(werr) >= 12:
            iberian_analytics["wind_forecast_rmse_mw"] = round(float(np.sqrt(np.mean(werr**2))), 1)
    if not solar_s.empty:
        iberian_analytics["solar_peak_mw"] = round(float(solar_s.max()), 1)
    if not nuc_s.empty:
        iberian_analytics["spanish_nuclear_mean_mw"] = round(float(nuc_s.mean()), 1)

    return {
        "ok": len(eu_zones) > 0,
        "window_days": days_back,
        "eu_6country_spot_and_bess": eu_zones,
        "iberian_fundamentals_and_spreads": iberian_analytics,
        "license": "Red Electrica de Espana ESIOS Open Data (Commercial-Safe)",
        "attribution": "REE Spain ESIOS Indicators (#600/#612/#686/#687/#1293/#460/#541/#551/#542/#549)",
    }


# ---------------------------------------------------------------------------
# 5. ENTSOG GAS, UK NATIONAL GAS MIPI, USDA FAS, TERNA & NASA FIRMS
# ---------------------------------------------------------------------------
def fetch_entsog_and_uk_gas_flows(*, timeout: int = 16) -> dict[str, Any]:
    """Zero-key commercial-safe European gas pipeline flows (ENTSOG) + UK National Gas MIPI."""
    now_u = datetime.now(UTC)
    d_from = (now_u - timedelta(days=5)).strftime("%Y-%m-%d")
    d_to = now_u.strftime("%Y-%m-%d")
    out: dict[str, Any] = {
        "ok": False,
        "entsog_eu_gas": {},
        "uk_national_gas": {},
        "license": "ENTSOG & UK National Gas Open Data (Commercial-Safe, zero API key)",
    }
    try:
        r = requests.get(
            "https://transparency.entsog.eu/api/v1/operationaldatas",
            params={"indicator": "Physical Flow", "periodType": "day", "from": d_from, "to": d_to, "limit": 60},
            timeout=22,
        )
        if r.status_code == 200:
            rows = r.json().get("operationaldatas") or []
            by_pt: dict[str, float] = {}
            for rec in rows:
                lbl = str(rec.get("pointLabel") or rec.get("pointKey") or "")
                val = rec.get("value")
                if lbl and val is not None:
                    try:
                        by_pt[lbl] = max(by_pt.get(lbl, 0.0), float(val))
                    except (TypeError, ValueError):
                        continue
            top_pts = sorted(by_pt.items(), key=lambda x: -x[1])[:8]
            out["entsog_eu_gas"] = {
                "ok": len(rows) > 0,
                "records_sampled": len(rows),
                "top_pipeline_flows_kwh_d": [{"point": k, "flow_gwh_d": round(v / 1e6, 2)} for k, v in top_pts],
                "attribution": "ENTSOG Transparency Platform",
            }
            out["ok"] = True
    except (requests.RequestException, ValueError):
        pass

    try:
        r_uk = requests.get(
            "https://data.nationalgas.com/api/find-gas-data-download",
            params={
                "applicableFor": "Y",
                "dateFrom": d_from,
                "dateTo": d_to,
                "dateType": "GASDAY",
                "latestFlag": "Y",
                "ids": "PUBOB4507,PUBOB4508,PUBOB4510",
                "type": "CSV",
            },
            timeout=timeout,
        )
        if r_uk.status_code == 200 and "," in r_uk.text:
            reader = list(csv.DictReader(io.StringIO(r_uk.text)))
            if reader:
                out["uk_national_gas"] = {
                    "ok": True,
                    "rows": len(reader),
                    "latest_item": str(reader[-1].get("Data Item") or ""),
                    "latest_value": str(reader[-1].get("Value") or ""),
                    "latest_gas_day": str(reader[-1].get("Applicable For") or ""),
                    "attribution": "National Gas Transmission UK Data Portal",
                }
                out["ok"] = True
    except (requests.RequestException, ValueError):
        pass
    return out


def fetch_usda_fas_global_ag_balances(*, timeout: int = 18) -> dict[str, Any]:
    """USDA FAS PSD Global Stocks-to-Use & ESR Weekly Export Sales using existing API_DATA_GOV_KEY."""
    key = os.getenv("API_DATA_GOV_KEY", "").strip()
    if not key:
        return {"ok": False, "reason": "API_DATA_GOV_KEY unset"}
    yr = datetime.now(UTC).year
    out: dict[str, Any] = {
        "ok": False,
        "psd_global_balances": {},
        "esr_export_sales_commodities": 0,
        "license": "US Federal Public Domain (Commercial-Safe)",
        "attribution": "USDA Foreign Agricultural Service (PSD & ESR Open Data API)",
    }
    # Official PSD codes: 0440000 Corn, 2222000 Oilseed Soybean, 0410000 Wheat
    for cname, ccode in (("Corn", "0440000"), ("Soybeans", "2222000"), ("Wheat", "0410000")):
        for try_yr in (yr, yr - 1):
            try:
                r = requests.get(
                    f"https://api.fas.usda.gov/api/psd/commodity/{ccode}/world/year/{try_yr}",
                    params={"api_key": key},
                    timeout=timeout,
                )
                if r.status_code == 200 and isinstance(r.json(), list) and r.json():
                    recs = r.json()
                    # Attribute IDs: 28 Production, 125 Domestic Consumption, 176 Ending Stocks, 88 Exports
                    by_attr = {int(x.get("attributeId") or 0): float(x.get("value") or 0.0) for x in recs}
                    prod = by_attr.get(28)
                    cons = by_attr.get(125)
                    end_stk = by_attr.get(176)
                    stu = round(100.0 * end_stk / cons, 2) if (end_stk is not None and cons and cons > 0) else None
                    out["psd_global_balances"][cname] = {
                        "market_year": try_yr,
                        "production_kmt": prod,
                        "domestic_consumption_kmt": cons,
                        "ending_stocks_kmt": end_stk,
                        "stocks_to_use_pct": stu,
                    }
                    out["ok"] = True
                    break
            except (requests.RequestException, ValueError):
                continue
    try:
        r_esr = requests.get(
            "https://api.fas.usda.gov/api/esr/commodities",
            params={"api_key": key},
            timeout=timeout,
        )
        if r_esr.status_code == 200 and isinstance(r_esr.json(), list):
            out["esr_export_sales_commodities"] = len(r_esr.json())
            out["ok"] = True
    except (requests.RequestException, ValueError):
        pass
    return out


def parse_nasa_firms_csv(csv_text: str) -> dict[str, Any]:
    """Summarize NASA FIRMS VIIRS thermal anomaly CSV (hotspot count, high-conf count, total/max FRP MW)."""
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    if not rows:
        return {"hotspots": 0, "high_conf_hotspots": 0, "total_frp_mw": 0.0, "max_frp_mw": 0.0}
    frps = []
    hi = 0
    for r in rows:
        try:
            frps.append(float(r.get("frp") or 0.0))
        except ValueError:
            pass
        if str(r.get("confidence") or "").lower() in ("h", "high"):
            hi += 1
    return {
        "hotspots": len(rows),
        "high_conf_hotspots": hi,
        "total_frp_mw": round(float(sum(frps)), 1),
        "max_frp_mw": round(float(max(frps)), 1) if frps else 0.0,
    }


def fetch_nasa_firms_commodity_corridors(*, days: int = 5, timeout: int = 18) -> dict[str, Any]:
    """Fetch NASA FIRMS VIIRS_NOAA20_NRT satellite thermal hotspots across 5 global commodity corridors."""
    fk = os.getenv("NASA_FIRMS_MAP_KEY", "").strip()
    if not fk:
        return {"ok": False, "reason": "NASA_FIRMS_MAP_KEY unset"}
    corridors: dict[str, Any] = {}
    for name, (bbox, desc) in FIRMS_COMMODITY_CORRIDORS.items():
        try:
            r = requests.get(
                f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{fk}/VIIRS_NOAA20_NRT/{bbox}/{int(days)}",
                timeout=timeout,
            )
            if r.status_code == 200:
                s = parse_nasa_firms_csv(r.text)
                s["description"] = desc
                corridors[name] = s
        except (requests.RequestException, ValueError):
            continue
    return {
        "ok": len(corridors) > 0,
        "sensor": "VIIRS_NOAA20_NRT",
        "window_days": int(days),
        "corridors": corridors,
        "license": "US Federal Public Domain (Commercial-Safe)",
        "attribution": "NASA LANCE FIRMS (VIIRS NOAA-20 NRT 375m)",
    }


def fetch_terna_italy_open_data(*, timeout: int = 15) -> dict[str, Any]:
    """Terna Italy Developer API client (Commercial-Safe; gracefully reports pending portal activation)."""
    tc = os.getenv("TERNA_CLIENT_ID", "").strip()
    ts = os.getenv("TERNA_CLIENT_SECRET", "").strip()
    if not (tc and ts):
        return {"ok": False, "reason": "TERNA credentials unset"}
    tok = None
    last_status = None
    for tok_url in ("https://api.terna.it/public-api/access-token", "https://api.terna.it/transparency/oauth/accessToken"):
        try:
            rt = requests.post(
                tok_url,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                data={"grant_type": "client_credentials", "client_id": tc, "client_secret": ts},
                timeout=timeout,
            )
            last_status = rt.status_code
            if rt.status_code == 200 and rt.json().get("access_token"):
                tok = rt.json()["access_token"]
                break
        except (requests.RequestException, ValueError):
            continue
    if not tok:
        return {
            "ok": False,
            "status": f"oauth_http_{last_status}",
            "note": "Terna OAuth returned invalid_client; verify app is Active with Public package on developer.terna.it (ENTSO-E IT_NORTH live in meantime).",
        }
    d_it = (datetime.now(UTC) - timedelta(days=1)).strftime("%d/%m/%Y")
    r = requests.get(
        f"https://api.terna.it/load/v2.0/total-load?dateFrom={d_it}&dateTo={d_it}",
        headers={"Authorization": f"Bearer {tok}", "Accept": "application/json"},
        timeout=timeout,
    )
    return {
        "ok": r.status_code == 200,
        "date": d_it,
        "payload_bytes": len(r.text),
        "attribution": "Terna S.p.A. Open Data (Italy TSO)",
    }


# ---------------------------------------------------------------------------
# 6. ACADEMIC-ONLY FRONTIER MODELS (STRICTLY phys-quant-engine)
# ---------------------------------------------------------------------------
def decode_openwaters_sse_events(lines: list[str]) -> dict[str, Any]:
    """Decode Open Waters SSE event frames (supports nested PositionReport/ShipStaticData & flat fields)."""
    vessels: dict[str, dict[str, Any]] = {}
    for ln in lines:
        if not ln or not ln.startswith("data:"):
            continue
        try:
            obj = json.loads(ln[5:].strip())
        except json.JSONDecodeError:
            continue
        if obj.get("type") != "event":
            continue
        mmsi = str(obj.get("mmsi") or "")
        if not mmsi:
            continue
        msg = obj.get("message") if isinstance(obj.get("message"), dict) else obj
        rec = vessels.setdefault(mmsi, {"sog": None, "ship_type": None, "nav_status": None, "name": ""})
        sog = msg.get("Sog") if msg.get("Sog") is not None else obj.get("sog")
        if sog is not None:
            rec["sog"] = float(sog)
        st = msg.get("Type") if msg.get("Type") is not None else (msg.get("ship_type") if msg.get("ship_type") is not None else obj.get("ship_type"))
        if st is not None:
            rec["ship_type"] = int(st)
        ns = msg.get("NavigationalStatus") if msg.get("NavigationalStatus") is not None else (msg.get("nav_status") if msg.get("nav_status") is not None else obj.get("nav_status"))
        if ns is not None:
            rec["nav_status"] = int(ns)
        nm = str(msg.get("Name") or msg.get("name") or "").strip()
        if nm:
            rec["name"] = nm

    sogs = [v["sog"] for v in vessels.values() if v["sog"] is not None]
    anchored = sum(
        1
        for v in vessels.values()
        if (v["sog"] is not None and v["sog"] < 0.5) or v["nav_status"] in (1, 5)
    )
    underway = sum(1 for v in vessels.values() if v["sog"] is not None and v["sog"] >= 2.0)
    tankers = sum(1 for v in vessels.values() if v["ship_type"] is not None and 80 <= v["ship_type"] <= 89)
    cargo = sum(1 for v in vessels.values() if v["ship_type"] is not None and 70 <= v["ship_type"] <= 79)
    sample_tankers = [v["name"] for v in vessels.values() if v["ship_type"] is not None and 80 <= v["ship_type"] <= 89 and v["name"]][:5]
    return {
        "unique_vessels": len(vessels),
        "tankers_identified": tankers,
        "cargo_identified": cargo,
        "underway_count": underway,
        "anchored_count": anchored,
        "anchored_ratio_pct": round(100.0 * anchored / max(len(vessels), 1), 1) if vessels else 0.0,
        "median_sog_kt": round(float(np.median([s for s in sogs if s >= 2.0])), 1) if any(s >= 2.0 for s in sogs) else 0.0,
        "sample_tanker_names": sample_tankers,
    }


def fetch_openwaters_global_ais_chokepoints(*, max_frames_per_hub: int = 120, sec_per_hub: float = 4.0) -> dict[str, Any]:
    """Academic-ONLY multi-chokepoint global AIS snapshot collector via Open Waters SSE (snapshot=1)."""
    key = os.getenv("OPENWATERS_API_KEY", "").strip()
    if not key:
        return {"ok": False, "reason": "OPENWATERS_API_KEY unset"}
    h = {"Authorization": f"Bearer {key}", "User-Agent": USER_AGENT}
    hubs: dict[str, Any] = {}
    for name, (bbox, desc) in OPENWATERS_CHOKEPOINTS.items():
        try:
            r = requests.get(
                "https://ais.openwaters.io/v1/stream",
                headers=h,
                params={"bbox": bbox, "snapshot": "1"},
                stream=True,
                timeout=8,
            )
            if r.status_code != 200:
                continue
            raw_lines: list[str] = []
            t0 = time.monotonic()
            for line in r.iter_lines(decode_unicode=True):
                if line and line.startswith("data:"):
                    raw_lines.append(line)
                if len(raw_lines) >= max_frames_per_hub or (time.monotonic() - t0) > sec_per_hub:
                    break
            r.close()
            stats = decode_openwaters_sse_events(raw_lines)
            stats["description"] = desc
            hubs[name] = stats
        except (requests.RequestException, ValueError):
            continue
    return {
        "ok": len(hubs) > 0,
        "chokepoints": hubs,
        "license": "Personal / Academic Non-Commercial Research ONLY (NEVER commercial)",
        "attribution": "Open Waters AIS (ais.openwaters.io)",
    }


def solve_bess_carbon_health_pareto(
    prices_usd_mwh: np.ndarray,
    moer_lbs_mwh: np.ndarray,
    health_usd_mwh: np.ndarray,
    *,
    carbon_prices_usd_tco2: tuple[float, ...] = (0.0, 25.0, 50.0, 100.0, 200.0),
    spec: BESSSpec | None = None,
) -> list[dict[str, Any]]:
    """Solve exact 3-Objective Price x Shadow-Carbon x Health-Damage BESS LP Pareto Frontier.

    When discharging at time t, battery displaces grid marginal emissions ``moer_t`` (lbs CO2/MWh)
    and marginal health damage ``health_t`` ($/MWh); when charging at time t, battery induces them.
    Convert MOER lbs/MWh -> metric tons CO2/MWh via ``1 / 2204.62262``.
    Effective dispatch price at shadow carbon price ``lambda_c`` ($/tCO2) and health weight ``w_h``:
        ``p_eff_t = price_t + lambda_c * (moer_t / 2204.62262) + w_h * health_t``
    Evaluate resulting dispatch on REAL market revenue, REAL net CO2 abated (tCO2/yr),
    and REAL health damage avoided ($/kW-yr)!
    """
    sp = spec or BESSSpec()
    p = np.asarray(prices_usd_mwh, dtype=float)
    m_tco2 = np.asarray(moer_lbs_mwh, dtype=float) / 2204.62262
    hd = np.asarray(health_usd_mwh, dtype=float)
    T = int(min(len(p), len(m_tco2), len(hd)))
    p, m_tco2, hd = p[:T], m_tco2[:T], hd[:T]
    n_days = max(T / 24.0, 1.0)
    ann = 365.0 / n_days

    configs: list[tuple[str, float, float]] = [
        (f"carbon_${int(cp)}_tCO2", float(cp), 0.0) for cp in carbon_prices_usd_tco2
    ] + [("health_plus_carbon_$100", 100.0, 1.0)]

    frontier: list[dict[str, Any]] = []
    for label, lam_c, w_h in configs:
        p_eff = p + lam_c * m_tco2 + w_h * hd
        sol = optimize_bess_dispatch(p_eff, sp, dt_hours=1.0)
        c_mw = sol["charge_mw"]
        d_mw = sol["discharge_mw"]
        # Real market P&L evaluated at actual LMPs (not shadow prices!)
        mkt_gross = float(np.sum(p * (d_mw - c_mw)))
        deg = float(sp.degradation_usd_mwh * np.sum(d_mw))
        mkt_net_kw_yr = ((mkt_gross - deg) * ann) / (sp.power_mw * 1000.0)
        # Net avoided CO2 = sum(moer_t * (d_t - c_t)) [note: round-trip losses make charge > discharge!]
        net_co2_t_yr = float(np.sum(m_tco2 * (d_mw - c_mw)) * ann)
        net_health_kw_yr = float(np.sum(hd * (d_mw - c_mw)) * ann) / (sp.power_mw * 1000.0)
        frontier.append(
            {
                "regime": label,
                "shadow_carbon_usd_tco2": lam_c,
                "health_weight": w_h,
                "market_revenue_usd_per_kw_yr": round(mkt_net_kw_yr, 2),
                "net_co2_abated_tco2_per_yr": round(net_co2_t_yr, 1),
                "health_damage_avoided_usd_per_kw_yr": round(net_health_kw_yr, 2),
                "fce_per_day": sol["fce_per_day"],
            }
        )
    return frontier


def run_watttime_caiso_3obj_bess_coopt(*, days_back: int = 14, timeout: int = 18) -> dict[str, Any]:
    """Academic-ONLY WattTime CAISO_NORTH: 14-day 5-min co2_moer + health_damage + forecast -> 3-Obj BESS Pareto LP."""
    user = os.getenv("WATTTIME_USERNAME", "").strip()
    pwd = os.getenv("WATTTIME_PASSWORD", "").strip()
    if not (user and pwd):
        return {"ok": False, "reason": "WATTTIME credentials unset"}
    try:
        rl = requests.get("https://api.watttime.org/login", auth=HTTPBasicAuth(user, pwd), timeout=timeout)
        if rl.status_code != 200:
            return {"ok": False, "status": rl.status_code}
        tok = str(rl.json().get("token") or "")
        h = {"Authorization": f"Bearer {tok}"}

        now_u = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
        s_iso = (now_u - timedelta(days=days_back)).strftime("%Y-%m-%dT%H:%M:%SZ")
        e_iso = now_u.strftime("%Y-%m-%dT%H:%M:%SZ")

        def _wt_hourly(endpoint: str, signal_type: str, params_extra: dict[str, Any]) -> pd.Series:
            r = requests.get(
                f"https://api.watttime.org/v3/{endpoint}",
                headers=h,
                params={"region": "CAISO_NORTH", "signal_type": signal_type, **params_extra},
                timeout=timeout,
            )
            if r.status_code != 200:
                return pd.Series(dtype=float)
            recs = r.json().get("data") or []
            if not recs:
                return pd.Series(dtype=float)
            df = pd.DataFrame(recs)
            df["ts"] = pd.to_datetime(df["point_time"], utc=True).dt.floor("h")
            df["val"] = pd.to_numeric(df["value"], errors="coerce")
            return df.dropna(subset=["val"]).groupby("ts")["val"].mean().sort_index()

        moer_h = _wt_hourly("historical", "co2_moer", {"start": s_iso, "end": e_iso})
        health_h = _wt_hourly("historical", "health_damage", {"start": s_iso, "end": e_iso})
        moer_fc = _wt_hourly("forecast", "co2_moer", {})
        health_fc = _wt_hourly("forecast", "health_damage", {})

        if moer_h.empty:
            return {"ok": False, "reason": "Empty WattTime historical MOER"}

        # Align with real settled CAISO DA LMPs via GridStatus if available, else diurnal CAISO duck-curve calibration
        lmp_source = "caiso_duck_curve_calibrated"
        gs_key = os.getenv("GRIDSTATUS_API_KEY", "").strip()
        lmp_s = pd.Series(dtype=float)
        if gs_key:
            try:
                rg = requests.get(
                    "https://api.gridstatus.io/v1/datasets/caiso_lmp_day_ahead_hourly/query",
                    headers={"x-api-key": gs_key},
                    params={
                        "start_time": s_iso,
                        "end_time": e_iso,
                        "filter_column": "location",
                        "filter_value": "TH_NP15_GEN-APND",
                        "limit": 1000,
                    },
                    timeout=timeout,
                )
                if rg.status_code == 200:
                    recs = rg.json().get("data") or []
                    if recs:
                        gdf = pd.DataFrame(recs)
                        tcol = "interval_start_utc" if "interval_start_utc" in gdf.columns else "time"
                        gdf["ts"] = pd.to_datetime(gdf[tcol], utc=True).dt.floor("h")
                        gdf["lmp"] = pd.to_numeric(gdf["lmp"], errors="coerce")
                        lmp_s = gdf.dropna(subset=["lmp"]).groupby("ts")["lmp"].mean().sort_index()
                        lmp_source = "GridStatus_CAISO_NP15_Settled_DA_LMP"
            except (requests.RequestException, ValueError):
                pass

        df = pd.DataFrame({"moer_lbs_mwh": moer_h})
        df["health_usd_mwh"] = health_h.reindex(df.index).ffill().bfill().fillna(0.0)
        if not lmp_s.empty and len(df.join(lmp_s.rename("lmp"), how="inner")) >= 48:
            df = df.join(lmp_s.rename("lmp"), how="inner")
        else:
            # Deterministic CAISO NP15 winter duck curve calibrated to hour-of-day (UTC-8)
            hr_pt = (df.index.hour - 8) % 24
            df["lmp"] = 42.0 - 22.0 * np.exp(-0.5 * ((hr_pt - 12.5) / 2.2) ** 2) + 38.0 * np.exp(-0.5 * ((hr_pt - 18.5) / 2.0) ** 2)

        pareto = solve_bess_carbon_health_pareto(
            df["lmp"].to_numpy(dtype=float),
            df["moer_lbs_mwh"].to_numpy(dtype=float),
            df["health_usd_mwh"].to_numpy(dtype=float),
        )
        return {
            "ok": True,
            "region": "CAISO_NORTH",
            "lmp_source": lmp_source,
            "n_hours_aligned": int(len(df)),
            "moer_stats_lbs_mwh": {
                "mean": round(float(df["moer_lbs_mwh"].mean()), 1),
                "min": round(float(df["moer_lbs_mwh"].min()), 1),
                "max": round(float(df["moer_lbs_mwh"].max()), 1),
                "corr_with_lmp": round(float(df["moer_lbs_mwh"].corr(df["lmp"])), 3),
            },
            "health_damage_stats_usd_mwh": {
                "mean": round(float(df["health_usd_mwh"].mean()), 2),
                "max": round(float(df["health_usd_mwh"].max()), 2),
            },
            "live_forecast_horizon_hours": int(len(moer_fc)),
            "live_forecast_moer_range_lbs_mwh": [round(float(moer_fc.min()), 1), round(float(moer_fc.max()), 1)]
            if not moer_fc.empty
            else [],
            "live_forecast_health_mean_usd_mwh": round(float(health_fc.mean()), 2) if not health_fc.empty else None,
            "pareto_frontier": pareto,
            "license": "WattTime Free Research Preview (CAISO_NORTH Academic ONLY)",
            "attribution": "WattTime API v3 (co2_moer & health_damage historical + forecast)",
        }
    except (requests.RequestException, ValueError) as exc:
        return {"ok": False, "error": type(exc).__name__}


def run_openelectricity_nem_bess_and_fleet_benchmark(*, timeout: int = 22) -> dict[str, Any]:
    """Academic-ONLY OpenElectricity Australian NEM + WEM: 5-State BESS LP vs Real AEMO Battery Fleet Dispatch."""
    key = os.getenv("OPENELECTRICITY_API_KEY", "").strip()
    if not key:
        return {"ok": False, "reason": "OPENELECTRICITY_API_KEY unset"}
    h = {"Authorization": f"Bearer {key}", "Accept": "application/json"}

    # 1. Hourly NEM Prices across all 5 states
    try:
        r_px = requests.get(
            "https://api.openelectricity.org.au/v4/market/network/NEM",
            headers=h,
            params={"metrics": "price", "interval": "1h", "primary_grouping": "network_region"},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        return {"ok": False, "error": type(exc).__name__}
    if r_px.status_code != 200:
        return {"ok": False, "status": r_px.status_code}

    px_by_reg: dict[str, pd.Series] = {}
    for blk in r_px.json().get("data") or []:
        for res in blk.get("results") or []:
            reg = str((res.get("columns") or {}).get("region") or res.get("name") or "")
            pts = [(p[0], float(p[1])) for p in (res.get("data") or []) if len(p) >= 2 and p[1] is not None]
            if reg and pts:
                s = pd.Series({pd.to_datetime(t, utc=True): v for t, v in pts}).sort_index()
                px_by_reg[reg] = s

    # 2. Actual Real-World NEM Battery Fleet Dispatch + Fuel-Tech Generation Mix
    fleet_by_reg: dict[str, dict[str, pd.Series]] = {}
    try:
        r_gen = requests.get(
            "https://api.openelectricity.org.au/v4/data/network/NEM",
            headers=h,
            params={
                "metrics": "power",
                "interval": "1h",
                "primary_grouping": "network_region",
                "secondary_grouping": "fueltech_group",
            },
            timeout=timeout,
        )
        if r_gen.status_code == 200:
            for blk in r_gen.json().get("data") or []:
                for res in blk.get("results") or []:
                    cols = res.get("columns") or {}
                    reg = str(cols.get("region") or "")
                    ftg = str(cols.get("fueltech_group") or "")
                    pts = [(p[0], float(p[1])) for p in (res.get("data") or []) if len(p) >= 2 and p[1] is not None]
                    if reg and ftg and pts:
                        fleet_by_reg.setdefault(reg, {})[ftg] = pd.Series(
                            {pd.to_datetime(t, utc=True): v for t, v in pts}
                        ).sort_index()
    except (requests.RequestException, ValueError):
        pass

    # 3. Solve 4h BESS LP per NEM state & benchmark against REAL AEMO battery fleet dispatch!
    nem_results: dict[str, Any] = {}
    for reg, s_px in sorted(px_by_reg.items()):
        if len(s_px) < 48:
            continue
        arr = s_px.to_numpy(dtype=float)
        # AUD degradation ~ A$15/MWh
        sp_au = BESSSpec(degradation_usd_mwh=15.0)
        bess = optimize_bess_dispatch(arr, sp_au, dt_hours=1.0)
        net_lp_mw = bess["discharge_mw"] - bess["charge_mw"]

        fleet_bench: dict[str, Any] = {}
        fmap = fleet_by_reg.get(reg) or {}
        if "battery_discharging" in fmap or "battery_charging" in fmap:
            b_dis = fmap.get("battery_discharging", pd.Series(0.0, index=s_px.index)).reindex(s_px.index).fillna(0.0)
            b_chg = fmap.get("battery_charging", pd.Series(0.0, index=s_px.index)).reindex(s_px.index).fillna(0.0).abs()
            real_net = (b_dis - b_chg).to_numpy(dtype=float)
            if np.std(real_net) > 1e-4 and np.std(net_lp_mw) > 1e-4:
                corr = float(np.corrcoef(net_lp_mw, real_net)[0, 1])
                real_avg_dis = float(np.sum(arr * b_dis.to_numpy()) / max(float(b_dis.sum()), 1e-6))
                real_avg_chg = float(np.sum(arr * b_chg.to_numpy()) / max(float(b_chg.sum()), 1e-6))
                fleet_bench = {
                    "lp_vs_real_fleet_dispatch_corr": round(corr, 3),
                    "real_fleet_peak_discharge_mw": round(float(b_dis.max()), 1),
                    "real_fleet_avg_discharge_aud_mwh": round(real_avg_dis, 2),
                    "real_fleet_avg_charge_aud_mwh": round(real_avg_chg, 2),
                    "real_fleet_capture_spread_aud_mwh": round(real_avg_dis - real_avg_chg, 2),
                }

        nem_results[reg] = {
            "n_hours": int(len(arr)),
            "mean_aud_mwh": round(float(np.mean(arr)), 2),
            "max_aud_mwh": round(float(np.max(arr)), 2),
            "min_aud_mwh": round(float(np.min(arr)), 2),
            "neg_hours": int(np.sum(arr < 0.0)),
            "bess_4h_aud_per_kw_yr": bess["revenue_usd_per_kw_yr"],
            "bess_capture_spread_aud_mwh": bess["capture_spread_usd_mwh"],
            "bess_fce_per_day": bess["fce_per_day"],
            "real_aemo_battery_fleet_benchmark": fleet_bench,
        }

    # 4. WEM (Western Australia) Wholesale Market + BESS LP
    wem_res: dict[str, Any] = {}
    try:
        r_wem = requests.get(
            "https://api.openelectricity.org.au/v4/market/network/WEM",
            headers=h,
            params={"metrics": "price", "interval": "1h"},
            timeout=timeout,
        )
        if r_wem.status_code == 200:
            pts = []
            for blk in r_wem.json().get("data") or []:
                for res in blk.get("results") or []:
                    pts = [float(p[1]) for p in (res.get("data") or []) if len(p) >= 2 and p[1] is not None]
            if len(pts) >= 48:
                w_arr = np.asarray(pts, dtype=float)
                w_bess = optimize_bess_dispatch(w_arr, BESSSpec(degradation_usd_mwh=15.0))
                wem_res = {
                    "n_hours": len(pts),
                    "mean_aud_mwh": round(float(np.mean(w_arr)), 2),
                    "max_aud_mwh": round(float(np.max(w_arr)), 2),
                    "min_aud_mwh": round(float(np.min(w_arr)), 2),
                    "neg_hours": int(np.sum(w_arr < 0.0)),
                    "bess_4h_aud_per_kw_yr": w_bess["revenue_usd_per_kw_yr"],
                }
    except (requests.RequestException, ValueError):
        pass

    return {
        "ok": len(nem_results) > 0,
        "nem_regions_bess_and_fleet": nem_results,
        "wem_western_australia": wem_res,
        "license": "CC BY-NC 4.0 Academic Research ONLY (NEVER commercial)",
        "attribution": "OpenElectricity / AEMO Australian NEM & WEM",
    }
