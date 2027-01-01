"""Zero-Key Commercial-Safe Physical Chokepoint, Power, Maritime, Weather & SEC EDGAR Connectors (Gen 4.4).

Connects 9 high-value zero-API-key primary public sources:
  1. PEGELONLINE WSV (Germany, CC0 DL-DE-Zero-2.0) -> Rhine River Kaub gauge (cm) & 30d history
  2. NOAA NWPS (US Public Domain) -> Mississippi River gauges (Memphis, Cairo, Baton Rouge)
  3. Elexon BMRS Insights API (UK Open Data) -> Great Britain half-hourly System Sell/Buy & NIV
  4. Finnish Digitraffic Marine AIS (CC BY 4.0) -> Live Baltic Sea & Gulf of Finland IMO tankers
  5. Energi Data Service / Energinet DK (Open Commercial) -> Live DE/DK1/DK2 DA EUR/MWh & DK CO2Emis
  6. NASA POWER (US Public Domain) -> Global 50m wind, solar irradiance, 2m temp, precipitation
  7. NOAA NHC (US Public Domain) -> Active Atlantic/Gulf hurricane threat monitor (USGC refining/LNG)
  8. SEC EDGAR XBRL (US Public Domain) -> Live 10-Q/10-K Capex/Revenue for XOM, CVX, VLO, MPC, LNG, FCX, ADM
  9. Open-Meteo (Research-only non-commercial free tier) -> 7-day 100m wind/solar/temp forecasts
"""

from __future__ import annotations

import base64
import json
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.auth import HTTPBasicAuth

PEGELONLINE_KAUB_BASE = "https://www.pegelonline.wsv.de/webservices/rest-api/v2/stations/KAUB/W"
NOAA_NWPS_BASE = "https://api.water.noaa.gov/nwps/v1/gauges"
ELEXON_SYSTEM_PRICES_URL = "https://data.elexon.co.uk/bmrs/api/v1/balancing/settlement/system-prices"
DIGITRAFFIC_AIS_BASE = "https://meri.digitraffic.fi/api/ais/v1"
ENERGINET_BASE = "https://api.energidataservice.dk/dataset"
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
NOAA_NHC_URL = "https://www.nhc.noaa.gov/CurrentStorms.json"
SEC_EDGAR_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

SEC_ENERGY_PEERS: dict[str, tuple[str, str]] = {
    "XOM": ("0000034088", "Exxon Mobil"),
    "CVX": ("0000093410", "Chevron"),
    "VLO": ("0001035002", "Valero Energy"),
    "MPC": ("0001510295", "Marathon Petroleum"),
    "LNG": ("0000003570", "Cheniere Energy"),
    "FCX": ("0000831259", "Freeport-McMoRan"),
    "ADM": ("0000007084", "Archer-Daniels-Midland"),
}


def fetch_rhine_kaub_water_level(
    *,
    cache_dir: Path | None = None,
    timeout: int = 20,
) -> dict[str, Any]:
    """Fetch live + 30-day Rhine River Kaub gauge (cm) from German WSV PEGELONLINE (CC0)."""
    today_s = date.today().isoformat()
    cf = cache_dir / f"pegelonline_kaub_{today_s}.json" if cache_dir else None
    if cf is not None and cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))

    r_cur = requests.get(f"{PEGELONLINE_KAUB_BASE}/currentmeasurement.json", timeout=timeout)
    r_cur.raise_for_status()
    cur = r_cur.json()
    r_hist = requests.get(f"{PEGELONLINE_KAUB_BASE}/measurements.json", params={"start": "P30D"}, timeout=timeout)
    r_hist.raise_for_status()
    hist = r_hist.json() if isinstance(r_hist.json(), list) else []
    vals = [float(x["value"]) for x in hist if x.get("value") is not None]
    cur_cm = float(cur.get("value") or 0.0)
    # Operational Geneva physical threshold: <80 cm severely restricts ARA-to-Germany diesel/coal barges
    if cur_cm < 80.0:
        barge_regime = "CRITICAL_LOW_WATER_DRAFT_RESTRICTION"
    elif cur_cm < 120.0:
        barge_regime = "TIGHT_LOW_WATER_WATCH"
    else:
        barge_regime = "NORMAL_FULL_DRAFT"

    res = {
        "station": "Kaub (Middle Rhine km 546.3)",
        "timestamp": str(cur.get("timestamp") or ""),
        "current_cm": round(cur_cm, 1),
        "barge_draft_regime": barge_regime,
        "critical_threshold_cm": 80.0,
        "hist_30d_obs": len(vals),
        "hist_30d_min_cm": round(min(vals), 1) if vals else None,
        "hist_30d_mean_cm": round(float(np.mean(vals)), 1) if vals else None,
        "hist_30d_max_cm": round(max(vals), 1) if vals else None,
        "license": "Datenlizenz Deutschland Zero 2.0 (CC0 Public Domain)",
        "attribution": "WSV PEGELONLINE (German Federal Waterways and Shipping Administration)",
    }
    if cf is not None:
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def fetch_mississippi_river_gauges(
    *,
    gauges: tuple[str, ...] = ("MEMT1", "CIRI2", "BTRL1"),
    cache_dir: Path | None = None,
    timeout: int = 20,
) -> dict[str, Any]:
    """Fetch live & forecast Mississippi River grain-barge corridor gauges from NOAA NWPS (US Public Domain)."""
    today_s = date.today().isoformat()
    cf = cache_dir / f"noaa_nwps_mississippi_{today_s}.json" if cache_dir else None
    if cf is not None and cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))

    out_g: dict[str, Any] = {}
    for gid in gauges:
        try:
            r = requests.get(f"{NOAA_NWPS_BASE}/{gid}", timeout=timeout)
            if r.status_code != 200:
                continue
            j = r.json()
            st = j.get("status") or {}
            obs = st.get("observed") or {}
            fc = st.get("forecast") or {}
            p_val = obs.get("primary")
            regime = "NORMAL_BARGE_DRAFT"
            if gid == "MEMT1" and p_val is not None:
                if float(p_val) < -5.0:
                    regime = "CRITICAL_LOW_WATER_BARGE_BOTTLENECK"
                elif float(p_val) < 0.0:
                    regime = "LOW_WATER_DRAFT_WATCH"
            out_g[gid] = {
                "name": str(j.get("name") or gid),
                "observed_ft": float(p_val) if p_val is not None else None,
                "observed_kcfs": float(obs["secondary"]) if obs.get("secondary") is not None else None,
                "observed_utc": str(obs.get("validTime") or ""),
                "forecast_ft": float(fc["primary"]) if fc.get("primary") is not None else None,
                "forecast_utc": str(fc.get("validTime") or ""),
                "barge_regime": regime,
            }
        except (requests.RequestException, ValueError):
            continue
        time.sleep(0.15)
    res = {
        "gauges": out_g,
        "license": "US Federal Public Domain",
        "attribution": "NOAA National Water Prediction Service (NWPS)",
    }
    if cf is not None:
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def fetch_elexon_uk_imbalance_prices(
    *,
    days: int = 7,
    cache_dir: Path | None = None,
    timeout: int = 20,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch Great Britain half-hourly System Sell/Buy imbalance prices & NIV from Elexon BMRS (zero key)."""
    end_d = date.today() - timedelta(days=1)
    cf = cache_dir / f"elexon_uk_imbalance_{days}d_{end_d.isoformat()}.parquet" if cache_dir else None
    if cf is not None and cf.exists():
        df = pd.read_parquet(cf)
    else:
        rows: list[dict[str, Any]] = []
        for off in range(int(days)):
            d_s = (end_d - timedelta(days=off)).isoformat()
            try:
                r = requests.get(f"{ELEXON_SYSTEM_PRICES_URL}/{d_s}", timeout=timeout)
                if r.status_code != 200:
                    continue
                for item in r.json().get("data") or []:
                    rows.append(
                        {
                            "settlement_date": str(item.get("settlementDate") or d_s),
                            "settlement_period": int(item.get("settlementPeriod") or 0),
                            "ssp_gbp_mwh": pd.to_numeric(item.get("systemSellPrice"), errors="coerce"),
                            "sbp_gbp_mwh": pd.to_numeric(item.get("systemBuyPrice"), errors="coerce"),
                            "niv_mwh": pd.to_numeric(item.get("netImbalanceVolume"), errors="coerce"),
                        }
                    )
            except (requests.RequestException, ValueError):
                continue
            time.sleep(0.15)
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.dropna(subset=["ssp_gbp_mwh"]).sort_values(["settlement_date", "settlement_period"]).reset_index(drop=True)
            if cf is not None:
                cf.parent.mkdir(parents=True, exist_ok=True)
                df.to_parquet(cf, index=False)

    meta: dict[str, Any] = {
        "n_half_hours": int(len(df)),
        "days_requested": int(days),
        "license": "UK BMRS Open Data Licence (zero API key)",
        "attribution": "Elexon BMRS Insights Solution (Great Britain Balancing Mechanism)",
    }
    if not df.empty:
        meta.update(
            {
                "mean_ssp_gbp_mwh": round(float(df["ssp_gbp_mwh"].mean()), 2),
                "max_ssp_gbp_mwh": round(float(df["ssp_gbp_mwh"].max()), 2),
                "min_ssp_gbp_mwh": round(float(df["ssp_gbp_mwh"].min()), 2),
                "neg_price_periods": int((df["ssp_gbp_mwh"] < 0.0).sum()),
                "mean_niv_mwh": round(float(df["niv_mwh"].mean()), 1),
            }
        )
    return df, meta


def fetch_digitraffic_baltic_ais_tankers(
    *,
    timeout: int = 25,
) -> dict[str, Any]:
    """Fetch live Baltic Sea & Gulf of Finland AIS filtered strictly by IMO shipType (CC BY 4.0, zero key)."""
    hdr = {"Digitraffic-User": "PhysQuant-Research/1.0", "Accept-Encoding": "gzip"}
    r_m = requests.get(f"{DIGITRAFFIC_AIS_BASE}/vessels", headers=hdr, timeout=timeout)
    r_m.raise_for_status()
    r_l = requests.get(f"{DIGITRAFFIC_AIS_BASE}/locations", headers=hdr, timeout=timeout)
    r_l.raise_for_status()
    v_meta = {int(v["mmsi"]): v for v in (r_m.json() or []) if isinstance(v, dict) and v.get("mmsi")}
    feats = (r_l.json().get("features") or []) if isinstance(r_l.json(), dict) else []

    tankers = []
    cargo = 0
    for f in feats:
        mmsi = int(f.get("mmsi") or (f.get("properties") or {}).get("mmsi") or 0)
        meta = v_meta.get(mmsi)
        if not meta:
            continue
        st = int(meta.get("shipType") or 0)
        if 70 <= st <= 79:
            cargo += 1
            continue
        if not (80 <= st <= 89):
            continue
        props = f.get("properties") or {}
        coords = (f.get("geometry") or {}).get("coordinates") or [None, None]
        sog = float(props.get("sog") or 0.0)
        nav = int(props.get("navStat") if props.get("navStat") is not None else -1)
        anchored = (sog < 0.5) or (nav in (1, 5))
        tankers.append(
            {
                "mmsi": mmsi,
                "name": str(meta.get("name") or "").strip(),
                "ship_type": st,
                "lon": float(coords[0]) if coords[0] is not None else None,
                "lat": float(coords[1]) if coords[1] is not None else None,
                "sog_kt": sog,
                "anchored": anchored,
                "underway": (not anchored) and sog >= 2.0,
            }
        )

    t_tot = len(tankers)
    t_und = sum(1 for t in tankers if t["underway"])
    t_anc = sum(1 for t in tankers if t["anchored"])
    speeds = [t["sog_kt"] for t in tankers if t["underway"]]
    return {
        "total_baltic_locations": len(feats),
        "tankers_total": t_tot,
        "tankers_underway": t_und,
        "tankers_anchored": t_anc,
        "anchored_ratio_pct": round(100.0 * t_anc / max(t_tot, 1), 1),
        "median_underway_speed_kt": round(float(np.median(speeds)), 2) if speeds else 0.0,
        "cargo_bulk_total": cargo,
        "license": "CC BY 4.0 (Commercial-Safe)",
        "attribution": "Fintraffic Digitraffic Marine AIS (Baltic Sea / Gulf of Finland)",
    }


def fetch_energinet_eu_power_and_co2(
    *,
    days: int = 14,
    cache_dir: Path | None = None,
    timeout: int = 25,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Fetch real settled European Day-Ahead Power (DE, DK1, DK2) & live DK CO2Emis from Energinet (zero key)."""
    today_s = date.today().isoformat()
    start_s = (date.today() - timedelta(days=int(days))).isoformat()
    cf = cache_dir / f"energinet_da_{days}d_{today_s}.parquet" if cache_dir else None

    if cf is not None and cf.exists():
        raw_df = pd.read_parquet(cf)
    else:
        r = requests.get(
            f"{ENERGINET_BASE}/DayAheadPrices",
            params={"start": f"{start_s}T00:00", "limit": 50000},
            timeout=timeout,
        )
        r.raise_for_status()
        recs = r.json().get("records") or []
        raw_df = pd.DataFrame(recs)
        if not raw_df.empty and cf is not None:
            cf.parent.mkdir(parents=True, exist_ok=True)
            raw_df.to_parquet(cf, index=False)

    by_zone: dict[str, pd.DataFrame] = {}
    zone_stats: dict[str, Any] = {}
    if not raw_df.empty and {"TimeUTC", "PriceArea", "DayAheadPriceEUR"}.issubset(raw_df.columns):
        raw_df["timestamp_utc"] = pd.to_datetime(raw_df["TimeUTC"], utc=True, errors="coerce").dt.floor("h")
        raw_df["price_eur_mwh"] = pd.to_numeric(raw_df["DayAheadPriceEUR"], errors="coerce")
        for z in ("DE", "DK1", "DK2"):
            sub = raw_df[raw_df["PriceArea"] == z].dropna(subset=["timestamp_utc", "price_eur_mwh"])
            if sub.empty:
                continue
            # Resample 15-min or hourly cleanly to hourly mean EUR/MWh
            h_df = (
                sub.groupby("timestamp_utc", as_index=False)["price_eur_mwh"]
                .mean()
                .sort_values("timestamp_utc")
                .reset_index(drop=True)
            )
            by_zone[z] = h_df
            zone_stats[z] = {
                "n_hours": int(len(h_df)),
                "mean_eur_mwh": round(float(h_df["price_eur_mwh"].mean()), 2),
                "max_eur_mwh": round(float(h_df["price_eur_mwh"].max()), 2),
                "min_eur_mwh": round(float(h_df["price_eur_mwh"].min()), 2),
                "neg_hours": int((h_df["price_eur_mwh"] < 0.0).sum()),
            }

    # Live 5-min CO2 intensity (DK1 / DK2)
    co2_latest: dict[str, Any] = {}
    try:
        r_c = requests.get(f"{ENERGINET_BASE}/CO2Emis", params={"limit": 10}, timeout=timeout)
        if r_c.status_code == 200:
            for item in r_c.json().get("records") or []:
                pa = str(item.get("PriceArea") or "")
                if pa in ("DK1", "DK2") and pa not in co2_latest:
                    co2_latest[pa] = {
                        "utc": str(item.get("Minutes5UTC") or ""),
                        "co2_gco2_kwh": float(item.get("CO2Emission") or 0.0),
                    }
    except (requests.RequestException, ValueError):
        pass

    return by_zone, {
        "zones": zone_stats,
        "live_dk_co2_intensity": co2_latest,
        "license": "Energinet Open Commercial Data (zero API key)",
        "attribution": "Energinet Energi Data Service (Denmark / DE-LU Day-Ahead & CO2)",
    }


def fetch_nasa_power_hub_weather(
    *,
    days: int = 30,
    cache_dir: Path | None = None,
    timeout: int = 25,
) -> dict[str, Any]:
    """Fetch US Public-Domain NASA POWER 50m wind, solar irradiance, temp & precip across 3 trading hubs."""
    end_d = date.today() - timedelta(days=3)
    start_d = end_d - timedelta(days=int(days))
    cf = cache_dir / f"nasa_power_3hubs_{end_d.isoformat()}.json" if cache_dir else None
    if cf is not None and cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))

    hubs = {
        "Houston_ERCOT_USGC": (29.76, -95.36),
        "North_Sea_Hamburg_DE": (53.55, 9.99),
        "Des_Moines_Corn_Belt": (41.59, -93.62),
    }
    res_hubs: dict[str, Any] = {}
    for name, (lat, lon) in hubs.items():
        try:
            r = requests.get(
                NASA_POWER_URL,
                params={
                    "parameters": "T2M,WS50M,ALLSKY_SFC_SW_DWN,PRECTOTCORR",
                    "community": "RE",
                    "longitude": lon,
                    "latitude": lat,
                    "start": start_d.strftime("%Y%m%d"),
                    "end": end_d.strftime("%Y%m%d"),
                    "format": "JSON",
                },
                timeout=timeout,
            )
            if r.status_code != 200:
                continue
            p = (r.json().get("properties") or {}).get("parameter") or {}
            def _clean(d: dict[str, Any]) -> list[float]:
                return [float(v) for v in d.values() if v is not None and float(v) > -900.0]
            t2m = _clean(p.get("T2M") or {})
            ws50 = _clean(p.get("WS50M") or {})
            sol = _clean(p.get("ALLSKY_SFC_SW_DWN") or {})
            prcp = _clean(p.get("PRECTOTCORR") or {})
            res_hubs[name] = {
                "n_days": len(t2m),
                "mean_temp_c": round(float(np.mean(t2m)), 2) if t2m else None,
                "mean_wind_50m_ms": round(float(np.mean(ws50)), 2) if ws50 else None,
                "mean_solar_kwh_m2_d": round(float(np.mean(sol)), 2) if sol else None,
                "total_precip_mm": round(float(np.sum(prcp)), 1) if prcp else None,
            }
        except (requests.RequestException, ValueError):
            continue
        time.sleep(0.25)

    res = {
        "window": [start_d.isoformat(), end_d.isoformat()],
        "hubs": res_hubs,
        "license": "US Federal Public Domain (commercial-safe)",
        "attribution": "NASA Langley Research Center POWER Project",
    }
    if cf is not None:
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def fetch_noaa_nhc_hurricanes(*, timeout: int = 12) -> dict[str, Any]:
    """Fetch active Atlantic/Gulf tropical cyclones from NOAA NHC (US Public Domain)."""
    r = requests.get(NOAA_NHC_URL, timeout=timeout)
    r.raise_for_status()
    storms = r.json().get("activeStorms") or []
    return {
        "active_storm_count": len(storms),
        "storms": [
            {
                "name": str(s.get("name") or ""),
                "classification": str(s.get("classification") or ""),
                "intensity_kt": s.get("intensity"),
                "lat": s.get("latitudeNumeric"),
                "lon": s.get("longitudeNumeric"),
            }
            for s in storms
        ],
        "usgc_threat_alert": any(
            (s.get("latitudeNumeric") is not None and 18.0 <= float(s["latitudeNumeric"]) <= 31.0 and -98.0 <= float(s.get("longitudeNumeric") or 0) <= -80.0)
            for s in storms
        ),
        "license": "US Federal Public Domain",
        "attribution": "NOAA National Hurricane Center (NHC)",
    }


def fetch_sec_edgar_energy_fundamentals(
    *,
    cache_dir: Path | None = None,
    timeout: int = 25,
) -> dict[str, Any]:
    """Fetch live 10-Q/10-K Capex, Operating Cash Flow & Revenue from SEC EDGAR XBRL (US Public Domain)."""
    today_m = date.today().isoformat()[:7]
    cf = cache_dir / f"sec_edgar_energy_peers_{today_m}.json" if cache_dir else None
    if cf is not None and cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))

    hdr = {"User-Agent": "PhysQuantResearch sdharm@unc.edu"}
    peers: dict[str, Any] = {}
    for ticker, (cik, name) in SEC_ENERGY_PEERS.items():
        try:
            r = requests.get(f"{SEC_EDGAR_FACTS_URL}/CIK{cik}.json", headers=hdr, timeout=timeout)
            if r.status_code != 200:
                continue
            usgaap = (r.json().get("facts") or {}).get("us-gaap") or {}

            def _latest_fy(keys: tuple[str, ...], facts: dict[str, Any] = usgaap) -> dict[str, Any] | None:
                # Scan ALL candidate XBRL tags so post-2018 ASC 606 tag migrations never return stale years.
                best: dict[str, Any] | None = None
                best_key: tuple[str, str] = ("", "")
                for k in keys:
                    units = ((facts.get(k) or {}).get("units") or {}).get("USD") or []
                    for x in units:
                        if x.get("form") in ("10-K", "10-K/A") and x.get("val") is not None and str(x.get("fp")) == "FY":
                            cand_key = (str(x.get("end") or ""), str(x.get("filed") or ""))
                            if best is None or cand_key > best_key:
                                best = x
                                best_key = cand_key
                return best

            capex = _latest_fy(("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"))
            ocf = _latest_fy(("NetCashProvidedByUsedInOperatingActivities",))
            rev = _latest_fy(("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"))
            capex_b = round(float(capex["val"]) / 1e9, 2) if capex else None
            ocf_b = round(float(ocf["val"]) / 1e9, 2) if ocf else None
            rev_b = round(float(rev["val"]) / 1e9, 2) if rev else None
            peers[ticker] = {
                "name": name,
                "latest_fy_end": str((capex or ocf or rev or {}).get("end") or ""),
                "capex_usd_bn": capex_b,
                "ocf_usd_bn": ocf_b,
                "revenue_usd_bn": rev_b,
                "capex_to_ocf_ratio": round(capex_b / max(ocf_b, 1e-6), 3) if (capex_b is not None and ocf_b and ocf_b > 0) else None,
            }
        except (requests.RequestException, ValueError):
            continue
        time.sleep(0.20)

    res = {
        "n_peers": len(peers),
        "peers": peers,
        "license": "US Federal Public Domain (SEC EDGAR XBRL)",
        "attribution": "U.S. Securities and Exchange Commission EDGAR Company Facts API",
    }
    if cf is not None:
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def fetch_open_meteo_hub_forecasts(*, forecast_days: int = 7, timeout: int = 15) -> dict[str, Any]:
    """Fetch 7-day ECMWF/GFS 100m wind, solar & 2m temp forecasts from Open-Meteo (research-only)."""
    hubs = {
        "North_Sea_DE": (53.55, 9.99),
        "Houston_ERCOT": (29.76, -95.36),
        "Chicago_Midwest": (41.88, -87.63),
    }
    out: dict[str, Any] = {}
    for name, (lat, lon) in hubs.items():
        try:
            r = requests.get(
                OPEN_METEO_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "hourly": "temperature_2m,wind_speed_100m,shortwave_radiation",
                    "wind_speed_unit": "ms",
                    "forecast_days": int(forecast_days),
                },
                timeout=timeout,
            )
            if r.status_code != 200:
                continue
            h = r.json().get("hourly") or {}
            w = np.array([float(x) for x in (h.get("wind_speed_100m") or []) if x is not None], dtype=float)
            t_c = np.array([float(x) for x in (h.get("temperature_2m") or []) if x is not None], dtype=float)
            rad = np.array([float(x) for x in (h.get("shortwave_radiation") or []) if x is not None], dtype=float)
            t_f = t_c * 9.0 / 5.0 + 32.0
            hdd_daily = float(np.sum(np.maximum(0.0, 65.0 - t_f)) / 24.0) if t_f.size else 0.0
            out[name] = {
                "forecast_hours": int(w.size),
                "mean_wind_100m_ms": round(float(w.mean()), 2) if w.size else None,
                "min_wind_100m_ms": round(float(w.min()), 2) if w.size else None,
                "dunkelflaute_calm_hours_lt_4ms": int((w < 4.0).sum()) if w.size else 0,
                "forecast_7d_hdd65": round(hdd_daily, 1),
                "peak_solar_wm2": round(float(rad.max()), 1) if rad.size else None,
            }
        except (requests.RequestException, ValueError):
            continue
        time.sleep(0.15)
    return {
        "forecast_days": int(forecast_days),
        "hubs": out,
        "license": "CC BY 4.0 Non-Commercial Research Tier (Open-Meteo)",
        "attribution": "Open-Meteo Weather Forecast API (ECMWF/GFS)",
    }


def fetch_rte_france_nuclear_flows_wholesale(*, timeout: int = 18) -> dict[str, Any]:
    """Fetch live French Nuclear MW, generation mix, cross-border flows & wholesale prices via RTE OAuth2."""
    def _token(tag: str) -> str | None:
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
        rt = requests.post(
            "https://digital.iservices.rte-france.com/token/oauth/",
            headers={"Authorization": f"Basic {b64}", "Content-Type": "application/x-www-form-urlencoded"},
            timeout=timeout,
        )
        if rt.status_code != 200:
            return None
        return str(rt.json().get("access_token") or "") or None

    out: dict[str, Any] = {
        "ok": False,
        "generation_mw": {},
        "nuclear_mw": None,
        "net_export_mw": None,
        "flows_mw": {},
        "wholesale_eur_mwh": {},
        "license": "RTE France Open Data (Commercial-Safe)",
        "attribution": "RTE (Reseau de Transport d'Electricite France)",
    }
    try:
        t_gen = _token("ACTUAL_GENERATION")
        if t_gen:
            rg = requests.get(
                "https://digital.iservices.rte-france.com/open_api/actual_generation/v1/actual_generations_per_production_type",
                headers={"Authorization": f"Bearer {t_gen}", "Accept": "application/json"},
                timeout=timeout,
            )
            if rg.status_code == 200:
                gen_map: dict[str, float] = {}
                for blk in rg.json().get("actual_generations_per_production_type") or []:
                    pt = str(blk.get("production_type") or "")
                    vals = blk.get("values") or []
                    if pt and vals and vals[-1].get("value") is not None:
                        gen_map[pt] = float(vals[-1]["value"])
                out["generation_mw"] = gen_map
                out["nuclear_mw"] = gen_map.get("NUCLEAR")
                out["ok"] = bool(gen_map)
    except (requests.RequestException, ValueError):
        pass

    try:
        t_fl = _token("PHYSICAL_FLOWS")
        if t_fl:
            rf = requests.get(
                "https://digital.iservices.rte-france.com/open_api/physical_flow/v1/physical_flows",
                headers={"Authorization": f"Bearer {t_fl}", "Accept": "application/json"},
                timeout=timeout,
            )
            if rf.status_code == 200:
                net_exp = 0.0
                flows: dict[str, float] = {}
                for blk in rf.json().get("physical_flows") or []:
                    snd = str(blk.get("sender_country_name") or "")
                    rcv = str(blk.get("receiver_country_name") or "")
                    vals = blk.get("values") or []
                    if not vals or vals[-1].get("value") is None:
                        continue
                    mw = float(vals[-1]["value"])
                    flows[f"{snd}->{rcv}"] = mw
                    if snd == "France":
                        net_exp += mw
                    elif rcv == "France":
                        net_exp -= mw
                out["flows_mw"] = flows
                out["net_export_mw"] = round(net_exp, 1)
                if flows:
                    out["ok"] = True
    except (requests.RequestException, ValueError):
        pass

    try:
        t_wh = _token("WHOLESALE_MARKETS")
        if t_wh:
            now_cet = datetime.now(timezone(timedelta(hours=1))).replace(minute=0, second=0, microsecond=0)
            rw = requests.get(
                "https://digital.iservices.rte-france.com/open_api/wholesale_market/v3/france_power_exchanges",
                headers={"Authorization": f"Bearer {t_wh}", "Accept": "application/json"},
                params={"start_date": (now_cet - timedelta(days=1)).isoformat(), "end_date": now_cet.isoformat()},
                timeout=timeout,
            )
            if rw.status_code == 200:
                blk = (rw.json().get("france_power_exchanges") or [{}])[0]
                vals = blk.get("values") or []
                pxs = [float(x["price"]) for x in vals if x.get("price") is not None]
                if pxs:
                    out["wholesale_eur_mwh"] = {
                        "n_intervals": len(pxs),
                        "mean_eur_mwh": round(float(np.mean(pxs)), 2),
                        "max_eur_mwh": round(float(np.max(pxs)), 2),
                        "min_eur_mwh": round(float(np.min(pxs)), 2),
                        "latest_eur_mwh": round(pxs[-1], 2),
                    }
                    out["ok"] = True
    except (requests.RequestException, ValueError):
        pass
    return out


def fetch_fingrid_nordic_power(*, timeout: int = 15) -> dict[str, Any]:
    """Fetch live Finnish Nuclear, Wind & Consumption MW via Fingrid Open Data (CC BY 4.0)."""
    key = os.getenv("FINGRID_API_KEY", "").strip()
    if not key:
        return {"ok": False, "reason": "FINGRID_API_KEY unset"}
    metrics: dict[str, Any] = {}
    for idx, (ds_id, label) in enumerate(((188, "nuclear_mw"), (181, "wind_mw"), (193, "consumption_mw"))):
        if idx > 0:
            time.sleep(1.6)
        try:
            r = requests.get(
                f"https://data.fingrid.fi/api/datasets/{ds_id}/data/latest",
                headers={"x-api-key": key, "Accept": "application/json"},
                timeout=timeout,
            )
            if r.status_code == 200:
                jd = r.json()
                metrics[label] = round(float(jd.get("value") or 0.0), 1)
                metrics[f"{label}_utc"] = str(jd.get("endTime") or "")
        except (requests.RequestException, ValueError):
            continue
    return {
        "ok": len(metrics) > 0,
        "metrics": metrics,
        "license": "CC BY 4.0 (Commercial-Safe)",
        "attribution": "Fingrid Oyj Open Data (Finland / Nordic TSO)",
    }


def fetch_ree_esios_european_spot(*, timeout: int = 15) -> dict[str, Any]:
    """Fetch live 6-country Western European Day-Ahead SPOT prices via REE Spain ESIOS #600."""
    tok = os.getenv("ESIOS_API_TOKEN", "").strip()
    if not tok:
        return {"ok": False, "reason": "ESIOS_API_TOKEN unset"}
    try:
        r = requests.get(
            "https://api.esios.ree.es/indicators/600",
            headers={"Accept": "application/json; application/vnd.esios-api-v1+json", "x-api-key": tok},
            timeout=timeout,
        )
        if r.status_code != 200:
            return {"ok": False, "status": r.status_code}
        vals = (r.json().get("indicator") or {}).get("values") or []
        by_geo: dict[str, list[float]] = {}
        for v in vals:
            gn = str(v.get("geo_name") or "")
            if gn and v.get("value") is not None:
                by_geo.setdefault(gn, []).append(float(v["value"]))
        zones = {
            gn: {
                "n_periods": len(pxs),
                "mean_eur_mwh": round(float(np.mean(pxs)), 2),
                "max_eur_mwh": round(float(np.max(pxs)), 2),
                "min_eur_mwh": round(float(np.min(pxs)), 2),
            }
            for gn, pxs in by_geo.items()
        }
        return {
            "ok": len(zones) > 0,
            "zones": zones,
            "license": "Red Electrica de Espana ESIOS Open Data (Commercial-Safe)",
            "attribution": "REE Spain ESIOS Indicator #600 (European SPOT)",
        }
    except (requests.RequestException, ValueError) as exc:
        return {"ok": False, "error": type(exc).__name__}


def fetch_openelectricity_australia_nem(*, timeout: int = 18) -> dict[str, Any]:
    """Fetch Australian NEM hourly regional market prices (ACADEMIC CC BY-NC 4.0 ONLY - phys-quant-engine)."""
    key = os.getenv("OPENELECTRICITY_API_KEY", "").strip()
    if not key:
        return {"ok": False, "reason": "OPENELECTRICITY_API_KEY unset"}
    try:
        r = requests.get(
            "https://api.openelectricity.org.au/v4/market/network/NEM",
            headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
            params={"metrics": "price", "interval": "1h", "primary_grouping": "network_region"},
            timeout=timeout,
        )
        if r.status_code != 200:
            return {"ok": False, "status": r.status_code}
        blocks = r.json().get("data") or []
        regions: dict[str, Any] = {}
        for blk in blocks:
            for res in blk.get("results") or []:
                reg = str((res.get("columns") or {}).get("region") or res.get("name") or "")
                pts = [float(p[1]) for p in (res.get("data") or []) if len(p) >= 2 and p[1] is not None]
                if reg and pts:
                    regions[reg] = {
                        "n_hours": len(pts),
                        "mean_aud_mwh": round(float(np.mean(pts)), 2),
                        "max_aud_mwh": round(float(np.max(pts)), 2),
                        "min_aud_mwh": round(float(np.min(pts)), 2),
                        "neg_hours": sum(1 for x in pts if x < 0.0),
                    }
        return {
            "ok": len(regions) > 0,
            "regions": regions,
            "license": "CC BY-NC 4.0 Academic Research ONLY (NEVER commercial)",
            "attribution": "OpenElectricity / AEMO Australian NEM",
        }
    except (requests.RequestException, ValueError) as exc:
        return {"ok": False, "error": type(exc).__name__}


def fetch_watttime_caiso_moer(*, timeout: int = 15) -> dict[str, Any]:
    """Fetch live CAISO_NORTH marginal CO2 signal via WattTime free tier (fails gracefully if email unverified)."""
    user = os.getenv("WATTTIME_USERNAME", "").strip()
    pwd = os.getenv("WATTTIME_PASSWORD", "").strip()
    if not user or not pwd:
        return {"ok": False, "reason": "WATTTIME credentials unset"}
    try:
        rl = requests.get("https://api.watttime.org/login", auth=HTTPBasicAuth(user, pwd), timeout=timeout)
        if rl.status_code != 200:
            return {"ok": False, "status": rl.status_code, "note": "Verify email link to activate WattTime login"}
        tok = str(rl.json().get("token") or "")
        rs = requests.get(
            "https://api.watttime.org/v3/signal-index",
            headers={"Authorization": f"Bearer {tok}"},
            params={"region": "CAISO_NORTH", "signal_type": "co2_moer"},
            timeout=timeout,
        )
        if rs.status_code != 200:
            return {"ok": False, "status": rs.status_code}
        return {
            "ok": True,
            "region": "CAISO_NORTH",
            "payload": rs.json(),
            "attribution": "WattTime Free Preview API (CAISO_NORTH co2_moer)",
        }
    except (requests.RequestException, ValueError) as exc:
        return {"ok": False, "error": type(exc).__name__}
