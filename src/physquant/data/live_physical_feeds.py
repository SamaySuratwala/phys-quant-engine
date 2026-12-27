"""Primary Live Physical Commodity & Energy Data Clients (Gen 4.3).

Unified, polite, rate-limited HTTP connectors for all 14 live primary APIs plus
3 commercial-safe open-license grid carbon/renewable feeds:
  1. GridStatus.io      (GRIDSTATUS_API_KEY)      -> Settled US ISO DA/RT LMPs, AS & Wind/Solar forecasts
  2. GIE AGSI+/ALSI/IIP (GIE_API_KEY)             -> 10y EU/country gas storage, Salt vs Depleted split, LNG & REMIT
  3. BarentsWatch AIS   (BARENTSWATCH_CLIENT_*)   -> Live & 7d Historic Chokepoint North Sea AIS (NLOD, IMO filtered)
  4. Electricity Maps   (ELECTRICITY_MAPS_API_KEY)-> Academic-license-only 24h grid carbon intensity calibration
  5. Commercial Grid    (UK NESO / Fraunhofer / EIA-930) -> CC BY 4.0 & US Public Domain carbon/renewable telemetry
  6. USDA NASS          (USDA_NASS_API_KEY)       -> US crop yields, weekly G/E condition & quarterly grain stocks
  7. USDA FAS ESR/PSD   (API_DATA_GOV_KEY)        -> Weekly US ag export sales pace & global WASDE/PSD balances
  8. EIA v2             (EIA_API_KEY)             -> Weekly US ethanol production/stocks & hourly ISO fuel mix
  9. NOAA NCEI CDO      (NOAA_CDO_TOKEN)          -> 5-hub US station TMAX/TMIN Heating/Cooling Degree Days
 10. FRED               (FRED_API_KEY)            -> Macro regime panel (Broad USD, 10Y Breakeven, 2s10s, HY OAS)
 11. UN Comtrade        (COMTRADE_API_KEY)        -> Bilateral HS-code physical trade matrices (Soy, Crude, Copper)
 12. Copernicus CDS     (CDS_API_KEY)             -> ECMWF ERA5 via ecmwf-datastores-client (see era5_weather.py)
 13. Alpha Vantage      (ALPHA_VANTAGE_API_KEY)   -> Backup commodity spot & realtime FX JSON feed
 14. CBOT Board Crush   (Yahoo Futures v8)        -> Real daily ZS=F / ZM=F / ZL=F Soybean Board Crush margin

License & Secret Discipline:
  - Raw third-party/academic responses are cached ONLY under gitignored ``data/raw/public/live_feeds/``.
  - ``ELECTRICITY_MAPS_API_KEY`` is strictly restricted to academic research (no commercial use or raw redistribution).
  - Fraunhofer Energy-Charts is called strictly on CC BY 4.0 public generation/renewable endpoints (NO EPEX prices).
  - Any published output derived from GIE data must cite Gas Infrastructure Europe (GIE AGSI+/ALSI/IIP).
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

GRIDSTATUS_BASE = "https://api.gridstatus.io/v1/datasets"
GIE_AGSI_ENDPOINT = "https://agsi.gie.eu/api"
GIE_ALSI_ENDPOINT = "https://alsi.gie.eu/api"
GIE_IIP_ENDPOINT = "https://iip.gie.eu/api"
BARENTSWATCH_TOKEN_URL = "https://id.barentswatch.no/connect/token"
BARENTSWATCH_AIS_URL = "https://live.ais.barentswatch.no/v1/latest/combined"
BARENTSWATCH_HISTORIC_AREA_URL = "https://historic.ais.barentswatch.no/v1/historic/mmsiinarea"
ELECTRICITY_MAPS_URL = "https://api.electricitymaps.com/v3/carbon-intensity/latest"
ELECTRICITY_MAPS_HISTORY_URL = "https://api.electricitymaps.com/v3/carbon-intensity/history"
UK_NESO_INTENSITY_URL = "https://api.carbonintensity.org.uk/intensity"
UK_NESO_GENERATION_URL = "https://api.carbonintensity.org.uk/generation"
ENERGY_CHARTS_BASE = "https://api.energy-charts.info"
EIA_V2_BASE = "https://api.eia.gov/v2"
FRED_OBS_URL = "https://api.stlouisfed.org/fred/series/observations"
NOAA_CDO_DATA_URL = "https://www.ncei.noaa.gov/cdo-web/api/v2/data"
USDA_FAS_BASE = "https://api.fas.usda.gov/api"
ALPHA_VANTAGE_URL = "https://www.alphavantage.co/query"
UN_COMTRADE_URL = "https://comtradeapi.un.org/data/v1/get/C/A/HS"
USDA_NASS_URL = "https://quickstats.nass.usda.gov/api/api_GET/"

# Official US EPA / IPCC operational emission factors (gCO2/kWh) for EIA-930 fuel types
EIA_FUEL_EMISSION_FACTORS_GCO2_KWH: dict[str, float] = {
    "COL": 960.0,
    "OIL": 780.0,
    "NG": 410.0,
    "OTH": 350.0,
    "NUC": 0.0,
    "WAT": 0.0,
    "WND": 0.0,
    "SUN": 0.0,
    "GEO": 0.0,
    "BAT": 0.0,
    "PS": 0.0,
}

# Strategic North Sea / Norwegian Sea Energy Chokepoint Geofences (GeoJSON [lon, lat] rings)
BARENTSWATCH_CHOKEPOINT_POLYGONS: dict[str, list[list[float]]] = {
    "Melkoya_Arctic_LNG": [
        [23.30, 70.60], [23.85, 70.60], [23.85, 70.78], [23.30, 70.78], [23.30, 70.60],
    ],
    "Mongstad_Crude_Terminal": [
        [4.85, 60.72], [5.25, 60.72], [5.25, 60.90], [4.85, 60.90], [4.85, 60.72],
    ],
    "Sture_Crude_Terminal": [
        [4.70, 60.52], [5.05, 60.52], [5.05, 60.70], [4.70, 60.70], [4.70, 60.52],
    ],
    "Karsto_NGL_Gas_Hub": [
        [5.30, 59.18], [5.70, 59.18], [5.70, 59.35], [5.30, 59.35], [5.30, 59.18],
    ],
    "Skagerrak_Crude_Strait": [
        [9.00, 57.60], [10.60, 57.60], [10.60, 58.65], [9.00, 58.65], [9.00, 57.60],
    ],
}

# 5 Major US Energy & Ag Trading Hub Weather Stations (NOAA GHCND)
NOAA_HUB_STATIONS: dict[str, str] = {
    "Houston_IAH": "GHCND:USW00012960",
    "Dallas_DFW": "GHCND:USW00003927",
    "Chicago_ORD": "GHCND:USW00094846",
    "NYC_JFK": "GHCND:USW00094789",
    "Atlanta_ATL": "GHCND:USW00013874",
}

ISO_HUB_SPECS: dict[str, dict[str, str]] = {
    "ERCO": {
        "dataset": "ercot_spp_day_ahead_hourly",
        "location": "HB_HOUSTON",
        "price_col": "spp",
        "tz": "America/Chicago",
    },
    "CISO": {
        "dataset": "caiso_lmp_day_ahead_hourly",
        "location": "TH_SP15_GEN-APND",
        "price_col": "lmp",
        "tz": "America/Los_Angeles",
    },
    "PJM": {
        "dataset": "pjm_lmp_day_ahead_hourly",
        "location": "WESTERN HUB",
        "price_col": "lmp",
        "tz": "America/New_York",
    },
}


def load_dotenv_if_present(env_path: Path | str | None = None) -> list[str]:
    """Load key=value pairs from a local .env file without overriding existing os.environ keys."""
    p = Path(env_path) if env_path is not None else Path(__file__).resolve().parents[3] / ".env"
    if not p.exists():
        return []
    loaded: list[str] = []
    for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v
            loaded.append(k)
    return loaded


def check_live_api_readiness() -> dict[str, bool]:
    """Return presence flags for all configured live API keys (never exposes secret values)."""
    keys = (
        "EIA_API_KEY",
        "FRED_API_KEY",
        "GIE_API_KEY",
        "ENTSOE_API_KEY",
        "GRIDSTATUS_API_KEY",
        "ELECTRICITY_MAPS_API_KEY",
        "CDS_API_KEY",
        "NOAA_CDO_TOKEN",
        "USDA_NASS_API_KEY",
        "API_DATA_GOV_KEY",
        "COMTRADE_API_KEY",
        "BARENTSWATCH_CLIENT_ID",
        "BARENTSWATCH_CLIENT_SECRET",
        "ALPHA_VANTAGE_API_KEY",
    )
    return {k: bool(os.getenv(k, "").strip()) for k in keys}


def normalize_gridstatus_lmp_records(
    records: list[dict[str, Any]],
    *,
    iso: str,
    price_col: str,
    local_tz: str,
) -> pd.DataFrame:
    """Normalize raw GridStatus.io hourly/15-min LMP/SPP records into a clean BESS-ready DataFrame."""
    if not records:
        return pd.DataFrame(columns=["timestamp", "obs_date", "hour", "iso", "location", "lmp_usd_mwh"])
    df = pd.DataFrame(records)
    ts_col = "interval_start_utc" if "interval_start_utc" in df.columns else "interval_start"
    p_col = price_col if price_col in df.columns else ("lmp" if "lmp" in df.columns else "spp")
    ts_utc = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    ts_local = ts_utc.dt.tz_convert(local_tz)
    out = pd.DataFrame(
        {
            "timestamp": ts_utc,
            "obs_date": ts_local.dt.tz_localize(None).dt.normalize(),
            "hour": ts_local.dt.hour.astype(int),
            "iso": iso,
            "location": df.get("location", "").astype(str),
            "lmp_usd_mwh": pd.to_numeric(df[p_col], errors="coerce"),
        }
    )
    for opt in ("energy", "congestion", "loss"):
        if opt in df.columns:
            out[opt] = pd.to_numeric(df[opt], errors="coerce")
    return (
        out.dropna(subset=["timestamp", "lmp_usd_mwh"])
        .sort_values("timestamp")
        .drop_duplicates("timestamp")
        .reset_index(drop=True)
    )


def _paginated_gridstatus_query(
    dataset: str,
    *,
    start_time: str,
    end_time: str,
    api_key: str,
    extra_params: dict[str, Any] | None = None,
    page_size: int = 25000,
    max_pages: int = 12,
    timeout: int = 40,
) -> list[dict[str, Any]]:
    """Query GridStatus.io using cursor pagination WITHOUT an artificial total-row limit cap."""
    headers = {"x-api-key": api_key}
    url = f"{GRIDSTATUS_BASE}/{dataset}/query"
    all_rows: list[dict[str, Any]] = []
    cursor: str | None = None
    for _ in range(max_pages):
        params: dict[str, Any] = {
            "start_time": start_time,
            "end_time": end_time,
            "page_size": int(page_size),
            **(extra_params or {}),
        }
        if cursor:
            params["cursor"] = cursor
        resp = requests.get(url, headers=headers, params=params, timeout=timeout)
        if resp.status_code == 429:
            time.sleep(2.5)
            resp = requests.get(url, headers=headers, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("data") or []
        all_rows.extend(batch)
        meta = payload.get("meta") or {}
        cursor = meta.get("cursor")
        has_next = bool(meta.get("hasNextPage"))
        if not has_next or not cursor or not batch:
            break
        time.sleep(1.35)
    return all_rows


def fetch_gridstatus_hub_lmp(
    iso: str,
    *,
    start_time: str = "2026-06-25T00:00:00Z",
    end_time: str = "2026-12-22T00:00:00Z",
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 30,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch real settled Day-Ahead hourly hub LMPs from GridStatus.io (respecting 1 req/s limit)."""
    iso_u = iso.strip().upper()
    if iso_u not in ISO_HUB_SPECS:
        raise ValueError(f"Unsupported ISO '{iso}'. Choose from {sorted(ISO_HUB_SPECS.keys())}.")
    spec = ISO_HUB_SPECS[iso_u]

    cache_file = (
        cache_dir / f"gridstatus_{iso_u.lower()}_{start_time[:10]}_{end_time[:10]}.parquet"
        if cache_dir is not None
        else None
    )
    if cache_file is not None and cache_file.exists():
        hourly = pd.read_parquet(cache_file)
    else:
        key = (api_key or os.getenv("GRIDSTATUS_API_KEY", "")).strip()
        if not key:
            raise RuntimeError("GRIDSTATUS_API_KEY not set.")
        rows = _paginated_gridstatus_query(
            spec["dataset"],
            start_time=start_time,
            end_time=end_time,
            api_key=key,
            extra_params={"filter_column": "location", "filter_value": spec["location"]},
            timeout=timeout,
        )
        hourly = normalize_gridstatus_lmp_records(
            rows,
            iso=iso_u,
            price_col=spec["price_col"],
            local_tz=spec["tz"],
        )
        if cache_file is not None and not hourly.empty:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            hourly.to_parquet(cache_file, index=False)

    n_days = max(len(hourly) / 24.0, 1.0)
    meta = {
        "iso": iso_u,
        "hub": spec["location"],
        "dataset": spec["dataset"],
        "price_source": "gridstatus_settled_da_lmp",
        "attribution": "GridStatus.io / Official ISO Day-Ahead Market Settlement",
        "n_hours": int(len(hourly)),
        "n_days": round(n_days, 1),
        "start_utc": str(hourly["timestamp"].iloc[0]) if not hourly.empty else start_time,
        "end_utc": str(hourly["timestamp"].iloc[-1]) if not hourly.empty else end_time,
        "mean_lmp": round(float(hourly["lmp_usd_mwh"].mean()), 2) if not hourly.empty else 0.0,
        "p05_lmp": round(float(hourly["lmp_usd_mwh"].quantile(0.05)), 2) if not hourly.empty else 0.0,
        "p95_lmp": round(float(hourly["lmp_usd_mwh"].quantile(0.95)), 2) if not hourly.empty else 0.0,
        "max_lmp": round(float(hourly["lmp_usd_mwh"].max()), 2) if not hourly.empty else 0.0,
        "min_lmp": round(float(hourly["lmp_usd_mwh"].min()), 2) if not hourly.empty else 0.0,
        "neg_price_hours": int((hourly["lmp_usd_mwh"] < 0.0).sum()) if not hourly.empty else 0,
    }
    return hourly, meta


def fetch_gridstatus_ercot_rt_and_as(
    *,
    start_time: str = "2026-06-25T00:00:00Z",
    end_time: str = "2026-12-22T00:00:00Z",
    location: str = "HB_HOUSTON",
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch real settled ERCOT 15-min Real-Time SPP and hourly DAM Ancillary Services prices."""
    rt_cache = cache_dir / f"gridstatus_erco_rt15_{start_time[:10]}_{end_time[:10]}.parquet" if cache_dir else None
    as_cache = cache_dir / f"gridstatus_erco_as_{start_time[:10]}_{end_time[:10]}.parquet" if cache_dir else None

    key = (api_key or os.getenv("GRIDSTATUS_API_KEY", "")).strip()

    if rt_cache is not None and rt_cache.exists():
        rt_df = pd.read_parquet(rt_cache)
    else:
        if not key:
            raise RuntimeError("GRIDSTATUS_API_KEY not set.")
        rt_rows = _paginated_gridstatus_query(
            "ercot_spp_real_time_15_min",
            start_time=start_time,
            end_time=end_time,
            api_key=key,
            extra_params={"filter_column": "location", "filter_value": location},
            max_pages=8,
            timeout=timeout,
        )
        rt_df = normalize_gridstatus_lmp_records(rt_rows, iso="ERCO", price_col="spp", local_tz="America/Chicago")
        if rt_cache is not None and not rt_df.empty:
            rt_cache.parent.mkdir(parents=True, exist_ok=True)
            rt_df.to_parquet(rt_cache, index=False)
        time.sleep(1.3)

    if as_cache is not None and as_cache.exists():
        as_df = pd.read_parquet(as_cache)
    else:
        if not key:
            raise RuntimeError("GRIDSTATUS_API_KEY not set.")
        as_rows = _paginated_gridstatus_query(
            "ercot_as_prices",
            start_time=start_time,
            end_time=end_time,
            api_key=key,
            max_pages=4,
            timeout=timeout,
        )
        raw_as = pd.DataFrame(as_rows)
        if raw_as.empty:
            as_df = pd.DataFrame(
                columns=[
                    "timestamp",
                    "regulation_up",
                    "regulation_down",
                    "responsive_reserves",
                    "ercot_contingency_reserve_service",
                    "non_spinning_reserves",
                ]
            )
        else:
            ts_col = "interval_start_utc" if "interval_start_utc" in raw_as.columns else "interval_start"
            as_df = pd.DataFrame({"timestamp": pd.to_datetime(raw_as[ts_col], utc=True, errors="coerce")})
            for col in (
                "regulation_up",
                "regulation_down",
                "responsive_reserves",
                "ercot_contingency_reserve_service",
                "non_spinning_reserves",
            ):
                as_df[col] = pd.to_numeric(raw_as.get(col, 0.0), errors="coerce").fillna(0.0)
            as_df = as_df.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        if as_cache is not None and not as_df.empty:
            as_cache.parent.mkdir(parents=True, exist_ok=True)
            as_df.to_parquet(as_cache, index=False)

    return rt_df, as_df


def fetch_gie_alsi_lng(
    *,
    country: str = "EU",
    start_date: str = "2016-01-01",
    end_date: str | None = None,
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 35,
) -> pd.DataFrame:
    """Fetch daily European LNG terminal inventory & send-out from GIE ALSI (paginated, cite GIE)."""
    end_s = end_date or date.today().isoformat()
    cache_file = cache_dir / f"gie_alsi_{country.lower()}_{start_date}_{end_s[:7]}.parquet" if cache_dir else None
    if cache_file is not None and cache_file.exists():
        return pd.read_parquet(cache_file)

    key = (api_key or os.getenv("GIE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("GIE_API_KEY not set.")
    params: dict[str, Any] = {"from": start_date, "to": end_s, "size": 300}
    if country.upper() == "EU":
        params["type"] = "eu"
    else:
        params["country"] = country.upper()

    rows: list[dict[str, Any]] = []
    for page in range(1, 20):
        params["page"] = page
        resp = requests.get(GIE_ALSI_ENDPOINT, headers={"x-key": key}, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("data") or []
        if not batch:
            break
        for item in batch:
            inv = item.get("inventory") or {}
            dtmi = item.get("dtmi") or {}
            rows.append(
                {
                    "gas_day": item.get("gasDayStart"),
                    "country": country.upper(),
                    "lng_inventory_k_m3": pd.to_numeric(inv.get("lng"), errors="coerce"),
                    "lng_inventory_gwh": pd.to_numeric(inv.get("gwh"), errors="coerce"),
                    "send_out_gwh_d": pd.to_numeric(item.get("sendOut"), errors="coerce"),
                    "dtmi_k_m3": pd.to_numeric(dtmi.get("lng"), errors="coerce"),
                    "dtrs_gwh_d": pd.to_numeric(item.get("dtrs"), errors="coerce"),
                }
            )
        if page >= int(payload.get("last_page", page)):
            break
        time.sleep(0.35)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["gas_day"] = pd.to_datetime(df["gas_day"], errors="coerce")
    df = df.dropna(subset=["gas_day"]).sort_values("gas_day").drop_duplicates("gas_day").reset_index(drop=True)
    if cache_file is not None and not df.empty:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_file, index=False)
    return df


def fetch_gie_agsi_cached(
    *,
    country: str = "EU",
    start_date: str = "2016-01-01",
    end_date: str | None = None,
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 35,
) -> pd.DataFrame:
    """Fetch full daily EU-27 gas storage history from GIE AGSI+ with local parquet caching (cite GIE)."""
    end_s = end_date or date.today().isoformat()
    cache_file = cache_dir / f"gie_agsi_{country.lower()}_{start_date}_{end_s[:7]}.parquet" if cache_dir else None
    if cache_file is not None and cache_file.exists():
        return pd.read_parquet(cache_file)

    key = (api_key or os.getenv("GIE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("GIE_API_KEY not set.")
    params: dict[str, Any] = {"from": start_date, "to": end_s, "size": 300}
    if country.upper() == "EU":
        params["type"] = "eu"
    else:
        params["country"] = country.upper()

    rows: list[dict[str, Any]] = []
    for page in range(1, 20):
        params["page"] = page
        resp = requests.get(GIE_AGSI_ENDPOINT, headers={"x-key": key}, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("data") or []
        if not batch:
            break
        for item in batch:
            rows.append(
                {
                    "gas_day": item.get("gasDayStart"),
                    "country": country.upper(),
                    "gas_in_storage_twh": pd.to_numeric(item.get("gasInStorage"), errors="coerce"),
                    "full_pct": pd.to_numeric(item.get("full"), errors="coerce"),
                    "injection_gwh_d": pd.to_numeric(item.get("injection"), errors="coerce"),
                    "withdrawal_gwh_d": pd.to_numeric(item.get("withdrawal"), errors="coerce"),
                    "working_gas_vol_twh": pd.to_numeric(item.get("workingGasVolume"), errors="coerce"),
                }
            )
        if page >= int(payload.get("last_page", page)):
            break
        time.sleep(0.35)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["gas_day"] = pd.to_datetime(df["gas_day"], errors="coerce")
    df["net_flow_gwh_d"] = df["injection_gwh_d"].fillna(0.0) - df["withdrawal_gwh_d"].fillna(0.0)
    df = df.dropna(subset=["gas_day"]).sort_values("gas_day").drop_duplicates("gas_day").reset_index(drop=True)
    if cache_file is not None and not df.empty:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_file, index=False)
    return df


def fetch_gie_iip_outages(
    *,
    status: str = "active",
    size: int = 50,
    api_key: str | None = None,
    timeout: int = 25,
) -> dict[str, Any]:
    """Fetch European REMIT gas/storage/LNG Urgent Market Messages from GIE IIP (cite GIE)."""
    key = (api_key or os.getenv("GIE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("GIE_API_KEY not set.")
    params: dict[str, Any] = {"size": min(int(size), 300)}
    if status and status.lower() != "all":
        params["status"] = status
    resp = requests.get(
        GIE_IIP_ENDPOINT,
        headers={"x-key": key},
        params=params,
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json().get("data") or []
    unplanned = sum(
        1 for d in data if str((d.get("message") or {}).get("unavailabilityType") or "").lower() == "unplanned"
    )
    return {
        "status_filter": status,
        "active_umm_count": len(data),
        "unplanned_count": unplanned,
        "planned_or_other_count": len(data) - unplanned,
        "attribution": "Gas Infrastructure Europe (GIE IIP REMIT Transparency)",
    }


def fetch_barentswatch_ais_vessels(
    *,
    client_id: str | None = None,
    client_secret: str | None = None,
    timeout: int = 25,
) -> list[dict[str, Any]]:
    """Fetch live North Sea / Norwegian Coastal Administration AIS vessel records via OAuth2."""
    cid = (client_id or os.getenv("BARENTSWATCH_CLIENT_ID", "")).strip()
    csec = (client_secret or os.getenv("BARENTSWATCH_CLIENT_SECRET", "")).strip()
    if not cid or not csec:
        raise RuntimeError("BARENTSWATCH_CLIENT_ID / BARENTSWATCH_CLIENT_SECRET not set.")
    tok_resp = requests.post(
        BARENTSWATCH_TOKEN_URL,
        data={
            "client_id": cid,
            "client_secret": csec,
            "scope": "ais",
            "grant_type": "client_credentials",
        },
        timeout=timeout,
    )
    tok_resp.raise_for_status()
    access_tok = tok_resp.json()["access_token"]
    ais_resp = requests.get(
        BARENTSWATCH_AIS_URL,
        headers={"Authorization": f"Bearer {access_tok}"},
        timeout=timeout,
    )
    ais_resp.raise_for_status()
    data = ais_resp.json()
    return data if isinstance(data, list) else []


def fetch_barentswatch_ais_tankers(
    *,
    client_id: str | None = None,
    client_secret: str | None = None,
    timeout: int = 25,
) -> dict[str, Any]:
    """Summarize live North Sea AIS filtered strictly by IMO shipType (80-89 Tankers, 70-79 Cargo/Bulk)."""
    vessels = fetch_barentswatch_ais_vessels(client_id=client_id, client_secret=client_secret, timeout=timeout)
    tankers = [v for v in vessels if 80 <= int(v.get("shipType") or 0) <= 89]
    cargo = [v for v in vessels if 70 <= int(v.get("shipType") or 0) <= 79]
    t_underway = sum(1 for v in tankers if float(v.get("speedOverGround") or 0.0) >= 2.0)
    c_underway = sum(1 for v in cargo if float(v.get("speedOverGround") or 0.0) >= 2.0)
    return {
        "total_ais_vessels_observed": len(vessels),
        "active_tankers_total": len(tankers),
        "tankers_underway_gt_2kt": t_underway,
        "tankers_anchored_or_moored": len(tankers) - t_underway,
        "active_cargo_bulk_total": len(cargo),
        "cargo_underway_gt_2kt": c_underway,
        "attribution": "BarentsWatch / Norwegian Coastal Administration Live AIS",
    }


def fetch_usda_nass_national_yields(
    commodity: str = "CORN",
    *,
    start_year: int = 2000,
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 25,
) -> pd.DataFrame:
    """Fetch official USDA NASS annual US national yield (bu/acre) for CORN or SOYBEANS."""
    cmd = commodity.strip().upper()
    cache_file = cache_dir / f"usda_nass_{cmd.lower()}_yield_{start_year}.parquet" if cache_dir else None
    if cache_file is not None and cache_file.exists():
        return pd.read_parquet(cache_file)

    key = (api_key or os.getenv("USDA_NASS_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("USDA_NASS_API_KEY not set.")
    resp = requests.get(
        USDA_NASS_URL,
        params={
            "key": key,
            "source_desc": "SURVEY",
            "commodity_desc": cmd,
            "statisticcat_desc": "YIELD",
            "agg_level_desc": "NATIONAL",
            "freq_desc": "ANNUAL",
            "reference_period_desc": "YEAR",
            "year__GE": str(start_year),
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    rows: list[dict[str, Any]] = []
    for item in resp.json().get("data") or []:
        if "BU / ACRE" not in str(item.get("unit_desc", "")).upper():
            continue
        if item.get("prodn_practice_desc") != "ALL PRODUCTION PRACTICES":
            continue
        val = pd.to_numeric(str(item.get("Value", "")).replace(",", ""), errors="coerce")
        yr = pd.to_numeric(item.get("year"), errors="coerce")
        if pd.notna(val) and pd.notna(yr):
            rows.append({"year": int(yr), "commodity": cmd, "yield_bu_acre": float(val)})
    df = pd.DataFrame(rows).sort_values("year").drop_duplicates("year", keep="last").reset_index(drop=True)
    if cache_file is not None and not df.empty:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_file, index=False)
    return df


def fetch_electricity_maps_carbon(
    *,
    zone: str = "DE",
    api_key: str | None = None,
    timeout: int = 20,
) -> dict[str, Any]:
    """Fetch live grid carbon intensity (ACADEMIC LICENSE ONLY - no commercial use or redistribution)."""
    key = (api_key or os.getenv("ELECTRICITY_MAPS_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("ELECTRICITY_MAPS_API_KEY not set.")
    resp = requests.get(
        ELECTRICITY_MAPS_URL,
        headers={"auth-token": key},
        params={"zone": zone},
        timeout=timeout,
    )
    resp.raise_for_status()
    j = resp.json()
    return {
        "zone": j.get("zone", zone),
        "carbon_intensity_gco2_kwh": j.get("carbonIntensity"),
        "datetime_utc": j.get("datetime"),
        "license": "academic_research_only_no_redistribution",
        "attribution": "Electricity Maps (Academic License)",
    }


def fetch_un_comtrade_hs(
    *,
    reporter_code: str = "842",
    period: str = "2024",
    cmd_code: str = "2709",
    flow_code: str = "X",
    api_key: str | None = None,
    timeout: int = 25,
) -> dict[str, Any]:
    """Fetch official bilateral physical commodity trade value/weight from UN Comtrade v1."""
    key = (api_key or os.getenv("COMTRADE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("COMTRADE_API_KEY not set.")
    resp = requests.get(
        UN_COMTRADE_URL,
        headers={"Ocp-Apim-Subscription-Key": key},
        params={
            "reporterCode": reporter_code,
            "period": period,
            "cmdCode": cmd_code,
            "flowCode": flow_code,
            "partnerCode": "0",
            "maxRecords": 5,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    rows = resp.json().get("data") or []
    top = rows[0] if rows else {}
    return {
        "reporter_code": reporter_code,
        "period": period,
        "hs_code": cmd_code,
        "flow_code": flow_code,
        "primary_value_usd": float(top.get("primaryValue") or 0.0),
        "net_weight_kg": float(top.get("netWgt") or 0.0),
        "attribution": "UN Comtrade Database",
    }


# ---------------------------------------------------------------------------
# Gen 4.3 Deep Primary Connectors (3-ISO RT+AS, Wind/Solar Forecast, GIE
# Country & Facility Split, BarentsWatch Historic Chokepoints, USDA FAS
# ESR/PSD, USDA NASS Condition/Stocks, CBOT Board Crush, EIA Ethanol/Grid
# Carbon, UK NESO, Fraunhofer Energy-Charts, NOAA CDO, FRED Macro, Alpha
# Vantage, Electricity Maps Academic 24h Panel, UN Comtrade Bilateral Matrix)
# ---------------------------------------------------------------------------


def fetch_gridstatus_caiso_rt_and_as(
    *,
    start_time: str = "2026-06-25T00:00:00Z",
    end_time: str = "2026-12-22T00:00:00Z",
    location: str = "TH_SP15_GEN-APND",
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 40,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch settled CAISO 15-min Real-Time LMP (SP15) and hourly DAM Ancillary Services."""
    rt_cache = cache_dir / f"gridstatus_ciso_rt15_{start_time[:10]}_{end_time[:10]}.parquet" if cache_dir else None
    as_cache = cache_dir / f"gridstatus_ciso_as_{start_time[:10]}_{end_time[:10]}.parquet" if cache_dir else None
    key = (api_key or os.getenv("GRIDSTATUS_API_KEY", "")).strip()

    if rt_cache is not None and rt_cache.exists():
        rt_df = pd.read_parquet(rt_cache)
    else:
        if not key:
            raise RuntimeError("GRIDSTATUS_API_KEY not set.")
        rt_rows = _paginated_gridstatus_query(
            "caiso_lmp_real_time_15_min",
            start_time=start_time,
            end_time=end_time,
            api_key=key,
            extra_params={"filter_column": "location", "filter_value": location},
            timeout=timeout,
        )
        rt_df = normalize_gridstatus_lmp_records(rt_rows, iso="CISO", price_col="lmp", local_tz="America/Los_Angeles")
        if rt_cache is not None and not rt_df.empty:
            rt_cache.parent.mkdir(parents=True, exist_ok=True)
            rt_df.to_parquet(rt_cache, index=False)
        time.sleep(1.35)

    if as_cache is not None and as_cache.exists():
        as_df = pd.read_parquet(as_cache)
    else:
        if not key:
            raise RuntimeError("GRIDSTATUS_API_KEY not set.")
        as_rows = _paginated_gridstatus_query(
            "caiso_as_prices",
            start_time=start_time,
            end_time=end_time,
            api_key=key,
            extra_params={"filter_column": "region", "filter_value": "AS_CAISO"},
            timeout=timeout,
        )
        raw_as = pd.DataFrame(as_rows)
        if raw_as.empty:
            as_df = pd.DataFrame(
                columns=["timestamp", "regulation_up", "regulation_down", "spinning_reserves", "non_spinning_reserves"]
            )
        else:
            if "market" in raw_as.columns and (raw_as["market"] == "DAM").any():
                raw_as = raw_as[raw_as["market"] == "DAM"].copy()
            ts_col = "interval_start_utc" if "interval_start_utc" in raw_as.columns else "interval_start"
            as_df = pd.DataFrame({"timestamp": pd.to_datetime(raw_as[ts_col], utc=True, errors="coerce")})
            for col in ("regulation_up", "regulation_down", "spinning_reserves", "non_spinning_reserves"):
                as_df[col] = pd.to_numeric(raw_as.get(col, 0.0), errors="coerce").fillna(0.0)
            as_df = as_df.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        if as_cache is not None and not as_df.empty:
            as_cache.parent.mkdir(parents=True, exist_ok=True)
            as_df.to_parquet(as_cache, index=False)
    return rt_df, as_df


def fetch_gridstatus_pjm_rt_and_as(
    *,
    start_time: str = "2026-06-25T00:00:00Z",
    end_time: str = "2026-12-22T00:00:00Z",
    location: str = "WESTERN HUB",
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 40,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch settled PJM hourly Real-Time LMP (Western Hub) and DAM Ancillary Services."""
    rt_cache = cache_dir / f"gridstatus_pjm_rth_{start_time[:10]}_{end_time[:10]}.parquet" if cache_dir else None
    as_cache = cache_dir / f"gridstatus_pjm_as_{start_time[:10]}_{end_time[:10]}.parquet" if cache_dir else None
    key = (api_key or os.getenv("GRIDSTATUS_API_KEY", "")).strip()

    if rt_cache is not None and rt_cache.exists():
        rt_df = pd.read_parquet(rt_cache)
    else:
        if not key:
            raise RuntimeError("GRIDSTATUS_API_KEY not set.")
        rt_rows = _paginated_gridstatus_query(
            "pjm_lmp_real_time_hourly",
            start_time=start_time,
            end_time=end_time,
            api_key=key,
            extra_params={"filter_column": "location", "filter_value": location},
            timeout=timeout,
        )
        rt_df = normalize_gridstatus_lmp_records(rt_rows, iso="PJM", price_col="lmp", local_tz="America/New_York")
        if rt_cache is not None and not rt_df.empty:
            rt_cache.parent.mkdir(parents=True, exist_ok=True)
            rt_df.to_parquet(rt_cache, index=False)
        time.sleep(1.35)

    if as_cache is not None and as_cache.exists():
        as_df = pd.read_parquet(as_cache)
    else:
        if not key:
            raise RuntimeError("GRIDSTATUS_API_KEY not set.")
        as_rows = _paginated_gridstatus_query(
            "pjm_as_market_results_dam",
            start_time=start_time,
            end_time=end_time,
            api_key=key,
            timeout=timeout,
        )
        raw_as = pd.DataFrame(as_rows)
        if raw_as.empty:
            as_df = pd.DataFrame(columns=["timestamp", "regulation", "synchronized_reserve", "primary_reserve"])
        else:
            ts_col = "interval_start_utc" if "interval_start_utc" in raw_as.columns else "interval_start"
            raw_as["timestamp"] = pd.to_datetime(raw_as[ts_col], utc=True, errors="coerce")
            # Filter to RTO-wide clearing prices if locale column exists
            if "locale" in raw_as.columns and raw_as["locale"].astype(str).str.contains("RTO", case=False).any():
                raw_as = raw_as[raw_as["locale"].astype(str).str.contains("RTO", case=False)].copy()
            val_col = "market_clearing_price" if "market_clearing_price" in raw_as.columns else "price"
            raw_as["val"] = pd.to_numeric(raw_as.get(val_col, 0.0), errors="coerce").fillna(0.0)
            svc_col = "service_type" if "service_type" in raw_as.columns else "ancillary_service"
            raw_as["svc"] = raw_as.get(svc_col, "unknown").astype(str).str.strip().str.lower()
            piv = raw_as.pivot_table(index="timestamp", columns="svc", values="val", aggfunc="mean").reset_index()

            def _pick(substr: str) -> pd.Series:
                matches = [c for c in piv.columns if c != "timestamp" and substr in str(c)]
                if not matches:
                    return pd.Series(0.0, index=piv.index)
                return piv[matches[0]].fillna(0.0)

            as_df = pd.DataFrame(
                {
                    "timestamp": piv["timestamp"],
                    "regulation": _pick("reg"),
                    "synchronized_reserve": _pick("synch"),
                    "primary_reserve": _pick("prim"),
                }
            ).dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        if as_cache is not None and not as_df.empty:
            as_cache.parent.mkdir(parents=True, exist_ok=True)
            as_df.to_parquet(as_cache, index=False)
    return rt_df, as_df


def fetch_gridstatus_ercot_wind_solar_forecast(
    *,
    start_time: str = "2026-06-25T00:00:00Z",
    end_time: str = "2026-12-22T00:00:00Z",
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 40,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch ERCOT hourly actual vs STWPF/STPPF wind and solar forecasts (latest publish)."""
    w_cache = cache_dir / f"gridstatus_erco_wind_fcst_{start_time[:10]}_{end_time[:10]}.parquet" if cache_dir else None
    s_cache = cache_dir / f"gridstatus_erco_solar_fcst_{start_time[:10]}_{end_time[:10]}.parquet" if cache_dir else None
    key = (api_key or os.getenv("GRIDSTATUS_API_KEY", "")).strip()

    if w_cache is not None and w_cache.exists():
        w_df = pd.read_parquet(w_cache)
    else:
        if not key:
            raise RuntimeError("GRIDSTATUS_API_KEY not set.")
        rows = _paginated_gridstatus_query(
            "ercot_wind_actual_and_forecast_hourly",
            start_time=start_time,
            end_time=end_time,
            api_key=key,
            extra_params={"publish_time": "latest"},
            timeout=timeout,
        )
        raw = pd.DataFrame(rows)
        if raw.empty:
            w_df = pd.DataFrame(columns=["timestamp", "wind_actual_mw", "wind_forecast_mw", "wind_hsl_mw"])
        else:
            ts_col = "interval_start_utc" if "interval_start_utc" in raw.columns else "interval_start"
            w_df = pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(raw[ts_col], utc=True, errors="coerce"),
                    "wind_actual_mw": pd.to_numeric(raw.get("gen_system_wide"), errors="coerce"),
                    "wind_forecast_mw": pd.to_numeric(raw.get("stwpf_system_wide"), errors="coerce"),
                    "wind_hsl_mw": pd.to_numeric(raw.get("cop_hsl_system_wide"), errors="coerce"),
                }
            ).dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        if w_cache is not None and not w_df.empty:
            w_cache.parent.mkdir(parents=True, exist_ok=True)
            w_df.to_parquet(w_cache, index=False)
        time.sleep(1.35)

    if s_cache is not None and s_cache.exists():
        s_df = pd.read_parquet(s_cache)
    else:
        if not key:
            raise RuntimeError("GRIDSTATUS_API_KEY not set.")
        rows = _paginated_gridstatus_query(
            "ercot_solar_actual_and_forecast_hourly",
            start_time=start_time,
            end_time=end_time,
            api_key=key,
            extra_params={"publish_time": "latest"},
            timeout=timeout,
        )
        raw = pd.DataFrame(rows)
        if raw.empty:
            s_df = pd.DataFrame(columns=["timestamp", "solar_actual_mw", "solar_forecast_mw", "solar_hsl_mw"])
        else:
            ts_col = "interval_start_utc" if "interval_start_utc" in raw.columns else "interval_start"
            s_df = pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(raw[ts_col], utc=True, errors="coerce"),
                    "solar_actual_mw": pd.to_numeric(raw.get("gen_system_wide"), errors="coerce"),
                    "solar_forecast_mw": pd.to_numeric(raw.get("stppf_system_wide"), errors="coerce"),
                    "solar_hsl_mw": pd.to_numeric(raw.get("cop_hsl_system_wide"), errors="coerce"),
                }
            ).dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        if s_cache is not None and not s_df.empty:
            s_cache.parent.mkdir(parents=True, exist_ok=True)
            s_df.to_parquet(s_cache, index=False)
    return w_df, s_df


def fetch_gie_country_storage_panel(
    *,
    countries: tuple[str, ...] = ("DE", "NL", "FR", "IT"),
    start_date: str = "2020-01-01",
    end_date: str | None = None,
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 35,
) -> dict[str, pd.DataFrame]:
    """Fetch country-level daily underground gas storage histories from GIE AGSI+ (cite GIE)."""
    out: dict[str, pd.DataFrame] = {}
    for cc in countries:
        out[cc.upper()] = fetch_gie_agsi_cached(
            country=cc.upper(),
            start_date=start_date,
            end_date=end_date,
            api_key=api_key,
            cache_dir=cache_dir,
            timeout=timeout,
        )
        time.sleep(0.35)
    return out


def fetch_gie_facility_type_snapshot(
    *,
    target_date: str | None = None,
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Walk GIE AGSI+ EU tree to quantify Salt Cavern (ASF/SRC) vs Depleted/Aquifer (DSR/ASR) split."""
    d_str = target_date or (date.today() - timedelta(days=2)).isoformat()
    cache_file = cache_dir / f"gie_facility_split_{d_str}.json" if cache_dir else None
    if cache_file is not None and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    key = (api_key or os.getenv("GIE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("GIE_API_KEY not set.")
    resp = requests.get(GIE_AGSI_ENDPOINT, headers={"x-key": key}, params={"date": d_str}, timeout=timeout)
    resp.raise_for_status()
    data = resp.json().get("data") or []
    eu_node = next((x for x in data if str(x.get("code", "")).upper() == "EU"), data[0] if data else {})

    def _f(v: Any) -> float:
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0

    buckets: dict[str, dict[str, Any]] = {}
    country_buckets: dict[str, dict[str, dict[str, float]]] = {}
    n_active_facilities = 0
    for c_node in eu_node.get("children") or []:
        cc = str(c_node.get("code") or c_node.get("name") or "UNK").upper()
        for sso in c_node.get("children") or []:
            for fac in sso.get("children") or []:
                wgv = _f(fac.get("workingGasVolume"))
                gis = _f(fac.get("gasInStorage"))
                wcap = _f(fac.get("withdrawalCapacity"))
                icap = _f(fac.get("injectionCapacity"))
                if wgv <= 0.0:
                    continue
                n_active_facilities += 1
                raw_type = str(fac.get("type") or "OTHER").upper().strip()
                if raw_type in {"ASF", "SRC", "CAVERN", "SALT"}:
                    grp = "Salt_Cavern_FastCycle"
                elif raw_type in {"DSR", "ASR", "DEPLETED", "AQUIFER"}:
                    grp = "Depleted_Aquifer_Seasonal"
                else:
                    grp = f"Other_{raw_type}"
                b = buckets.setdefault(
                    grp,
                    {"facilities": 0, "working_gas_twh": 0.0, "gas_in_storage_twh": 0.0, "withdrawal_gwh_d": 0.0, "injection_gwh_d": 0.0, "raw_codes": set()},
                )
                b["facilities"] += 1
                b["working_gas_twh"] += wgv
                b["gas_in_storage_twh"] += gis
                b["withdrawal_gwh_d"] += wcap
                b["injection_gwh_d"] += icap
                b["raw_codes"].add(raw_type)

                cb = country_buckets.setdefault(cc, {}).setdefault(grp, {"working_gas_twh": 0.0, "gas_in_storage_twh": 0.0, "withdrawal_gwh_d": 0.0})
                cb["working_gas_twh"] += wgv
                cb["gas_in_storage_twh"] += gis
                cb["withdrawal_gwh_d"] += wcap

    summary_groups: dict[str, Any] = {}
    for grp, b in buckets.items():
        wgv = b["working_gas_twh"]
        gis = b["gas_in_storage_twh"]
        wcap = b["withdrawal_gwh_d"]
        summary_groups[grp] = {
            "facilities": int(b["facilities"]),
            "raw_codes": sorted(b["raw_codes"]),
            "working_gas_twh": round(wgv, 2),
            "gas_in_storage_twh": round(gis, 2),
            "full_pct": round(100.0 * gis / max(wgv, 1e-6), 2),
            "withdrawal_capacity_gwh_d": round(wcap, 1),
            "injection_capacity_gwh_d": round(b["injection_gwh_d"], 1),
            "days_to_empty_at_peak": round((wgv * 1000.0) / max(wcap, 1e-6), 1),
        }

    focus_countries = {
        cc: {
            grp: {
                "working_gas_twh": round(vals["working_gas_twh"], 2),
                "full_pct": round(100.0 * vals["gas_in_storage_twh"] / max(vals["working_gas_twh"], 1e-6), 2),
                "withdrawal_gwh_d": round(vals["withdrawal_gwh_d"], 1),
            }
            for grp, vals in grps.items()
        }
        for cc, grps in country_buckets.items()
        if cc in {"DE", "NL", "FR", "IT"}
    }
    res = {
        "gas_day": str(eu_node.get("gasDayStart") or d_str),
        "n_active_facilities": n_active_facilities,
        "facility_groups": summary_groups,
        "key_country_splits": focus_countries,
        "attribution": "Gas Infrastructure Europe (GIE AGSI+ Facility-Level Transparency)",
    }
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def fetch_barentswatch_historic_chokepoints(
    *,
    days: int = 7,
    client_id: str | None = None,
    client_secret: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Query BarentsWatch Historic AIS (NLOD, commercial-safe) across 5 North Sea energy chokepoints."""
    today_s = date.today().isoformat()
    cache_file = cache_dir / f"barentswatch_chokepoints_{days}d_{today_s}.json" if cache_dir else None
    if cache_file is not None and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    cid = (client_id or os.getenv("BARENTSWATCH_CLIENT_ID", "")).strip()
    csec = (client_secret or os.getenv("BARENTSWATCH_CLIENT_SECRET", "")).strip()
    if not cid or not csec:
        raise RuntimeError("BARENTSWATCH_CLIENT_ID / BARENTSWATCH_CLIENT_SECRET not set.")
    tok_resp = requests.post(
        BARENTSWATCH_TOKEN_URL,
        data={"client_id": cid, "client_secret": csec, "scope": "ais", "grant_type": "client_credentials"},
        timeout=timeout,
    )
    tok_resp.raise_for_status()
    tok = tok_resp.json()["access_token"]

    end_dt = datetime.now(UTC)
    start_dt = end_dt - timedelta(days=int(days))
    chokepoints: dict[str, Any] = {}
    for name, coords in BARENTSWATCH_CHOKEPOINT_POLYGONS.items():
        body = {
            "msgtimeFrom": start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "msgtimeTo": end_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "polygon": {"type": "Polygon", "coordinates": [coords]},
        }
        r = requests.post(
            BARENTSWATCH_HISTORIC_AREA_URL,
            headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            json=body,
            timeout=timeout,
        )
        r.raise_for_status()
        mmsis = r.json()
        chokepoints[name] = {
            "unique_vessels_window": len(mmsis) if isinstance(mmsis, list) else 0,
            "daily_transit_rate": round((len(mmsis) if isinstance(mmsis, list) else 0) / max(days, 1), 1),
        }
        time.sleep(0.25)

    res = {
        "window_days": int(days),
        "start_utc": start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end_utc": end_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "chokepoints": chokepoints,
        "license": "NLOD (Norwegian Licence for Open Government Data, commercial-safe)",
        "attribution": "BarentsWatch / Norwegian Coastal Administration Historic AIS",
    }
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def fetch_cbot_soybean_crush_futures(
    *,
    range_str: str = "5y",
    cache_dir: Path | None = None,
    timeout: int = 25,
) -> pd.DataFrame:
    """Fetch daily CBOT Soybeans (ZS=F), Meal (ZM=F), Oil (ZL=F) and compute exact Board Crush."""
    today_m = date.today().isoformat()[:7]
    cache_file = cache_dir / f"cbot_board_crush_{range_str}_{today_m}.parquet" if cache_dir else None
    if cache_file is not None and cache_file.exists():
        return pd.read_parquet(cache_file)

    series_map: dict[str, pd.Series] = {}
    for sym, col in (("ZS=F", "zs_cents_bu"), ("ZM=F", "zm_usd_ston"), ("ZL=F", "zl_cents_lb")):
        r = requests.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
            params={"range": range_str, "interval": "1d"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=timeout,
        )
        r.raise_for_status()
        res = ((r.json().get("chart") or {}).get("result") or [{}])[0]
        ts = res.get("timestamp") or []
        cl = ((res.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
        idx = pd.to_datetime(ts, unit="s", utc=True).tz_localize(None).normalize()
        s = pd.Series(pd.to_numeric(cl, errors="coerce"), index=idx, name=col).dropna()
        series_map[col] = s.groupby(level=0).last()
        time.sleep(0.25)

    df = pd.concat(series_map.values(), axis=1, join="inner").sort_index().reset_index().rename(columns={"index": "trade_date"})
    # Exact CBOT Board Crush: 1 bu (60 lb) soybeans -> 44 lb meal (0.022 short ton) + 11 lb oil
    df["soy_usd_bu"] = df["zs_cents_bu"] / 100.0
    df["meal_val_usd_bu"] = 0.022 * df["zm_usd_ston"]
    df["oil_val_usd_bu"] = 0.11 * df["zl_cents_lb"]
    df["board_crush_usd_bu"] = df["meal_val_usd_bu"] + df["oil_val_usd_bu"] - df["soy_usd_bu"]
    df["board_crush_usd_mt"] = df["board_crush_usd_bu"] * 36.7437
    df["oil_share_pct"] = 100.0 * df["oil_val_usd_bu"] / (df["meal_val_usd_bu"] + df["oil_val_usd_bu"]).replace(0, np.nan)
    if cache_file is not None and not df.empty:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_file, index=False)
    return df


def fetch_usda_fas_esr_export_pace(
    *,
    commodity_code: int = 801,
    market_year: int = 2026,
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Fetch official USDA FAS Weekly Export Sales (ESR) pace & China buyer concentration."""
    cache_file = cache_dir / f"usda_fas_esr_{commodity_code}_my{market_year}.json" if cache_dir else None
    if cache_file is not None and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    key = (api_key or os.getenv("API_DATA_GOV_KEY", "")).strip()
    if not key:
        raise RuntimeError("API_DATA_GOV_KEY not set.")
    hdr = {"X-Api-Key": key}
    r_c = requests.get(f"{USDA_FAS_BASE}/esr/countries", headers=hdr, timeout=timeout)
    r_c.raise_for_status()
    cmap = {int(x["countryCode"]): str(x.get("countryName", "")).strip() for x in (r_c.json() or []) if "countryCode" in x}

    r = requests.get(
        f"{USDA_FAS_BASE}/esr/exports/commodityCode/{int(commodity_code)}/allCountries/marketYear/{int(market_year)}",
        headers=hdr,
        timeout=timeout,
    )
    r.raise_for_status()
    raw = pd.DataFrame(r.json() or [])
    if raw.empty:
        return {"commodity_code": commodity_code, "market_year": market_year, "n_rows": 0}
    raw["weekEndingDate"] = pd.to_datetime(raw["weekEndingDate"], errors="coerce")
    latest_wk = raw["weekEndingDate"].max()
    snap = raw[raw["weekEndingDate"] == latest_wk].copy()
    for col in ("accumulatedExports", "outstandingSales", "weeklyExports", "currentMYNetSales"):
        snap[col] = pd.to_numeric(snap.get(col, 0.0), errors="coerce").fillna(0.0)
    snap["total_commitments_mt"] = snap["accumulatedExports"] + snap["outstandingSales"]
    snap["country_name"] = snap["countryCode"].map(lambda c: cmap.get(int(c), str(c)) if pd.notna(c) else "UNKNOWN")

    tot_acc = float(snap["accumulatedExports"].sum())
    tot_out = float(snap["outstandingSales"].sum())
    tot_com = float(snap["total_commitments_mt"].sum())
    china_row = snap[snap["country_name"].str.contains("CHINA", case=False, na=False)]
    china_com = float(china_row["total_commitments_mt"].sum())
    top5 = snap.sort_values("total_commitments_mt", ascending=False).head(5)

    res = {
        "commodity_code": int(commodity_code),
        "market_year": int(market_year),
        "latest_week_ending": str(latest_wk.date()),
        "n_rows_my": int(len(raw)),
        "accumulated_exports_mmt": round(tot_acc / 1e6, 3),
        "outstanding_sales_mmt": round(tot_out / 1e6, 3),
        "total_commitments_mmt": round(tot_com / 1e6, 3),
        "china_commitments_mmt": round(china_com / 1e6, 3),
        "china_share_pct": round(100.0 * china_com / max(tot_com, 1e-6), 1),
        "top_destinations_mmt": {
            str(r_i["country_name"]): round(float(r_i["total_commitments_mt"]) / 1e6, 3)
            for _, r_i in top5.iterrows()
        },
        "attribution": "USDA Foreign Agricultural Service (FAS Export Sales Reporting)",
    }
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def fetch_usda_fas_psd_world_balances(
    *,
    commodity_code: str = "2222000",
    market_year: int = 2025,
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Fetch official USDA FAS Global PSD / WASDE world balance sheet (stocks-to-use %)."""
    cache_file = cache_dir / f"usda_fas_psd_{commodity_code}_y{market_year}.json" if cache_dir else None
    if cache_file is not None and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    key = (api_key or os.getenv("API_DATA_GOV_KEY", "")).strip()
    if not key:
        raise RuntimeError("API_DATA_GOV_KEY not set.")
    hdr = {"X-Api-Key": key}
    r_a = requests.get(f"{USDA_FAS_BASE}/psd/commodityAttributes", headers=hdr, timeout=timeout)
    r_a.raise_for_status()
    amap = {int(x["attributeId"]): str(x.get("attributeName", "")).strip() for x in (r_a.json() or []) if "attributeId" in x}

    r = requests.get(
        f"{USDA_FAS_BASE}/psd/commodity/{commodity_code}/world/year/{int(market_year)}",
        headers=hdr,
        timeout=timeout,
    )
    r.raise_for_status()
    items = r.json() or []
    vals: dict[str, float] = {}
    for it in items:
        aname = amap.get(int(it.get("attributeId", -1)), str(it.get("attributeId")))
        val = pd.to_numeric(it.get("value"), errors="coerce")
        if pd.notna(val):
            vals[aname] = float(val)

    prod = vals.get("Production", 0.0)
    cons = vals.get("Domestic Consumption", 0.0)
    exp = vals.get("Exports", 0.0)
    end_stk = vals.get("Ending Stocks", 0.0)
    stu = round(100.0 * end_stk / max(cons, 1e-6), 2) if cons > 0 else None
    res = {
        "commodity_code": commodity_code,
        "market_year": int(market_year),
        "production_kt": round(prod, 1),
        "domestic_consumption_kt": round(cons, 1),
        "exports_kt": round(exp, 1),
        "ending_stocks_kt": round(end_stk, 1),
        "stocks_to_use_pct": stu,
        "attribution": "USDA FAS Production, Supply and Distribution (PSD / WASDE)",
    }
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def fetch_usda_nass_crop_condition_and_stocks(
    *,
    commodity: str = "CORN",
    start_year: int = 2019,
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Fetch USDA NASS weekly Crop Condition (Good+Excellent %) and Quarterly Grain Stocks."""
    cmd = commodity.strip().upper()
    cache_file = cache_dir / f"usda_nass_cond_stocks_{cmd.lower()}_{start_year}.json" if cache_dir else None
    if cache_file is not None and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    key = (api_key or os.getenv("USDA_NASS_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("USDA_NASS_API_KEY not set.")
    r1 = requests.get(
        USDA_NASS_URL,
        params={
            "key": key,
            "source_desc": "SURVEY",
            "commodity_desc": cmd,
            "statisticcat_desc": "CONDITION",
            "agg_level_desc": "NATIONAL",
            "year__GE": str(start_year),
        },
        timeout=timeout,
    )
    r1.raise_for_status()
    d1 = pd.DataFrame(r1.json().get("data") or [])
    ge_summary: dict[str, Any] = {"n_weeks": 0}
    if not d1.empty:
        d1["val"] = pd.to_numeric(d1["Value"].astype(str).str.replace(",", ""), errors="coerce")
        ge = d1[d1["unit_desc"].isin(["PCT GOOD", "PCT EXCELLENT"])].groupby("week_ending", as_index=False)["val"].sum()
        ge = ge.sort_values("week_ending").reset_index(drop=True)
        if not ge.empty:
            ge_summary = {
                "n_weeks": int(len(ge)),
                "latest_week_ending": str(ge["week_ending"].iloc[-1]),
                "latest_good_excellent_pct": round(float(ge["val"].iloc[-1]), 1),
                "mean_good_excellent_pct": round(float(ge["val"].mean()), 1),
                "min_good_excellent_pct": round(float(ge["val"].min()), 1),
                "max_good_excellent_pct": round(float(ge["val"].max()), 1),
            }

    r2 = requests.get(
        USDA_NASS_URL,
        params={
            "key": key,
            "source_desc": "SURVEY",
            "commodity_desc": cmd,
            "statisticcat_desc": "STOCKS",
            "agg_level_desc": "NATIONAL",
            "unit_desc": "BU",
            "year__GE": str(start_year),
        },
        timeout=timeout,
    )
    r2.raise_for_status()
    d2 = pd.DataFrame(r2.json().get("data") or [])
    stk_summary: dict[str, Any] = {"n_quarters": 0}
    if not d2.empty:
        # Total stocks = neither ON FARM nor OFF FARM
        tot = d2[~d2["short_desc"].astype(str).str.contains("ON FARM|OFF FARM", case=False, na=False)].copy()
        if tot.empty:
            tot = d2.copy()
        tot["val_bbu"] = pd.to_numeric(tot["Value"].astype(str).str.replace(",", ""), errors="coerce") / 1e9
        tot = tot.dropna(subset=["val_bbu"]).sort_values(["year", "reference_period_desc"])
        if not tot.empty:
            last_s = tot.iloc[-1]
            stk_summary = {
                "n_quarters": int(len(tot)),
                "latest_year": int(last_s["year"]),
                "latest_period": str(last_s["reference_period_desc"]),
                "latest_total_stocks_bbu": round(float(last_s["val_bbu"]), 3),
                "mean_stocks_bbu": round(float(tot["val_bbu"].mean()), 3),
            }

    res = {
        "commodity": cmd,
        "weekly_crop_condition": ge_summary,
        "quarterly_grain_stocks": stk_summary,
        "attribution": "USDA NASS QuickStats Weekly Crop Progress & Grain Stocks",
    }
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def fetch_eia_weekly_ethanol(
    *,
    limit: int = 260,
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 25,
) -> pd.DataFrame:
    """Fetch official EIA v2 weekly US Fuel Ethanol Production (kbpd) & Stocks (Mbbl)."""
    today_m = date.today().isoformat()[:7]
    cache_file = cache_dir / f"eia_weekly_ethanol_{today_m}.parquet" if cache_dir else None
    if cache_file is not None and cache_file.exists():
        return pd.read_parquet(cache_file)

    key = (api_key or os.getenv("EIA_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("EIA_API_KEY not set.")
    r = requests.get(
        f"{EIA_V2_BASE}/petroleum/sum/sndw/data/",
        params={
            "api_key": key,
            "frequency": "weekly",
            "data[0]": "value",
            "facets[series][0]": "W_EPOOXE_YOP_NUS_MBBLD",
            "facets[series][1]": "W_EPOOXE_SAE_NUS_MBBL",
            "sort[0][column]": "period",
            "sort[0][direction]": "desc",
            "length": int(limit) * 2,
        },
        timeout=timeout,
    )
    r.raise_for_status()
    raw = pd.DataFrame((r.json().get("response") or {}).get("data") or [])
    if raw.empty:
        return pd.DataFrame(columns=["period", "ethanol_prod_kbpd", "ethanol_stocks_mbbl"])
    raw["period"] = pd.to_datetime(raw["period"], errors="coerce")
    raw["val"] = pd.to_numeric(raw["value"], errors="coerce")
    piv = raw.pivot_table(index="period", columns="series", values="val", aggfunc="last").reset_index()
    out = pd.DataFrame(
        {
            "period": piv["period"],
            "ethanol_prod_kbpd": piv.get("W_EPOOXE_YOP_NUS_MBBLD", np.nan),
            # EIA W_EPOOXE_SAE_NUS_MBBL is reported in thousand barrels (kbbl) -> divide by 1000 for million bbl (Mbbl)
            "ethanol_stocks_mbbl": piv.get("W_EPOOXE_SAE_NUS_MBBL", np.nan) / 1000.0,
        }
    ).dropna(subset=["period"]).sort_values("period").reset_index(drop=True)
    if cache_file is not None and not out.empty:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache_file, index=False)
    return out


def fetch_eia930_commercial_us_carbon(
    *,
    respondents: tuple[str, ...] = ("ERCO", "CISO", "PJM"),
    api_key: str | None = None,
    timeout: int = 25,
) -> dict[str, Any]:
    """Compute US Public-Domain regional carbon intensity (gCO2/kWh) & renewable share from live EIA-930."""
    key = (api_key or os.getenv("EIA_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("EIA_API_KEY not set.")
    params: dict[str, Any] = {
        "api_key": key,
        "frequency": "hourly",
        "data[0]": "value",
        "sort[0][column]": "period",
        "sort[0][direction]": "desc",
        "length": 600,
    }
    for i, r_code in enumerate(respondents):
        params[f"facets[respondent][{i}]"] = r_code
    resp = requests.get(f"{EIA_V2_BASE}/electricity/rto/fuel-type-data/data/", params=params, timeout=timeout)
    resp.raise_for_status()
    raw = pd.DataFrame((resp.json().get("response") or {}).get("data") or [])
    if raw.empty:
        return {"zones": {}, "license": "US Federal Public Domain", "attribution": "US EIA Form 930 Hourly Electric Grid Monitor"}
    raw["val"] = pd.to_numeric(raw["value"], errors="coerce").fillna(0.0).clip(lower=0.0)
    zones: dict[str, Any] = {}
    for iso in respondents:
        sub = raw[raw["respondent"] == iso]
        if sub.empty:
            continue
        latest_p = sub["period"].max()
        snap = sub[sub["period"] == latest_p]
        tot_mwh = float(snap["val"].sum())
        if tot_mwh <= 0.0:
            continue
        fuel_mix = {str(r["fueltype"]): float(r["val"]) for _, r in snap.iterrows()}
        w_gco2 = sum(mwh * EIA_FUEL_EMISSION_FACTORS_GCO2_KWH.get(ft, 350.0) for ft, mwh in fuel_mix.items()) / tot_mwh
        ren_mwh = sum(fuel_mix.get(ft, 0.0) for ft in ("WND", "SUN", "WAT", "GEO"))
        cf_mwh = ren_mwh + fuel_mix.get("NUC", 0.0)
        zones[iso] = {
            "period_utc": str(latest_p),
            "total_gen_mwh": round(tot_mwh, 1),
            "carbon_intensity_gco2_kwh": round(w_gco2, 1),
            "renewable_share_pct": round(100.0 * ren_mwh / tot_mwh, 1),
            "carbon_free_share_pct": round(100.0 * cf_mwh / tot_mwh, 1),
            "fuel_mix_pct": {k: round(100.0 * v / tot_mwh, 1) for k, v in sorted(fuel_mix.items(), key=lambda kv: -kv[1]) if v > 0},
        }
    return {
        "zones": zones,
        "license": "US Federal Public Domain (commercial-safe)",
        "attribution": "US Energy Information Administration (EIA-930) + EPA/IPCC Emission Factors",
    }


def fetch_commercial_safe_eu_uk_carbon(
    *,
    eu_countries: tuple[str, ...] = ("de", "fr", "nl", "es", "no"),
    timeout: int = 20,
) -> dict[str, Any]:
    """Fetch commercial-safe CC BY 4.0 grid carbon & renewable telemetry (UK NESO + Fraunhofer Energy-Charts).

    Strictly queries public generation/renewable endpoints ONLY (NEVER commercial EPEX SPOT prices).
    """
    out: dict[str, Any] = {
        "uk_neso": {},
        "fraunhofer_eu_ren_share": {},
        "license": "CC BY 4.0 (UK NESO Carbon Intensity & Fraunhofer ISE Energy-Charts public generation)",
    }
    # 1. UK NESO Carbon Intensity & Fuel Mix (CC BY 4.0)
    r_int = requests.get(UK_NESO_INTENSITY_URL, timeout=timeout)
    r_int.raise_for_status()
    i_data = ((r_int.json().get("data") or [{}])[0])
    r_gen = requests.get(UK_NESO_GENERATION_URL, timeout=timeout)
    r_gen.raise_for_status()
    g_data = r_gen.json().get("data") or {}
    g_mix = {str(x["fuel"]): float(x["perc"]) for x in (g_data.get("generationmix") or [])}
    ren_uk = sum(g_mix.get(k, 0.0) for k in ("wind", "solar", "hydro", "biomass"))
    out["uk_neso"] = {
        "from_utc": i_data.get("from"),
        "to_utc": i_data.get("to"),
        "actual_gco2_kwh": (i_data.get("intensity") or {}).get("actual"),
        "forecast_gco2_kwh": (i_data.get("intensity") or {}).get("forecast"),
        "index_label": (i_data.get("intensity") or {}).get("index"),
        "renewable_share_pct": round(ren_uk, 1),
        "carbon_free_share_pct": round(ren_uk + g_mix.get("nuclear", 0.0), 1),
        "generation_mix_pct": g_mix,
        "attribution": "National Energy System Operator (UK NESO Carbon Intensity API, CC BY 4.0)",
    }

    # 2. Fraunhofer ISE Energy-Charts CC BY 4.0 daily renewable share (NO EPEX prices!)
    for cc in eu_countries:
        try:
            r_ec = requests.get(f"{ENERGY_CHARTS_BASE}/ren_share_daily_avg", params={"country": cc}, timeout=timeout)
            r_ec.raise_for_status()
            ej = r_ec.json()
            days = ej.get("days") or []
            vals = ej.get("data") or []
            valid_pairs = [(d, float(v)) for d, v in zip(days, vals, strict=False) if v is not None]
            if valid_pairs:
                last_d, last_v = valid_pairs[-1]
                arr = np.array([v for _, v in valid_pairs[-30:]], dtype=float)
                out["fraunhofer_eu_ren_share"][cc.upper()] = {
                    "latest_date": str(last_d),
                    "latest_ren_share_pct": round(last_v, 1),
                    "trailing_30d_mean_pct": round(float(arr.mean()), 1),
                    "trailing_30d_min_pct": round(float(arr.min()), 1),
                }
        except (requests.RequestException, ValueError):
            continue
        time.sleep(0.20)
    out["fraunhofer_attribution"] = "Fraunhofer ISE Energy-Charts (CC BY 4.0 Public Renewable Share)"
    return out


def fetch_electricity_maps_academic_panel(
    *,
    zones: tuple[str, ...] = ("DE", "FR", "NL", "GB", "US-TEX-ERCO", "US-CAL-CISO", "US-MIDA-PJM"),
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 20,
) -> dict[str, Any]:
    """Fetch 24h grid carbon intensity history (ACADEMIC LICENSE ONLY - phys-quant-engine research only)."""
    today_s = date.today().isoformat()
    cache_file = cache_dir / f"electricity_maps_academic_{today_s}.json" if cache_dir else None
    if cache_file is not None and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    key = (api_key or os.getenv("ELECTRICITY_MAPS_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("ELECTRICITY_MAPS_API_KEY not set.")
    panel: dict[str, Any] = {}
    for z in zones:
        try:
            r = requests.get(
                ELECTRICITY_MAPS_HISTORY_URL,
                headers={"auth-token": key},
                params={"zone": z},
                timeout=timeout,
            )
            r.raise_for_status()
            hist = r.json().get("history") or []
            vals = [float(x["carbonIntensity"]) for x in hist if x.get("carbonIntensity") is not None]
            if vals:
                arr = np.array(vals, dtype=float)
                panel[z] = {
                    "n_hours": int(arr.size),
                    "latest_gco2_kwh": round(float(arr[-1]), 1),
                    "mean_24h_gco2_kwh": round(float(arr.mean()), 1),
                    "min_24h_gco2_kwh": round(float(arr.min()), 1),
                    "max_24h_gco2_kwh": round(float(arr.max()), 1),
                    "diurnal_spread_gco2_kwh": round(float(arr.max() - arr.min()), 1),
                    "implied_tco2_per_mwh_mean": round(float(arr.mean()) / 1000.0, 4),
                    "latest_utc": str(hist[-1].get("datetime", "")),
                }
        except (requests.RequestException, ValueError):
            continue
        time.sleep(0.25)

    res = {
        "zones": panel,
        "license": "academic_research_only_no_commercial_use_no_redistribution",
        "attribution": "Electricity Maps (Academic License)",
    }
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def fetch_noaa_cdo_hub_hdd_cdd(
    *,
    days: int = 90,
    api_token: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 30,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch official NOAA NCEI GHCND TMAX/TMIN for 5 US energy trading hubs and compute HDD/CDD."""
    today_s = date.today().isoformat()
    cache_file = cache_dir / f"noaa_cdo_5hubs_{days}d_{today_s[:7]}.parquet" if cache_dir else None
    if cache_file is not None and cache_file.exists():
        df = pd.read_parquet(cache_file)
    else:
        tok = (api_token or os.getenv("NOAA_CDO_TOKEN", "")).strip()
        if not tok:
            raise RuntimeError("NOAA_CDO_TOKEN not set.")
        end_d = date.today() - timedelta(days=2)
        start_d = end_d - timedelta(days=int(days))
        frames: list[pd.DataFrame] = []
        for hub_name, st_id in NOAA_HUB_STATIONS.items():
            r = requests.get(
                NOAA_CDO_DATA_URL,
                headers={"token": tok},
                params={
                    "datasetid": "GHCND",
                    "stationid": st_id,
                    "startdate": start_d.isoformat(),
                    "enddate": end_d.isoformat(),
                    "datatypeid": "TMAX,TMIN",
                    "units": "standard",
                    "limit": 1000,
                },
                timeout=timeout,
            )
            r.raise_for_status()
            rows = r.json().get("results") or []
            if not rows:
                continue
            sub = pd.DataFrame(rows)
            sub["obs_date"] = pd.to_datetime(sub["date"]).dt.normalize()
            piv = sub.pivot_table(index="obs_date", columns="datatype", values="value", aggfunc="mean").reset_index()
            if {"TMAX", "TMIN"}.issubset(piv.columns):
                piv["hub"] = hub_name
                piv["station_id"] = st_id
                piv["tavg_f"] = 0.5 * (piv["TMAX"] + piv["TMIN"])
                piv["hdd65"] = np.maximum(0.0, 65.0 - piv["tavg_f"])
                piv["cdd65"] = np.maximum(0.0, piv["tavg_f"] - 65.0)
                frames.append(piv[["obs_date", "hub", "station_id", "TMAX", "TMIN", "tavg_f", "hdd65", "cdd65"]])
            time.sleep(0.35)
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
            columns=["obs_date", "hub", "station_id", "TMAX", "TMIN", "tavg_f", "hdd65", "cdd65"]
        )
        if cache_file is not None and not df.empty:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache_file, index=False)

    hub_stats: dict[str, Any] = {}
    if not df.empty:
        for hub, grp in df.groupby("hub"):
            g = grp.sort_values("obs_date")
            hub_stats[str(hub)] = {
                "n_days": int(len(g)),
                "latest_date": str(pd.to_datetime(g["obs_date"].iloc[-1]).date()),
                "latest_tavg_f": round(float(g["tavg_f"].iloc[-1]), 1),
                "total_hdd65": round(float(g["hdd65"].sum()), 1),
                "total_cdd65": round(float(g["cdd65"].sum()), 1),
                "mean_tavg_f": round(float(g["tavg_f"].mean()), 1),
            }
    return df, {
        "n_rows": int(len(df)),
        "hubs": hub_stats,
        "attribution": "NOAA National Centers for Environmental Information (NCEI CDO GHCND)",
    }


def fetch_fred_macro_panel(
    *,
    start_date: str = "2016-01-01",
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 25,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch official FRED commodity-macro regime series (USD, 10Y Breakeven, 2s10s, HY OAS)."""
    series_ids = {
        "DTWEXBGS": "usd_broad_index",
        "T10YIE": "breakeven_10y_pct",
        "T10Y2Y": "yield_curve_2s10s_pct",
        "BAMLH0A0HYM2": "hy_credit_oas_pct",
    }
    today_m = date.today().isoformat()[:7]
    cache_file = cache_dir / f"fred_macro_panel_{start_date}_{today_m}.parquet" if cache_dir else None
    if cache_file is not None and cache_file.exists():
        df = pd.read_parquet(cache_file)
    else:
        key = (api_key or os.getenv("FRED_API_KEY", "")).strip()
        if not key:
            raise RuntimeError("FRED_API_KEY not set.")
        cols: list[pd.Series] = []
        for sid, col_name in series_ids.items():
            r = requests.get(
                FRED_OBS_URL,
                params={
                    "series_id": sid,
                    "api_key": key,
                    "file_type": "json",
                    "observation_start": start_date,
                },
                timeout=timeout,
            )
            r.raise_for_status()
            obs = r.json().get("observations") or []
            s = pd.Series(
                {pd.to_datetime(x["date"]): pd.to_numeric(x["value"], errors="coerce") for x in obs},
                name=col_name,
            ).dropna()
            cols.append(s)
            time.sleep(0.25)
        df = pd.concat(cols, axis=1).sort_index().reset_index().rename(columns={"index": "obs_date"})
        if cache_file is not None and not df.empty:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache_file, index=False)

    latest_vals: dict[str, Any] = {}
    for col in series_ids.values():
        if col in df.columns and df[col].notna().any():
            sub = df[["obs_date", col]].dropna()
            latest_vals[col] = {
                "latest_date": str(pd.to_datetime(sub["obs_date"].iloc[-1]).date()),
                "latest": round(float(sub[col].iloc[-1]), 3),
                "mean": round(float(sub[col].mean()), 3),
                "p90": round(float(sub[col].quantile(0.90)), 3),
            }
    return df, {
        "n_rows": int(len(df)),
        "series": latest_vals,
        "attribution": "Federal Reserve Bank of St. Louis (FRED API)",
    }


def fetch_alpha_vantage_spot_and_fx(
    *,
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 25,
) -> dict[str, Any]:
    """Fetch backup WTI, Henry Hub spot, and realtime EUR/USD from Alpha Vantage (cached)."""
    today_s = date.today().isoformat()
    cache_file = cache_dir / f"alpha_vantage_spot_{today_s}.json" if cache_dir else None
    if cache_file is not None and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    key = (api_key or os.getenv("ALPHA_VANTAGE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("ALPHA_VANTAGE_API_KEY not set.")
    out: dict[str, Any] = {"attribution": "Alpha Vantage Spot & FX API"}
    for fn, label in (("WTI", "wti_daily_usd_bbl"), ("NATURAL_GAS", "henry_hub_daily_usd_mmbtu")):
        r = requests.get(ALPHA_VANTAGE_URL, params={"function": fn, "interval": "daily", "apikey": key}, timeout=timeout)
        r.raise_for_status()
        data = [x for x in (r.json().get("data") or []) if x.get("value") not in (None, ".", "")]
        if data:
            out[label] = {"date": data[0]["date"], "value": round(float(data[0]["value"]), 3), "n_obs": len(data)}
        time.sleep(1.25)
    r_fx = requests.get(
        ALPHA_VANTAGE_URL,
        params={"function": "CURRENCY_EXCHANGE_RATE", "from_currency": "EUR", "to_currency": "USD", "apikey": key},
        timeout=timeout,
    )
    r_fx.raise_for_status()
    fx = r_fx.json().get("Realtime Currency Exchange Rate") or {}
    if fx.get("5. Exchange Rate"):
        out["eur_usd_fx"] = {
            "rate": round(float(fx["5. Exchange Rate"]), 4),
            "last_refreshed": str(fx.get("6. Last Refreshed", "")),
        }
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def fetch_un_comtrade_bilateral_matrix(
    *,
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Fetch bilateral origin->destination physical trade matrices from UN Comtrade v1."""
    cache_file = cache_dir / "un_comtrade_bilateral_matrix_2023_2024.json" if cache_dir else None
    if cache_file is not None and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    key = (api_key or os.getenv("COMTRADE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("COMTRADE_API_KEY not set.")
    hdr = {"Ocp-Apim-Subscription-Key": key}

    def _query(reporter: str, flow: str, cmd: str, partners: str, periods: str = "2023,2024") -> list[dict[str, Any]]:
        r = requests.get(
            UN_COMTRADE_URL,
            headers=hdr,
            params={
                "reporterCode": reporter,
                "period": periods,
                "cmdCode": cmd,
                "flowCode": flow,
                "partnerCode": partners,
                "motCode": "0",
                "customsCode": "C00",
                "maxRecords": 50,
            },
            timeout=timeout,
        )
        r.raise_for_status()
        time.sleep(0.55)
        return r.json().get("data") or []

    # 1. China Soybean Imports (HS 1201): Brazil (76) vs USA (842)
    cn_soy_rows = _query("156", "M", "1201", "76,842", "2021,2022,2023,2024")
    cn_soy: dict[str, dict[str, Any]] = {}
    for row in cn_soy_rows:
        yr = str(row.get("period"))
        pcode = int(row.get("partnerCode") or 0)
        pname = "Brazil" if pcode == 76 else ("USA" if pcode == 842 else str(pcode))
        cn_soy.setdefault(yr, {})[pname] = {
            "usd_bn": round(float(row.get("primaryValue") or 0.0) / 1e9, 2),
            "weight_mmt": round(float(row.get("netWgt") or 0.0) / 1e9, 2),
        }

    # 2. US Crude Oil Exports (HS 2709): Key Europe (NL 528, GB 826, DE 276, FR 251, ES 724) vs Asia (KR 410, CN 156, IN 699, JP 392)
    us_crude_rows = _query("842", "X", "2709", "528,826,276,251,724,410,156,699,392", "2024")
    eu_codes = {528, 826, 276, 251, 724}
    asia_codes = {410, 156, 699, 392}
    eu_crude_bn = sum(float(x.get("primaryValue") or 0.0) for x in us_crude_rows if int(x.get("partnerCode") or 0) in eu_codes) / 1e9
    eu_crude_mmt = sum(float(x.get("netWgt") or 0.0) for x in us_crude_rows if int(x.get("partnerCode") or 0) in eu_codes) / 1e9
    asia_crude_bn = sum(float(x.get("primaryValue") or 0.0) for x in us_crude_rows if int(x.get("partnerCode") or 0) in asia_codes) / 1e9
    asia_crude_mmt = sum(float(x.get("netWgt") or 0.0) for x in us_crude_rows if int(x.get("partnerCode") or 0) in asia_codes) / 1e9

    # 3. China Copper Ore & Concentrate Imports (HS 2603): Chile (152) vs Peru (604)
    cn_cu_rows = _query("156", "M", "2603", "152,604", "2023,2024")
    cn_cu: dict[str, dict[str, Any]] = {}
    for row in cn_cu_rows:
        yr = str(row.get("period"))
        pcode = int(row.get("partnerCode") or 0)
        pname = "Chile" if pcode == 152 else ("Peru" if pcode == 604 else str(pcode))
        cn_cu.setdefault(yr, {})[pname] = {
            "usd_bn": round(float(row.get("primaryValue") or 0.0) / 1e9, 2),
            "weight_mmt": round(float(row.get("netWgt") or 0.0) / 1e9, 2),
        }

    res = {
        "china_soybean_imports_hs1201": cn_soy,
        "us_crude_exports_2024_hs2709": {
            "top5_europe_usd_bn": round(eu_crude_bn, 2),
            "top5_europe_mmt": round(eu_crude_mmt, 2),
            "top4_asia_usd_bn": round(asia_crude_bn, 2),
            "top4_asia_mmt": round(asia_crude_mmt, 2),
            "europe_vs_asia_ratio": round(eu_crude_bn / max(asia_crude_bn, 1e-6), 2),
        },
        "china_copper_concentrate_imports_hs2603": cn_cu,
        "attribution": "UN Comtrade Database Bilateral HS-Code Flows",
    }
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# Gen 4.4 Deep Extraction From Existing API Keys (GridStatus Net-Load &
# HB_WEST Basis, EIA Regional Salt/Nonsalt & PADD Stocks, FRED Extended
# Macro/FX/Rail, UN Comtrade Monthly HS 271111 LNG, GIE IIP GWh/d Capacity,
# Academic Electricity Maps Power-Breakdown & 24h Forecast)
# ---------------------------------------------------------------------------


def fetch_gridstatus_ercot_load_and_west_hub(
    *,
    start_time: str = "2026-06-25T00:00:00Z",
    end_time: str = "2026-12-22T00:00:00Z",
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 40,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch ERCOT actual load, latest load forecast, and HB_WEST DA SPP (West Texas wind congestion basis)."""
    key = (api_key or os.getenv("GRIDSTATUS_API_KEY", "")).strip()
    c_act = cache_dir / f"gridstatus_erco_load_act_{start_time[:10]}_{end_time[:10]}.parquet" if cache_dir else None
    c_fc = cache_dir / f"gridstatus_erco_load_fcst_{start_time[:10]}_{end_time[:10]}.parquet" if cache_dir else None
    c_w = cache_dir / f"gridstatus_erco_west_da_{start_time[:10]}_{end_time[:10]}.parquet" if cache_dir else None

    if c_act is not None and c_act.exists():
        act_df = pd.read_parquet(c_act)
    else:
        if not key:
            raise RuntimeError("GRIDSTATUS_API_KEY not set.")
        rows = _paginated_gridstatus_query("ercot_load", start_time=start_time, end_time=end_time, api_key=key, timeout=timeout)
        raw = pd.DataFrame(rows)
        if raw.empty:
            act_df = pd.DataFrame(columns=["timestamp", "load_actual_mw"])
        else:
            ts_c = "interval_start_utc" if "interval_start_utc" in raw.columns else "interval_start"
            act_df = pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(raw[ts_c], utc=True, errors="coerce"),
                    "load_actual_mw": pd.to_numeric(raw.get("load"), errors="coerce"),
                }
            ).dropna().sort_values("timestamp").reset_index(drop=True)
        if c_act is not None and not act_df.empty:
            c_act.parent.mkdir(parents=True, exist_ok=True)
            act_df.to_parquet(c_act, index=False)
        time.sleep(1.35)

    if c_fc is not None and c_fc.exists():
        fc_df = pd.read_parquet(c_fc)
    else:
        if not key:
            raise RuntimeError("GRIDSTATUS_API_KEY not set.")
        rows = _paginated_gridstatus_query(
            "ercot_load_forecast_by_forecast_zone",
            start_time=start_time,
            end_time=end_time,
            api_key=key,
            extra_params={"publish_time": "latest"},
            timeout=timeout,
        )
        raw = pd.DataFrame(rows)
        if raw.empty:
            fc_df = pd.DataFrame(columns=["timestamp", "load_forecast_mw"])
        else:
            ts_c = "interval_start_utc" if "interval_start_utc" in raw.columns else "interval_start"
            fc_df = pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(raw[ts_c], utc=True, errors="coerce"),
                    "load_forecast_mw": pd.to_numeric(raw.get("system_total"), errors="coerce"),
                }
            ).dropna().sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        if c_fc is not None and not fc_df.empty:
            c_fc.parent.mkdir(parents=True, exist_ok=True)
            fc_df.to_parquet(c_fc, index=False)
        time.sleep(1.35)

    if c_w is not None and c_w.exists():
        west_df = pd.read_parquet(c_w)
    else:
        if not key:
            raise RuntimeError("GRIDSTATUS_API_KEY not set.")
        rows = _paginated_gridstatus_query(
            "ercot_spp_day_ahead_hourly",
            start_time=start_time,
            end_time=end_time,
            api_key=key,
            extra_params={"filter_column": "location", "filter_value": "HB_WEST"},
            timeout=timeout,
        )
        west_df = normalize_gridstatus_lmp_records(rows, iso="ERCO", price_col="spp", local_tz="America/Chicago")
        if c_w is not None and not west_df.empty:
            c_w.parent.mkdir(parents=True, exist_ok=True)
            west_df.to_parquet(c_w, index=False)

    return act_df, fc_df, west_df


def fetch_eia_regional_gas_and_padd_stocks(
    *,
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 25,
) -> dict[str, Any]:
    """Fetch EIA Weekly Regional Gas Storage (South Central Salt vs Nonsalt) & PADD 1-3 Crude/Distillate Stocks."""
    today_m = date.today().isoformat()[:7]
    cf = cache_dir / f"eia_regional_salt_padd_{today_m}.json" if cache_dir else None
    if cf is not None and cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))

    key = (api_key or os.getenv("EIA_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("EIA_API_KEY not set.")

    # 1. EIA Weekly Regional Gas Storage (including South Central Salt vs Nonsalt!)
    r_ng = requests.get(
        f"{EIA_V2_BASE}/natural-gas/stor/wkly/data/",
        params={"api_key": key, "frequency": "weekly", "data[0]": "value", "sort[0][column]": "period", "sort[0][direction]": "desc", "length": 40},
        timeout=timeout,
    )
    r_ng.raise_for_status()
    ng_rows = (r_ng.json().get("response") or {}).get("data") or []
    latest_ng_period = ng_rows[0]["period"] if ng_rows else ""
    ng_regions: dict[str, float] = {}
    for row in ng_rows:
        if row.get("period") != latest_ng_period:
            continue
        desc = str(row.get("series-description") or "")
        val = pd.to_numeric(row.get("value"), errors="coerce")
        if pd.isna(val):
            continue
        if "Salt Region" in desc and "Nonsalt" not in desc:
            ng_regions["South_Central_Salt_Bcf"] = float(val)
        elif "Nonsalt Region" in desc:
            ng_regions["South_Central_Nonsalt_Bcf"] = float(val)
        elif "East Region" in desc:
            ng_regions["East_Bcf"] = float(val)
        elif "Midwest Region" in desc:
            ng_regions["Midwest_Bcf"] = float(val)
        elif "South Central" in desc:
            ng_regions["South_Central_Total_Bcf"] = float(val)
        elif "Mountain Region" in desc:
            ng_regions["Mountain_Bcf"] = float(val)
        elif "Pacific Region" in desc:
            ng_regions["Pacific_Bcf"] = float(val)
        elif "Lower 48" in desc:
            ng_regions["Lower48_Total_Bcf"] = float(val)

    # 2. EIA Weekly PADD 1-3 Crude & Distillate Stocks (WCESTP11/P21/P31 + WDISTP11/P31)
    padd_series = {
        "WCESTP11": "PADD1_EastCoast_Crude_Mbbl",
        "WCESTP21": "PADD2_Midwest_Crude_Mbbl",
        "WCESTP31": "PADD3_USGC_Crude_Mbbl",
        "WDISTP11": "PADD1_EastCoast_Distillate_Mbbl",
        "WDISTP31": "PADD3_USGC_Distillate_Mbbl",
    }
    params_p: dict[str, Any] = {
        "api_key": key,
        "frequency": "weekly",
        "data[0]": "value",
        "sort[0][column]": "period",
        "sort[0][direction]": "desc",
        "length": 30,
    }
    for i, sid in enumerate(padd_series.keys()):
        params_p[f"facets[series][{i}]"] = sid
    r_padd = requests.get(f"{EIA_V2_BASE}/petroleum/stoc/wstk/data/", params=params_p, timeout=timeout)
    padd_out: dict[str, Any] = {}
    padd_period = ""
    if r_padd.status_code == 200:
        for row in (r_padd.json().get("response") or {}).get("data") or []:
            sid = str(row.get("series") or "")
            if sid in padd_series and padd_series[sid] not in padd_out:
                val = pd.to_numeric(row.get("value"), errors="coerce")
                if pd.notna(val):
                    padd_out[padd_series[sid]] = round(float(val) / 1000.0, 2)
                    padd_period = padd_period or str(row.get("period") or "")

    res = {
        "natgas_regional_period": latest_ng_period,
        "natgas_regional_storage": ng_regions,
        "salt_share_of_south_central_pct": round(
            100.0 * ng_regions.get("South_Central_Salt_Bcf", 0.0) / max(ng_regions.get("South_Central_Total_Bcf", 1.0), 1.0), 1
        )
        if "South_Central_Salt_Bcf" in ng_regions and "South_Central_Total_Bcf" in ng_regions
        else None,
        "padd_stocks_period": padd_period,
        "padd_stocks_mbbl": padd_out,
        "attribution": "US Energy Information Administration (EIA v2 Weekly Regional Storage & PADD Stocks)",
    }
    if cf is not None:
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def fetch_fred_extended_macro_fx_rail(
    *,
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 25,
) -> dict[str, Any]:
    """Fetch extended FRED macro, real rates, rail freight, and commodity-exporter FX panel."""
    today_m = date.today().isoformat()[:7]
    cf = cache_dir / f"fred_extended_macro_fx_{today_m}.json" if cache_dir else None
    if cf is not None and cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))

    key = (api_key or os.getenv("FRED_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("FRED_API_KEY not set.")
    sids = {
        "DFII10": "tips_10y_real_yield_pct",
        "SOFR": "sofr_overnight_pct",
        "INDPRO": "us_industrial_production_idx",
        "RAILFRTCARLOADSD11": "us_rail_freight_carloads",
        "DEXCHUS": "usd_cny_fx",
        "DEXBZUS": "usd_brl_fx",
        "DEXUSEU": "eur_usd_fx",
    }
    out_s: dict[str, Any] = {}
    for sid, label in sids.items():
        try:
            r = requests.get(
                FRED_OBS_URL,
                params={"series_id": sid, "api_key": key, "file_type": "json", "sort_order": "desc", "limit": 30},
                timeout=timeout,
            )
            if r.status_code != 200:
                continue
            valid = [(x["date"], float(x["value"])) for x in (r.json().get("observations") or []) if x.get("value") not in (None, ".", "")]
            if valid:
                out_s[label] = {"series_id": sid, "latest_date": valid[0][0], "latest": round(valid[0][1], 4)}
        except (requests.RequestException, ValueError):
            continue
        time.sleep(0.18)

    res = {"series": out_s, "attribution": "Federal Reserve Bank of St. Louis (FRED Extended Macro/FX/Freight)"}
    if cf is not None:
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def fetch_un_comtrade_monthly_lng(
    *,
    year: int = 2024,
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 25,
) -> dict[str, Any]:
    """Fetch official monthly US HS 271111 (Liquefied Natural Gas) exports from UN Comtrade v1."""
    cf = cache_dir / f"un_comtrade_monthly_lng_{year}.json" if cache_dir else None
    if cf is not None and cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))

    key = (api_key or os.getenv("COMTRADE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("COMTRADE_API_KEY not set.")
    periods = ",".join(f"{year}{m:02d}" for m in range(1, 13))
    r = requests.get(
        "https://comtradeapi.un.org/data/v1/get/C/M/HS",
        headers={"Ocp-Apim-Subscription-Key": key},
        params={
            "reporterCode": "842",
            "period": periods,
            "cmdCode": "271111",
            "flowCode": "X",
            "partnerCode": "0",
            "motCode": "0",
            "customsCode": "C00",
            "maxRecords": 20,
        },
        timeout=timeout,
    )
    r.raise_for_status()
    rows = r.json().get("data") or []
    monthly: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda x: str(x.get("period") or "")):
        monthly.append(
            {
                "period": str(row.get("period") or ""),
                "fob_usd_bn": round(float(row.get("primaryValue") or 0.0) / 1e9, 3),
                "weight_mmt": round(float(row.get("netWgt") or 0.0) / 1e9, 3),
            }
        )
    res = {
        "year": int(year),
        "hs_code": "271111 (Liquefied Natural Gas)",
        "n_months": len(monthly),
        "total_usd_bn": round(sum(x["fob_usd_bn"] for x in monthly), 2),
        "total_mmt": round(sum(x["weight_mmt"] for x in monthly), 2),
        "monthly": monthly,
        "attribution": "UN Comtrade Database Monthly HS-271111 LNG Flows",
    }
    if cf is not None:
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def fetch_gie_iip_capacity_outages(
    *,
    api_key: str | None = None,
    timeout: int = 25,
) -> dict[str, Any]:
    """Parse exact unavailable gas/storage/LNG capacity (GWh/d) from active GIE IIP REMIT UMMs."""
    key = (api_key or os.getenv("GIE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("GIE_API_KEY not set.")
    r = requests.get(GIE_IIP_ENDPOINT, headers={"x-key": key}, params={"status": "active", "size": 100}, timeout=timeout)
    r.raise_for_status()
    rows = r.json().get("data") or []
    unplanned_gwh_d = 0.0
    planned_gwh_d = 0.0
    unplanned_n = 0
    for item in rows:
        msg = item.get("message") or {}
        utype = str(msg.get("unavailabilityType") or "").lower()
        cap_obj = msg.get("unavailabilityCapacity") or msg.get("unavailableCapacity") or {}
        cap_val = float(cap_obj.get("value") or 0.0) if isinstance(cap_obj, dict) else 0.0
        unit = str(cap_obj.get("unit") or "").lower() if isinstance(cap_obj, dict) else ""
        # Normalize kWh/d or MWh/d to GWh/d
        if "kwh" in unit:
            cap_gwh = cap_val / 1e6
        elif "mwh" in unit:
            cap_gwh = cap_val / 1e3
        else:
            cap_gwh = cap_val
        if utype == "unplanned":
            unplanned_n += 1
            unplanned_gwh_d += cap_gwh
        else:
            planned_gwh_d += cap_gwh
    return {
        "active_umm_count": len(rows),
        "unplanned_count": unplanned_n,
        "unplanned_unavailable_gwh_d": round(unplanned_gwh_d, 2),
        "planned_unavailable_gwh_d": round(planned_gwh_d, 2),
        "attribution": "Gas Infrastructure Europe (GIE IIP REMIT Capacity Outages)",
    }


def fetch_electricity_maps_academic_deep(
    *,
    zones: tuple[str, ...] = ("DE", "GB", "US-TEX-ERCO"),
    api_key: str | None = None,
    cache_dir: Path | None = None,
    timeout: int = 20,
) -> dict[str, Any]:
    """Fetch 24h power-breakdown & 24h+ carbon forecast (ACADEMIC LICENSE ONLY - phys-quant-engine research)."""
    today_s = date.today().isoformat()
    cf = cache_dir / f"electricity_maps_academic_deep_{today_s}.json" if cache_dir else None
    if cf is not None and cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))

    key = (api_key or os.getenv("ELECTRICITY_MAPS_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("ELECTRICITY_MAPS_API_KEY not set.")
    hdr = {"auth-token": key}
    out_z: dict[str, Any] = {}
    for z in zones:
        entry: dict[str, Any] = {}
        try:
            r_pb = requests.get("https://api.electricitymaps.com/v3/power-breakdown/history", headers=hdr, params={"zone": z}, timeout=timeout)
            if r_pb.status_code == 200:
                hist = r_pb.json().get("history") or []
                if hist:
                    last = hist[-1]
                    entry["latest_renewable_pct"] = last.get("renewablePercentage")
                    entry["latest_fossil_free_pct"] = last.get("fossilFreePercentage")
                    entry["latest_import_mw"] = last.get("powerImportTotal")
                    entry["latest_export_mw"] = last.get("powerExportTotal")
                    entry["breakdown_hours"] = len(hist)
            r_fc = requests.get("https://api.electricitymaps.com/v3/carbon-intensity/forecast", headers=hdr, params={"zone": z}, timeout=timeout)
            if r_fc.status_code == 200:
                fc = r_fc.json().get("forecast") or []
                vals = [float(x["carbonIntensity"]) for x in fc if x.get("carbonIntensity") is not None]
                if vals:
                    entry["forecast_hours"] = len(vals)
                    entry["forecast_min_gco2"] = round(min(vals), 1)
                    entry["forecast_max_gco2"] = round(max(vals), 1)
                    entry["forecast_spread_gco2"] = round(max(vals) - min(vals), 1)
        except (requests.RequestException, ValueError):
            continue
        if entry:
            out_z[z] = entry
        time.sleep(0.25)

    res = {
        "zones": out_z,
        "license": "academic_research_only_no_commercial_use_no_redistribution",
        "attribution": "Electricity Maps Power Breakdown & Carbon Forecast (Academic License)",
    }
    if cf is not None:
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
