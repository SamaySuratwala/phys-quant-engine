"""Primary Live Physical Commodity & Energy Data Clients (Gen 4.1).

Unified, polite, rate-limited HTTP connectors for 10 primary physical data APIs:
  1. GridStatus.io      (GRIDSTATUS_API_KEY)      -> Real settled US ISO hourly LMPs (ERCOT/CAISO/PJM)
  2. GIE ALSI & IIP     (GIE_API_KEY)             -> EU LNG terminal stocks/send-out & REMIT outages (cite GIE)
  3. BarentsWatch AIS   (BARENTSWATCH_CLIENT_*)   -> Live Norwegian Coastal / North Sea tanker AIS positions
  4. Electricity Maps   (ELECTRICITY_MAPS_API_KEY)-> Academic-license-only live grid carbon intensity
  5. USDA NASS          (USDA_NASS_API_KEY)       -> US crop yields, acreage & quarterly grain stocks
  6. USDA FAS / NLR     (API_DATA_GOV_KEY)        -> Global ag export sales (ESR) & clean-energy data
  7. NOAA NCEI CDO      (NOAA_CDO_TOKEN)          -> US station Heating/Cooling Degree Days (HDD/CDD)
  8. UN Comtrade        (COMTRADE_API_KEY)        -> Official bilateral global HS-code physical trade flows
  9. Copernicus CDS     (CDS_API_KEY)             -> ECMWF ERA5 global 100m wind/solar/temp reanalysis
 10. Alpha Vantage      (ALPHA_VANTAGE_API_KEY)   -> Clean backup spot commodity JSON feed

License & Secret Discipline:
  - Raw third-party/academic responses are cached ONLY under gitignored ``data/raw/public/live_feeds/``.
  - ``ELECTRICITY_MAPS_API_KEY`` is strictly restricted to academic research (no commercial use or raw redistribution).
  - Any published output derived from GIE data must cite Gas Infrastructure Europe (GIE AGSI+/ALSI/IIP).
"""

from __future__ import annotations

import os
import time
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests

GRIDSTATUS_BASE = "https://api.gridstatus.io/v1/datasets"
GIE_ALSI_ENDPOINT = "https://alsi.gie.eu/api"
GIE_IIP_ENDPOINT = "https://iip.gie.eu/api"
BARENTSWATCH_TOKEN_URL = "https://id.barentswatch.no/connect/token"
BARENTSWATCH_AIS_URL = "https://live.ais.barentswatch.no/v1/latest/combined"
ELECTRICITY_MAPS_URL = "https://api.electricitymaps.com/v3/carbon-intensity/latest"
UN_COMTRADE_URL = "https://comtradeapi.un.org/data/v1/get/C/A/HS"

# Canonical settled Day-Ahead hourly hub benchmarks across the 3 major US power markets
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
    """Normalize raw GridStatus.io hourly LMP/SPP records into a clean BESS-ready DataFrame."""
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
        headers = {"x-api-key": key}
        url = f"{GRIDSTATUS_BASE}/{spec['dataset']}/query"
        all_rows: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(12):
            params: dict[str, Any] = {
                "start_time": start_time,
                "end_time": end_time,
                "filter_column": "location",
                "filter_value": spec["location"],
                "limit": 5000,
            }
            if cursor:
                params["cursor"] = cursor
            resp = requests.get(url, headers=headers, params=params, timeout=timeout)
            if resp.status_code == 429:
                time.sleep(2.0)
                resp = requests.get(url, headers=headers, params=params, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            batch = payload.get("data") or []
            all_rows.extend(batch)
            meta_p = payload.get("meta") or {}
            cursor = meta_p.get("cursor")
            if not cursor or not batch:
                break
            time.sleep(1.3)
        hourly = normalize_gridstatus_lmp_records(
            all_rows,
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


def fetch_gie_alsi_lng(
    *,
    country: str = "EU",
    start_date: str = "2024-01-01",
    end_date: str | None = None,
    api_key: str | None = None,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch daily European LNG terminal inventory & send-out from GIE ALSI (cite GIE)."""
    key = (api_key or os.getenv("GIE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("GIE_API_KEY not set.")
    params: dict[str, Any] = {"from": start_date, "to": end_date or date.today().isoformat(), "size": 300}
    if country.upper() == "EU":
        params["type"] = "eu"
    else:
        params["country"] = country.upper()
    resp = requests.get(GIE_ALSI_ENDPOINT, headers={"x-key": key}, params=params, timeout=timeout)
    resp.raise_for_status()
    rows: list[dict[str, Any]] = []
    for item in resp.json().get("data") or []:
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
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["gas_day"] = pd.to_datetime(df["gas_day"], errors="coerce")
    return df.dropna(subset=["gas_day"]).sort_values("gas_day").drop_duplicates("gas_day").reset_index(drop=True)


def fetch_gie_iip_outages(
    *,
    status: str = "active",
    size: int = 100,
    api_key: str | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Fetch active European REMIT gas/storage/LNG Urgent Market Messages from GIE IIP (cite GIE)."""
    key = (api_key or os.getenv("GIE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("GIE_API_KEY not set.")
    resp = requests.get(
        GIE_IIP_ENDPOINT,
        headers={"x-key": key},
        params={"status": status, "size": min(int(size), 300)},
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


def fetch_barentswatch_ais_tankers(
    *,
    ship_types: tuple[int, ...] = (80, 81, 82, 83, 84, 85, 86, 87, 88, 89),
    client_id: str | None = None,
    client_secret: str | None = None,
    timeout: int = 25,
) -> dict[str, Any]:
    """Fetch live North Sea / Norwegian Coastal Administration tanker AIS summary via OAuth2."""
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
        params=[("shipTypes", str(t)) for t in ship_types],
        timeout=timeout,
    )
    ais_resp.raise_for_status()
    vessels = ais_resp.json() if isinstance(ais_resp.json(), list) else []
    underway = sum(1 for v in vessels if float(v.get("speedOverGround") or 0.0) >= 2.0)
    return {
        "active_tankers_total": len(vessels),
        "tankers_underway_gt_2kt": underway,
        "tankers_anchored_or_moored": len(vessels) - underway,
        "attribution": "BarentsWatch / Norwegian Coastal Administration Live AIS",
    }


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
