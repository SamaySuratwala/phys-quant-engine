"""Primary Live Physical Commodity & Energy Data Clients (Gen 4.2).

Unified, polite, rate-limited HTTP connectors for 10 primary physical data APIs:
  1. GridStatus.io      (GRIDSTATUS_API_KEY)      -> Settled US ISO DA/RT LMPs & ERCOT Ancillary Services
  2. GIE AGSI+/ALSI/IIP (GIE_API_KEY)             -> 10y EU gas storage, LNG terminals & REMIT outages (cite GIE)
  3. BarentsWatch AIS   (BARENTSWATCH_CLIENT_*)   -> Live Norwegian Coastal / North Sea AIS (strict IMO shipType filter)
  4. Electricity Maps   (ELECTRICITY_MAPS_API_KEY)-> Academic-license-only live grid carbon intensity
  5. USDA NASS          (USDA_NASS_API_KEY)       -> US national crop yields, acreage & quarterly grain stocks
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
GIE_AGSI_ENDPOINT = "https://agsi.gie.eu/api"
GIE_ALSI_ENDPOINT = "https://alsi.gie.eu/api"
GIE_IIP_ENDPOINT = "https://iip.gie.eu/api"
BARENTSWATCH_TOKEN_URL = "https://id.barentswatch.no/connect/token"
BARENTSWATCH_AIS_URL = "https://live.ais.barentswatch.no/v1/latest/combined"
ELECTRICITY_MAPS_URL = "https://api.electricitymaps.com/v3/carbon-intensity/latest"
UN_COMTRADE_URL = "https://comtradeapi.un.org/data/v1/get/C/A/HS"
USDA_NASS_URL = "https://quickstats.nass.usda.gov/api/api_GET/"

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
    max_pages: int = 12,
    timeout: int = 30,
) -> list[dict[str, Any]]:
    headers = {"x-api-key": api_key}
    url = f"{GRIDSTATUS_BASE}/{dataset}/query"
    all_rows: list[dict[str, Any]] = []
    cursor: str | None = None
    for _ in range(max_pages):
        params: dict[str, Any] = {
            "start_time": start_time,
            "end_time": end_time,
            "limit": 5000,
            **(extra_params or {}),
        }
        if cursor:
            params["cursor"] = cursor
        resp = requests.get(url, headers=headers, params=params, timeout=timeout)
        if resp.status_code == 429:
            time.sleep(2.2)
            resp = requests.get(url, headers=headers, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("data") or []
        all_rows.extend(batch)
        cursor = (payload.get("meta") or {}).get("cursor")
        if not cursor or not batch:
            break
        time.sleep(1.3)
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
