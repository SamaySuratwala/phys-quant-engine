"""European Energy Primary Data Connectors (GIE AGSI+ Gas Storage & ENTSO-E Power).

Provides turnkey, zero-bloat primary HTTP clients for Europe's two flagship physical
transparency platforms (both 100% free with an email registration API key):
  1. GIE AGSI+ API (https://agsi.gie.eu/api) -> EU-27 & country-level daily underground
     natural gas storage (% full, TWh working gas, GWh/day injection/withdrawal).
     Env var: ``GIE_API_KEY``
  2. ENTSO-E Transparency API (https://web-api.tp.entsoe.eu/api) -> Hourly Day-Ahead
     power prices (Document A44) for DE-LU, FR, NL, GB.
     Env var: ``ENTSOE_API_KEY``

Also provides ``analyze_europe_gas_coal_switching`` operating directly on the verified
public DuckDB lake (``world_bank_monthly`` / ``fred_series``: EU TTF proxy, JKM, Henry Hub,
and Australian/API2 thermal coal) so European gas/power regime analytics run out of the
box even before API keys are added to ``.env``.
"""

from __future__ import annotations

import io
import os
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd
import requests

AGSI_ENDPOINT = "https://agsi.gie.eu/api"
ENTSOE_ENDPOINT = "https://web-api.tp.entsoe.eu/api"

# Official ENTSO-E EIC bidding zone codes
ENTSOE_ZONES: dict[str, str] = {
    "DE_LU": "10Y1001A1001A82H",
    "FR": "10YFR-RTE------C",
    "NL": "10YNL----------L",
    "BE": "10YBE----------2",
    "GB": "10YGB----------A",
    "ES": "10YES-REE------0",
    "IT_NORTH": "10Y1001A1001A73I",
    "NO2": "10YNO-2--------T",
    "FI": "10YFI-1--------U",
}

# Official ENTSO-E Production / Generation Type (MktPSRType) codes
ENTSOE_PSR_TYPES: dict[str, str] = {
    "B01": "biomass",
    "B02": "lignite",
    "B04": "fossil_gas",
    "B05": "hard_coal",
    "B06": "fossil_oil",
    "B10": "hydro_pumped",
    "B11": "hydro_ror",
    "B12": "hydro_reservoir",
    "B14": "nuclear",
    "B16": "solar",
    "B18": "wind_offshore",
    "B19": "wind_onshore",
}


@dataclass(frozen=True)
class EuropeAPIStatus:
    gie_api_key_present: bool
    entsoe_api_key_present: bool
    gie_signup_url: str = "https://agsi.gie.eu/account"
    entsoe_signup_url: str = "https://transparency.entsoe.eu/"


def check_europe_api_status() -> EuropeAPIStatus:
    return EuropeAPIStatus(
        gie_api_key_present=bool(os.getenv("GIE_API_KEY", "").strip()),
        entsoe_api_key_present=bool(os.getenv("ENTSOE_API_KEY", "").strip()),
    )


def fetch_gie_agsi_storage(
    *,
    country: str = "EU",
    start_date: str = "2020-01-01",
    end_date: str | None = None,
    api_key: str | None = None,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch daily European underground gas storage from GIE AGSI+ primary API.

    Args:
        country: ``"EU"`` for EU-27 aggregate or 2-letter ISO code (``"DE"``, ``"NL"``, ``"FR"``, ``"IT"``).
        start_date: ISO date ``YYYY-MM-DD``.
        end_date: Optional ISO end date (defaults to today).
        api_key: Free GIE AGSI+ API key (falls back to ``GIE_API_KEY`` env var).
    """
    key = (api_key or os.getenv("GIE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError(
            "GIE_API_KEY not set. Register free at https://agsi.gie.eu/account and set GIE_API_KEY in .env."
        )
    end_s = end_date or date.today().isoformat()
    params: dict[str, Any] = {"from": start_date, "to": end_s, "size": 300}
    if country.upper() == "EU":
        params["type"] = "eu"
    else:
        params["country"] = country.upper()

    headers = {"x-key": key, "Accept": "application/json"}
    rows: list[dict[str, Any]] = []
    page = 1
    while page <= 15:
        params["page"] = page
        resp = requests.get(AGSI_ENDPOINT, headers=headers, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("data", [])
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
        last_page = int(payload.get("last_page", page))
        if page >= last_page:
            break
        page += 1

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["gas_day"] = pd.to_datetime(df["gas_day"], errors="coerce")
    df["net_flow_gwh_d"] = df["injection_gwh_d"].fillna(0.0) - df["withdrawal_gwh_d"].fillna(0.0)
    return df.dropna(subset=["gas_day"]).sort_values("gas_day").drop_duplicates("gas_day").reset_index(drop=True)


def parse_entsoe_da_prices_xml(xml_text: str, zone: str) -> pd.DataFrame:
    """Parse ENTSO-E A44 Publication_MarketDocument XML into hourly EUR/MWh DataFrame."""
    root = ET.fromstring(xml_text)
    ns = {"ns": root.tag.split("}")[0].lstrip("{")} if "}" in root.tag else {}
    prefix = "ns:" if ns else ""
    records: list[dict[str, Any]] = []
    for ts in root.findall(f".//{prefix}TimeSeries", ns):
        for period in ts.findall(f"{prefix}Period", ns):
            start_el = period.find(f"{prefix}timeInterval/{prefix}start", ns)
            res_el = period.find(f"{prefix}resolution", ns)
            if start_el is None or start_el.text is None:
                continue
            start_ts = pd.to_datetime(start_el.text, utc=True)
            step_mins = 15 if (res_el is not None and res_el.text == "PT15M") else 60
            for pt in period.findall(f"{prefix}Point", ns):
                pos_el = pt.find(f"{prefix}position", ns)
                pr_el = pt.find(f"{prefix}price.amount", ns)
                if pos_el is None or pr_el is None or pos_el.text is None or pr_el.text is None:
                    continue
                pos = int(pos_el.text)
                records.append(
                    {
                        "timestamp_utc": start_ts + pd.Timedelta(minutes=step_mins * (pos - 1)),
                        "zone": zone,
                        "price_eur_mwh": float(pr_el.text),
                    }
                )
    if not records:
        return pd.DataFrame(columns=["timestamp_utc", "zone", "price_eur_mwh"])
    return pd.DataFrame(records).sort_values("timestamp_utc").drop_duplicates("timestamp_utc").reset_index(drop=True)


def fetch_entsoe_day_ahead_prices(
    *,
    zone: str = "DE_LU",
    start_yyyymmdd: str = "20260101",
    end_yyyymmdd: str = "20260108",
    api_key: str | None = None,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch hourly European Day-Ahead Power Prices (EUR/MWh) via ENTSO-E Transparency API."""
    key = (api_key or os.getenv("ENTSOE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError(
            "ENTSOE_API_KEY not set. Register free at https://transparency.entsoe.eu/ and set ENTSOE_API_KEY in .env."
        )
    eic = ENTSOE_ZONES.get(zone.upper(), zone)
    params = {
        "securityToken": key,
        "documentType": "A44",
        "in_Domain": eic,
        "out_Domain": eic,
        "periodStart": f"{start_yyyymmdd}0000",
        "periodEnd": f"{end_yyyymmdd}0000",
    }
    resp = requests.get(ENTSOE_ENDPOINT, params=params, timeout=timeout)
    resp.raise_for_status()
    return parse_entsoe_da_prices_xml(resp.text, zone.upper())


def _parse_entsoe_quantity_series(xml_text: str) -> list[dict[str, Any]]:
    """Shared XML parser for ENTSO-E GL_MarketDocument quantity series (A75, A69, A11)."""
    root = ET.fromstring(xml_text)
    ns = {"ns": root.tag.split("}")[0].lstrip("{")} if "}" in root.tag else {}
    prefix = "ns:" if ns else ""
    rows: list[dict[str, Any]] = []
    for ts in root.findall(f".//{prefix}TimeSeries", ns):
        psr_el = ts.find(f"{prefix}MktPSRType/{prefix}psrType", ns)
        psr_code = psr_el.text.strip() if (psr_el is not None and psr_el.text) else "TOTAL"
        for period in ts.findall(f"{prefix}Period", ns):
            start_el = period.find(f"{prefix}timeInterval/{prefix}start", ns)
            res_el = period.find(f"{prefix}resolution", ns)
            if start_el is None or start_el.text is None:
                continue
            start_ts = pd.to_datetime(start_el.text, utc=True)
            step_mins = 15 if (res_el is not None and res_el.text == "PT15M") else 60
            for pt in period.findall(f"{prefix}Point", ns):
                pos_el = pt.find(f"{prefix}position", ns)
                qty_el = pt.find(f"{prefix}quantity", ns)
                if pos_el is None or qty_el is None or pos_el.text is None or qty_el.text is None:
                    continue
                rows.append(
                    {
                        "timestamp_utc": start_ts + pd.Timedelta(minutes=step_mins * (int(pos_el.text) - 1)),
                        "psr_code": psr_code,
                        "quantity_mw": float(qty_el.text),
                    }
                )
    return rows


def parse_entsoe_generation_xml(xml_text: str, zone: str) -> pd.DataFrame:
    """Parse ENTSO-E A75 Actual Generation per Type XML into hourly MW columns by fuel."""
    rows = _parse_entsoe_quantity_series(xml_text)
    if not rows:
        return pd.DataFrame(columns=["timestamp_utc", "zone", "total_mw", "wind_solar_mw"])
    raw = pd.DataFrame(rows)
    raw["timestamp_utc"] = raw["timestamp_utc"].dt.floor("h")
    raw["fuel"] = raw["psr_code"].map(lambda c: ENTSOE_PSR_TYPES.get(c, c.lower()))
    piv = raw.pivot_table(index="timestamp_utc", columns="fuel", values="quantity_mw", aggfunc="mean").fillna(0.0)
    piv["total_mw"] = piv.sum(axis=1)
    ren_cols = [c for c in ("solar", "wind_offshore", "wind_onshore") if c in piv.columns]
    piv["wind_solar_mw"] = piv[ren_cols].sum(axis=1) if ren_cols else 0.0
    piv["zone"] = zone.upper()
    return piv.reset_index().sort_values("timestamp_utc").reset_index(drop=True)


def parse_entsoe_wind_solar_forecast_xml(xml_text: str, zone: str) -> pd.DataFrame:
    """Parse ENTSO-E A69 Day-Ahead Wind & Solar Forecast XML into hourly MW columns."""
    rows = _parse_entsoe_quantity_series(xml_text)
    if not rows:
        return pd.DataFrame(columns=["timestamp_utc", "zone", "solar_fcst_mw", "wind_fcst_mw", "total_ren_fcst_mw"])
    raw = pd.DataFrame(rows)
    raw["timestamp_utc"] = raw["timestamp_utc"].dt.floor("h")
    raw["fuel"] = raw["psr_code"].map(lambda c: ENTSOE_PSR_TYPES.get(c, c.lower()))
    piv = raw.pivot_table(index="timestamp_utc", columns="fuel", values="quantity_mw", aggfunc="mean").fillna(0.0)
    out = pd.DataFrame({"timestamp_utc": piv.index, "zone": zone.upper()})
    out["solar_fcst_mw"] = piv["solar"].to_numpy() if "solar" in piv.columns else 0.0
    w_off = piv["wind_offshore"].to_numpy() if "wind_offshore" in piv.columns else 0.0
    w_on = piv["wind_onshore"].to_numpy() if "wind_onshore" in piv.columns else 0.0
    out["wind_fcst_mw"] = w_off + w_on
    out["total_ren_fcst_mw"] = out["solar_fcst_mw"] + out["wind_fcst_mw"]
    return out.sort_values("timestamp_utc").reset_index(drop=True)


def parse_entsoe_cross_border_flows_xml(xml_text: str, from_zone: str, to_zone: str) -> pd.DataFrame:
    """Parse ENTSO-E A11 Physical Cross-Border Flows XML into hourly MW transfer DataFrame."""
    rows = _parse_entsoe_quantity_series(xml_text)
    if not rows:
        return pd.DataFrame(columns=["timestamp_utc", "from_zone", "to_zone", "flow_mw"])
    df = pd.DataFrame(rows)
    df["timestamp_utc"] = df["timestamp_utc"].dt.floor("h")
    out = df.groupby("timestamp_utc", as_index=False)["quantity_mw"].mean().rename(columns={"quantity_mw": "flow_mw"})
    out["from_zone"] = from_zone.upper()
    out["to_zone"] = to_zone.upper()
    return out.sort_values("timestamp_utc").reset_index(drop=True)


def fetch_entsoe_generation_by_fuel(
    *,
    zone: str = "DE_LU",
    start_yyyymmdd: str = "20260101",
    end_yyyymmdd: str = "20260108",
    api_key: str | None = None,
    timeout: int = 35,
) -> pd.DataFrame:
    """Fetch ENTSO-E A75 Actual Generation per Type (MW by fuel) for a European bidding zone."""
    key = (api_key or os.getenv("ENTSOE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("ENTSOE_API_KEY not set.")
    eic = ENTSOE_ZONES.get(zone.upper(), zone)
    resp = requests.get(
        ENTSOE_ENDPOINT,
        params={
            "securityToken": key,
            "documentType": "A75",
            "processType": "A16",
            "in_Domain": eic,
            "periodStart": f"{start_yyyymmdd}0000",
            "periodEnd": f"{end_yyyymmdd}0000",
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return parse_entsoe_generation_xml(resp.text, zone.upper())


def fetch_entsoe_wind_solar_forecast(
    *,
    zone: str = "DE_LU",
    start_yyyymmdd: str = "20260101",
    end_yyyymmdd: str = "20260108",
    api_key: str | None = None,
    timeout: int = 35,
) -> pd.DataFrame:
    """Fetch ENTSO-E A69 Day-Ahead Wind & Solar Generation Forecasts (MW)."""
    key = (api_key or os.getenv("ENTSOE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("ENTSOE_API_KEY not set.")
    eic = ENTSOE_ZONES.get(zone.upper(), zone)
    resp = requests.get(
        ENTSOE_ENDPOINT,
        params={
            "securityToken": key,
            "documentType": "A69",
            "processType": "A01",
            "in_Domain": eic,
            "periodStart": f"{start_yyyymmdd}0000",
            "periodEnd": f"{end_yyyymmdd}0000",
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return parse_entsoe_wind_solar_forecast_xml(resp.text, zone.upper())


def fetch_entsoe_cross_border_flows(
    *,
    from_zone: str = "FR",
    to_zone: str = "DE_LU",
    start_yyyymmdd: str = "20260101",
    end_yyyymmdd: str = "20260108",
    api_key: str | None = None,
    timeout: int = 35,
) -> pd.DataFrame:
    """Fetch ENTSO-E A11 Physical Cross-Border Power Flows (MW) from ``from_zone`` -> ``to_zone``."""
    key = (api_key or os.getenv("ENTSOE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("ENTSOE_API_KEY not set.")
    in_eic = ENTSOE_ZONES.get(to_zone.upper(), to_zone)
    out_eic = ENTSOE_ZONES.get(from_zone.upper(), from_zone)
    resp = requests.get(
        ENTSOE_ENDPOINT,
        params={
            "securityToken": key,
            "documentType": "A11",
            "in_Domain": in_eic,
            "out_Domain": out_eic,
            "periodStart": f"{start_yyyymmdd}0000",
            "periodEnd": f"{end_yyyymmdd}0000",
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return parse_entsoe_cross_border_flows_xml(resp.text, from_zone.upper(), to_zone.upper())


def parse_entsoe_load_xml(xml_text: str, zone: str, *, col_name: str = "load_mw") -> pd.DataFrame:
    """Parse ENTSO-E A65 (Actual Load A16 / Day-Ahead Load Forecast A01) XML into hourly MW."""
    rows = _parse_entsoe_quantity_series(xml_text)
    if not rows:
        return pd.DataFrame(columns=["timestamp_utc", "zone", col_name])
    df = pd.DataFrame(rows)
    df["timestamp_utc"] = df["timestamp_utc"].dt.floor("h")
    out = df.groupby("timestamp_utc", as_index=False)["quantity_mw"].mean().rename(columns={"quantity_mw": col_name})
    out["zone"] = zone.upper()
    return out.sort_values("timestamp_utc").reset_index(drop=True)


def parse_entsoe_outages_xml(xml_text: str, zone: str) -> pd.DataFrame:
    """Parse ENTSO-E A77/A78/A80 Unavailability_MarketDocument (French Nuclear & Thermal Outages)."""
    root = ET.fromstring(xml_text)
    ns = {"ns": root.tag.split("}")[0].lstrip("{")} if "}" in root.tag else {}
    prefix = "ns:" if ns else ""
    recs: list[dict[str, Any]] = []
    for ts in root.findall(f".//{prefix}TimeSeries", ns):
        btype = ts.findtext(f"{prefix}businessType", default="", namespaces=ns)
        psr = ts.findtext(f"{prefix}production_RegisteredResource.pSRType.psrType", default="", namespaces=ns)
        unit_name = ts.findtext(f"{prefix}production_RegisteredResource.name", default="", namespaces=ns)
        nom_mw_s = ts.findtext(f"{prefix}production_RegisteredResource.pSRType.powerSystemResources.nominalP", default="0", namespaces=ns)
        nom_mw = float(nom_mw_s or 0.0)
        for av in ts.findall(f"{prefix}Available_Period", ns):
            s_t = av.findtext(f"{prefix}timeInterval/{prefix}start", default="", namespaces=ns)
            e_t = av.findtext(f"{prefix}timeInterval/{prefix}end", default="", namespaces=ns)
            qty_s = av.findtext(f"{prefix}Point/{prefix}quantity", default="0", namespaces=ns)
            avail_mw = float(qty_s or 0.0)
            recs.append(
                {
                    "zone": zone.upper(),
                    "business_type": btype,
                    "is_unplanned": btype == "A54",
                    "psr_type": ENTSOE_PSR_TYPES.get(psr, psr or "unknown"),
                    "unit_name": unit_name,
                    "nominal_mw": nom_mw,
                    "available_mw": avail_mw,
                    "unavailable_mw": max(0.0, nom_mw - avail_mw) if nom_mw > 0 else avail_mw,
                    "start_utc": s_t,
                    "end_utc": e_t,
                }
            )
    return pd.DataFrame(recs)


def parse_entsoe_imbalance_prices_xml(xml_text: str, zone: str) -> pd.DataFrame:
    """Parse ENTSO-E A85 Imbalance Prices XML into hourly EUR/MWh DataFrame."""
    root = ET.fromstring(xml_text)
    ns = {"ns": root.tag.split("}")[0].lstrip("{")} if "}" in root.tag else {}
    prefix = "ns:" if ns else ""
    rows: list[dict[str, Any]] = []
    for ts in root.findall(f".//{prefix}TimeSeries", ns):
        for period in ts.findall(f"{prefix}Period", ns):
            start_el = period.find(f"{prefix}timeInterval/{prefix}start", ns)
            res_el = period.find(f"{prefix}resolution", ns)
            if start_el is None or start_el.text is None:
                continue
            start_ts = pd.to_datetime(start_el.text, utc=True)
            step_mins = 15 if (res_el is not None and res_el.text == "PT15M") else 60
            for pt in period.findall(f"{prefix}Point", ns):
                pos_el = pt.find(f"{prefix}position", ns)
                pr_el = pt.find(f"{prefix}imbalance_Price.amount", ns)
                if pr_el is None:
                    pr_el = pt.find(f"{prefix}price.amount", ns)
                if pos_el is None or pr_el is None or pos_el.text is None or pr_el.text is None:
                    continue
                rows.append(
                    {
                        "timestamp_utc": start_ts + pd.Timedelta(minutes=step_mins * (int(pos_el.text) - 1)),
                        "zone": zone.upper(),
                        "imbalance_eur_mwh": float(pr_el.text),
                    }
                )
    if not rows:
        return pd.DataFrame(columns=["timestamp_utc", "zone", "imbalance_eur_mwh"])
    df = pd.DataFrame(rows)
    df["timestamp_utc"] = df["timestamp_utc"].dt.floor("h")
    return df.groupby(["timestamp_utc", "zone"], as_index=False)["imbalance_eur_mwh"].mean().sort_values("timestamp_utc").reset_index(drop=True)


def fetch_entsoe_load_actual_and_forecast(
    *,
    zone: str = "DE_LU",
    start_yyyymmdd: str = "20260101",
    end_yyyymmdd: str = "20260108",
    api_key: str | None = None,
    timeout: int = 35,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch ENTSO-E A65 Actual Total Load (A16) and Day-Ahead Load Forecast (A01)."""
    key = (api_key or os.getenv("ENTSOE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("ENTSOE_API_KEY not set.")
    eic = ENTSOE_ZONES.get(zone.upper(), zone)
    r_act = requests.get(
        ENTSOE_ENDPOINT,
        params={"securityToken": key, "documentType": "A65", "processType": "A16", "outBiddingZone_Domain": eic, "periodStart": f"{start_yyyymmdd}0000", "periodEnd": f"{end_yyyymmdd}0000"},
        timeout=timeout,
    )
    r_act.raise_for_status()
    r_fc = requests.get(
        ENTSOE_ENDPOINT,
        params={"securityToken": key, "documentType": "A65", "processType": "A01", "outBiddingZone_Domain": eic, "periodStart": f"{start_yyyymmdd}0000", "periodEnd": f"{end_yyyymmdd}0000"},
        timeout=timeout,
    )
    r_fc.raise_for_status()
    return (
        parse_entsoe_load_xml(r_act.text, zone, col_name="load_actual_mw"),
        parse_entsoe_load_xml(r_fc.text, zone, col_name="load_forecast_mw"),
    )


def fetch_entsoe_generation_outages(
    *,
    zone: str = "FR",
    start_yyyymmdd: str = "20260101",
    end_yyyymmdd: str = "20260108",
    api_key: str | None = None,
    timeout: int = 35,
) -> pd.DataFrame:
    """Fetch ENTSO-E A80 Generation Unavailability (EDF French Nuclear & Thermal Outage UMMs)."""
    key = (api_key or os.getenv("ENTSOE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("ENTSOE_API_KEY not set.")
    eic = ENTSOE_ZONES.get(zone.upper(), zone)
    resp = requests.get(
        ENTSOE_ENDPOINT,
        params={"securityToken": key, "documentType": "A80", "biddingZone_Domain": eic, "periodStart": f"{start_yyyymmdd}0000", "periodEnd": f"{end_yyyymmdd}0000"},
        timeout=timeout,
    )
    resp.raise_for_status()
    raw_bytes = resp.content
    if raw_bytes[:2] == b"PK":
        frames: list[pd.DataFrame] = []
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            for name in zf.namelist():
                if name.lower().endswith(".xml"):
                    try:
                        df_i = parse_entsoe_outages_xml(zf.read(name).decode("utf-8", errors="ignore"), zone)
                        if not df_i.empty:
                            frames.append(df_i)
                    except ET.ParseError:
                        continue
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return parse_entsoe_outages_xml(resp.text, zone)


def fetch_entsoe_imbalance_prices(
    *,
    zone: str = "DE_LU",
    start_yyyymmdd: str = "20260101",
    end_yyyymmdd: str = "20260108",
    api_key: str | None = None,
    timeout: int = 35,
) -> pd.DataFrame:
    """Fetch ENTSO-E A85 Imbalance Prices (Real-Time European Balancing Price EUR/MWh)."""
    key = (api_key or os.getenv("ENTSOE_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("ENTSOE_API_KEY not set.")
    eic = ENTSOE_ZONES.get(zone.upper(), zone)
    resp = requests.get(
        ENTSOE_ENDPOINT,
        params={"securityToken": key, "documentType": "A85", "controlArea_Domain": eic, "periodStart": f"{start_yyyymmdd}0000", "periodEnd": f"{end_yyyymmdd}0000"},
        timeout=timeout,
    )
    resp.raise_for_status()
    return parse_entsoe_imbalance_prices_xml(resp.text, zone)


def analyze_europe_gas_coal_switching(
    wb_monthly: pd.DataFrame,
    *,
    eua_carbon_usd_tco2: float = 72.0,
    ccgt_eff: float = 0.55,
    coal_eff: float = 0.38,
    start_date: str = "2015-01-01",
) -> dict[str, Any]:
    """Compute European Gas-to-Coal Switching Parity Price ($/MMBtu) from World Bank primary data.

    Derives the exact breakeven TTF gas price at which a 55%-efficiency CCGT matches the
    short-run marginal cost of a 38%-efficiency coal plant (including EU ETS carbon price):
      - Coal calorific value: 6,000 kcal/kg NAR (~23.81 MMBtu/metric ton = 6.978 MWh_th/mt)
      - Coal emissions: ~0.92 tCO2/MWh_e; CCGT emissions: ~0.37 tCO2/MWh_e
    """
    df = wb_monthly.copy()
    df["month_date"] = pd.to_datetime(df["month_date"])
    df = df[df["month_date"] >= pd.Timestamp(start_date)].dropna(
        subset=["natgas_eu_mmbtu", "coal_aus_mt", "natgas_us_mmbtu"]
    )
    df = df.sort_values("month_date").reset_index(drop=True)
    if df.empty:
        raise ValueError("No European gas/coal observations available")

    # 1 metric ton thermal coal ~ 6.978 MWh thermal; 1 MWh_e requires 1/coal_eff MWh_th
    coal_fuel_usd_mwh = (df["coal_aus_mt"] / 6.978) / coal_eff
    coal_srmc_usd_mwh = coal_fuel_usd_mwh + 0.92 * eua_carbon_usd_tco2 + 4.0

    # CCGT SRMC = Gas($/MMBtu) * (3.412 / ccgt_eff) + 0.37 * EUA + 3.0
    ccgt_hr_mmbtu_mwh = 3.41214 / ccgt_eff
    # Breakeven gas price ($/MMBtu) where CCGT SRMC == Coal SRMC
    df["coal_switching_gas_usd_mmbtu"] = (coal_srmc_usd_mwh - 0.37 * eua_carbon_usd_tco2 - 3.0) / ccgt_hr_mmbtu_mwh
    df["eu_gas_minus_switch_parity"] = df["natgas_eu_mmbtu"] - df["coal_switching_gas_usd_mmbtu"]
    df["eu_gas_premium_over_hh"] = df["natgas_eu_mmbtu"] - df["natgas_us_mmbtu"]

    latest = df.iloc[-1]
    pct_above_switch = float(100.0 * (df["eu_gas_minus_switch_parity"] > 0.0).mean())
    return {
        "n_months": int(len(df)),
        "window_start": str(df["month_date"].min().date()),
        "window_end": str(df["month_date"].max().date()),
        "eua_carbon_assumption_usd_tco2": eua_carbon_usd_tco2,
        "latest_eu_gas_usd_mmbtu": round(float(latest["natgas_eu_mmbtu"]), 2),
        "latest_coal_switch_parity_usd_mmbtu": round(float(latest["coal_switching_gas_usd_mmbtu"]), 2),
        "latest_eu_minus_hh_usd_mmbtu": round(float(latest["eu_gas_premium_over_hh"]), 2),
        "pct_months_gas_above_coal_switch": round(pct_above_switch, 1),
        "mean_eu_gas_usd_mmbtu": round(float(df["natgas_eu_mmbtu"].mean()), 2),
        "peak_eu_gas_usd_mmbtu": round(float(df["natgas_eu_mmbtu"].max()), 2),
        "peak_eu_gas_month": str(df.loc[df["natgas_eu_mmbtu"].idxmax(), "month_date"].date()),
        "api_status": {
            "gie_api_key_present": check_europe_api_status().gie_api_key_present,
            "entsoe_api_key_present": check_europe_api_status().entsoe_api_key_present,
        },
    }
