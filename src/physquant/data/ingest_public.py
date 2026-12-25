"""Idempotent, SHA-256 manifest-logged downloader for verified public primary sources.

Zero licensed data is ever touched here. Institutional exports (WRDS Datastream/LSEG,
RavenPack, OptionMetrics, Bloomberg Terminal) are handled separately via
``physquant.adapters.institutional``.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from physquant.config import Paths, get_eia_api_key

USER_AGENT = "physquant-research/0.1 (academic commodity research; +https://github.com/SamaySuratwala)"

FRED_SERIES: dict[str, str] = {
    "DCOILWTICO": "WTI crude spot Cushing ($/bbl)",
    "DCOILBRENTEU": "Brent crude spot Europe ($/bbl)",
    "DHHNGSP": "Henry Hub natural gas spot ($/MMBtu)",
    "DGASNYH": "NY Harbor conventional gasoline spot ($/gal)",
    "DDFUELNYH": "NY Harbor ultra-low sulfur diesel spot ($/gal)",
    "DPROPANEMBTX": "Mont Belvieu propane spot ($/gal)",
    "PNGASEUUSDM": "IMF EU natural gas TTF proxy ($/MMBtu, monthly)",
    "PNGASJPUSDM": "IMF Japan LNG proxy ($/MMBtu, monthly)",
    "PCOALAUUSDM": "IMF Australian thermal coal ($/mt, monthly)",
    "PCOPPUSDM": "IMF LME Copper ($/mt, monthly)",
    "PALUMUSDM": "IMF LME Aluminum ($/mt, monthly)",
    "DFII10": "10Y TIPS real yield (%)",
    "DTWEXBGS": "Trade-weighted broad USD index",
    "DGS2": "2Y US Treasury constant maturity (%)",
    "DGS10": "10Y US Treasury constant maturity (%)",
    "EFFR": "Effective Federal Funds Rate (collateral RF proxy, %)",
    "VIXCLS": "CBOE VIX close",
}

YAHOO_FUTURES: dict[str, str] = {
    "CL=F": "WTI Crude Oil continuous front-month",
    "BZ=F": "Brent Crude Oil continuous front-month",
    "NG=F": "Henry Hub Natural Gas continuous front-month",
    "RB=F": "RBOB Gasoline continuous front-month",
    "HO=F": "ULSD Heating Oil continuous front-month",
    "HG=F": "COMEX Copper continuous front-month",
    "GC=F": "COMEX Gold continuous front-month",
    "SI=F": "COMEX Silver continuous front-month",
    "PL=F": "NYMEX Platinum continuous front-month",
    "PA=F": "NYMEX Palladium continuous front-month",
    "ZC=F": "CBOT Corn continuous front-month",
    "ZW=F": "CBOT Wheat continuous front-month",
    "ZS=F": "CBOT Soybeans continuous front-month",
    "SB=F": "ICE Sugar #11 continuous front-month",
}

EIA_WPSR_SERIES: dict[str, tuple[str, str]] = {
    # series_id: (route, description)
    "WCESTUS1": ("petroleum/stoc/wstk", "US Commercial Crude Stocks excl. SPR (kbbl)"),
    "W_EPC0_SAX_YCUOK_MBBL": ("petroleum/stoc/wstk", "Cushing OK Crude Stocks (kbbl)"),
    "WCSSTUS1": ("petroleum/stoc/wstk", "US Strategic Petroleum Reserve Stocks (kbbl)"),
    "WGTSTUS1": ("petroleum/stoc/wstk", "US Total Motor Gasoline Stocks (kbbl)"),
    "WDISTUS1": ("petroleum/stoc/wstk", "US Distillate Fuel Oil Stocks (kbbl)"),
    "WPULEUS3": ("petroleum/pnp/wiup", "US Refinery Operable Utilization (%)"),
    "WCRFPUS2": ("petroleum/sum/sndw", "US Crude Field Production (kbpd)"),
    "WCRNTUS2": ("petroleum/sum/sndw", "US Crude Net Imports (kbpd)"),
    # Physical US Export Balances (weekly, Mbbl/d)
    "WCREXUS2": ("petroleum/move/wkly", "US Crude Oil Exports (kbpd)"),
    "WDIEXUS2": ("petroleum/move/wkly", "US Distillate Fuel Oil Exports (kbpd)"),
    "W_EPM0F_EEX_NUS-Z00_MBBLD": ("petroleum/move/wkly", "US Finished Motor Gasoline Exports (kbpd)"),
    "W_EPLLPZ_EEX_NUS-Z00_MBBLD": ("petroleum/move/wkly", "US Propane/Propylene Exports (kbpd)"),
    "WTTEXUS2": ("petroleum/move/wkly", "US Total Crude + Products Exports (kbpd)"),
}

# EIA-930 daily balancing-authority fuel-type generation (ISO -> local timezone facet to avoid dupes)
EIA_GRID_ISOS: dict[str, str] = {
    "ERCO": "Central",
    "PJM": "Eastern",
    "MISO": "Central",
    "CISO": "Pacific",
}

WORLD_BANK_PINK_URL = (
    "https://thedocs.worldbank.org/en/doc/"
    "74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/CMO-Historical-Data-Monthly.xlsx"
)
EIA_NGS_URL = "https://ir.eia.gov/ngs/ngshistory.xls"

TELECONNECTION_URLS: dict[str, list[str]] = {
    "ao_daily": [
        "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.ao.cdas.z1000.19500101_current.csv",
        "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.ao.index.b500101.current.ascii",
    ],
    "nao_daily": [
        "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.nao.cdas.z500.19500101_current.csv",
        "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.nao.index.b500101.current.ascii",
    ],
    "pna_daily": [
        "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.pna.cdas.z500.19500101_current.csv",
        "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.pna.index.b500101.current.ascii",
    ],
    "oni_monthly": ["https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"],
    "mjo_omi_daily": ["https://psl.noaa.gov/mjo/mjoindex/omi.1x.txt"],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(
    session: requests.Session,
    url: str,
    dest: Path,
    *,
    force: bool = False,
    timeout: int = 45,
    retries: int = 2,
) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return {
            "url": url,
            "path": str(dest),
            "status": "cached",
            "http_status": 200,
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "timestamp_utc": datetime.now(UTC).isoformat(),
        }

    last_err = ""
    for attempt in range(retries + 1):
        try:
            resp = session.get(url, timeout=timeout, stream=True)
            if resp.status_code != 200:
                last_err = f"HTTP {resp.status_code}"
                if resp.status_code in (403, 404):
                    break
                time.sleep(1.5 * (attempt + 1))
                continue
            tmp = dest.with_suffix(dest.suffix + ".part")
            with tmp.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 16):
                    if chunk:
                        f.write(chunk)
            if tmp.stat().st_size == 0:
                tmp.unlink(missing_ok=True)
                last_err = "empty response body"
                continue
            tmp.replace(dest)
            return {
                "url": url,
                "path": str(dest),
                "status": "downloaded",
                "http_status": 200,
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
                "timestamp_utc": datetime.now(UTC).isoformat(),
            }
        except Exception as exc:
            last_err = str(exc)
            time.sleep(1.5 * (attempt + 1))

    return {
        "url": url,
        "path": str(dest),
        "status": "failed",
        "error": last_err,
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }


def _download_with_fallbacks(
    session: requests.Session,
    urls: list[str],
    dest_dir: Path,
    stem: str,
    *,
    force: bool = False,
) -> dict[str, Any]:
    last: dict[str, Any] = {}
    for url in urls:
        ext = Path(url.split("?")[0]).suffix or ".txt"
        rec = _download_file(session, url, dest_dir / f"{stem}{ext}", force=force)
        if rec["status"] in {"downloaded", "cached"}:
            return rec
        last = rec
    return last


def ingest_eia_wpsr_api(
    session: requests.Session,
    out_dir: Path,
    *,
    api_key: str,
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    """Fetch EIA WPSR weekly petroleum inventories via free Open Data API v2."""
    results: dict[str, dict[str, Any]] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for series_id, (route, desc) in EIA_WPSR_SERIES.items():
        dest = out_dir / f"{series_id}.json"
        if dest.exists() and dest.stat().st_size > 0 and not force:
            results[f"eia_wpsr_{series_id}"] = {
                "status": "cached",
                "path": str(dest),
                "description": desc,
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
            }
            continue
        url = f"https://api.eia.gov/v2/{route}/data/"
        params = {
            "api_key": api_key,
            "frequency": "weekly",
            "data[0]": "value",
            "facets[series][]": series_id,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "length": 5000,
        }
        try:
            resp = session.get(url, params=params, timeout=45)
            if resp.status_code == 200:
                dest.write_bytes(resp.content)
                results[f"eia_wpsr_{series_id}"] = {
                    "status": "downloaded",
                    "http_status": 200,
                    "path": str(dest),
                    "description": desc,
                    "bytes": dest.stat().st_size,
                    "sha256": sha256_file(dest),
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                }
            else:
                results[f"eia_wpsr_{series_id}"] = {
                    "status": "failed",
                    "http_status": resp.status_code,
                    "error": resp.text[:200],
                }
        except Exception as exc:
            results[f"eia_wpsr_{series_id}"] = {"status": "failed", "error": str(exc)}
    return results


def ingest_eia_lng_exports_api(
    session: requests.Session,
    out_dir: Path,
    *,
    api_key: str,
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    """Fetch EIA monthly US LNG exports (MMcf) & total natural gas exports via API v2."""
    results: dict[str, dict[str, Any]] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        ("lng_total_nus", "ENG", "NUS-Z00", "US Total LNG Exports (MMcf)"),
        ("pipeline_total_nus", "ENP", "NUS-Z00", "US Pipeline Natural Gas Exports (MMcf)"),
    ]
    for key, proc, duoarea, desc in targets:
        dest = out_dir / f"{key}.json"
        if dest.exists() and dest.stat().st_size > 0 and not force:
            results[f"eia_ng_{key}"] = {
                "status": "cached",
                "path": str(dest),
                "description": desc,
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
            }
            continue
        url = "https://api.eia.gov/v2/natural-gas/move/expc/data/"
        params = {
            "api_key": api_key,
            "frequency": "monthly",
            "data[0]": "value",
            "facets[process][]": proc,
            "facets[duoarea][]": duoarea,
            "start": "2010-01",
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "length": 5000,
        }
        try:
            resp = session.get(url, params=params, timeout=45)
            if resp.status_code == 200:
                dest.write_bytes(resp.content)
                results[f"eia_ng_{key}"] = {
                    "status": "downloaded",
                    "http_status": 200,
                    "path": str(dest),
                    "description": desc,
                    "bytes": dest.stat().st_size,
                    "sha256": sha256_file(dest),
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                }
            else:
                results[f"eia_ng_{key}"] = {
                    "status": "failed",
                    "http_status": resp.status_code,
                    "error": resp.text[:200],
                }
        except Exception as exc:
            results[f"eia_ng_{key}"] = {"status": "failed", "error": str(exc)}
    return results


def ingest_eia_grid_daily_api(
    session: requests.Session,
    out_dir: Path,
    *,
    api_key: str,
    start_date: str = "2019-01-01",
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    """Fetch paginated EIA-930 daily fuel-type generation (MWh) across major US ISOs."""
    results: dict[str, dict[str, Any]] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    url = "https://api.eia.gov/v2/electricity/rto/daily-fuel-type-data/data/"
    for iso, tz in EIA_GRID_ISOS.items():
        dest = out_dir / f"{iso}_daily_fuel.json"
        if dest.exists() and dest.stat().st_size > 0 and not force:
            results[f"eia_grid_{iso}"] = {
                "status": "cached",
                "path": str(dest),
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
            }
            continue
        all_rows: list[dict[str, Any]] = []
        offset = 0
        failed_msg = ""
        try:
            while True:
                params = {
                    "api_key": api_key,
                    "frequency": "daily",
                    "data[0]": "value",
                    "facets[respondent][]": iso,
                    "facets[timezone][]": tz,
                    "start": start_date,
                    "sort[0][column]": "period",
                    "sort[0][direction]": "asc",
                    "offset": offset,
                    "length": 5000,
                }
                resp = session.get(url, params=params, timeout=60)
                if resp.status_code != 200:
                    failed_msg = f"HTTP {resp.status_code}: {resp.text[:160]}"
                    break
                payload = resp.json().get("response", {})
                rows = payload.get("data", [])
                if not rows:
                    break
                all_rows.extend(rows)
                total = int(payload.get("total", len(all_rows)))
                offset += len(rows)
                if offset >= total or len(rows) < 5000:
                    break
            if failed_msg and not all_rows:
                results[f"eia_grid_{iso}"] = {"status": "failed", "error": failed_msg}
            else:
                dest.write_text(json.dumps({"iso": iso, "timezone": tz, "data": all_rows}), encoding="utf-8")
                results[f"eia_grid_{iso}"] = {
                    "status": "downloaded",
                    "http_status": 200,
                    "path": str(dest),
                    "rows": len(all_rows),
                    "bytes": dest.stat().st_size,
                    "sha256": sha256_file(dest),
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                }
        except Exception as exc:
            results[f"eia_grid_{iso}"] = {"status": "failed", "error": str(exc)}
    return results


def ingest_all_public(
    *,
    paths: Paths | None = None,
    force: bool = False,
    start_year_noaa: int = 2000,
    start_year_cftc: int = 2017,
    end_year: int | None = None,
) -> dict[str, Any]:
    """Download all verified open-source commodity datasets and save SHA-256 manifest."""
    p = paths or Paths()
    p.ensure()
    raw = p.raw_public
    yr_end = end_year or datetime.now(UTC).year

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    entries: dict[str, Any] = {}

    # 1. EIA Weekly Natural Gas Storage (1994–present, Lower 48 + regional Salt/Nonsalt)
    entries["eia_ngs_history"] = _download_file(
        session, EIA_NGS_URL, raw / "eia" / "ngshistory.xls", force=force
    )

    # 2. World Bank Commodity Pink Sheet (monthly back to 1960)
    entries["world_bank_pink_sheet"] = _download_file(
        session, WORLD_BANK_PINK_URL, raw / "world_bank" / "CMO-Historical-Data-Monthly.xlsx", force=force
    )

    # 3. CFTC Disaggregated COT (historical 2006–2016 + yearly 2017–end_year)
    cftc_dir = raw / "cftc"
    entries["cftc_disagg_2006_2016"] = _download_file(
        session,
        "https://www.cftc.gov/files/dea/history/fut_disagg_txt_hist_2006_2016.zip",
        cftc_dir / "fut_disagg_txt_hist_2006_2016.zip",
        force=force,
        timeout=90,
    )
    for yr in range(start_year_cftc, yr_end + 1):
        entries[f"cftc_disagg_{yr}"] = _download_file(
            session,
            f"https://www.cftc.gov/files/dea/history/fut_disagg_txt_{yr}.zip",
            cftc_dir / f"fut_disagg_txt_{yr}.zip",
            force=force,
            timeout=60,
        )

    # 4. NOAA CPC Daily Population-Weighted HDD & CDD (CONUS + 9 Census divisions)
    noaa_dir = raw / "noaa"
    for yr in range(start_year_noaa, yr_end + 1):
        entries[f"noaa_hdd_{yr}"] = _download_file(
            session,
            f"https://ftp.cpc.ncep.noaa.gov/htdocs/degree_days/weighted/daily_data/{yr}/Population.Heating.txt",
            noaa_dir / f"Population.Heating.{yr}.txt",
            force=force,
        )
        entries[f"noaa_cdd_{yr}"] = _download_file(
            session,
            f"https://ftp.cpc.ncep.noaa.gov/htdocs/degree_days/weighted/daily_data/{yr}/Population.Cooling.txt",
            noaa_dir / f"Population.Cooling.{yr}.txt",
            force=force,
        )

    # 5. NOAA Teleconnections (AO, NAO, PNA, ONI, Kiladis OMI MJO)
    tele_dir = noaa_dir / "teleconnections"
    for stem, urls in TELECONNECTION_URLS.items():
        entries[f"noaa_{stem}"] = _download_with_fallbacks(session, urls, tele_dir, stem, force=force)

    # 6. FRED Daily & Monthly Commodity/Macro/Rates Series
    fred_dir = raw / "fred"
    for sid in FRED_SERIES:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        entries[f"fred_{sid}"] = _download_file(
            session, url, fred_dir / f"{sid}.csv", force=force, timeout=35
        )

    # 7. Yahoo Finance Continuous Futures (daily OHLCV)
    yf_dir = raw / "yahoo"
    p2 = int(datetime.now(UTC).timestamp()) + 86400
    for ticker in YAHOO_FUTURES:
        safe = ticker.replace("=", "_")
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
            f"?period1=946684800&period2={p2}&interval=1d&events=div%2Csplit"
        )
        entries[f"yahoo_{safe}"] = _download_file(
            session, url, yf_dir / f"{safe}.json", force=force, timeout=30
        )

    # 8. Optional EIA Open Data API v2 (WPSR + Exports, Monthly LNG Exports, EIA-930 Daily Grid)
    eia_key = get_eia_api_key()
    if eia_key:
        entries.update(ingest_eia_wpsr_api(session, raw / "eia_wpsr", api_key=eia_key, force=force))
        entries.update(ingest_eia_lng_exports_api(session, raw / "eia_lng", api_key=eia_key, force=force))
        entries.update(ingest_eia_grid_daily_api(session, raw / "eia_grid", api_key=eia_key, force=force))
    else:
        entries["eia_wpsr_status"] = {
            "status": "skipped_no_api_key",
            "note": (
                "Set EIA_API_KEY in .env (free key at https://www.eia.gov/opendata/register.php) "
                "to ingest weekly WPSR crude, Cushing, RBOB, ULSD, and refinery utilization."
            ),
        }

    ok = sum(1 for v in entries.values() if v.get("status") in {"downloaded", "cached"})
    failed = {k: v for k, v in entries.items() if v.get("status") == "failed"}
    manifest = {
        "schema_version": "1.0",
        "data_tier": "public",
        "redistributable": True,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "summary": {
            "total_entries": len(entries),
            "ok": ok,
            "failed": len(failed),
            "failed_keys": list(failed.keys()),
            "eia_wpsr_enabled": bool(eia_key),
        },
        "entries": entries,
    }
    manifest_path = p.manifests / "public_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
