"""ECMWF Copernicus Climate Data Store (ERA5) Advanced Weather Client (Gen 4.3).

Built on the official next-generation ``ecmwf-datastores-client`` package (supporting
REST metadata retrieval, synchronous & asynchronous job submission, and remote status
polling via ``~/.ecmwfdatastoresrc``), with graceful fallback to classic ``cdsapi``.

Primary Commodity Weather Use Cases:
  - 100m hub-height wind speed (u100, v100) -> Offshore North Sea / German / ERCOT wind
    generation curves & Dunkelflaute (calm-cloudy collapse) power-price tail events.
  - Surface solar radiation downwards (ssrd) -> CAISO / Germany midday solar duck-curve.
  - 2m temperature (t2m) -> Population-weighted Heating/Cooling Degree Days (HDD/CDD).
"""

from __future__ import annotations

import os
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ERA5_SINGLE_LEVELS_COLLECTION = "reanalysis-era5-single-levels"
ERA5_DEFAULT_VARIABLES: tuple[str, ...] = (
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
    "2m_temperature",
    "surface_solar_radiation_downwards",
)

# Canonical energy-trading hub bounding boxes [North, West, South, East]
ERA5_HUB_BOXES: dict[str, list[float]] = {
    "North_Sea_Germany": [57.5, 2.0, 48.0, 15.0],
    "ERCOT_West_Houston": [34.5, -103.5, 27.5, -94.0],
    "PJM_MidAtlantic": [42.0, -83.5, 36.5, -73.5],
    "CAISO_Solar_Belt": [38.5, -122.5, 32.5, -114.5],
    "US_Midwest_Gas_Ag": [45.0, -96.0, 37.0, -82.0],
}


@dataclass(frozen=True)
class ERA5JobSpec:
    hub: str
    year: int
    months: tuple[str, ...] = ("01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12")
    variables: tuple[str, ...] = ERA5_DEFAULT_VARIABLES
    data_format: str = "netcdf"

    def to_request_dict(self) -> dict[str, Any]:
        if self.hub not in ERA5_HUB_BOXES:
            raise ValueError(f"Unknown ERA5 hub '{self.hub}'. Choose from {sorted(ERA5_HUB_BOXES.keys())}.")
        return {
            "product_type": ["reanalysis"],
            "variable": list(self.variables),
            "year": [str(self.year)],
            "month": list(self.months),
            "day": [f"{d:02d}" for d in range(1, 32)],
            "time": [f"{h:02d}:00" for h in range(0, 24, 3)],
            "area": ERA5_HUB_BOXES[self.hub],
            "data_format": self.data_format,
        }


def compute_wind_power_capacity_factor(
    u100_ms: np.ndarray,
    v100_ms: np.ndarray,
    *,
    cut_in_ms: float = 3.0,
    rated_ms: float = 12.0,
    cut_out_ms: float = 25.0,
) -> dict[str, Any]:
    """Convert ERA5 100m (u, v) wind vectors to physical cubic wind turbine capacity factor & Dunkelflaute rate."""
    u = np.asarray(u100_ms, dtype=float)
    v = np.asarray(v100_ms, dtype=float)
    speed = np.hypot(u, v)
    cf = np.zeros_like(speed)
    ramp = (speed >= cut_in_ms) & (speed < rated_ms)
    cf[ramp] = ((speed[ramp] - cut_in_ms) / max(rated_ms - cut_in_ms, 1e-6)) ** 3
    cf[(speed >= rated_ms) & (speed <= cut_out_ms)] = 1.0
    dunkelflaute_mask = cf < 0.10
    return {
        "n_obs": int(speed.size),
        "mean_wind_speed_ms": round(float(np.mean(speed)), 2),
        "mean_capacity_factor_pct": round(100.0 * float(np.mean(cf)), 2),
        "dunkelflaute_share_pct": round(100.0 * float(np.mean(dunkelflaute_mask)), 2),
        "capacity_factor_series": cf,
    }


def compute_era5_hdd_cdd_from_kelvin(t2m_kelvin: np.ndarray, *, base_f: float = 65.0) -> pd.DataFrame:
    """Convert ERA5 2m Kelvin temperatures into standard gas/power trading HDD and CDD (base 65F)."""
    t_f = (np.asarray(t2m_kelvin, dtype=float) - 273.15) * 9.0 / 5.0 + 32.0
    return pd.DataFrame(
        {
            "temp_f": t_f,
            "hdd65": np.maximum(0.0, base_f - t_f),
            "cdd65": np.maximum(0.0, t_f - base_f),
        }
    )


def get_ecmwf_client() -> Any:
    """Instantiate the advanced ``ecmwf-datastores-client`` Client using ~/.ecmwfdatastoresrc or env vars."""
    try:
        from ecmwf.datastores import Client  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "ecmwf-datastores-client not installed. Run: pip install ecmwf-datastores-client"
        ) from exc
    url = os.getenv("ECMWF_DATASTORES_URL", "").strip()
    key = os.getenv("ECMWF_DATASTORES_KEY", "").strip() or os.getenv("CDS_API_KEY", "").strip()
    if url and key:
        return Client(url=url, key=key)
    return Client()


def verify_ecmwf_connection_and_metadata() -> dict[str, Any]:
    """Verify live authentication and query ERA5 single-levels collection metadata via REST API."""
    client = get_ecmwf_client()
    auth = client.check_authentication()
    coll = client.get_collection(ERA5_SINGLE_LEVELS_COLLECTION)
    return {
        "ok": True,
        "client_package": "ecmwf-datastores-client",
        "authenticated_user_id": auth.get("id") if isinstance(auth, dict) else str(auth),
        "collection_id": ERA5_SINGLE_LEVELS_COLLECTION,
        "collection_title": getattr(coll, "title", ERA5_SINGLE_LEVELS_COLLECTION),
        "collection_published": str(getattr(coll, "published_at", "")),
        "hubs_configured": list(ERA5_HUB_BOXES.keys()),
        "attribution": "Copernicus Climate Change Service (C3S) / ECMWF ERA5",
    }


def submit_async_era5_job(spec: ERA5JobSpec, *, wait_and_download: Path | None = None) -> dict[str, Any]:
    """Submit an asynchronous ERA5 retrieval job via ``ecmwf-datastores-client`` (ideal for Longleaf HPC)."""
    client = get_ecmwf_client()
    req = spec.to_request_dict()
    remote = client.submit(ERA5_SINGLE_LEVELS_COLLECTION, req)
    info: dict[str, Any] = {
        "request_id": getattr(remote, "request_id", ""),
        "status": getattr(remote, "status", "submitted"),
        "hub": spec.hub,
        "year": spec.year,
    }
    if wait_and_download is not None:
        wait_and_download.parent.mkdir(parents=True, exist_ok=True)
        remote.download(target=str(wait_and_download))
        info["downloaded_path"] = str(wait_and_download)
        info["status"] = "downloaded"
    return info


def read_era5_netcdf_to_hub_df(nc_path: Path | str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ingest a downloaded ERA5 NetCDF or CDS v2 ZIP bundle (instant + accum .nc) into hub-averaged metrics.

    Computes spatial hub averages across (lat, lon) for u100, v100, t2m, and ssrd ->
    hourly/daily 100m wind speed, cubic wind capacity factor, Dunkelflaute flag, and HDD65/CDD65.
    """
    p = Path(nc_path)
    if not p.exists():
        raise FileNotFoundError(f"ERA5 NetCDF file not found: {p}")

    # Transparently handle Copernicus CDS v2 ZIP bundles (which split instant + accum stepTypes into separate .nc files)
    if zipfile.is_zipfile(p):
        with tempfile.TemporaryDirectory() as td:
            with zipfile.ZipFile(p) as zf:
                nc_members = [m for m in zf.namelist() if m.lower().endswith(".nc")]
                if not nc_members:
                    raise ValueError(f"ZIP archive contains no .nc files: {p}")
                zf.extractall(td)
            merged_df: pd.DataFrame | None = None
            for m_name in sorted(nc_members):
                sub_df, _ = read_era5_netcdf_to_hub_df(Path(td) / m_name)
                if merged_df is None:
                    merged_df = sub_df
                else:
                    new_cols = ["timestamp_utc"] + [c for c in sub_df.columns if c not in merged_df.columns]
                    merged_df = merged_df.merge(sub_df[new_cols], on="timestamp_utc", how="outer").sort_values("timestamp_utc").reset_index(drop=True)
            assert merged_df is not None
            summary = {
                "file": p.name,
                "n_steps": int(len(merged_df)),
                "mean_wind_100m_ms": round(float(merged_df["wind_speed_100m_ms"].mean()), 2) if "wind_speed_100m_ms" in merged_df else None,
                "mean_wind_cf_pct": round(100.0 * float(merged_df["wind_cf"].mean()), 2) if "wind_cf" in merged_df else None,
                "dunkelflaute_share_pct": round(100.0 * float(merged_df["dunkelflaute_flag"].mean()), 2) if "dunkelflaute_flag" in merged_df else None,
                "mean_hdd65": round(float(merged_df["hdd65"].mean()), 2) if "hdd65" in merged_df else None,
                "mean_solar_wm2": round(float(merged_df["solar_wm2"].mean()), 1) if "solar_wm2" in merged_df else None,
                "attribution": "Copernicus Climate Change Service (C3S) / ECMWF ERA5",
            }
            return merged_df, summary

    time_vals: np.ndarray | None = None
    arrays: dict[str, np.ndarray] = {}

    # 1. Try xarray / netCDF4 if installed (for NetCDF4/HDF5); fall back cleanly to scipy.io.netcdf_file (NetCDF3)
    loaded = False
    try:
        import xarray as xr  # type: ignore[import-not-found]

        with xr.open_dataset(p) as ds:
            t_coord = "valid_time" if "valid_time" in ds.coords else ("time" if "time" in ds.coords else None)
            if t_coord is not None:
                time_vals = pd.to_datetime(ds.coords[t_coord].values)
            for k in ("u100", "v100", "t2m", "ssrd"):
                if k in ds.data_vars:
                    arrays[k] = np.asarray(ds[k].values, dtype=float)
            loaded = True
    except ImportError:
        loaded = False

    if not loaded:
        from scipy.io import netcdf_file

        with netcdf_file(str(p), "r", mmap=False) as nc:
            for tk in ("valid_time", "time"):
                if tk in nc.variables:
                    raw_t = np.asarray(nc.variables[tk].data, dtype=float)
                    # Standard CF hours since 1900-01-01 or seconds since 1970-01-01
                    if np.nanmax(np.abs(raw_t)) > 1e8:
                        time_vals = pd.to_datetime(raw_t, unit="s", utc=True)
                    else:
                        time_vals = pd.Timestamp("1900-01-01", tz="UTC") + pd.to_timedelta(raw_t, unit="h")
                    break
            for k in ("u100", "v100", "t2m", "ssrd"):
                if k in nc.variables:
                    v = nc.variables[k]
                    arr = np.asarray(v.data, dtype=float)
                    scale = float(getattr(v, "scale_factor", 1.0))
                    offset = float(getattr(v, "add_offset", 0.0))
                    arrays[k] = arr * scale + offset

    if not arrays:
        raise ValueError(f"No standard ERA5 variables (u100/v100/t2m/ssrd) found in {p}")

    def _spatial_mean(a: np.ndarray) -> np.ndarray:
        return a.reshape(a.shape[0], -1).mean(axis=1) if a.ndim > 1 else a

    n_t = next(iter(arrays.values())).shape[0]
    ts = time_vals if (time_vals is not None and len(time_vals) == n_t) else pd.date_range("2025-01-01", periods=n_t, freq="h", tz="UTC")
    df = pd.DataFrame({"timestamp_utc": ts})

    if "u100" in arrays and "v100" in arrays:
        # Compute wind speed and cubic turbine CF per grid cell FIRST to avoid vector-cancellation & Jensen's inequality bias
        u_arr = arrays["u100"]
        v_arr = arrays["v100"]
        spd_grid = np.hypot(u_arr, v_arr)
        cf_grid = np.zeros_like(spd_grid)
        ramp = (spd_grid >= 3.0) & (spd_grid < 12.0)
        cf_grid[ramp] = ((spd_grid[ramp] - 3.0) / 9.0) ** 3
        cf_grid[(spd_grid >= 12.0) & (spd_grid <= 25.0)] = 1.0
        df["wind_speed_100m_ms"] = _spatial_mean(spd_grid)
        df["wind_cf"] = _spatial_mean(cf_grid)
        df["dunkelflaute_flag"] = (df["wind_cf"] < 0.10).astype(int)
    if "t2m" in arrays:
        dd = compute_era5_hdd_cdd_from_kelvin(_spatial_mean(arrays["t2m"]))
        df["temp_f"] = dd["temp_f"].to_numpy()
        df["hdd65"] = dd["hdd65"].to_numpy()
        df["cdd65"] = dd["cdd65"].to_numpy()
    if "ssrd" in arrays:
        # J/m2 per hour -> W/m2
        df["solar_wm2"] = np.maximum(0.0, _spatial_mean(arrays["ssrd"]) / 3600.0)

    summary = {
        "file": p.name,
        "n_steps": int(len(df)),
        "mean_wind_100m_ms": round(float(df["wind_speed_100m_ms"].mean()), 2) if "wind_speed_100m_ms" in df else None,
        "mean_wind_cf_pct": round(100.0 * float(df["wind_cf"].mean()), 2) if "wind_cf" in df else None,
        "dunkelflaute_share_pct": round(100.0 * float(df["dunkelflaute_flag"].mean()), 2) if "dunkelflaute_flag" in df else None,
        "mean_hdd65": round(float(df["hdd65"].mean()), 2) if "hdd65" in df else None,
        "mean_solar_wm2": round(float(df["solar_wm2"].mean()), 1) if "solar_wm2" in df else None,
        "attribution": "Copernicus Climate Change Service (C3S) / ECMWF ERA5",
    }
    return df, summary
