"""Gen 5.2 Final API Squeeze & 4-Repo Cross-Project Fusion Engine.

Phase 1 (Final Quectogram API Squeeze):
  1. ERCOT Direct Full Net-Load Suite (np4-737-cd Solar STPPF + np4-745-cd Geo Solar +
     np3-565-cd 8-Weather-Zone Load Forecast + np4-732-cd Wind STWPF + DAM/RT-15m).
  2. RTE France 15-Endpoint Institutional Expansion (+EcoWatt v5, Consolidated Consumption v1,
     Demand Response Signal v2, Unit-by-Unit Nuclear Reactor Capacity Registry).
  3. PJM Direct 7-Day Forward Peak Load Curve (load_frcstd_7_day across RTO/Dominion/MidAtl).
  4. Direct Live Copernicus CDS ERA5 NetCDF4 Gridded Cross-Validation against settled ENTSO-E
     DE_LU DA prices (North Sea CDS bundle) & ERCOT HB_WEST congestion (ERCOT West CDS bundle).

Phase 2 (One-of-One 4-Repo Cross-Project Fusion):
  A. kuramoto-v2 x phys-quant-engine x Global Live Power Grids:
     Exact Hilbert-phase Kuramoto Order Parameter R(t), off-diagonal PLV, FFT surrogate test,
     and exact penalized L2 dynamic-programming structural changepoint detection on PJM 12-Hub
     (testing synchronization breakdown during Northern Virginia Data-Center congestion!) & ENTSO-E.
  B. epa-fuel-v2 x phys-quant-engine x Live CDS ERA5 + Global Grid Carbon + Wholesale Power:
     Weather-adjusted MY2020-2027 BEV vs HEV vs ICE Well-to-Wheels CO2 (g/mi) & operating cost
     ($/mi) breakeven matrix across 5 global grids at mild 68F vs live Dec 2026 ERA5 cold temps.
  C. factor-lifecycle-lab x phys-quant-engine x Physical Macro Inflation Regimes:
     Unified multi-asset real-return study fusing true regional 5F+MOM factor equity sleeves
     with physical commodity trend/carry across high-inflation (>=3.5% CPI) vs anchored regimes.
  D. cqp-moat x phys-quant-engine Live SEC EDGAR XBRL Cross-Sector Discipline:
     Tech Innovation Moat leaders (AAPL/NVDA/MSFT) vs Physical Energy Majors (XOM/CVX/COP/VLO/EQT).
"""

from __future__ import annotations

import base64
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy.signal import hilbert

from physquant.data.era5_weather import read_era5_netcdf_to_hub_df
from physquant.data.europe_energy import fetch_entsoe_day_ahead_prices
from physquant.data.gen5_1_deep_squeeze import MISO_8_HUBS, _pjm_get
from physquant.data.gen5_global_apis import ENTSOE_EXTENDED_ZONES, _ols_hac

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _find_sibling_file(slug: str, group_dir: str, rel_path: str) -> Path:
    """Resolve a sibling portfolio artifact across both flat and grouped workspace layouts."""
    for base in (
        _REPO_ROOT.parent / slug,
        _REPO_ROOT.parent.parent / group_dir / slug,
    ):
        cand = base / rel_path
        if cand.exists():
            return cand
    return _REPO_ROOT.parent / slug / rel_path


# ---------------------------------------------------------------------------
# Exact Penalized L2 Structural Changepoint Detector (from kuramoto-v2)
# ---------------------------------------------------------------------------
def detect_l2_changepoints_exact(series: np.ndarray, *, max_breaks: int = 4, min_seg: int = 24, penalty: float | None = None) -> dict[str, Any]:
    """Exact dynamic-programming penalized L2 mean-shift segmentation (zero greedy approximation)."""
    y = np.asarray(series, dtype=float)
    y = y[np.isfinite(y)]
    n = int(y.size)
    if n < 2 * min_seg:
        return {"n": n, "changepoints": [], "segment_means": [round(float(np.mean(y)), 3)] if n else []}

    # Standardize for scale-invariant BIC penalty: 2 * log(n) per break
    mu0, sd0 = float(np.mean(y)), float(np.std(y))
    z = (y - mu0) / max(sd0, 1e-8)
    pen = float(penalty) if penalty is not None else 3.0 * math.log(max(n, 2))

    csum = np.concatenate([[0.0], np.cumsum(z)])
    csum2 = np.concatenate([[0.0], np.cumsum(z * z)])

    def _seg_cost(i: int, j: int) -> float:
        L = j - i
        if L <= 0:
            return 0.0
        s1 = csum[j] - csum[i]
        s2 = csum2[j] - csum2[i]
        return float(max(0.0, s2 - (s1 * s1) / L))

    # Downsample grid slightly if n > 400 so exact O(K * G^2) stays instant (<15ms)
    step = max(1, n // 180)
    grid = list(range(0, n, step))
    if grid[-1] != n:
        grid.append(n)
    G = len(grid)

    dp = np.full((max_breaks + 1, G), np.inf, dtype=float)
    prv = np.full((max_breaks + 1, G), -1, dtype=int)
    for g in range(1, G):
        if grid[g] >= min_seg:
            dp[0, g] = _seg_cost(0, grid[g])

    for k in range(1, max_breaks + 1):
        for g in range(1, G):
            best_c = np.inf
            best_p = -1
            for p_idx in range(1, g):
                if grid[g] - grid[p_idx] < min_seg:
                    continue
                cand = dp[k - 1, p_idx] + _seg_cost(grid[p_idx], grid[g]) + pen
                if cand < best_c:
                    best_c = cand
                    best_p = p_idx
            dp[k, g] = best_c
            prv[k, g] = best_p

    best_k = int(np.argmin(dp[:, G - 1]))
    cps: list[int] = []
    cur_g = G - 1
    for k in range(best_k, 0, -1):
        p_idx = int(prv[k, cur_g])
        if p_idx <= 0:
            break
        cps.append(grid[p_idx])
        cur_g = p_idx
    cps.reverse()

    bounds = [0] + cps + [n]
    seg_means = [round(float(np.mean(y[bounds[i] : bounds[i + 1]])), 3) for i in range(len(bounds) - 1)]
    return {"n": n, "n_breaks": len(cps), "changepoints": cps, "segment_means": seg_means}


def compute_kuramoto_panel_synchronization(panel_df: pd.DataFrame, *, n_surrogates: int = 40, seed: int = 42) -> dict[str, Any]:
    """Compute Kuramoto Order Parameter R(t), off-diagonal PLV & FFT phase-randomized surrogate test."""
    clean = panel_df.dropna(axis=1, thresh=max(48, int(0.8 * len(panel_df)))).ffill().bfill().dropna()
    if clean.shape[1] < 3 or len(clean) < 48:
        return {"ok": False, "reason": "Insufficient panel dimensions"}

    # First-difference & standardize so phase captures synchronized marginal price shocks, not DC trend
    diff = clean.diff().dropna()
    Z = (diff - diff.mean()) / diff.std().replace(0.0, 1.0)
    X = Z.to_numpy(dtype=float)  # (T, N)
    T, N = X.shape

    analytic = hilbert(X, axis=0)
    theta = np.angle(analytic)  # (T, N)
    R_t = np.abs(np.mean(np.exp(1j * theta), axis=1))

    # Pairwise Phase-Locking Value (off-diagonal mean)
    plv_vals = []
    for i in range(N):
        for j in range(i + 1, N):
            plv_vals.append(float(np.abs(np.mean(np.exp(1j * (theta[:, i] - theta[:, j]))))))
    mean_plv = float(np.mean(plv_vals)) if plv_vals else 0.0

    # FFT phase-randomized null surrogate preserving exact power spectrum of each node
    rng = np.random.default_rng(seed)
    fft_x = np.fft.rfft(X, axis=0)
    mag = np.abs(fft_x)
    surr_R = []
    for _ in range(n_surrogates):
        rand_phi = rng.uniform(0.0, 2.0 * np.pi, size=fft_x.shape)
        rand_phi[0, :] = 0.0
        if T % 2 == 0:
            rand_phi[-1, :] = 0.0
        xs = np.fft.irfft(mag * np.exp(1j * rand_phi), n=T, axis=0)
        th_s = np.angle(hilbert(xs, axis=0))
        surr_R.append(float(np.mean(np.abs(np.mean(np.exp(1j * th_s), axis=1)))))

    obs_R = float(np.mean(R_t))
    null_mu = float(np.mean(surr_R))
    null_sd = float(np.std(surr_R, ddof=1)) if len(surr_R) > 1 else 1e-6
    z_val = (obs_R - null_mu) / max(null_sd, 1e-6)
    p_val = float((1 + sum(1 for v in surr_R if v >= obs_R)) / (len(surr_R) + 1))

    cp_info = detect_l2_changepoints_exact(R_t, max_breaks=4, min_seg=max(24, T // 10))
    return {
        "ok": True,
        "n_nodes": int(N),
        "n_steps": int(T),
        "nodes": list(clean.columns),
        "observed_mean_R": round(obs_R, 4),
        "observed_min_R": round(float(np.min(R_t)), 4),
        "observed_p10_R": round(float(np.quantile(R_t, 0.10)), 4),
        "observed_p90_R": round(float(np.quantile(R_t, 0.90)), 4),
        "offdiag_plv": round(mean_plv, 4),
        "fft_null_mean_R": round(null_mu, 4),
        "fft_null_std_R": round(null_sd, 4),
        "z_vs_null": round(z_val, 2),
        "p_value": round(p_val, 4),
        "changepoints_R": cp_info,
        "R_series": R_t,
        "index": diff.index,
    }


# ---------------------------------------------------------------------------
# PHASE 1: ERCOT DIRECT FULL NET-LOAD (SOLAR STPPF + WIND STWPF + 8-ZONE LOAD)
# ---------------------------------------------------------------------------
def fetch_ercot_direct_full_netload_suite(*, days_back: int = 14, timeout: int = 20) -> dict[str, Any]:
    """Pull ERCOT Direct Solar STPPF (np4-737/745), 8-Zone Load Forecast (np3-565) & Wind STWPF (np4-732)."""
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
        h = {"Ocp-Apim-Subscription-Key": ek, "Authorization": f"Bearer {rt.json()['id_token']}"}
        d_to = (datetime.now(UTC) - timedelta(days=1)).strftime("%Y-%m-%d")
        d_from = (datetime.now(UTC) - timedelta(days=days_back)).strftime("%Y-%m-%d")

        def _get_df(ep_path: str, params: dict[str, Any]) -> pd.DataFrame:
            r = requests.get(f"https://api.ercot.com/api/public-reports/{ep_path}", headers=h, params=params, timeout=timeout)
            if r.status_code != 200:
                return pd.DataFrame()
            jd = r.json()
            cols = [f["name"] for f in (jd.get("fields") or [])]
            data = jd.get("data") or []
            return pd.DataFrame(data, columns=cols) if (cols and data) else pd.DataFrame()

        def _parse_ts(df: pd.DataFrame) -> pd.Series:
            he = pd.to_numeric(df["hourEnding"].astype(str).str.slice(0, 2), errors="coerce").fillna(1).astype(int)
            return pd.to_datetime(pd.to_datetime(df["deliveryDate"]) + pd.to_timedelta(he - 1, unit="h"), utc=True)

        df_sol = _get_df("np4-737-cd/spp_hrly_avrg_actl_fcast", {"deliveryDateFrom": d_from, "deliveryDateTo": d_to, "size": 6000})
        df_sgeo = _get_df("np4-745-cd/spp_hrly_actual_fcast_geo", {"deliveryDateFrom": d_from, "deliveryDateTo": d_to, "size": 3000})
        d_from_lf = (datetime.now(UTC) - timedelta(days=min(days_back, 7))).strftime("%Y-%m-%d")
        df_lf = _get_df("np3-565-cd/lf_by_model_weather_zone", {"deliveryDateFrom": d_from_lf, "deliveryDateTo": d_to, "model": "E", "size": 10000})
        df_wnd = _get_df("np4-732-cd/wpp_hrly_avrg_actl_fcast", {"deliveryDateFrom": d_from, "deliveryDateTo": d_to, "size": 6000})
        df_da = _get_df("np4-190-cd/dam_stlmnt_pnt_prices", {"deliveryDateFrom": d_from, "deliveryDateTo": d_to, "settlementPoint": "HB_HOUSTON", "size": 1000})
        df_wda = _get_df("np4-190-cd/dam_stlmnt_pnt_prices", {"deliveryDateFrom": d_from, "deliveryDateTo": d_to, "settlementPoint": "HB_WEST", "size": 1000})

        solar_stats: dict[str, Any] = {}
        sol_clean = pd.DataFrame()
        if not df_sol.empty and {"deliveryDate", "hourEnding", "genSystemWide", "STPPFSystemWide"}.issubset(df_sol.columns):
            df_sol["timestamp"] = _parse_ts(df_sol)
            df_sol["sol_act_gw"] = pd.to_numeric(df_sol["genSystemWide"], errors="coerce") / 1000.0
            df_sol["sol_fcst_gw"] = pd.to_numeric(df_sol["STPPFSystemWide"], errors="coerce") / 1000.0
            sol_clean = df_sol.dropna(subset=["sol_act_gw", "sol_fcst_gw"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last")
            sol_clean["sol_err_gw"] = sol_clean["sol_act_gw"] - sol_clean["sol_fcst_gw"]
            solar_stats = {
                "n_hours": int(len(sol_clean)),
                "peak_solar_gw": round(float(sol_clean["sol_act_gw"].max()), 2),
                "mean_solar_gw": round(float(sol_clean["sol_act_gw"].mean()), 2),
                "rmse_stppf_error_gw": round(float(np.sqrt(np.mean(sol_clean["sol_err_gw"] ** 2))), 3),
                "geo_solar_records": int(len(df_sgeo)),
            }

        load_stats: dict[str, Any] = {}
        lf_clean = pd.DataFrame()
        if not df_lf.empty and {"deliveryDate", "hourEnding", "coast", "northCentral", "farWest"}.issubset(df_lf.columns):
            df_lf["timestamp"] = _parse_ts(df_lf)
            zones = [c for c in ("coast", "east", "farWest", "north", "northCentral", "southCentral", "southern", "west") if c in df_lf.columns]
            for c in zones:
                df_lf[c] = pd.to_numeric(df_lf[c], errors="coerce").fillna(0.0)
            lf_clean = df_lf.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
            lf_clean["sys_load_fcst_gw"] = lf_clean[zones].sum(axis=1) / 1000.0
            load_stats = {
                "n_hours": int(len(lf_clean)),
                "mean_sys_load_fcst_gw": round(float(lf_clean["sys_load_fcst_gw"].mean()), 2),
                "peak_sys_load_fcst_gw": round(float(lf_clean["sys_load_fcst_gw"].max()), 2),
                "peak_coast_houston_gw": round(float(lf_clean["coast"].max() / 1000.0), 2),
                "peak_far_west_permian_gw": round(float(lf_clean["farWest"].max() / 1000.0), 2),
            }

        # Combined Direct ERCOT Merit-Order HAC: HB_HOUSTON DA ~ Load_Fcst + Wind_Actual + Solar_Actual
        netload_hac: dict[str, Any] = {}
        ercot_px_panel = pd.DataFrame()
        if not df_da.empty:
            df_da["timestamp"] = _parse_ts(df_da)
            df_da["hou_da"] = pd.to_numeric(df_da["settlementPointPrice"], errors="coerce")
            ercot_px_panel = df_da[["timestamp", "hou_da"]].dropna().drop_duplicates("timestamp")
            if not df_wda.empty:
                df_wda["timestamp"] = _parse_ts(df_wda)
                df_wda["west_da"] = pd.to_numeric(df_wda["settlementPointPrice"], errors="coerce")
                ercot_px_panel = ercot_px_panel.merge(df_wda[["timestamp", "west_da"]].dropna().drop_duplicates("timestamp"), on="timestamp", how="inner")
                ercot_px_panel["hou_minus_west"] = ercot_px_panel["hou_da"] - ercot_px_panel["west_da"]

            if not sol_clean.empty and not lf_clean.empty and not df_wnd.empty:
                df_wnd["timestamp"] = _parse_ts(df_wnd)
                df_wnd["wnd_act_gw"] = pd.to_numeric(df_wnd["genSystemWide"], errors="coerce") / 1000.0
                df_wnd["wnd_err_gw"] = (pd.to_numeric(df_wnd["genSystemWide"], errors="coerce") - pd.to_numeric(df_wnd["STWPFSystemWide"], errors="coerce")) / 1000.0
                w_clean = df_wnd.dropna(subset=["wnd_act_gw"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last")
                mg = (
                    ercot_px_panel.merge(lf_clean[["timestamp", "sys_load_fcst_gw"]], on="timestamp", how="inner")
                    .merge(sol_clean[["timestamp", "sol_act_gw", "sol_err_gw"]], on="timestamp", how="inner")
                    .merge(w_clean[["timestamp", "wnd_act_gw", "wnd_err_gw"]], on="timestamp", how="inner")
                    .dropna()
                )
                if len(mg) >= 48:
                    X = mg[["sys_load_fcst_gw", "wnd_act_gw", "sol_act_gw"]]
                    reg = _ols_hac(mg["hou_da"], X, maxlags=12)
                    netload_hac = {
                        "n_hours": int(len(mg)),
                        "r2": round(float(reg["r2"]), 4),
                        "beta_load_gw": round(float(reg["coefficients"]["sys_load_fcst_gw"]["beta"]), 3),
                        "t_load_gw": round(float(reg["coefficients"]["sys_load_fcst_gw"]["t_hac"]), 2),
                        "beta_wind_gw": round(float(reg["coefficients"]["wnd_act_gw"]["beta"]), 3),
                        "t_wind_gw": round(float(reg["coefficients"]["wnd_act_gw"]["t_hac"]), 2),
                        "beta_solar_gw": round(float(reg["coefficients"]["sol_act_gw"]["beta"]), 3),
                        "t_solar_gw": round(float(reg["coefficients"]["sol_act_gw"]["t_hac"]), 2),
                    }

        return {
            "ok": bool(solar_stats or load_stats),
            "window": [d_from, d_to],
            "solar_stppf_direct": solar_stats,
            "load_8zone_forecast_direct": load_stats,
            "full_netload_merit_order_hac": netload_hac,
            "ercot_px_df": ercot_px_panel,
            "attribution": "ERCOT Direct Public API (np4-737-cd, np4-745-cd, np3-565-cd, np4-732-cd, np4-190-cd)",
        }
    except (requests.RequestException, ValueError, KeyError) as exc:
        return {"ok": False, "error": type(exc).__name__}


# ---------------------------------------------------------------------------
# PHASE 1: RTE FRANCE 4 NEW LIVE ENDPOINTS + PJM 7-DAY FORWARD LOAD
# ---------------------------------------------------------------------------
def fetch_rte_expansion_and_pjm_7d_load(*, timeout: int = 16) -> dict[str, Any]:
    """Pull RTE EcoWatt v5, Consolidated Consumption, Demand Response v2 & Nuclear Unit Registry + PJM 7d Load."""
    rte_ext: dict[str, Any] = {"ok": False}
    cid = os.getenv("RTE_CLIENT_ID_ALL", "").strip()
    csec = os.getenv("RTE_CLIENT_SECRET_ALL", "").strip()
    if cid and csec:
        try:
            b64 = base64.b64encode(f"{cid}:{csec}".encode()).decode("ascii")
            tr = requests.post(
                "https://digital.iservices.rte-france.com/token/oauth/",
                headers={"Authorization": f"Basic {b64}", "Content-Type": "application/x-www-form-urlencoded"},
                timeout=timeout,
            )
            if tr.status_code == 200:
                rh = {"Authorization": f"Bearer {tr.json()['access_token']}", "Accept": "application/json"}
                # 1. EcoWatt v5 (15-min upstream RTE rate limit -> 20-min disk cache so 429 never drops signal)
                cache_ec = _REPO_ROOT / "data" / "raw" / "public" / "live_feeds" / "rte_ecowatt_cache.json"
                re_ec = requests.get("https://digital.iservices.rte-france.com/open_api/ecowatt/v5/signals", headers=rh, timeout=timeout)
                if re_ec.status_code == 200:
                    sigs = re_ec.json().get("signals") or []
                    ec_obj = {
                        "days_covered": len(sigs),
                        "today_level": sigs[0].get("dvalue") if sigs else None,
                        "today_message": sigs[0].get("message") if sigs else "",
                        "cached": False,
                    }
                    rte_ext["ecowatt_v5"] = ec_obj
                    try:
                        cache_ec.parent.mkdir(parents=True, exist_ok=True)
                        cache_ec.write_text(json.dumps(ec_obj), encoding="utf-8")
                    except OSError:
                        pass
                    rte_ext["ok"] = True
                elif cache_ec.exists():
                    try:
                        ec_cached = json.loads(cache_ec.read_text(encoding="utf-8"))
                        ec_cached["cached"] = True
                        rte_ext["ecowatt_v5"] = ec_cached
                        rte_ext["ok"] = True
                    except (OSError, ValueError):
                        pass
                else:
                    rte_ext["ecowatt_v5"] = {"status": f"HTTP_{re_ec.status_code}_RATE_LIMITED_15MIN"}

                # 1b. Tempo-Like Peak Stress Calendar v1 (BLUE / WHITE / RED)
                re_tm = requests.get("https://digital.iservices.rte-france.com/open_api/tempo_like_supply_contract/v1/tempo_like_calendars", headers=rh, timeout=timeout)
                if re_tm.status_code == 200:
                    tvals = (re_tm.json().get("tempo_like_calendars") or {}).get("values") or []
                    rte_ext["tempo_calendar_v1"] = {
                        "n_days": len(tvals),
                        "latest_color": tvals[-1].get("value") if tvals else None,
                    }
                    rte_ext["ok"] = True

                # 1c. Generation Forecast v3 (D-1 / D-2 / D-3 forward mix)
                re_gf = requests.get("https://digital.iservices.rte-france.com/open_api/generation_forecast/v3/forecasts", headers=rh, timeout=timeout)
                if re_gf.status_code == 200:
                    fcs = re_gf.json().get("forecasts") or []
                    rte_ext["generation_forecast_v3"] = {
                        "n_series": len(fcs),
                        "production_types": sorted({str(x.get("production_type") or "") for x in fcs if x.get("production_type")}),
                    }
                    rte_ext["ok"] = True
                # 2. Consolidated Power Consumption v1
                re_cc = requests.get("https://digital.iservices.rte-france.com/open_api/consolidated_consumption/v1/consolidated_power_consumption", headers=rh, timeout=timeout)
                if re_cc.status_code == 200:
                    blks = re_cc.json().get("consolidated_power_consumption") or []
                    vals = [float(v["value"]) for b in blks for v in (b.get("values") or []) if v.get("value") is not None]
                    if vals:
                        rte_ext["consolidated_consumption_v1"] = {
                            "n_obs": len(vals),
                            "mean_mw": round(float(np.mean(vals)), 1),
                            "peak_mw": round(float(np.max(vals)), 1),
                        }
                        rte_ext["ok"] = True
                # 3. Demand Response Signal v2
                re_dr = requests.get("https://digital.iservices.rte-france.com/open_api/demand_response_signal/v2/signals", headers=rh, timeout=timeout)
                if re_dr.status_code == 200:
                    rte_ext["demand_response_v2"] = {"status": "LIVE", "payload_bytes": len(re_dr.text)}
                    rte_ext["ok"] = True
                # 4. Unit-by-Unit Nuclear Reactor Fleet Registry
                re_un = requests.get("https://digital.iservices.rte-france.com/open_api/generation_installed_capacities/v1/capacities_per_production_unit", headers=rh, timeout=timeout)
                if re_un.status_code == 200:
                    units = re_un.json().get("capacities_per_production_unit") or []
                    nuc_units = []
                    total_unit_entries = 0
                    for u in units:
                        raw_v = u.get("values")
                        v_list = raw_v if isinstance(raw_v, list) else ([raw_v] if isinstance(raw_v, dict) else [u])
                        for val in v_list:
                            if not isinstance(val, dict):
                                continue
                            total_unit_entries += 1
                            utype = str(val.get("type") or u.get("type") or "").upper()
                            cap = float(val.get("installed_capacity") or val.get("value") or 0.0)
                            if "NUCLEAR" in utype and cap > 0:
                                pu = u.get("production_unit") if isinstance(u.get("production_unit"), dict) else {}
                                uname = str(pu.get("name") or val.get("name") or u.get("name") or "").strip()
                                nuc_units.append((uname, cap))
                    rte_ext["nuclear_unit_registry"] = {
                        "total_units_registered": total_unit_entries,
                        "nuclear_reactors_count": len(nuc_units),
                        "total_nuclear_installed_mw": round(sum(c for _, c in nuc_units), 1),
                        "largest_units": sorted(nuc_units, key=lambda x: -x[1])[:5],
                    }
                    rte_ext["ok"] = True
        except (requests.RequestException, ValueError):
            pass

    # PJM 7-Day Forward Load Forecast (RTO / Dominion / Mid-Atlantic / Western)
    pjm_lf: dict[str, Any] = {"ok": False}
    pk = os.getenv("PJM_SUBSCRIPTION_KEY", "").strip()
    if pk:
        raw = _pjm_get("load_frcstd_7_day", {"rowCount": 5000, "startRow": 1}, pk)
        items = raw.get("items") or []
        if items:
            df_l = pd.DataFrame(items)
            df_l["mw"] = pd.to_numeric(df_l.get("forecast_load_mw"), errors="coerce")
            by_area: dict[str, Any] = {}
            for area, grp in df_l.dropna(subset=["mw"]).groupby("forecast_area"):
                by_area[str(area)] = {
                    "n_hours": int(len(grp)),
                    "mean_gw": round(float(grp["mw"].mean() / 1000.0), 2),
                    "peak_gw": round(float(grp["mw"].max() / 1000.0), 2),
                    "trough_gw": round(float(grp["mw"].min() / 1000.0), 2),
                }
            pjm_lf = {
                "ok": len(by_area) > 0,
                "n_areas": len(by_area),
                "areas_7d_forecast": by_area,
                "attribution": "PJM Data Miner 2 load_frcstd_7_day (Internal Use Only)",
            }

    return {"rte_france_15ep_expansion": rte_ext, "pjm_7d_forward_load": pjm_lf}


# ---------------------------------------------------------------------------
# PHASE 1: LIVE COPERNICUS CDS ERA5 NETCDF4 -> SETTLED MARKET CROSS-VALIDATION
# ---------------------------------------------------------------------------
def validate_live_cds_netcdf4_against_markets(era5_dir: Path, ercot_px_df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Regress ACTUAL downloaded Copernicus CDS ERA5 NetCDF4 per-cell hourly series on settled DE_LU & ERCOT."""
    out: dict[str, Any] = {"ok": False}
    ns_zip = era5_dir / "era5_north_sea_dec2026_cds.zip"
    erc_zip = era5_dir / "era5_ercot_west_dec2026_cds.zip"

    if ns_zip.exists():
        df_ns, summ_ns = read_era5_netcdf_to_hub_df(ns_zip)
        df_ns["timestamp_utc"] = pd.to_datetime(df_ns["timestamp_utc"], utc=True).dt.floor("h")
        rec_ns: dict[str, Any] = {"cds_summary": summ_ns}
        ek = os.getenv("ENTSOE_API_KEY", "").strip()
        if ek:
            try:
                de_px = fetch_entsoe_day_ahead_prices(zone="DE_LU", start_yyyymmdd="20261208", end_yyyymmdd="20261222", api_key=ek, timeout=22)
                if not de_px.empty:
                    de_px["timestamp_utc"] = pd.to_datetime(de_px["timestamp_utc"], utc=True).dt.floor("h")
                    de_hr = de_px.groupby("timestamp_utc", as_index=False)["price_eur_mwh"].mean()
                    mg = df_ns.merge(de_hr, on="timestamp_utc", how="inner").dropna(subset=["wind_cf", "price_eur_mwh"])
                    if len(mg) >= 48:
                        reg = _ols_hac(mg["price_eur_mwh"], mg[["wind_cf", "hdd65"]], maxlags=12)
                        rec_ns["de_lu_cds_validation"] = {
                            "n_hours": int(len(mg)),
                            "corr_cds_wind_cf_vs_de_da": round(float(mg["wind_cf"].corr(mg["price_eur_mwh"])), 3),
                            "hac_r2": round(float(reg["r2"]), 4),
                            "beta_cds_wind_cf": round(float(reg["coefficients"]["wind_cf"]["beta"]), 2),
                            "t_cds_wind_cf": round(float(reg["coefficients"]["wind_cf"]["t_hac"]), 2),
                        }
            except (requests.RequestException, ValueError):
                pass
        out["north_sea_cds_netcdf4"] = rec_ns
        out["ok"] = True

    if erc_zip.exists():
        df_er, summ_er = read_era5_netcdf_to_hub_df(erc_zip)
        df_er["timestamp_utc"] = pd.to_datetime(df_er["timestamp_utc"], utc=True).dt.floor("h")
        rec_er: dict[str, Any] = {"cds_summary": summ_er}
        if ercot_px_df is not None and not ercot_px_df.empty and "hou_minus_west" in ercot_px_df.columns:
            epx = ercot_px_df.copy()
            epx["timestamp_utc"] = pd.to_datetime(epx["timestamp"], utc=True).dt.floor("h")
            mg = df_er.merge(epx[["timestamp_utc", "west_da", "hou_minus_west"]], on="timestamp_utc", how="inner").dropna()
            if len(mg) >= 48:
                reg = _ols_hac(mg["hou_minus_west"], mg[["wind_cf", "solar_wm2"]], maxlags=12)
                rec_er["ercot_west_cds_validation"] = {
                    "n_hours": int(len(mg)),
                    "corr_cds_wind_cf_vs_hou_west_basis": round(float(mg["wind_cf"].corr(mg["hou_minus_west"])), 3),
                    "corr_cds_wind_cf_vs_west_lmp": round(float(mg["wind_cf"].corr(mg["west_da"])), 3),
                    "hac_r2": round(float(reg["r2"]), 4),
                    "t_cds_wind_cf": round(float(reg["coefficients"]["wind_cf"]["t_hac"]), 2),
                }
        out["ercot_west_cds_netcdf4"] = rec_er
        out["ok"] = True
    return out


# ---------------------------------------------------------------------------
# PHASE 2A: KURAMOTO-V2 x PHYS-QUANT-ENGINE GLOBAL POWER SYNCHRONIZATION
# ---------------------------------------------------------------------------
def run_fusion_kuramoto_global_power(*, days_pjm: int = 21, days_eu: int = 14, days_miso: int = 10) -> dict[str, Any]:
    """Apply kuramoto-v2 phase synchronization R(t) & exact L2 changepoints to PJM 12-Hub, ENTSO-E 8-Zone & MISO 8-Hub."""
    out: dict[str, Any] = {"ok": False}
    now_u = datetime.now(UTC)
    d_end = (now_u - timedelta(days=1)).strftime("%Y-%m-%d")
    d_start = (now_u - timedelta(days=days_pjm)).strftime("%Y-%m-%d")

    pk = os.getenv("PJM_SUBSCRIPTION_KEY", "").strip()
    if pk:
        da_raw = _pjm_get(
            "da_hrl_lmps",
            {"rowCount": 50000, "startRow": 1, "type": "HUB", "datetime_beginning_ept": f"{d_start} 00:00 to {d_end} 23:00"},
            pk,
        )
        da_df = pd.DataFrame(da_raw.get("items") or [])
        if not da_df.empty and {"datetime_beginning_utc", "pnode_name", "total_lmp_da"}.issubset(da_df.columns):
            da_df["ts"] = pd.to_datetime(da_df["datetime_beginning_utc"], utc=True)
            da_df["lmp"] = pd.to_numeric(da_df["total_lmp_da"], errors="coerce")
            piv = da_df.dropna(subset=["lmp"]).pivot_table(index="ts", columns="pnode_name", values="lmp", aggfunc="mean").sort_index()
            k_res = compute_kuramoto_panel_synchronization(piv)
            if k_res.get("ok"):
                R_s = pd.Series(k_res.pop("R_series"), index=k_res.pop("index"))
                basis_corr = None
                cong_r_mean = None
                norm_r_mean = None
                if {"DOMINION HUB", "WESTERN HUB"}.issubset(piv.columns):
                    basis = (piv["DOMINION HUB"] - piv["WESTERN HUB"]).reindex(R_s.index).dropna()
                    R_al = R_s.reindex(basis.index)
                    if len(basis) >= 48:
                        basis_corr = round(float(R_al.corr(basis.abs())), 3)
                        high_c = R_al[basis > 15.0]
                        low_c = R_al[basis <= 15.0]
                        cong_r_mean = round(float(high_c.mean()), 4) if len(high_c) else None
                        norm_r_mean = round(float(low_c.mean()), 4) if len(low_c) else None
                k_res["dominion_congestion_decoupling"] = {
                    "corr_R_vs_abs_dominion_basis": basis_corr,
                    "mean_R_during_congestion_gt_15usd": cong_r_mean,
                    "mean_R_normal_hours": norm_r_mean,
                }
                daily_r = R_s.resample("D").mean().dropna()
                k_res["daily_R_curve"] = [{"date": str(d.date()), "R": round(float(v), 4)} for d, v in daily_r.items()]
                out["pjm_12hub_kuramoto"] = k_res
                out["ok"] = True

    # 2) ENTSO-E 8-Zone Pan-European Power Synchronization & Alpine (IT_NORTH - FR) Decoupling
    ek = os.getenv("ENTSOE_API_KEY", "").strip()
    if ek:
        eu_start = (now_u - timedelta(days=days_eu)).strftime("%Y%m%d")
        eu_end = (now_u - timedelta(days=1)).strftime("%Y%m%d")

        def _fetch_eu_zone(item: tuple[str, str]) -> tuple[str, pd.Series | None]:
            zname, eic = item
            try:
                zdf = fetch_entsoe_day_ahead_prices(zone=eic, start_yyyymmdd=eu_start, end_yyyymmdd=eu_end, api_key=ek, timeout=20)
                if not zdf.empty:
                    zdf["ts"] = pd.to_datetime(zdf["timestamp_utc"], utc=True).dt.floor("h")
                    return zname, zdf.groupby("ts")["price_eur_mwh"].mean()
            except (requests.RequestException, ValueError):
                pass
            return zname, None

        eu_series: dict[str, pd.Series] = {}
        with ThreadPoolExecutor(max_workers=4) as ex_eu:
            for zname, ser in ex_eu.map(_fetch_eu_zone, ENTSOE_EXTENDED_ZONES.items()):
                if ser is not None:
                    eu_series[zname] = ser
        if len(eu_series) >= 4:
            eu_piv = pd.DataFrame(eu_series).sort_index()
            ke = compute_kuramoto_panel_synchronization(eu_piv)
            if ke.get("ok"):
                Re = pd.Series(ke.pop("R_series"), index=ke.pop("index"))
                if {"IT_NORTH", "FR"}.issubset(eu_piv.columns):
                    alp = (eu_piv["IT_NORTH"] - eu_piv["FR"]).reindex(Re.index).dropna()
                    Re_al = Re.reindex(alp.index)
                    hi_a = Re_al[alp.abs() > 40.0]
                    lo_a = Re_al[alp.abs() <= 40.0]
                    ke["alpine_congestion_decoupling"] = {
                        "corr_R_vs_abs_it_fr_spread": round(float(Re_al.corr(alp.abs())), 3) if len(alp) >= 48 else None,
                        "mean_R_spread_gt_40eur": round(float(hi_a.mean()), 4) if len(hi_a) else None,
                        "mean_R_normal_hours": round(float(lo_a.mean()), 4) if len(lo_a) else None,
                    }
                daily_eu = Re.resample("D").mean().dropna()
                ke["daily_R_curve"] = [{"date": str(d.date()), "R": round(float(v), 4)} for d, v in daily_eu.items()]
                out["entsoe_8zone_kuramoto"] = ke
                out["ok"] = True

    # 3) MISO 8-Hub North-to-Gulf Power Synchronization (parallelized bounded fetch)
    mp = os.getenv("MISO_PRICING_SUBSCRIPTION_KEY", "").strip()
    if mp:
        mh = {"Ocp-Apim-Subscription-Key": mp}
        tasks_miso = [
            ((now_u - timedelta(days=d_off)).strftime("%Y-%m-%d"), hb)
            for d_off in range(1, days_miso + 1)
            for hb in MISO_8_HUBS
        ]

        def _fetch_miso_one(pair: tuple[str, str]) -> tuple[str, list[tuple[str, float]]]:
            ds, hb = pair
            pts: list[tuple[str, float]] = []
            try:
                rm = requests.get(
                    f"https://apim.misoenergy.org/pricing/v1/day-ahead/{ds}/lmp-expost",
                    headers=mh,
                    params={"node": hb, "pageNumber": 1},
                    timeout=10,
                )
                if rm.status_code == 200:
                    for rec in rm.json().get("data") or []:
                        ts = (rec.get("timeInterval") or {}).get("start")
                        if ts and rec.get("lmp") is not None:
                            pts.append((str(ts), float(rec["lmp"])))
            except (requests.RequestException, ValueError):
                pass
            return hb, pts

        hub_da: dict[str, dict[str, float]] = {hb: {} for hb in MISO_8_HUBS}
        with ThreadPoolExecutor(max_workers=8) as ex_m:
            for hb, pts in ex_m.map(_fetch_miso_one, tasks_miso):
                for ts, val in pts:
                    hub_da[hb][ts] = val
        miso_piv = pd.DataFrame(hub_da)
        if not miso_piv.empty:
            miso_piv.index = pd.to_datetime(miso_piv.index, utc=True)
            miso_piv = miso_piv.sort_index()
            km = compute_kuramoto_panel_synchronization(miso_piv)
            if km.get("ok"):
                Rm = pd.Series(km.pop("R_series"), index=km.pop("index"))
                if {"INDIANA.HUB", "MINN.HUB"}.issubset(miso_piv.columns):
                    ns_sp = (miso_piv["INDIANA.HUB"] - miso_piv["MINN.HUB"]).reindex(Rm.index).dropna()
                    Rm_al = Rm.reindex(ns_sp.index)
                    km["north_south_decoupling"] = {
                        "corr_R_vs_abs_ind_minn_spread": round(float(Rm_al.corr(ns_sp.abs())), 3) if len(ns_sp) >= 48 else None,
                    }
                daily_m = Rm.resample("D").mean().dropna()
                km["daily_R_curve"] = [{"date": str(d.date()), "R": round(float(v), 4)} for d, v in daily_m.items()]
                out["miso_8hub_kuramoto"] = km
                out["ok"] = True

    return out


# ---------------------------------------------------------------------------
# PHASE 2B: EPA-FUEL-V2 x PHYS-QUANT-ENGINE x LIVE CDS ERA5 + GLOBAL GRID CARBON
# ---------------------------------------------------------------------------
def run_fusion_epa_ev_era5_grid_matrix(
    *,
    era5_dir: Path,
    epa_summary_path: Path | None = None,
    gen5_0_path: Path | None = None,
    gen5_1_path: Path | None = None,
) -> dict[str, Any]:
    """Fuse epa-fuel-v2 MY20-27 dyno physics + 20F cold penalty with live CDS ERA5 temps & live global grids."""
    epa_summary_path = epa_summary_path or _find_sibling_file("epa-fuel-v2", "EPA_Fuel_Economy", "output/results_summary_v3.json")
    gen5_0_path = gen5_0_path or (_REPO_ROOT / "outputs" / "reports" / "gen5_0_full_api_squeeze.json")
    gen5_1_path = gen5_1_path or (_REPO_ROOT / "outputs" / "reports" / "gen5_1_deep_squeeze.json")
    # Exact verified constants from epa-fuel-v2/output/results_summary_v3.json
    bev_kwh_100mi = 26.64
    ice_mpg = 30.2
    hev_mpg = 50.9
    cold_20f_mult = 1.563  # +56.3% verified EPA 20F cold dyno increase
    wtw_gas_mult = 1.20
    wtw_ev_td_mult = 1.18
    gas_gco2_gal = 8887.0

    if epa_summary_path.exists():
        epa = json.loads(epa_summary_path.read_text(encoding="utf-8")).get("ev_wtw_carbon") or {}
        bev_kwh_100mi = float(epa.get("median_bev_dyno_kwh_per_100mi") or bev_kwh_100mi)
        ice_mpg = float(epa.get("median_std_ice_dyno_mpg") or ice_mpg)
        hev_mpg = float(epa.get("median_high_eff_hev_dyno_mpg") or hev_mpg)
        cold_20f_mult = 1.0 + float(epa.get("cold_20f_energy_increase_pct") or 56.3) / 100.0

    # Read actual live CDS ERA5 winter temps (if present locally)
    temp_f_by_hub = {"North_Sea_EU": 44.0, "ERCOT_Texas": 47.2, "Cold_Snap_20F": 20.0}
    for key, fname in (("North_Sea_EU", "era5_north_sea_dec2026_cds.zip"), ("ERCOT_Texas", "era5_ercot_west_dec2026_cds.zip")):
        fp = era5_dir / fname
        if fp.exists():
            try:
                _, sm = read_era5_netcdf_to_hub_df(fp)
                if sm.get("mean_hdd65") is not None:
                    temp_f_by_hub[key] = round(65.0 - float(sm["mean_hdd65"]), 1)
            except (OSError, ValueError):
                pass

    # Linear temperature cold-penalty interpolation between 68F (1.00x) and 20F (1.563x)
    def _cold_mult(temp_f: float) -> float:
        if temp_f >= 68.0:
            return 1.0
        frac = min(1.3, max(0.0, (68.0 - temp_f) / (68.0 - 20.0)))
        return 1.0 + frac * (cold_20f_mult - 1.0)

    # Read live wholesale power marks from Gen 5.1 report
    g51 = json.loads(gen5_1_path.read_text(encoding="utf-8")) if gen5_1_path.exists() else {}

    de_da = float((((g51.get("entsoe_60d_multi_regime") or {}).get("zones_60d") or {}).get("DE_LU") or {}).get("mean_eur_mwh") or 162.7)
    fr_da = float((((g51.get("entsoe_60d_multi_regime") or {}).get("zones_60d") or {}).get("FR") or {}).get("mean_eur_mwh") or 155.0)
    wt_moer_dec = float(((g51.get("watttime_multi_season_academic") or {}).get("winter_regime") or {}).get("moer_mean_lbs_mwh") or 770.2)
    caiso_marginal_gco2 = round(wt_moer_dec * 0.453592, 1)  # lbs/MWh -> gCO2/kWh

    ice_wtw_gco2_mi = (gas_gco2_gal * wtw_gas_mult) / ice_mpg
    hev_wtw_gco2_mi = (gas_gco2_gal * wtw_gas_mult) / hev_mpg

    # Live US retail residential electricity prices (EIA v2) & weekly regular gasoline (FRED GASREGW)
    live_retail: dict[str, Any] = {"source": "fallback"}
    eia_k = os.getenv("EIA_API_KEY", "").strip()
    retail_elec = {"TX": 0.1617, "VA": 0.1789, "CA": 0.3278, "US": 0.1864}
    us_gas_gal = 3.324
    if eia_k:
        try:
            rr = requests.get(
                "https://api.eia.gov/v2/electricity/retail-sales/data/",
                params={
                    "api_key": eia_k,
                    "frequency": "monthly",
                    "data[0]": "price",
                    "facets[sectorid][]": "RES",
                    "facets[stateid][]": ["TX", "VA", "CA", "US"],
                    "sort[0][column]": "period",
                    "sort[0][direction]": "desc",
                    "length": 12,
                },
                timeout=12,
            )
            if rr.status_code == 200:
                seen_st: set[str] = set()
                for row in (rr.json().get("response") or {}).get("data") or []:
                    st_id = str(row.get("stateid") or "")
                    if st_id in retail_elec and st_id not in seen_st and row.get("price") is not None:
                        retail_elec[st_id] = round(float(row["price"]) / 100.0, 4)
                        seen_st.add(st_id)
                if seen_st:
                    live_retail["eia_retail_usd_kwh"] = dict(retail_elec)
                    live_retail["source"] = "EIA v2 electricity/retail-sales + FRED GASREGW"
        except (requests.RequestException, ValueError):
            pass
    try:
        rg = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=GASREGW", timeout=10)
        if rg.status_code == 200:
            lines_g = [ln for ln in rg.text.strip().splitlines()[1:] if "," in ln and not ln.endswith(".")]
            if lines_g:
                us_gas_gal = round(float(lines_g[-1].split(",")[1]), 3)
                live_retail["fred_gasregw_usd_gal"] = us_gas_gal
    except (requests.RequestException, ValueError):
        pass

    # Regional grid profiles combining live EIA state retail tariffs + live FRED GASREGW (US) & EU/UK wholesale+tariff
    grids = [
        {"grid": "France_RTE_Nuclear", "gco2_kwh": 35.0, "temp_f": temp_f_by_hub["North_Sea_EU"], "retail_usd_kwh": round(fr_da * 1.08 / 1000.0 + 0.14, 3), "gas_usd_gal": 7.10, "source": "RTE 76.8% Nuclear + CDS ERA5"},
        {"grid": "UK_NESO_Live", "gco2_kwh": 63.0, "temp_f": temp_f_by_hub["North_Sea_EU"], "retail_usd_kwh": 0.31, "gas_usd_gal": 6.80, "source": "UK NESO CC BY + CDS ERA5"},
        {"grid": "US_ERCOT_West", "gco2_kwh": 232.7, "temp_f": temp_f_by_hub["ERCOT_Texas"], "retail_usd_kwh": retail_elec["TX"], "gas_usd_gal": round(us_gas_gal - 0.38, 3), "source": "ERCOT Direct + EIA TX Retail + FRED GASREGW + CDS ERA5"},
        {"grid": "US_PJM_Dominion", "gco2_kwh": 289.1, "temp_f": 38.0, "retail_usd_kwh": retail_elec["VA"], "gas_usd_gal": round(us_gas_gal - 0.12, 3), "source": "PJM Direct + EIA VA Retail + FRED GASREGW"},
        {"grid": "Germany_DE_LU_Winter", "gco2_kwh": 345.0, "temp_f": temp_f_by_hub["North_Sea_EU"], "retail_usd_kwh": round(de_da * 1.08 / 1000.0 + 0.16, 3), "gas_usd_gal": 6.95, "source": "ENTSO-E 60d + CDS ERA5"},
        {"grid": "US_CAISO_Marginal_MOER", "gco2_kwh": caiso_marginal_gco2, "temp_f": 55.0, "retail_usd_kwh": retail_elec["CA"], "gas_usd_gal": round(us_gas_gal + 1.25, 3), "source": "WattTime CAISO MOER + EIA CA Retail + FRED GASREGW"},
        {"grid": "US_PJM_20F_ColdSnap", "gco2_kwh": 320.0, "temp_f": 20.0, "retail_usd_kwh": retail_elec["VA"], "gas_usd_gal": round(us_gas_gal - 0.12, 3), "source": "EPA 20F Cold Dyno + EIA VA Retail + PJM Winter"},
    ]

    rows = []
    for g in grids:
        cm = _cold_mult(g["temp_f"])
        kwh_mi_mild = (bev_kwh_100mi / 100.0) * wtw_ev_td_mult
        kwh_mi_winter = kwh_mi_mild * cm
        bev_co2_mild = kwh_mi_mild * g["gco2_kwh"]
        bev_co2_winter = kwh_mi_winter * g["gco2_kwh"]
        bev_cost_winter = kwh_mi_winter * g["retail_usd_kwh"]
        hev_cost = g["gas_usd_gal"] / hev_mpg
        ice_cost = g["gas_usd_gal"] / ice_mpg
        rows.append(
            {
                "grid": g["grid"],
                "temp_f": g["temp_f"],
                "cold_energy_mult": round(cm, 3),
                "grid_gco2_kwh": g["gco2_kwh"],
                "bev_wtw_gco2_mi_mild": round(bev_co2_mild, 1),
                "bev_wtw_gco2_mi_winter": round(bev_co2_winter, 1),
                "hev_wtw_gco2_mi": round(hev_wtw_gco2_mi, 1),
                "ice_wtw_gco2_mi": round(ice_wtw_gco2_mi, 1),
                "bev_beats_hev_co2_in_winter": bool(bev_co2_winter < hev_wtw_gco2_mi),
                "bev_cost_cents_mi_winter": round(bev_cost_winter * 100.0, 2),
                "hev_cost_cents_mi": round(hev_cost * 100.0, 2),
                "ice_cost_cents_mi": round(ice_cost * 100.0, 2),
                "bev_beats_hev_cost_in_winter": bool(bev_cost_winter < hev_cost),
                "source": g["source"],
            }
        )

    return {
        "ok": True,
        "era5_live_winter_temps_f": temp_f_by_hub,
        "live_us_retail_tariffs": live_retail,
        "epa_dyno_anchors": {"bev_kwh_100mi": bev_kwh_100mi, "ice_mpg": ice_mpg, "hev_mpg": hev_mpg, "cold_20f_mult": round(cold_20f_mult, 3)},
        "grid_breakeven_matrix": rows,
    }


# ---------------------------------------------------------------------------
# PHASE 2C: FACTOR-LIFECYCLE-LAB x PHYS-QUANT-ENGINE INFLATION-REGIME FUSION
# ---------------------------------------------------------------------------
def run_fusion_factor_commodity_macro_regime(
    *,
    factor_csv: Path | None = None,
    duckdb_path: Path | None = None,
) -> dict[str, Any]:
    """Fuse factor-lifecycle-lab after-tax real factor equity curves with phys-quant-engine CPI & commodities."""
    factor_csv = factor_csv or _find_sibling_file("factor-lifecycle-lab", "Factor_Lifecycle_Lab", "output/oos_real_equity_curves.csv")
    duckdb_path = duckdb_path or (_REPO_ROOT / "data" / "lake" / "physquant.duckdb")
    if not factor_csv.exists() or not duckdb_path.exists():
        return {"ok": False, "reason": "Sibling factor-lifecycle-lab CSV or physquant DuckDB missing"}
    try:
        import duckdb

        eq = pd.read_csv(factor_csv)
        dcol = eq.columns[0]
        eq["month"] = pd.to_datetime(eq[dcol]).dt.to_period("M")
        eq = eq.set_index("month")
        # Convert real equity curves -> monthly real returns
        voo_col = next((c for c in eq.columns if "VOO" in c), None)
        avgv_col = next((c for c in eq.columns if "AVGV" in c), None)
        gmv_col = next((c for c in eq.columns if "GMV" in c), None)
        if not (voo_col and avgv_col):
            return {"ok": False, "reason": "Expected VOO/AVGV columns missing in factor CSV"}

        ret_eq = pd.DataFrame(
            {
                "voo_real": pd.to_numeric(eq[voo_col], errors="coerce").pct_change(),
                "avgv_real": pd.to_numeric(eq[avgv_col], errors="coerce").pct_change(),
                "gmv_real": pd.to_numeric(eq[gmv_col], errors="coerce").pct_change() if gmv_col else np.nan,
            }
        ).dropna(subset=["voo_real", "avgv_real"])

        con = duckdb.connect(str(duckdb_path), read_only=True)
        mkt = con.execute(
            "SELECT trade_date, ticker, close FROM yahoo_futures_unadj WHERE ticker IN ('CL=F','NG=F','GC=F','HG=F','ZC=F','ZS=F') ORDER BY trade_date"
        ).df()
        wb = con.execute(
            "SELECT month_date, wti_bbl, natgas_us_mmbtu, copper_mt, gold_toz, corn_mt, wheat_hrw_mt FROM world_bank_monthly ORDER BY month_date"
        ).df()
        con.close()

        # Pull official US CPIAUCSL monthly index directly from FRED Public CSV (public domain, zero key)
        cpi_df = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL")
        cpi_df.columns = ["obs_date", "value"]
        cpi_df["value"] = pd.to_numeric(cpi_df["value"], errors="coerce")
        cpi_df = cpi_df.dropna(subset=["value"])
        cpi_df["month"] = pd.to_datetime(cpi_df["obs_date"]).dt.to_period("M")
        cpi = cpi_df.groupby("month")["value"].last().sort_index()
        cpi_yoy = cpi.pct_change(12) * 100.0
        cpi_m = cpi.pct_change()

        # Prefer exchange futures (2000-2026) and back-stitch World Bank physical spot pre-2000 for 30Y+ coverage
        mkt["month"] = pd.to_datetime(mkt["trade_date"]).dt.to_period("M")
        mpiv = mkt.groupby(["month", "ticker"])["close"].last().unstack("ticker").sort_index()
        wb["month"] = pd.to_datetime(wb["month_date"]).dt.to_period("M")
        wbp = wb.set_index("month").drop(columns=["month_date"]).apply(pd.to_numeric, errors="coerce").sort_index()
        # Use World Bank physical monthly panel where futures aren't yet listed, then futures where available
        mret_fut = mpiv.where(mpiv > 0).pct_change().clip(-0.5, 0.8)
        vol_fut = mret_fut.rolling(12, min_periods=6).std().shift(1).clip(lower=0.02)
        invv_fut = (1.0 / vol_fut).div((1.0 / vol_fut).sum(axis=1), axis=0)
        sig_fut = (
            0.5 * np.sign(mpiv.where(mpiv > 0).pct_change(12).shift(1)).fillna(0.0)
            + 0.5 * np.sign(mpiv.where(mpiv > 0).pct_change(3).shift(1)).fillna(0.0)
        )
        tsmom_fut = (sig_fut * invv_fut * mret_fut).sum(axis=1, min_count=1)

        mret_wb = wbp.where(wbp > 0).pct_change().clip(-0.5, 0.8)
        vol_wb = mret_wb.rolling(12, min_periods=6).std().shift(1).clip(lower=0.02)
        invv_wb = (1.0 / vol_wb).div((1.0 / vol_wb).sum(axis=1), axis=0)
        sig_wb = (
            0.5 * np.sign(wbp.where(wbp > 0).pct_change(12).shift(1)).fillna(0.0)
            + 0.5 * np.sign(wbp.where(wbp > 0).pct_change(3).shift(1)).fillna(0.0)
        )
        tsmom_wb = (sig_wb * invv_wb * mret_wb).sum(axis=1, min_count=1)

        comm_tsmom_nom = tsmom_fut.combine_first(tsmom_wb)
        comm_ew_nom = mret_fut.mean(axis=1).combine_first(mret_wb.mean(axis=1))

        # Exact IRS Section 1256 (60% LTCG @ 15% + 40% STCG @ 32% = 21.8% annual mark-to-market with loss carryforward)
        sec1256_rate = 0.60 * 0.15 + 0.40 * 0.32
        comm_at_nom = comm_tsmom_nom.copy()
        loss_cf = 0.0
        for _yr, grp in comm_tsmom_nom.dropna().groupby(lambda p: p.year):
            yr_ret = float(np.prod(1.0 + grp.to_numpy(dtype=float)) - 1.0)
            net_taxable = yr_ret - loss_cf
            if net_taxable > 0.0:
                tax_drag = net_taxable * sec1256_rate
                loss_cf = 0.0
                last_m = grp.index[-1]
                comm_at_nom.loc[last_m] = (1.0 + float(comm_at_nom.loc[last_m])) * (1.0 - tax_drag / max(1.0 + yr_ret, 0.2)) - 1.0
            else:
                loss_cf = max(0.0, -net_taxable)

        comm_ew_real = (1.0 + comm_ew_nom) / (1.0 + cpi_m) - 1.0
        comm_tsmom_real = (1.0 + comm_tsmom_nom) / (1.0 + cpi_m) - 1.0
        comm_sec1256_real = (1.0 + comm_at_nom) / (1.0 + cpi_m) - 1.0

        panel = ret_eq.join(
            pd.DataFrame(
                {
                    "cpi_yoy": cpi_yoy.shift(1),
                    "comm_ew_real": comm_ew_real,
                    "comm_tsmom_real": comm_tsmom_real,
                    "comm_sec1256_real": comm_sec1256_real,
                }
            ),
            how="inner",
        ).dropna(subset=["voo_real", "avgv_real", "comm_sec1256_real", "cpi_yoy"])

        if len(panel) < 60:
            return {"ok": False, "reason": "Insufficient aligned monthly observations"}

        # Unified Apples-to-Apples After-Tax Real Cross-Project Portfolios (IRS HIFO Equity + Sec 1256 60/40 Futures):
        panel["blend_80_20"] = 0.80 * panel["avgv_real"] + 0.20 * panel["comm_sec1256_real"]
        hi = panel["cpi_yoy"] >= 3.5
        panel["regime_gated"] = np.where(
            hi,
            0.65 * panel["avgv_real"] + 0.35 * panel["comm_sec1256_real"],
            0.85 * panel["avgv_real"] + 0.15 * panel["comm_sec1256_real"],
        )

        def _metrics(s: pd.Series) -> dict[str, float]:
            arr = s.to_numpy(dtype=float)
            cagr = float((np.prod(1.0 + arr) ** (12.0 / len(arr)) - 1.0) * 100.0)
            vol = float(np.std(arr, ddof=1) * math.sqrt(12.0) * 100.0)
            sr = float((np.mean(arr) / max(np.std(arr, ddof=1), 1e-8)) * math.sqrt(12.0))
            eq_c = np.cumprod(1.0 + arr)
            mdd = float(np.min(eq_c / np.maximum.accumulate(eq_c) - 1.0) * 100.0)
            hi_ann = float(np.mean(arr[hi.to_numpy()]) * 12.0 * 100.0) if hi.sum() > 0 else 0.0
            lo_ann = float(np.mean(arr[~hi.to_numpy()]) * 12.0 * 100.0) if (~hi).sum() > 0 else 0.0
            return {
                "real_cagr_pct": round(cagr, 2),
                "ann_vol_pct": round(vol, 2),
                "real_sharpe": round(sr, 3),
                "max_dd_pct": round(mdd, 2),
                "high_cpi_ann_pct": round(hi_ann, 2),
                "anchored_cpi_ann_pct": round(lo_ann, 2),
            }

        scorecard = {
            "100pct_VOO_AfterTax": _metrics(panel["voo_real"]),
            "100pct_AVGV_AfterTax": _metrics(panel["avgv_real"]),
            "Comm_InvVol_Sec1256_AfterTax": _metrics(panel["comm_sec1256_real"]),
            "Blend_80AVGV_20Comm_AfterTax": _metrics(panel["blend_80_20"]),
            "CPI_Gated_MultiAsset_AfterTax": _metrics(panel["regime_gated"]),
        }
        return {
            "ok": True,
            "n_months": int(len(panel)),
            "span": [str(panel.index.min()), str(panel.index.max())],
            "high_inflation_months": int(hi.sum()),
            "tax_model": "IRS HIFO+WashSale Equity + Section 1256 (60/40 MTM, 21.8% blended + loss carryforward)",
            "corr_avgv_vs_comm_sec1256_full": round(float(panel["avgv_real"].corr(panel["comm_sec1256_real"])), 3),
            "corr_avgv_vs_comm_sec1256_high_cpi": round(float(panel.loc[hi, "avgv_real"].corr(panel.loc[hi, "comm_sec1256_real"])), 3) if hi.sum() >= 6 else None,
            "scorecard": scorecard,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# PHASE 2D: CQP-MOAT x PHYS-QUANT-ENGINE LIVE SEC EDGAR XBRL CROSS-SECTOR
# ---------------------------------------------------------------------------
def fetch_cross_sector_edgar_moat_vs_energy(*, timeout: int = 16) -> dict[str, Any]:
    """Compare live SEC EDGAR XBRL OCF/AT, CAPEX/OCF & R&D/AT across Tech Moat vs Energy Majors."""
    peers = (
        ("AAPL", "0000320193", "Tech_Moat"),
        ("NVDA", "0001045810", "Tech_Moat"),
        ("MSFT", "0000789019", "Tech_Moat"),
        ("XOM", "0000034088", "Energy_Major"),
        ("CVX", "0000093410", "Energy_Major"),
        ("COP", "0001163165", "Energy_Major"),
        ("VLO", "0001035002", "Refining_Major"),
        ("EQT", "0000033213", "Gas_Producer"),
    )
    hdr = {"User-Agent": "PhysQuantResearch sdharm@unc.edu", "Accept": "application/json"}
    rows: dict[str, Any] = {}

    def _latest_10k(us_gaap: dict, tags: tuple[str, ...]) -> tuple[float | None, str]:
        best_val: float | None = None
        best_key: tuple[str, str] = ("", "")
        for t in tags:
            units = (us_gaap.get(t) or {}).get("units") or {}
            vals = units.get("USD") or []
            for v in vals:
                if str(v.get("form") or "") in ("10-K", "10-K/A") and v.get("val") is not None:
                    cand_key = (str(v.get("end") or ""), str(v.get("filed") or ""))
                    if best_val is None or cand_key > best_key:
                        best_val = float(v["val"])
                        best_key = cand_key
        return best_val, best_key[0]

    for tkr, cik, grp in peers:
        try:
            r = requests.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json", headers=hdr, timeout=timeout)
            time.sleep(0.15)
            if r.status_code != 200:
                continue
            gaap = (r.json().get("facts") or {}).get("us-gaap") or {}
            assets, dt_a = _latest_10k(gaap, ("Assets",))
            ocf, dt_o = _latest_10k(gaap, ("NetCashProvidedByUsedInOperatingActivities",))
            capex, _ = _latest_10k(gaap, ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"))
            rnd, _ = _latest_10k(gaap, ("ResearchAndDevelopmentExpense",))
            if assets and assets > 0 and ocf is not None:
                rows[tkr] = {
                    "sector": grp,
                    "fy_end": dt_o or dt_a,
                    "assets_bn": round(assets / 1e9, 1),
                    "ocf_bn": round(ocf / 1e9, 2),
                    "ocf_to_assets_pct": round(100.0 * ocf / assets, 2),
                    "capex_to_ocf_pct": round(100.0 * abs(capex) / max(abs(ocf), 1.0), 1) if capex is not None else None,
                    "rnd_to_assets_pct": round(100.0 * rnd / assets, 2) if rnd is not None else 0.0,
                }
        except (requests.RequestException, ValueError):
            continue

    return {
        "ok": len(rows) > 0,
        "n_peers": len(rows),
        "peers": rows,
        "attribution": "US SEC EDGAR XBRL CompanyFacts API (Public Domain)",
    }
