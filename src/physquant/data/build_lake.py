"""Build the Point-in-Time (PIT) DuckDB data lake from verified raw archives.

Every table receives:
  - ``observation_date`` (economic/physical period end date)
  - ``available_at_utc`` (DST-aware, holiday-shifted release timestamp)
  - ``tradable_date``    (first NYMEX settlement date strictly after release)
  - ``data_tier``        ('public' or 'institutional')
  - ``redistributable``  (True for public, False for institutional)

Public lake (`physquant.duckdb`) enforces ``assert_public_only()`` on every table!
"""

from __future__ import annotations

import json
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from physquant.adapters.institutional import (
    INSTITUTIONAL_SPECS,
    assert_public_only,
    load_institutional_source,
)
from physquant.clock import (
    cftc_cot_release_utc,
    eia_grid_daily_release_utc,
    eia_ng_monthly_release_utc,
    eia_ngs_release_utc,
    eia_wpsr_release_utc,
    first_tradable_date,
    fred_daily_release_utc,
    futures_eod_release_utc,
    monthly_macro_release_utc,
    noaa_daily_release_utc,
    world_bank_pink_sheet_release_utc,
)
from physquant.config import DataTier, Paths

# Priority CFTC contract market codes (core physical energy, metals, ags)
CFTC_TARGET_CODES: dict[str, str] = {
    "067651": "WTI_NYMEX",
    "067411": "WTI_ICE",
    "06765T": "BRENT_NYMEX",
    "023651": "HH_NYMEX_PHYS",
    "023A55": "HH_NYMEX_LD_FIN",
    "023391": "HH_ICE_LD1",
    "111659": "RBOB_NYMEX",
    "022651": "ULSD_NYMEX",
    "085692": "COPPER_COMEX",
    "088691": "GOLD_COMEX",
    "084691": "SILVER_COMEX",
    "076651": "PLATINUM_NYMEX",
    "075651": "PALLADIUM_NYMEX",
    "002602": "CORN_CBOT",
    "001602": "WHEAT_SRW_CBOT",
    "005602": "SOYBEANS_CBOT",
    "080732": "SUGAR11_ICE",
}

NOAA_DIVISIONS: dict[str, str] = {
    "1": "New_England",
    "2": "Middle_Atlantic",
    "3": "East_North_Central",
    "4": "West_North_Central",
    "5": "South_Atlantic",
    "6": "East_South_Central",
    "7": "West_South_Central",
    "8": "Mountain",
    "9": "Pacific",
    "CONUS": "CONUS",
}

ONI_SEASON_TO_MONTH: dict[str, int] = {
    "DJF": 1,
    "JFM": 2,
    "FMA": 3,
    "MAM": 4,
    "AMJ": 5,
    "MJJ": 6,
    "JJA": 7,
    "JAS": 8,
    "ASO": 9,
    "SON": 10,
    "OND": 11,
    "NDJ": 12,
}


def _stamp_public(df: pd.DataFrame, obs_col: str, release_fn) -> pd.DataFrame:
    out = df.copy()
    obs_dates = pd.to_datetime(out[obs_col]).dt.date
    # Map over UNIQUE dates (~25x faster than converting duplicate rows through ZoneInfo)
    uniq_dates = sorted(set(obs_dates.dropna()))
    avail_map = {d: release_fn(d) for d in uniq_dates}
    trad_map = {d: first_tradable_date(av) for d, av in avail_map.items()}
    out["observation_date"] = obs_dates
    out["available_at_utc"] = pd.to_datetime([avail_map[d] for d in obs_dates], utc=True)
    out["tradable_date"] = [trad_map[d] for d in obs_dates]
    out["data_tier"] = "public"
    out["redistributable"] = True
    return out


def parse_eia_ngs(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="html_report_history", skiprows=6)
    raw.columns = [
        "week_ending",
        "source",
        "east_bcf",
        "midwest_bcf",
        "mountain_bcf",
        "pacific_bcf",
        "south_central_bcf",
        "salt_bcf",
        "nonsalt_bcf",
        "lower48_bcf",
    ]
    df = raw.dropna(subset=["week_ending", "lower48_bcf"]).copy()
    df["week_ending"] = pd.to_datetime(df["week_ending"], errors="coerce")
    df = df.dropna(subset=["week_ending"]).sort_values("week_ending").reset_index(drop=True)
    for col in [
        "east_bcf",
        "midwest_bcf",
        "mountain_bcf",
        "pacific_bcf",
        "south_central_bcf",
        "salt_bcf",
        "nonsalt_bcf",
        "lower48_bcf",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["lower48_net_change_bcf"] = df["lower48_bcf"].diff()
    df["salt_net_change_bcf"] = df["salt_bcf"].diff()
    df["nonsalt_net_change_bcf"] = df["nonsalt_bcf"].diff()
    return _stamp_public(df, "week_ending", eia_ngs_release_utc)


def parse_eia_wpsr(wpsr_dir: Path) -> pd.DataFrame:
    if not wpsr_dir.exists():
        return pd.DataFrame()
    frames: list[pd.DataFrame] = []
    for f in sorted(wpsr_dir.glob("*.json")):
        payload = json.loads(f.read_text(encoding="utf-8"))
        rows = payload.get("response", {}).get("data", [])
        if not rows:
            continue
        sub = pd.DataFrame(rows)
        sub["series_id"] = f.stem
        sub["period"] = pd.to_datetime(sub["period"], errors="coerce")
        sub["value"] = pd.to_numeric(sub["value"], errors="coerce")
        frames.append(sub[["series_id", "period", "value"]].dropna())
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).sort_values(["series_id", "period"])
    return _stamp_public(df, "period", eia_wpsr_release_utc)


def parse_eia_lng_exports(lng_dir: Path) -> pd.DataFrame:
    if not lng_dir.exists():
        return pd.DataFrame()
    frames: list[pd.DataFrame] = []
    for f in sorted(lng_dir.glob("*.json")):
        payload = json.loads(f.read_text(encoding="utf-8"))
        rows = payload.get("response", {}).get("data", [])
        if not rows:
            continue
        sub = pd.DataFrame(rows)
        sub["export_type"] = f.stem
        sub["month_date"] = pd.to_datetime(sub["period"].astype(str) + "-01", errors="coerce")
        sub["value_mmcf"] = pd.to_numeric(sub["value"], errors="coerce")
        sub["bcfd"] = sub["value_mmcf"] / 1000.0 / sub["month_date"].dt.days_in_month
        frames.append(sub[["export_type", "month_date", "series", "value_mmcf", "bcfd"]].dropna())
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["export_type", "month_date"], keep="last")
    df = df.sort_values(["export_type", "month_date"]).reset_index(drop=True)
    return _stamp_public(df, "month_date", eia_ng_monthly_release_utc)


def parse_eia_grid_daily(grid_dir: Path) -> pd.DataFrame:
    if not grid_dir.exists():
        return pd.DataFrame()
    frames: list[pd.DataFrame] = []
    for f in sorted(grid_dir.glob("*_daily_fuel.json")):
        payload = json.loads(f.read_text(encoding="utf-8"))
        rows = payload.get("data", [])
        if not rows:
            continue
        sub = pd.DataFrame(rows)
        sub["iso"] = payload.get("iso", f.stem.split("_")[0])
        sub["obs_date"] = pd.to_datetime(sub["period"], errors="coerce")
        sub["fueltype"] = sub["fueltype"].astype(str)
        sub["generation_mwh"] = pd.to_numeric(sub["value"], errors="coerce")
        frames.append(sub[["iso", "obs_date", "fueltype", "generation_mwh"]].dropna())
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["iso", "obs_date", "fueltype"], keep="last")
    df = df.sort_values(["iso", "obs_date", "fueltype"]).reset_index(drop=True)
    return _stamp_public(df, "obs_date", eia_grid_daily_release_utc)


def parse_cftc_disagg(cftc_dir: Path) -> pd.DataFrame:
    use_cols = [
        "Market_and_Exchange_Names",
        "Report_Date_as_YYYY-MM-DD",
        "CFTC_Contract_Market_Code",
        "Open_Interest_All",
        "Prod_Merc_Positions_Long_All",
        "Prod_Merc_Positions_Short_All",
        "Swap_Positions_Long_All",
        "Swap__Positions_Short_All",
        "Swap__Positions_Spread_All",
        "M_Money_Positions_Long_All",
        "M_Money_Positions_Short_All",
        "M_Money_Positions_Spread_All",
        "Other_Rept_Positions_Long_All",
        "Other_Rept_Positions_Short_All",
        "Other_Rept_Positions_Spread_All",
    ]
    frames: list[pd.DataFrame] = []
    for zp in sorted(cftc_dir.glob("fut_disagg_txt_*.zip")):
        with zipfile.ZipFile(zp) as zf:
            name = zf.namelist()[0]
            with zf.open(name) as f:
                df = pd.read_csv(f, usecols=lambda c: c.strip() in use_cols, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        df["CFTC_Contract_Market_Code"] = df["CFTC_Contract_Market_Code"].astype(str).str.strip()
        df = df[df["CFTC_Contract_Market_Code"].isin(CFTC_TARGET_CODES)].copy()
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out = out.rename(
        columns={
            "Market_and_Exchange_Names": "market_name",
            "Report_Date_as_YYYY-MM-DD": "report_date",
            "CFTC_Contract_Market_Code": "cftc_code",
            "Open_Interest_All": "open_interest",
            "Prod_Merc_Positions_Long_All": "prod_merc_long",
            "Prod_Merc_Positions_Short_All": "prod_merc_short",
            "Swap_Positions_Long_All": "swap_long",
            "Swap__Positions_Short_All": "swap_short",
            "Swap__Positions_Spread_All": "swap_spread",
            "M_Money_Positions_Long_All": "m_money_long",
            "M_Money_Positions_Short_All": "m_money_short",
            "M_Money_Positions_Spread_All": "m_money_spread",
            "Other_Rept_Positions_Long_All": "other_rept_long",
            "Other_Rept_Positions_Short_All": "other_rept_short",
            "Other_Rept_Positions_Spread_All": "other_rept_spread",
        }
    )
    out["asset_key"] = out["cftc_code"].map(CFTC_TARGET_CODES)
    out["report_date"] = pd.to_datetime(out["report_date"], errors="coerce")
    out = out.dropna(subset=["report_date"]).drop_duplicates(
        subset=["cftc_code", "report_date"], keep="last"
    )
    out = out.sort_values(["asset_key", "report_date"]).reset_index(drop=True)
    return _stamp_public(out, "report_date", cftc_cot_release_utc)


def parse_noaa_degree_days(noaa_dir: Path) -> pd.DataFrame:
    def _read_kind(pattern: str, col_name: str) -> pd.DataFrame:
        recs: list[tuple[str, str, str, float]] = []
        for fp in sorted(noaa_dir.glob(pattern)):
            lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
            header_idx = next((i for i, ln in enumerate(lines) if ln.startswith("Region|")), None)
            if header_idx is None:
                continue
            dates = lines[header_idx].split("|")[1:]
            for ln in lines[header_idx + 1 :]:
                parts = ln.split("|")
                if len(parts) < 2:
                    continue
                reg = parts[0].strip()
                if reg not in NOAA_DIVISIONS:
                    continue
                reg_name = NOAA_DIVISIONS[reg]
                for dt_s, val_s in zip(dates, parts[1:], strict=False):
                    try:
                        recs.append((dt_s.strip(), reg, reg_name, float(val_s)))
                    except ValueError:
                        continue
        df = pd.DataFrame(recs, columns=["obs_date", "region_code", "region_name", col_name])
        df["obs_date"] = pd.to_datetime(df["obs_date"], format="%Y%m%d", errors="coerce")
        return df.dropna(subset=["obs_date"])

    hdd = _read_kind("Population.Heating.*.txt", "hdd")
    cdd = _read_kind("Population.Cooling.*.txt", "cdd")
    merged = hdd.merge(cdd, on=["obs_date", "region_code", "region_name"], how="outer")
    merged = merged.drop_duplicates(subset=["obs_date", "region_code"], keep="last")
    merged = merged.sort_values(["region_code", "obs_date"]).reset_index(drop=True)
    return _stamp_public(merged, "obs_date", noaa_daily_release_utc)


def parse_teleconnections(tele_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Daily AO, NAO, PNA, MJO (OMI)
    def _read_cdas(fp: Path, col: str) -> pd.DataFrame:
        df = pd.read_csv(fp)
        df["obs_date"] = pd.to_datetime(df[["year", "month", "day"]], errors="coerce")
        df = df.rename(columns={df.columns[3]: col})
        return df[["obs_date", col]].dropna()

    ao = _read_cdas(tele_dir / "ao_daily.csv", "ao")
    nao = _read_cdas(tele_dir / "nao_daily.csv", "nao")
    pna = _read_cdas(tele_dir / "pna_daily.csv", "pna")

    mjo_rows = []
    for ln in (tele_dir / "mjo_omi_daily.txt").read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = ln.split()
        if len(parts) >= 6:
            try:
                mjo_rows.append(
                    (
                        date(int(parts[0]), int(parts[1]), int(parts[2])),
                        float(parts[3]),
                        float(parts[4]),
                        float(parts[5]),
                    )
                )
            except ValueError:
                continue
    mjo = pd.DataFrame(mjo_rows, columns=["obs_date", "omi1", "omi2", "omi_amp"])
    mjo["obs_date"] = pd.to_datetime(mjo["obs_date"])

    daily = ao.merge(nao, on="obs_date", how="outer").merge(pna, on="obs_date", how="outer")
    daily = daily.merge(mjo, on="obs_date", how="outer").sort_values("obs_date").reset_index(drop=True)
    daily = _stamp_public(daily, "obs_date", noaa_daily_release_utc)

    # Monthly ENSO ONI
    oni_rows = []
    for ln in (tele_dir / "oni_monthly.txt").read_text(encoding="utf-8", errors="ignore").splitlines()[1:]:
        parts = ln.split()
        if len(parts) >= 4 and parts[0] in ONI_SEASON_TO_MONTH:
            yr = int(parts[1])
            mo = ONI_SEASON_TO_MONTH[parts[0]]
            oni_rows.append((date(yr, mo, 1), parts[0], float(parts[2]), float(parts[3])))
    oni = pd.DataFrame(oni_rows, columns=["month_date", "season", "sst_total", "oni_anom"])
    oni = _stamp_public(oni, "month_date", monthly_macro_release_utc)
    return daily, oni


def parse_world_bank_pink_sheet(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Monthly Prices", skiprows=4)
    # Row 0 holds units; drop it
    units = df.iloc[0].to_dict()
    df = df.iloc[1:].copy()
    df = df.rename(columns={df.columns[0]: "ym"})
    df = df[df["ym"].astype(str).str.match(r"^\d{4}M\d{2}$")].copy()
    df["month_date"] = pd.to_datetime(df["ym"].astype(str).str.replace("M", "-") + "-01")
    keep_map = {
        "Crude oil, average": "crude_avg_bbl",
        "Crude oil, Brent": "brent_bbl",
        "Crude oil, Dubai": "dubai_bbl",
        "Crude oil, WTI": "wti_bbl",
        "Coal, Australian": "coal_aus_mt",
        "Natural gas, US": "natgas_us_mmbtu",
        "Natural gas, Europe": "natgas_eu_mmbtu",
        "Liquefied natural gas, Japan": "lng_jp_mmbtu",
        "Copper": "copper_mt",
        "Aluminum": "aluminum_mt",
        "Iron ore, cfr spot": "iron_ore_mt",
        "Nickel": "nickel_mt",
        "Zinc": "zinc_mt",
        "Gold": "gold_toz",
        "Silver": "silver_toz",
        "Wheat, US HRW": "wheat_hrw_mt",
        "Maize": "corn_mt",
        "Soybeans": "soybeans_mt",
    }
    cols_present = {k: v for k, v in keep_map.items() if k in df.columns}
    sub = df[["month_date", *cols_present.keys()]].rename(columns=cols_present).copy()
    for v in cols_present.values():
        sub[v] = pd.to_numeric(sub[v], errors="coerce")
    _ = units
    sub = sub.sort_values("month_date").reset_index(drop=True)
    return _stamp_public(sub, "month_date", world_bank_pink_sheet_release_utc)


def parse_fred_series(fred_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for fp in sorted(fred_dir.glob("*.csv")):
        sid = fp.stem
        df = pd.read_csv(fp)
        df.columns = ["obs_date", "value"]
        df["obs_date"] = pd.to_datetime(df["obs_date"], errors="coerce")
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna(subset=["obs_date", "value"]).copy()
        df["series_id"] = sid
        frames.append(df[["series_id", "obs_date", "value"]])
    out = pd.concat(frames, ignore_index=True).sort_values(["series_id", "obs_date"])
    return _stamp_public(out, "obs_date", fred_daily_release_utc)


def parse_yahoo_futures(yf_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for fp in sorted(yf_dir.glob("*.json")):
        payload = json.loads(fp.read_text(encoding="utf-8"))
        res = payload["chart"]["result"][0]
        ticker = res["meta"]["symbol"]
        ts = res["timestamp"]
        q = res["indicators"]["quote"][0]
        dt = pd.to_datetime(ts, unit="s", utc=True).tz_convert("America/New_York").date
        df = pd.DataFrame(
            {
                "ticker": ticker,
                "trade_date": dt,
                "open": q["open"],
                "high": q["high"],
                "low": q["low"],
                "close": q["close"],
                "volume": q["volume"],
            }
        )
        df = df.dropna(subset=["close"]).drop_duplicates(subset=["ticker", "trade_date"], keep="last")
        frames.append(df)
    out = pd.concat(frames, ignore_index=True).sort_values(["ticker", "trade_date"]).reset_index(drop=True)
    # Daily return marked explicitly as unadjusted front-month (never use naive diff across roll dates for P&L!)
    # Guard negative commodity prices (e.g. WTI -$37.63/bbl on 2020-04-20) before taking log!
    prev_close = out.groupby("ticker")["close"].shift(1)
    out["unadj_dollar_chg"] = out["close"] - prev_close
    pos_mask = (out["close"] > 0.0) & (prev_close > 0.0)
    out["unadj_log_ret"] = np.where(pos_mask, np.log(np.where(pos_mask, out["close"] / prev_close, 1.0)), np.nan)
    out["negative_price_flag"] = out["close"] <= 0.0
    out["observation_date"] = out["trade_date"]
    uniq_dates = sorted(set(out["trade_date"]))
    avail_map = {d: futures_eod_release_utc(d) for d in uniq_dates}
    out["available_at_utc"] = pd.to_datetime([avail_map[d] for d in out["trade_date"]], utc=True)
    out["tradable_date"] = out["trade_date"]
    out["data_tier"] = "public"
    out["redistributable"] = True
    return out


def build_duckdb_lake(
    *,
    tier: DataTier = "public",
    paths: Paths | None = None,
) -> dict[str, Any]:
    """Build PIT-stamped DuckDB lake (`public` always firewall-verified)."""
    p = paths or Paths()
    p.ensure()
    raw = p.raw_public

    tables: dict[str, pd.DataFrame] = {
        "eia_ngs": parse_eia_ngs(raw / "eia" / "ngshistory.xls"),
        "cftc_disagg": parse_cftc_disagg(raw / "cftc"),
        "noaa_degree_days": parse_noaa_degree_days(raw / "noaa"),
        "world_bank_monthly": parse_world_bank_pink_sheet(raw / "world_bank" / "CMO-Historical-Data-Monthly.xlsx"),
        "fred_series": parse_fred_series(raw / "fred"),
        "yahoo_futures_unadj": parse_yahoo_futures(raw / "yahoo"),
    }
    tele_daily, oni_monthly = parse_teleconnections(raw / "noaa" / "teleconnections")
    tables["noaa_teleconnections_daily"] = tele_daily
    tables["noaa_enso_oni_monthly"] = oni_monthly

    wpsr = parse_eia_wpsr(raw / "eia_wpsr")
    if not wpsr.empty:
        tables["eia_wpsr"] = wpsr

    lng = parse_eia_lng_exports(raw / "eia_lng")
    if not lng.empty:
        tables["eia_lng_exports"] = lng

    grid = parse_eia_grid_daily(raw / "eia_grid")
    if not grid.empty:
        tables["eia_grid_daily"] = grid

    if tier == "public":
        for name, df in tables.items():
            assert_public_only(df, context=f"public lake table '{name}'")
        db_path = p.lake_db
    else:
        db_path = p.lake_db_institutional
        for key in INSTITUTIONAL_SPECS:
            inst_df = load_institutional_source(key)
            if inst_df is not None:
                tables[f"inst_{key}"] = inst_df

    con = duckdb.connect(str(db_path))
    summary: dict[str, Any] = {
        "tier": tier,
        "db_path": str(db_path),
        "tables": {},
    }
    try:
        for name, df in tables.items():
            con.register("_tmp_df", df)
            con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _tmp_df")
            con.unregister("_tmp_df")
            dmin = str(df["observation_date"].min()) if "observation_date" in df.columns else None
            dmax = str(df["observation_date"].max()) if "observation_date" in df.columns else None
            summary["tables"][name] = {
                "rows": int(len(df)),
                "cols": int(df.shape[1]),
                "min_date": dmin,
                "max_date": dmax,
                "data_tier": str(df["data_tier"].iloc[0]) if "data_tier" in df.columns and len(df) else tier,
            }
    finally:
        con.close()

    report_path = p.manifests / f"lake_summary_{tier}.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
