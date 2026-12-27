"""Turnkey UNC LSEG Workspace & Datastream M1-M36 Forward-Curve Puller & Calibration Runner.

Built so that the moment UNC Chapel Hill grants Samay LSEG / Datastream access, a single
command pulls the full multi-tenor commodity forward curves (M1..M36) into the local
.gitignore'd institutional drop folder (``data/raw/institutional/lseg/``) and runs the
64-restart Schwartz-Smith (2000) 2-factor Kalman-MLE + roll-adjusted curve carry validation.

STRICT LICENSE FIREWALL:
  - Raw files written ONLY inside ``data/raw/institutional/`` (gitignored).
  - Never pushed to GitHub or written to ``physquant.duckdb`` (public lake).
  - Public summary metrics (aggregate RMSE/parameters) contain zero raw vendor rows.

Usage modes:
  1. Direct LSEG Data Library pull (on UNC LSEG Workspace / Python machine):
     python scripts/pull_institutional_curves.py --mode lseg --start 2005-01-01
  2. Direct DatastreamPy pull (with UNC Datastream Web Service credentials):
     python scripts/pull_institutional_curves.py --mode datastream --start 2005-01-01
  3. Normalize a manual LSEG/Datastream Excel or CSV export into exact Parquet schema:
     python scripts/pull_institutional_curves.py --mode convert-csv --input raw_export.csv --commodity CL
  4. Validate local institutional curve drop + fit Schwartz-Smith 2-Factor Kalman-MLE:
     python scripts/pull_institutional_curves.py --mode fit-curves --tier longleaf
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from physquant.adapters.institutional import load_institutional_source  # noqa: E402
from physquant.config import Paths, get_compute_profile, get_institutional_dir  # noqa: E402

# Canonical LSEG RIC roots & Datastream continuous mnemonics for M1..M36 curves
LSEG_COMMODITY_UNIVERSE: dict[str, dict[str, Any]] = {
    "CL": {
        "name": "NYMEX WTI Crude Oil",
        "lseg_ric_prefix": "CLc",
        "datastream_prefix": "NCLCS",
        "max_tenor": 36,
    },
    "BZ": {
        "name": "ICE Brent Crude Oil",
        "lseg_ric_prefix": "LCOc",
        "datastream_prefix": "LLCCS",
        "max_tenor": 36,
    },
    "RB": {
        "name": "NYMEX RBOB Gasoline",
        "lseg_ric_prefix": "RBc",
        "datastream_prefix": "NRBCS",
        "max_tenor": 18,
    },
    "HO": {
        "name": "NYMEX ULSD Heating Oil",
        "lseg_ric_prefix": "HOc",
        "datastream_prefix": "NHOCS",
        "max_tenor": 18,
    },
    "NG": {
        "name": "NYMEX Henry Hub Natural Gas",
        "lseg_ric_prefix": "NGc",
        "datastream_prefix": "NNGCS",
        "max_tenor": 36,
    },
    "TTF": {
        "name": "ICE Endex Dutch TTF Natural Gas",
        "lseg_ric_prefix": "TFMBMc",
        "datastream_prefix": "TTFCS",
        "max_tenor": 24,
    },
    "JKM": {
        "name": "Platts JKM LNG Futures (NYMEX/ICE)",
        "lseg_ric_prefix": "JKMc",
        "datastream_prefix": "JKMCS",
        "max_tenor": 18,
    },
    "HG": {
        "name": "COMEX High-Grade Copper",
        "lseg_ric_prefix": "HGc",
        "datastream_prefix": "NHGCS",
        "max_tenor": 24,
    },
    "GC": {
        "name": "COMEX Gold",
        "lseg_ric_prefix": "GCc",
        "datastream_prefix": "NGCCS",
        "max_tenor": 24,
    },
    "ZC": {
        "name": "CBOT Corn",
        "lseg_ric_prefix": "Cc",
        "datastream_prefix": "CCCS",
        "max_tenor": 12,
    },
    "ZS": {
        "name": "CBOT Soybeans",
        "lseg_ric_prefix": "Sc",
        "datastream_prefix": "CSCS",
        "max_tenor": 12,
    },
    "ZW": {
        "name": "CBOT SRW Wheat",
        "lseg_ric_prefix": "Wc",
        "datastream_prefix": "CWCS",
        "max_tenor": 12,
    },
}

# Physical Differentials, Freight, LME Base Metals, EUA Carbon & Options Skew Universe (UNC LSEG/Datastream)
LSEG_PHYSICAL_BASIS_UNIVERSE: dict[str, dict[str, str]] = {
    "WCS_WTI_DIFF": {"name": "Western Canadian Select vs WTI Hardisty", "lseg_ric": "WCS-WTI", "datastream": "WCSWTID"},
    "WTI_MIDLAND_CUSH": {"name": "WTI Midland vs Cushing Differential", "lseg_ric": "WTM-WTC", "datastream": "WTMIDCS"},
    "LLS_WTI_DIFF": {"name": "Louisiana Light Sweet vs WTI", "lseg_ric": "LLS-WTI", "datastream": "LLSWTID"},
    "BRENT_DUBAI_EFS": {"name": "Brent-Dubai Exchange of Futures for Swaps", "lseg_ric": "BD-EFS1", "datastream": "BRNTDUB"},
    "LME_CU_CASH": {"name": "LME Copper Cash Official", "lseg_ric": "CMCU0", "datastream": "LCPCASH"},
    "LME_CU_3M": {"name": "LME Copper 3-Month Forward", "lseg_ric": "CMCU3", "datastream": "LCP3MTH"},
    "LME_AL_CASH": {"name": "LME Aluminum Cash Official", "lseg_ric": "CMAL0", "datastream": "LAHCASH"},
    "LME_AL_3M": {"name": "LME Aluminum 3-Month Forward", "lseg_ric": "CMAL3", "datastream": "LAH3MTH"},
    "BALTIC_BDI": {"name": "Baltic Dry Index", "lseg_ric": ".BADI", "datastream": "BALTICF"},
    "BALTIC_TD3C": {"name": "Baltic Dirty Tanker TD3C (MEG-China VLCC)", "lseg_ric": ".BATD3C", "datastream": "BLTD3C"},
    "EUA_CARBON": {"name": "ICE EUA Carbon Emission Allowance Front", "lseg_ric": "CFI2c1", "datastream": "EEXEUAS"},
    "CL_25D_RR": {"name": "WTI 3M 25-Delta Risk Reversal IV Skew", "lseg_ric": "CL3M25RR=", "datastream": "WTC3MRR"},
    "NG_25D_RR": {"name": "Henry Hub 3M 25-Delta Risk Reversal IV Skew", "lseg_ric": "NG3M25RR=", "datastream": "NGC3MRR"},
}


def build_ric_list(commodity: str, max_tenor: int | None = None) -> list[tuple[int, str]]:
    spec = LSEG_COMMODITY_UNIVERSE[commodity.upper()]
    cap = min(max_tenor or spec["max_tenor"], spec["max_tenor"])
    prefix = spec["lseg_ric_prefix"]
    return [(k, f"{prefix}{k}") for k in range(1, cap + 1)]


def normalize_wide_export_to_curve_parquet(
    df_raw: pd.DataFrame,
    *,
    commodity: str,
    date_col: str | None = None,
) -> pd.DataFrame:
    """Convert any wide LSEG/Datastream CSV/Excel sheet (Date + M1..M36 columns) to canonical schema."""
    df = df_raw.copy()
    dcol = date_col or next(
        (c for c in df.columns if str(c).strip().lower() in {"date", "trade_date", "timestamp", "unnamed: 0"}),
        df.columns[0],
    )
    df[dcol] = pd.to_datetime(df[dcol], errors="coerce")
    df = df.dropna(subset=[dcol]).sort_values(dcol)

    records: list[pd.DataFrame] = []
    for col in df.columns:
        if col == dcol:
            continue
        m = re.search(r"(\d+)\s*$", str(col).strip())
        if not m:
            continue
        tenor_rank = int(m.group(1))
        if tenor_rank == 0:
            tenor_rank = 1
        if tenor_rank > 60:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        sub = pd.DataFrame(
            {
                "trade_date": df[dcol].dt.date,
                "commodity": commodity.upper(),
                "contract_month": f"M{tenor_rank:02d}",
                "tenor_rank": tenor_rank,
                "tau_years": round(tenor_rank / 12.0, 6),
                "settle": vals,
                "source_symbol": str(col).strip(),
            }
        ).dropna(subset=["settle"])
        if not sub.empty:
            records.append(sub)

    if not records:
        raise ValueError(f"No numeric tenor columns parsed for commodity={commodity}. Columns: {list(df.columns)}")
    out = pd.concat(records, ignore_index=True)
    return out.sort_values(["trade_date", "tenor_rank"]).drop_duplicates(
        ["trade_date", "commodity", "tenor_rank"], keep="last"
    ).reset_index(drop=True)


def pull_via_lseg_data(
    commodities: list[str],
    *,
    start_date: str,
    end_date: str | None,
    out_dir: Path,
) -> Path:
    """Pull M1..M36 daily settlement histories via official ``lseg.data`` Python SDK."""
    try:
        import lseg.data as ld  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "lseg-data SDK not installed. Once UNC LSEG Workspace is active, run: pip install lseg-data"
        ) from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    ld.open_session()
    try:
        for cmd in commodities:
            rics = build_ric_list(cmd)
            ric_names = [r for _, r in rics]
            print(f"[LSEG] Pulling {cmd} ({len(ric_names)} tenors: {ric_names[0]}..{ric_names[-1]})")
            hist = ld.get_history(
                universe=ric_names,
                fields=["TR.SETTLEMENTPRICE", "SETTLE"],
                start=start_date,
                end=end_date,
                interval="daily",
            )
            if hist is None or hist.empty:
                print(f"  [WARN] Empty history for {cmd}")
                continue
            hist = hist.reset_index()
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = [
                    c[0] if c[1] in ("", "SETTLE", "TR.SETTLEMENTPRICE") else f"{c[0]}_{c[1]}"
                    for c in hist.columns
                ]
            frames.append(normalize_wide_export_to_curve_parquet(hist, commodity=cmd))
    finally:
        ld.close_session()

    if not frames:
        raise RuntimeError("No LSEG curve rows pulled.")
    full = pd.concat(frames, ignore_index=True)
    dest = out_dir / "lseg_futures_curves_m1_m36.parquet"
    full.to_parquet(dest, index=False)
    print(f"[LSEG] Wrote {len(full):,} rows -> {dest}")
    return dest


def pull_via_datastream(
    commodities: list[str],
    *,
    start_date: str,
    end_date: str | None,
    out_dir: Path,
) -> Path:
    """Pull continuous M1..M36 histories via official ``DatastreamPy`` (UNC DSWS)."""
    try:
        import DatastreamPy as ds  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "DatastreamPy not installed. Once UNC Datastream Web Service access is active, run: pip install DatastreamPy"
        ) from exc

    user = os.getenv("DATASTREAM_USERNAME", "").strip()
    pwd = os.getenv("DATASTREAM_PASSWORD", "").strip()
    if not user or not pwd:
        raise RuntimeError("Set DATASTREAM_USERNAME and DATASTREAM_PASSWORD in .env (gitignored).")

    dsws = ds.Datastream(username=user, password=pwd)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    for cmd in commodities:
        spec = LSEG_COMMODITY_UNIVERSE[cmd]
        prefix = spec["datastream_prefix"]
        tickers = [f"{prefix}00"] + [f"{prefix}{k:02d}" for k in range(2, min(spec["max_tenor"], 24) + 1)]
        print(f"[Datastream] Pulling {cmd} ({len(tickers)} continuous tenors)")
        parts = []
        for i in range(0, len(tickers), 10):
            batch = ",".join(tickers[i : i + 10])
            df_b = dsws.get_data(tickers=batch, fields=["PS"], start=start_date, end=end_date or "", freq="D")
            if df_b is not None and not df_b.empty:
                parts.append(df_b)
        if not parts:
            continue
        merged = pd.concat(parts, axis=1).reset_index()
        if isinstance(merged.columns, pd.MultiIndex):
            merged.columns = [c[0] for c in merged.columns]
        frames.append(normalize_wide_export_to_curve_parquet(merged, commodity=cmd))

    if not frames:
        raise RuntimeError("No Datastream rows pulled.")
    full = pd.concat(frames, ignore_index=True)
    dest = out_dir / "datastream_futures_curves_m1_m36.parquet"
    full.to_parquet(dest, index=False)
    print(f"[Datastream] Wrote {len(full):,} rows -> {dest}")
    return dest


def fit_institutional_schwartz_smith(
    *,
    tier: str = "local",
    commodities: list[str] | None = None,
) -> dict[str, Any]:
    """Fit multi-start Schwartz-Smith (2000) Kalman-MLE on local institutional M1..M36 curves."""
    from physquant.models.curves import fit_schwartz_smith_mle

    df = load_institutional_source("lseg_curves")
    if df is None:
        df = load_institutional_source("bloomberg_curves")
    if df is None or df.empty:
        raise FileNotFoundError(
            f"No institutional curve Parquet/CSV found under {get_institutional_dir() / 'lseg'} "
            f"or {get_institutional_dir() / 'bloomberg'}."
        )

    profile = get_compute_profile(tier)  # type: ignore[arg-type]
    target_cmds = [c.upper() for c in commodities] if commodities else sorted(df["commodity"].unique())
    results: dict[str, Any] = {"compute_tier": profile.tier, "mle_restarts": profile.mle_restarts, "commodities": {}}

    for cmd in target_cmds:
        sub = df[(df["commodity"] == cmd) & (df["settle"] > 0.0)].copy()
        if sub.empty:
            continue
        piv = sub.pivot_table(index="trade_date", columns="tenor_rank", values="settle", aggfunc="last").sort_index()
        tenors = sorted(int(c) for c in piv.columns if piv[c].notna().mean() >= 0.40)
        if len(tenors) < 3 or len(piv) < 60:
            continue
        taus = np.array([k / 12.0 for k in tenors], dtype=float)
        log_f = np.log(piv[tenors].to_numpy(dtype=float))
        params, kres = fit_schwartz_smith_mle(
            log_f, taus, dt=1.0 / 252.0, n_restarts=profile.mle_restarts, seed=42
        )
        results["commodities"][cmd] = {
            "n_days": int(len(piv)),
            "tenors_months": tenors,
            "log_likelihood": round(float(kres.log_likelihood), 2),
            "mean_curve_fit_rmse_bps": round(float(np.nanmean(kres.rmse_by_tenor) * 10_000.0), 1),
            "mean_1step_pred_rmse_bps": round(float(np.nanmean(kres.pred_rmse_by_tenor) * 10_000.0), 1),
            "params": {
                "kappa": round(params.kappa, 4),
                "half_life_days": round(float(np.log(2.0) / max(params.kappa, 1e-6) * 252.0), 1),
                "sigma_chi": round(params.sigma_chi, 4),
                "sigma_xi": round(params.sigma_xi, 4),
                "rho": round(params.rho, 4),
                "mu_xi": round(params.mu_xi, 4),
                "mu_xi_star": round(params.mu_xi_star, 4),
                "lambda_chi": round(params.lambda_chi, 4),
                "obs_std_bps": round(params.obs_std * 10_000.0, 1),
            },
        }

    out_path = Paths().reports / "institutional_curves_calibration.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Schwartz-Smith] Calibrated {len(results['commodities'])} curves -> {out_path}")
    return results


def compute_roll_adjusted_excess_returns(piv: pd.DataFrame) -> pd.Series:
    """Compute GSCI-style roll-adjusted excess returns from M1 & M2 continuous settlement columns.

    On regular days uses M1 daily log return; on monthly contract roll dates (first business day
    of month or detected M1->M2 splice) transitions seamlessly using M2 return to eliminate Yahoo
    front-month roll-gap artifacts.
    """
    if 1 not in piv.columns or 2 not in piv.columns:
        raise ValueError("Pivot must contain tenor_rank 1 and 2 for roll-adjusted excess returns.")
    df = piv[[1, 2]].dropna().sort_index()
    idx = pd.to_datetime(df.index)
    m1 = df[1].to_numpy(dtype=float)
    m2 = df[2].to_numpy(dtype=float)
    ret = np.zeros(len(df), dtype=float)
    is_roll_day = np.zeros(len(df), dtype=bool)
    months = idx.month.to_numpy()
    is_roll_day[1:] = months[1:] != months[:-1]
    for t in range(1, len(df)):
        if m1[t] <= 0 or m1[t - 1] <= 0 or m2[t] <= 0 or m2[t - 1] <= 0:
            continue
        # On roll date, measure return along the incoming contract (M1_t / M2_{t-1} - 1)
        if is_roll_day[t]:
            ret[t] = (m1[t] / m2[t - 1]) - 1.0
        else:
            ret[t] = (m1[t] / m1[t - 1]) - 1.0
    return pd.Series(ret, index=idx, name="roll_adj_excess_return")


def compute_curve_pca_and_samuelson(piv: pd.DataFrame) -> dict[str, Any]:
    """Extract Level/Slope/Curvature PCA variance shares and Samuelson volatility term decay."""
    tenors = sorted(int(c) for c in piv.columns if piv[c].notna().mean() >= 0.60 and int(c) <= 24)
    if len(tenors) < 3:
        return {"n_tenors": len(tenors)}
    sub = piv[tenors].dropna()
    sub = sub[(sub > 0.0).all(axis=1)]
    if len(sub) < 30:
        return {"n_tenors": len(tenors), "n_days": int(len(sub))}
    dlog = np.log(sub).diff().dropna().to_numpy(dtype=float)
    # Annualized volatility by tenor (Samuelson effect: vol decays as maturity increases)
    ann_vols = np.std(dlog, axis=0, ddof=1) * np.sqrt(252.0)
    vol_by_tenor = {f"M{k}": round(float(v), 4) for k, v in zip(tenors, ann_vols, strict=True)}
    samuelson_ratio_m12_over_m1 = round(float(ann_vols[-1] / max(ann_vols[0], 1e-6)), 3)

    # PCA on standardized covariance of daily log curve shifts
    dlog_c = dlog - dlog.mean(axis=0, keepdims=True)
    cov = np.cov(dlog_c, rowvar=False)
    eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))[::-1]
    tot = float(np.sum(eigvals))
    shares = eigvals / max(tot, 1e-12)
    return {
        "n_days": int(len(dlog)),
        "tenors_months": tenors,
        "pca_explained_variance_pct": {
            "PC1_Level": round(100.0 * float(shares[0]), 2),
            "PC2_Slope": round(100.0 * float(shares[1]), 2) if len(shares) > 1 else 0.0,
            "PC3_Curvature": round(100.0 * float(shares[2]), 2) if len(shares) > 2 else 0.0,
            "Top3_Cumulative": round(100.0 * float(np.sum(shares[:3])), 2),
        },
        "samuelson_annualized_vol_by_tenor": vol_by_tenor,
        "samuelson_back_to_front_vol_ratio": samuelson_ratio_m12_over_m1,
    }


def backtest_institutional_curves_df(
    df: pd.DataFrame,
    *,
    commodities: list[str] | None = None,
) -> dict[str, Any]:
    """Run full institutional multi-tenor curve analytics (roll-adj return, carry, Widowmaker, PCA, Samuelson)."""
    target_cmds = [c.upper() for c in commodities] if commodities else sorted(df["commodity"].unique())
    report: dict[str, Any] = {"commodities": {}}

    for cmd in target_cmds:
        sub = df[(df["commodity"] == cmd) & (df["settle"] > 0.0)].copy()
        if sub.empty:
            continue
        piv = sub.pivot_table(index="trade_date", columns="tenor_rank", values="settle", aggfunc="last").sort_index()
        if 1 not in piv.columns or 2 not in piv.columns or len(piv) < 30:
            continue

        exc_ret = compute_roll_adjusted_excess_returns(piv)
        ann_ret = float(exc_ret.mean() * 252.0)
        ann_vol = float(exc_ret.std(ddof=1) * np.sqrt(252.0))
        sharpe = ann_ret / max(ann_vol, 1e-6)

        # Annualized calendar-spread carry: M1/M2 (x12), M1/M6 (x12/5), M1/M12 (x12/11)
        carry_stats: dict[str, Any] = {}
        for k, mult in ((2, 12.0), (6, 12.0 / 5.0), (12, 12.0 / 11.0)):
            if k in piv.columns:
                pair = piv[[1, k]].dropna()
                if not pair.empty:
                    cy = mult * np.log(pair[1] / pair[k])
                    carry_stats[f"M1_M{k}"] = {
                        "mean_ann_roll_yield_pct": round(100.0 * float(cy.mean()), 2),
                        "backwardation_share_pct": round(100.0 * float((pair[1] > pair[k]).mean()), 1),
                        "latest_spread": round(float(pair[1].iloc[-1] - pair[k].iloc[-1]), 3),
                    }

        # Natural Gas H/J (March vs April) Widowmaker spread proxy using winter->spring months
        widowmaker: dict[str, Any] | None = None
        if cmd in {"NG", "TTF"} and 2 in piv.columns and 3 in piv.columns:
            idx_dt = pd.to_datetime(piv.index)
            # In Jan/Feb, M2-M3 approximates March-April (H/J) end-of-winter withdrawal cliff!
            win = piv.loc[idx_dt.month.isin([1, 2]), [2, 3]].dropna()
            if not win.empty:
                sp_hj = win[2] - win[3]
                widowmaker = {
                    "n_winter_obs": int(len(sp_hj)),
                    "mean_hj_spread": round(float(sp_hj.mean()), 3),
                    "max_hj_blowout": round(float(sp_hj.max()), 3),
                    "p95_hj_spread": round(float(sp_hj.quantile(0.95)), 3),
                }

        pca_sam = compute_curve_pca_and_samuelson(piv)
        latest_curve = {
            f"M{int(c)}": round(float(piv[c].dropna().iloc[-1]), 3)
            for c in sorted(int(x) for x in piv.columns if int(x) <= 24)
            if piv[c].notna().any()
        }

        # Direct real-curve feed into Two-Pass Unbiased LSMC Gas Storage when NG or TTF has >= 12 tenors!
        lsmc_real_curve: dict[str, Any] | None = None
        if cmd in {"NG", "TTF"} and len(latest_curve) >= 6:
            from physquant.options.gas_storage import salt_cavern_preset, value_gas_storage_lsmc

            m_ranks = sorted(int(k[1:]) for k in latest_curve if int(k[1:]) <= 12)
            m_vals = np.array([latest_curve[f"M{k}"] for k in m_ranks], dtype=float)
            grid_m = np.linspace(float(m_ranks[0]), float(m_ranks[-1]), 181)
            fwd_daily = np.interp(grid_m, np.array(m_ranks, dtype=float), m_vals)
            sv = value_gas_storage_lsmc(
                salt_cavern_preset(),
                fwd_daily,
                kappa=4.0,
                sigma=max(0.25, min(ann_vol, 1.20)),
                n_paths=2_000,
                n_grid=15,
            )
            lsmc_real_curve = {
                "curve_tenors_used": [f"M{k}" for k in m_ranks],
                "salt_cavern_total_oos_usd": round(float(sv.total_value_oos), 2),
                "salt_cavern_intrinsic_usd": round(float(sv.intrinsic_value), 2),
                "salt_cavern_extrinsic_usd": round(float(sv.extrinsic_value), 2),
                "extrinsic_share_pct": round(100.0 * float(sv.extrinsic_share), 1),
            }

        report["commodities"][cmd] = {
            "n_days": int(len(piv)),
            "roll_adjusted_excess_return": {
                "ann_return_pct": round(100.0 * ann_ret, 2),
                "ann_vol_pct": round(100.0 * ann_vol, 2),
                "sharpe": round(sharpe, 3),
            },
            "calendar_carry": carry_stats,
            "widowmaker_hj_spread": widowmaker,
            "curve_pca_and_samuelson": pca_sam,
            "latest_forward_curve_m1_m24": latest_curve,
            "lsmc_real_forward_curve_storage": lsmc_real_curve,
        }
    return report


def run_backtest_curves_from_institutional_drop(*, commodities: list[str] | None = None) -> dict[str, Any]:
    """Load local institutional M1..M36 curve drop and run full curve backtest + PCA + Widowmaker."""
    df = load_institutional_source("lseg_curves")
    if df is None:
        df = load_institutional_source("bloomberg_curves")
    if df is None or df.empty:
        raise FileNotFoundError(
            f"No institutional curve Parquet/CSV found under {get_institutional_dir() / 'lseg'}."
        )
    res = backtest_institutional_curves_df(df, commodities=commodities)
    out_path = Paths().reports / "institutional_curves_backtest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Curves Backtest] Analyzed {len(res['commodities'])} institutional curves -> {out_path}")
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="UNC LSEG / Datastream M1-M36 Curve Puller & Kalman-MLE Runner")
    parser.add_argument(
        "--mode",
        choices=["lseg", "datastream", "convert-csv", "fit-curves", "backtest-curves", "list-universe"],
        default="list-universe",
    )
    parser.add_argument("--commodities", nargs="+", default=list(LSEG_COMMODITY_UNIVERSE.keys()))
    parser.add_argument("--start", default="2005-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--input", default=None, help="Input CSV/XLSX path for convert-csv mode")
    parser.add_argument("--commodity", default="CL", help="Commodity symbol for convert-csv mode")
    parser.add_argument("--tier", choices=["local", "colab", "longleaf"], default="local")
    args = parser.parse_args()

    out_dir = get_institutional_dir() / "lseg"
    if args.mode == "list-universe":
        print(json.dumps({"futures_curves": LSEG_COMMODITY_UNIVERSE, "physical_basis_freight_options": LSEG_PHYSICAL_BASIS_UNIVERSE}, indent=2))
        return 0
    if args.mode == "lseg":
        pull_via_lseg_data([c.upper() for c in args.commodities], start_date=args.start, end_date=args.end, out_dir=out_dir)
        return 0
    if args.mode == "datastream":
        pull_via_datastream([c.upper() for c in args.commodities], start_date=args.start, end_date=args.end, out_dir=out_dir)
        return 0
    if args.mode == "convert-csv":
        if not args.input:
            raise ValueError("--input is required for --mode convert-csv")
        in_path = Path(args.input)
        raw = pd.read_excel(in_path) if in_path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(in_path)
        norm = normalize_wide_export_to_curve_parquet(raw, commodity=args.commodity.upper())
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / f"lseg_{args.commodity.lower()}_curves.parquet"
        norm.to_parquet(dest, index=False)
        print(f"[convert-csv] Wrote {len(norm):,} rows -> {dest}")
        return 0
    if args.mode == "fit-curves":
        fit_institutional_schwartz_smith(tier=args.tier)
        return 0
    if args.mode == "backtest-curves":
        run_backtest_curves_from_institutional_drop()
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
