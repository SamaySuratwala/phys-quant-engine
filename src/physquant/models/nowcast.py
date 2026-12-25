"""Stage 2 fundamental physical-balance nowcasting with Mondrian split-conformal PIs.

Models:
  1. ``SeasonalNaive`` — 5-year causal same-week historical mean net change.
  2. ``PhysicalBalanceOLS`` — interpretable linear regression on NOAA pop-weighted
     regional HDD/CDD, gas-week structure, and prior-week storage momentum.
  3. ``RidgeBalance`` — L2-regularized RidgeCV over regional 9-division HDD/CDD + lags
     + Salt/NonSalt balance + teleconnection context (AO/NAO/PNA).
  4. ``HistGBM`` — nonlinear gradient-boosted trees capturing freeze-offs (extreme HDD
     tail nonlinearity), power-burn spikes (extreme CDD), and shoulder-month regime shifts.

Uncertainty quantification:
  - Standard **Split-Conformal 90% Prediction Intervals** (marginal coverage guarantee
    under exchangeability).
  - **Mondrian Split-Conformal 90% Prediction Intervals** stratified by **Season**
    (``injection`` Apr-Oct vs. ``withdrawal`` Nov-Mar) — explicitly adapting interval
    width to physical gas-storage heteroscedasticity (winter withdrawals are far noisier
    than summer injections!).

STRICT ANTI-LOOKAHEAD:
  Every step ``t`` trains ONLY on observations ``s < t`` (expanding walk-forward),
  computes conformal nonconformity residuals strictly from prior out-of-sample errors
  in ``[t - calib_window, t - 1]``, and evaluates strictly at ``t``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _conformal_quantile(abs_resid: np.ndarray, alpha: float = 0.10) -> float:
    """Finite-sample split-conformal quantile: ceil((n + 1)(1 - alpha)) / n."""
    r = np.asarray(abs_resid, dtype=float)
    r = r[np.isfinite(r)]
    n = r.size
    if n < 5:
        return float(np.nan)
    level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(r, level, method="higher" if hasattr(np, "quantile") else "linear"))


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    if yt.size == 0:
        return {"n": 0, "rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "corr": float("nan")}
    rmse = float(root_mean_squared_error(yt, yp))
    mae = float(mean_absolute_error(yt, yp))
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    corr = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-12 else 0.0
    return {"n": int(yt.size), "rmse": rmse, "mae": mae, "r2": r2, "corr": corr}


@dataclass
class WalkForwardNowcastResult:
    predictions: pd.DataFrame
    scorecard: dict[str, dict[str, float]]
    conformal_summary: dict[str, dict[str, float]]
    best_model: str


def run_expanding_nowcast(
    panel: pd.DataFrame,
    *,
    date_col: str,
    target_col: str,
    linear_cols: list[str],
    rich_cols: list[str],
    regime_col: str = "season_group",
    naive_col: str | None = None,
    min_train: int = 156,
    calib_window: int = 104,
    alpha: float = 0.10,
    retrain_every: int = 4,
    random_state: int = 42,
) -> WalkForwardNowcastResult:
    """Strictly causal expanding-window walk-forward nowcast with Mondrian conformal PIs."""
    df = panel.sort_values(date_col).reset_index(drop=True).copy()
    need_cols = [date_col, target_col, regime_col, *linear_cols, *rich_cols]
    if naive_col:
        need_cols.append(naive_col)
    need_cols = list(dict.fromkeys(need_cols))
    df = df.dropna(subset=[target_col, *linear_cols, *rich_cols]).reset_index(drop=True)

    n = len(df)
    if n <= min_train + 20:
        raise ValueError(f"Insufficient rows ({n}) for min_train={min_train}")

    y = df[target_col].to_numpy(dtype=float)
    X_lin = df[linear_cols].to_numpy(dtype=float)
    X_rich = df[rich_cols].to_numpy(dtype=float)
    regimes = df[regime_col].astype(str).to_numpy()
    naive = df[naive_col].to_numpy(dtype=float) if naive_col else np.full(n, np.nan)

    preds: dict[str, np.ndarray] = {
        "SeasonalNaive": np.full(n, np.nan),
        "PhysicalBalanceOLS": np.full(n, np.nan),
        "RidgeBalance": np.full(n, np.nan),
        "HistGBM": np.full(n, np.nan),
    }

    ols = LinearRegression()
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))
    gbm = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_depth=4,
        min_samples_leaf=12,
        l2_regularization=1.0,
        random_state=random_state,
    )

    for t in range(min_train, n):
        if (t - min_train) % retrain_every == 0:
            tr = slice(0, t)
            ols.fit(X_lin[tr], y[tr])
            ridge.fit(X_rich[tr], y[tr])
            gbm.fit(X_rich[tr], y[tr])

        preds["SeasonalNaive"][t] = naive[t] if np.isfinite(naive[t]) else float(np.mean(y[:t]))
        preds["PhysicalBalanceOLS"][t] = float(ols.predict(X_lin[t : t + 1])[0])
        preds["RidgeBalance"][t] = float(ridge.predict(X_rich[t : t + 1])[0])
        preds["HistGBM"][t] = float(gbm.predict(X_rich[t : t + 1])[0])

    eval_mask = np.arange(n) >= min_train
    scorecard = {name: _compute_metrics(y[eval_mask], arr[eval_mask]) for name, arr in preds.items()}

    # Choose best ML/statistical model by OOS RMSE (excluding naive baseline)
    candidates = ["PhysicalBalanceOLS", "RidgeBalance", "HistGBM"]
    best_model = min(candidates, key=lambda k: scorecard[k]["rmse"])
    best_pred = preds[best_model]

    # Build strictly causal Global & Mondrian Split-Conformal 90% PIs from PRIOR OOS errors
    abs_err = np.abs(y - best_pred)
    q_global = np.full(n, np.nan)
    q_mondrian = np.full(n, np.nan)
    lo_global = np.full(n, np.nan)
    hi_global = np.full(n, np.nan)
    lo_mondrian = np.full(n, np.nan)
    hi_mondrian = np.full(n, np.nan)

    min_calib = 30
    for t in range(min_train + min_calib, n):
        start = max(min_train, t - calib_window)
        hist_err = abs_err[start:t]
        qg = _conformal_quantile(hist_err, alpha=alpha)
        q_global[t] = qg
        lo_global[t] = best_pred[t] - qg
        hi_global[t] = best_pred[t] + qg

        hist_reg = regimes[start:t]
        reg_err = hist_err[hist_reg == regimes[t]]
        qm = _conformal_quantile(reg_err, alpha=alpha)
        if not np.isfinite(qm):
            qm = qg
        q_mondrian[t] = qm
        lo_mondrian[t] = best_pred[t] - qm
        hi_mondrian[t] = best_pred[t] + qm

    out = pd.DataFrame(
        {
            "date": df[date_col],
            "season_group": regimes,
            "actual": y,
            "SeasonalNaive": preds["SeasonalNaive"],
            "PhysicalBalanceOLS": preds["PhysicalBalanceOLS"],
            "RidgeBalance": preds["RidgeBalance"],
            "HistGBM": preds["HistGBM"],
            "best_pred": best_pred,
            "q_global_90": q_global,
            "lo_global_90": lo_global,
            "hi_global_90": hi_global,
            "q_mondrian_90": q_mondrian,
            "lo_mondrian_90": lo_mondrian,
            "hi_mondrian_90": hi_mondrian,
        }
    )

    def _cov_block(sub: pd.DataFrame, lo_c: str, hi_c: str) -> dict[str, float]:
        s = sub.dropna(subset=[lo_c, hi_c])
        if s.empty:
            return {"n": 0, "coverage": float("nan"), "mean_half_width": float("nan")}
        cov = float(((s["actual"] >= s[lo_c]) & (s["actual"] <= s[hi_c])).mean())
        hw = float((s[hi_c] - s[lo_c]).mean() / 2.0)
        return {"n": int(len(s)), "coverage": cov, "mean_half_width": hw}

    conformal_summary: dict[str, dict[str, float]] = {
        "global_pi_all": _cov_block(out, "lo_global_90", "hi_global_90"),
        "mondrian_pi_all": _cov_block(out, "lo_mondrian_90", "hi_mondrian_90"),
    }
    for reg in sorted(set(regimes)):
        sub = out[out["season_group"] == reg]
        conformal_summary[f"global_pi_{reg}"] = _cov_block(sub, "lo_global_90", "hi_global_90")
        conformal_summary[f"mondrian_pi_{reg}"] = _cov_block(sub, "lo_mondrian_90", "hi_mondrian_90")

    return WalkForwardNowcastResult(
        predictions=out,
        scorecard=scorecard,
        conformal_summary=conformal_summary,
        best_model=best_model,
    )
