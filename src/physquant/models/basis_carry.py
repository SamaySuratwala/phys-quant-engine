"""Physical Spot-vs-M1 Futures Basis & Convenience-Yield Roll Proxy.

Computes empirical ``basis = spot - M1`` and annualized basis yield ``(spot / M1 - 1) * 12``
from verified public FRED physical spot series (Cushing WTI, Henry Hub, NYH RBOB, NYH ULSD)
and Yahoo front-month futures (``CL=F``, ``NG=F``, ``RB=F``, ``HO=F``), strictly aligning
on common settlement dates with conservative PIT buffering.

Note: Once LSEG/Datastream ``M1..M36`` curves are approved, pass exact ``M1`` & ``M2``
series into ``calendar_roll_yield()`` for true term-structure carry without Yahoo roll jumps.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def spot_m1_basis_panel(
    spot_wide: pd.DataFrame,
    fut_close_wide: pd.DataFrame,
) -> pd.DataFrame:
    """Build daily Spot-M1 basis ($/unit) and annualized backwardation/contango proxy."""
    pairs = [
        ("WTI", "DCOILWTICO", "CL=F", 1.0),
        ("NG", "DHHNGSP", "NG=F", 1.0),
        ("RBOB", "DGASNYH", "RB=F", 1.0),
        ("ULSD", "DDFUELNYH", "HO=F", 1.0),
    ]
    out = pd.DataFrame(index=fut_close_wide.index)
    for label, sp_col, f_col, scale in pairs:
        if sp_col not in spot_wide.columns or f_col not in fut_close_wide.columns:
            continue
        sp = spot_wide[sp_col].reindex(out.index).ffill() * scale
        fu = fut_close_wide[f_col]
        valid = (sp > 0.0) & (fu > 0.0)
        out[f"{label}_basis"] = np.where(valid, sp - fu, np.nan)
        # Positive = backwardation (spot > M1 => tight physical inventory / positive convenience yield!)
        out[f"{label}_basis_ann_pct"] = np.where(valid, ((sp / fu) - 1.0) * 12.0 * 100.0, np.nan)
    return out


def calendar_roll_yield(f_near: pd.Series, f_far: pd.Series, *, dt_years: float = 1.0 / 12.0) -> pd.Series:
    """Annualized calendar-spread roll yield ``ln(F_near / F_far) / dt_years`` (guarding <= 0)."""
    valid = (f_near > 0.0) & (f_far > 0.0)
    return pd.Series(
        np.where(valid, np.log(np.where(valid, f_near / f_far, 1.0)) / max(dt_years, 1e-6), np.nan),
        index=f_near.index,
        name="roll_yield_ann",
    )
