"""North Sea & Norwegian Sea Maritime Tanker AIS Congestion & Floating-Storage Analytics (Gen 4.2).

Strictly classifies raw AIS vessel feeds using official IMO shipType codes:
  - 80-89: Tankers (Crude Oil, Refined Products, LNG, LPG, Chemical Tankers)
  - 70-79: Dry Bulk & General Cargo Carriers

Computes physical freight/supply-chain telemetry:
  1. Anchored / Moored Floating-Storage Ratio (speed < 0.5 kt or navStatus in {1=At Anchor, 5=Moored}).
  2. Speed Regime Breakdown (slow-steaming 2-10 kt vs. normal 10-14 kt vs. fast >14 kt) — direct
     real-time proxy for freight tightness & bunker fuel economics.
  3. Corridor Density across North Sea / Skagerrak (<62N), Norwegian Sea (62-68N), and Arctic /
     Hammerfest-Melkoya LNG Corridor (>68N).

Source Attribution: BarentsWatch / Norwegian Coastal Administration Live AIS.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def classify_imo_vessel_class(ship_type: int | None) -> str:
    st = int(ship_type or 0)
    if 80 <= st <= 89:
        if st in (81, 82, 83, 84):
            return "Tanker_Hazmat_LNG_Chem"
        return "Tanker_Oil_Product"
    if 70 <= st <= 79:
        return "DryBulk_Cargo"
    return "Other"


def analyze_barentswatch_ais_snapshot(vessels: list[dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Transform live BarentsWatch AIS records into strictly IMO-filtered Tanker/Cargo analytics."""
    rows: list[dict[str, Any]] = []
    for v in vessels:
        st = int(v.get("shipType") or 0)
        vclass = classify_imo_vessel_class(st)
        if vclass == "Other":
            continue
        lat = v.get("latitude")
        lon = v.get("longitude")
        if lat is None or lon is None:
            continue
        sog = float(v.get("speedOverGround") or 0.0)
        nav = int(v.get("navigationalStatus") if v.get("navigationalStatus") is not None else -1)
        is_stationary = (sog < 0.5) or (nav in (1, 5))
        if is_stationary:
            regime = "Anchored_Moored"
        elif sog < 2.0:
            regime = "Drifting_Maneuvering"
        elif sog < 10.0:
            regime = "Slow_Steaming"
        elif sog <= 14.0:
            regime = "Normal_Transit"
        else:
            regime = "Fast_Transit"

        lat_f = float(lat)
        if lat_f < 62.0:
            corridor = "North_Sea_Skagerrak"
        elif lat_f <= 68.0:
            corridor = "Norwegian_Sea_Mid"
        else:
            corridor = "Arctic_Melkoya_Barents"

        rows.append(
            {
                "mmsi": str(v.get("mmsi") or ""),
                "name": str(v.get("name") or "").strip(),
                "ship_type": st,
                "vessel_class": vclass,
                "is_tanker": vclass.startswith("Tanker"),
                "lat": lat_f,
                "lon": float(lon),
                "sog_kt": sog,
                "speed_regime": regime,
                "corridor": corridor,
                "stream": str(v.get("stream") or "unknown"),
                "msgtime": str(v.get("msgtime") or ""),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df, {
            "attribution": "BarentsWatch / Norwegian Coastal Administration Live AIS",
            "total_vessels_observed": len(vessels),
            "tankers_total": 0,
            "cargo_bulk_total": 0,
        }

    tankers = df[df["is_tanker"]]
    cargo = df[~df["is_tanker"]]
    t_underway = tankers[tankers["sog_kt"] >= 2.0]
    t_anchored = tankers[tankers["speed_regime"] == "Anchored_Moored"]

    summary: dict[str, Any] = {
        "attribution": "BarentsWatch / Norwegian Coastal Administration Live AIS",
        "total_vessels_observed": int(len(vessels)),
        "commodity_vessels_filtered": int(len(df)),
        "tankers": {
            "total": int(len(tankers)),
            "oil_product_tankers": int((tankers["vessel_class"] == "Tanker_Oil_Product").sum()),
            "hazmat_lng_chem_tankers": int((tankers["vessel_class"] == "Tanker_Hazmat_LNG_Chem").sum()),
            "underway_ge_2kt": int(len(t_underway)),
            "anchored_or_moored": int(len(t_anchored)),
            "anchored_congestion_ratio_pct": round(100.0 * len(t_anchored) / max(len(tankers), 1), 1),
            "mean_underway_speed_kt": round(float(t_underway["sog_kt"].mean()), 2) if not t_underway.empty else 0.0,
            "median_underway_speed_kt": round(float(np.median(t_underway["sog_kt"])), 2) if not t_underway.empty else 0.0,
            "speed_regimes": {str(k): int(v) for k, v in tankers["speed_regime"].value_counts().items()},
            "corridors": {str(k): int(v) for k, v in tankers["corridor"].value_counts().items()},
        },
        "dry_bulk_cargo": {
            "total": int(len(cargo)),
            "underway_ge_2kt": int((cargo["sog_kt"] >= 2.0).sum()),
            "anchored_or_moored": int((cargo["speed_regime"] == "Anchored_Moored").sum()),
            "corridors": {str(k): int(v) for k, v in cargo["corridor"].value_counts().items()},
        },
        "stream_coverage": {str(k): int(v) for k, v in df["stream"].value_counts().items()},
    }
    return df, summary


def summarize_chokepoint_historic_traffic(
    live_summary: dict[str, Any],
    historic_chokepoints: dict[str, Any],
) -> dict[str, Any]:
    """Combine live North Sea IMO Tanker congestion with 7-day BarentsWatch NLOD historic chokepoint transits."""
    cps = historic_chokepoints.get("chokepoints") or {}
    ranked = sorted(
        ((name, int(val.get("unique_vessels_window", 0)), float(val.get("daily_transit_rate", 0.0))) for name, val in cps.items()),
        key=lambda x: -x[1],
    )
    total_transits = sum(x[1] for x in ranked)
    return {
        "attribution": "BarentsWatch / Norwegian Coastal Administration Live + Historic AIS (NLOD)",
        "window_days": historic_chokepoints.get("window_days", 7),
        "live_tankers_total": (live_summary.get("tankers") or {}).get("total", 0),
        "live_tankers_anchored_pct": (live_summary.get("tankers") or {}).get("anchored_congestion_ratio_pct", 0.0),
        "total_chokepoint_vessel_transits_window": int(total_transits),
        "busiest_chokepoint": ranked[0][0] if ranked else None,
        "chokepoint_ranking": [
            {"chokepoint": n, "unique_vessels": cnt, "daily_rate": rate} for n, cnt, rate in ranked
        ],
        "melkoya_arctic_lng_transits": (cps.get("Melkoya_Arctic_LNG") or {}).get("unique_vessels_window", 0),
    }
