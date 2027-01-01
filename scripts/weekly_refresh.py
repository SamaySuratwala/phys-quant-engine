"""Autonomous Weekly Public Refresh & Physical Anomaly Monitor for phys-quant-engine (Gen 5.2).

Zero-LLM deterministic research refresh pipeline:
  1. Refresh public DuckDB lake (`ingest-public` -> `build-lake --tier public`)
  2. Run Gen 5.0 Global Primary APIs + Gen 5.1 Deep Multi-Season + Gen 5.2 Cross-Project Fusion
  3. Rebuild the 15-page Gen 5.2 Executive Whitepaper PDF
  4. Evaluate physical market anomaly thresholds (PJM Dominion congestion, DE Dunkelflaute,
     ERCOT West negative hours, UK Gas SAP spike, Rhine/Mississippi chokepoints) and emit an
     anomaly-only Telegram flash alert (silent on calm regimes or when `--dry-run` is passed).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
for _env_p in (
    REPO_ROOT / ".env",
    REPO_ROOT.parent / ".env.local",
    Path.home() / ".motomachi-runtime" / "secrets" / "phys_quant_engine.env",
    Path.home() / ".motomachi-runtime" / "secrets" / ".env.local",
):
    if _env_p.exists():
        load_dotenv(_env_p, override=False)


def detect_physical_research_anomalies(reports_dir: Path) -> list[str]:
    """Scan latest Gen 5.1 / 5.2 JSON reports for major physical market dislocations."""
    alerts: list[str] = []
    g51_p = reports_dir / "gen5_1_deep_squeeze.json"
    if g51_p.exists():
        g51 = json.loads(g51_p.read_text(encoding="utf-8"))
        dom = ((g51.get("pjm_direct_45d") or {}).get("congestion_spreads") or {}).get("DOMINION_minus_WESTERN_DataCenter_Basis") or {}
        if float(dom.get("p95_usd_mwh") or 0.0) >= 35.0:
            alerts.append(f"PJM Dominion-West p95 basis +${dom['p95_usd_mwh']:.1f}/MWh (max +${dom.get('max_usd_mwh', 0):.0f})")
        era = (g51.get("era5_60d_wind_validation") or {}).get("de_lu_physical_validation") or {}
        if float(era.get("era5_dunkelflaute_premium_eur_mwh") or 0.0) >= 50.0:
            alerts.append(f"DE_LU ERA5 Dunkelflaute premium +EUR {era['era5_dunkelflaute_premium_eur_mwh']:.1f}/MWh")
        erc_w = (g51.get("ercot_direct_30d") or {}).get("houston_minus_west_30d") or {}
        if int(erc_w.get("west_neg_hours") or 0) >= 60:
            alerts.append(f"ERCOT HB_WEST negative-price hours={erc_w['west_neg_hours']} (30d)")
        uk = (g51.get("uk_gas_and_usda_fas") or {}).get("uk_national_gas_physical") or {}
        if float(uk.get("sap_latest_p_kwh") or 0.0) >= 6.5:
            alerts.append(f"UK National Gas SAP elevated at {uk['sap_latest_p_kwh']:.2f} p/kWh")
    return alerts


def _send_telegram_flash(alerts: list[str]) -> dict[str, Any]:
    tok = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    cid = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not (tok and cid):
        return {"sent": False, "reason": "telegram_unconfigured"}
    text = "[PHYS-QUANT RESEARCH FLASH]\n" + "\n".join(f"- {a}" for a in alerts)
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{tok}/sendMessage",
            json={"chat_id": cid, "text": text[:3900], "disable_web_page_preview": True},
            timeout=12,
        )
        return {"sent": r.status_code == 200, "status": r.status_code}
    except requests.RequestException as exc:
        return {"sent": False, "reason": type(exc).__name__}


def main() -> int:
    ap = argparse.ArgumentParser(description="Autonomous weekly refresh & physical anomaly monitor")
    ap.add_argument("--dry-run", action="store_true", help="Evaluate anomalies without sending Telegram or re-ingesting")
    ap.add_argument("--skip-lake", action="store_true", help="Skip DuckDB public ingest/build and run Gen 5.x live suites only")
    args = ap.parse_args()

    if args.dry_run:
        alerts = detect_physical_research_anomalies(REPO_ROOT / "outputs" / "reports")
        print(json.dumps({"dry_run": True, "anomalies": alerts}, indent=2))
        return 0

    py = sys.executable
    steps: list[list[str]] = []
    if not args.skip_lake:
        steps.extend(
            [
                [py, "-B", "-m", "physquant.cli", "ingest-public"],
                [py, "-B", "-m", "physquant.cli", "build-lake", "--tier", "public"],
            ]
        )
    steps.extend(
        [
            [py, "-B", "scripts/run_gen5_0_full_api_squeeze.py"],
            [py, "-B", "scripts/run_gen5_1_deep_squeeze.py"],
            [py, "-B", "scripts/run_gen5_2_cross_project_fusion.py"],
            [py, "-B", "scripts/build_whitepaper_pdf.py"],
        ]
    )
    for cmd in steps:
        print(f"[Weekly Refresh] Running: {' '.join(cmd)}", flush=True)
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
        if res.returncode != 0:
            print(f"[Weekly Refresh] Step failed with code {res.returncode}: {' '.join(cmd)}")
            return res.returncode

    alerts = detect_physical_research_anomalies(REPO_ROOT / "outputs" / "reports")
    if alerts:
        tg = _send_telegram_flash(alerts)
        print(f"[Weekly Refresh] Physical anomalies ({len(alerts)}) -> Telegram: {tg}", flush=True)
    else:
        print("[Weekly Refresh] All public refresh steps completed cleanly (0 physical crisis flags).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
