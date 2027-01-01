"""Daily Zero-LLM Maritime AIS Accumulation + Cross-Bubble Health Watchdog.

Designed for Windows Task Scheduler (`PhysQuant_Daily_AIS_And_Health`, daily 08:00 local):
  1. Appends today's live Open Waters 6-chokepoint AIS snapshot into gitignored
     `data/ais/openwaters_chokepoint_history.parquet` so maritime congestion time-series
     compounds automatically every single day.
  2. Executes `run_bubble_health.py --telegram-on-fail` (resolved via `BUBBLE_HEALTH_SCRIPT`
     or `00_Command_Center\run_bubble_health.py`) to alert Telegram strictly
     if any repository isolation rule, dirty tree, or scheduled task breaks.
  3. Writes append-only run log inside gitignored `data/ais/daily_ais_health.log`.
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

for _env_p in (
    REPO_ROOT / ".env",
    REPO_ROOT.parent / ".env.local",
    Path.home() / ".motomachi-runtime" / "secrets" / "phys_quant_engine.env",
    Path.home() / ".motomachi-runtime" / "secrets" / ".env.local",
):
    if _env_p.exists():
        load_dotenv(_env_p, override=False)

from physquant.data.gen5_1_deep_squeeze import persist_openwaters_global_ais_history  # noqa: E402


def main() -> int:
    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    ais_path = REPO_ROOT / "data" / "ais" / "openwaters_chokepoint_history.parquet"
    log_path = REPO_ROOT / "data" / "ais" / "daily_ais_health.log"
    ais_res = persist_openwaters_global_ais_history(ais_path)

    health_candidates = [
        Path(os.environ["BUBBLE_HEALTH_SCRIPT"]) if os.environ.get("BUBBLE_HEALTH_SCRIPT") else Path(),
        REPO_ROOT.parents[2] / "00_Command_Center" / "run_bubble_health.py",
        REPO_ROOT.parent / "run_bubble_health.py",
    ]
    health_script = next((p for p in health_candidates if str(p) and p.is_file()), None)
    hc_rc = 0
    if health_script is not None:
        proc = subprocess.run([sys.executable, "-B", str(health_script), "--telegram-on-fail"], capture_output=True, text=True, timeout=180)
        hc_rc = int(proc.returncode)

    line = (
        f"[{ts}] ais_ok={ais_res.get('ok')} tankers={ais_res.get('total_tankers_this_run', 0)} "
        f"cargo={ais_res.get('total_cargo_this_run', 0)} chokepoints={ais_res.get('chokepoints_logged', 0)} "
        f"rows_total={ais_res.get('history_rows_total', 0)} health_rc={hc_rc}\n"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
    print(line.strip())
    return 0 if ais_res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
