"""Daily Zero-LLM Maritime AIS Accumulation + Cross-Bubble Health Watchdog.

Designed for Windows Task Scheduler (`PhysQuant_Daily_AIS_And_Health`, daily 08:00 local):
  1. Appends today's live Open Waters 6-chokepoint AIS snapshot into gitignored
     `data/ais/openwaters_chokepoint_history.parquet` so maritime congestion time-series
     compounds automatically every single day.
  2. Executes `C:\\quant\\run_bubble_health.py --telegram-on-fail` to alert Telegram strictly
     if any repository isolation rule, dirty tree, or scheduled task breaks.
  3. Writes append-only run log inside gitignored `data/ais/daily_ais_health.log`.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

load_dotenv(REPO_ROOT / ".env", override=False)
if (REPO_ROOT.parent / ".env.local").exists():
    load_dotenv(REPO_ROOT.parent / ".env.local", override=False)

from physquant.data.gen5_1_deep_squeeze import persist_openwaters_global_ais_history  # noqa: E402


def main() -> int:
    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    ais_path = REPO_ROOT / "data" / "ais" / "openwaters_chokepoint_history.parquet"
    log_path = REPO_ROOT / "data" / "ais" / "daily_ais_health.log"
    ais_res = persist_openwaters_global_ais_history(ais_path)

    health_script = REPO_ROOT.parent / "run_bubble_health.py"
    hc_rc = 0
    if health_script.exists():
        proc = subprocess.run([sys.executable, str(health_script), "--telegram-on-fail"], capture_output=True, text=True, timeout=60)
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
