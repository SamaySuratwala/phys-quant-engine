"""Weekly Automated Public Data Refresh Orchestrator for phys-quant-engine.

Runs polite public ingestion + Gen 4.3/4.4 live physical feeds + 11-page PDF whitepaper rebuild.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    py = sys.executable
    steps = [
        [py, "-m", "physquant.cli", "ingest-public"],
        [py, "-m", "physquant.cli", "build-lake", "--tier", "public"],
        [py, "scripts/run_gen4_3_full_api_suite.py"],
        [py, "scripts/run_gen4_4_global_chokepoints.py"],
        [py, "scripts/build_whitepaper_pdf.py"],
    ]
    for cmd in steps:
        print(f"[Weekly Refresh] Running: {' '.join(cmd)}")
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
        if res.returncode != 0:
            print(f"[Weekly Refresh] Step failed with code {res.returncode}: {' '.join(cmd)}")
            return res.returncode
    print("[Weekly Refresh] All public refresh steps completed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
