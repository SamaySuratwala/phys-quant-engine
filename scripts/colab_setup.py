"""Colab Pro GPU / High-RAM bootstrap helper for phys-quant-engine.

Usage inside a Google Colab Pro cell:
    !python scripts/colab_setup.py
"""

from __future__ import annotations

import os
import subprocess
import sys


def main() -> None:
    os.environ["PHYSQUANT_COMPUTE_TIER"] = "colab"
    cmds = [
        [sys.executable, "-m", "pip", "install", "-q", "-e", ".[ml,dev]"],
    ]
    for cmd in cmds:
        subprocess.run(cmd, check=True)
    try:
        import psutil  # type: ignore[import-untyped]

        ram_gb = psutil.virtual_memory().total / (1024**3)
        print(f"Colab runtime ready | RAM={ram_gb:.1f} GB | Tier=colab")
    except ImportError:
        print("Colab runtime ready | Tier=colab")


if __name__ == "__main__":
    main()
