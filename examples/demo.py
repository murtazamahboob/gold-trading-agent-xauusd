"""Demo script: train on the first 70% of the synthetic XAUUSD series,
backtest the last 30% (paper only), and print the summary plus the
first trade explained. Run with: python examples/demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from goldtrader.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["demo"]))
