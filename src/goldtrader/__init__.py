"""Gold Trading Agent (XAUUSD) — research-grade, paper-trading only.

Pure NumPy, offline, deterministic. Nothing here places a live order:
the execution adapter runs in paper mode by default and refuses to
connect to a broker. This is engineering guidance, not financial advice.
"""

from goldtrader.data import Bars, generate_synthetic_bars, load_bars_csv
from goldtrader.features import build_features, FEATURE_NAMES
from goldtrader.labels import triple_barrier, make_labels
from goldtrader.gbm import GradientBoostedClassifier
from goldtrader.regime import RegimeDetector
from goldtrader.meta import MetaModel
from goldtrader.risk import RiskEngine, RiskGovernor, RiskLimits
from goldtrader.backtest import Backtester, BacktestResult
from goldtrader.validation import walk_forward, deflated_sharpe, monte_carlo_drawdown

__all__ = [
    "Bars", "generate_synthetic_bars", "load_bars_csv",
    "build_features", "FEATURE_NAMES",
    "triple_barrier", "make_labels",
    "GradientBoostedClassifier", "RegimeDetector", "MetaModel",
    "RiskEngine", "RiskGovernor", "RiskLimits",
    "Backtester", "BacktestResult",
    "walk_forward", "deflated_sharpe", "monte_carlo_drawdown",
]

__version__ = "1.0.0"
