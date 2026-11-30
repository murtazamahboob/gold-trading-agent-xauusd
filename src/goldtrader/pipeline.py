"""Pipeline — train the signal + meta models and run the backtests.

One place owns the training recipe so the demo, the walk-forward
validation and the CLI all use exactly the same features, labels and
thresholds. Signal model: one GBM over (features, side) pairs, so the
same model scores both directions. Meta model: logistic regression
over the signal probability + regime + context.
"""

from __future__ import annotations

import numpy as np

from goldtrader.backtest import Backtester, BacktestResult
from goldtrader.features import FEATURE_NAMES, build_features
from goldtrader.gbm import GradientBoostedClassifier
from goldtrader.labels import make_labels
from goldtrader.meta import MetaModel
from goldtrader.regime import RegimeDetector
from goldtrader.validation import walk_forward

SIGNAL_THRESHOLD = 0.52


def prepare(bars):
    """Return (X, y_long, y_short, regime, atr_pct, hour_sin, hour_cos,
    spread_atr, min_to_event) aligned by feature row."""
    X, _ = build_features(bars)
    y_long, y_short, _, _ = make_labels(bars)
    # Regime inputs: ADX (idx 6), ATR percentile (idx 16), vol20 (idx 31).
    # The detector itself is fitted inside train_models on TRAIN rows
    # only — fitting it here on the full series would leak test-regime
    # information into every window. prepare() only returns the raw
    # regime inputs (Z).
    Z = X[:, [6, 16, 31]].copy()
    return {
        "X": X, "y_long": y_long, "y_short": y_short, "Z": Z,
        "regime": None, "detector": None,
        "atr_pct": X[:, 16], "hour_sin": X[:, 32], "hour_cos": X[:, 33],
        "spread_atr": X[:, 40], "min_to_event": X[:, 38],
    }


def _signal_dataset(prep, idx):
    """(features, side) -> label, timeouts excluded from training."""
    X, y_long, y_short = prep["X"], prep["y_long"], prep["y_short"]
    rows, labels = [], []
    for k in idx:
        if y_long[k] != 0:
            rows.append(np.concatenate([X[k], [1.0]]))
            labels.append(1 if y_long[k] == 1 else 0)
        if y_short[k] != 0:
            rows.append(np.concatenate([X[k], [-1.0]]))
            labels.append(1 if y_short[k] == 1 else 0)
    return np.array(rows), np.array(labels, dtype=float)


def train_models(prep, train_idx, n_trees: int = 200):
    """Train signal GBM + meta model + regime detector on ``train_idx``."""
    # Regime detector: fitted on train rows only (standardised by the
    # train mean/std), then applied to all rows for scoring.
    z_mean = prep["Z"][train_idx].mean(axis=0)
    z_scale = prep["Z"][train_idx].std(axis=0) + 1e-9
    Z_all = (prep["Z"] - z_mean) / z_scale
    detector = RegimeDetector()
    detector.fit(Z_all[train_idx])
    regime_all = detector.predict(Z_all)
    Xtr, ytr = _signal_dataset(prep, train_idx)
    # Fixed tree count, no validation early-stopping: with a weak, noisy
    # signal the time-ordered validation loss is too noisy to stop on —
    # it truncated the model to a handful of trees and the probabilities
    # never left the prior. Regularisation comes from depth 3, lr 0.05
    # and row/column subsampling; walk-forward OOS is the honest check.
    gbm = GradientBoostedClassifier(n_trees=n_trees, learning_rate=0.05,
                                    max_depth=3, min_child=10)
    gbm.fit(Xtr, ytr)
    # Meta-model training data: the chosen side per train row.
    sig_long = gbm.predict_proba(
        np.column_stack([prep["X"][train_idx], np.ones(len(train_idx))]))
    sig_short = gbm.predict_proba(
        np.column_stack([prep["X"][train_idx], -np.ones(len(train_idx))]))
    choose_long = sig_long >= sig_short
    sig = np.where(choose_long, sig_long, sig_short)
    y_side = np.where(choose_long, prep["y_long"][train_idx],
                      prep["y_short"][train_idx])
    keep = y_side != 0
    meta = MetaModel(threshold=0.55)
    meta.fit(sig[keep], regime_all[train_idx][keep],
             prep["atr_pct"][train_idx][keep], prep["hour_sin"][train_idx][keep],
             prep["hour_cos"][train_idx][keep], prep["spread_atr"][train_idx][keep],
             prep["min_to_event"][train_idx][keep],
             (y_side[keep] == 1).astype(float))
    return {"gbm": gbm, "meta": meta, "regime": regime_all,
            "detector": detector}


def make_decide(prep, models):
    """decide(k) -> (side, signal_prob, meta_prob, regime) for row k."""
    gbm, meta = models["gbm"], models["meta"]
    regime_all = models["regime"]
    X = prep["X"]

    def decide(k: int):
        row = X[k]
        p_long = float(gbm.predict_proba(np.array([np.concatenate([row, [1.0]])]))[0])
        p_short = float(gbm.predict_proba(np.array([np.concatenate([row, [-1.0]])]))[0])
        if max(p_long, p_short) < SIGNAL_THRESHOLD:
            return 0, max(p_long, p_short), 0.0, int(regime_all[k])
        side = 1 if p_long >= p_short else -1
        sig = p_long if side == 1 else p_short
        meta_p = float(meta.predict_proba(
            np.array([sig]), np.array([regime_all[k]]),
            np.array([prep["atr_pct"][k]]), np.array([prep["hour_sin"][k]]),
            np.array([prep["hour_cos"][k]]), np.array([prep["spread_atr"][k]]),
            np.array([prep["min_to_event"][k]]))[0])
        if meta_p < meta.threshold:
            return 0, sig, meta_p, int(regime_all[k])
        return side, sig, meta_p, int(regime_all[k])

    return decide


def pooled_summary(trades, start_equity: float = 10000.0) -> dict:
    """Summary stats over a pooled list of TradeRecords."""
    if not trades:
        return {"trades": 0, "win_rate": 0.0, "profit_factor": 0.0,
                "expectancy_R": 0.0, "total_return_pct": 0.0,
                "max_drawdown_pct": 0.0, "sharpe": 0.0}
    pnls = np.array([t.pnl for t in trades])
    eq = start_equity + np.cumsum(pnls)
    eq = np.concatenate([[start_equity], eq])
    peak = np.maximum.accumulate(eq)
    dd = float(np.max((peak - eq) / peak)) if len(eq) else 0.0
    gross_win = float(pnls[pnls > 0].sum())
    gross_loss = float(-pnls[pnls <= 0].sum())
    # Sharpe on daily-aggregated equity: each trade's pnl lands on its
    # exit day, then daily returns annualised by sqrt(252).
    lo = min(t.bar for t in trades)
    hi = max(t.exit_bar for t in trades)
    n_days = max(1, (hi - lo) // 24 + 1)
    daily_pnl = np.zeros(n_days)
    for t in trades:
        daily_pnl[(t.exit_bar - lo) // 24] += t.pnl
    daily_eq = start_equity + np.cumsum(daily_pnl)
    daily_eq = np.concatenate([[start_equity], daily_eq])
    rets = np.diff(daily_eq) / daily_eq[:-1]
    sharpe = float(np.mean(rets) / np.std(rets) * np.sqrt(252)) if len(rets) > 5 and np.std(rets) > 1e-12 else 0.0
    return {
        "trades": len(trades),
        "win_rate": round(float(np.mean(pnls > 0)), 3),
        "profit_factor": round(gross_win / gross_loss, 3) if gross_loss > 0 else None,
        "expectancy_R": round(float(np.mean([t.pnl_r for t in trades])), 3),
        "total_return_pct": round(float(100 * (eq[-1] / start_equity - 1)), 2),
        "max_drawdown_pct": round(100 * dd, 2),
        "sharpe": round(sharpe, 3),
        "final_equity": round(float(eq[-1]), 2),
    }


def run_walk_forward(bars, prep, cost_mult: float = 1.0, n_windows: int = 6):
    """Walk-forward: retrain per window, backtest the test block."""
    n = len(prep["X"])

    def run_window(train_idx, test_idx):
        models = train_models(prep, train_idx)
        decide = make_decide(prep, models)
        bt = Backtester(bars, cost_mult=cost_mult)
        res = bt.run(decide, start_row=int(test_idx[0]), end_row=int(test_idx[-1]))
        summary = res.summary()
        summary["trades_list"] = res.trades
        # Signal accuracy on the test block (for the leakage audit).
        Xte = prep["X"][test_idx]
        p_long = models["gbm"].predict_proba(
            np.column_stack([Xte, np.ones(len(test_idx))]))
        p_short = models["gbm"].predict_proba(
            np.column_stack([Xte, -np.ones(len(test_idx))]))
        y = np.where(p_long >= p_short, prep["y_long"][test_idx],
                     prep["y_short"][test_idx])
        pred = (np.maximum(p_long, p_short) >= 0.5).astype(int)
        keep = y != 0
        acc = float(np.mean(pred[keep] == (y[keep] == 1))) if keep.any() else 0.0
        summary["signal_accuracy"] = round(acc, 3)
        return summary

    return walk_forward(n, run_window, n_windows=n_windows)


def trend_rule_decide(prep, regime):
    """Baseline candidate: EMA20 slope only (no model, no meta)."""
    def decide(k: int):
        slope = prep["X"][k][0]
        if slope > 0.02:
            return 1, 0.60, 0.60, int(regime[k])
        if slope < -0.02:
            return -1, 0.60, 0.60, int(regime[k])
        return 0, 0.5, 0.0, int(regime[k])
    return decide


def rsi_rule_decide(prep, regime):
    """Baseline candidate: RSI mean reversion (no model, no meta)."""
    def decide(k: int):
        rsi = prep["X"][k][9]
        if rsi < 30:
            return 1, 0.60, 0.60, int(regime[k])
        if rsi > 70:
            return -1, 0.60, 0.60, int(regime[k])
        return 0, 0.5, 0.0, int(regime[k])
    return decide
