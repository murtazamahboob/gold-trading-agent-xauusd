"""Tests: pipeline integration (train -> decide -> backtest) and replay."""

import numpy as np

from goldtrader.data import generate_synthetic_bars
from goldtrader.pipeline import (make_decide, pooled_summary, prepare,
                                 rsi_rule_decide, run_walk_forward,
                                 train_models, trend_rule_decide)
from goldtrader.replay import replay_day


def _small_prep(n=2500):
    bars = generate_synthetic_bars(n=n)
    return bars, prepare(bars)


def test_prepare_shapes():
    bars, prep = _small_prep()
    n = len(prep["X"])
    assert prep["X"].shape[1] == 46
    assert len(prep["y_long"]) == n == len(prep["y_short"])
    assert prep["Z"].shape == (n, 3)
    assert prep["regime"] is None  # fitted in train_models, not here


def test_train_models_and_decide():
    bars, prep = _small_prep()
    n = len(prep["X"])
    models = train_models(prep, np.arange(0, int(n * 0.7)), n_trees=30)
    assert models["gbm"].n_trees_used_ == 30
    assert set(np.unique(models["regime"])) <= {0, 1, 2}
    decide = make_decide(prep, models)
    side, sig_p, meta_p, regime = decide(int(n * 0.8))
    assert side in (-1, 0, 1)
    assert 0.0 <= sig_p <= 1.0 and 0.0 <= meta_p <= 1.0
    assert regime in (0, 1, 2)


def test_pooled_summary_math():
    from goldtrader.backtest import TradeRecord
    trades = [TradeRecord(bar=300 + i, side=1, entry=2000.0, exit=2006.0,
                          exit_bar=305 + i, exit_reason="tp", size_lots=0.1,
                          pnl=60.0, pnl_r=1.0, signal_prob=0.6,
                          meta_prob=0.7, regime=1, spread=0.35)
              for i in range(4)]
    trades.append(TradeRecord(bar=400, side=-1, entry=2000.0, exit=2004.0,
                              exit_bar=405, exit_reason="sl", size_lots=0.1,
                              pnl=-40.0, pnl_r=-1.0, signal_prob=0.6,
                              meta_prob=0.7, regime=1, spread=0.35))
    s = pooled_summary(trades)
    assert s["trades"] == 5
    assert s["win_rate"] == 0.8
    assert s["profit_factor"] == 6.0  # 240 / 40


def test_rule_baselines_decide():
    bars, prep = _small_prep()
    n = len(prep["X"])
    models = train_models(prep, np.arange(0, int(n * 0.7)), n_trees=10)
    regime = models["regime"]
    for fn in (trend_rule_decide, rsi_rule_decide):
        decide = fn(prep, regime)
        side, _, _, _ = decide(int(n * 0.8))
        assert side in (-1, 0, 1)


def test_walk_forward_two_windows():
    bars, prep = _small_prep(n=3000)
    windows = run_walk_forward(bars, prep, n_windows=2)
    assert len(windows) == 2
    for w in windows:
        assert "trades" in w and "signal_accuracy" in w
        assert 0.0 <= w["signal_accuracy"] <= 1.0


def test_replay_day_rows():
    bars, prep = _small_prep()
    n = len(prep["X"])
    models = train_models(prep, np.arange(0, int(n * 0.7)), n_trees=10)
    rows = replay_day(bars, prep, models, day_start_bar=2000, n_bars=10)
    assert len(rows) == 10
    assert rows[0]["bar"] == 2000
    assert rows[0]["regime"] in ("range", "trend", "high-volatility")
