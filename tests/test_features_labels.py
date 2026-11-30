"""Tests: features (no look-ahead) and triple-barrier labels."""

import numpy as np

from goldtrader.data import generate_synthetic_bars
from goldtrader.features import FEATURE_NAMES, build_features, leakage_check
from goldtrader.labels import make_labels, triple_barrier


def test_feature_shape_and_names():
    bars = generate_synthetic_bars(n=1000)
    X, names = build_features(bars)
    assert names == FEATURE_NAMES
    assert X.shape == (750, len(FEATURE_NAMES))
    assert np.all(np.isfinite(X))


def test_features_shifted_one_bar():
    # A feature row must not contain its own bar's information: row 0
    # corresponds to bar 250, so changing bar 250's own close must
    # leave it unchanged (it may only use bars up to 249).
    # (An earlier version of this test wrongly asserted row 0 is all
    # zeros — row 0 legitimately carries 249 bars of warm-up history.)
    from dataclasses import replace

    bars = generate_synthetic_bars(n=300)
    X, _ = build_features(bars)
    assert X.shape[0] == 50
    moved = replace(bars, close=bars.close.copy())
    moved.close[250] *= 1.05
    moved.high[250] *= 1.05
    moved.low[250] *= 1.05
    X2, _ = build_features(moved)
    assert np.allclose(X[0], X2[0])


def test_leakage_check():
    bars = generate_synthetic_bars(n=1000)
    assert leakage_check(bars, cut=700) is True


def test_triple_barrier_take_profit():
    close = np.array([100.0, 100.0, 101.0, 102.0, 103.0])
    high = close + 0.5
    low = close - 0.5
    atr = np.ones(5)
    # TP at +1.5, SL at -1.0 from entry 100: bar 2 high 101.5 touches
    # TP exactly (101.5 >= 101.5, inclusive like the stop-loss test).
    label, exit_bar = triple_barrier(close, high, low, atr, 0, side=1)
    assert label == 1 and exit_bar == 2


def test_triple_barrier_stop_loss():
    close = np.array([100.0, 100.0, 99.0, 98.0, 97.0])
    high = close + 0.5
    low = close - 0.5
    atr = np.ones(5)
    label, exit_bar = triple_barrier(close, high, low, atr, 0, side=1)
    assert label == -1 and exit_bar == 2


def test_triple_barrier_timeout():
    close = np.full(30, 100.0)
    high = close + 0.2
    low = close - 0.2
    atr = np.ones(30)
    label, exit_bar = triple_barrier(close, high, low, atr, 0, side=1, horizon=24)
    assert label == 0 and exit_bar == 24


def test_triple_barrier_both_touched_is_stop():
    close = np.array([100.0, 100.0, 100.0])
    high = np.array([100.0, 102.0, 100.0])
    low = np.array([100.0, 98.0, 100.0])
    atr = np.ones(3)
    label, _ = triple_barrier(close, high, low, atr, 0, side=1)
    assert label == -1  # conservative: stop first


def test_make_labels_aligned_with_features():
    bars = generate_synthetic_bars(n=1000)
    X, _ = build_features(bars)
    y_long, y_short, _, _ = make_labels(bars)
    assert len(y_long) == len(X) == len(y_short)
    assert set(np.unique(y_long)) <= {-1, 0, 1}
    assert set(np.unique(y_short)) <= {-1, 0, 1}
