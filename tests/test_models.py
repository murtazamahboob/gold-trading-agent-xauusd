"""Tests: GBM, regime HMM and meta-model."""

import numpy as np

from goldtrader.gbm import GradientBoostedClassifier
from goldtrader.meta import MetaModel
from goldtrader.regime import RegimeDetector


def test_gbm_learns_separable_problem():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 4))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(float)
    model, _ = GradientBoostedClassifier(n_trees=60).fit(
        X[:1000], y[:1000], X[1000:], y[1000:])
    p = model.predict_proba(X[1000:])
    assert np.all((p >= 0) & (p <= 1))
    assert float(np.mean((p > 0.5) == y[1000:])) > 0.90


def test_gbm_early_stopping_truncates():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(800, 3))
    y = (X[:, 0] > 0).astype(float)
    model, history = GradientBoostedClassifier(
        n_trees=100, early_stopping_rounds=5).fit(
        X[:600], y[:600], X[600:], y[600:])
    assert model.n_trees_used_ <= 100
    assert len(history) > 0


def test_gbm_constant_feature_no_crash():
    X = np.ones((100, 3))
    y = np.array([0.0, 1.0] * 50)
    model, _ = GradientBoostedClassifier(n_trees=5).fit(X, y)
    p = model.predict_proba(X)
    assert np.all(np.isfinite(p))


def test_regime_detector_three_states():
    rng = np.random.default_rng(2)
    Z = np.vstack([rng.normal(0, 0.3, (300, 3)),
                   rng.normal(1.5, 0.5, (300, 3)),
                   rng.normal(-1.0, 1.0, (300, 3))])
    det, history = RegimeDetector(n_iter=30).fit(Z)
    assert len(history) >= 2
    assert history[-1] >= history[0] - 1e-6  # log-likelihood improves
    path = det.predict(Z)
    assert set(np.unique(path)) <= {0, 1, 2}
    assert det.state_name(0) == "range"
    assert det.state_name(2) == "high-volatility"


def test_meta_model_fit_predict_approve():
    rng = np.random.default_rng(3)
    n = 400
    sig = rng.uniform(0.3, 0.8, n)
    y = (sig > 0.55).astype(float)
    meta = MetaModel(threshold=0.55)
    meta.fit(sig, np.zeros(n, dtype=int), np.full(n, 0.5), np.zeros(n),
             np.ones(n), np.full(n, 0.1), np.full(n, 5.0), y)
    p = meta.predict_proba(sig, np.zeros(n, dtype=int), np.full(n, 0.5),
                           np.zeros(n), np.ones(n), np.full(n, 0.1),
                           np.full(n, 5.0))
    assert np.all((p >= 0) & (p <= 1))
    assert float(np.mean(meta.approve(sig, np.zeros(n, dtype=int),
                                      np.full(n, 0.5), np.zeros(n), np.ones(n),
                                      np.full(n, 0.1), np.full(n, 5.0)))) > 0.2
