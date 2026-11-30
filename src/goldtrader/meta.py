"""Meta-model — blueprint §7.6.

A logistic regression (NumPy gradient descent, L2) that sees the
primary signal probability, the regime, volatility, session, spread
and time-to-event, and predicts whether this specific signal is likely
to hit its take-profit before its stop. A trade is taken only when the
meta probability is at least ``threshold`` (blueprint 0.55–0.65).
"""

from __future__ import annotations

import numpy as np


class MetaModel:
    def __init__(self, threshold: float = 0.60, lr: float = 0.05,
                 epochs: int = 300, l2: float = 1e-3, seed: int = 5):
        self.threshold = threshold
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.coef_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def _design(self, signal_prob, regime, atr_pct, hour_sin, hour_cos,
                spread_atr, min_to_event):
        regime_oh = np.zeros((len(signal_prob), 3))
        regime_oh[np.arange(len(signal_prob)), np.asarray(regime, dtype=int)] = 1.0
        return np.column_stack([
            np.asarray(signal_prob, dtype=float),
            regime_oh,
            np.asarray(atr_pct, dtype=float),
            np.asarray(hour_sin, dtype=float),
            np.asarray(hour_cos, dtype=float),
            np.asarray(spread_atr, dtype=float),
            np.clip(np.asarray(min_to_event, dtype=float), 0, 5),
        ])

    def fit(self, signal_prob, regime, atr_pct, hour_sin, hour_cos,
            spread_atr, min_to_event, y):
        X = self._design(signal_prob, regime, atr_pct, hour_sin, hour_cos,
                         spread_atr, min_to_event)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0) + 1e-9
        Xs = (X - self.mean_) / self.scale_
        Xb = np.column_stack([np.ones(len(Xs)), Xs])
        rng = np.random.default_rng(self.seed)
        w = rng.normal(0, 0.01, Xb.shape[1])
        y = np.asarray(y, dtype=float)
        for _ in range(self.epochs):
            p = 1.0 / (1.0 + np.exp(-np.clip(Xb @ w, -30, 30)))
            grad = Xb.T @ (p - y) / len(y) + self.l2 * np.concatenate([[0.0], w[1:]])
            w = w - self.lr * grad
        self.coef_ = w
        return self

    def predict_proba(self, signal_prob, regime, atr_pct, hour_sin, hour_cos,
                      spread_atr, min_to_event) -> np.ndarray:
        X = self._design(signal_prob, regime, atr_pct, hour_sin, hour_cos,
                         spread_atr, min_to_event)
        Xs = (X - self.mean_) / self.scale_
        Xb = np.column_stack([np.ones(len(Xs)), Xs])
        return 1.0 / (1.0 + np.exp(-np.clip(Xb @ self.coef_, -30, 30)))

    def approve(self, *args) -> np.ndarray:
        return self.predict_proba(*args) >= self.threshold
