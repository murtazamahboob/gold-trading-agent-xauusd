"""Gradient-boosted decision trees from scratch (NumPy only).

Binary log-loss boosting with depth-limited regression trees, row
subsampling, column subsampling and early stopping on a time-ordered
validation fold — the blueprint's LightGBM baseline, reimplemented so
the project stays offline with no extra dependency. Thresholds are
chosen from per-feature quantiles, which keeps training fast on
thousands of rows.
"""

from __future__ import annotations

import numpy as np


class _Tree:
    def __init__(self, depth: int = 3, min_child: int = 10, n_bins: int = 16):
        self.depth = depth
        self.min_child = min_child
        self.n_bins = n_bins

    def fit(self, X, g, h):
        self._nodes = []
        self._fit_node(X, g, h, np.arange(len(X)), 0)
        return self

    def _fit_node(self, X, g, h, idx, depth):
        node = {"value": float(-np.sum(g[idx]) / max(np.sum(h[idx]), 1e-9))}
        if depth >= self.depth or len(idx) < 2 * self.min_child:
            self._nodes.append(node)
            return len(self._nodes) - 1
        best = None  # (gain, feature, threshold, left_idx, right_idx)
        total_g, total_h = float(np.sum(g[idx])), float(np.sum(h[idx]))
        base = total_g * total_g / max(total_h, 1e-9)
        for f in range(X.shape[1]):
            col = X[idx, f]
            order = np.argsort(col)
            sorted_col = col[order]
            cs_g = np.cumsum(g[idx][order])
            cs_h = np.cumsum(h[idx][order])
            positions = np.unique(
                (np.linspace(0.05, 0.95, self.n_bins) * (len(idx) - 1)).astype(int))
            for pos in positions:
                if pos < self.min_child or len(idx) - pos < self.min_child:
                    continue
                t = float(sorted_col[pos])
                gl, hl = float(cs_g[pos]), float(cs_h[pos])
                gr, hr = total_g - gl, total_h - hl
                gain = gl * gl / max(hl, 1e-9) + gr * gr / max(hr, 1e-9) - base
                if best is None or gain > best[0]:
                    best = (gain, f, t, idx[order[:pos + 1]], idx[order[pos + 1:]])
        if best is None or best[0] <= 1e-9:
            self._nodes.append(node)
            return len(self._nodes) - 1
        _, f, t, left, right = best
        node.update({"feature": f, "threshold": t})
        node_id = len(self._nodes)
        self._nodes.append(node)
        node["left"] = self._fit_node(X, g, h, left, depth + 1)
        node["right"] = self._fit_node(X, g, h, right, depth + 1)
        return node_id

    def predict_raw(self, X):
        out = np.zeros(len(X))
        for i, row in enumerate(X):
            node = self._nodes[0]
            while "feature" in node:
                node = self._nodes[node["left"] if row[node["feature"]] < node["threshold"] else node["right"]]
            out[i] = node["value"]
        return out


class GradientBoostedClassifier:
    """Binary classifier: P(y=1). ``fit`` returns (self, history)."""

    def __init__(self, n_trees: int = 150, learning_rate: float = 0.08,
                 max_depth: int = 3, min_child: int = 10,
                 subsample: float = 0.8, colsample: float = 0.8,
                 early_stopping_rounds: int = 25, seed: int = 7):
        self.n_trees = n_trees
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child = min_child
        self.subsample = subsample
        self.colsample = colsample
        self.early_stopping_rounds = early_stopping_rounds
        self.seed = seed
        self.trees_: list[_Tree] = []
        self.features_: list[np.ndarray] = []
        self.base_score_: float = 0.0
        self.n_trees_used_: int = 0

    @staticmethod
    def _logloss(y, p):
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def fit(self, X, y, X_val=None, y_val=None):
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        prior = float(np.clip(np.mean(y), 1e-3, 1 - 1e-3))
        self.base_score_ = float(np.log(prior / (1 - prior)))
        raw = np.full(len(X), self.base_score_)
        best_val, best_round, wait = np.inf, 0, 0
        history = []
        for t in range(self.n_trees):
            p = 1.0 / (1.0 + np.exp(-np.clip(raw, -30, 30)))
            g = p - y
            h = np.maximum(p * (1 - p), 1e-6)
            rows = rng.choice(len(X), size=max(10, int(self.subsample * len(X))), replace=False)
            cols = rng.choice(X.shape[1], size=max(1, int(self.colsample * X.shape[1])), replace=False)
            tree = _Tree(self.max_depth, self.min_child).fit(X[rows][:, cols], g[rows], h[rows])
            raw = raw + self.learning_rate * tree.predict_raw(X[:, cols])
            self.trees_.append(tree)
            self.features_.append(cols)
            self.n_trees_used_ = t + 1
            if X_val is not None:
                val_loss = self._logloss(y_val, self.predict_proba(X_val))
                history.append(val_loss)
                if val_loss < best_val - 1e-5:
                    best_val, best_round, wait = val_loss, t, 0
                else:
                    wait += 1
                    if wait >= self.early_stopping_rounds:
                        break
        self.trees_ = self.trees_[:best_round + 1] if X_val is not None else self.trees_
        self.features_ = self.features_[:best_round + 1] if X_val is not None else self.features_
        self.n_trees_used_ = len(self.trees_)
        return self, history

    def predict_raw(self, X):
        X = np.asarray(X, dtype=float)
        raw = np.full(len(X), self.base_score_)
        for tree, cols in zip(self.trees_, self.features_):
            raw = raw + self.learning_rate * tree.predict_raw(X[:, cols])
        return raw

    def predict_proba(self, X):
        raw = self.predict_raw(X)
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -30, 30)))
