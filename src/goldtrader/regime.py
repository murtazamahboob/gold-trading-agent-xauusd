"""Regime detector — Gaussian HMM, 3 states (trend / range / high-vol).

Blueprint §7.6: a Gaussian HMM (or clustering) over ADX, ATR percentile
and return volatility, refit monthly. Implemented from scratch with
scaled forward-backward (Baum-Welch). The state labels are ordered by
fitted volatility after training so state 2 is always the high-vol
state, state 0 the calmest — the names in the report card depend on it.
"""

from __future__ import annotations

import numpy as np


def _logsumexp(a, axis=None):
    m = np.max(a, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis) if axis is not None else float(out)


class RegimeDetector:
    """3-state Gaussian HMM. ``fit`` returns (self, loglik_history)."""

    STATES = ("range", "trend", "high-volatility")

    def __init__(self, n_states: int = 3, n_iter: int = 60, seed: int = 11):
        self.n_states = n_states
        self.n_iter = n_iter
        self.seed = seed

    def fit(self, Z: np.ndarray):
        Z = np.asarray(Z, dtype=float)
        n, d = Z.shape
        rng = np.random.default_rng(self.seed)
        K = self.n_states
        # K-means++-ish init for the means.
        means = np.empty((K, d))
        means[0] = Z[rng.integers(n)]
        for k in range(1, K):
            dist = np.min([np.sum((Z - means[j]) ** 2, axis=1) for j in range(k)], axis=0)
            probs = dist / max(dist.sum(), 1e-12)
            means[k] = Z[rng.choice(n, p=probs)]
        vars_ = np.tile(np.var(Z, axis=0) + 1e-3, (K, 1))
        pi = np.full(K, 1.0 / K)
        A = np.full((K, K), 0.7 / K) + np.eye(K) * 0.3
        A = A / A.sum(axis=1, keepdims=True)
        history = []
        for _ in range(self.n_iter):
            log_b = np.zeros((n, K))
            for k in range(K):
                log_b[:, k] = -0.5 * np.sum(
                    np.log(2 * np.pi * vars_[k]) + (Z - means[k]) ** 2 / vars_[k], axis=1)
            log_alpha = np.zeros((n, K))
            log_alpha[0] = np.log(pi + 1e-12) + log_b[0]
            for t in range(1, n):
                log_alpha[t] = log_b[t] + _logsumexp(
                    log_alpha[t - 1][:, None] + np.log(A + 1e-12), axis=0)
            ll = float(_logsumexp(log_alpha[-1]))
            history.append(ll)
            log_beta = np.zeros((n, K))
            for t in range(n - 2, -1, -1):
                log_beta[t] = _logsumexp(
                    np.log(A + 1e-12) + log_b[t + 1][None, :] + log_beta[t + 1][None, :],
                    axis=1)
            log_gamma = log_alpha + log_beta
            log_gamma -= _logsumexp(log_gamma, axis=1)[:, None]
            gamma = np.exp(log_gamma)
            xi = np.zeros((n - 1, K, K))
            for t in range(n - 1):
                m = (log_alpha[t][:, None] + np.log(A + 1e-12)
                     + log_b[t + 1][None, :] + log_beta[t + 1][None, :])
                xi[t] = np.exp(m - _logsumexp(m))
            pi = gamma[0] / max(gamma[0].sum(), 1e-12)
            A = xi.sum(axis=0) / np.maximum(xi.sum(axis=(0, 2))[:, None], 1e-12)
            for k in range(K):
                w = gamma[:, k]
                means[k] = np.sum(w[:, None] * Z, axis=0) / max(w.sum(), 1e-12)
                vars_[k] = np.sum(w[:, None] * (Z - means[k]) ** 2, axis=0) / max(w.sum(), 1e-12) + 1e-3
            if len(history) > 2 and abs(history[-1] - history[-2]) < 1e-4 * abs(history[-1]):
                break
        # Order states by fitted volatility (variance of the vol feature,
        # column 2) so labels are stable across refits.
        order = np.argsort(vars_[:, 2])
        self.means_ = means[order]
        self.vars_ = vars_[order]
        self.pi_ = pi[order]
        self.A_ = A[np.ix_(order, order)]
        self.loglik_ = history[-1]
        return self, history

    def predict(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=float)
        logp = np.zeros((len(Z), self.n_states))
        for k in range(self.n_states):
            logp[:, k] = -0.5 * np.sum(
                np.log(2 * np.pi * self.vars_[k])
                + (Z - self.means_[k]) ** 2 / self.vars_[k], axis=1)
        # Viterbi decoding.
        n, K = logp.shape
        delta = np.log(self.pi_ + 1e-12) + logp[0]
        psi = np.zeros((n, K), dtype=int)
        for t in range(1, n):
            cand = delta[:, None] + np.log(self.A_ + 1e-12)
            psi[t] = np.argmax(cand, axis=0)
            delta = logp[t] + np.max(cand, axis=0)
        path = np.zeros(n, dtype=int)
        path[-1] = int(np.argmax(delta))
        for t in range(n - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return path

    def state_name(self, state: int) -> str:
        return self.STATES[int(state)]
