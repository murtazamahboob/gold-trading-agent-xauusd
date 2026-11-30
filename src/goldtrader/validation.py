"""Validation — blueprint §7.7. NumPy + stdlib only (no scipy).

Walk-forward testing with purging + embargo, parameter stability,
Monte Carlo trade resampling, and the deflated Sharpe ratio
(Bailey & López de Prado, 2014). A single lucky backtest is never
reported on its own: every window is shown separately in the honest
report card.
"""

from __future__ import annotations

import math

import numpy as np


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def purged_split(n: int, test_start: int, test_end: int, horizon: int = 24,
                 embargo_pct: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Train/test indices with label-overlap purging + embargo.

    Training rows whose 24-bar label window overlaps the test block are
    removed, plus an embargo of ~1% of samples after each test block.
    """
    test = np.arange(test_start, test_end)
    embargo = max(1, int(embargo_pct * n))
    train = np.array([i for i in range(n)
                      if i + horizon < test_start or i > test_end + embargo])
    return train, test


def walk_forward_windows(n: int, n_windows: int = 6, train_frac: float = 0.55,
                         test_frac: float = 0.075):
    """Rolling (train_end, test_start, test_end) windows over ``n`` rows.

    Each window trains on the preceding ``train_frac`` of the series and
    tests on the next ``test_frac`` block, rolling forward.
    """
    train_len = int(n * train_frac)
    test_len = int(n * test_frac)
    step = test_len
    windows = []
    start = 0
    for _ in range(n_windows):
        test_start = start + train_len
        test_end = min(test_start + test_len, n)
        if test_end - test_start < 50:
            break
        windows.append((start, test_start, test_end))
        start += step
    return windows


def walk_forward(n: int, run_window, n_windows: int = 6):
    """Run ``run_window(train_idx, test_idx) -> dict`` on each window."""
    results = []
    for train_start, test_start, test_end in walk_forward_windows(n, n_windows):
        train, test = purged_split(n, test_start, test_end)
        train = train[train >= train_start]
        out = run_window(train, test)
        out = dict(out)
        out.update({"train_start": int(train_start), "test_start": int(test_start),
                    "test_end": int(test_end), "n_train": int(len(train)),
                    "n_test": int(len(test))})
        results.append(out)
    return results


def deflated_sharpe(returns: np.ndarray, n_trials: int, sharpe: float | None = None) -> float:
    """Deflated Sharpe ratio (Bailey & López de Prado 2014).

    Adjusts the observed Sharpe for the number of strategy variants
    tried (multiple-testing correction). Returns the deflated Sharpe;
    values below ~0 mean the result is indistinguishable from luck
    after accounting for the trials.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 10:
        return 0.0
    if sharpe is None:
        sd = float(np.std(r))
        sharpe = float(np.mean(r) / sd) if sd > 1e-12 else 0.0
    skew = float(((r - r.mean()) ** 3).mean() / (np.std(r) ** 3 + 1e-12))
    kurt = float(((r - r.mean()) ** 4).mean() / (np.std(r) ** 4 + 1e-12))
    n = len(r)
    sr_std = math.sqrt((1 - skew * sharpe + (kurt - 1) / 4 * sharpe ** 2) / max(n - 1, 1))
    # Expected maximum Sharpe under the null over n_trials, Euler-Mascheroni.
    gamma = 0.5772156649
    expected_max = math.sqrt(2 * math.log(n_trials)) if n_trials > 1 else 0.0
    expected_max -= (gamma + math.log(math.log(max(n_trials, 2)))) / (2 * math.sqrt(2 * math.log(max(n_trials, 2)))) if n_trials > 2 else 0.0
    z = (sharpe - expected_max * sr_std) / max(sr_std, 1e-12) if sr_std > 1e-12 else 0.0
    # Deflated Sharpe: SR * P(SR_true > 0 | trials) approx via CDF.
    return float(sharpe * _norm_cdf(z))


def monte_carlo_drawdown(trades_pnl: np.ndarray, n_sims: int = 2000,
                         seed: int = 3) -> dict:
    """Shuffle trade order 2,000x; report worst-case drawdowns.

    Resampling trade order (not returns) keeps each trade's size and
    outcome intact while destroying any lucky sequencing.
    """
    pnl = np.asarray(trades_pnl, dtype=float)
    if len(pnl) == 0:
        return {"median_max_dd": 0.0, "p95_max_dd": 0.0, "worst_max_dd": 0.0,
                "prob_ruin_10pct": 0.0}
    rng = np.random.default_rng(seed)
    equity0 = 10000.0
    dds, ruins = [], 0
    for _ in range(n_sims):
        eq = equity0 + np.cumsum(rng.permutation(pnl))
        eq = np.concatenate([[equity0], eq])
        peak = np.maximum.accumulate(eq)
        dd = float(np.max((peak - eq) / peak))
        dds.append(dd)
        if dd >= 0.10:
            ruins += 1
    dds = np.array(dds)
    return {
        "median_max_dd": round(float(np.median(dds)), 4),
        "p95_max_dd": round(float(np.quantile(dds, 0.95)), 4),
        "worst_max_dd": round(float(np.max(dds)), 4),
        "prob_ruin_10pct": round(float(ruins / n_sims), 3),
    }


def parameter_stability(base_metrics: dict, perturbed: list[dict]) -> dict:
    """Check performance degrades gently under ±20% parameter changes."""
    base_pf = base_metrics.get("profit_factor") or 0.0
    pfs = [p.get("profit_factor") or 0.0 for p in perturbed]
    return {
        "base_profit_factor": round(float(base_pf), 3),
        "perturbed_profit_factors": [round(float(p), 3) for p in pfs],
        "min_perturbed_pf": round(float(min(pfs)) if pfs else 0.0, 3),
        "stable": bool(pfs and min(pfs) > 0.8 and max(pfs) < base_pf * 2.0 + 0.5),
    }
