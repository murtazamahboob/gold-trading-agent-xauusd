"""Triple-barrier labels — blueprint §7.5.

For each candidate entry bar, TP at +1.5 ATR, SL at -1.0 ATR, 24-bar
time limit. Label is whichever barrier is touched first; if both are
touched in the same bar the stop is assumed first (conservative).
Timeouts return 0.
"""

from __future__ import annotations

import numpy as np


def triple_barrier(close, high, low, atr, i: int, side: int,
                   tp_mult: float = 1.5, sl_mult: float = 1.0,
                   horizon: int = 24) -> tuple[int, int]:
    entry = close[i]
    tp = entry + side * tp_mult * atr[i]
    sl = entry - side * sl_mult * atr[i]
    end = min(i + 1 + horizon, len(close))
    for j in range(i + 1, end):
        if side == 1:
            hit_tp = high[j] >= tp
            hit_sl = low[j] <= sl
        else:
            hit_tp = low[j] <= tp
            hit_sl = high[j] >= sl
        if hit_tp and hit_sl:
            return -1, j
        if hit_tp:
            return 1, j
        if hit_sl:
            return -1, j
    return 0, min(i + horizon, len(close) - 1)


def make_labels(bars, X_offset: int = 250, tp_mult: float = 1.5,
                sl_mult: float = 1.0, horizon: int = 24):
    """Labels for both sides at every feature row.

    Returns ``(y_long, y_short, exit_bar)`` aligned with the rows of
    :func:`goldtrader.features.build_features` (feature row ``k``
    corresponds to bar ``k + X_offset``). A trade is entered at the
    *next* bar's open, so the label is computed from entry bar
    ``k + X_offset`` — the bar whose close the features already know.
    """
    from goldtrader.features import _atr
    atr = np.maximum(_atr(bars.high, bars.low, bars.close, 14), 1e-6)
    n_feat = len(bars.close) - X_offset
    y_long = np.zeros(n_feat, dtype=int)
    y_short = np.zeros(n_feat, dtype=int)
    exit_long = np.zeros(n_feat, dtype=int)
    exit_short = np.zeros(n_feat, dtype=int)
    for k in range(n_feat):
        i = k + X_offset
        if i + 1 >= len(bars.close):
            continue
        y_long[k], exit_long[k] = triple_barrier(
            bars.close, bars.high, bars.low, atr, i, 1, tp_mult, sl_mult, horizon)
        y_short[k], exit_short[k] = triple_barrier(
            bars.close, bars.high, bars.low, atr, i, -1, tp_mult, sl_mult, horizon)
    return y_long, y_short, exit_long, exit_short
