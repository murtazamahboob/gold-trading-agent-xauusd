"""Replay mode (Part 3) — step through any past day candle by candle
with the model's view at each moment. Debugging and teaching tool:
for each bar it shows the close, the signal probabilities for both
sides, the meta verdict, the regime and what the risk engine said.
"""

from __future__ import annotations

import numpy as np


def replay_day(bars, prep, models, day_start_bar: int, n_bars: int = 24):
    """Replay ``n_bars`` bars starting at ``day_start_bar``.

    Returns a list of per-bar dicts. Feature row for bar ``b`` is
    ``b - 250``.
    """
    from goldtrader.pipeline import make_decide
    decide = make_decide(prep, models)
    out = []
    for b in range(day_start_bar, min(day_start_bar + n_bars, len(bars.close))):
        k = b - 250
        if k < 0 or k >= len(prep["X"]):
            continue
        side, sig_p, meta_p, regime = decide(k)
        out.append({
            "bar": b,
            "close": round(float(bars.close[b]), 2),
            "side": int(side),
            "signal_prob": round(float(sig_p), 3),
            "meta_prob": round(float(meta_p), 3),
            "regime": ("range", "trend", "high-volatility")[regime],
            "spread": round(float(bars.spread[b]), 2),
            "minutes_to_event": float(bars.minutes_to_event[b]),
        })
    return out
