"""Features — blueprint §7.4, computed from closed bars only.

Every feature row ``i`` uses information known at the close of bar ``i``
and nothing later: indicators are computed on the full series and then
shifted by one bar, so a model trained on row ``i`` can never see bar
``i``'s close. :func:`leakage_check` proves this by recomputing the
features on truncated data and comparing.
"""

from __future__ import annotations

import numpy as np

FEATURE_NAMES = [
    "ema20_slope_atr", "ema50_slope_atr", "ema200_slope_atr",
    "ema20_dist_atr", "ema50_dist_atr", "ema200_dist_atr",
    "adx14", "di_plus", "di_minus",
    "rsi14", "rsi_slope",
    "macd_hist", "macd_hist_change",
    "stoch_k", "stoch_d",
    "atr14", "atr_pct100",
    "bb_width", "bb_pct_b",
    "dist_prev_day_high_atr", "dist_prev_day_low_atr",
    "dist_prev_week_high_atr", "dist_prev_week_low_atr",
    "vwap_dist_atr",
    "ret1", "ret3", "ret5", "ret10", "ret20", "ret50",
    "vol10", "vol20",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "corr_dxy20", "corr_dxy60", "beta_dxy20", "yield_change_1d",
    "min_to_event", "min_since_event",
    "spread_atr", "tick_vol_ratio",
    "sentiment", "vix",
]


def _ema(x: np.ndarray, period: int) -> np.ndarray:
    alpha = 2.0 / (period + 1.0)
    out = np.empty_like(x, dtype=float)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1.0 - alpha) * out[i - 1]
    return out


def _sma(x: np.ndarray, period: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=float)
    c = np.concatenate([[0.0], np.cumsum(x)])
    out[period - 1:] = (c[period:] - c[:-period]) / period
    return out


def _atr(high, low, close, period: int = 14) -> np.ndarray:
    prev = np.concatenate([[close[0]], close[:-1]])
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev), np.abs(low - prev)))
    return _ema(tr, period)


def _rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    d = np.diff(close, prepend=close[0])
    gain = np.clip(d, 0, None)
    loss = np.clip(-d, 0, None)
    ag = _ema(gain, period)
    al = _ema(loss, period)
    rs = ag / np.maximum(al, 1e-12)
    return 100.0 - 100.0 / (1.0 + rs)


def _adx(high, low, close, period: int = 14):
    prev_high = np.concatenate([[high[0]], high[:-1]])
    prev_low = np.concatenate([[low[0]], low[:-1]])
    prev_close = np.concatenate([[close[0]], close[:-1]])
    up = high - prev_high
    down = prev_low - low
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    atr = _ema(tr, period)
    plus_di = 100.0 * _ema(plus_dm, period) / np.maximum(atr, 1e-12)
    minus_di = 100.0 * _ema(minus_dm, period) / np.maximum(atr, 1e-12)
    dx = 100.0 * np.abs(plus_di - minus_di) / np.maximum(plus_di + minus_di, 1e-12)
    return _ema(dx, period), plus_di, minus_di


def _rolling_corr(a: np.ndarray, b: np.ndarray, window: int) -> np.ndarray:
    out = np.zeros_like(a)
    for i in range(window, len(a)):
        x, y = a[i - window:i], b[i - window:i]
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            out[i] = 0.0
        else:
            out[i] = np.corrcoef(x, y)[0, 1]
    return out


def _rolling_beta(a: np.ndarray, b: np.ndarray, window: int) -> np.ndarray:
    out = np.zeros_like(a)
    for i in range(window, len(a)):
        x, y = a[i - window:i], b[i - window:i]
        vx = np.var(x)
        out[i] = float(np.cov(x, y)[0, 1] / vx) if vx > 1e-12 else 0.0
    return out


def _pct_rank(x: np.ndarray, window: int = 100) -> np.ndarray:
    out = np.zeros_like(x)
    for i in range(len(x)):
        lo = max(0, i - window + 1)
        out[i] = float(np.mean(x[lo:i + 1] <= x[i]))
    return out


def build_features(bars) -> tuple[np.ndarray, list[str]]:
    """Return (X, names) with X[i] known only at bar i's close.

    Rows before bar 250 (EMA200 warm-up) are dropped; the returned X is
    already shifted by one bar relative to the raw indicators.
    """
    close, high, low = bars.close, bars.high, bars.low
    n = len(close)
    atr = _atr(high, low, close, 14)
    atr = np.maximum(atr, 1e-6)
    ema20, ema50, ema200 = _ema(close, 20), _ema(close, 50), _ema(close, 200)
    adx, di_p, di_m = _adx(high, low, close, 14)
    rsi = _rsi(close, 14)
    macd_line = _ema(close, 12) - _ema(close, 26)
    macd_sig = _ema(macd_line, 9)
    macd_hist = macd_line - macd_sig
    lowest = np.array([np.min(low[max(0, i - 13):i + 1]) for i in range(n)])
    highest = np.array([np.max(high[max(0, i - 13):i + 1]) for i in range(n)])
    raw_k = 100.0 * (close - lowest) / np.maximum(highest - lowest, 1e-12)
    stoch_k = _sma(raw_k, 3)
    stoch_d = _sma(stoch_k, 3)
    sma20 = _sma(close, 20)
    std20 = np.array([np.std(close[max(0, i - 19):i + 1]) for i in range(n)])
    bb_upper, bb_lower = sma20 + 2 * std20, sma20 - 2 * std20
    bb_width = (bb_upper - bb_lower) / np.maximum(atr, 1e-9)
    bb_pct_b = (close - bb_lower) / np.maximum(bb_upper - bb_lower, 1e-12)
    logc = np.log(close)
    rets = {w: np.concatenate([np.zeros(w), logc[w:] - logc[:-w]])
            for w in (1, 3, 5, 10, 20, 50)}
    vol10 = np.array([np.std(rets[1][max(0, i - 9):i + 1]) for i in range(n)])
    vol20 = np.array([np.std(rets[1][max(0, i - 19):i + 1]) for i in range(n)])
    day_high = np.array([np.max(high[max(0, i - 23):i + 1]) for i in range(n)])
    day_low = np.array([np.min(low[max(0, i - 23):i + 1]) for i in range(n)])
    week_high = np.array([np.max(high[max(0, i - 119):i + 1]) for i in range(n)])
    week_low = np.array([np.min(low[max(0, i - 119):i + 1]) for i in range(n)])
    # VWAP over the last 24 bars (typical volume proxy = tick volume).
    tp = (high + low + close) / 3.0
    vwap = np.array([
        np.sum(tp[max(0, i - 23):i + 1] * bars.tick_volume[max(0, i - 23):i + 1])
        / max(np.sum(bars.tick_volume[max(0, i - 23):i + 1]), 1e-9)
        for i in range(n)])
    hour = (bars.timestamp // 3600) % 24
    dow = (bars.timestamp // 86400 + 4) % 7  # 1970-01-01 was a Thursday
    dxy_ret = np.diff(np.log(np.maximum(bars.dxy, 1e-9)), prepend=0.0)
    cols = [
        (ema20 - np.concatenate([[ema20[0]], ema20[:-1]])) / atr,
        (ema50 - np.concatenate([[ema50[0]], ema50[:-1]])) / atr,
        (ema200 - np.concatenate([[ema200[0]], ema200[:-1]])) / atr,
        (close - ema20) / atr, (close - ema50) / atr, (close - ema200) / atr,
        adx, di_p, di_m,
        rsi, np.concatenate([[0.0], np.diff(rsi)]),
        macd_hist / atr, np.concatenate([[0.0], np.diff(macd_hist)]) / atr,
        stoch_k, stoch_d,
        atr, _pct_rank(atr, 100),
        bb_width, bb_pct_b,
        (day_high - close) / atr, (close - day_low) / atr,
        (week_high - close) / atr, (close - week_low) / atr,
        (close - vwap) / atr,
        rets[1], rets[3], rets[5], rets[10], rets[20], rets[50],
        vol10, vol20,
        np.sin(2 * np.pi * hour / 24.0), np.cos(2 * np.pi * hour / 24.0),
        np.sin(2 * np.pi * dow / 7.0), np.cos(2 * np.pi * dow / 7.0),
        _rolling_corr(rets[1], dxy_ret, 20), _rolling_corr(rets[1], dxy_ret, 60),
        _rolling_beta(rets[1], dxy_ret, 20),
        np.concatenate([np.zeros(24), bars.yield10[24:] - bars.yield10[:-24]]),
        np.clip(bars.minutes_to_event / 1440.0, 0, 5),
        np.clip(bars.minutes_since_event / 1440.0, 0, 5),
        bars.spread / atr,
        bars.tick_volume / np.maximum(_sma(bars.tick_volume, 50), 1e-9),
        bars.sentiment, bars.vix / 20.0,
    ]
    raw = np.column_stack(cols)
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    # Shift by one bar: row i may only use bars up to i - 1.
    shifted = np.vstack([np.zeros((1, raw.shape[1])), raw[:-1]])
    start = 250
    return shifted[start:], FEATURE_NAMES


def leakage_check(bars, cut: int) -> bool:
    """Recompute features on bars[:cut] and compare with the full run.

    Returns True when the truncated run matches the full run on the
    overlapping rows — proof no future bar leaks into any feature row.
    """
    full, _ = build_features(bars)
    from dataclasses import replace
    import copy
    sub = copy.copy(bars)
    for f in ("timestamp", "open", "high", "low", "close", "spread",
              "tick_volume", "dxy", "yield10", "vix", "sentiment",
              "minutes_to_event", "minutes_since_event"):
        setattr(sub, f, getattr(bars, f)[:cut])
    part, _ = build_features(sub)
    overlap = min(len(full), len(part))
    # Full-run rows for bars 250..cut-1 are part rows 0..cut-251.
    return bool(np.allclose(full[:overlap], part[:overlap], atol=1e-9))
