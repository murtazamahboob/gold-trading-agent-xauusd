"""Data: synthetic XAUUSD bars + CSV loading + quality checks.

The bundled data is synthetic, seeded and deterministic — clearly labelled
as such. It is a stand-in for broker history (MetaTrader 5 / OANDA /
Dukascopy) so the whole pipeline runs offline with no account and no
network. The generator builds regime segments (trend-up, trend-down,
range, high-volatility crash, rally) with persistent drift, because a
trend signal can only be honestly tested on data where trends persist.
Real history must be loaded through :func:`load_bars_csv` and passes the
same quality checks.

All timestamps are UTC, hourly bars.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field

import numpy as np

SECONDS_PER_BAR = 3600


@dataclass
class Bars:
    """One aligned OHLCV series plus cross-asset / context columns."""

    timestamp: np.ndarray  # int64, seconds since epoch (UTC)
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    spread: np.ndarray  # price units (e.g. 0.35 = $0.35)
    tick_volume: np.ndarray
    dxy: np.ndarray  # synthetic dollar index level
    yield10: np.ndarray  # synthetic US 10Y yield, percent
    vix: np.ndarray
    sentiment: np.ndarray  # -1..1 headline sentiment score
    minutes_to_event: np.ndarray  # minutes to next high-impact event
    minutes_since_event: np.ndarray
    synthetic: bool = True

    def __len__(self) -> int:
        return int(len(self.close))


def _regime_segments(n: int, rng: np.random.Generator):
    """Yield (start, end, drift_per_bar, vol_per_bar) regime blocks."""
    # Fixed regime script (fractions of the series) so the demo is
    # reproducible and covers the blueprint's regime-coverage list:
    # crash, rate-hike-style chop, and a long gold run.
    script = [
        (0.00, 0.08, 0.00000, 0.0016),   # range
        (0.08, 0.16, 0.00045, 0.0022),   # rally
        (0.16, 0.22, -0.00090, 0.0045),  # crash (high vol)
        (0.22, 0.34, 0.00035, 0.0020),   # recovery rally
        (0.34, 0.46, 0.00000, 0.0012),   # range
        (0.46, 0.54, -0.00040, 0.0024),  # rate-hike-style downtrend
        (0.54, 0.62, 0.00005, 0.0015),   # chop
        (0.62, 0.78, 0.00050, 0.0021),   # long gold run
        (0.78, 0.88, -0.00030, 0.0028),  # pullback
        (0.88, 1.00, 0.00028, 0.0019),   # rally into the end
    ]
    out = []
    for a, b, drift, vol in script:
        out.append((int(a * n), int(b * n), drift, vol))
    return out


def generate_synthetic_bars(n: int = 8000, seed: int = 42,
                            start_price: float = 1950.0) -> Bars:
    """Generate ``n`` hourly synthetic XAUUSD bars (seeded, deterministic)."""
    rng = np.random.default_rng(seed)
    log_ret = np.zeros(n)
    for start, end, drift, vol in _regime_segments(n, rng):
        seg = slice(start, max(end, start + 1))
        # AR(1) drift persistence: trends persist for a few bars, which is
        # what a trend-following signal can legitimately exploit.
        eps = rng.normal(0.0, 1.0, end - start)
        ar = np.zeros(end - start)
        for i in range(1, len(ar)):
            ar[i] = 0.35 * ar[i - 1] + eps[i]
        log_ret[seg] = drift + vol * ar
    log_price = np.log(start_price) + np.cumsum(log_ret)
    close = np.exp(log_price)
    # Intraday range: open = previous close, high/low from bar volatility.
    open_ = np.empty(n)
    open_[0] = close[0] / np.exp(log_ret[0])
    open_[1:] = close[:-1]
    bar_vol = np.abs(log_ret) + rng.normal(0.0006, 0.0004, n).clip(0.0002)
    high = np.maximum(open_, close) * (1.0 + 0.6 * bar_vol)
    low = np.minimum(open_, close) * (1.0 - 0.6 * bar_vol)

    # Cross-asset context: DXY moves against gold, yields drift slowly.
    dxy = 104.0 - 180.0 * (log_price - log_price[0]) + rng.normal(0, 0.15, n).cumsum() * 0.02
    yield10 = 4.2 + 0.4 * np.sin(np.arange(n) / 900.0) + rng.normal(0, 0.02, n).cumsum() * 0.01
    vix = np.clip(16.0 + 6.0 * np.abs(log_ret) * 400 + rng.normal(0, 1.5, n), 9.0, 45.0)
    sentiment = np.clip(np.convolve(rng.normal(0, 0.3, n), np.ones(12) / 12.0, mode="same"), -1, 1)
    spread = np.clip(0.30 + 0.25 * np.abs(log_ret) * 300 + rng.normal(0, 0.05, n), 0.18, 1.20)
    tick_volume = rng.integers(800, 5200, n).astype(float)

    # High-impact events every ~5 days, at a fixed offset inside the week.
    minutes_to_event = np.full(n, 7200.0)
    minutes_since_event = np.full(n, 7200.0)
    for ev in range(120, n, 120):
        for k in range(max(0, ev - 48), min(n, ev + 48)):
            minutes_to_event[k] = abs(ev - k) * 60.0
            minutes_since_event[k] = (k - ev) * 60.0 if k >= ev else 7200.0
    timestamp = (1_700_000_000 + np.arange(n) * SECONDS_PER_BAR).astype(np.int64)
    return Bars(timestamp=timestamp, open=open_, high=high, low=low, close=close,
                spread=spread, tick_volume=tick_volume, dxy=dxy, yield10=yield10,
                vix=vix, sentiment=sentiment,
                minutes_to_event=minutes_to_event,
                minutes_since_event=minutes_since_event, synthetic=True)


def load_bars_csv(path: str) -> Bars:
    """Load real bars from CSV.

    Columns (header required): timestamp (ISO or epoch seconds, UTC),
    open, high, low, close, spread, tick_volume, dxy, yield10, vix,
    sentiment, minutes_to_event, minutes_since_event. Missing context
    columns are filled with neutral values; price columns are required.
    """
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path}: no data rows")
    import datetime

    def _ts(value: str) -> int:
        try:
            return int(float(value))
        except ValueError:
            return int(datetime.datetime.fromisoformat(
                value.replace("Z", "+00:00")).timestamp())

    n = len(rows)
    get = lambda col, default: np.array(
        [float(r.get(col) or default) for r in rows], dtype=float)
    return Bars(
        timestamp=np.array([_ts(r["timestamp"]) for r in rows], dtype=np.int64),
        open=get("open", 0.0), high=get("high", 0.0), low=get("low", 0.0),
        close=get("close", 0.0), spread=get("spread", 0.35),
        tick_volume=get("tick_volume", 1000.0), dxy=get("dxy", 104.0),
        yield10=get("yield10", 4.2), vix=get("vix", 16.0),
        sentiment=get("sentiment", 0.0),
        minutes_to_event=get("minutes_to_event", 7200.0),
        minutes_since_event=get("minutes_since_event", 7200.0),
        synthetic=False,
    )


@dataclass
class QualityReport:
    duplicates: int = 0
    gaps: int = 0
    bad_ticks: int = 0
    non_positive_prices: int = 0
    messages: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.duplicates == 0 and self.bad_ticks == 0 and self.non_positive_prices == 0


def check_quality(bars: Bars, atr: np.ndarray | None = None) -> QualityReport:
    """Blueprint §7.3 checks: duplicates, gaps, bad ticks, bad prices."""
    rep = QualityReport()
    ts = bars.timestamp
    rep.duplicates = int(len(ts) - len(np.unique(ts)))
    if rep.duplicates:
        rep.messages.append(f"{rep.duplicates} duplicate timestamps")
    diffs = np.diff(ts)
    expected = SECONDS_PER_BAR
    rep.gaps = int(np.sum(diffs != expected))
    if rep.gaps:
        rep.messages.append(f"{rep.gaps} non-hourly gaps (weekends/holidays are normal)")
    rep.non_positive_prices = int(np.sum(
        (bars.open <= 0) | (bars.high <= 0) | (bars.low <= 0) | (bars.close <= 0)))
    if rep.non_positive_prices:
        rep.messages.append(f"{rep.non_positive_prices} non-positive prices")
    if atr is not None:
        ret = np.abs(np.diff(np.log(bars.close), prepend=np.log(bars.close[0])))
        # Bad tick: a bar moves >8 ATR and immediately reverses.
        spike = ret > 8.0 * np.maximum(atr, 1e-9)
        rev = np.zeros_like(spike)
        rev[:-1] = np.sign(np.diff(np.log(bars.close))) != np.sign(
            np.diff(np.log(bars.close), prepend=np.log(bars.close[0]))[1:])
        rep.bad_ticks = int(np.sum(spike & rev))
        if rep.bad_ticks:
            rep.messages.append(f"{rep.bad_ticks} bad ticks (>8 ATR with reversal)")
    return rep
