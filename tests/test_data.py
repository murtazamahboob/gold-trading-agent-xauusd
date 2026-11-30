"""Tests: data generation, CSV loading and quality checks."""

import numpy as np
import pytest

from goldtrader.data import (Bars, check_quality, generate_synthetic_bars,
                            load_bars_csv)


def test_synthetic_deterministic():
    a = generate_synthetic_bars(n=500, seed=42)
    b = generate_synthetic_bars(n=500, seed=42)
    assert np.array_equal(a.close, b.close)
    assert np.array_equal(a.timestamp, b.timestamp)
    assert a.synthetic is True
    assert len(a) == 500


def test_synthetic_prices_positive_and_ordered():
    bars = generate_synthetic_bars(n=500)
    assert np.all(bars.close > 0)
    assert np.all(bars.high >= np.maximum(bars.open, bars.close))
    assert np.all(bars.low <= np.minimum(bars.open, bars.close))
    assert np.all(np.diff(bars.timestamp) == 3600)


def test_quality_ok_on_synthetic():
    bars = generate_synthetic_bars(n=500)
    rep = check_quality(bars)
    assert rep.duplicates == 0
    assert rep.non_positive_prices == 0
    assert rep.bad_ticks == 0


def test_quality_flags_duplicates_and_bad_prices():
    bars = generate_synthetic_bars(n=200)
    bars.timestamp = bars.timestamp.copy()
    bars.timestamp[5] = bars.timestamp[4]
    bars.close = bars.close.copy()
    bars.close[10] = -1.0
    rep = check_quality(bars)
    assert rep.duplicates == 1
    assert rep.non_positive_prices == 1
    assert not rep.ok


def test_load_csv_roundtrip(tmp_path):
    bars = generate_synthetic_bars(n=50)
    path = tmp_path / "bars.csv"
    with open(path, "w") as fh:
        fh.write("timestamp,open,high,low,close,spread,tick_volume,dxy,yield10,vix,sentiment,minutes_to_event,minutes_since_event\n")
        for i in range(50):
            fh.write(f"{bars.timestamp[i]},{bars.open[i]},{bars.high[i]},{bars.low[i]},"
                     f"{bars.close[i]},{bars.spread[i]},{bars.tick_volume[i]},{bars.dxy[i]},"
                     f"{bars.yield10[i]},{bars.vix[i]},{bars.sentiment[i]},"
                     f"{bars.minutes_to_event[i]},{bars.minutes_since_event[i]}\n")
    loaded = load_bars_csv(str(path))
    assert loaded.synthetic is False
    assert np.allclose(loaded.close, bars.close)
    assert np.allclose(loaded.open, bars.open)


def test_load_csv_empty(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("timestamp,open,high,low,close\n")
    with pytest.raises(ValueError):
        load_bars_csv(str(path))
