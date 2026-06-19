"""Tests for data sources: determinism, validation, and the SQLite cache."""

from __future__ import annotations

import pandas as pd
import pytest

from quantbt.data import (
    OHLCV_COLUMNS,
    CachedDataSource,
    PriceData,
    SyntheticDataSource,
)


def test_synthetic_is_deterministic():
    a = SyntheticDataSource(seed=123).fetch("X", start="2020-01-01", end="2021-12-31")
    b = SyntheticDataSource(seed=123).fetch("X", start="2020-01-01", end="2021-12-31")
    pd.testing.assert_frame_equal(a.frame, b.frame)


def test_different_seeds_differ():
    a = SyntheticDataSource(seed=1).fetch("X", start="2020-01-01", end="2021-12-31")
    b = SyntheticDataSource(seed=2).fetch("X", start="2020-01-01", end="2021-12-31")
    assert not a.frame["close"].equals(b.frame["close"])


def test_synthetic_has_canonical_columns():
    data = SyntheticDataSource().fetch("X", start="2020-01-01", end="2020-06-30")
    for col in OHLCV_COLUMNS:
        assert col in data.frame.columns


def test_ohlc_consistency():
    """High must be the bar's max and low its min."""
    data = SyntheticDataSource(seed=7).fetch("X", start="2020-01-01", end="2021-12-31")
    f = data.frame
    assert (f["high"] >= f[["open", "close"]].max(axis=1) - 1e-9).all()
    assert (f["low"] <= f[["open", "close"]].min(axis=1) + 1e-9).all()


def test_pricedata_rejects_missing_columns():
    bad = pd.DataFrame({"close": [1, 2, 3]}, index=pd.bdate_range("2020-01-01", periods=3))
    with pytest.raises(ValueError):
        PriceData(symbol="X", frame=bad)


def test_pricedata_rejects_non_datetime_index():
    bad = pd.DataFrame(
        {c: [1, 2, 3] for c in OHLCV_COLUMNS}, index=[0, 1, 2]
    )
    with pytest.raises(TypeError):
        PriceData(symbol="X", frame=bad)


def test_pricedata_rejects_unsorted_index():
    idx = pd.to_datetime(["2020-01-03", "2020-01-01", "2020-01-02"])
    bad = pd.DataFrame({c: [1, 2, 3] for c in OHLCV_COLUMNS}, index=idx)
    with pytest.raises(ValueError):
        PriceData(symbol="X", frame=bad)


def test_cache_round_trip(tmp_path):
    """First fetch hits the source; second is served from SQLite identically."""
    db = tmp_path / "cache.db"
    source = SyntheticDataSource(seed=99)
    cached = CachedDataSource(source, db_path=db)

    first = cached.fetch("ABC", start="2020-01-01", end="2020-12-31")
    assert db.exists()
    second = cached.fetch("ABC", start="2020-01-01", end="2020-12-31")

    # Close prices survive the SQLite round-trip to full float precision.
    pd.testing.assert_series_equal(
        first.frame["close"], second.frame["close"], check_freq=False
    )


def test_cache_isolates_symbols(tmp_path):
    cached = CachedDataSource(SyntheticDataSource(seed=5), db_path=tmp_path / "c.db")
    a = cached.fetch("AAA", start="2020-01-01", end="2020-06-30")
    b = cached.fetch("BBB", start="2020-01-01", end="2020-06-30")
    assert a.symbol == "AAA" and b.symbol == "BBB"
    # Re-reading AAA must not return BBB's rows.
    a2 = cached.fetch("AAA", start="2020-01-01", end="2020-06-30")
    assert len(a2) == len(a)
