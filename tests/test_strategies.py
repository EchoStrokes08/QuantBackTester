"""Tests for the strategy layer: signal validity and causality."""

from __future__ import annotations

import pandas as pd
import pytest

from quantbt.strategies import (
    STRATEGIES,
    BuyAndHold,
    MeanReversion,
    Momentum,
    MovingAverageCrossover,
    RSIStrategy,
)

ALL_LONG_ONLY = [
    MovingAverageCrossover(fast=10, slow=50),
    Momentum(lookback=60),
    MeanReversion(window=20, entry_z=1.5, exit_z=0.25),
    RSIStrategy(period=14),
    BuyAndHold(),
]


@pytest.mark.parametrize("strategy", ALL_LONG_ONLY, ids=lambda s: s.name)
def test_signals_aligned_to_index(strategy, price_data):
    sig = strategy.generate_signals(price_data.frame)
    assert isinstance(sig, pd.Series)
    assert sig.index.equals(price_data.frame.index)


@pytest.mark.parametrize("strategy", ALL_LONG_ONLY, ids=lambda s: s.name)
def test_signals_within_unit_range(strategy, price_data):
    sig = strategy.generate_signals(price_data.frame)
    assert sig.min() >= -1.0 - 1e-9
    assert sig.max() <= 1.0 + 1e-9


@pytest.mark.parametrize("strategy", ALL_LONG_ONLY, ids=lambda s: s.name)
def test_no_nan_in_signals(strategy, price_data):
    # Warm-up is encoded as flat (0.0), never NaN, so the engine can't trip.
    sig = strategy.generate_signals(price_data.frame)
    assert not sig.isna().any()


def test_long_only_never_shorts(price_data):
    for strat in ALL_LONG_ONLY:
        sig = strat.generate_signals(price_data.frame)
        assert (sig >= 0).all()


def test_allow_short_can_go_negative(price_data):
    strat = Momentum(lookback=60, allow_short=True)
    sig = strat.generate_signals(price_data.frame)
    assert sig.min() < 0  # at least one short period over 8 years


def test_warmup_region_is_flat(price_data):
    strat = MovingAverageCrossover(fast=10, slow=100)
    sig = strat.generate_signals(price_data.frame)
    # Before `slow` bars there isn't enough data -> must be flat.
    assert (sig.iloc[:99] == 0).all()


def test_causality_truncation_invariance(price_data):
    """A causal signal at time t must not change if future data is removed.

    We compute signals on the full history, then on the history truncated at
    bar 500, and require the overlapping prefix to match. If a strategy peeked
    at the future, truncating would change earlier signals.
    """
    frame = price_data.frame
    for strat_cls, kwargs in [
        (MovingAverageCrossover, {"fast": 10, "slow": 50}),
        (Momentum, {"lookback": 60}),
        (MeanReversion, {"window": 20, "entry_z": 1.5, "exit_z": 0.25}),
        (RSIStrategy, {"period": 14}),
    ]:
        full = strat_cls(**kwargs).generate_signals(frame)
        truncated = strat_cls(**kwargs).generate_signals(frame.iloc[:500])
        pd.testing.assert_series_equal(
            full.iloc[:500], truncated, check_names=False
        )


def test_invalid_params_rejected():
    with pytest.raises(ValueError):
        MovingAverageCrossover(fast=100, slow=20)  # fast must be < slow
    with pytest.raises(ValueError):
        MeanReversion(window=20, entry_z=0.5, exit_z=1.0)  # entry must be > exit
    with pytest.raises(ValueError):
        RSIStrategy(oversold=80, overbought=20)  # oversold must be < overbought


def test_registry_is_complete():
    assert set(STRATEGIES) == {
        "ma_crossover", "momentum", "mean_reversion", "rsi", "buy_and_hold"
    }


@pytest.mark.parametrize("cls", [MovingAverageCrossover, Momentum, MeanReversion, RSIStrategy])
def test_param_grids_instantiate(cls, price_data):
    """Every parameter combination in a grid must build and run."""
    import itertools

    grid = cls.param_grid()
    keys = list(grid)
    for combo in itertools.product(*grid.values()):
        params = dict(zip(keys, combo))
        try:
            strat = cls(**params)
        except ValueError:
            continue  # some combinations are intentionally invalid
        sig = strat.generate_signals(price_data.frame)
        assert len(sig) == len(price_data.frame)
