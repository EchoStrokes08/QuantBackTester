"""Tests for the engine -- especially the anti-look-ahead guarantee."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantbt.engine import Backtester, CostModel
from quantbt.engine.portfolio import simulate
from quantbt.strategies import BuyAndHold, Momentum, Strategy


class _ConstantLong(Strategy):
    """Always signals fully long (for accounting tests)."""

    name = "const_long"

    def generate_signals(self, frame: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=frame.index)


def test_positions_are_signals_shifted_by_one(price_data):
    """The core guarantee: a signal at t is acted on at t+1, never the same bar."""
    strat = Momentum(lookback=60)
    bt = Backtester()
    result = bt.run(price_data, strat)
    raw_signals = strat.generate_signals(price_data.frame)
    expected = raw_signals.shift(1).fillna(0.0)
    pd.testing.assert_series_equal(
        result.positions, expected, check_names=False
    )


def test_first_position_is_flat(price_data):
    # With nothing before bar 0, we cannot hold a position on bar 0.
    result = Backtester().run(price_data, _ConstantLong())
    assert result.positions.iloc[0] == 0.0


def test_costs_reduce_returns(price_data):
    """A frictional backtest must never beat the same run with zero costs."""
    strat = Momentum(lookback=60)
    free = Backtester(cost_model=CostModel(0.0, 0.0)).run(price_data, strat)
    costly = Backtester(cost_model=CostModel(10.0, 5.0)).run(price_data, strat)
    assert costly.net_returns.sum() < free.net_returns.sum()
    # Gross is identical; only costs differ.
    pd.testing.assert_series_equal(
        free.gross_returns, costly.gross_returns, check_names=False
    )


def test_zero_cost_gross_equals_net(price_data):
    result = Backtester(cost_model=CostModel(0.0, 0.0)).run(price_data, _ConstantLong())
    # Constant-long has a single entry on bar 1, then never trades again, so
    # with zero costs net == gross everywhere.
    pd.testing.assert_series_equal(
        result.gross_returns, result.net_returns, check_names=False
    )


def test_buy_and_hold_matches_benchmark(price_data):
    """Buy & hold (held from bar 1) should track the asset's own return path."""
    result = Backtester(cost_model=CostModel(0.0, 0.0)).run(price_data, BuyAndHold())
    # The benchmark equity is the asset return compounded from bar 0; the
    # strategy enters on bar 1, so compare from bar 1 onward.
    strat_path = (1 + result.net_returns.iloc[1:]).cumprod()
    asset_path = (1 + result.asset_returns.iloc[1:]).cumprod()
    np.testing.assert_allclose(strat_path.values, asset_path.values, rtol=1e-10)


def test_equity_starts_at_initial_capital(price_data):
    bt = Backtester(initial_capital=50_000.0)
    result = bt.run(price_data, Momentum(lookback=60))
    # First bar is flat, so equity equals capital exactly.
    assert result.equity.iloc[0] == pytest.approx(50_000.0)


def test_compare_sorted_by_sharpe(price_data):
    strategies = [Momentum(lookback=30), Momentum(lookback=120), BuyAndHold()]
    table = Backtester().compare(price_data, strategies)
    assert list(table["sharpe"]) == sorted(table["sharpe"], reverse=True)
    assert "sharpe" in table.columns and len(table) == 3


def test_simulate_turnover_costs_direct():
    idx = pd.bdate_range("2020-01-01", periods=4)
    positions = pd.Series([1.0, 1.0, 0.0, 1.0], index=idx)  # trade, hold, exit, re-enter
    asset_returns = pd.Series([0.0, 0.01, -0.02, 0.03], index=idx)
    out = simulate(positions, asset_returns, CostModel(commission_bps=10, slippage_bps=0))
    # turnover = [1, 0, 1, 1] -> three traded units at 10 bps = 0.001 each.
    expected_costs = pd.Series([0.001, 0.0, 0.001, 0.001], index=idx)
    pd.testing.assert_series_equal(out["costs"], expected_costs, check_names=False)


def test_comparison_table_shape(price_data):
    result = Backtester().run(price_data, Momentum(lookback=60))
    table = result.comparison_table()
    assert list(table.columns) == ["strategy", "buy_and_hold"]
    assert "sharpe" in table.index
