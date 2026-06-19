"""Smoke tests for the plotting layer.

We don't assert pixels -- we assert that every figure builds without error and
that saving writes a non-empty file. The Agg backend (set inside the module)
keeps this headless-safe.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pytest

from quantbt.analytics import WalkForwardAnalyzer
from quantbt.engine import Backtester
from quantbt.strategies import Momentum, MovingAverageCrossover
from quantbt.viz import (
    plot_equity_curve,
    plot_price_with_regime,
    plot_returns_distribution,
    plot_strategy_comparison,
    plot_walkforward,
    save_fig,
)


@pytest.fixture(scope="module")
def result(price_data):
    return Backtester().run(price_data, Momentum(lookback=60))


def test_equity_curve_builds(result):
    fig = plot_equity_curve(result)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_equity_curve_log_scale(result):
    fig = plot_equity_curve(result, log=True)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_returns_distribution_builds(result):
    fig = plot_returns_distribution(result)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_price_with_regime_builds(price_data):
    fig = plot_price_with_regime(price_data)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_strategy_comparison_builds(price_data):
    table = Backtester().compare(
        price_data, [Momentum(lookback=60), MovingAverageCrossover(fast=10, slow=50)]
    )
    fig = plot_strategy_comparison(table, "sharpe")
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_walkforward_plot_builds(price_data):
    wf = WalkForwardAnalyzer(Momentum, is_periods=300, oos_periods=120).run(price_data)
    fig = plot_walkforward(wf)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_save_fig_writes_file(result, tmp_path):
    fig = plot_equity_curve(result)
    out = tmp_path / "eq.png"
    save_fig(fig, str(out))
    assert out.exists() and out.stat().st_size > 0
