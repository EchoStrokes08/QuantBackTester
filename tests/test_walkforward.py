"""Tests for walk-forward analysis: fold construction and OOS stitching."""

from __future__ import annotations

import pandas as pd
import pytest

from quantbt.analytics import WalkForwardAnalyzer
from quantbt.analytics.walkforward import _param_candidates
from quantbt.strategies import BuyAndHold, Momentum


def test_param_candidates_cartesian_product():
    grid = {"a": [1, 2], "b": [10, 20, 30]}
    candidates = _param_candidates(grid)
    assert len(candidates) == 6
    assert {"a": 1, "b": 10} in candidates
    assert {"a": 2, "b": 30} in candidates


def test_empty_grid_yields_single_default():
    assert _param_candidates({}) == [{}]


def test_walkforward_produces_expected_folds(price_data):
    analyzer = WalkForwardAnalyzer(Momentum, is_periods=300, oos_periods=120)
    wf = analyzer.run(price_data)
    n = len(price_data.frame)
    expected_folds = (n - 300 - 120) // 120 + 1
    assert len(wf.folds) == expected_folds
    assert len(wf.folds) >= 1


def test_oos_returns_length_matches_folds(price_data):
    analyzer = WalkForwardAnalyzer(Momentum, is_periods=300, oos_periods=120)
    wf = analyzer.run(price_data)
    # Each fold contributes exactly `oos_periods` out-of-sample bars.
    assert len(wf.oos_returns) == len(wf.folds) * 120


def test_oos_windows_do_not_overlap(price_data):
    analyzer = WalkForwardAnalyzer(Momentum, is_periods=300, oos_periods=120)
    wf = analyzer.run(price_data)
    for earlier, later in zip(wf.folds, wf.folds[1:]):
        assert earlier.oos_end < later.oos_start


def test_is_window_precedes_oos_window(price_data):
    analyzer = WalkForwardAnalyzer(Momentum, is_periods=300, oos_periods=120)
    wf = analyzer.run(price_data)
    for fold in wf.folds:
        assert fold.is_end < fold.oos_start


def test_folds_table_has_overfit_gap(price_data):
    analyzer = WalkForwardAnalyzer(Momentum, is_periods=300, oos_periods=120)
    table = analyzer.run(price_data).folds_table()
    assert "overfit_gap" in table.columns
    assert "is_sharpe" in table.columns and "oos_sharpe" in table.columns
    # overfit_gap is is_sharpe - oos_sharpe (within independent 3-dp rounding).
    import numpy as np

    assert np.allclose(
        table["overfit_gap"], table["is_sharpe"] - table["oos_sharpe"], atol=2e-3
    )


def test_metrics_available_on_result(price_data):
    wf = WalkForwardAnalyzer(Momentum, is_periods=300, oos_periods=120).run(price_data)
    assert wf.metrics.num_trades >= 0
    assert -1.0 <= wf.metrics.max_drawdown <= 0.0


def test_buy_and_hold_walkforward_runs(price_data):
    # A strategy with an empty grid should still walk forward (single candidate).
    wf = WalkForwardAnalyzer(BuyAndHold, is_periods=300, oos_periods=120).run(price_data)
    assert all(f.best_params == {} for f in wf.folds)


def test_insufficient_data_raises(price_data):
    with pytest.raises(ValueError, match="Not enough data"):
        WalkForwardAnalyzer(Momentum, is_periods=10_000, oos_periods=5_000).run(price_data)
