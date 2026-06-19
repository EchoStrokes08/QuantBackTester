"""Tests for the metrics module -- asserted to the decimal on known inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantbt.analytics import metrics as m


@pytest.fixture
def flat_returns() -> pd.Series:
    idx = pd.bdate_range("2020-01-01", periods=252)
    return pd.Series(0.0, index=idx)


@pytest.fixture
def constant_up() -> pd.Series:
    idx = pd.bdate_range("2020-01-01", periods=252)
    return pd.Series(0.001, index=idx)  # +0.1% every day


def test_total_return_compounds():
    r = pd.Series([0.10, 0.10])
    assert m.total_return(r) == pytest.approx(0.21)  # 1.1 * 1.1 - 1


def test_equity_curve_starts_at_capital(constant_up):
    eq = m.equity_curve(constant_up, initial_capital=1_000.0)
    assert eq.iloc[0] == pytest.approx(1_000.0 * 1.001)
    assert eq.is_monotonic_increasing


def test_zero_vol_gives_zero_sharpe(constant_up):
    # Constant returns have zero standard deviation -> Sharpe defined as 0.
    assert m.sharpe_ratio(constant_up) == 0.0


def test_sharpe_sign_matches_mean():
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(0)
    good = pd.Series(rng.normal(0.001, 0.01, len(idx)), index=idx)
    bad = pd.Series(rng.normal(-0.001, 0.01, len(idx)), index=idx)
    assert m.sharpe_ratio(good) > 0
    assert m.sharpe_ratio(bad) < 0


def test_max_drawdown_known_path():
    # Up 100% then down 50% -> drawdown of exactly -50%.
    r = pd.Series([1.0, -0.5])
    assert m.max_drawdown(r) == pytest.approx(-0.5)


def test_drawdown_is_nonpositive():
    idx = pd.bdate_range("2020-01-01", periods=200)
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0, 0.02, len(idx)), index=idx)
    assert (m.drawdown_series(r) <= 1e-12).all()


def test_flat_returns_have_zero_metrics(flat_returns):
    assert m.total_return(flat_returns) == pytest.approx(0.0)
    assert m.max_drawdown(flat_returns) == pytest.approx(0.0)
    assert m.calmar_ratio(flat_returns) == 0.0


def test_sortino_at_least_sharpe_for_skewed():
    # With only downside removed, Sortino >= Sharpe when there is upside vol.
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(2)
    r = pd.Series(rng.normal(0.0008, 0.01, len(idx)), index=idx)
    assert m.sortino_ratio(r) >= m.sharpe_ratio(r) - 1e-9


def test_var_is_a_loss_quantile():
    idx = pd.bdate_range("2020-01-01", periods=1000)
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0, 0.02, len(idx)), index=idx)
    var = m.value_at_risk(r, 0.95)
    cvar = m.conditional_var(r, 0.95)
    assert var < 0
    assert cvar <= var  # expected shortfall is worse than VaR


def test_count_trades_counts_entries():
    pos = pd.Series([0, 0, 1, 1, 0, -1, -1, 0, 1])
    # entries: ->1 (idx2), ->-1 (idx5), ->1 (idx8) = 3
    assert m.count_trades(pos) == 3


def test_exposure_fraction():
    pos = pd.Series([0, 1, 1, 0, 0])
    assert m.exposure(pos) == pytest.approx(0.4)


def test_compute_metrics_returns_report():
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(4)
    r = pd.Series(rng.normal(0.0005, 0.01, len(idx)), index=idx)
    pos = pd.Series(1.0, index=idx)
    report = m.compute_metrics(r, pos)
    assert isinstance(report, m.PerformanceReport)
    assert set(report.to_dict()) == {
        "total_return", "cagr", "annual_volatility", "sharpe", "sortino",
        "max_drawdown", "calmar", "var_95", "cvar_95", "win_rate",
        "exposure", "num_trades",
    }
    assert "Sharpe" in report.pretty()
