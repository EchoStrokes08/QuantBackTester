"""Walk-forward analysis -- the project's defence against overfitting.

Optimising a strategy's parameters on the same data you then report results for
is the cardinal sin of backtesting: with enough knobs you can fit *any* history
and learn nothing about the future. Walk-forward analysis fixes this by
splitting time into consecutive folds and never letting a fold see its own
future:

    |--- in-sample (optimise) ---|--- out-of-sample (evaluate) ---|
                                 |--- in-sample ---|--- out-of-sample ---|
                                                   | ... rolls forward ...

In each fold we grid-search the parameter space on the in-sample window, lock in
the best parameters, then trade them *untouched* on the following
out-of-sample window. Stitching the out-of-sample windows together yields an
equity curve made entirely of data the optimiser never saw -- the only
performance estimate worth trusting.

The gap between in-sample and out-of-sample Sharpe is reported per fold: a large
gap is the fingerprint of overfitting, and being able to *show* that gap is
exactly what separates a credible quant project from a curve-fit fantasy.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from ..analytics.metrics import PerformanceReport, compute_metrics, sharpe_ratio
from ..data.base import PriceData
from ..strategies.base import Strategy

#: An objective maps a returns series to a score the optimiser maximises.
Objective = Callable[[pd.Series], float]


def _default_objective(periods_per_year: int) -> Objective:
    return lambda r: sharpe_ratio(r, periods_per_year=periods_per_year)


@dataclass
class Fold:
    """One in-sample/out-of-sample split and its outcome."""

    index: int
    is_start: pd.Timestamp
    is_end: pd.Timestamp
    oos_start: pd.Timestamp
    oos_end: pd.Timestamp
    best_params: dict[str, Any]
    is_score: float
    oos_sharpe: float


@dataclass
class WalkForwardResult:
    """Aggregated walk-forward output."""

    strategy_cls_name: str
    symbol: str
    folds: list[Fold]
    oos_returns: pd.Series
    oos_positions: pd.Series
    periods_per_year: int
    risk_free_rate: float
    _metrics: PerformanceReport | None = field(default=None, repr=False)

    @property
    def metrics(self) -> PerformanceReport:
        """Metrics over the stitched out-of-sample equity curve."""
        if self._metrics is None:
            self._metrics = compute_metrics(
                self.oos_returns,
                self.oos_positions,
                self.periods_per_year,
                self.risk_free_rate,
            )
        return self._metrics

    def folds_table(self) -> pd.DataFrame:
        """Per-fold report including the all-important IS vs OOS Sharpe gap."""
        rows = [
            {
                "fold": f.index,
                "is_start": f.is_start.date(),
                "is_end": f.is_end.date(),
                "oos_start": f.oos_start.date(),
                "oos_end": f.oos_end.date(),
                "is_sharpe": round(f.is_score, 3),
                "oos_sharpe": round(f.oos_sharpe, 3),
                "overfit_gap": round(f.is_score - f.oos_sharpe, 3),
                "best_params": f.best_params,
            }
            for f in self.folds
        ]
        return pd.DataFrame(rows)

    @property
    def avg_overfit_gap(self) -> float:
        """Mean (in-sample minus out-of-sample) Sharpe across folds."""
        if not self.folds:
            return float("nan")
        return float(
            sum(f.is_score - f.oos_sharpe for f in self.folds) / len(self.folds)
        )


def _param_candidates(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Cartesian product of a parameter grid -> list of kwarg dicts."""
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*grid.values())]


class WalkForwardAnalyzer:
    """Run rolling-window walk-forward optimisation for one strategy class.

    Parameters
    ----------
    strategy_cls:
        The :class:`Strategy` subclass to optimise.
    is_periods:
        Length of each in-sample (training) window, in bars.
    oos_periods:
        Length of each out-of-sample (evaluation) window, in bars.
    fixed_params:
        Parameters held constant (not optimised), e.g. ``allow_short=True``.
    objective:
        Score to maximise on in-sample data. Defaults to in-sample Sharpe.
    """

    def __init__(
        self,
        strategy_cls: type[Strategy],
        is_periods: int = 504,  # ~2 years of daily bars
        oos_periods: int = 126,  # ~6 months
        fixed_params: dict[str, Any] | None = None,
        objective: Objective | None = None,
        initial_capital: float = 10_000.0,
        periods_per_year: int = 252,
        risk_free_rate: float = 0.0,
    ) -> None:
        self.strategy_cls = strategy_cls
        self.is_periods = is_periods
        self.oos_periods = oos_periods
        self.fixed_params = fixed_params or {}
        self.periods_per_year = periods_per_year
        self.risk_free_rate = risk_free_rate
        self.initial_capital = initial_capital
        self.objective = objective or _default_objective(periods_per_year)

    def _make_backtester(self):
        # Imported lazily to keep the engine <-> analytics dependency acyclic.
        from ..engine.backtester import Backtester

        return Backtester(
            initial_capital=self.initial_capital,
            periods_per_year=self.periods_per_year,
            risk_free_rate=self.risk_free_rate,
        )

    def run(self, data: PriceData | pd.DataFrame) -> WalkForwardResult:
        frame = data.frame if isinstance(data, PriceData) else data
        symbol = data.symbol if isinstance(data, PriceData) else "asset"
        n = len(frame)
        step = self.oos_periods
        backtester = self._make_backtester()
        candidates = _param_candidates(self.strategy_cls.param_grid())

        folds: list[Fold] = []
        oos_returns_parts: list[pd.Series] = []
        oos_positions_parts: list[pd.Series] = []

        start = 0
        fold_idx = 0
        while start + self.is_periods + self.oos_periods <= n:
            is_slice = frame.iloc[start : start + self.is_periods]
            oos_slice = frame.iloc[
                start + self.is_periods : start + self.is_periods + self.oos_periods
            ]

            # --- optimise on in-sample ---
            best_score = float("-inf")
            best_params: dict[str, Any] = {}
            for params in candidates:
                strat = self._instantiate({**self.fixed_params, **params})
                if strat is None:
                    continue
                is_result = backtester.run(is_slice, strat)
                score = self.objective(is_result.net_returns)
                if score > best_score:
                    best_score, best_params = score, params

            # --- evaluate locked params on out-of-sample ---
            best_strat = self._instantiate({**self.fixed_params, **best_params})
            oos_result = backtester.run(oos_slice, best_strat)
            oos_returns_parts.append(oos_result.net_returns)
            oos_positions_parts.append(oos_result.positions)

            folds.append(
                Fold(
                    index=fold_idx,
                    is_start=is_slice.index[0],
                    is_end=is_slice.index[-1],
                    oos_start=oos_slice.index[0],
                    oos_end=oos_slice.index[-1],
                    best_params=best_params,
                    is_score=float(best_score),
                    oos_sharpe=sharpe_ratio(
                        oos_result.net_returns, periods_per_year=self.periods_per_year
                    ),
                )
            )
            start += step
            fold_idx += 1

        if not folds:
            raise ValueError(
                "Not enough data for a single fold. Reduce is_periods/oos_periods "
                f"(need >= {self.is_periods + self.oos_periods} bars, have {n})."
            )

        oos_returns = pd.concat(oos_returns_parts)
        oos_positions = pd.concat(oos_positions_parts)
        return WalkForwardResult(
            strategy_cls_name=self.strategy_cls.__name__,
            symbol=symbol,
            folds=folds,
            oos_returns=oos_returns,
            oos_positions=oos_positions,
            periods_per_year=self.periods_per_year,
            risk_free_rate=self.risk_free_rate,
        )

    def _instantiate(self, params: dict[str, Any]) -> Strategy | None:
        """Build a strategy, skipping parameter combos it rejects as invalid."""
        try:
            return self.strategy_cls(**params)
        except (ValueError, TypeError):
            return None
