"""The backtesting engine.

This is a **vectorised** backtester: rather than stepping bar-by-bar through an
event loop, it expresses the whole simulation as array operations on pandas
Series. For position-based strategies on daily data this is both faster and
clearer than an event-driven design, and it makes the one subtle correctness
issue impossible to get wrong by accident:

    Look-ahead bias.
    A signal computed using the close of day *t* cannot be acted on until day
    *t + 1*. We therefore shift positions forward one bar before applying them
    to returns (`positions = signals.shift(1)`). Forgetting this is the single
    most common way backtests lie -- so we make it a hard, central guarantee
    rather than the caller's responsibility.

(An event-driven engine that also models partial fills and intraday ordering is
a natural extension; see the README roadmap.)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from ..analytics.metrics import (
    PerformanceReport,
    compute_metrics,
    drawdown_series,
    equity_curve,
)
from ..data.base import PriceData
from ..strategies.base import Strategy
from .portfolio import CostModel, simulate


@dataclass
class BacktestResult:
    """Everything produced by a single backtest run.

    Holds the raw series (so you can plot or re-analyse them) and computes
    metrics lazily on access.
    """

    symbol: str
    strategy_name: str
    signals: pd.Series
    positions: pd.Series  # effective positions (already shifted)
    asset_returns: pd.Series
    gross_returns: pd.Series
    net_returns: pd.Series
    costs: pd.Series
    initial_capital: float
    periods_per_year: int
    risk_free_rate: float
    _metrics: PerformanceReport | None = field(default=None, repr=False)
    _bench_metrics: PerformanceReport | None = field(default=None, repr=False)

    # --- equity curves -----------------------------------------------------
    @property
    def equity(self) -> pd.Series:
        return equity_curve(self.net_returns, self.initial_capital).rename("strategy")

    @property
    def benchmark_equity(self) -> pd.Series:
        return equity_curve(self.asset_returns, self.initial_capital).rename("benchmark")

    @property
    def drawdown(self) -> pd.Series:
        return drawdown_series(self.net_returns)

    # --- metrics -----------------------------------------------------------
    @property
    def metrics(self) -> PerformanceReport:
        if self._metrics is None:
            self._metrics = compute_metrics(
                self.net_returns,
                self.positions,
                self.periods_per_year,
                self.risk_free_rate,
            )
        return self._metrics

    @property
    def benchmark_metrics(self) -> PerformanceReport:
        if self._bench_metrics is None:
            self._bench_metrics = compute_metrics(
                self.asset_returns,
                pd.Series(1.0, index=self.asset_returns.index),
                self.periods_per_year,
                self.risk_free_rate,
            )
        return self._bench_metrics

    def comparison_table(self) -> pd.DataFrame:
        """Side-by-side metric table: strategy vs buy-and-hold benchmark."""
        return pd.DataFrame(
            {
                "strategy": self.metrics.to_series(),
                "buy_and_hold": self.benchmark_metrics.to_series(),
            }
        )

    def summary(self) -> str:
        return (
            f"Backtest: {self.strategy_name} on {self.symbol}\n"
            f"{'=' * 46}\n"
            f"{self.metrics.pretty()}\n"
        )


class Backtester:
    """Run strategies against price data with realistic frictions.

    Parameters
    ----------
    initial_capital:
        Starting equity.
    cost_model:
        Transaction-cost model. Defaults to 5 bps commission + 2 bps slippage.
    periods_per_year:
        Annualisation factor for metrics (252 for daily data).
    risk_free_rate:
        Annual risk-free rate used by Sharpe/Sortino.
    """

    def __init__(
        self,
        initial_capital: float = 10_000.0,
        cost_model: CostModel | None = None,
        periods_per_year: int = 252,
        risk_free_rate: float = 0.0,
    ) -> None:
        self.initial_capital = initial_capital
        self.cost_model = cost_model or CostModel()
        self.periods_per_year = periods_per_year
        self.risk_free_rate = risk_free_rate

    def run(self, data: PriceData | pd.DataFrame, strategy: Strategy) -> BacktestResult:
        frame = data.frame if isinstance(data, PriceData) else data
        symbol = data.symbol if isinstance(data, PriceData) else "asset"

        if "close" not in frame.columns:
            raise ValueError("price frame must contain a 'close' column")

        signals = strategy.generate_signals(frame).reindex(frame.index)
        # *** The anti-look-ahead guarantee: act on the next bar. ***
        positions = signals.shift(1).fillna(0.0)

        asset_returns = frame["close"].pct_change().fillna(0.0)
        sim = simulate(positions, asset_returns, self.cost_model)

        return BacktestResult(
            symbol=symbol,
            strategy_name=strategy.describe(),
            signals=signals,
            positions=positions,
            asset_returns=asset_returns,
            gross_returns=sim["gross"],
            net_returns=sim["net"],
            costs=sim["costs"],
            initial_capital=self.initial_capital,
            periods_per_year=self.periods_per_year,
            risk_free_rate=self.risk_free_rate,
        )

    def compare(
        self, data: PriceData | pd.DataFrame, strategies: list[Strategy]
    ) -> pd.DataFrame:
        """Backtest several strategies and return a tidy league table.

        Rows are strategies, columns are metrics, sorted by Sharpe descending.
        """
        rows = {}
        for strat in strategies:
            result = self.run(data, strat)
            rows[strat.describe()] = result.metrics.to_series()
        table = pd.DataFrame(rows).T
        return table.sort_values("sharpe", ascending=False)
