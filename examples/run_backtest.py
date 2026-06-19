"""End-to-end demonstration: data -> strategies -> backtest -> walk-forward.

Running this script reproduces every figure in the README and prints the
headline numbers. It uses the offline synthetic data source so it works with no
internet and no API keys::

    python examples/run_backtest.py

Swap ``SyntheticDataSource`` for ``YahooDataSource``/``CryptoDataSource`` to run
the identical analysis on real markets.
"""

from __future__ import annotations

from pathlib import Path

from quantbt.analytics import WalkForwardAnalyzer
from quantbt.data import SyntheticDataSource
from quantbt.engine import Backtester, CostModel
from quantbt.strategies import (
    MeanReversion,
    Momentum,
    MovingAverageCrossover,
    RSIStrategy,
)
from quantbt.viz import (
    plot_equity_curve,
    plot_price_with_regime,
    plot_returns_distribution,
    plot_strategy_comparison,
    plot_walkforward,
    save_fig,
)

ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(exist_ok=True)


def main() -> None:
    # 1) Data -- a reproducible, regime-switching synthetic equity.
    data = SyntheticDataSource(seed=42).fetch("DEMO", start="2015-01-01", end="2024-12-31")
    print(f"Loaded {len(data)} daily bars for {data.symbol} "
          f"({data.frame.index[0].date()} -> {data.frame.index[-1].date()})\n")
    save_fig(plot_price_with_regime(data), str(ASSETS / "price_regimes.png"))

    # 2) Backtester with realistic costs.
    bt = Backtester(
        initial_capital=10_000.0,
        cost_model=CostModel(commission_bps=5.0, slippage_bps=2.0),
    )

    # 3) Rank all strategies (in-sample / full-history).
    strategies = [
        MovingAverageCrossover(fast=20, slow=100),
        Momentum(lookback=90),
        MeanReversion(window=20, entry_z=1.5, exit_z=0.25),
        RSIStrategy(period=14),
    ]
    table = bt.compare(data, strategies)
    print("Strategy league table (full history, sorted by Sharpe)")
    print("=" * 72)
    print(table.round(3).to_string(), "\n")
    save_fig(plot_strategy_comparison(table, "sharpe"),
             str(ASSETS / "strategy_comparison.png"))

    # 4) Deep-dive on the momentum strategy.
    result = bt.run(data, Momentum(lookback=90))
    print(result.summary())
    print("Strategy vs Buy & Hold")
    print("-" * 46)
    print(result.comparison_table().round(4).to_string(), "\n")
    save_fig(plot_equity_curve(result), str(ASSETS / "equity_curve.png"))
    save_fig(plot_returns_distribution(result), str(ASSETS / "returns_dist.png"))

    # 5) The honest test: walk-forward out-of-sample validation.
    analyzer = WalkForwardAnalyzer(Momentum, is_periods=504, oos_periods=126)
    wf = analyzer.run(data)
    print("Walk-forward analysis (Momentum)")
    print("=" * 72)
    print(wf.folds_table().to_string(index=False))
    print(f"\nAverage overfit gap (IS - OOS Sharpe): {wf.avg_overfit_gap:.3f}")
    print("\nOut-of-sample metrics (data the optimiser never saw):")
    print("-" * 46)
    print(wf.metrics.pretty(), "\n")
    save_fig(plot_walkforward(wf), str(ASSETS / "walkforward.png"))

    print(f"All figures saved to: {ASSETS}")


if __name__ == "__main__":
    main()
