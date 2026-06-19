"""Command-line interface: ``quantbt ...``.

Examples
--------
Run a single strategy on synthetic data and print the metric table::

    quantbt run --strategy momentum --lookback 90

Compare every strategy at once::

    quantbt compare

Walk-forward validate a strategy (the honest test)::

    quantbt walkforward --strategy momentum

Use real data instead of synthetic (requires `pip install quantbt[live]`)::

    quantbt run --strategy ma_crossover --source yahoo --symbol SPY
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from .analytics import WalkForwardAnalyzer
from .data import CachedDataSource, SyntheticDataSource
from .engine import Backtester, CostModel
from .strategies import STRATEGIES

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)


def _load_data(args: argparse.Namespace):
    if args.source == "synthetic":
        return SyntheticDataSource(seed=args.seed).fetch(
            args.symbol, start=args.start, end=args.end
        )
    if args.source == "yahoo":
        from .data import YahooDataSource

        src = CachedDataSource(YahooDataSource(), db_path="data/cache.db")
        return src.fetch(args.symbol, start=args.start, end=args.end)
    if args.source == "crypto":
        from .data import CryptoDataSource

        src = CachedDataSource(
            CryptoDataSource(exchange=args.exchange), db_path="data/cache.db"
        )
        return src.fetch(args.symbol, start=args.start, end=args.end)
    raise SystemExit(f"Unknown source: {args.source}")


def _strategy_from_args(args: argparse.Namespace):
    cls = STRATEGIES.get(args.strategy)
    if cls is None:
        raise SystemExit(
            f"Unknown strategy {args.strategy!r}. Choose from: {', '.join(STRATEGIES)}"
        )
    # Pass through only the kwargs relevant to each strategy.
    kwargs: dict = {}
    for name in ("fast", "slow", "lookback", "window", "period", "entry_z", "exit_z"):
        value = getattr(args, name, None)
        if value is not None:
            kwargs[name] = value
    if args.allow_short:
        kwargs["allow_short"] = True
    try:
        return cls(**kwargs)
    except TypeError:
        # Strategy doesn't accept some kwargs (e.g. buy_and_hold) -> defaults.
        return cls()


def _backtester(args: argparse.Namespace) -> Backtester:
    return Backtester(
        initial_capital=args.capital,
        cost_model=CostModel(commission_bps=args.commission, slippage_bps=args.slippage),
    )


def cmd_run(args: argparse.Namespace) -> None:
    data = _load_data(args)
    strat = _strategy_from_args(args)
    result = _backtester(args).run(data, strat)
    print(result.summary())
    print("Strategy vs Buy & Hold")
    print("-" * 46)
    print(result.comparison_table().round(4).to_string())


def cmd_compare(args: argparse.Namespace) -> None:
    data = _load_data(args)
    strategies = [
        cls() for name, cls in STRATEGIES.items() if name != "buy_and_hold"
    ]
    table = _backtester(args).compare(data, strategies)
    print(f"Strategy league table on {data.symbol} (sorted by Sharpe)")
    print("=" * 70)
    print(table.round(3).to_string())


def cmd_walkforward(args: argparse.Namespace) -> None:
    data = _load_data(args)
    cls = STRATEGIES.get(args.strategy)
    if cls is None:
        raise SystemExit(f"Unknown strategy {args.strategy!r}")
    analyzer = WalkForwardAnalyzer(
        cls, is_periods=args.is_periods, oos_periods=args.oos_periods
    )
    wf = analyzer.run(data)
    print(f"Walk-forward: {wf.strategy_cls_name} on {wf.symbol}")
    print("=" * 70)
    print(wf.folds_table().to_string(index=False))
    print(f"\nAverage in-sample minus out-of-sample Sharpe (overfit gap): "
          f"{wf.avg_overfit_gap:.3f}")
    print("\nOut-of-sample performance (data the optimiser never saw)")
    print("-" * 46)
    print(wf.metrics.pretty())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantbt", description="Quantitative backtesting engine."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--source", default="synthetic",
                       choices=["synthetic", "yahoo", "crypto"])
        p.add_argument("--symbol", default="DEMO")
        p.add_argument("--start", default=None)
        p.add_argument("--end", default=None)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--exchange", default="binance")
        p.add_argument("--capital", type=float, default=10_000.0)
        p.add_argument("--commission", type=float, default=5.0, help="bps per turnover")
        p.add_argument("--slippage", type=float, default=2.0, help="bps per turnover")

    def add_strategy_params(p: argparse.ArgumentParser) -> None:
        p.add_argument("--strategy", default="momentum", choices=list(STRATEGIES))
        p.add_argument("--fast", type=int)
        p.add_argument("--slow", type=int)
        p.add_argument("--lookback", type=int)
        p.add_argument("--window", type=int)
        p.add_argument("--period", type=int)
        p.add_argument("--entry-z", dest="entry_z", type=float)
        p.add_argument("--exit-z", dest="exit_z", type=float)
        p.add_argument("--allow-short", action="store_true")

    p_run = sub.add_parser("run", help="Backtest one strategy.")
    add_common(p_run)
    add_strategy_params(p_run)
    p_run.set_defaults(func=cmd_run)

    p_cmp = sub.add_parser("compare", help="Backtest and rank all strategies.")
    add_common(p_cmp)
    p_cmp.set_defaults(func=cmd_compare)

    p_wf = sub.add_parser("walkforward", help="Walk-forward out-of-sample validation.")
    add_common(p_wf)
    add_strategy_params(p_wf)
    p_wf.add_argument("--is-periods", dest="is_periods", type=int, default=504)
    p_wf.add_argument("--oos-periods", dest="oos_periods", type=int, default=126)
    p_wf.set_defaults(func=cmd_walkforward)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    args.func(args)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
