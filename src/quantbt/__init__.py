"""quantbt -- a compact, honest quantitative backtesting engine.

Quick start
-----------
>>> from quantbt.data import SyntheticDataSource
>>> from quantbt.strategies import Momentum
>>> from quantbt.engine import Backtester
>>> data = SyntheticDataSource(seed=7).fetch("DEMO")
>>> result = Backtester().run(data, Momentum(lookback=90))
>>> print(result.summary())

The library is organised into four layers, each independently testable:

* ``quantbt.data``      -- pluggable OHLCV sources (synthetic, Yahoo, crypto) + SQL cache
* ``quantbt.strategies``-- causal signal generators with hyper-parameter grids
* ``quantbt.engine``    -- vectorised, look-ahead-safe backtester + cost model
* ``quantbt.analytics`` -- risk/return metrics + walk-forward validation
* ``quantbt.viz``       -- matplotlib tear-sheets
"""

from __future__ import annotations

__version__ = "1.0.0"

from .data import CachedDataSource, PriceData, SyntheticDataSource
from .engine import Backtester, BacktestResult, CostModel
from .strategies import (
    STRATEGIES,
    BuyAndHold,
    MeanReversion,
    Momentum,
    MovingAverageCrossover,
    RSIStrategy,
)

__all__ = [
    "__version__",
    "PriceData",
    "SyntheticDataSource",
    "CachedDataSource",
    "Backtester",
    "BacktestResult",
    "CostModel",
    "STRATEGIES",
    "BuyAndHold",
    "MeanReversion",
    "Momentum",
    "MovingAverageCrossover",
    "RSIStrategy",
]
