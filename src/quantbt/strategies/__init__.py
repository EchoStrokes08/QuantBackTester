"""Trading strategies and a small registry for discovery.

The :data:`STRATEGIES` mapping lets the CLI and dashboard list and instantiate
strategies by name without hard-coding imports everywhere.
"""

from __future__ import annotations

from .base import Strategy
from .buy_and_hold import BuyAndHold
from .mean_reversion import MeanReversion
from .momentum import Momentum
from .moving_average import MovingAverageCrossover
from .rsi import RSIStrategy, rsi

#: name -> Strategy subclass, for dynamic construction.
STRATEGIES: dict[str, type[Strategy]] = {
    MovingAverageCrossover.name: MovingAverageCrossover,
    Momentum.name: Momentum,
    MeanReversion.name: MeanReversion,
    RSIStrategy.name: RSIStrategy,
    BuyAndHold.name: BuyAndHold,
}

__all__ = [
    "Strategy",
    "BuyAndHold",
    "MeanReversion",
    "Momentum",
    "MovingAverageCrossover",
    "RSIStrategy",
    "rsi",
    "STRATEGIES",
]
