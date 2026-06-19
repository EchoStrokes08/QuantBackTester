"""Moving-average crossover -- the canonical trend-following strategy.

Go long when a fast moving average is above a slow one (uptrend), flat or short
otherwise. Simple, transparent, and a good baseline that any reviewer will
recognise.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .base import Strategy


class MovingAverageCrossover(Strategy):
    name = "ma_crossover"

    def __init__(self, fast: int = 20, slow: int = 100, allow_short: bool = False) -> None:
        if fast >= slow:
            raise ValueError("`fast` window must be shorter than `slow` window")
        super().__init__(fast=fast, slow=slow, allow_short=allow_short)
        self.fast = fast
        self.slow = slow
        self.allow_short = allow_short

    def generate_signals(self, frame: pd.DataFrame) -> pd.Series:
        close = frame["close"]
        fast_ma = close.rolling(self.fast, min_periods=self.fast).mean()
        slow_ma = close.rolling(self.slow, min_periods=self.slow).mean()

        long = (fast_ma > slow_ma).astype(float)
        if self.allow_short:
            signal = long - (fast_ma < slow_ma).astype(float)  # +1 / -1
        else:
            signal = long  # +1 / 0
        # Warm-up region (insufficient history) -> flat.
        signal[slow_ma.isna()] = 0.0
        return signal.rename(self.name)

    @classmethod
    def param_grid(cls) -> dict[str, list[Any]]:
        return {
            "fast": [10, 20, 50],
            "slow": [100, 150, 200],
        }
