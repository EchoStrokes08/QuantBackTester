"""Time-series (absolute) momentum.

Buy what has gone up. The signal is the sign of the trailing ``lookback``-period
return: if the asset returned more than a threshold over the lookback window we
go long, if it fell past the negative threshold we go short (optional),
otherwise we stay flat. This is the strategy that shines in the synthetic
data's trending regime and decays in the choppy regime -- the centrepiece of
the project's honest conclusion.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .base import Strategy


class Momentum(Strategy):
    name = "momentum"

    def __init__(
        self,
        lookback: int = 90,
        threshold: float = 0.0,
        allow_short: bool = False,
    ) -> None:
        if lookback < 2:
            raise ValueError("`lookback` must be >= 2")
        super().__init__(lookback=lookback, threshold=threshold, allow_short=allow_short)
        self.lookback = lookback
        self.threshold = threshold
        self.allow_short = allow_short

    def generate_signals(self, frame: pd.DataFrame) -> pd.Series:
        close = frame["close"]
        trailing_return = close.pct_change(self.lookback)

        signal = pd.Series(0.0, index=close.index, name=self.name)
        signal[trailing_return > self.threshold] = 1.0
        if self.allow_short:
            signal[trailing_return < -self.threshold] = -1.0
        signal[trailing_return.isna()] = 0.0
        return signal

    @classmethod
    def param_grid(cls) -> dict[str, list[Any]]:
        return {
            "lookback": [30, 60, 90, 120, 180],
            "threshold": [0.0, 0.02, 0.05],
        }
