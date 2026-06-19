"""RSI (Relative Strength Index) oscillator strategy.

A second mean-reversion style signal, included because RSI is one of the most
widely recognised technical indicators and shows the engine handles classic
oscillators. Buy when RSI is oversold, exit/short when overbought. The RSI is
computed with Wilder's smoothing (an exponential moving average of gains and
losses).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .base import Strategy


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI. Returns values in ``[0, 100]``."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    # Wilder's smoothing == EMA with alpha = 1/period.
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)


class RSIStrategy(Strategy):
    name = "rsi"

    def __init__(
        self,
        period: int = 14,
        oversold: float = 30.0,
        overbought: float = 70.0,
        allow_short: bool = False,
    ) -> None:
        if not 0 < oversold < overbought < 100:
            raise ValueError("require 0 < oversold < overbought < 100")
        super().__init__(
            period=period,
            oversold=oversold,
            overbought=overbought,
            allow_short=allow_short,
        )
        self.period = period
        self.oversold = oversold
        self.overbought = overbought
        self.allow_short = allow_short

    def generate_signals(self, frame: pd.DataFrame) -> pd.Series:
        close = frame["close"]
        r = rsi(close, self.period)

        raw = pd.Series(np.nan, index=close.index, dtype="float64")
        raw[r < self.oversold] = 1.0
        if self.allow_short:
            raw[r > self.overbought] = -1.0
            raw[(r >= 45) & (r <= 55)] = 0.0
        else:
            raw[r > self.overbought] = 0.0
        signal = raw.ffill().fillna(0.0)
        # Warm-up: first `period` bars have no meaningful RSI.
        signal.iloc[: self.period] = 0.0
        return signal.rename(self.name)

    @classmethod
    def param_grid(cls) -> dict[str, list[Any]]:
        return {
            "period": [7, 14, 21],
            "oversold": [20.0, 30.0],
            "overbought": [70.0, 80.0],
        }
