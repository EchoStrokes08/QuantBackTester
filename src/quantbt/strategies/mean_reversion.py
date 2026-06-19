"""Mean reversion via a rolling Z-score.

The opposite bet to momentum: when price stretches far above its recent mean we
fade it (short / exit), when it drops far below we buy the dip. We measure
"stretch" with a Z-score -- the number of rolling standard deviations the price
sits from its rolling mean -- which is the engine behind Bollinger Bands. This
strategy is expected to *win in choppy regimes and bleed in strong trends*,
providing a clean contrast with momentum.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .base import Strategy


class MeanReversion(Strategy):
    name = "mean_reversion"

    def __init__(
        self,
        window: int = 20,
        entry_z: float = 1.0,
        exit_z: float = 0.25,
        allow_short: bool = False,
    ) -> None:
        if window < 2:
            raise ValueError("`window` must be >= 2")
        if entry_z <= exit_z:
            raise ValueError("`entry_z` must be greater than `exit_z`")
        super().__init__(
            window=window, entry_z=entry_z, exit_z=exit_z, allow_short=allow_short
        )
        self.window = window
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.allow_short = allow_short

    def _zscore(self, close: pd.Series) -> pd.Series:
        mean = close.rolling(self.window, min_periods=self.window).mean()
        std = close.rolling(self.window, min_periods=self.window).std(ddof=0)
        return (close - mean) / std.replace(0.0, np.nan)

    def generate_signals(self, frame: pd.DataFrame) -> pd.Series:
        close = frame["close"]
        z = self._zscore(close)

        # Build a stateful position with hysteresis: enter when |z| crosses
        # entry_z, hold until it reverts inside exit_z. A simple vectorised
        # forward-fill captures this without an explicit loop.
        raw = pd.Series(np.nan, index=close.index, dtype="float64")
        raw[z <= -self.entry_z] = 1.0  # price cheap -> go long
        if self.allow_short:
            raw[z >= self.entry_z] = -1.0  # price rich -> go short
        raw[z.abs() <= self.exit_z] = 0.0  # reverted -> close
        signal = raw.ffill().fillna(0.0)
        signal[z.isna()] = 0.0
        return signal.rename(self.name)

    @classmethod
    def param_grid(cls) -> dict[str, list[Any]]:
        return {
            "window": [10, 20, 40],
            "entry_z": [1.0, 1.5, 2.0],
            "exit_z": [0.0, 0.25, 0.5],
        }
