"""Buy-and-hold -- the benchmark every active strategy must beat.

A strategy that isn't compared against simply holding the asset is meaningless.
This "strategy" is always fully invested, so the backtester turns it into the
passive benchmark used throughout the analytics.
"""

from __future__ import annotations

import pandas as pd

from .base import Strategy


class BuyAndHold(Strategy):
    name = "buy_and_hold"

    def generate_signals(self, frame: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=frame.index, name=self.name)
