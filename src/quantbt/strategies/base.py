"""The :class:`Strategy` contract.

A strategy's only job is to turn a price frame into a *target position* series:

* ``+1`` -> fully long
* ``0``  -> flat (in cash)
* ``-1`` -> fully short

Fractional values are allowed for position sizing. Crucially, a strategy must
be **causal**: the signal at time *t* may only use information available up to
and including *t*. The backtester then shifts signals by one bar before
applying them, so even an accidental same-bar signal can't introduce
look-ahead bias. Keeping signal generation pure (no I/O, no global state) is
what makes the strategies trivial to unit-test and to optimise via
walk-forward analysis.
"""

from __future__ import annotations

import abc
from typing import Any

import pandas as pd


class Strategy(abc.ABC):
    """Base class for all trading strategies."""

    #: Human-readable name used in reports and the dashboard.
    name: str = "strategy"

    def __init__(self, **params: Any) -> None:
        self.params = params

    @abc.abstractmethod
    def generate_signals(self, frame: pd.DataFrame) -> pd.Series:
        """Return a target-position series aligned to ``frame.index``.

        Values should lie in ``[-1, 1]``. The series must contain no NaNs in
        the live region (warm-up NaNs are fine -- they are treated as flat).
        """
        raise NotImplementedError

    @classmethod
    def param_grid(cls) -> dict[str, list[Any]]:
        """Hyper-parameter search space for walk-forward optimisation.

        Subclasses override this to expose the parameters that should be tuned
        on in-sample data. The default is an empty grid (nothing to tune).
        """
        return {}

    def describe(self) -> str:
        if not self.params:
            return self.name
        kv = ", ".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return f"{self.name}({kv})"

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<{self.describe()}>"
