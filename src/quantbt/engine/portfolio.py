"""Portfolio accounting: turning target positions into realised returns.

This module isolates the *money* logic from the *signal* logic. Given a series
of target positions (weights in ``[-1, 1]``) and the asset's per-period
returns, it produces the strategy's gross and net returns after trading costs.

Two frictions are modelled, both standard on a real desk:

* **Commission** -- a fixed cost in basis points charged on the *traded*
  notional (turnover), not the holding.
* **Slippage** -- the gap between the price you expect and the price you get,
  also in basis points of turnover.

Turnover at each bar is ``|positionₜ - positionₜ₋₁|``: rebalancing from flat to
fully long is a turnover of 1.0 and pays the full round of costs.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

ONE_BP = 1e-4


@dataclass(frozen=True)
class CostModel:
    """Linear transaction-cost model in basis points of traded notional.

    Parameters
    ----------
    commission_bps:
        Commission per unit turnover, in basis points (10 bps = 0.10%).
    slippage_bps:
        Estimated slippage per unit turnover, in basis points.
    """

    commission_bps: float = 5.0
    slippage_bps: float = 2.0

    @property
    def cost_per_turnover(self) -> float:
        return (self.commission_bps + self.slippage_bps) * ONE_BP

    def costs(self, positions: pd.Series) -> pd.Series:
        """Per-period cost series implied by changes in ``positions``."""
        turnover = positions.diff().abs().fillna(positions.abs().iloc[:1])
        # First bar: cost of establishing the initial position.
        turnover.iloc[0] = abs(float(positions.iloc[0]))
        return turnover * self.cost_per_turnover


def simulate(
    positions: pd.Series,
    asset_returns: pd.Series,
    cost_model: CostModel | None = None,
) -> dict[str, pd.Series]:
    """Compute gross/net strategy returns from positions and asset returns.

    Returns a dict with ``gross``, ``net``, and ``costs`` series, all aligned to
    ``asset_returns.index``.
    """
    cost_model = cost_model or CostModel()
    positions = positions.reindex(asset_returns.index).fillna(0.0)

    gross = positions * asset_returns.fillna(0.0)
    costs = cost_model.costs(positions)
    net = gross - costs
    return {"gross": gross, "net": net, "costs": costs}
