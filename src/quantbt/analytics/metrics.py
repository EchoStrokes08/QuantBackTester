"""Professional performance & risk metrics.

These are pure functions on a returns series -- no engine, no I/O -- so they are
easy to test to the decimal and reuse anywhere. The set deliberately mirrors
what a quant desk reports: not just "did it go up" but *how much risk* was taken
to get there (Sharpe, Sortino, max drawdown, Calmar, VaR/CVaR).

Conventions
-----------
* ``returns`` are simple (arithmetic) per-period returns, e.g. daily.
* ``periods_per_year`` annualises everything (252 for daily bars).
* ``risk_free_rate`` is an *annual* rate; it is de-annualised internally.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252

#: Volatilities below this are treated as zero to avoid dividing by
#: floating-point noise (a constant series has std ~1e-19, not exactly 0).
_EPS = 1e-12


def equity_curve(returns: pd.Series, initial_capital: float = 10_000.0) -> pd.Series:
    """Compound a returns series into an equity curve."""
    return initial_capital * (1.0 + returns.fillna(0.0)).cumprod()


def total_return(returns: pd.Series) -> float:
    return float((1.0 + returns.fillna(0.0)).prod() - 1.0)


def cagr(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Compound annual growth rate."""
    n = returns.notna().sum()
    if n == 0:
        return 0.0
    growth = (1.0 + returns.fillna(0.0)).prod()
    if growth <= 0:
        return -1.0
    years = n / periods_per_year
    return float(growth ** (1.0 / years) - 1.0) if years > 0 else 0.0


def annualized_volatility(
    returns: pd.Series, periods_per_year: int = TRADING_DAYS
) -> float:
    r = returns.dropna()
    if len(r) < 2:
        return 0.0
    return float(r.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series,
    periods_per_year: int = TRADING_DAYS,
    risk_free_rate: float = 0.0,
) -> float:
    """Annualised Sharpe ratio (excess return per unit of total volatility)."""
    r = returns.dropna()
    if len(r) < 2:
        return 0.0
    rf_per_period = risk_free_rate / periods_per_year
    excess = r - rf_per_period
    sd = excess.std(ddof=1)
    if sd < _EPS:
        return 0.0
    return float(excess.mean() / sd * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series,
    periods_per_year: int = TRADING_DAYS,
    risk_free_rate: float = 0.0,
) -> float:
    """Like Sharpe but penalises only downside volatility."""
    r = returns.dropna()
    if len(r) < 2:
        return 0.0
    rf_per_period = risk_free_rate / periods_per_year
    excess = r - rf_per_period
    downside = np.minimum(excess, 0.0)
    downside_dev = np.sqrt((downside**2).mean())
    if downside_dev < _EPS:
        return 0.0
    return float(excess.mean() / downside_dev * np.sqrt(periods_per_year))


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Running drawdown (<= 0) relative to the prior peak."""
    eq = equity_curve(returns, initial_capital=1.0)
    peak = eq.cummax()
    return eq / peak - 1.0


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough decline (negative number, e.g. -0.32)."""
    dd = drawdown_series(returns)
    return float(dd.min()) if len(dd) else 0.0


def calmar_ratio(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """CAGR divided by the magnitude of max drawdown."""
    mdd = abs(max_drawdown(returns))
    if mdd == 0:
        return 0.0
    return float(cagr(returns, periods_per_year) / mdd)


def value_at_risk(returns: pd.Series, level: float = 0.95) -> float:
    """Historical Value-at-Risk: the loss not exceeded with ``level`` confidence."""
    r = returns.dropna()
    if r.empty:
        return 0.0
    return float(np.quantile(r, 1.0 - level))


def conditional_var(returns: pd.Series, level: float = 0.95) -> float:
    """Expected shortfall: average loss in the worst ``1 - level`` tail."""
    r = returns.dropna()
    if r.empty:
        return 0.0
    var = value_at_risk(r, level)
    tail = r[r <= var]
    return float(tail.mean()) if not tail.empty else float(var)


def exposure(positions: pd.Series) -> float:
    """Fraction of time the strategy held a non-zero position."""
    if positions is None or len(positions) == 0:
        return float("nan")
    return float((positions != 0).mean())


def count_trades(positions: pd.Series) -> int:
    """Number of entries -- transitions into a new (or flipped) position.

    A change from flat to long, flat to short, or long to short each count as
    one trade. Closing back to flat is not double-counted.
    """
    if positions is None or len(positions) == 0:
        return 0
    sign = np.sign(positions.fillna(0.0).to_numpy())
    prev = np.concatenate([[0.0], sign[:-1]])
    entries = (sign != 0) & (sign != prev)
    return int(entries.sum())


def win_rate(returns: pd.Series, positions: pd.Series | None = None) -> float:
    """Share of *active* periods with a positive return."""
    r = returns.fillna(0.0)
    if positions is not None:
        active = positions.reindex(r.index).fillna(0.0) != 0
        r = r[active]
    r = r[r != 0]
    if r.empty:
        return float("nan")
    return float((r > 0).mean())


@dataclass(frozen=True)
class PerformanceReport:
    """A tidy bundle of headline metrics for one return stream."""

    total_return: float
    cagr: float
    annual_volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    var_95: float
    cvar_95: float
    win_rate: float
    exposure: float
    num_trades: int

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    def to_series(self) -> pd.Series:
        return pd.Series(self.to_dict())

    def pretty(self) -> str:
        pct = {
            "total_return",
            "cagr",
            "annual_volatility",
            "max_drawdown",
            "var_95",
            "cvar_95",
            "win_rate",
            "exposure",
        }
        lines = []
        labels = {
            "total_return": "Total return",
            "cagr": "CAGR",
            "annual_volatility": "Annualised volatility",
            "sharpe": "Sharpe ratio",
            "sortino": "Sortino ratio",
            "max_drawdown": "Max drawdown",
            "calmar": "Calmar ratio",
            "var_95": "Value-at-Risk (95%)",
            "cvar_95": "Expected shortfall (95%)",
            "win_rate": "Win rate",
            "exposure": "Market exposure",
            "num_trades": "Number of trades",
        }
        for key, value in self.to_dict().items():
            label = labels[key]
            if key == "num_trades":
                lines.append(f"{label:<26} {value:>10d}")
            elif key in pct:
                lines.append(f"{label:<26} {value:>10.2%}")
            else:
                lines.append(f"{label:<26} {value:>10.2f}")
        return "\n".join(lines)


def compute_metrics(
    returns: pd.Series,
    positions: pd.Series | None = None,
    periods_per_year: int = TRADING_DAYS,
    risk_free_rate: float = 0.0,
) -> PerformanceReport:
    """Compute the full :class:`PerformanceReport` for a return stream."""
    return PerformanceReport(
        total_return=total_return(returns),
        cagr=cagr(returns, periods_per_year),
        annual_volatility=annualized_volatility(returns, periods_per_year),
        sharpe=sharpe_ratio(returns, periods_per_year, risk_free_rate),
        sortino=sortino_ratio(returns, periods_per_year, risk_free_rate),
        max_drawdown=max_drawdown(returns),
        calmar=calmar_ratio(returns, periods_per_year),
        var_95=value_at_risk(returns, 0.95),
        cvar_95=conditional_var(returns, 0.95),
        win_rate=win_rate(returns, positions),
        exposure=exposure(positions) if positions is not None else float("nan"),
        num_trades=count_trades(positions) if positions is not None else 0,
    )
