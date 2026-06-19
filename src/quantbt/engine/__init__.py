"""Backtesting engine: portfolio accounting + the vectorised runner."""

from .backtester import Backtester, BacktestResult
from .portfolio import CostModel, simulate

__all__ = ["Backtester", "BacktestResult", "CostModel", "simulate"]
