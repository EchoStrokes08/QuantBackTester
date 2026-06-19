"""Publication-quality static charts (matplotlib).

These produce the figures embedded in the README and saved by the CLI. The
dashboard uses interactive Plotly versions, but matplotlib is used here because
it renders reliably headless and exports crisp PNGs. A small shared style keeps
every figure visually consistent.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless-safe backend
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..analytics.metrics import drawdown_series  # noqa: E402

# --- shared aesthetics -----------------------------------------------------
STRAT_COLOR = "#2563eb"   # blue
BENCH_COLOR = "#9ca3af"   # grey
LOSS_COLOR = "#dc2626"    # red
GAIN_COLOR = "#16a34a"    # green
GRID_KW = dict(alpha=0.25, linewidth=0.7)


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, **GRID_KW)
    ax.margins(x=0.01)


def plot_equity_curve(result, *, log: bool = False) -> plt.Figure:
    """Strategy vs benchmark equity, with a shaded drawdown panel beneath."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 6), height_ratios=[3, 1], sharex=True
    )

    eq = result.equity
    bench = result.benchmark_equity
    ax1.plot(eq.index, eq.values, color=STRAT_COLOR, lw=1.6, label="Strategy")
    ax1.plot(
        bench.index, bench.values, color=BENCH_COLOR, lw=1.4, ls="--",
        label="Buy & Hold",
    )
    ax1.set_title(
        f"{result.strategy_name}  ·  {result.symbol}", fontsize=13, fontweight="bold",
        loc="left",
    )
    ax1.set_ylabel("Equity")
    if log:
        ax1.set_yscale("log")
    ax1.legend(frameon=False, loc="upper left")
    _style(ax1)

    dd = result.drawdown * 100.0
    ax2.fill_between(dd.index, dd.values, 0, color=LOSS_COLOR, alpha=0.35)
    ax2.plot(dd.index, dd.values, color=LOSS_COLOR, lw=0.8)
    ax2.set_ylabel("Drawdown %")
    _style(ax2)
    ax2.xaxis.set_major_locator(mdates.AutoDateLocator())
    fig.tight_layout()
    return fig


def plot_returns_distribution(result) -> plt.Figure:
    """Histogram of strategy returns with VaR/CVaR markers."""
    r = result.net_returns.dropna()
    r = r[r != 0] * 100.0
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(r, bins=60, color=STRAT_COLOR, alpha=0.75, edgecolor="white", linewidth=0.3)
    var = np.quantile(r, 0.05)
    ax.axvline(var, color=LOSS_COLOR, ls="--", lw=1.2, label=f"VaR 95%: {var:.2f}%")
    ax.axvline(r.mean(), color=GAIN_COLOR, ls="-", lw=1.2, label=f"Mean: {r.mean():.3f}%")
    ax.set_title("Distribution of active-period returns", loc="left", fontweight="bold")
    ax.set_xlabel("Return %")
    ax.set_ylabel("Frequency")
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_price_with_regime(data, *, max_points: int = 2000) -> plt.Figure:
    """Price line shaded by hidden regime (synthetic data only)."""
    frame = data.frame
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(frame.index, frame["close"], color="#111827", lw=1.0)
    if "regime" in frame.columns:
        regimes = frame["regime"]
        palette = {
            name: c
            for name, c in zip(regimes.unique(), [GAIN_COLOR, LOSS_COLOR, "#f59e0b"])
        }
        change = regimes != regimes.shift()
        starts = frame.index[change]
        for i, s in enumerate(starts):
            e = starts[i + 1] if i + 1 < len(starts) else frame.index[-1]
            ax.axvspan(s, e, color=palette.get(regimes.loc[s], "#ddd"), alpha=0.12)
        handles = [
            plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.3) for c in palette.values()
        ]
        ax.legend(handles, list(palette), frameon=False, loc="upper left")
    ax.set_title(f"{data.symbol}: price & market regimes", loc="left", fontweight="bold")
    ax.set_ylabel("Price")
    _style(ax)
    fig.tight_layout()
    return fig


def plot_strategy_comparison(table: pd.DataFrame, metric: str = "sharpe") -> plt.Figure:
    """Horizontal bar chart ranking strategies by a chosen metric."""
    s = table[metric].sort_values()
    colors = [GAIN_COLOR if v >= 0 else LOSS_COLOR for v in s.values]
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(s) + 1.5))
    ax.barh(s.index, s.values, color=colors, alpha=0.85)
    ax.axvline(0, color="#374151", lw=0.8)
    ax.set_title(f"Strategy comparison by {metric}", loc="left", fontweight="bold")
    ax.set_xlabel(metric)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_walkforward(wf_result) -> plt.Figure:
    """Out-of-sample equity plus per-fold in-sample vs out-of-sample Sharpe."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 7), height_ratios=[2, 1.3]
    )

    from ..analytics.metrics import equity_curve

    oos_eq = equity_curve(wf_result.oos_returns, 10_000.0)
    ax1.plot(oos_eq.index, oos_eq.values, color=STRAT_COLOR, lw=1.6)
    ax1.set_title(
        f"Walk-forward out-of-sample equity · {wf_result.strategy_cls_name} "
        f"on {wf_result.symbol}",
        loc="left", fontweight="bold",
    )
    ax1.set_ylabel("Equity (OOS only)")
    _style(ax1)

    folds = wf_result.folds_table()
    x = np.arange(len(folds))
    width = 0.4
    ax2.bar(x - width / 2, folds["is_sharpe"], width, label="In-sample", color=BENCH_COLOR)
    ax2.bar(x + width / 2, folds["oos_sharpe"], width, label="Out-of-sample", color=STRAT_COLOR)
    ax2.axhline(0, color="#374151", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"F{i}" for i in folds["fold"]])
    ax2.set_ylabel("Sharpe")
    ax2.set_title("In-sample vs out-of-sample Sharpe per fold", loc="left")
    ax2.legend(frameon=False)
    _style(ax2)
    fig.tight_layout()
    return fig


def save_fig(fig: plt.Figure, path: str, dpi: int = 130) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
