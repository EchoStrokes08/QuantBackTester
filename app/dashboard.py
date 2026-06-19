"""Interactive backtesting dashboard (Streamlit + Plotly).

Run it with::

    pip install -e ".[app]"
    streamlit run app/dashboard.py

Everything works offline against the synthetic data source; switch the data
source in the sidebar to Yahoo or a crypto exchange to use live data (requires
``pip install -e ".[live]"`` and an internet connection).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from quantbt.analytics import WalkForwardAnalyzer
from quantbt.data import CachedDataSource, PriceData, SyntheticDataSource
from quantbt.engine import Backtester, CostModel
from quantbt.strategies import (
    STRATEGIES,
    BuyAndHold,
    MeanReversion,
    Momentum,
    MovingAverageCrossover,
    RSIStrategy,
)

# --- palette ---------------------------------------------------------------
STRAT = "#2563eb"
BENCH = "#94a3b8"
GAIN = "#16a34a"
LOSS = "#dc2626"

st.set_page_config(
    page_title="quantbt · backtesting engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --- data loading (cached) -------------------------------------------------
@st.cache_data(show_spinner=False)
def load_synthetic(symbol: str, start: str, end: str, seed: int) -> pd.DataFrame:
    data = SyntheticDataSource(seed=seed).fetch(symbol, start=start, end=end)
    return data.frame


@st.cache_data(show_spinner=True)
def load_live(source: str, symbol: str, start: str, end: str, exchange: str) -> pd.DataFrame:
    if source == "Yahoo Finance":
        from quantbt.data import YahooDataSource

        src = CachedDataSource(YahooDataSource(), db_path="data/cache.db")
    else:
        from quantbt.data import CryptoDataSource

        src = CachedDataSource(CryptoDataSource(exchange=exchange), db_path="data/cache.db")
    return src.fetch(symbol, start=start, end=end).frame


def build_strategy(name: str, params: dict):
    cls = STRATEGIES[name]
    try:
        return cls(**params)
    except (TypeError, ValueError):
        return cls()


def strategy_controls(name: str) -> dict:
    """Render the parameter widgets appropriate to the chosen strategy."""
    p: dict = {}
    if name == "ma_crossover":
        p["fast"] = st.slider("Fast MA window", 5, 100, 20, 5)
        p["slow"] = st.slider("Slow MA window", 50, 300, 100, 10)
    elif name == "momentum":
        p["lookback"] = st.slider("Lookback (days)", 10, 250, 90, 10)
        p["threshold"] = st.slider("Entry threshold", 0.0, 0.10, 0.0, 0.01)
    elif name == "mean_reversion":
        p["window"] = st.slider("Z-score window", 5, 60, 20, 5)
        p["entry_z"] = st.slider("Entry Z", 0.5, 3.0, 1.5, 0.1)
        p["exit_z"] = st.slider("Exit Z", 0.0, 1.0, 0.25, 0.05)
    elif name == "rsi":
        p["period"] = st.slider("RSI period", 5, 30, 14, 1)
        p["oversold"] = st.slider("Oversold level", 10.0, 40.0, 30.0, 1.0)
        p["overbought"] = st.slider("Overbought level", 60.0, 90.0, 70.0, 1.0)
    if name in {"ma_crossover", "momentum", "mean_reversion", "rsi"}:
        p["allow_short"] = st.checkbox("Allow short positions", value=False)
    return p


# --- plotly figures --------------------------------------------------------
def equity_figure(result) -> go.Figure:
    eq, bench, dd = result.equity, result.benchmark_equity, result.drawdown * 100
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28],
        vertical_spacing=0.06,
        subplot_titles=("Equity curve", "Drawdown %"),
    )
    fig.add_trace(go.Scatter(x=eq.index, y=eq.values, name="Strategy",
                             line=dict(color=STRAT, width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=bench.index, y=bench.values, name="Buy & Hold",
                             line=dict(color=BENCH, width=1.6, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=dd.index, y=dd.values, name="Drawdown",
                             fill="tozeroy", line=dict(color=LOSS, width=1),
                             showlegend=False), row=2, col=1)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=1.12, x=0),
                      hovermode="x unified", template="plotly_white")
    return fig


def comparison_bar(table: pd.DataFrame, metric: str) -> go.Figure:
    s = table[metric].sort_values()
    colors = [GAIN if v >= 0 else LOSS for v in s.values]
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h",
                           marker_color=colors))
    fig.update_layout(height=60 * len(s) + 120, template="plotly_white",
                      margin=dict(l=10, r=10, t=30, b=10),
                      title=f"Ranked by {metric}")
    return fig


def walkforward_figure(wf) -> go.Figure:
    from quantbt.analytics.metrics import equity_curve

    folds = wf.folds_table()
    oos_eq = equity_curve(wf.oos_returns, 10_000.0)
    fig = make_subplots(
        rows=2, cols=1, row_heights=[0.55, 0.45], vertical_spacing=0.12,
        subplot_titles=("Out-of-sample equity (stitched)",
                        "In-sample vs out-of-sample Sharpe per fold"),
    )
    fig.add_trace(go.Scatter(x=oos_eq.index, y=oos_eq.values, name="OOS equity",
                             line=dict(color=STRAT, width=2), showlegend=False),
                  row=1, col=1)
    labels = [f"F{i}" for i in folds["fold"]]
    fig.add_trace(go.Bar(x=labels, y=folds["is_sharpe"], name="In-sample",
                         marker_color=BENCH), row=2, col=1)
    fig.add_trace(go.Bar(x=labels, y=folds["oos_sharpe"], name="Out-of-sample",
                         marker_color=STRAT), row=2, col=1)
    fig.update_layout(height=620, template="plotly_white", barmode="group",
                      margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.12, x=0))
    return fig


def metric_row(report, bench=None) -> None:
    """Render headline metrics as cards with deltas vs the benchmark."""
    cols = st.columns(6)
    specs = [
        ("Total return", "total_return", "{:.1%}"),
        ("CAGR", "cagr", "{:.1%}"),
        ("Sharpe", "sharpe", "{:.2f}"),
        ("Sortino", "sortino", "{:.2f}"),
        ("Max drawdown", "max_drawdown", "{:.1%}"),
        ("Calmar", "calmar", "{:.2f}"),
    ]
    d = report.to_dict()
    bd = bench.to_dict() if bench else None
    for col, (label, key, fmt) in zip(cols, specs):
        delta = None
        if bd is not None:
            diff = d[key] - bd[key]
            delta = fmt.format(diff)
        col.metric(label, fmt.format(d[key]), delta=delta)


# --- sidebar ---------------------------------------------------------------
st.sidebar.title("📈 quantbt")
st.sidebar.caption("Quantitative backtesting engine with walk-forward validation")

source = st.sidebar.selectbox(
    "Data source", ["Synthetic (offline)", "Yahoo Finance", "Crypto (ccxt)"]
)
default_symbol = {"Synthetic (offline)": "DEMO", "Yahoo Finance": "SPY",
                  "Crypto (ccxt)": "BTC/USDT"}[source]
symbol = st.sidebar.text_input("Symbol", default_symbol)
exchange = "binance"
seed = 42
if source == "Crypto (ccxt)":
    exchange = st.sidebar.text_input("Exchange", "binance")
if source == "Synthetic (offline)":
    seed = st.sidebar.number_input("Random seed", 0, 9999, 42, 1)

col_a, col_b = st.sidebar.columns(2)
start = col_a.text_input("Start", "2015-01-01")
end = col_b.text_input("End", "2024-12-31")

st.sidebar.divider()
strategy_name = st.sidebar.selectbox(
    "Strategy", [s for s in STRATEGIES if s != "buy_and_hold"],
    format_func=lambda s: s.replace("_", " ").title(),
)
params = strategy_controls(strategy_name)

st.sidebar.divider()
st.sidebar.subheader("Costs & capital")
capital = st.sidebar.number_input("Initial capital", 1000, 10_000_000, 10_000, 1000)
commission = st.sidebar.slider("Commission (bps)", 0.0, 30.0, 5.0, 0.5)
slippage = st.sidebar.slider("Slippage (bps)", 0.0, 20.0, 2.0, 0.5)


# --- load data -------------------------------------------------------------
try:
    if source == "Synthetic (offline)":
        frame = load_synthetic(symbol, start, end, int(seed))
    else:
        frame = load_live(source, symbol, start, end, exchange)
except Exception as exc:  # noqa: BLE001 - surface any data error to the user
    st.error(
        f"Could not load data: {exc}\n\n"
        "Live sources need `pip install -e \".[live]\"` and internet access. "
        "Use the **Synthetic (offline)** source to explore without a connection."
    )
    st.stop()


data = PriceData(symbol=symbol, frame=frame)
bt = Backtester(
    initial_capital=float(capital),
    cost_model=CostModel(commission_bps=commission, slippage_bps=slippage),
)

# --- header ----------------------------------------------------------------
st.title("Quantitative Backtesting Engine")
st.markdown(
    "Test trading strategies with realistic costs, benchmark them against "
    "buy-and-hold, and validate them out-of-sample with walk-forward analysis."
)

tab_overview, tab_compare, tab_wf = st.tabs(
    ["📊 Strategy backtest", "🏁 Compare all", "🔬 Walk-forward validation"]
)

with tab_overview:
    strat = build_strategy(strategy_name, params)
    result = bt.run(data, strat)
    st.subheader(strat.describe())
    metric_row(result.metrics, result.benchmark_metrics)
    st.caption("Deltas shown are strategy minus buy-and-hold.")
    st.plotly_chart(equity_figure(result), use_container_width=True)
    with st.expander("Full metric table (strategy vs buy & hold)"):
        st.dataframe(result.comparison_table().style.format("{:.4f}"),
                     use_container_width=True)

with tab_compare:
    st.subheader("All strategies, ranked")
    metric_choice = st.selectbox(
        "Rank by", ["sharpe", "sortino", "cagr", "calmar", "total_return", "max_drawdown"]
    )
    strategies = [
        MovingAverageCrossover(), Momentum(), MeanReversion(), RSIStrategy(),
    ]
    table = bt.compare(data, strategies)
    # Add buy & hold as the reference row.
    bh = bt.run(data, BuyAndHold())
    table.loc["buy_and_hold"] = bh.metrics.to_series()
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.dataframe(table.style.format("{:.3f}").background_gradient(
            subset=[metric_choice], cmap="Blues"), use_container_width=True)
    with c2:
        st.plotly_chart(comparison_bar(table, metric_choice), use_container_width=True)
    st.info(
        "In a trending market, buy-and-hold is a famously hard benchmark to "
        "beat on a risk-adjusted basis. Active strategies often justify "
        "themselves through **lower drawdowns**, not higher returns."
    )

with tab_wf:
    st.subheader("Walk-forward out-of-sample validation")
    st.markdown(
        "Parameters are optimised on each **in-sample** window, then locked and "
        "evaluated on the **following** window the optimiser never saw. A large "
        "gap between in-sample and out-of-sample Sharpe is the signature of "
        "overfitting."
    )
    c1, c2 = st.columns(2)
    is_periods = c1.slider("In-sample window (days)", 200, 1000, 504, 50)
    oos_periods = c2.slider("Out-of-sample window (days)", 60, 400, 126, 10)
    if st.button("Run walk-forward", type="primary"):
        with st.spinner("Optimising across folds…"):
            wf = WalkForwardAnalyzer(
                STRATEGIES[strategy_name], is_periods=is_periods, oos_periods=oos_periods
            ).run(data)
        gap = wf.avg_overfit_gap
        m1, m2, m3 = st.columns(3)
        m1.metric("Out-of-sample Sharpe", f"{wf.metrics.sharpe:.2f}")
        m2.metric("OOS max drawdown", f"{wf.metrics.max_drawdown:.1%}")
        m3.metric("Avg overfit gap (IS − OOS)", f"{gap:.2f}",
                  help="Higher = more overfitting. Positive means in-sample "
                       "flattered the strategy.")
        st.plotly_chart(walkforward_figure(wf), use_container_width=True)
        st.dataframe(wf.folds_table(), use_container_width=True, hide_index=True)
    else:
        st.caption("Set the windows and press **Run walk-forward**.")

st.divider()
st.caption(
    "Built with quantbt · synthetic data is deterministic (seeded) so results "
    "reproduce exactly · not investment advice."
)
