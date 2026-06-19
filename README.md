# quantbt — a quantitative backtesting engine

> Test trading strategies with realistic costs, benchmark them honestly against buy-and-hold, and validate them **out-of-sample** with walk-forward analysis.

<p>
<img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-blue">
<img alt="Tests" src="https://img.shields.io/badge/tests-77%20passing-brightgreen">
<img alt="Coverage" src="https://img.shields.io/badge/core%20coverage-~95%25-brightgreen">
<img alt="License" src="https://img.shields.io/badge/license-MIT-black">
</p>

`quantbt` is a compact, well-tested Python library for researching systematic trading strategies. It was built to demonstrate the thing that actually matters in quantitative finance: **not predicting prices, but measuring risk honestly and refusing to fool yourself with overfit backtests.**

Most strategy backtests look amazing and mean nothing, because the strategy was tuned on the very data it's evaluated on. `quantbt` is designed around the discipline that separates a credible result from a curve-fit fantasy — a vectorised engine with no look-ahead bias, professional risk metrics, and walk-forward out-of-sample validation that *quantifies* overfitting instead of hiding it.

![Equity curve of the momentum strategy versus buy-and-hold, with a drawdown panel](assets/equity_curve.png)

---

## Why this project is different

Search "crypto price prediction" and you'll find a thousand notebooks training an LSTM to forecast Bitcoin. They don't work, and anyone who has worked on a trading desk knows it. This project deliberately takes the opposite stance:

- **It benchmarks everything against buy-and-hold.** A strategy that isn't compared to simply holding the asset is meaningless.
- **It models real frictions.** Commission and slippage are charged on every trade, in basis points of turnover.
- **It cannot peek at the future.** Signals are shifted forward one bar before they are ever acted on — the single most common backtesting bug, made structurally impossible.
- **It validates out-of-sample.** Walk-forward analysis optimises parameters on a training window, locks them, and trades them on a window the optimiser never saw. The gap between in-sample and out-of-sample performance is reported per fold.
- **It tells the truth in the results.** The headline finding below is that the active strategies *underperform* buy-and-hold on a risk-adjusted basis in a trending market — and the README says so. That honesty is the point.

---

## Features

- **Pluggable data layer** — one interface, three sources: a deterministic synthetic generator (works offline, no API keys), Yahoo Finance (equities/ETFs via `yfinance`), and 100+ crypto exchanges (via `ccxt`). A transparent **SQLite cache** wraps any source.
- **Five strategies** behind a clean `Strategy` base class — moving-average crossover, time-series momentum, mean reversion (Z-score / Bollinger), RSI, and a buy-and-hold benchmark — each with a hyper-parameter grid for optimisation.
- **Vectorised backtesting engine** with a configurable transaction-cost model and a guaranteed one-bar execution lag.
- **Professional analytics** — total return, CAGR, annualised volatility, Sharpe, Sortino, max drawdown, Calmar, Value-at-Risk and expected shortfall, win rate, exposure, and trade count.
- **Walk-forward validation** — rolling in-sample/out-of-sample optimisation with a per-fold overfitting report.
- **Interactive dashboard** — a Streamlit + Plotly app to explore strategies, costs, and walk-forward results in the browser.
- **Tested to ~95% on the core** — 77 `pytest` tests covering metric correctness, signal causality, the no-look-ahead guarantee, cache round-trips, and walk-forward fold construction.

---

## Architecture

The library is four small, independently testable layers. The key design decision is that **strategies, the engine, and the metrics never know where the data came from** — which is what lets the entire pipeline run offline against deterministic data and makes every piece trivial to unit-test.

```
                ┌─────────────────────────────────────────────┐
   data  ──────▶│ DataSource (ABC)                             │
                │   • SyntheticDataSource  (regime-switching)  │
                │   • YahooDataSource / CryptoDataSource       │
                │   • CachedDataSource     (SQLite decorator)  │
                └─────────────────────────────────────────────┘
                                   │  PriceData (validated OHLCV)
                                   ▼
                ┌─────────────────────────────────────────────┐
strategies ────▶│ Strategy (ABC) → target positions in [-1,1]  │
                │   causal signals + param_grid() for tuning   │
                └─────────────────────────────────────────────┘
                                   │  signals
                                   ▼
                ┌─────────────────────────────────────────────┐
   engine ─────▶│ Backtester  (vectorised, look-ahead-safe)    │
                │   positions = signals.shift(1)               │
                │   net = positions·returns − costs(turnover)  │
                └─────────────────────────────────────────────┘
                                   │  returns / equity
                                   ▼
                ┌─────────────────────────────────────────────┐
 analytics ────▶│ metrics  +  WalkForwardAnalyzer              │
   & viz        │ Sharpe/Sortino/MDD/Calmar/VaR · IS-vs-OOS    │
                └─────────────────────────────────────────────┘
```

```
src/quantbt/
├── data/         # base.py · synthetic.py · yahoo.py · crypto.py · cache.py
├── strategies/   # base.py · moving_average.py · momentum.py · mean_reversion.py · rsi.py · buy_and_hold.py
├── engine/       # portfolio.py (cost model) · backtester.py
├── analytics/    # metrics.py · walkforward.py
├── viz/          # plots.py (matplotlib tear-sheets)
└── cli.py        # `quantbt run | compare | walkforward`
app/dashboard.py  # Streamlit + Plotly UI
tests/            # 77 pytest tests
examples/         # run_backtest.py (reproduces every figure below)
```

---

## Quickstart

```bash
git clone <your-repo-url> quant-backtester
cd quant-backtester
pip install -e .            # core only (offline/synthetic + tests)
# optional extras:
pip install -e ".[live]"    # Yahoo + crypto data sources
pip install -e ".[app]"     # Streamlit dashboard
pip install -e ".[dev]"     # pytest + coverage
```

### Command line

```bash
# Backtest one strategy on synthetic data and compare to buy & hold
quantbt run --strategy momentum --lookback 90

# Rank every strategy at once
quantbt compare

# The honest test: walk-forward out-of-sample validation
quantbt walkforward --strategy momentum

# Use real data instead (requires the [live] extra)
quantbt run --strategy ma_crossover --source yahoo --symbol SPY
quantbt run --strategy mean_reversion --source crypto --symbol BTC/USDT
```

### Python API

```python
from quantbt.data import SyntheticDataSource
from quantbt.strategies import Momentum
from quantbt.engine import Backtester, CostModel

data = SyntheticDataSource(seed=42).fetch("DEMO", start="2015-01-01")
bt = Backtester(initial_capital=10_000, cost_model=CostModel(commission_bps=5, slippage_bps=2))

result = bt.run(data, Momentum(lookback=90))
print(result.summary())                 # headline metrics
print(result.comparison_table())         # strategy vs buy-and-hold
```

```python
# Walk-forward validation in three lines
from quantbt.analytics import WalkForwardAnalyzer

wf = WalkForwardAnalyzer(Momentum, is_periods=504, oos_periods=126).run(data)
print(wf.folds_table())          # per-fold in-sample vs out-of-sample Sharpe
print(wf.avg_overfit_gap)        # how much in-sample flattered the strategy
```

### Dashboard

```bash
streamlit run app/dashboard.py
```

---

## Results & the honest narrative

All numbers below come from `examples/run_backtest.py` on the bundled synthetic market (a reproducible, regime-switching series of 2,609 daily bars, 2015–2024, seed 42), with 5 bps commission + 2 bps slippage. Re-running reproduces them exactly.

### 1. No active strategy beats buy-and-hold on risk-adjusted return

| Strategy | Total return | CAGR | Volatility | **Sharpe** | Sortino | Max drawdown | Calmar | Trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Buy & Hold *(benchmark)* | **503.3%** | **19.0%** | 22.7% | **0.88** | 1.29 | −32.2% | 0.59 | 1 |
| MA crossover (20/100) | 268.8% | 13.4% | 18.7% | 0.77 | 1.14 | **−24.4%** | 0.55 | 12 |
| Mean reversion (20, 1.5σ) | 101.8% | 7.0% | 13.8% | 0.56 | 0.83 | −25.3% | 0.28 | 67 |
| Momentum (90d) | 139.4% | 8.8% | 18.6% | 0.55 | 0.79 | −23.7% | 0.37 | 50 |
| RSI (14) | −0.2% | 0.0% | 11.4% | 0.06 | 0.08 | −24.4% | 0.00 | 6 |

![Strategies ranked by Sharpe ratio](assets/strategy_comparison.png)

**The takeaway is exactly the kind of result you should expect and report:** in a market with strong positive drift, simply holding the asset is very hard to beat on a risk-adjusted basis. The active strategies trade return away to costs and to time spent in cash.

### 2. …but they meaningfully reduce drawdown

What the active strategies *do* deliver is **downside protection**. The moving-average crossover cuts the worst drawdown from −32% to −24% by stepping aside during sustained declines; momentum holds the asset only ~68% of the time. That trade-off — give up some upside to sleep at night — is the real, defensible value proposition of trend-following, and the metrics make it explicit rather than hand-wavy.

### 3. Walk-forward exposes overfitting that a naive backtest hides

This is the centrepiece. Optimising momentum's parameters on each 2-year in-sample window and trading them on the *following* 6-month window the optimiser never saw, across 16 folds:

| | In-sample (optimised) | Out-of-sample (honest) |
|---|---:|---:|
| Sharpe (typical fold) | ~0.6 – 1.5 | **0.38 overall** |
| Average IS − OOS Sharpe gap | — | **+0.78** |
| OOS total return | — | 35.8% |
| OOS max drawdown | — | −21.4% |

![Walk-forward out-of-sample equity and per-fold in-sample vs out-of-sample Sharpe](assets/walkforward.png)

In the lower panel, the **grey in-sample bars are reliably positive** — optimisation can always make the past look good — while the **blue out-of-sample bars swing from strongly positive to sharply negative.** That systematic +0.78 Sharpe gap is the quantitative fingerprint of overfitting. It is *why* a backtest that reports only in-sample numbers should never be trusted, and being able to measure it is the whole point of the exercise.

---

## How walk-forward analysis works

```
|<-------- in-sample (optimise params) -------->|<-- out-of-sample (evaluate) -->|
                                                |<------- in-sample ------------>|<-- out-of-sample -->|
                                                                                 | ... window rolls forward ...
```

For each fold the analyzer grid-searches the strategy's parameters on the in-sample window (maximising in-sample Sharpe), **locks** the winning parameters, and applies them untouched to the next out-of-sample window. Stitching the out-of-sample windows together produces an equity curve built entirely from data no optimiser ever touched — the only performance estimate worth quoting.

---

## The synthetic market

The bundled `SyntheticDataSource` is not a toy random walk. It models the regime structure real markets exhibit — a **two-state Markov chain** switching between a low-volatility *bull* regime and a high-volatility *choppy/bear* regime, with geometric-Brownian returns whose drift and volatility depend on the hidden state. The transition matrix is tuned so the asset spends ~70% of its time trending upward, punctuated by sharp drawdowns. This gives a series where momentum genuinely works in trends and decays in chop — so the strategies can be *told apart* — while a fixed seed keeps it perfectly reproducible for tests.

![Synthetic price path shaded by hidden market regime](assets/price_regimes.png)

Swap `SyntheticDataSource` for `YahooDataSource` or `CryptoDataSource` and every line of the analysis runs identically on real markets.

---

## Testing

```bash
pytest                      # 77 tests
pytest --cov=quantbt        # with coverage
```

The suite asserts the things that are easy to get silently wrong:

- **Metric correctness** — Sharpe, drawdown, VaR, etc. checked to the decimal on hand-computed series (and a zero-volatility edge case that previously produced an absurd Sharpe — caught and fixed).
- **Signal causality** — truncating the price history must not change earlier signals, proving no strategy peeks at the future.
- **The no-look-ahead guarantee** — positions are verified to equal signals shifted by exactly one bar.
- **Cost monotonicity** — a frictional backtest can never out-earn the same run with zero costs.
- **Cache integrity** — prices survive a SQLite round-trip to full float precision, and symbols don't leak into each other.
- **Walk-forward mechanics** — folds don't overlap, in-sample always precedes out-of-sample, and out-of-sample length matches the window schedule.

Core modules (data, strategies, engine, analytics) sit at ~95% coverage; the gap is the live API connectors, which require a network connection to exercise.

---

## Roadmap

Natural extensions, in rough order of value:

- **Event-driven engine** modelling intraday order fills and partial executions, to complement the vectorised one.
- **Multi-asset portfolios** with position sizing, volatility targeting, and correlation-aware allocation.
- **Parameter-stability heatmaps** — show that good parameters form a plateau, not a fragile spike.
- **Transaction-cost sensitivity** sweeps to find the cost level at which an edge disappears.
- **More strategies** — pairs/statistical arbitrage, breakout systems, volatility carry.

---

## Tech stack

Python · NumPy · pandas · matplotlib · Plotly · Streamlit · SQLite · `yfinance` · `ccxt` · pytest

## Disclaimer

This project is for research and educational purposes only. Nothing here is investment advice. Past performance — especially simulated past performance — does not indicate future results.

## License

MIT — see [LICENSE](LICENSE).
