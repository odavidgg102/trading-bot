# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Active Strategies

- **`reversal_breakout` (Daily `1D`, default)** — Strictly causal **200 DMA Downtrend → Tight Volatility-Contracted 20-Bar Shelf → Breakout** using standard trading-calendar windows (`RB_BOX_WINDOW=20`, `RB_LONG_WINDOW=252`, `RB_SLOPE_WINDOW=20`, zero hardcoded drop-% or box-height-% cutoffs): trailing year had `close < SMA200` with `SMA200` sloping down over 1 full month -> fixed prior 20-bar shelf contracted (`ATR14 < ATR252`, `range_20 < 0.5 × range_252`, `|close[t-1] - close[t-20]| < 0.5 × range_20`, pause under ceiling) -> fresh close strictly above `high_20`, in the **upper half of the trailing 1-year range** (`close > 0.5 × (low_252 + high_252)`), and above a **still-falling** `SMA200` (`SMA200[t] < SMA200[t-20]`, `RB_REQUIRE_ABOVE_SMA200=true`, optional `RB_USE_SPY_REGIME=false` default). Stop sits just below the recent **`low_20`** (`RB_STOP_BUFFER_ATR=0.1`, optional `RB_MAX_STOP_PCT=0` default), ranked **tightest base first** (tie-broken by higher breakout volume ratio), `1%` risk capped at **`18%` weight** across **`20` positions**, idle cash swept into **`QQQ`**, trailing upward beneath newly confirmed **higher** `4.0× ATR14` ZigZag swing lows.

## Directory Layout
- `strategies/base.py` — `BaseStrategy` & `BaseStrategyConfig` contract.
- `strategies/reversal_breakout.py` — `ReversalBreakoutStrategy` (`reversal_breakout`, Daily `1D`).
- `strategies/_common.py` — Shared causal vectorized indicators, split-alignment helpers, and ETF exclusion list.
- `strategies/_sec_fundamentals.py` — Keyless, rate-limited, point-in-time SEC EDGAR XBRL `companyfacts` engine (`filed <= session_date`) with causal Piotroski F-Score (9 signals).
- `strategies/__init__.py` — Strategy registry (`STRATEGIES`, `DEFAULT_STRATEGY = "reversal_breakout"`).
- `time_utils.py`, `scanner.py`, `israeli_tax.py`, `telegram_report.py`, `portfolio_bot.py` — Market data/universe engine, execution loop, Israeli Section 92 tax accounting, and Telegram/PNG alerts.
- `tests/test_trading_system.py` — Core engine, Israeli tax, SEC EDGAR Piotroski causality, registry, and `reversal_breakout` `pytest` suite.

## Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r bot/requirements.txt
```

## Running Tests & Simulations
Historical tests (`--as-of-date` and `--sim-start`/`--sim-end`) load point-in-time US equities and point-in-time SEC EDGAR filings without any paid API keys. Open positions remain invested at `sim_end` (`close_positions_at_end=False`).

```bash
# Multi-year historical replay (once a strategy is registered)
python bot/portfolio_bot.py --strategy <strategy_name> --sim-start 2014-01-02 --sim-end 2026-12-11 --dry-run

# Unit tests
pytest bot/tests/test_trading_system.py -v
```
