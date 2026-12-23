# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Active Strategies

- **`reversal_breakout` (Daily `1D`, default)** — Strictly causal **Downtrend → TTM Volatility Squeeze → Breakout** strategy using classic textbook rules (no arbitrary %/bar/ratio cutoffs): prior **price below downward-sloping `SMA200`** (`close < SMA200` and `SMA200[t] < SMA200[t-1]`) -> **`BB(20, 2.0σ) ⊂ KC(20, 1.5× ATR20)`** volatility squeeze (`RB_SQUEEZE_WINDOW`/`RB_BB_MULT`/`RB_KC_MULT`) -> first close strictly above `squeeze_high` and `SMA200` (`RB_REQUIRE_ABOVE_SMA200=true`, optional `RB_USE_SPY_REGIME=false` by default). Stop sits just below the tight squeeze floor (`RB_STOP_BUFFER_ATR=0.1`, optional `RB_MAX_STOP_PCT=0` default since **1% risk/trade** auto-sizes shares), capped at **`18%` weight** (`RB_MAX_POSITION_WEIGHT`) across up to **`20` positions** (`RB_MAX_POSITIONS`), idle cash swept into **`QQQ`** (`CASH_SWEEP_TICKER`), trailing upward beneath newly confirmed **higher** `4.0× ATR14` ZigZag swing lows.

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
