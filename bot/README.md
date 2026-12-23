# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Active Strategies

- **`reversal_breakout` (Daily `1D`, default)** — Strictly causal pure Dow-Theory **Drop → Consolidation → Breakout** strategy with **zero arbitrary %/bar/ratio cutoffs**: uses ATR14-scaled confirmed swing pivots (`RB_ZIGZAG_ATR_MULT=4.0`) to require a confirmed lower-low downtrend (`L1 < L0`, prior peak `H0 > consol_high`), followed by a confirmed bounce and support hold (`>= L1`), entering on the first close strictly above `consol_high` and `SMA200` (`RB_REQUIRE_ABOVE_SMA200=true`) when **`SPY > SMA200`** is enabled (optional `RB_USE_SPY_REGIME=false` by default). Stop sits below the consolidation pullback low (`RB_STOP_BUFFER_ATR=0.1`, optional `RB_MAX_STOP_PCT=0` disabled by default since fixed **1% risk/trade** auto-sizes shares), capped at **`18%` weight** (`RB_MAX_POSITION_WEIGHT`) across up to **`20` positions** (`RB_MAX_POSITIONS`), idle cash swept into **`QQQ`** (`CASH_SWEEP_TICKER`), trailing upward beneath newly confirmed **higher** swing lows.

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
