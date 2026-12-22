# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Active Strategies

- **`reversal_breakout` (Daily `1D`, default)** — Adaptive, strictly causal **Trough-to-Base** strategy: finds the trailing 1-year trough (`RB_LOOKBACK_BARS`, default `252`) and prior peak, confirms a falling `SMA200` downtrend (`SMA200[trough] < SMA200[peak]` and `close[trough] < SMA200[trough]`), requires calm, alive stabilization (no new low for `>= RB_MIN_BASE_BARS` = `45` bars, `ATR14[now] < ATR14[trough]`, pre-breakout `NATR14` between `RB_MIN_NATR_PCT` = `0.8%` and `RB_MAX_NATR_PCT` = `4.5%`, overnight base gaps inside `[-RB_MAX_BASE_GAP_DOWN_PCT, +RB_MAX_BASE_GAP_UP_PCT]` = `[-8%, +30%]`, and at least `RB_MIN_PAUSE_BARS` = `8` bars under the ceiling), enters on the first close strictly above `base_high` **and above a flattened/rising `SMA200`** (`RB_REQUIRE_ABOVE_SMA200=true`, `RB_REQUIRE_FLAT_SMA200=true`, `RB_SMA200_SLOPE_BARS=20`, pre-breakout extension `<= RB_MAX_EXT_ABOVE_SMA200` = `30%`) when **`SPY > SMA200`** (`RB_USE_SPY_REGIME=true`), places the stop just below the post-ceiling pullback low (or `trough_low`), caps stop width at **`15%`** (`RB_MAX_STOP_PCT`), risks **1% per trade** capped at **`18%` position weight** (`RB_MAX_POSITION_WEIGHT`) across up to **`20` positions** (`RB_MAX_POSITIONS`), sweeps idle cash into **`QQQ`** (`CASH_SWEEP_TICKER`), and trails stops upward beneath newly confirmed **higher** `4.0× ATR14` ZigZag swing lows.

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
