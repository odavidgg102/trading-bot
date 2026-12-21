# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Active Strategies

- **`reversal_breakout` (Daily `1D`, default)** — Strictly causal Dow-Theory market-structure strategy using a **percentage ZigZag (`RB_ZIGZAG_PCT`, default `0.10` = `10%` reversal)** so major swings strictly alternate `LOW -> HIGH -> LOW -> HIGH` with a consistent ruler across low-vol and volatile stocks. Requires a clear prior downtrend (`L0 -> H_prev -> L1 -> H` with `L1 < L0`, `H < H_prev`, and `close[L1] < SMA50[L1] < SMA200[L1]` with falling `SMA50`), enters on the first close breaking above `H` after either the first **Double Bottom** (`|L2 - L1| <= 1 ATR14`) or **Higher Low** (`L2 - L1 > 1 ATR14`, confirmed or pending `L2`), places the stop just below `min(L1, L2)` or `L2` (`0.1 ATR14` buffer), skips stops wider than **`15%`** (`RB_MAX_STOP_PCT`), risks **1% per trade** capped at **`12%` of equity per position** (`RB_MAX_POSITION_WEIGHT`) across up to **`20` positions** (`RB_MAX_POSITIONS`), sweeps idle cash into **`QQQ`** (`CASH_SWEEP_TICKER`), ranks by breakout volume ratio, and trails stops upward beneath newly confirmed **higher** major ZigZag swing lows.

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
