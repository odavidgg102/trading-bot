# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Active Strategies

- **`reversal_breakout` (Daily `1D`, default)** — Strictly causal **52-Week High × 6-Month Risk-Adjusted Momentum** rotation designed for tax-efficient compounding (`close > SMA200`, `close >= MIN_PRICE`, `dv20 >= MIN_DOLLAR_VOL`). Ranks eligible liquid stocks by `(close / high_252) × (ret_126 / (std_126 × sqrt(126)))` (`RB_HIGH_WINDOW=252`, `RB_MOM_WINDOW=126`, `RB_SMA_WINDOW=200`, optional `RB_USE_SPY_REGIME=false`). Uses native `1%` risk sizing against a **`4.0× ATR14` initial protective stop** (`RB_STOP_ATR_MULT=4.0`, volatility parity capped at `RB_MAX_POSITION_WEIGHT=0.12` across `RB_MAX_POSITIONS=20` slots), sweeps idle cash into **`QQQ`**, and runs a **quarterly rank-decay review** (`RB_REVIEW_INTERVAL_BARS=60`, retaining positions still above `SMA200` within top `RB_RANK_BUFFER_MULT × max_positions` = top `60`) with month-start backtest refills.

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
