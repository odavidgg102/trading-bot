# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Active Strategies

- **`reversal_breakout` (Daily `1D`, default)** — Strictly causal **Downtrend → No-New-Lows Squeeze Base → Breakout** turnaround strategy. Requires a sustained prior downtrend (`>=40` death-cross bars `SMA50 < SMA200` and `>=20%` peak-to-trough decline), no new 1-year low for at least `30` bars, two-scale volatility contraction (`BBW20 <= trailing 126d median` and `ATR14 < ATR252`), and a fresh close above the 20-day consolidation ceiling and `SMA200` with positive 6-month recovery drift (`RB_REQUIRE_POSITIVE_MOM=true`, `close[t] > close[t - 126]`). Ranks qualifying breakouts cross-sectionally by the **equal-weight sum of 3 structural ranks** (turnaround leadership `near_52w × 6M risk-adjusted momentum`, 20-day base up/down volume accumulation, and tightest `ATR14 / ATR252` contraction). Uses native `1%` risk sizing against the 20-day consolidation floor capped at slot-balanced weight `1 / max_positions` (`5%` for `20` slots via `RB_MAX_POSITION_WEIGHT`, `RB_MAX_POSITIONS=20`), sweeps idle cash into **`QQQ`**, and trails winners with a causal **`4.0× ATR14` ZigZag higher-swing-low stop** (`RB_TRAIL_ATR_MULT=4.0`).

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
