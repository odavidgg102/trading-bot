# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Active Strategies

- **`reversal_breakout` (Daily `1D`, default)** — Strictly causal **Downtrend → No-New-Lows Squeeze Base → Breakout** turnaround strategy. Requires a sustained prior downtrend (`>=40` death-cross bars `SMA50 < SMA200` and `>=20%` peak-to-trough decline), no new 1-year low for at least `30` bars, two-scale volatility contraction (`BBW20 <= trailing 126d median` and `ATR14 < ATR252`), and a fresh close above the 20-day consolidation ceiling, `SMA200`, and rising `SMA50` with positive 6-month recovery drift (`RB_REQUIRE_POSITIVE_MOM=true`), positive benchmark excess RS (`RB_REQUIRE_EXCESS_RS_POSITIVE=true`), breakout candle/volume quality (`RB_REQUIRE_BREAKOUT_QUALITY=true`, `RB_MIN_BREAKOUT_VOL_RATIO=1.1`), and an anti-chase pivot extension guard (`RB_MAX_BREAKOUT_EXT_ATR=2.5`). Ranks qualifying breakouts by an equal-weight ordinal rank sum of **`excess_ret_126 × (close / high_252)`** and **`sector_rs_pct`** (`RB_USE_SECTOR_RS_RANK=true`; falls back to `turnaround_lead_score` when sector RS is absent). Runs concentrated top-10 sizing (`RB_MAX_POSITIONS=10`, `RB_RISK_PER_TRADE=0.02`, slot-balanced `RB_MAX_POSITION_WEIGHT=0.10`), enforces canonical SPDR sector caps (`RB_MAX_PER_SECTOR=2` mapping Nasdaq/Finviz aliases to ETF keys), caps aggregate open capital-at-risk heat (`RB_MAX_PORTFOLIO_HEAT=0.12`; BE-locked positions contribute `0` heat), and throttles new-entry risk in drawdowns (`RB_DD_THROTTLE_PCT=0.15`, `RB_DD_RISK_SCALE=0.5`). Gates the idle **`QQQ`** cash sweep on `QQQ >= SMA200` (`RB_SWEEP_REGIME_MODE=sma200`) and exits the sweep to cash after `5` consecutive closes below `SMA200` (`RB_SWEEP_EXIT_TO_CASH=true`, `RB_SWEEP_EXIT_CONFIRM_BARS=5`). Locks ATR-normalized net breakeven at **`+2.5R`** (`RB_BREAKEVEN_LOCK_R=2.5`, `RB_BE_RISK_ATR_CAP=2.5`, `RB_BE_LOCK_BUFFER_PCT=0.0025`), trails post-BE winners with a **hybrid `4.0× ATR14` Chandelier + ZigZag higher-swing-low stop** (`RB_CHANDELIER_ATR_MULT=4.0`, `RB_TRAIL_ATR_MULT=4.0`), and exits flat/underwater dead money after **`90` bars** (`RB_DEAD_MONEY_BARS=90`). Supports an optional reversible entry toggle (`RB_ENTRY_MODE=breakout|retest`, default `breakout`; `RB_RETEST_WINDOW=15`).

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