# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Active Strategy: `quality_value` (Daily 1D)

Pure peer-reviewed, zero-magic-threshold fundamental stock-picking strategy on the point-in-time S&P 500 (`universe_scope = "sp500"`), indexed strictly by SEC EDGAR XBRL `filed` dates (`filed <= session_date`) with split-adjusted enterprise value:

1. **Gross Profitability** (*Novy-Marx, 2013*): `TTM Gross Profit / Total Assets` (higher is better).
2. **Earnings Yield / Acquirer's Multiple** (*Greenblatt, 2005; Gray & Carlisle, 2012*): `TTM EBIT / Enterprise Value` (higher is better).
3. **Conservative Asset Growth — FF5 `CMA`** (*Fama & French, 2015*): `-asset_growth_yoy` (lower YoY asset expansion is better).
4. **Operating Cash Accruals** (*Sloan, 1996*): `(TTM OCF - TTM Net Income) / Total Assets` (higher cash backing relative to reported earnings is better).

Excludes Financials, Real Estate, and Utilities; requires positive Revenue, Gross Profit, EBIT, FCF, Total Assets, EV, and CapEx data. Ranks passing candidates equal-weight across percentile ranks of the 4 pillars, holding up to 15 equal-weight positions (`6.67%` each, residual cash swept into `SPY`). Uses tax-deferred fundamental holds (`initial_stop = 0.0`), exiting immediately on accounting failures or after 1 year (`>= 252` bars) on simultaneous revenue and operating-income contraction, and trimming winners above `2.5x` slot budget back to target weight.

## Directory Layout
- `strategies/base.py` — `BaseStrategy` & `BaseStrategyConfig` contract.
- `strategies/_common.py` — Shared causal vectorized indicators and ETF exclusion list.
- `strategies/_sec_fundamentals.py` — Keyless, rate-limited, point-in-time SEC EDGAR XBRL `companyfacts` engine (`filed <= session_date`), including Total Assets, Asset Growth, Gross Profitability, and Sloan Cash Accruals.
- `strategies/quality_value.py` — Academic 4-pillar Quality + Value strategy (`quality_value`).
- `strategies/__init__.py` — Strategy registry (`STRATEGIES`, registering `quality_value` as default).
- `time_utils.py`, `scanner.py`, `israeli_tax.py`, `telegram_report.py`, `portfolio_bot.py` — Market data/universe engine, execution loop, Israeli Section 92 tax accounting, and Telegram/PNG alerts.
- `tests/test_trading_system.py` — Core engine, Israeli tax, SEC EDGAR causality, and `quality_value` `pytest` suite.

## Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r bot/requirements.txt
```

## Running Tests & Simulations
Historical tests (`--as-of-date` and `--sim-start`/`--sim-end`) load point-in-time S&P 500 listings and point-in-time SEC EDGAR filings without any paid API keys. Open positions remain invested at `sim_end` (`close_positions_at_end=False`).

```bash
# Multi-year historical replay
python bot/portfolio_bot.py --strategy quality_value --sim-start 2016-01-04 --sim-end 2026-12-14 --dry-run

# Unit tests
pytest bot/tests/test_trading_system.py -v
```
