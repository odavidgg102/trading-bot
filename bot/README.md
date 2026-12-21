# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Active Strategy: `dislocation_value` (Daily 1D)

Five-step, strictly causal fundamental dislocation strategy across the broad point-in-time US stock universe (`universe_scope = "all"`), indexed strictly by SEC EDGAR XBRL `filed` dates (`filed <= session_date`):

1. **Universe**: Broad US equities (excludes ETFs/ETNs, Financials, Real Estate/REITs, Utilities). Requires `>= 252` daily bars, `$5+` price, `$3M+` 20d avg dollar volume, positive EV, and `$500M+` market cap.
2. **Fundamental Screening**: Piotroski F-Score `>= 7`, Gross Profitability (`GP / Operating Assets`) in the cross-sectional top 30% (`>= 70th pct`), positive Free Cash Flow (`TTM FCF > 0`), ROIC above sector median, and no serious deterioration in revenue, operating margins, or operating income.
3. **Valuation**: Causal `EV / EBIT` vs the stock's own 5-year historical filing median, `FCF yield` (`TTM FCF / EV`), and peer-relative `EV / EBIT` and `FCF yield` vs sector medians.
4. **Opportunity Detection**: Significant decline (`>= 15%` off 52-week high), verified healthy fundamentals, no permanent impairment flags (positive equity/OCF/EBIT/FCF, no distress dilution or excessive net debt/EBIT), and preference for broad-market or sector-wide selloffs via SPY/sector-ETF drawdowns.
5. **Buy & Lifecycle**: Ranks eligible opportunities equal-weight (1/3 each) across Quality, Valuation, and Dislocation percentiles; holds up to 15 equal-weight positions (`6.67%` each, idle cash swept into `SPY` or `CASH_SWEEP_TICKER`). Exits on fundamental/impairment breakdown (new filing), Piotroski `< 5`, or valuation normalization (`EV / EBIT >= own historical median`) after `>= 252` bars.

## Directory Layout
- `strategies/base.py` — `BaseStrategy` & `BaseStrategyConfig` contract.
- `strategies/_common.py` — Shared causal vectorized indicators, split-alignment helpers, and ETF exclusion list.
- `strategies/_sec_fundamentals.py` — Keyless, rate-limited, point-in-time SEC EDGAR XBRL `companyfacts` engine (`filed <= session_date`) with causal Piotroski F-Score (9 signals).
- `strategies/dislocation_value.py` — Five-step quality, valuation, and dislocation strategy (`dislocation_value`).
- `strategies/__init__.py` — Strategy registry (`STRATEGIES`, registering `dislocation_value` as default).
- `time_utils.py`, `scanner.py`, `israeli_tax.py`, `telegram_report.py`, `portfolio_bot.py` — Market data/universe engine, execution loop, Israeli Section 92 tax accounting, and Telegram/PNG alerts.
- `tests/test_trading_system.py` — Core engine, Israeli tax, SEC EDGAR Piotroski causality, and `dislocation_value` `pytest` suite.

## Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r bot/requirements.txt
```

## Running Tests & Simulations
Historical tests (`--as-of-date` and `--sim-start`/`--sim-end`) load point-in-time US equities and point-in-time SEC EDGAR filings without any paid API keys. Open positions remain invested at `sim_end` (`close_positions_at_end=False`).

```bash
# Multi-year historical replay
python bot/portfolio_bot.py --strategy dislocation_value --sim-start 2014-01-02 --sim-end 2026-12-11 --dry-run

# Unit tests
pytest bot/tests/test_trading_system.py -v
```
