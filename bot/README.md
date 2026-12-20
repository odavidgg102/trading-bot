# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Active Strategy: `profitability` (Daily 1D)

Parsimonious, peer-reviewed, zero-magic-threshold fundamental stock-picking strategy on the point-in-time S&P 500 (`universe_scope = "sp500"`), indexed strictly by SEC EDGAR XBRL `filed` dates (`filed <= session_date`):

1. **Gross Profitability** (*Novy-Marx, 2013; Novy-Marx & Medhat, 2025 NBER*): `TTM Gross Profit / Operating Assets` (sector-median adjusted).
2. **Cash Operating Profitability** (*Ball, Gerakos, Linnainmaa & Nikolaev, 2016 JFE*): `TTM Operating Cash Flow / Operating Assets` (sector-median adjusted).
3. **Classic `12-1` Month Momentum** (*Jegadeesh & Titman, 1993; Asness et al., 2013*): `Close[t-21] / Close[t-252] - 1`.

Uses **Operating Assets** (`Total Assets - Cash & ST Investments`, 10% floor guard) so cash-rich balance sheets aren't penalized, and subtracts each sector's median (Novy-Marx 2013, Sec. 3.3) to remove pre-ASC-842 retail lease distortion. Excludes Financials, Real Estate, and Utilities; requires positive Revenue, Gross Profit, OCF, and Total Assets, plus positive `12-1` momentum on new entries (`mom_12_1 > 0` when available). Ranks passing candidates equal-weight (1/3 each) across percentile ranks, holding up to 15 equal-weight positions (`6.67%` each, max 3 per sector, residual cash swept into `SPY`). Exits immediately on a sign-gate failure or excluded sector, after 1 year (`>= 252` bars) on simultaneous revenue and operating-income contraction, or on each **quarterly** review (`63` bars, aligned with SEC 10-Q filings) if profitability drops below the S&P 500 median (`prof_pct < 50.0`), if held `>= 1` year with negative 12m return lagging `SPY` by more than its exact 25% exit-tax hurdle, or if held `>= 2` years lagging `SPY` by more than that same tax hurdle.

## Directory Layout
- `strategies/base.py` — `BaseStrategy` & `BaseStrategyConfig` contract.
- `strategies/_common.py` — Shared causal vectorized indicators and ETF exclusion list.
- `strategies/_sec_fundamentals.py` — Keyless, rate-limited, point-in-time SEC EDGAR XBRL `companyfacts` engine (`filed <= session_date`).
- `strategies/profitability.py` — Pure asset profitability strategy (`profitability`).
- `strategies/__init__.py` — Strategy registry (`STRATEGIES`, registering `profitability` as default).
- `time_utils.py`, `scanner.py`, `israeli_tax.py`, `telegram_report.py`, `portfolio_bot.py` — Market data/universe engine, execution loop, Israeli Section 92 tax accounting, and Telegram/PNG alerts.
- `tests/test_trading_system.py` — Core engine, Israeli tax, SEC EDGAR causality, and `profitability` `pytest` suite.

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
python bot/portfolio_bot.py --strategy profitability --sim-start 2014-01-02 --sim-end 2026-12-11 --dry-run

# Unit tests
pytest bot/tests/test_trading_system.py -v
```
