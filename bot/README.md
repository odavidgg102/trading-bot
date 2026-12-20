# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Core Design: `qqq_alpha` (Fundamental Compounding QQQ-Core Strategy)

Every rule in `qqq_alpha` derives from a corporate-finance identity, an accounting sign check (`> 0`), the default holding (`QQQ`), or an explicit portfolio constraint — zero tuned magic thresholds, zero hand-picked pillar weights, and zero arbitrary clamps:

- **QQQ Majority Core:** 100% of portfolio capital defaults to `QQQ` (`cash_sweep_ticker = "QQQ"`, `min_cash_sweep_usd = 0.0`). Max `5` active positions, capped at `50%` total exposure (`max_total_exposure = 0.50`), so `QQQ` always stays the majority tax-deferred core (`>= 50%`). Each active slot has an equal budget of `max_total_exposure / max_positions` (`10%`).
- **Accounting, Durability & Expansion Sign Checks (`> 0`):** Excludes Financials, Real Estate, and Utilities (`sec_sector_flag in (1, 2, 3)`) and filings missing CapEx (`has_capex_data == 0`). Requires `TTM Revenue > 0`, `TTM Operating Income > 0`, `TTM FCF > 0`, `ROIC > 0`, and `Owner Return = (TTM FCF / EV) - share_dilution_yoy + sustainable_growth > 0` (exact split-adjusted shares; SBC dilution is penalized inside total per-share return rather than falsely blocking high-growth compounders). When historical filings are present, also requires `prev_ttm_fcf > 0`, `avg_5y_fcf_roic > 0`, `consec_pos_fcf_years > 0`, `rev_growth > 0`, and `op_income_growth > 0`.
- **Corporate-Finance Hurdle vs Causal `QQQ` CAGR (No Price-Spike Chasing):** Uses `durable_roic = min(roic, avg_5y_fcf_roic)` (both computed on operating invested capital `debt + equity - cash`), `sustainable_growth = min(median(rev_growth, op_income_growth, fcf_growth), durable_roic)` (Higgins/Damodaran identity), and `owner_return = shareholder_yield + sustainable_growth` (Gordon/Buffett identity). Enters only above `SMA(252)` when both `durable_roic > qqq_cagr` and `owner_return > qqq_cagr`.
- **Unified Total-Return Ranking:** Ranks qualifying candidates directly by `owner_return` (`%/yr`), avoiding ordinal distortion that inflated small buyback-yield differences into equaling large growth advantages (ties break by `durable_roic`, `shareholder_yield`, then `ticker`).
- **Adaptive Sizing (Owner-Return Edge):** `alloc_pct = slot_budget * (owner_return - qqq_cagr) / owner_return` (or full `slot_budget` when `qqq_cagr <= 0`) — zero volatility penalty on fast compounders.
- **Tax-Deferred Fundamental Hold (1x) + `SMA(252)` De-Leverage (2x):** Uses verified US-listed 2x daily long single-stock ETFs (`SINGLE_STOCK_LEVERAGED_ETFS`) strictly when real liquid bars exist and the underlying holds above `SMA(252)`. Exits immediately on non-positive FCF/EBIT/ROIC/owner return or simultaneous revenue & operating-income contraction. 1x stocks remain tax-deferred Fundamental Holds (no premature price-noise turnover tax drag); 2x ETFs de-leverage below `SMA(252)`. Trims only if one stock exceeds half of the active sleeve (`weight > max_total_exposure / 2.0`) back to `slot_budget`.

## Directory Layout
- `strategies/base.py` — `BaseStrategy` & `BaseStrategyConfig` contract.
- `strategies/_common.py` — Shared causal vectorized indicators (`rolling_mean`, `rolling_median`, `wilder_rsi`, `spy_return_at`, `relative_return_vs_qqq`, `is_above_sma`, `annualized_volatility`, `SINGLE_STOCK_LEVERAGED_ETFS`) and ETF exclusion list.
- `strategies/_sec_fundamentals.py` — Keyless, rate-limited, point-in-time SEC EDGAR XBRL `companyfacts` engine (`filed <= session_date`).
- `strategies/qqq_alpha.py` — Principled, parameter-light flagship strategy (`qqq_alpha`).
- `strategies/__init__.py` — Strategy registry (`STRATEGIES`, registering `qqq_alpha` as the sole default strategy).
- `time_utils.py`, `scanner.py`, `israeli_tax.py`, `telegram_report.py`, `portfolio_bot.py` — Market data/universe engine, execution loop, Israeli Section 92 tax accounting, and Telegram/PNG alerts.
- `tests/test_trading_system.py` — Core engine, SEC EDGAR causality, and `qqq_alpha` `pytest` suite.

## Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r bot/requirements.txt
```

## Running Tests & Simulations
Historical tests (`--as-of-date` and `--sim-start`/`--sim-end`) load point-in-time US equity & S&P 500 listings and point-in-time SEC EDGAR filings without any paid API keys. Open positions remain invested at `sim_end` (`close_positions_at_end=False`).

```bash
# Multi-year historical replay
python bot/portfolio_bot.py --strategy qqq_alpha --sim-start 2014-01-02 --sim-end 2026-12-14 --dry-run

# Unit tests
pytest bot/tests/test_trading_system.py -v
```
