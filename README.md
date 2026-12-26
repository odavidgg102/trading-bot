# Breakout Ledger — Complete System & AI Agent Reference

> **Purpose of this document**: Complete architectural, operational, and code-level reference reflecting the exact implementation currently in the repo.

---
  
## 1. High-Level Architecture & Strict Decoupling

This project contains **two completely decoupled components** that communicate **only via JSON state files** (`data/accounts/<strategy>/portfolio_state.json` / `test_*.json`). Neither shares runtime dependencies with the other:

```
┌────────────────────────────────────────────────────────────────┐
│ 1. TRADING BOT (Python 3.11 + GitHub Actions)                  │
│    • bot/                 (engine, scanner, SEC, tax, alerts)  │
│    • .github/workflows/   (run_strategies.yml)                 │
│    • data/accounts/       (isolated $100k per-strategy JSONs)  │
└───────────────────────────┬────────────────────────────────────┘
                            │ Exports JSON snapshot (schema v1.0)
                            ▼
┌────────────────────────────────────────────────────────────────┐
│ 2. LOCAL DASHBOARD (React 19 + TypeScript + Vite)              │
│    • src/                 (UI, equity charts, tax ledgers)     │
│    • index.html, package.json, vite.config.ts                  │
│    • Runs 100% locally in your browser; imports any JSONs      │
└────────────────────────────────────────────────────────────────┘
```

- Currently registered strategies: **`reversal_breakout` (Daily `1D`, default)** — Strictly causal **Downtrend → No-New-Lows Squeeze Base → Breakout** (`>=40` death-cross bars & `>=20%` peak-to-trough decline, trough age `>=30b`, `BBW20 <= 126d median` & `ATR14 < ATR252`, fresh close above 20-day base high and `SMA200` with positive 6M recovery drift `ret_126 > 0`), ranked by **`ret_126 × near_52w`**, concentrated top-10 sizing (`2%` risk / `10%` slot cap, same `20%` total risk heat), `+3.0R` breakeven lock + `4.0× ATR14` causal ZigZag trailing stop + `90`-bar dead-money time stop, optional `SPY > SMA200` filter (off by default), optional `RB_ENTRY_MODE=retest` (`RB_RETEST_WINDOW=15`) A/B toggle (default `breakout`), and `QQQ` cash sweep.
- The local React dashboard persists imported account snapshots in browser `localStorage` (`breakout_ledger_accounts_v2`) and starts empty until JSON account files are imported.

---

## 2. Complete Repository File Map

### Python Trading Bot & CI Automation
| File | Role |
|---|---|
| `bot/portfolio_bot.py` | Main CLI entrypoint & $100,000 account engine (`run_all_strategies`, `run_single_strategy_session`, `step_portfolio_session`): enforces timeframe locks, handles notional/risk sizing, RTH execution, Israeli tax accounting, and non-liquidation historical replay (`--sim-start`/`--sim-end`, `close_positions_at_end=False`). |
| `bot/strategies/__init__.py` | Strategy plugin registry (`reversal_breakout` registered as default). |
| `bot/strategies/base.py` | `BaseStrategy` abstract contract (including `rank_candidates`) & `BaseStrategyConfig`. |
| `bot/strategies/reversal_breakout.py` | Daily `1D` causal Downtrend → No-New-Lows Squeeze Base → Breakout (`BBW20 <= med126` & `ATR14 < ATR252`, `ret_126 > 0`, ranked by `ret_126 × near_52w`, `2%` risk / `10%` cap across `10` slots, `+3.0R` breakeven lock + `4.0× ATR14` ZigZag + `90b` dead-money stop, `QQQ` sweep). |
| `bot/strategies/_common.py` | Shared causal vectorized technical helpers (`rolling_mean`, `rolling_median`, `shifted_ret`, `true_range`, `wilder_rsi`, `spy_sma_regime_ok`, `spy_return_at`, `relative_return_vs_qqq`, `is_above_sma`, `compute_conviction_allocation_pct`, `SINGLE_STOCK_LEVERAGED_ETFS`) and `NON_EQUITY_EXCLUSIONS`. |
| `bot/strategies/_sec_fundamentals.py` | Keyless, polite rate-limited SEC EDGAR `companyfacts` XBRL engine building causal point-in-time TTM Income/FCF, Gross Profitability, Asset Growth, Operating Cash Accruals, Piotroski F-Score (9 signals), and 5Y FCF snapshots strictly indexed by SEC `filed` date (`filed <= session_date`). |
| `bot/time_utils.py` | Shared timestamp normalization, Good Friday / holiday schedule checks, and OHLCV cleaning (`prepare_ohlcv_df`). |
| `bot/scanner.py` | Market data & universe layer: live Finviz + official NASDAQ/NYSE validation, keyless point-in-time historical US & S&P 500 universes, and batch `yfinance` downloading/caching. |
| `bot/israeli_tax.py` | Israeli capital gains tax engine (`IsraeliTaxLedger`, `compute_mozes_real_ils_gain_loss`, `FxRateProvider`): 25% statutory rate, Bank of Israel USD/ILS FX rates, *Mozes* FX neutralization, Section 92 netting, and carryforward. |
| `bot/telegram_report.py` | Telegram message formatter (`format_report_text`), `matplotlib` equity/drawdown PNG generator (`SPY` & `QQQ` benchmarks), and alert senders. |
| `bot/tests/test_trading_system.py` | Core `pytest` suite covering Israeli tax, real-market execution, historical universes, SEC EDGAR point-in-time causality & Piotroski F-Score, and strategy registry checks. |
| `.github/workflows/run_strategies.yml` | Scheduled daily CI workflow (`30 23 * * *` `Asia/Jerusalem`). |

### Local Analytics Dashboard (React + TypeScript + Vite)
| File | Role |
|---|---|
| `src/types/portfolio.ts` | TypeScript interfaces mirroring `schema_version: "1.0"` account JSONs. |
| `src/App.tsx`, `src/components/*` | Multi-account workspace, SVG equity/drawdown charts, positions/trades ledger, Israeli tax audit, and Telegram/CLI preview. |

---

## 3. How to Run Bot, Tests, and Dashboard

```bash
# Python setup & tests
python3 -m venv .venv
source .venv/bin/activate
pip install -r bot/requirements.txt
pytest bot/tests/test_trading_system.py -v

# Run both strategies concurrently over a multi-year historical window
python bot/portfolio_bot.py --all --sim-start 2020-01-01 --sim-end 2026-12-14 --dry-run

# Local React dashboard
npm install
npm run dev      # http://localhost:3000
npm run lint     # tsc --noEmit
npm run build    # dist/
```