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

- Currently registered strategy (isolated `$100,000` account):
  - **`qqq_alpha`** (`Daily 1D`): **QQQ Alpha — Fundamental Compounding QQQ-Core Strategy** (`data/accounts/qqq_alpha/portfolio_state.json`) — keeps `>= 50%` compounding tax-deferred in `QQQ` (`max_positions=5`, `max_total_exposure=0.50`), rotating into durable positive-FCF/EBIT/ROIC/owner-yield growers whose durable ROIC and sustainable owner return beat `QQQ`'s causal CAGR above `SMA(252)`, ranked directly by unified `owner_return` (`%/yr`), with owner-return edge sizing, tax-deferred Fundamental Hold on 1x, and real 2x ETFs de-leveraged below `SMA(252)`.
- The local React dashboard persists imported account snapshots in browser `localStorage` (`breakout_ledger_accounts_v2`), defaulting to bundled sample data in `src/data/sampleData.ts`.

---

## 2. Complete Repository File Map

### Python Trading Bot & CI Automation
| File | Role |
|---|---|
| `bot/portfolio_bot.py` | Main CLI entrypoint & $100,000 account engine (`run_all_strategies`, `run_single_strategy_session`, `step_portfolio_session`): enforces timeframe locks, handles notional/risk sizing, RTH execution, Israeli tax accounting, and non-liquidation historical replay (`--sim-start`/`--sim-end`, `close_positions_at_end=False`). |
| `bot/strategies/__init__.py` | Strategy plugin registry (`STRATEGIES`, `get_strategy`, `get_all_strategies`, `list_strategies`), registering `qqq_alpha` (`Daily 1D`). |
| `bot/strategies/base.py` | `BaseStrategy` abstract contract (including `rank_candidates`) & `BaseStrategyConfig`. |
| `bot/strategies/_common.py` | Shared causal vectorized technical helpers (`rolling_mean`, `rolling_median`, `shifted_ret`, `true_range`, `wilder_rsi`, `spy_sma_regime_ok`, `spy_return_at`, `relative_return_vs_qqq`, `is_above_sma`, `compute_conviction_allocation_pct`, `SINGLE_STOCK_LEVERAGED_ETFS`) and `NON_EQUITY_EXCLUSIONS`. |
| `bot/strategies/_sec_fundamentals.py` | Keyless, polite rate-limited SEC EDGAR `companyfacts` XBRL engine building causal point-in-time TTM Income/FCF, Gross Margin, Cash Conversion, and 5Y average FCF Margin / FCF ROIC snapshots strictly indexed by SEC `filed` date (`filed <= session_date`). |
| `bot/strategies/qqq_alpha.py` | Daily (`1D`) **QQQ Alpha** fundamental compounding strategy (`qqq_alpha`): ex-Financials/REITs/Utilities, exact sign/durability/expansion checks (`> 0`), durable ROIC and Higgins owner return vs causal `QQQ` CAGR above `SMA(252)`, unified `owner_return` (`%/yr`) ranking, owner-return edge sizing inside `max_positions=5` / `max_total_exposure=0.50`, tax-deferred Fundamental Hold on 1x, real 2x single-stock ETFs de-leveraged below `SMA(252)`, and sleeve-half concentration trims. |
| `bot/time_utils.py` | Shared timestamp normalization, Good Friday / holiday schedule checks, and OHLCV cleaning (`prepare_ohlcv_df`). |
| `bot/scanner.py` | Market data & universe layer: live Finviz + official NASDAQ/NYSE validation, keyless point-in-time historical US & S&P 500 universes, and batch `yfinance` downloading/caching. |
| `bot/israeli_tax.py` | Israeli capital gains tax engine (`IsraeliTaxLedger`, `compute_mozes_real_ils_gain_loss`, `FxRateProvider`): 25% statutory rate, Bank of Israel USD/ILS FX rates, *Mozes* FX neutralization, Section 92 netting, and carryforward. |
| `bot/telegram_report.py` | Telegram message formatter (`format_report_text`), `matplotlib` equity/drawdown PNG generator (`SPY` & `QQQ` benchmarks), and alert senders. |
| `bot/tests/test_trading_system.py` | Core `pytest` suite covering Israeli tax, real-market execution, historical universes, SEC EDGAR point-in-time causality, and `qqq_alpha` lifecycle/exits/2x ETF tests. |
| `.github/workflows/run_strategies.yml` | Scheduled daily CI workflow (`30 23 * * *` `Asia/Jerusalem`). |

### Local Analytics Dashboard (React + TypeScript + Vite)
| File | Role |
|---|---|
| `src/types/portfolio.ts` | TypeScript interfaces mirroring `schema_version: "1.0"` account JSONs. |
| `src/data/sampleData.ts` | Built-in `SAMPLE_QUALITY_FCF_STATE` (`quality_fcf` 1D), `SAMPLE_FUNDSMITH_STATE` (`fundsmith` 1D), and `SAMPLE_ACCOUNTS`. |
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
