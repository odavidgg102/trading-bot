# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Active Strategy

- **`trend_momentum` (Daily `1D`, sole strategy — `universe_scope = "sp500"`)** — Minimal-parameter, strictly causal **Smooth Large-Cap 12-1 Trend Momentum** (Jegadeesh & Titman 1993; Da, Gurun & Warachka 2014 "Frog in the Pan"; Blitz, Huij & Martens 2011; Faber 2007). Designed for real out-of-sample robustness, low turnover, and tax-deferred compounding under Israeli 25% real-FX capital gains taxation.
  - **Core parameters (round textbook values)**:
    1. `TM_MOM_LOOKBACK` (`252`) — 12-month momentum lookback.
    2. `TM_SKIP_BARS` (`21`) — 1-month skip to avoid short-term reversal.
    3. `TM_VOL_WINDOW` (`126`) — 6-month annualized realized log-return volatility normalizer (`TM_VOL_FLOOR=0.15`, volatility ceiling `TM_MAX_VOL_ANN=0.60`).
    4. `TM_SMA_WINDOW` (`200`) — Structural uptrend gate (`close > SMA200`) & monthly `SPY > SMA200` regime filter.
    5. `TM_MAX_POSITIONS` (`10`) — Equal-weight `10%` target slots (`12%` initial cap; winners are never trimmed while trending).
    6. `TM_RANK_HOLD_MULT` (`5.0`) — Top-decile S&P 500 hold buffer (keep existing positions while ranked in the top `5 × 10 = 50` and `> SMA200`).
  - **Ranking & toggles**: Default `TM_RANK_MODE=fip` ranks by `(mom_12_1 / max(vol_126, 0.15)) * pct_positive_days_12_1` (ablation toggles: `vol_adj`, `raw`). Guardrails: S&P 500 point-in-time universe, `MIN_PRICE=10`, `MIN_DOLLAR_VOL=20M`, reverse-split zombie filter (`TM_MIN_CUM_SPLIT_FACTOR=0.05`), sector cap (`TM_MAX_PER_SECTOR=4`), hard catastrophe stop (`TM_CATASTROPHE_STOP_PCT=0.25`), **no cash-sweep ETF** (`cash_sweep_ticker = None`), and regime toggles `TM_REGIME_MODE=spy_sma200|off`, `TM_RISK_OFF_ACTION=hold|exit`.

## Directory Layout
- `strategies/base.py` — `BaseStrategy` & `BaseStrategyConfig` contract.
- `strategies/trend_momentum.py` — `TrendMomentumStrategy` (`trend_momentum`, Daily `1D`).
- `strategies/_common.py` — Shared causal vectorized indicators, split-alignment helpers, and ETF exclusion list.
- `strategies/_sec_fundamentals.py` — Keyless, rate-limited, point-in-time SEC EDGAR XBRL utility module (retained for research utilities).
- `strategies/__init__.py` — Strategy registry (`STRATEGIES`, `DEFAULT_STRATEGY = "trend_momentum"`).
- `research_suite.py` — Offline JSON audit & full-replay robustness suite (random-entry placebo, 27-point + ablation plateau grid, 1x–8x slippage stress, alternative universes, QQQ/SPY after-tax comparison).
- `time_utils.py`, `scanner.py`, `israeli_tax.py`, `telegram_report.py`, `portfolio_bot.py` — Market data/universe engine, execution loop, Israeli Section 92 tax accounting, and Telegram/PNG alerts.
- `tests/test_trading_system.py` — Core engine, Israeli tax, SEC EDGAR causality, registry, and `trend_momentum` `pytest` suite.

## Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r bot/requirements.txt
```

## Running Tests & Simulations
Full historical OHLCV replay and stress testing run via GitHub Actions workflows (`.github/workflows/run_strategies.yml` and `.github/workflows/research_suite.yml`) or locally in the venv below. Open positions remain invested at `sim_end` (`close_positions_at_end=False`).

```bash
# Multi-year historical replay
python bot/portfolio_bot.py --strategy trend_momentum --sim-start 2014-01-01 --sim-end 2026-12-12 --dry-run

# Full robustness & stress-test suite (placebo, 27-point plateau grid, 1x-8x slippage, universes)
python bot/research_suite.py --full-replay --strategy trend_momentum --sim-start 2014-01-01 --sim-end 2026-12-12 --luck-runs 20 --out-dir data/research

# Unit tests
pytest bot/tests/test_trading_system.py -v
```