# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Active Strategies

Three empirically validated Daily (`1D`) strategies share a single causal 3-state regime engine on `QQQ`, each running in its own isolated `$100,000` account (`data/accounts/<account_id>/portfolio_state.json`):

- **`qld_qqq_gld_shy` (default, balanced 2x flagship)** — Calm bull: `QLD` (100%) | High-vol bull: `QQQ` (100%) | Death cross: `50% GLD / 50% SHY`.
- **`qld_qqq_shy` (zero gold reliance)** — Calm bull: `QLD` (100%) | High-vol bull: `QQQ` (100%) | Death cross: `SHY` (100%).
- **`tqqq_qqq_gld_shy` (aggressive 3x variant)** — Calm bull: `TQQQ` (100%) | High-vol bull: `QQQ` (100%) | Death cross: `50% GLD / 50% SHY`.

### Shared Causal Signal Rules (`QQQ` closes `<= session_date`)
- **`SMA50 < SMA200`** (Death Cross) -> `defensive`
- **`SMA50 >= SMA200`** (Golden Cross):
  - `vol20` = sample std (`ddof=1`) of last 20 daily log returns × `sqrt(252)`
  - From `calm_bull`: step down to `high_vol_bull` if `vol20 > vol_cap + vol_hyst` (`> 32%`)
  - From `high_vol_bull`: step up to `calm_bull` if `vol20 < vol_cap - vol_hyst` (`< 24%`)
  - From `None` / `defensive`: enter `calm_bull` if `vol20 <= vol_cap` (`<= 28%`) else `high_vol_bull`
- **Pure regime exits** (`catastrophe_stop_pct = 0.0`, no hard stop); Phase 1 exits free cash before Phase 2 buys the new target on the same session.
- **Env overrides**: `RL_FAST_SMA` (`50`), `RL_SLOW_SMA` (`200`), `RL_VOL_WINDOW` (`20`), `RL_VOL_CAP` (`0.28`), `RL_VOL_HYST` (`0.04`).

### Verified Validation Summary (Real Yahoo Finance Data, 25% Israeli Real-FX Tax + Sec. 92, 5 bps slip, Next-Day Open)
- **Dividend-adjusted ETF replays**:
  - `QQQ` B&H: `2014-26` `$635k` (15.4% CAGR, 35.1% DD) | `2010-26` `$1,197k` (16.0%, 35.1% DD) | `2007-26` `$1,327k` (13.9%, 53.4% DD).
  - `qld_qqq_gld_shy`: `2014-26` `$900k` (18.5%, 49.2% DD; raw `$823k`) | `2010-26` `$1,617k` (18.1%, 50.4% DD) | `2007-26` `$2,139k` (16.6%, 53.4% DD). Beats `QQQ` in **5/5** real sub-periods (`2007-09`, `2010-13`, `2014-19`, `2020-22`, `2023-26`).
  - `qld_qqq_shy`: `2014-26` `$864k` (18.2%, 49.2% DD) | `2007-26` `$2,071k` (16.4%, 51.0% DD).
  - `tqqq_qqq_gld_shy`: `2014-26` `$1,600k` (23.9%, 64.2% DD; raw `$1,341k`) | `2010-26` `$3,120k` (22.8%, 65.3% DD).
- **36-Year Stress Model (`1991-2026`, pre-tax)** & plateau robustness:
  - `NDX` B&H: `$13.2M` (14.5%, SR 0.64, DD 82.9%) | `2000-09` `$50k` (-6.6%, DD 81.6%).
  - `qld_qqq_gld_shy` (`NDX2/NDX1`): `$185.0M` (23.3%, SR 0.79, DD 43.7%) | `2000-09` `$201k` (+7.2%, DD 43.7%).
  - `tqqq_qqq_gld_shy` (`NDX3/NDX1`): `$801.2M` (28.4%, SR 0.76, DD 64.1%) | `2000-09` `$195k` (+6.9%, DD 64.1%).
  - **25/25 (100%)** plateau cells (`SMA 150..250 × vol 20..36%`) beat `NDX` on ending $, Sharpe, and lower Max DD in both `1991-2026` and `2000-2009`.
  - Caveat: higher realized drawdowns than unlevered `QQQ` (`49-65%` live / `44-64%` stress), especially for `tqqq_qqq_gld_shy`.

## Directory Layout
- `strategies/base.py` — `BaseStrategy` & `BaseStrategyConfig` contract.
- `strategies/regime_leverage.py` — Shared `_RegimeLeverageBase` + `QldQqqGldShyStrategy`, `QldQqqShyStrategy`, `TqqqQqqGldShyStrategy`.
- `strategies/_common.py` — Shared causal vectorized indicators, split-alignment helpers, and ETF exclusion list.
- `strategies/_sec_fundamentals.py` — Keyless, rate-limited, point-in-time SEC EDGAR XBRL utility module (retained for research utilities).
- `strategies/__init__.py` — Strategy registry (`STRATEGIES`, `DEFAULT_STRATEGY = "qld_qqq_gld_shy"`).
- `research_suite.py` — Offline JSON audit & full-replay robustness suite (custom-universe fast path, 25-point plateau grid + ablations, 1x–8x slippage stress, QQQ/SPY after-tax comparison).
- `time_utils.py`, `scanner.py`, `israeli_tax.py`, `telegram_report.py`, `portfolio_bot.py` — Market data/universe engine, execution loop, Israeli Section 92 tax accounting, and Telegram/PNG alerts.
- `tests/test_trading_system.py` — Core engine, Israeli tax, SEC EDGAR causality, registry, and `regime_leverage` `pytest` suite.

## Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r bot/requirements.txt
```

## Running Tests & Simulations
Full historical OHLCV replay and stress testing run via GitHub Actions workflows (`.github/workflows/run_strategies.yml` and `.github/workflows/research_suite.yml`) or locally in the venv below. Open positions remain invested at `sim_end` (`close_positions_at_end=False`).

```bash
# Run all 3 strategies in separate $100,000 Daily accounts
python bot/portfolio_bot.py --all --sim-start 2014-01-01 --sim-end 2026-12-12 --dry-run

# Single-strategy replay (default: qld_qqq_gld_shy)
python bot/portfolio_bot.py --strategy qld_qqq_gld_shy --sim-start 2014-01-01 --sim-end 2026-12-12 --dry-run

# Full robustness & stress-test suite (25-point plateau grid + ablations, 1x-8x slippage)
python bot/research_suite.py --full-replay --strategy qld_qqq_gld_shy --sim-start 2014-01-01 --sim-end 2026-12-12 --out-dir data/research

# Unit tests
pytest bot/tests/test_trading_system.py -v
```