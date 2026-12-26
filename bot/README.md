# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Active Strategies

Five empirically validated Daily (`1D`) strategies each run in their own isolated `$100,000` account (`data/accounts/<account_id>/portfolio_state.json`):

- **`qld_qqq_gld_shy` (default, fixed-vol 2x)** — `QQQ 50/200 GC + vol20<28% (±4%)`: `QLD` (100%) / `QQQ` (100%) / `50% GLD + 50% SHY`.
- **`qld_qqq_relvol` (scale-free 2x, lowest DD)** — `QQQ 50/200 GC + vol20/vol252 <= 1.0 (±15%)`: zero hardcoded vol %, adapts across indexes and macro regimes.
- **`qld_qqq_shy` (zero gold reliance)** — Same fixed-vol signal with `100% SHY` in death cross.
- **`tqqq_qqq_gld_shy` (aggressive 3x)** — Same fixed-vol signal with `TQQQ` (3x) in calm bull.
- **`qld_qqq_5050` (0 timing parameters)** — Permanent `50% QLD / 50% QQQ` rebalanced once per calendar year (`~1.5x` Nasdaq-100 exposure).

### Shared Causal Signal Rules (`QQQ` closes `<= session_date`)
- **`SMA50 < SMA200`** (Death Cross) -> `defensive`
- **`SMA50 >= SMA200`** (Golden Cross):
  - Fixed-vol mode (`qld_qqq_gld_shy`, `qld_qqq_shy`, `tqqq_qqq_gld_shy`): compares `vol20` against `28% ± 4%` (`> 32%` step down, `< 24%` step back up).
  - Scale-free mode (`qld_qqq_relvol`): compares `vol20 / vol252` against `1.0 ± 0.15` (`> 1.15` step down, `< 0.85` step back up).
- **Pure regime exits** (`catastrophe_stop_pct = 0.0`, no hard stop); Phase 1 exits free cash before Phase 2 buys the new target on the same session.
- **Env overrides**: `RL_FAST_SMA` (`50`), `RL_SLOW_SMA` (`200`), `RL_VOL_WINDOW` (`20`), `RL_REL_VOL_WINDOW` (`0` / `252`), `RL_VOL_CAP` (`0.28` / `1.0`), `RL_VOL_HYST` (`0.04` / `0.15`).

### Verified Validation Summary (Real Yahoo Finance Data, 25% Israeli Real-FX Tax + Sec. 92, 5 bps slip, Next-Day Open)
- **Real `2007-26` after-tax (fractional comparison sweep)**:
  - `QQQ` B&H: `$1,322k` (13.8% CAGR, SR 0.75, 53.4% DD).
  - `qld_qqq_gld_shy`: `$2,365k` (17.2%, SR 0.65, 51.6% DD) — **25/25** plateau beats `QQQ`, **182/200 (91%)** random 5D neighbors beat `QQQ`.
  - `qld_qqq_relvol` (scale-free): `$2,224k` (16.9%, SR **0.69**, **38.1% DD**) — **25/25** `(v_short × v_long)` plateau beats `QQQ`, **179/200 (89.5%)** random 5D neighbors beat `QQQ` on **both** higher $ and lower Max DD; `+5d` delay `$2,304k`, `8x` slippage `$1,432k`.
  - `qld_qqq_5050` (0 timing params): `$2,654k` (17.9%, SR 0.70, **69.8% DD**) — **100%** rolling 10y win rate vs `QQQ` in `2007-26`, severe crash drawdowns (`-82.5%` in `2000-09` synthetic stress test).
- **36-Year Stress Model (`1991-2026`, pre-tax)**:
  - `NDX` 1x B&H: `$13.1M` (SR 0.64, DD 82.9%) | `2000-09` `-50.9%`.
  - Fixed `28% ± 4%` (2x): `$116.1M` (SR 0.75, DD 48.1%) | `2000-09` `+58.6%`.
  - Scale-free `v20/v252 ± 15%` (2x): `$154.9M` (SR **0.82**, DD **47.1%**) | `2000-09` **`+62.5%`**.
  - Cross-market `SPX` (zero retuning, 2x): `$4.50M` (SR **0.61**, DD **34.9%**) vs `SPX` `$2.14M` (SR 0.56, DD 56.8%).

## Directory Layout
- `strategies/base.py` — `BaseStrategy` & `BaseStrategyConfig` contract.
- `strategies/regime_leverage.py` — `_RegimeLeverageBase` + `QldQqqGldShyStrategy`, `QldQqqRelVolStrategy`, `QldQqqShyStrategy`, `TqqqQqqGldShyStrategy`, `QldQqq5050Strategy`.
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
# Run all 5 strategies in separate $100,000 Daily accounts
python bot/portfolio_bot.py --all --sim-start 2014-01-01 --sim-end 2026-12-12 --dry-run

# Single-strategy replay (e.g. qld_qqq_relvol or qld_qqq_5050)
python bot/portfolio_bot.py --strategy qld_qqq_relvol --sim-start 2014-01-01 --sim-end 2026-12-12 --dry-run

# Full robustness & stress-test suite
python bot/research_suite.py --full-replay --strategy qld_qqq_relvol --sim-start 2014-01-01 --sim-end 2026-12-12 --out-dir data/research

# Unit tests
pytest bot/tests/test_trading_system.py -v
```