# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Active Strategies

Seven empirically validated Daily (`1D`) strategies each run in their own isolated `$100,000` account (`data/accounts/<account_id>/portfolio_state.json`):

- **`qld_qqq_gld_shy` (default, fixed-vol 2x)** — `QQQ SMA50/200 GC + vol20<28% (±4%)`: `QLD` (100%) / `QQQ` (100%) / `50% GLD + 50% SHY`.
- **`qld_qqq_relvol` (scale-free 2x SMA, lowest DD)** — `QQQ SMA50/200 GC + vol20/vol252 <= 1.0 (±15%)`: zero hardcoded vol %, adapts across indexes and macro regimes.
- **`tqqq_qqq_relvol` (scale-free 3x SMA)** — Same `SMA50/200` + `vol20/vol252 <= 1.0 (±15%)` with `TQQQ` (3x) in calm bull; strongest prolonged-bear defense (`2000-09` `+40.0%` in `NDX` stress test).
- **`tqqq_qqq_ema_relvol` (scale-free 3x EMA)** — `QQQ EMA50/200 GC + vol20/vol252 <= 1.0 (±20%)` with `TQQQ` (3x) / `QQQ` (1x) / `50% GLD + 50% SHY`; beats `QLD` across `2010-26`, `2014-26`, `NDX 91-26`, and `SPX 91-26`. Running `tqqq_qqq_ema_relvol` + `tqqq_qqq_relvol` together forms a zero-cross-rebalance-tax **50/50 blend**.
- **`qld_qqq_shy` (zero gold reliance)** — Same fixed-vol signal with `100% SHY` in death cross.
- **`tqqq_qqq_gld_shy` (aggressive 3x fixed-vol)** — Same fixed-vol signal with `TQQQ` (3x) in calm bull.
- **`qld_qqq_5050` (0 timing parameters)** — Permanent `50% QLD / 50% QQQ` rebalanced once per calendar year (`~1.5x` Nasdaq-100 exposure).

### Shared Causal Signal Rules (`QQQ` closes `<= session_date`)
- **`MA50 < MA200`** (Death Cross; `SMA` or `EMA` via `ma_type`) -> `defensive`
- **`MA50 >= MA200`** (Golden Cross):
  - Fixed-vol mode (`qld_qqq_gld_shy`, `qld_qqq_shy`, `tqqq_qqq_gld_shy`): compares `vol20` against `28% ± 4%` (`> 32%` step down, `< 24%` step back up).
  - Scale-free mode (`qld_qqq_relvol`, `tqqq_qqq_relvol`, `tqqq_qqq_ema_relvol`): compares `vol20 / vol252` against `1.0 ± 0.15` (or `± 0.20` for `tqqq_qqq_ema_relvol`).
- **Pure regime exits** (`catastrophe_stop_pct = 0.0`, no hard stop); Phase 1 exits free cash before Phase 2 buys the new target on the same session.
- **Env overrides**: `RL_FAST_SMA` (`50`), `RL_SLOW_SMA` (`200`), `RL_MA_TYPE` (`sma` / `ema`), `RL_VOL_WINDOW` (`20`), `RL_REL_VOL_WINDOW` (`0` / `252`), `RL_VOL_CAP` (`0.28` / `1.0`), `RL_VOL_HYST` (`0.04` / `0.15` / `0.20`).

### Verified Validation Summary (Real Yahoo Finance Data, 25% Israeli Real-FX Tax + Sec. 92, 5 bps slip, Next-Day Open)
- **Real `2007-26` after-tax (fractional comparison sweep vs `QQQ`):**
  - `QQQ` B&H: `$1,322k` (13.8% CAGR, SR 0.75, 53.4% DD).
  - `qld_qqq_gld_shy`: `$2,365k` (17.2%, SR 0.65, 51.6% DD) — **25/25** plateau beats `QQQ`, **182/200 (91%)** random 5D neighbors beat `QQQ`.
  - `qld_qqq_relvol` (scale-free 2x): `$2,224k` (16.9%, SR **0.69**, **38.1% DD**) — **25/25** `(v_short × v_long)` plateau beats `QQQ`, **179/200 (89.5%)** random 5D neighbors beat `QQQ` on **both** higher $ and lower Max DD.
  - `qld_qqq_5050` (0 timing params): `$2,654k` (17.9%, SR 0.70, **69.8% DD**) — **100%** rolling 10y win rate vs `QQQ` in `2007-26`.
- **Real `2010-02-12..2026-12-11` after-tax (fractional comparison sweep vs `QLD`):**
  - `QLD` B&H: `$6,229.8k` (SR 0.84, 63.7% DD) | `14-26`: `$1,750.3k` (63.7% DD).
  - `tqqq_qqq_ema_relvol` (`EMA50/200 + SF20`): **`$6,853.7k`** (SR 0.81, **42.6% DD**) | `14-26`: **`$1,875.3k`** (**42.6% DD**).
  - `tqqq_qqq_relvol` (`SMA50/200 + SF15`): `$5,038.7k` (SR 0.78, **45.4% DD**) | `14-26`: `$1,534.8k` (**45.4% DD**).
  - **50/50 Blend** (two separate accounts, no cross-account rebalance tax): `$5,946.2k` (SR 0.80, **42.3% DD**); single-account rebalanced: `$6,047.3k` (SR 0.80, **42.4% DD**, `14-26`: `$1,739.7k`).
- **36-Year Stress Model (`1991-2026`, pre-tax):**
  - `NDX` 2x B&H: `$38.50M` (SR 0.58, DD 98.9%) | `2000-09` `-95.1%`.
  - `tqqq_qqq_ema_relvol` (`NDX`): `$636.91M` (SR 0.76, DD 80.2%) | `2000-09` `-53.2%`.
  - `tqqq_qqq_relvol` (`NDX`): **`$959.15M`** (SR **0.81**, DD **66.7%**) | `2000-09` **`+40.0%`**.
  - **50/50 Blend** (`NDX`): **`$897.42M`** (SR **0.80**, DD **70.5%**) | `2000-09` **`-13.2%`**.
  - Cross-market `SPX` (`1991-2026`, zero retuning): `SPX` 2x `$3.94M` (SR 0.47, DD 90.9%) vs `tqqq_qqq_ema_relvol` **`$23.46M`** (SR **0.65**, DD **45.2%**), `tqqq_qqq_relvol` `$12.34M` (SR 0.60, DD 49.3%), **50/50 Blend** `$17.82M` (SR 0.63, DD 47.3%).

## Directory Layout
- `strategies/base.py` — `BaseStrategy` & `BaseStrategyConfig` contract.
- `strategies/regime_leverage.py` — `_RegimeLeverageBase` + `QldQqqGldShyStrategy`, `QldQqqRelVolStrategy`, `TqqqQqqRelVolStrategy`, `TqqqQqqEmaRelVolStrategy`, `QldQqqShyStrategy`, `TqqqQqqGldShyStrategy`, `QldQqq5050Strategy`.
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
# Run all 7 strategies in separate $100,000 Daily accounts
python bot/portfolio_bot.py --all --sim-start 2014-01-01 --sim-end 2026-12-12 --dry-run

# Single-strategy replay (e.g. tqqq_qqq_ema_relvol or tqqq_qqq_relvol)
python bot/portfolio_bot.py --strategy tqqq_qqq_ema_relvol --sim-start 2014-01-01 --sim-end 2026-12-12 --dry-run

# Full robustness & stress-test suite
python bot/research_suite.py --full-replay --strategy qld_qqq_relvol --sim-start 2014-01-01 --sim-end 2026-12-12 --out-dir data/research

# Unit tests
pytest bot/tests/test_trading_system.py -v
```