# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Active Strategies

Six Daily-scheduled strategies run in separate isolated `$100,000` accounts (`data/accounts/<account_id>/portfolio_state.json`) — `ultimate_relvol`, its four standalone sleeves, and the intraday `qqq_orb_15m` day-trading strategy:

- **`ultimate_relvol` (default)** — Unified 4×`25%` account combining all four sleeves below (zero `TLT` drag, zero `IWM`/`EEM` chop, zero drift-rebalance tax). In calm bull markets it holds `50% TQQQ + 25% UPRO + 25% UGL`; active-sleeve scaling activates `GLD` automatically around 2005.
- **`tqqq_qqq_stay_relvol`** — `QQQ` `SMA50/200` stay-in-equity (`TQQQ` 3x calm / `QQQ` 1x elevated & death cross).
- **`tqqq_qqq_ema_relvol`** — `QQQ` `EMA50/200` bear-hedged (`TQQQ` 3x calm / `QQQ` 1x elevated / `50% GLD + 50% SHY` death cross).
- **`upro_spy_ema_relvol`** — `SPY` `EMA50/200` (`UPRO` 3x calm / `SPY` 1x elevated / `SHY` death cross).
- **`ugl_gld_ema_relvol`** — `GLD` `EMA50/200` (`UGL` 2x calm / `GLD` 1x elevated / `SHY` death cross).
- **`qqq_orb_15m`** — Intraday day-trading Opening Range Breakout: measures `QQQ` first 15 minutes (`[09:30, 09:45)` ET) full-wick High/Low; waits for the first `5m` bar **close** strictly above OR high (`TQQQ`, 3x long) or strictly below OR low (`SQQQ`, 3x inverse); holds until the US regular session close and exits flat overnight (max 1 trade/day). *Data sources (zero signup by default!): (1) local CSVs/Parquet via `ORB_DATA_DIR`, (2) optional Alpaca API (`ALPACA_API_KEY` + `ALPACA_SECRET_KEY`), (3) **public Hugging Face `syncster-data/historical-market-data`** (`1m` raw unadjusted Parquet for `QQQ`/`TQQQ`/`SQQQ`, **2016-01-04 .. 2026-10-24**, cached locally, resampled to `5m`/`15m`/`1m`, with automatic `yfinance` splice for newer days), (4) `yfinance` for live nightly runs and recent `<= 59d` windows. Not included in `research_suite.yml` (daily-engine only).*

*Consolidated / pruned strategies*: `tqqq_qqq_split_hedged_relvol` (`$5.95M` AT `1999–2026`, `74.7%` MDD, `0.58` SR) and `xasset_3x_split_relvol` (`$1.10M` AT, `30.3%` MDD, `0.60` SR, `0.49` corr) were unified into `ultimate_relvol` (engine classes remain in `strategies/regime_leverage.py` for unit tests). Removed from registry: `xasset_lev_top2_relvol`, `xasset_global_top2_relvol`, `tqqq_qqq_split_growth_relvol`, `sp500_top5_mom_ema`, `sp500_top5_smooth_mom_ema`, `macro_aaa_invvol`, `global_allweather_trend`, `sector_rot_mom_ema`, and earlier Nasdaq variants.

### Shared Causal Signal Rules (`QQQ` closes `<= session_date`)
- **`MA50 < MA200`** (Death Cross; `SMA` or `EMA` via `ma_type`) -> `defensive` (`QQQ` for `stay` variants; `50% GLD / 50% SHY` for bear-hedged variants)
- **`MA50 >= MA200`** (Golden Cross):
  - All 4 active strategies use scale-free relative volatility: compares `vol20 / vol252` against `1.0 ± 0.30` (`> 1.30` steps down to `QQQ`, `< 0.70` steps back up to `TQQQ`).
  - **Directional volatility guard (`require_neg_ret_for_vol_exit = True`, zero new parameters):** steps down from `TQQQ` on a volatility spike only when the trailing `vol_window`-day (`20d`) return is negative, avoiding selling leveraged uptrends into bullish melt-up volatility while keeping crash exits (e.g., 2020 COVID, 2022 bear) day-for-day identical.
  - Widening `vol_hyst` to `0.30` cuts taxable mid-bull whipsaw turnover ~28%–43% and eliminates `lag=1` execution-delay cliffs while keeping crash protection intact.
- **Pure regime exits** (`catastrophe_stop_pct = 0.0`, no hard stop); Phase 1 exits free cash before Phase 2 buys the new target on the same session.
- **Env overrides**: `RL_FAST_SMA` (`50`), `RL_SLOW_SMA` (`200`), `RL_MA_TYPE` (`sma` / `ema`), `RL_VOL_WINDOW` (`20`), `RL_REL_VOL_WINDOW` (`252`), `RL_VOL_CAP` (`1.0`), `RL_VOL_HYST` (`0.30`), `RL_REQUIRE_NEG_RET` (`1`), `RL_REQUIRE_POS_RET` (`0`), `RL_USE_TREND_FILTER` (`1`).

### Why `vol_hyst = 0.30` (Calibrated 2015–2026 After-Tax Check vs `QLD` `$1.25M` & `TQQQ` `$1.74M`)
- `tqqq_qqq_ema_stay_relvol`: `h=0.20 → 0.30` cuts trades `36 → 24`, lifts `lag=0` `$1.73M → $2.16M` (`lag=1` `$1.53M → $1.85M`), and achieves **`25/25`** > `QLD` on the `5×5` `(slow_ma × vol_cap)` grid at both `lag=0` (min `$1.80M`) and `lag=1` (min `$1.67M`).
- `tqqq_qqq_stay_relvol`: `h=0.15 → 0.30` cuts trades `46 → 26`, lifts `lag=1` `$1.28M → $1.48M`, and raises `5×5` > `QLD` from `21/25` (`17/25` at `lag=1`) to **`25/25`** at both `lag=0` and `lag=1`.
- `tqqq_qqq_ema_relvol`: `h=0.20 → 0.30` cuts trades `43 → 31`, lifts `lag=0` `$1.52M → $1.89M`, and raises `5×5` > `QLD` from `20/25` (`18/25` at `lag=1`) to **`25/25`** at both `lag=0` and `lag=1`.
- `tqqq_qqq_relvol`: `h=0.15 → 0.30` cuts trades `53 → 33` and raises `5×5` > `QLD` from `9/25` (`6/25` at `lag=1`) to `15/25` (`10/25` at `lag=1`).
- *(Re-run `run_strategies.yml` and `research_suite.yml` for exact 2014–2026 Yahoo Finance + Israeli real-FX tax outputs.)*

## Directory Layout
- `strategies/base.py` — `BaseStrategy` & `BaseStrategyConfig` contract.
- `strategies/regime_leverage.py` — `_RegimeLeverageBase`, `_SplitRegimeLeverageBase`, `UltimateRelVolStrategy`, `TqqqQqqStayRelVolStrategy`, `TqqqQqqEmaRelVolStrategy`, `UproSpyEmaRelVolStrategy`, `UglGldEmaRelVolStrategy`.
- `strategies/_common.py` — Shared causal vectorized indicators, split-alignment helpers, and ETF exclusion list.
- `strategies/_sec_fundamentals.py` — Keyless, rate-limited, point-in-time SEC EDGAR XBRL utility module (retained for research utilities).
- `strategies/__init__.py` — Strategy registry (`ultimate_relvol` + 4 sleeves; `DEFAULT_STRATEGY = "ultimate_relvol"`).
- `research_suite.py` — Offline JSON audit & full-replay robustness suite (custom-universe fast path, 25-point plateau grid + ablations, 1x–8x slippage stress, SPY/QQQ/QLD/TQQQ after-tax comparison).
- `synthetic_etfs.py` — Pre-inception leveraged ETF simulation (`TQQQ`, `QLD`, `SSO`, `UPRO`, `UGL`, `TMF`, `UBT`, `TNA`, `UWM`, `EDC`, `EET`) using underlying total return + `^IRX` financing, backward-chained to splice seamlessly onto real ETF bars with overlap validation.
- `time_utils.py`, `scanner.py`, `israeli_tax.py`, `telegram_report.py`, `portfolio_bot.py` — Market data/universe engine, execution loop, Israeli Section 92 tax accounting, and Telegram/PNG alerts.
- `tests/test_trading_system.py` — Core engine, Israeli tax, SEC EDGAR causality, registry, synthetic ETF backfill, and `regime_leverage` `pytest` suite.

## Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r bot/requirements.txt
```

## Running Tests & Simulations
Full historical OHLCV replay and stress testing run via GitHub Actions workflows (`.github/workflows/run_strategies.yml` and `.github/workflows/research_suite.yml`) or locally in the venv below. Open positions remain invested at `sim_end` (`close_positions_at_end=False`).

```bash
# Run ultimate_relvol + all 4 component sleeve accounts
python bot/portfolio_bot.py --all --sim-start 1999-01-01 --sim-end 2026-12-27 --dry-run

# Single-strategy replay (e.g. default ultimate_relvol)
python bot/portfolio_bot.py --strategy ultimate_relvol --sim-start 1999-01-01 --sim-end 2026-12-27 --dry-run

# Full robustness & stress-test suite
python bot/research_suite.py --full-replay --strategy ultimate_relvol --sim-start 2011-01-01 --sim-end 2026-12-27 --out-dir accounts/research

# Unit tests
pytest bot/tests/test_trading_system.py -v
```