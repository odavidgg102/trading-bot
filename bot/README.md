# Standalone Stock-Picking Paper-Trading Bot (Python)

This folder (`bot/`), together with `.github/workflows/` and `data/`, is completely independent from the Node/React dashboard. You can run it locally or on GitHub Actions using Python 3.11+ only.

## Active Strategies

Seven Daily (`1D`) strategies each run in their own isolated `$100,000` account (`data/accounts/<account_id>/portfolio_state.json`):

### Nasdaq-100 (`QQQ -> TQQQ`)
- **`tqqq_qqq_split_hedged_relvol` (default, 50/50 split: all-weather)** — Blends 50% `tqqq_qqq_stay_relvol` + 50% `tqqq_qqq_ema_relvol` inside one account (`trim_pct`/`add_pct` only on sleeve regime flips, zero drift-rebalance tax). #1 after-tax on `1999–2026` (`$5.95M`, `74.7%` MDD, `0.58` SR, `0.21` Cal).
- **`tqqq_qqq_stay_relvol` (scale-free 3x SMA, stay-in-equity)** — `QQQ SMA50/200 GC + vol20/vol252 <= 1.0 (±0.30)`: `TQQQ` (3x) in calm bull, `QQQ` (1x) in high-vol bull and death cross. (`$5.74M` AT `1999–2026`, `85.5%` MDD, `0.56` SR).
- **`tqqq_qqq_ema_relvol` (scale-free 3x EMA, `GLD/SHY` bear hedge)** — `QQQ EMA50/200 GC + vol20/vol252 <= 1.0 (±0.30)`: `TQQQ` (3x) / `QQQ` (1x) / `50% GLD + 50% SHY` in death cross. Lowest full-cycle MDD (`$5.10M` AT, `73.2%` MDD, `0.57` SR, `0.21` Cal).
- **`tqqq_qqq_split_growth_relvol` (50/50 split: growth + survival)** — Blends 50% `tqqq_qqq_stay_relvol` + 50% pure relative-vol (no MA filter) inside one account (`trim_pct`/`add_pct` only on sleeve regime flips, zero drift-rebalance tax). (`$3.19M` AT `1999–2026`, `$50.74M` `2003–2026`, `$9.68M` `2011–2026`).

### Leveraged Cross-Asset Trend Rotation (2x/3x ETFs, low-turnover)
- **`xasset_3x_split_relvol`** — Equal-weight 3-pillar uncorrelated split (`SPY->UPRO` 3x, `GLD->UGL` 2x, `TLT->TMF` 3x), governed independently by `EMA50/200` + `vol20/vol252 <= 1.0 (±0.30)` with `1x` in high-vol bull and `SHY` in death cross. Zero drift-rebalance tax; active-sleeve scaling activates `TLT` (~2003) and `GLD` (~2005) as they launch.
- **`xasset_lev_top2_relvol`** — Concentrated Top-2 trend rotator across 5 non-Nasdaq macro assets (`SPY->UPRO`, `IWM->TNA`, `GLD->UGL`, `TLT->TMF`, `EEM->EDC`). Enters top-2 positive `12-1` momentum assets with `EMA50 >= EMA200`; `3x/2x` calm vs `1x` high-vol; held until death cross or vol-regime flip; `SHY` cash sweep for unfilled slots.
- **`xasset_global_top2_relvol`** — Same Top-2 leveraged trend rotator across 6 global macro assets, adding `QQQ->TQQQ` alongside `SPY`, `IWM`, `GLD`, `TLT`, and `EEM`.

*Pruned strategies*: `sp500_top5_mom_ema` (`$545K` AT `1999–2026`, `6.25%` CAGR, `69.9%` MDD, `0.37` SR; `2008 -61.6%`) and `sp500_top5_smooth_mom_ema` (`$818K` AT, `7.81%`, `64.4%` MDD, `0.46` SR; `2008 -54.8%`) trailed `QQQ` and `tqqq_qqq_split_hedged_relvol` (and `SPY` from 2007+); `macro_aaa_invvol` (`$388K` AT, `4.97%` CAGR), `global_allweather_trend` (`$267K` AT, `3.57%`), and `sector_rot_mom_ema` (`$324K` AT, `4.29%`) were removed earlier. Also previously pruned: `tqqq_qqq_no_ma_stay_relvol`, `tqqq_qqq_no_ma_dir_stay_relvol`, `tqqq_qqq_ema_stay_relvol`, `tqqq_qqq_px_ema200_stay_relvol`, `tqqq_qqq_relvol`, `qld_qqq_relvol`, `qld_qqq_shy`, `qld_qqq_gld_shy`, `qld_qqq_5050`, and `tqqq_qqq_gld_shy`.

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
- `strategies/regime_leverage.py` — `_RegimeLeverageBase`, `_SplitRegimeLeverageBase`, `TqqqQqqSplitHedgedRelVolStrategy`, `TqqqQqqStayRelVolStrategy`, `TqqqQqqEmaRelVolStrategy`, `TqqqQqqSplitGrowthRelVolStrategy`, `Xasset3xSplitRelVolStrategy`.
- `strategies/xasset_trend.py` — `_XassetLevTopNBase`, `XassetLevTop2RelVolStrategy`, `XassetGlobalTop2RelVolStrategy`.
- `strategies/_common.py` — Shared causal vectorized indicators, split-alignment helpers, and ETF exclusion list.
- `strategies/_sec_fundamentals.py` — Keyless, rate-limited, point-in-time SEC EDGAR XBRL utility module (retained for research utilities).
- `strategies/__init__.py` — Strategy registry (`STRATEGIES`, `DEFAULT_STRATEGY = "tqqq_qqq_split_hedged_relvol"`).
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
# Run all 7 active strategies in separate $100,000 Daily accounts
python bot/portfolio_bot.py --all --sim-start 2014-01-01 --sim-end 2026-12-12 --dry-run

# Single-strategy replay (e.g. default tqqq_qqq_split_hedged_relvol)
python bot/portfolio_bot.py --strategy tqqq_qqq_split_hedged_relvol --sim-start 2011-01-01 --sim-end 2026-12-27 --dry-run

# Extended 1999–2026 replay (auto-simulates TQQQ/QLD from QQQ + ^IRX until real launch, then switches to real ETFs)
python bot/portfolio_bot.py --strategy tqqq_qqq_split_hedged_relvol --sim-start 1999-03-10 --sim-end 2026-12-27 --dry-run

# Full robustness & stress-test suite
python bot/research_suite.py --full-replay --strategy tqqq_qqq_split_hedged_relvol --sim-start 2011-01-01 --sim-end 2026-12-27 --out-dir accounts/research

# Unit tests
pytest bot/tests/test_trading_system.py -v
```