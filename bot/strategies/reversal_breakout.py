"""
Downtrend → Volatility-Contraction Base → Breakout (`reversal_breakout`, Daily 1D)
===================================================================================
Strictly causal turnaround-breakout strategy faithful to the core thesis:
**stock was in a real downtrend → consolidated without making new lows →
breaks out from that consolidation.**

Every identification and ranking step uses self-normalizing statistical/structural
methods (zero tuned magic-box or arbitrary volume-spike cutoffs):

1. **Sustained Prior Downtrend (rejects sideways chop like flat range-bound names):**
   - Stock spent at least `RB_MIN_DOWN_BARS` (`40` trading days ≈ 2 months) in a
     death-cross regime (`SMA50 < SMA200`) during the trailing year (`252` bars).
   - Real peak-to-trough decline of at least `RB_MIN_DRAWDOWN_PCT` (`20%`) from
     the pre-trough 1-year high (`max(high[t_idx - 252 : t_idx + 1])`) down to
     the trailing 1-year low `t_lo`.
2. **Consolidation & No-New-Lows Base (two-scale self-normalizing contraction):**
   - **No new 1-year low** for at least `RB_MIN_TROUGH_AGE` (`30` trading days ≈
     6 weeks) strictly before breakout (`t - t_idx >= 30`).
   - **Short-term squeeze:** prior-bar 20-day Bollinger-Band width
     (`4 × std20 / sma20`) is at or below its trailing 6-month (`126`-bar) median.
   - **Macro volatility cool-down:** current `ATR14` is strictly below its own
     1-year average (`ATR14 < ATR252`).
3. **Breakout Entry & Initial Protective Stop:**
   - First close strictly above the 20-day consolidation ceiling
     (`close[t] > max(high[t - 20 : t])` and `close[t - 1] <= max(high[t - 20 : t])`).
   - Long-term & intermediate trend reclaim: `close[t] > SMA200[t]`, and when
     `RB_REQUIRE_SMA50_RECLAIM=true`, `close[t] > SMA50[t]` with a rising 50-day
     average (`SMA50[t] > SMA50[t - 20]`).
   - Causal reverse-split trap filter (`RB_MIN_CUM_SPLIT_FACTOR=0.05`): skips
     adjusted penny-stock zombies with cumulative reverse split `>= 20:1`.
   - Positive 6-month recovery drift (`RB_REQUIRE_POSITIVE_MOM=true`):
     `close[t] > close[t - 126]` so the stock has actually started recovering
     out of the downtrend rather than bouncing inside a still-negative 6M drift.
   - Protective initial stop at the 20-day consolidation floor
     (`min(low[t - 20 : t])`), enforcing `1% <= stop_distance_pct <= 45%`.
4. **Turnaround Leadership Ranking (`rank_candidates`):**
   Qualifying breakouts on a session are ranked by **`excess_ret_126 × (close / high_252)`**
   descending when benchmark `SPY` data is supplied (`RB_USE_EXCESS_RS=true`),
   and require **`excess_ret_126 > 0`** (`RB_REQUIRE_EXCESS_RS_POSITIVE=true`)
   so benchmark laggards are rejected rather than bought.
5. **Dual Regime, Risk Heat, Anti-Churn & Continuous 3-Stage Exit Lifecycle:**
   - Top **`10` concurrent positions** (`RB_MAX_POSITIONS=10`), `2.0%` base risk
     per trade (`RB_RISK_PER_TRADE=0.02`, capped at `10%` slot weight), ATR-floored
     initial stop (`RB_MIN_STOP_ATR_MULT=1.5`), breakout upper-half close,
     volume expansion (`RB_REQUIRE_BREAKOUT_QUALITY=true`,
     `RB_MIN_BREAKOUT_VOL_RATIO=1.1`), and anti-chase extension guard
     (`RB_MAX_BREAKOUT_EXT_ATR=2.5`, rejects parabolic gap-chase bars far above
     the 20-day pivot).
   - **Portfolio open-heat & drawdown throttle:** caps aggregate open capital at
     risk (`entry - current_stop`) across un-trailed positions at `12%` of equity
     (`RB_MAX_PORTFOLIO_HEAT=0.12`; BE-locked winners free up risk budget), and
     halves new-entry risk when portfolio drawdown reaches `>= 15%`
     (`RB_DD_THROTTLE_PCT=0.15`, `RB_DD_RISK_SCALE=0.50`).
   - **Market & cash-sweep regime (`RB_SPY_REGIME_MODE=sma50_200`,
     `RB_SWEEP_REGIME_MODE=sma200`):** requires `SPY > SMA50 & SMA200` for new
     stock entries and gates the idle `QQQ` sweep on `QQQ >= SMA200`. Exits the
     equity sweep to true cash after `5` confirmed closes below `SMA200`
     (`RB_SWEEP_EXIT_TO_CASH=true`, `RB_SWEEP_EXIT_CONFIRM_BARS=5`) to avoid
     riding bear markets in QQQ without daily tax whipsaws.
   - **Portfolio anti-clustering & churn reduction:** max `1` new entry/session
     (`RB_MAX_ENTRIES_PER_DAY=1`), max `2` open positions per canonical sector ETF
     (`RB_MAX_PER_SECTOR=2`), and `40`-bar cooldown after stop-out exits
     (`RB_STOPOUT_COOLDOWN_BARS=40`).
   - **Cross-sectional multi-factor ranking:** equal-weight rank sum of
     `turnaround_lead_score` (`excess_ret_126 × near_52w`) and `sector_rs_pct`
     when sector RS is present (`RB_USE_SECTOR_RS_RANK=true`).
   - **Stage 1 — Base-floor initial stop (`RB_STRUCTURE_STOP_MODE=false`):**
     optional failed-breakout exit disabled by default to avoid premature
     mid-base shakeouts; relies on the ATR-floored base stop.
   - **Stage 2 — ATR-normalized net breakeven lock (`RB_BREAKEVEN_LOCK_R=2.5`):**
     caps effective `R` at `2.5× entry ATR14` and locks
     `entry × (1 + 0.0025)` to cover commissions and slippage.
   - **Stage 3 — Post-BE Hybrid Chandelier + ZigZag trail
     (`RB_CHANDELIER_ATR_MULT=4.0`, `RB_TRAIL_ATR_MULT=4.0`):** once BE is armed,
     trails the higher of `peak_close - 4.0× ATR14` and confirmed causal
     `4.0× ATR14` ZigZag higher swing lows (at or above the net BE floor),
     eliminating blind give-backs from `+2.5R+` straight back to breakeven.
   - **Stage 4 — Dead-money time stop (`RB_DEAD_MONEY_BARS=90`):** frees slots
     held `>= 90` bars with `close <= entry_price`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any, Sequence

import numpy as np
import pandas as pd

from strategies._common import (
    NON_EQUITY_EXCLUSIONS,
    resolve_bool_override,
    resolve_cash_sweep_ticker,
    spy_return_at,
    spy_sma_regime_ok,
)
from strategies.base import BaseStrategy, BaseStrategyConfig
from time_utils import (
    day_i64_to_str,
    prepare_ohlcv_df,
    series_to_day_i64,
    to_day_i64,
)


@dataclass(frozen=True)
class ReversalBreakoutConfig(BaseStrategyConfig):
    """Configuration for Downtrend → Squeeze Base → Breakout (`reversal_breakout`)."""

    timeframe: str = "daily"
    sma_fast_window: int = 50
    sma_slow_window: int = 200
    lookback_window: int = 252
    mom_window: int = 126
    base_window: int = 20
    bbw_median_window: int = 126
    atr_period: int = 14
    atr_avg_window: int = 252
    min_down_bars: int = 40
    min_drawdown_pct: float = 0.20
    min_trough_age: int = 30
    require_positive_mom: bool = True
    require_excess_rs_positive: bool = True
    require_sma50_reclaim: bool = True
    min_cum_split_factor: float = 0.05
    require_breakout_quality: bool = True
    min_breakout_vol_ratio: float = 1.1
    max_breakout_ext_atr: float = 2.5
    min_stop_dist_pct: float = 0.01
    max_stop_dist_pct: float = 0.45
    min_stop_atr_mult: float = 1.5
    trail_atr_mult: float = 4.0
    chandelier_atr_mult: float = 4.0
    be_lock_r: float = 2.5
    be_lock_buffer_pct: float = 0.0025
    be_risk_atr_cap: float = 2.5
    structure_stop_mode: bool = False
    structure_stop_confirm_bars: int = 2
    dead_money_bars: int = 90
    use_excess_rs: bool = True
    use_sector_rs_rank: bool = True
    risk_per_trade: float = 0.02
    max_pos_weight: float = 0.10
    max_open_positions: int = 10
    max_entries_per_day: int = 1
    max_per_sector: int = 2
    stopout_cooldown: int = 40
    max_portfolio_heat_pct: float = 0.12
    dd_throttle_pct: float = 0.15
    dd_risk_scale: float = 0.5
    cash_sweep_symbol: str | None = "QQQ"
    min_cash_sweep_usd: float = 10_000.0
    sweep_regime_mode: str = "sma200"
    sweep_exit_to_cash: bool = True
    sweep_exit_confirm_bars: int = 5
    use_spy_regime: bool = False
    spy_regime_mode: str = "sma50_200"
    entry_mode: str = "breakout"
    retest_window: int = 15

    @property
    def min_strategy_bars(self) -> int:
        return max(
            int(self.lookback_window),
            int(self.sma_slow_window),
            int(self.atr_avg_window),
        ) + 2

    @classmethod
    def from_env(cls, timeframe: str | None = None) -> "ReversalBreakoutConfig":
        base = BaseStrategyConfig.from_env(timeframe="daily")
        max_pos = max(1, int(os.environ.get("RB_MAX_POSITIONS", 10)))
        default_max_weight = round(1.0 / float(max_pos), 6)
        raw_mode = (os.environ.get("RB_ENTRY_MODE", "") or "breakout").strip().lower()
        if raw_mode not in {"breakout", "retest"}:
            raise ValueError(
                f"Unsupported RB_ENTRY_MODE '{raw_mode}'. Expected 'breakout' or 'retest'."
            )
        legacy_spy_200 = resolve_bool_override("RB_USE_SPY_REGIME", False)
        raw_regime = (os.environ.get("RB_SPY_REGIME_MODE", "") or "").strip().lower()
        if raw_regime:
            if raw_regime not in {"off", "sma50", "sma200", "sma50_200"}:
                raise ValueError(
                    f"Unsupported RB_SPY_REGIME_MODE '{raw_regime}'. Expected 'off', 'sma50', 'sma200', or 'sma50_200'."
                )
            spy_regime_mode = raw_regime
        else:
            spy_regime_mode = "sma200" if legacy_spy_200 else "sma50_200"
        raw_sweep_regime = (os.environ.get("RB_SWEEP_REGIME_MODE", "") or "sma200").strip().lower()
        if raw_sweep_regime not in {"off", "sma50", "sma200", "sma50_200"}:
            raise ValueError(
                f"Unsupported RB_SWEEP_REGIME_MODE '{raw_sweep_regime}'. Expected 'off', 'sma50', 'sma200', or 'sma50_200'."
            )
        raw_rw = os.environ.get("RB_RETEST_WINDOW", "").strip()
        retest_window = max(2, int(raw_rw)) if raw_rw else 15
        return cls(
            timeframe="daily",
            min_dollar_vol=base.min_dollar_vol,
            min_price=base.min_price,
            use_adjusted_data=base.use_adjusted_data,
            history_calendar_days=base.history_calendar_days,
            yf_max_workers=base.yf_max_workers,
            yf_retries=base.yf_retries,
            yf_backoff_seconds=base.yf_backoff_seconds,
            yf_batch_size=base.yf_batch_size,
            eval_max_workers=base.eval_max_workers,
            request_sleep=base.request_sleep,
            finviz_min_avg_vol=base.finviz_min_avg_vol,
            finviz_min_price=base.finviz_min_price,
            finviz_min_market_cap=base.finviz_min_market_cap,
            finviz_trend_filter=base.finviz_trend_filter,
            rs_benchmark=base.rs_benchmark,
            max_tickers=base.max_tickers,
            sma_fast_window=max(10, int(os.environ.get("RB_SMA_FAST_WINDOW", 50))),
            sma_slow_window=max(50, int(os.environ.get("RB_SMA_SLOW_WINDOW", 200))),
            lookback_window=max(126, int(os.environ.get("RB_LOOKBACK_WINDOW", 252))),
            mom_window=max(20, int(os.environ.get("RB_MOM_WINDOW", 126))),
            base_window=max(10, int(os.environ.get("RB_BASE_WINDOW", 20))),
            bbw_median_window=max(40, int(os.environ.get("RB_BBW_MEDIAN_WINDOW", 126))),
            atr_period=max(5, int(os.environ.get("RB_ATR_PERIOD", 14))),
            atr_avg_window=max(63, int(os.environ.get("RB_ATR_AVG_WINDOW", 252))),
            min_down_bars=max(10, int(os.environ.get("RB_MIN_DOWN_BARS", 40))),
            min_drawdown_pct=max(0.05, float(os.environ.get("RB_MIN_DRAWDOWN_PCT", 0.20))),
            min_trough_age=max(5, int(os.environ.get("RB_MIN_TROUGH_AGE", 30))),
            require_positive_mom=resolve_bool_override("RB_REQUIRE_POSITIVE_MOM", True),
            require_excess_rs_positive=resolve_bool_override("RB_REQUIRE_EXCESS_RS_POSITIVE", True),
            require_sma50_reclaim=resolve_bool_override("RB_REQUIRE_SMA50_RECLAIM", True),
            min_cum_split_factor=max(0.0, float(os.environ.get("RB_MIN_CUM_SPLIT_FACTOR", 0.05))),
            require_breakout_quality=resolve_bool_override("RB_REQUIRE_BREAKOUT_QUALITY", True),
            min_breakout_vol_ratio=max(0.0, float(os.environ.get("RB_MIN_BREAKOUT_VOL_RATIO", 1.1))),
            max_breakout_ext_atr=max(0.0, float(os.environ.get("RB_MAX_BREAKOUT_EXT_ATR", 2.5))),
            min_stop_dist_pct=max(0.005, float(os.environ.get("RB_MIN_STOP_DIST_PCT", 0.01))),
            max_stop_dist_pct=min(0.80, float(os.environ.get("RB_MAX_STOP_DIST_PCT", 0.45))),
            min_stop_atr_mult=max(0.0, float(os.environ.get("RB_MIN_STOP_ATR_MULT", 1.5))),
            trail_atr_mult=max(1.0, float(os.environ.get("RB_TRAIL_ATR_MULT", 4.0))),
            chandelier_atr_mult=max(0.0, float(os.environ.get("RB_CHANDELIER_ATR_MULT", 4.0))),
            be_lock_r=max(0.0, float(os.environ.get("RB_BREAKEVEN_LOCK_R", 2.5))),
            be_lock_buffer_pct=max(0.0, float(os.environ.get("RB_BE_LOCK_BUFFER_PCT", 0.0025))),
            be_risk_atr_cap=max(0.0, float(os.environ.get("RB_BE_RISK_ATR_CAP", 2.5))),
            structure_stop_mode=resolve_bool_override("RB_STRUCTURE_STOP_MODE", False),
            structure_stop_confirm_bars=max(1, int(os.environ.get("RB_STRUCTURE_STOP_CONFIRM_BARS", 2))),
            dead_money_bars=max(0, int(os.environ.get("RB_DEAD_MONEY_BARS", 90))),
            use_excess_rs=resolve_bool_override("RB_USE_EXCESS_RS", True),
            use_sector_rs_rank=resolve_bool_override("RB_USE_SECTOR_RS_RANK", True),
            risk_per_trade=max(0.001, float(os.environ.get("RB_RISK_PER_TRADE", 0.02))),
            max_pos_weight=max(0.01, float(os.environ.get("RB_MAX_POSITION_WEIGHT", default_max_weight))),
            max_open_positions=max_pos,
            max_entries_per_day=max(0, int(os.environ.get("RB_MAX_ENTRIES_PER_DAY", 1))),
            max_per_sector=max(0, int(os.environ.get("RB_MAX_PER_SECTOR", 2))),
            stopout_cooldown=max(0, int(os.environ.get("RB_STOPOUT_COOLDOWN_BARS", 40))),
            max_portfolio_heat_pct=max(0.0, float(os.environ.get("RB_MAX_PORTFOLIO_HEAT", 0.12))),
            dd_throttle_pct=max(0.0, float(os.environ.get("RB_DD_THROTTLE_PCT", 0.15))),
            dd_risk_scale=max(0.1, min(1.0, float(os.environ.get("RB_DD_RISK_SCALE", 0.5)))),
            cash_sweep_symbol=resolve_cash_sweep_ticker(default="QQQ"),
            min_cash_sweep_usd=max(0.0, float(os.environ.get("RB_MIN_CASH_SWEEP_USD", 10_000.0))),
            sweep_regime_mode=raw_sweep_regime,
            sweep_exit_to_cash=resolve_bool_override("RB_SWEEP_EXIT_TO_CASH", True),
            sweep_exit_confirm_bars=max(1, int(os.environ.get("RB_SWEEP_EXIT_CONFIRM_BARS", 5))),
            use_spy_regime=legacy_spy_200,
            spy_regime_mode=spy_regime_mode,
            entry_mode=raw_mode,
            retest_window=retest_window,
        )


def compute_atr(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    period: int = 14,
) -> list[float]:
    """Causal simple-moving-average ATR over `period` bars."""
    n = min(len(highs), len(lows), len(closes))
    out = [float("nan")] * n
    if n == 0 or period <= 0:
        return out
    tr = [0.0] * n
    tr[0] = max(0.0, float(highs[0]) - float(lows[0]))
    for i in range(1, n):
        hi = float(highs[i])
        lo = float(lows[i])
        prev_c = float(closes[i - 1])
        tr[i] = max(hi - lo, abs(hi - prev_c), abs(lo - prev_c))
    win_sum = 0.0
    for i in range(n):
        win_sum += tr[i]
        if i >= period:
            win_sum -= tr[i - period]
        out[i] = win_sum / float(period if i + 1 >= period else i + 1)
    return out


compute_atr14 = compute_atr


def compute_sma(values: Sequence[float], window: int) -> list[float]:
    """Causal simple moving average (ignores leading NaNs until full window is valid)."""
    n = len(values)
    out = [float("nan")] * n
    if n == 0 or window <= 0:
        return out
    win_sum = 0.0
    valid_cnt = 0
    for i in range(n):
        v = float(values[i])
        if math.isfinite(v):
            win_sum += v
            valid_cnt += 1
        if i >= window:
            old = float(values[i - window])
            if math.isfinite(old):
                win_sum -= old
                valid_cnt -= 1
        if i + 1 >= window and valid_cnt == window:
            out[i] = win_sum / float(window)
    return out


def compute_bb_width(closes: Sequence[float], window: int = 20) -> list[float]:
    """Causal Bollinger-Band width `(4 * std) / sma` over `window` bars."""
    n = len(closes)
    out = [float("nan")] * n
    if n == 0 or window <= 1:
        return out
    s1 = 0.0
    s2 = 0.0
    valid = 0
    for i in range(n):
        c = float(closes[i])
        if math.isfinite(c):
            s1 += c
            s2 += c * c
            valid += 1
        if i >= window:
            oc = float(closes[i - window])
            if math.isfinite(oc):
                s1 -= oc
                s2 -= oc * oc
                valid -= 1
        if i + 1 >= window and valid == window:
            mu = s1 / float(window)
            if mu > 0.0:
                var = max(0.0, (s2 / float(window)) - (mu * mu))
                out[i] = (4.0 * math.sqrt(var)) / mu
    return out


def compute_zigzag_pivots(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    atr_vals: Sequence[float],
    dates_d: Sequence[int] | None = None,
    mult: float = 4.0,
) -> list[tuple[int, int, float, int]]:
    """
    Causal ATR-scaled ZigZag swing-low confirmation detector.
    Returns tuples `(confirm_bar_idx, confirm_day_i64, pivot_low_px, pivot_day_i64)`.
    A swing low is recorded strictly on the bar where price rallies `>= mult * ATR14`
    off the running trough (zero lookahead).
    """
    n = min(len(highs), len(lows), len(closes), len(atr_vals))
    if n < 30:
        return []
    pivots: list[tuple[int, int, float, int]] = []
    state = 0  # 1 = upswing seeking high, -1 = downswing seeking low
    ext_px = float(closes[0])
    ext_idx = 0
    m = max(0.5, float(mult))
    for i in range(1, n):
        a = float(atr_vals[i])
        if not (math.isfinite(a) and a > 0.0):
            continue
        thr = m * a
        hi = float(highs[i])
        lo = float(lows[i])
        if state == 0:
            if hi >= ext_px + thr:
                state = 1
                ext_px = hi
                ext_idx = i
            elif lo <= ext_px - thr:
                state = -1
                ext_px = lo
                ext_idx = i
        elif state == 1:
            if hi > ext_px:
                ext_px = hi
                ext_idx = i
            elif lo <= ext_px - thr:
                state = -1
                ext_px = lo
                ext_idx = i
        else:
            if lo < ext_px:
                ext_px = lo
                ext_idx = i
            elif hi >= ext_px + thr:
                conf_d = int(dates_d[i]) if dates_d is not None else i
                piv_d = int(dates_d[ext_idx]) if dates_d is not None else ext_idx
                pivots.append((i, conf_d, float(ext_px), piv_d))
                state = 1
                ext_px = hi
                ext_idx = i
    return pivots


def _build_prefix_arrays(
    closes: Sequence[float],
    volumes: Sequence[float],
    sma_fast: Sequence[float],
    sma_slow: Sequence[float],
) -> tuple[list[float], list[float], list[float], list[float], list[int]]:
    """Precompute O(N) causal prefix sums for return variance, up/down vol, and death-cross counts."""
    n = len(closes)
    r_cs = [0.0] * (n + 1)
    r2_cs = [0.0] * (n + 1)
    upv_cs = [0.0] * (n + 1)
    dnv_cs = [0.0] * (n + 1)
    below_cs = [0] * (n + 1)
    for i in range(n):
        if i > 0:
            c_prev = float(closes[i - 1])
            c_cur = float(closes[i])
            v_cur = float(volumes[i])
            r = (c_cur / c_prev - 1.0) if (math.isfinite(c_prev) and c_prev > 0.0 and math.isfinite(c_cur)) else 0.0
            r_cs[i + 1] = r_cs[i] + r
            r2_cs[i + 1] = r2_cs[i] + r * r
            if math.isfinite(v_cur) and v_cur > 0.0:
                if math.isfinite(c_cur) and math.isfinite(c_prev) and c_cur >= c_prev:
                    upv_cs[i + 1] = upv_cs[i] + v_cur
                    dnv_cs[i + 1] = dnv_cs[i]
                else:
                    upv_cs[i + 1] = upv_cs[i]
                    dnv_cs[i + 1] = dnv_cs[i] + v_cur
            else:
                upv_cs[i + 1] = upv_cs[i]
                dnv_cs[i + 1] = dnv_cs[i]
        sf = float(sma_fast[i]) if i < len(sma_fast) else float("nan")
        ss = float(sma_slow[i]) if i < len(sma_slow) else float("nan")
        is_dc = 1 if (math.isfinite(sf) and math.isfinite(ss) and sf < ss) else 0
        below_cs[i + 1] = below_cs[i] + is_dc
    return r_cs, r2_cs, upv_cs, dnv_cs, below_cs


def _has_extreme_reverse_split(
    splits_vals: Sequence[float] | None,
    bar_idx: int,
    min_cum_factor: float = 0.05,
) -> bool:
    """
    Causal guard rejecting reverse-split zombies whose cumulative split factor
    through `bar_idx` is `<= min_cum_factor` (default `0.05` = >= 20:1 reverse split).
    """
    if splits_vals is None or float(min_cum_factor) <= 0.0:
        return False
    end = min(len(splits_vals), int(bar_idx) + 1)
    cum = 1.0
    for k in range(end):
        r = float(splits_vals[k])
        if math.isfinite(r) and r > 0.0:
            cum *= r
            if cum <= float(min_cum_factor):
                return True
    return False


def evaluate_reversal_setup(
    bar_idx: int,
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    volumes: Sequence[float],
    atr_vals: Sequence[float],
    atr_avg_vals: Sequence[float],
    sma_fast_vals: Sequence[float],
    sma_slow_vals: Sequence[float],
    bbw_vals: Sequence[float],
    r_cs: Sequence[float],
    r2_cs: Sequence[float],
    upv_cs: Sequence[float],
    dnv_cs: Sequence[float],
    below_cs: Sequence[int],
    *,
    lookback_window: int = 252,
    mom_window: int = 126,
    base_window: int = 20,
    bbw_median_window: int = 126,
    min_down_bars: int = 40,
    min_drawdown_pct: float = 0.20,
    min_trough_age: int = 30,
    require_positive_mom: bool = True,
    require_sma50_reclaim: bool = True,
    splits_vals: Sequence[float] | None = None,
    min_cum_split_factor: float = 0.05,
    require_breakout_quality: bool = True,
    min_breakout_vol_ratio: float = 1.1,
    max_breakout_ext_atr: float = 2.5,
    min_stop_dist_pct: float = 0.01,
    max_stop_dist_pct: float = 0.45,
    min_stop_atr_mult: float = 1.5,
) -> dict[str, Any] | None:
    """
    Strictly causal Downtrend → Volatility-Contraction No-New-Lows Base → Breakout
    evaluator at `bar_idx`.
    """
    need = max(int(lookback_window), int(mom_window), int(base_window), int(bbw_median_window))
    if bar_idx < need or bar_idx >= len(closes) or bar_idx < 1:
        return None

    if _has_extreme_reverse_split(splits_vals, bar_idx, min_cum_factor=min_cum_split_factor):
        return None

    close_now = float(closes[bar_idx])
    prev_close = float(closes[bar_idx - 1])
    vol_now = float(volumes[bar_idx])
    if not (
        math.isfinite(close_now)
        and close_now > 0.0
        and math.isfinite(prev_close)
        and math.isfinite(vol_now)
        and vol_now > 0.0
    ):
        return None

    sma200 = float(sma_slow_vals[bar_idx]) if bar_idx < len(sma_slow_vals) else float("nan")
    sma50 = float(sma_fast_vals[bar_idx]) if bar_idx < len(sma_fast_vals) else float("nan")
    if not (math.isfinite(sma200) and math.isfinite(sma50) and close_now > sma200):
        return None
    if require_sma50_reclaim:
        if close_now <= sma50 or bar_idx < 20:
            return None
        sma50_prev = float(sma_fast_vals[bar_idx - 20])
        if not (math.isfinite(sma50_prev) and sma50 > sma50_prev):
            return None

    atr14 = float(atr_vals[bar_idx]) if bar_idx < len(atr_vals) else float("nan")
    atr252 = float(atr_avg_vals[bar_idx]) if bar_idx < len(atr_avg_vals) else float("nan")
    if not (math.isfinite(atr14) and atr14 > 0.0 and math.isfinite(atr252) and atr252 > 0.0):
        return None
    # Macro volatility cool-down: current volatility strictly below its 1Y average
    if atr14 >= atr252:
        return None

    # 1. Sustained prior downtrend: >= min_down_bars in death cross over trailing year
    down_bars_1y = int(below_cs[bar_idx]) - int(below_cs[bar_idx - lookback_window])
    if down_bars_1y < int(min_down_bars):
        return None

    # Locate trailing 1-year trough strictly prior to breakout bar
    lb_start = bar_idx - lookback_window
    t_idx = lb_start
    t_lo = float(lows[lb_start])
    for k in range(lb_start + 1, bar_idx):
        lk = float(lows[k])
        if math.isfinite(lk) and lk < t_lo:
            t_lo = lk
            t_idx = k
    trough_age = bar_idx - t_idx
    if not (math.isfinite(t_lo) and t_lo > 0.0) or trough_age < int(min_trough_age):
        return None

    # Real peak-to-trough decline before the trough (rejects flat sideways chop)
    pk_start = max(0, t_idx - lookback_window)
    pk_hi = float(highs[pk_start])
    for k in range(pk_start + 1, t_idx + 1):
        hk = float(highs[k])
        if math.isfinite(hk) and hk > pk_hi:
            pk_hi = hk
    if not (math.isfinite(pk_hi) and pk_hi > 0.0):
        return None
    prior_dd = (pk_hi - t_lo) / pk_hi
    if prior_dd < float(min_drawdown_pct):
        return None

    # 2. Short-term squeeze: prior-bar BB width <= trailing median
    bw_prev = float(bbw_vals[bar_idx - 1])
    if not math.isfinite(bw_prev):
        return None
    med_start = bar_idx - int(bbw_median_window)
    bw_slice = [float(bbw_vals[k]) for k in range(med_start, bar_idx) if math.isfinite(float(bbw_vals[k]))]
    if len(bw_slice) < max(20, int(bbw_median_window) // 2):
        return None
    bw_slice.sort()
    bw_median = bw_slice[len(bw_slice) // 2]
    if bw_prev > bw_median:
        return None

    # 3. Consolidation breakout strictly above prior base_window high
    bw_start = bar_idx - int(base_window)
    base_high = float(highs[bw_start])
    base_low = float(lows[bw_start])
    for k in range(bw_start + 1, bar_idx):
        hk = float(highs[k])
        lk = float(lows[k])
        if math.isfinite(hk) and hk > base_high:
            base_high = hk
        if math.isfinite(lk) and lk < base_low:
            base_low = lk
    if not (math.isfinite(base_high) and math.isfinite(base_low) and base_low > 0.0):
        return None
    if not (close_now > base_high and prev_close <= base_high):
        return None

    # Breakout bar demand & candle quality: close in upper half of range + volume expansion
    if require_breakout_quality:
        if not _is_bullish_rejection(float(lows[bar_idx]), float(highs[bar_idx]), close_now):
            return None

    v_start_q = max(0, bar_idx - 19)
    v_slice_q = [float(volumes[k]) for k in range(v_start_q, bar_idx + 1) if math.isfinite(float(volumes[k]))]
    vol_ma20_q = (sum(v_slice_q) / float(len(v_slice_q))) if v_slice_q else vol_now
    vol_ratio_q = (vol_now / vol_ma20_q) if vol_ma20_q > 0.0 else 1.0
    if require_breakout_quality and float(min_breakout_vol_ratio) > 0.0 and vol_ratio_q < float(min_breakout_vol_ratio):
        return None
    # Anti-chase guard: skip climax/earnings-gap breakout bars extended far past the base pivot
    if float(max_breakout_ext_atr) > 0.0 and (close_now - base_high) > float(max_breakout_ext_atr) * atr14:
        return None

    # ATR-floor initial stop prevents noise-wick stops (e.g. 1.4% base box sized at 10% weight)
    raw_stop = base_low
    if float(min_stop_atr_mult) > 0.0:
        atr_floor_stop = close_now - float(min_stop_atr_mult) * atr14
        if math.isfinite(atr_floor_stop) and atr_floor_stop > 0.0:
            raw_stop = min(raw_stop, atr_floor_stop)
    initial_stop = round(raw_stop, 2)
    if initial_stop <= 0.0 or initial_stop >= close_now:
        return None
    stop_dist_frac = (close_now - initial_stop) / close_now
    if stop_dist_frac < float(min_stop_dist_pct) or stop_dist_frac > float(max_stop_dist_pct):
        return None

    # 4. Ranking features (zero magic weights — combined via equal-weight rank sum)
    c_mom = float(closes[bar_idx - int(mom_window)])
    if not (math.isfinite(c_mom) and c_mom > 0.0):
        return None
    ret_mom = (close_now / c_mom) - 1.0
    if require_positive_mom and ret_mom <= 0.0:
        return None
    r_start = bar_idx - int(mom_window) + 1
    mu = (float(r_cs[bar_idx + 1]) - float(r_cs[r_start])) / float(mom_window)
    var = max(0.0, (float(r2_cs[bar_idx + 1]) - float(r2_cs[r_start])) / float(mom_window) - mu * mu)
    sd = math.sqrt(var)
    rs_sharpe = (ret_mom / (sd * math.sqrt(float(mom_window)))) if (math.isfinite(sd) and sd > 1e-6) else 0.0

    high_252 = float(highs[lb_start])
    for k in range(lb_start + 1, bar_idx):
        hk = float(highs[k])
        if math.isfinite(hk) and hk > high_252:
            high_252 = hk
    near_52w = (close_now / high_252) if (math.isfinite(high_252) and high_252 > 0.0) else 0.0
    turnaround_score = near_52w * rs_sharpe
    turnaround_lead_score = ret_mom * near_52w

    up_vol = float(upv_cs[bar_idx + 1]) - float(upv_cs[bw_start])
    dn_vol = float(dnv_cs[bar_idx + 1]) - float(dnv_cs[bw_start])
    if dn_vol > 0.0:
        accum_ratio = up_vol / dn_vol
    elif up_vol > 0.0:
        accum_ratio = 5.0
    else:
        accum_ratio = 1.0

    contraction_ratio = atr14 / atr252

    v_start = max(0, bar_idx - 19)
    v_slice = [float(volumes[k]) for k in range(v_start, bar_idx + 1) if math.isfinite(float(volumes[k]))]
    vol_ma20 = (sum(v_slice) / float(len(v_slice))) if v_slice else vol_now
    vol_ratio = (vol_now / vol_ma20) if vol_ma20 > 0.0 else 1.0

    cleanliness = min(1.0, max(0.0, 1.0 - contraction_ratio))
    headroom_r = (
        max(0.0, (high_252 - close_now) / (close_now - initial_stop))
        if (high_252 > close_now and close_now > initial_stop)
        else 0.0
    )

    return {
        "bar_idx": bar_idx,
        "pattern_type": "REVERSAL_SQUEEZE_BASE",
        "close": close_now,
        "volume": vol_now,
        "initial_stop": initial_stop,
        "consol_low": initial_stop,
        "consol_high": round(base_high, 2),
        "signal_high": round(base_high, 2),
        "sma50": round(sma50, 2),
        "sma200": round(sma200, 2),
        "atr14": round(atr14, 4),
        "atr252": round(atr252, 4),
        "contraction_ratio": round(contraction_ratio, 4),
        "bbw_prev": round(bw_prev, 4),
        "bbw_median": round(bw_median, 4),
        "down_bars_1y": down_bars_1y,
        "prior_drawdown_pct": round(prior_dd * 100.0, 2),
        "trough_age": trough_age,
        "trough_low": round(t_lo, 2),
        "ret_126_pct": round(ret_mom * 100.0, 2),
        "rs_126_sharpe": round(rs_sharpe, 4),
        "near_52w_high": round(near_52w, 4),
        "turnaround_score": round(turnaround_score, 6),
        "turnaround_lead_score": round(turnaround_lead_score, 6),
        "accum_ratio": round(accum_ratio, 4),
        "stop_distance_pct": round(stop_dist_frac * 100.0, 2),
        "vol_ratio": round(vol_ratio, 2),
        "potential": round(ret_mom * 100.0, 2),
        "conviction": round(turnaround_lead_score * 100.0, 2),
        "headroom_r": round(headroom_r, 2),
        "cleanliness_score": round(cleanliness, 3),
        "is_recovery_base": True,
    }


def _is_bullish_rejection(low_px: float, high_px: float, close_px: float) -> bool:
    """True when `close_px` finishes in the upper half of the bar's range (filters falling knives)."""
    if not (math.isfinite(low_px) and math.isfinite(high_px) and math.isfinite(close_px)):
        return False
    span = high_px - low_px
    if span <= 0.0:
        return True
    return (close_px - low_px) >= 0.5 * span


def _build_retest_confirmation(
    bar_idx: int,
    pending: dict[str, Any],
    lows: Sequence[float],
    closes: Sequence[float],
    volumes: Sequence[float],
    highs: Sequence[float],
    atr_vals: Sequence[float],
    atr_avg_vals: Sequence[float],
    sma_fast_vals: Sequence[float],
    sma_slow_vals: Sequence[float],
    r_cs: Sequence[float],
    r2_cs: Sequence[float],
    upv_cs: Sequence[float],
    dnv_cs: Sequence[float],
    *,
    lookback_window: int = 252,
    mom_window: int = 126,
    base_window: int = 20,
    require_positive_mom: bool = True,
    require_sma50_reclaim: bool = True,
    min_stop_dist_pct: float = 0.01,
    max_stop_dist_pct: float = 0.45,
    min_stop_atr_mult: float = 1.5,
) -> dict[str, Any] | None:
    """
    Build a strictly causal retest entry candidate at confirmation bar `bar_idx`
    for a prior breakout stored in `pending` (using frozen `base_high`/`base_low`).
    """
    close_now = float(closes[bar_idx])
    vol_now = float(volumes[bar_idx])
    if not (math.isfinite(close_now) and close_now > 0.0 and math.isfinite(vol_now) and vol_now > 0.0):
        return None
    sma200 = float(sma_slow_vals[bar_idx]) if bar_idx < len(sma_slow_vals) else float("nan")
    sma50 = float(sma_fast_vals[bar_idx]) if bar_idx < len(sma_fast_vals) else float("nan")
    if not (math.isfinite(sma200) and math.isfinite(sma50) and close_now > sma200):
        return None
    if require_sma50_reclaim:
        if close_now <= sma50 or bar_idx < 20:
            return None
        sma50_prev = float(sma_fast_vals[bar_idx - 20])
        if not (math.isfinite(sma50_prev) and sma50 > sma50_prev):
            return None
    atr14 = float(atr_vals[bar_idx]) if bar_idx < len(atr_vals) else float("nan")
    atr252 = float(atr_avg_vals[bar_idx]) if bar_idx < len(atr_avg_vals) else float("nan")
    if not (math.isfinite(atr14) and atr14 > 0.0 and math.isfinite(atr252) and atr252 > 0.0):
        return None
    # Match breakout macro volatility cool-down guard so post-breakout blowups cannot enter
    if atr14 >= atr252:
        return None

    raw_stop = float(pending["base_low"])
    if float(min_stop_atr_mult) > 0.0:
        atr_floor_stop = close_now - float(min_stop_atr_mult) * atr14
        if math.isfinite(atr_floor_stop) and atr_floor_stop > 0.0:
            raw_stop = min(raw_stop, atr_floor_stop)
    initial_stop = round(raw_stop, 2)
    base_high = float(pending["base_high"])
    if initial_stop <= 0.0 or initial_stop >= close_now:
        return None
    stop_dist_frac = (close_now - initial_stop) / close_now
    if stop_dist_frac < float(min_stop_dist_pct) or stop_dist_frac > float(max_stop_dist_pct):
        return None

    if bar_idx < int(mom_window):
        return None
    c_mom = float(closes[bar_idx - int(mom_window)])
    if not (math.isfinite(c_mom) and c_mom > 0.0):
        return None
    ret_mom = (close_now / c_mom) - 1.0
    if require_positive_mom and ret_mom <= 0.0:
        return None

    r_start = bar_idx - int(mom_window) + 1
    mu = (float(r_cs[bar_idx + 1]) - float(r_cs[r_start])) / float(mom_window)
    var = max(0.0, (float(r2_cs[bar_idx + 1]) - float(r2_cs[r_start])) / float(mom_window) - mu * mu)
    sd = math.sqrt(var)
    rs_sharpe = (ret_mom / (sd * math.sqrt(float(mom_window)))) if (math.isfinite(sd) and sd > 1e-6) else 0.0

    lb_start = max(0, bar_idx - int(lookback_window))
    high_252 = float(highs[lb_start])
    for k in range(lb_start + 1, bar_idx):
        hk = float(highs[k])
        if math.isfinite(hk) and hk > high_252:
            high_252 = hk
    near_52w = (close_now / high_252) if (math.isfinite(high_252) and high_252 > 0.0) else 0.0
    turnaround_score = near_52w * rs_sharpe
    turnaround_lead_score = ret_mom * near_52w

    bw_start = max(0, bar_idx - int(base_window))
    up_vol = float(upv_cs[bar_idx + 1]) - float(upv_cs[bw_start])
    dn_vol = float(dnv_cs[bar_idx + 1]) - float(dnv_cs[bw_start])
    if dn_vol > 0.0:
        accum_ratio = up_vol / dn_vol
    elif up_vol > 0.0:
        accum_ratio = 5.0
    else:
        accum_ratio = 1.0

    contraction_ratio = atr14 / atr252
    v_start = max(0, bar_idx - 19)
    v_slice = [float(volumes[k]) for k in range(v_start, bar_idx + 1) if math.isfinite(float(volumes[k]))]
    vol_ma20 = (sum(v_slice) / float(len(v_slice))) if v_slice else vol_now
    vol_ratio = (vol_now / vol_ma20) if vol_ma20 > 0.0 else 1.0
    cleanliness = min(1.0, max(0.0, 1.0 - contraction_ratio))
    headroom_r = (
        max(0.0, (high_252 - close_now) / (close_now - initial_stop))
        if (high_252 > close_now and close_now > initial_stop)
        else 0.0
    )

    b_setup = pending["setup"]
    return {
        "bar_idx": bar_idx,
        "pattern_type": "REVERSAL_SQUEEZE_RETEST",
        "breakout_bar_idx": int(pending["b_idx"]),
        "breakout_date": str(pending["b_date"]),
        "retest_bars": int(bar_idx - int(pending["b_idx"])),
        "close": close_now,
        "volume": vol_now,
        "initial_stop": round(initial_stop, 2),
        "consol_low": round(initial_stop, 2),
        "consol_high": round(base_high, 2),
        "signal_high": round(base_high, 2),
        "sma50": round(sma50, 2),
        "sma200": round(sma200, 2),
        "atr14": round(atr14, 4),
        "atr252": round(atr252, 4),
        "contraction_ratio": round(contraction_ratio, 4),
        "bbw_prev": float(b_setup["bbw_prev"]),
        "bbw_median": float(b_setup["bbw_median"]),
        "down_bars_1y": int(b_setup["down_bars_1y"]),
        "prior_drawdown_pct": float(b_setup["prior_drawdown_pct"]),
        "trough_age": int(b_setup["trough_age"]),
        "trough_low": float(b_setup["trough_low"]),
        "ret_126_pct": round(ret_mom * 100.0, 2),
        "rs_126_sharpe": round(rs_sharpe, 4),
        "near_52w_high": round(near_52w, 4),
        "turnaround_score": round(turnaround_score, 6),
        "turnaround_lead_score": round(turnaround_lead_score, 6),
        "accum_ratio": round(accum_ratio, 4),
        "stop_distance_pct": round(stop_dist_frac * 100.0, 2),
        "vol_ratio": round(vol_ratio, 2),
        "potential": round(ret_mom * 100.0, 2),
        "conviction": round(turnaround_lead_score * 100.0, 2),
        "headroom_r": round(headroom_r, 2),
        "cleanliness_score": round(cleanliness, 3),
        "is_recovery_base": True,
    }


def scan_retest_setups(
    start_idx: int,
    end_idx: int,
    dates_d: Sequence[int],
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    volumes: Sequence[float],
    atr_vals: Sequence[float],
    atr_avg_vals: Sequence[float],
    sma_fast_vals: Sequence[float],
    sma_slow_vals: Sequence[float],
    bbw_vals: Sequence[float],
    r_cs: Sequence[float],
    r2_cs: Sequence[float],
    upv_cs: Sequence[float],
    dnv_cs: Sequence[float],
    below_cs: Sequence[int],
    *,
    dv_cs: Sequence[float] | None = None,
    min_price: float = 5.0,
    min_dv: float = 3_000_000.0,
    retest_window: int = 15,
    lookback_window: int = 252,
    mom_window: int = 126,
    base_window: int = 20,
    bbw_median_window: int = 126,
    min_down_bars: int = 40,
    min_drawdown_pct: float = 0.20,
    min_trough_age: int = 30,
    require_positive_mom: bool = True,
    require_sma50_reclaim: bool = True,
    splits_vals: Sequence[float] | None = None,
    min_cum_split_factor: float = 0.05,
    require_breakout_quality: bool = True,
    min_breakout_vol_ratio: float = 1.1,
    max_breakout_ext_atr: float = 2.5,
    min_stop_dist_pct: float = 0.01,
    max_stop_dist_pct: float = 0.45,
    min_stop_atr_mult: float = 1.5,
) -> dict[int, dict[str, Any]]:
    """
    Strictly causal forward scan for breakout-retest entries over `[start_idx, end_idx]`.
    1. Detect a qualifying `evaluate_reversal_setup` breakout on bar `b` (freezes
       `base_high`, `base_low`, `base_mid`, breakout-bar `atr14`, and `b_close`).
    2. Over the next `retest_window` sessions, cancel immediately if any bar closes
       below `base_mid` (lost upper half of base = failed polarity flip) or if
       `bar_idx - b > retest_window`.
    3. Define a volatility-normalized pullback test zone `touch_zone = base_high + 0.25 * b_atr`
       so near-retests that front-run resistance aren't missed, while requiring an
       actual pullback (`low <= base_high` or `low <= touch_zone and low < b_close`).
    4. Trigger once on the first bullish defense bar (`close > base_high` and closing
       in the upper half of the bar's range, rejecting falling-knife red dumps) where:
         - the bar itself tested support (intraday test & hold), or
         - a prior bar dipped `close <= base_high` and this bar reclaims `close > base_high`, or
         - a prior bar tested support with a weak lower-half close and this bar follows
           through higher (`close > prev_close`).
    """
    out: dict[int, dict[str, Any]] = {}
    pending: dict[str, Any] | None = None
    rw = max(2, int(retest_window))
    last = min(int(end_idx), len(closes) - 1)
    for bar_idx in range(max(1, int(start_idx)), last + 1):
        c_now = float(closes[bar_idx])
        hi_now = float(highs[bar_idx])
        lo_now = float(lows[bar_idx])
        prev_c = float(closes[bar_idx - 1])
        v_now = float(volumes[bar_idx])

        if pending is not None:
            b_idx = int(pending["b_idx"])
            base_high = float(pending["base_high"])
            base_mid = float(pending["base_mid"])
            b_atr = float(pending["b_atr"])
            b_close = float(pending["b_close"])
            touch_zone = base_high + (0.25 * b_atr if b_atr > 0.0 else 0.0)
            if (bar_idx - b_idx) > rw or (math.isfinite(c_now) and c_now < base_mid):
                pending = None
            else:
                touched_support_now = math.isfinite(lo_now) and (
                    lo_now <= base_high or (lo_now <= touch_zone and lo_now < b_close)
                )
                bullish_hold = _is_bullish_rejection(lo_now, hi_now, c_now)
                above_level = math.isfinite(c_now) and c_now > base_high
                confirmed = above_level and bullish_hold and (
                    touched_support_now
                    or (bool(pending["dipped"]) and math.isfinite(prev_c) and prev_c <= base_high)
                    or (bool(pending["red_test"]) and math.isfinite(prev_c) and c_now > prev_c)
                )
                if math.isfinite(c_now) and c_now <= base_high:
                    pending["dipped"] = True
                if touched_support_now and not confirmed and above_level:
                    pending["red_test"] = True
                if confirmed:
                    win_start = max(0, bar_idx - 19)
                    if dv_cs is not None:
                        dv20 = float(dv_cs[bar_idx + 1] - dv_cs[win_start]) / float(bar_idx + 1 - win_start)
                    else:
                        dv_slice = [
                            float(closes[k]) * float(volumes[k])
                            for k in range(win_start, bar_idx + 1)
                        ]
                        dv20 = sum(dv_slice) / float(len(dv_slice)) if dv_slice else 0.0
                    if v_now > 0.0 and c_now >= min_price and dv20 >= min_dv:
                        retest_setup = _build_retest_confirmation(
                            bar_idx=bar_idx,
                            pending=pending,
                            lows=lows,
                            closes=closes,
                            volumes=volumes,
                            highs=highs,
                            atr_vals=atr_vals,
                            atr_avg_vals=atr_avg_vals,
                            sma_fast_vals=sma_fast_vals,
                            sma_slow_vals=sma_slow_vals,
                            r_cs=r_cs,
                            r2_cs=r2_cs,
                            upv_cs=upv_cs,
                            dnv_cs=dnv_cs,
                            lookback_window=lookback_window,
                            mom_window=mom_window,
                            base_window=base_window,
                            require_positive_mom=require_positive_mom,
                            require_sma50_reclaim=require_sma50_reclaim,
                            min_stop_dist_pct=min_stop_dist_pct,
                            max_stop_dist_pct=max_stop_dist_pct,
                            min_stop_atr_mult=min_stop_atr_mult,
                        )
                        if retest_setup is not None:
                            retest_setup["dollar_volume"] = dv20
                            out[bar_idx] = retest_setup
                    pending = None
                    continue

        if pending is None:
            if not (math.isfinite(v_now) and v_now > 0.0 and math.isfinite(c_now) and c_now >= min_price):
                continue
            win_start = max(0, bar_idx - 19)
            if dv_cs is not None:
                dv20 = float(dv_cs[bar_idx + 1] - dv_cs[win_start]) / float(bar_idx + 1 - win_start)
            else:
                dv_slice = [
                    float(closes[k]) * float(volumes[k])
                    for k in range(win_start, bar_idx + 1)
                ]
                dv20 = sum(dv_slice) / float(len(dv_slice)) if dv_slice else 0.0
            if dv20 < min_dv:
                continue
            b_setup = evaluate_reversal_setup(
                bar_idx=bar_idx,
                highs=highs,
                lows=lows,
                closes=closes,
                volumes=volumes,
                atr_vals=atr_vals,
                atr_avg_vals=atr_avg_vals,
                sma_fast_vals=sma_fast_vals,
                sma_slow_vals=sma_slow_vals,
                bbw_vals=bbw_vals,
                r_cs=r_cs,
                r2_cs=r2_cs,
                upv_cs=upv_cs,
                dnv_cs=dnv_cs,
                below_cs=below_cs,
                lookback_window=lookback_window,
                mom_window=mom_window,
                base_window=base_window,
                bbw_median_window=bbw_median_window,
                min_down_bars=min_down_bars,
                min_drawdown_pct=min_drawdown_pct,
                min_trough_age=min_trough_age,
                require_positive_mom=require_positive_mom,
                require_sma50_reclaim=require_sma50_reclaim,
                splits_vals=splits_vals,
                min_cum_split_factor=min_cum_split_factor,
                require_breakout_quality=require_breakout_quality,
                min_breakout_vol_ratio=min_breakout_vol_ratio,
                max_breakout_ext_atr=max_breakout_ext_atr,
                min_stop_dist_pct=min_stop_dist_pct,
                max_stop_dist_pct=max_stop_dist_pct,
                min_stop_atr_mult=min_stop_atr_mult,
            )
            if b_setup is not None:
                # Freeze exact unrounded base bounds and breakout ATR matching evaluate_reversal_setup
                bw_start = bar_idx - int(base_window)
                raw_bh = max(float(highs[k]) for k in range(bw_start, bar_idx) if math.isfinite(float(highs[k])))
                raw_bl = min(float(lows[k]) for k in range(bw_start, bar_idx) if math.isfinite(float(lows[k])))
                raw_atr = float(atr_vals[bar_idx]) if bar_idx < len(atr_vals) else 0.0
                pending = {
                    "b_idx": bar_idx,
                    "b_date": day_i64_to_str(int(dates_d[bar_idx])),
                    "base_high": raw_bh,
                    "base_low": round(raw_bl, 2),
                    "base_mid": 0.5 * (raw_bh + raw_bl),
                    "b_atr": raw_atr if (math.isfinite(raw_atr) and raw_atr > 0.0) else 0.0,
                    "b_close": float(b_setup["close"]),
                    "dipped": False,
                    "red_test": False,
                    "setup": b_setup,
                }
    return out


def _price_regime_allows(close_series: pd.Series | None, target_day_i64: int, mode: str) -> bool:
    raw_mode = str(mode or "").strip().lower()
    if raw_mode in {"", "off"}:
        return True
    if close_series is None or len(close_series) == 0:
        return True
    vals = close_series.to_numpy(dtype=float)
    dates_d = series_to_day_i64(close_series.index)
    if raw_mode == "sma50":
        return spy_sma_regime_ok(dates_d, vals, target_day_i64, sma_windows=(50,))
    if raw_mode == "sma50_200":
        return spy_sma_regime_ok(dates_d, vals, target_day_i64, sma_windows=(50, 200))
    return spy_sma_regime_ok(dates_d, vals, target_day_i64, sma_windows=(200,))


def _spy_regime_allows(bench_close: pd.Series | None, target_day_i64: int, cfg: Any) -> bool:
    raw_mode = str(getattr(cfg, "spy_regime_mode", "") or "").strip().lower()
    if not raw_mode:
        raw_mode = "sma200" if bool(getattr(cfg, "use_spy_regime", False)) else "off"
    elif bool(getattr(cfg, "use_spy_regime", False)) and raw_mode == "sma50":
        # Preserve legacy callers that explicitly toggle use_spy_regime=True on config clone
        raw_mode = "sma200"
    return _price_regime_allows(bench_close, target_day_i64, raw_mode)


class ReversalBreakoutStrategy(BaseStrategy):
    """
    Daily 1D **Downtrend → Volatility-Contraction No-New-Lows Base → Breakout**:
    sustained prior downtrend (`>= 40` death-cross bars & `>= 20%` peak→trough
    decline), no new 1Y low for `>= 30` bars, two-scale volatility squeeze
    (`BBW20 <= 126d median` and `ATR14 < ATR252`), breakout above the 20-day
    base ceiling, `SMA200`, and rising `SMA50` with positive 6M recovery drift,
    positive excess RS vs `SPY`, and anti-chase extension guard (`<= 2.5× ATR14`),
    ranked cross-sectionally by equal-weight **`turnaround_lead_score`** +
    **`sector_rs_pct`** (when available), with causal reverse-split zombie filter,
    ATR-floored stops, `SPY > SMA50 & SMA200` dual regime, open-heat cap (`12%`)
    & drawdown throttle (`0.5×` risk at `>= 15%` DD), anti-churn guards (1 entry/day,
    2/canonical sector ETF, 40-bar stopout cooldown), net `+2.5R` breakeven lock +
    post-BE hybrid `4.0× ATR14` Chandelier & ZigZag swing-low trail, `90`-bar
    dead-money time stop, and regime-gated `QQQ` sweep (`>= $10,000` minimum,
    defensive exit to cash after 5 closes below `SMA200`).
    """

    name = "reversal_breakout"
    timeframe = "daily"
    universe_scope = "all"
    description = (
        "Downtrend -> No-New-Lows Squeeze Base -> Quality Breakout (rising SMA50 & SMA200 reclaim, "
        "upper-half close, vol >=1.1x, ext <=2.5x ATR, ATR-floor stop >=1.5x, positive excess-RS vs SPY, "
        "sector-RS rank, reverse-split guard, SMA50+200 regime, 12% heat cap & DD throttle, 1 entry/day, "
        "2/canonical sector, 40b cooldown, net BE@+2.5R + post-BE 4x Chandelier/ZigZag + 90b dead-money stop, "
        "SMA200-gated $10k QQQ sweep)."
    )

    def prepare_config(
        self,
        timeframe: str | None = None,
        max_tickers: int | None = None,
    ) -> ReversalBreakoutConfig:
        self.enforce_timeframe(timeframe)
        cfg = ReversalBreakoutConfig.from_env(timeframe="daily")
        if max_tickers is not None:
            return ReversalBreakoutConfig(**{**cfg.__dict__, "max_tickers": int(max_tickers)})
        return cfg

    def min_history_bars(self, cfg: Any) -> int:
        return int(getattr(cfg, "min_strategy_bars", 254))

    def max_positions(self, cfg: Any) -> int:
        return int(getattr(cfg, "max_open_positions", 10))

    def max_position_weight(self, cfg: Any) -> float:
        return float(getattr(cfg, "max_pos_weight", 0.10))

    def max_entries_per_session(self, cfg: Any) -> int | None:
        v = int(getattr(cfg, "max_entries_per_day", 1))
        return v if v > 0 else None

    def max_positions_per_sector(self, cfg: Any) -> int | None:
        v = int(getattr(cfg, "max_per_sector", 2))
        return v if v > 0 else None

    def stopout_cooldown_bars(self, cfg: Any) -> int:
        return max(0, int(getattr(cfg, "stopout_cooldown", 40)))

    def entry_risk_pct(self, cand: dict[str, Any], cfg: Any) -> float:
        return float(getattr(cfg, "risk_per_trade", 0.02))

    def position_risk_multiplier(
        self,
        open_positions: list[dict[str, Any]],
        equity: float,
        peak_equity: float,
        cfg: Any,
    ) -> float:
        if equity <= 0.0:
            return 0.0
        dd_mult = 1.0
        dd_thr = float(getattr(cfg, "dd_throttle_pct", 0.15))
        if dd_thr > 0.0 and peak_equity > 0.0:
            cur_dd = (peak_equity - equity) / peak_equity
            if cur_dd >= dd_thr:
                dd_mult = max(0.1, min(1.0, float(getattr(cfg, "dd_risk_scale", 0.5))))

        max_heat = float(getattr(cfg, "max_portfolio_heat_pct", 0.12))
        if max_heat <= 0.0:
            return dd_mult
        base_risk = max(1e-6, float(getattr(cfg, "risk_per_trade", 0.02)))
        open_risk_usd = 0.0
        for p in open_positions:
            if p.get("is_cash_sweep"):
                continue
            shares = int(p.get("shares", 0) or 0)
            entry_px = float(p.get("entry_price", 0.0) or 0.0)
            stop_px = float(p.get("current_stop", p.get("initial_stop", 0.0)) or 0.0)
            # Positions trailed to/above entry carry zero capital-at-risk ("free roll")
            if shares > 0 and entry_px > stop_px > 0.0:
                open_risk_usd += (entry_px - stop_px) * shares
        open_heat_pct = open_risk_usd / equity
        rem_heat_pct = max_heat - open_heat_pct
        if rem_heat_pct <= 0.0:
            return 0.0
        heat_mult = rem_heat_pct / base_risk
        return max(0.0, min(dd_mult, heat_mult))

    def entry_notional_pct(self, cand: dict[str, Any], cfg: Any) -> float | None:
        return None

    def cash_sweep_ticker(self, cfg: Any) -> str | None:
        return getattr(cfg, "cash_sweep_symbol", None)

    def min_cash_sweep_usd(self, cfg: Any) -> float:
        return max(0.0, float(getattr(cfg, "min_cash_sweep_usd", 10_000.0)))

    def cash_sweep_regime_ok(
        self,
        cfg: Any,
        bench_close: pd.Series | None,
        sweep_close: pd.Series | None,
        session_day_i64: int,
    ) -> bool:
        mode = str(getattr(cfg, "sweep_regime_mode", "sma200") or "sma200").strip().lower()
        if mode in {"", "off"}:
            return True
        ref_ser = sweep_close if (sweep_close is not None and len(sweep_close) > 0) else bench_close
        return _price_regime_allows(ref_ser, session_day_i64, mode)

    def should_exit_cash_sweep(
        self,
        pos: dict[str, Any],
        cfg: Any,
        bench_close: pd.Series | None,
        sweep_close: pd.Series | None,
        session_day_i64: int,
    ) -> tuple[bool, str]:
        if not bool(getattr(cfg, "sweep_exit_to_cash", True)):
            return False, ""
        mode = str(getattr(cfg, "sweep_regime_mode", "sma200") or "sma200").strip().lower()
        if mode in {"", "off"}:
            return False, ""
        ok = self.cash_sweep_regime_ok(cfg, bench_close, sweep_close, session_day_i64)
        if ok:
            pos["sweep_below_regime_streak"] = 0
            return False, ""
        streak = int(pos.get("sweep_below_regime_streak", 0) or 0) + 1
        pos["sweep_below_regime_streak"] = streak
        confirm_n = max(1, int(getattr(cfg, "sweep_exit_confirm_bars", 5)))
        if streak >= confirm_n:
            return True, "CASH_SWEEP_REGIME_EXIT"
        return False, ""

    def accept_candidate(self, cand: dict[str, Any], cfg: Any) -> tuple[bool, str]:
        stop_px = float(cand.get("initial_stop", 0.0))
        close_px = float(cand.get("close", 0.0))
        if not (math.isfinite(stop_px) and math.isfinite(close_px) and 0.0 < stop_px < close_px):
            return False, "invalid stop/close relationship"
        dist = (close_px - stop_px) / close_px
        lo_d = float(getattr(cfg, "min_stop_dist_pct", 0.01))
        hi_d = float(getattr(cfg, "max_stop_dist_pct", 0.45))
        if dist < lo_d or dist > hi_d:
            return False, f"stop distance out of bounds ({dist * 100.0:.1f}%)"
        return True, ""

    def rank_key(self, cand: dict[str, Any]) -> tuple[Any, ...]:
        lead = cand.get("turnaround_lead_score")
        if lead is None:
            ret_pct = float(cand.get("ret_126_pct", 0.0)) / 100.0
            n52 = float(cand.get("near_52w_high", 0.0))
            lead = ret_pct * n52
        return (
            -float(lead),
            -float(cand.get("accum_ratio", -1e9)),
            str(cand.get("ticker", "")),
        )

    def rank_candidates(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Rank qualifying breakouts cross-sectionally:
          - When `sector_rs_pct` is available on at least two candidates (live/backtest
            with SPDR sector ETFs), use an equal-weight ordinal rank sum of
            **`turnaround_lead_score`** (`excess_ret_126 × near_52w`) and
            **`sector_rs_pct`** (tie-broken by `rank_key`), favoring leading stocks
            in recovering/outperforming sectors without arbitrary weights or buyout-pin
            `accum_ratio` distortion.
          - Otherwise fall back to `rank_key` descending.
        """
        if len(candidates) <= 1:
            return list(candidates)
        has_sector_rs = sum(
            1
            for c in candidates
            if c.get("sector_rs_pct") is not None and math.isfinite(float(c["sector_rs_pct"]))
        )
        if has_sector_rs < 2 or not bool(getattr(self, "_use_sector_rs_rank", True)):
            return sorted(candidates, key=self.rank_key)

        by_lead = sorted(
            range(len(candidates)),
            key=lambda i: self.rank_key(candidates[i]),
        )
        lead_rank = {idx: r for r, idx in enumerate(by_lead)}

        by_sec = sorted(
            range(len(candidates)),
            key=lambda i: (
                0 if (candidates[i].get("sector_rs_pct") is not None and math.isfinite(float(candidates[i]["sector_rs_pct"]))) else 1,
                -(float(candidates[i]["sector_rs_pct"]) if (candidates[i].get("sector_rs_pct") is not None and math.isfinite(float(candidates[i]["sector_rs_pct"]))) else -1e9),
                lead_rank[i],
            ),
        )
        sec_rank = {idx: r for r, idx in enumerate(by_sec)}

        ordered = sorted(
            range(len(candidates)),
            key=lambda i: (lead_rank[i] + sec_rank[i], lead_rank[i]),
        )
        return [candidates[i] for i in ordered]

    def _build_candidate(
        self,
        setup: dict[str, Any],
        dates_d: np.ndarray,
        dollar_volume: float,
        sector: str,
        sector_rs_pct: float | None,
    ) -> dict[str, Any]:
        bar_idx = int(setup["bar_idx"])
        cand: dict[str, Any] = {
            "date": pd.Timestamp(day_i64_to_str(int(dates_d[bar_idx]))),
            "close": float(setup["close"]),
            "volume": float(setup["volume"]),
            "initial_stop": float(setup["initial_stop"]),
            "consol_low": float(setup["consol_low"]),
            "consol_high": float(setup["consol_high"]),
            "signal_high": float(setup["signal_high"]),
            "dollar_volume": float(dollar_volume),
            "conviction": float(setup["conviction"]),
            "potential": float(setup["potential"]),
            "headroom_r": float(setup["headroom_r"]),
            "sector": sector or "Unknown",
            "sector_rs_pct": sector_rs_pct,
            "is_recovery_base": True,
            "cleanliness_score": float(setup["cleanliness_score"]),
            "pattern_type": str(setup["pattern_type"]),
            "sma50": float(setup["sma50"]),
            "sma200": float(setup["sma200"]),
            "atr14": float(setup["atr14"]),
            "atr252": float(setup["atr252"]),
            "contraction_ratio": float(setup["contraction_ratio"]),
            "bbw_prev": float(setup["bbw_prev"]),
            "bbw_median": float(setup["bbw_median"]),
            "down_bars_1y": int(setup["down_bars_1y"]),
            "prior_drawdown_pct": float(setup["prior_drawdown_pct"]),
            "trough_age": int(setup["trough_age"]),
            "trough_low": float(setup["trough_low"]),
            "ret_126_pct": float(setup["ret_126_pct"]),
            "rs_126_sharpe": float(setup["rs_126_sharpe"]),
            "near_52w_high": float(setup["near_52w_high"]),
            "turnaround_score": float(setup["turnaround_score"]),
            "turnaround_lead_score": float(setup["turnaround_lead_score"]),
            "accum_ratio": float(setup["accum_ratio"]),
            "stop_distance_pct": float(setup["stop_distance_pct"]),
            "vol_ratio": float(setup["vol_ratio"]),
        }
        if "breakout_date" in setup:
            cand["breakout_date"] = str(setup["breakout_date"])
        if "retest_bars" in setup:
            cand["retest_bars"] = int(setup["retest_bars"])
        if "spy_ret_126_pct" in setup:
            cand["spy_ret_126_pct"] = float(setup["spy_ret_126_pct"])
        if "excess_ret_126_pct" in setup:
            cand["excess_ret_126_pct"] = float(setup["excess_ret_126_pct"])
        return cand

    def _apply_excess_rs(
        self,
        setup: dict[str, Any],
        target_day_i64: int,
        bench_close: pd.Series | None,
        cfg: Any,
    ) -> dict[str, Any]:
        if not bool(getattr(cfg, "use_excess_rs", True)) or bench_close is None or len(bench_close) == 0:
            return setup
        vals = bench_close.to_numpy(dtype=float)
        b_dates_d = series_to_day_i64(bench_close.index)
        mom_w = int(getattr(cfg, "mom_window", 126))
        spy_ret = spy_return_at(b_dates_d, vals, target_day_i64, mom_w)
        if spy_ret is None:
            return setup
        stock_ret = float(setup.get("ret_126_pct", 0.0)) / 100.0
        excess_ret = stock_ret - float(spy_ret)
        near_52w = float(setup.get("near_52w_high", 0.0))
        lead_score = excess_ret * near_52w
        enriched = dict(setup)
        enriched["spy_ret_126_pct"] = round(float(spy_ret) * 100.0, 2)
        enriched["excess_ret_126_pct"] = round(excess_ret * 100.0, 2)
        enriched["turnaround_lead_score"] = round(lead_score, 6)
        enriched["conviction"] = round(lead_score * 100.0, 2)
        return enriched

    def precompute_history(
        self,
        df: pd.DataFrame,
        as_of_day: pd.Timestamp,
        cfg: Any,
    ) -> dict[str, Any] | None:
        if df is None or df.empty:
            return None
        tk_attr = str(df.attrs.get("ticker", "") or "").upper().strip()
        if tk_attr in NON_EQUITY_EXCLUSIONS:
            return None
        work = prepare_ohlcv_df(df, as_of_day)
        min_bars = self.min_history_bars(cfg)
        if len(work) < min_bars:
            return None

        arrays = work.attrs["_ohlc_arrays"]
        highs = arrays["high"]
        lows = arrays["low"]
        closes = arrays["close"]
        vols = arrays["volume"]
        if float(np.max(closes)) < self.min_price(cfg):
            return None
        min_dv = self.min_dollar_vol(cfg) * self.liquidity_scale(cfg)
        if float(np.max(closes * vols)) < min_dv:
            return None

        dates_d = series_to_day_i64(work["Date"])
        sma_fast_w = int(getattr(cfg, "sma_fast_window", 50))
        sma_slow_w = int(getattr(cfg, "sma_slow_window", 200))
        lookback_w = int(getattr(cfg, "lookback_window", 252))
        mom_w = int(getattr(cfg, "mom_window", 126))
        base_w = int(getattr(cfg, "base_window", 20))
        bbw_med_w = int(getattr(cfg, "bbw_median_window", 126))
        atr_p = int(getattr(cfg, "atr_period", 14))
        atr_avg_w = int(getattr(cfg, "atr_avg_window", 252))
        trail_mult = float(getattr(cfg, "trail_atr_mult", 4.0))

        atr_vals = compute_atr(highs, lows, closes, period=atr_p)
        atr_avg_vals = compute_sma(atr_vals, window=atr_avg_w)
        sma_fast_vals = compute_sma(closes, window=sma_fast_w)
        sma_slow_vals = compute_sma(closes, window=sma_slow_w)
        bbw_vals = compute_bb_width(closes, window=base_w)
        r_cs, r2_cs, upv_cs, dnv_cs, below_cs = _build_prefix_arrays(
            closes, vols, sma_fast_vals, sma_slow_vals
        )
        zigzag_pivots = compute_zigzag_pivots(
            highs, lows, closes, atr_vals, dates_d=dates_d, mult=trail_mult
        )

        dv = closes * vols
        dv_cs = np.empty(len(dv) + 1, dtype=float)
        dv_cs[0] = 0.0
        np.cumsum(dv, out=dv_cs[1:])

        min_px = self.min_price(cfg)
        start_idx = max(min_bars - 1, lookback_w, mom_w, base_w, bbw_med_w)
        entry_mode = str(getattr(cfg, "entry_mode", "breakout") or "breakout").strip().lower()

        if entry_mode == "retest":
            breakouts = scan_retest_setups(
                start_idx=start_idx,
                end_idx=len(closes) - 1,
                dates_d=dates_d,
                highs=highs,
                lows=lows,
                closes=closes,
                volumes=vols,
                atr_vals=atr_vals,
                atr_avg_vals=atr_avg_vals,
                sma_fast_vals=sma_fast_vals,
                sma_slow_vals=sma_slow_vals,
                bbw_vals=bbw_vals,
                r_cs=r_cs,
                r2_cs=r2_cs,
                upv_cs=upv_cs,
                dnv_cs=dnv_cs,
                below_cs=below_cs,
                dv_cs=dv_cs,
                min_price=min_px,
                min_dv=min_dv,
                retest_window=int(getattr(cfg, "retest_window", 15)),
                lookback_window=lookback_w,
                mom_window=mom_w,
                base_window=base_w,
                bbw_median_window=bbw_med_w,
                min_down_bars=int(getattr(cfg, "min_down_bars", 40)),
                min_drawdown_pct=float(getattr(cfg, "min_drawdown_pct", 0.20)),
                min_trough_age=int(getattr(cfg, "min_trough_age", 30)),
                require_positive_mom=bool(getattr(cfg, "require_positive_mom", True)),
                require_sma50_reclaim=bool(getattr(cfg, "require_sma50_reclaim", True)),
                splits_vals=arrays.get("splits"),
                min_cum_split_factor=float(getattr(cfg, "min_cum_split_factor", 0.05)),
                require_breakout_quality=bool(getattr(cfg, "require_breakout_quality", True)),
                min_breakout_vol_ratio=float(getattr(cfg, "min_breakout_vol_ratio", 1.1)),
                max_breakout_ext_atr=float(getattr(cfg, "max_breakout_ext_atr", 2.5)),
                min_stop_dist_pct=float(getattr(cfg, "min_stop_dist_pct", 0.01)),
                max_stop_dist_pct=float(getattr(cfg, "max_stop_dist_pct", 0.45)),
                min_stop_atr_mult=float(getattr(cfg, "min_stop_atr_mult", 1.5)),
            )
        else:
            breakouts = {}
            for bar_idx in range(start_idx, len(closes)):
                if float(vols[bar_idx]) <= 0.0 or float(closes[bar_idx]) < min_px:
                    continue
                win_start = max(0, bar_idx - 19)
                dv20 = float(dv_cs[bar_idx + 1] - dv_cs[win_start]) / float(bar_idx + 1 - win_start)
                if dv20 < min_dv:
                    continue
                setup = evaluate_reversal_setup(
                    bar_idx=bar_idx,
                    highs=highs,
                    lows=lows,
                    closes=closes,
                    volumes=vols,
                    atr_vals=atr_vals,
                    atr_avg_vals=atr_avg_vals,
                    sma_fast_vals=sma_fast_vals,
                    sma_slow_vals=sma_slow_vals,
                    bbw_vals=bbw_vals,
                    r_cs=r_cs,
                    r2_cs=r2_cs,
                    upv_cs=upv_cs,
                    dnv_cs=dnv_cs,
                    below_cs=below_cs,
                    lookback_window=lookback_w,
                    mom_window=mom_w,
                    base_window=base_w,
                    bbw_median_window=bbw_med_w,
                    min_down_bars=int(getattr(cfg, "min_down_bars", 40)),
                    min_drawdown_pct=float(getattr(cfg, "min_drawdown_pct", 0.20)),
                    min_trough_age=int(getattr(cfg, "min_trough_age", 30)),
                    require_positive_mom=bool(getattr(cfg, "require_positive_mom", True)),
                    require_sma50_reclaim=bool(getattr(cfg, "require_sma50_reclaim", True)),
                    splits_vals=arrays.get("splits"),
                    min_cum_split_factor=float(getattr(cfg, "min_cum_split_factor", 0.05)),
                    require_breakout_quality=bool(getattr(cfg, "require_breakout_quality", True)),
                    min_breakout_vol_ratio=float(getattr(cfg, "min_breakout_vol_ratio", 1.1)),
                    max_breakout_ext_atr=float(getattr(cfg, "max_breakout_ext_atr", 2.5)),
                    min_stop_dist_pct=float(getattr(cfg, "min_stop_dist_pct", 0.01)),
                    max_stop_dist_pct=float(getattr(cfg, "max_stop_dist_pct", 0.45)),
                    min_stop_atr_mult=float(getattr(cfg, "min_stop_atr_mult", 1.5)),
                )
                if setup is not None:
                    setup["dollar_volume"] = dv20
                    breakouts[bar_idx] = setup

        out: dict[str, Any] = {
            "work": work,
            "arrays": arrays,
            "dates_d": dates_d,
            "atr_vals": atr_vals,
            "sma200_vals": sma_slow_vals,
            "zigzag_pivots": zigzag_pivots,
            "breakouts": breakouts,
        }
        if tk_attr:
            out["ticker"] = tk_attr
        return out

    def evaluate_precomputed_entry(
        self,
        precomp: dict[str, Any],
        bar_idx: int,
        cfg: Any,
        bench_close: pd.Series | None = None,
        sector: str = "",
        sector_rs_pct: float | None = None,
        is_backtest: bool = True,
    ) -> dict[str, Any] | None:
        bmap = precomp.get("breakouts")
        if not bmap:
            return None
        setup = bmap.get(bar_idx)
        if setup is None:
            return None
        dates_d = precomp["dates_d"]
        target_d = int(dates_d[bar_idx])
        if not _spy_regime_allows(bench_close, target_d, cfg):
            return None
        setup = self._apply_excess_rs(setup, target_d, bench_close, cfg)
        if (
            bool(getattr(cfg, "require_excess_rs_positive", True))
            and "excess_ret_126_pct" in setup
            and float(setup["excess_ret_126_pct"]) <= 0.0
        ):
            return None
        return self._build_candidate(
            setup=setup,
            dates_d=dates_d,
            dollar_volume=float(setup.get("dollar_volume", 0.0)),
            sector=sector,
            sector_rs_pct=sector_rs_pct,
        )

    def evaluate_entry(
        self,
        df: pd.DataFrame,
        as_of_day: pd.Timestamp,
        cfg: Any,
        bench_close: pd.Series | None = None,
        sector: str = "",
        sector_rs_pct: float | None = None,
        is_backtest: bool = False,
        pre_cleaned: bool = False,
    ) -> dict[str, Any]:
        if df is None or df.empty:
            return {"date": None}
        tk_attr = str(df.attrs.get("ticker", "") or "").upper().strip()
        if tk_attr in NON_EQUITY_EXCLUSIONS:
            return {"date": None}
        work = df if pre_cleaned else prepare_ohlcv_df(df, as_of_day)
        if len(work) < self.min_history_bars(cfg):
            return {"date": None}
        arrays = work.attrs.get("_ohlc_arrays")
        if arrays is None:
            work = prepare_ohlcv_df(work, as_of_day)
            arrays = work.attrs["_ohlc_arrays"]
        highs = arrays["high"]
        lows = arrays["low"]
        closes = arrays["close"]
        vols = arrays["volume"]
        bar_idx = len(closes) - 1
        if float(vols[bar_idx]) <= 0.0 or float(closes[bar_idx]) < self.min_price(cfg):
            return {"date": None}
        win_start = max(0, bar_idx - 19)
        dv20 = float(np.mean(closes[win_start:bar_idx + 1] * vols[win_start:bar_idx + 1]))
        if dv20 < self.min_dollar_vol(cfg) * self.liquidity_scale(cfg):
            return {"date": None}

        dates_d = series_to_day_i64(work["Date"])
        if not _spy_regime_allows(bench_close, int(dates_d[bar_idx]), cfg):
            return {"date": None}

        base_w = int(getattr(cfg, "base_window", 20))
        atr_vals = compute_atr(highs, lows, closes, period=int(getattr(cfg, "atr_period", 14)))
        atr_avg_vals = compute_sma(atr_vals, window=int(getattr(cfg, "atr_avg_window", 252)))
        sma_fast_vals = compute_sma(closes, window=int(getattr(cfg, "sma_fast_window", 50)))
        sma_slow_vals = compute_sma(closes, window=int(getattr(cfg, "sma_slow_window", 200)))
        bbw_vals = compute_bb_width(closes, window=base_w)
        r_cs, r2_cs, upv_cs, dnv_cs, below_cs = _build_prefix_arrays(
            closes, vols, sma_fast_vals, sma_slow_vals
        )
        entry_mode = str(getattr(cfg, "entry_mode", "breakout") or "breakout").strip().lower()
        if entry_mode == "retest":
            retest_w = max(2, int(getattr(cfg, "retest_window", 15)))
            lookback_w = int(getattr(cfg, "lookback_window", 252))
            mom_w = int(getattr(cfg, "mom_window", 126))
            bbw_med_w = int(getattr(cfg, "bbw_median_window", 126))
            min_start = max(self.min_history_bars(cfg) - 1, lookback_w, mom_w, base_w, bbw_med_w)
            scan_start = max(min_start, bar_idx - 2 * retest_w)
            found = scan_retest_setups(
                start_idx=scan_start,
                end_idx=bar_idx,
                dates_d=dates_d,
                highs=highs,
                lows=lows,
                closes=closes,
                volumes=vols,
                atr_vals=atr_vals,
                atr_avg_vals=atr_avg_vals,
                sma_fast_vals=sma_fast_vals,
                sma_slow_vals=sma_slow_vals,
                bbw_vals=bbw_vals,
                r_cs=r_cs,
                r2_cs=r2_cs,
                upv_cs=upv_cs,
                dnv_cs=dnv_cs,
                below_cs=below_cs,
                min_price=self.min_price(cfg),
                min_dv=self.min_dollar_vol(cfg) * self.liquidity_scale(cfg),
                retest_window=retest_w,
                lookback_window=lookback_w,
                mom_window=mom_w,
                base_window=base_w,
                bbw_median_window=bbw_med_w,
                min_down_bars=int(getattr(cfg, "min_down_bars", 40)),
                min_drawdown_pct=float(getattr(cfg, "min_drawdown_pct", 0.20)),
                min_trough_age=int(getattr(cfg, "min_trough_age", 30)),
                require_positive_mom=bool(getattr(cfg, "require_positive_mom", True)),
                require_sma50_reclaim=bool(getattr(cfg, "require_sma50_reclaim", True)),
                splits_vals=arrays.get("splits"),
                min_cum_split_factor=float(getattr(cfg, "min_cum_split_factor", 0.05)),
                require_breakout_quality=bool(getattr(cfg, "require_breakout_quality", True)),
                min_breakout_vol_ratio=float(getattr(cfg, "min_breakout_vol_ratio", 1.1)),
                max_breakout_ext_atr=float(getattr(cfg, "max_breakout_ext_atr", 2.5)),
                min_stop_dist_pct=float(getattr(cfg, "min_stop_dist_pct", 0.01)),
                max_stop_dist_pct=float(getattr(cfg, "max_stop_dist_pct", 0.45)),
                min_stop_atr_mult=float(getattr(cfg, "min_stop_atr_mult", 1.5)),
            )
            setup = found.get(bar_idx)
        else:
            setup = evaluate_reversal_setup(
                bar_idx=bar_idx,
                highs=highs,
                lows=lows,
                closes=closes,
                volumes=vols,
                atr_vals=atr_vals,
                atr_avg_vals=atr_avg_vals,
                sma_fast_vals=sma_fast_vals,
                sma_slow_vals=sma_slow_vals,
                bbw_vals=bbw_vals,
                r_cs=r_cs,
                r2_cs=r2_cs,
                upv_cs=upv_cs,
                dnv_cs=dnv_cs,
                below_cs=below_cs,
                lookback_window=int(getattr(cfg, "lookback_window", 252)),
                mom_window=int(getattr(cfg, "mom_window", 126)),
                base_window=base_w,
                bbw_median_window=int(getattr(cfg, "bbw_median_window", 126)),
                min_down_bars=int(getattr(cfg, "min_down_bars", 40)),
                min_drawdown_pct=float(getattr(cfg, "min_drawdown_pct", 0.20)),
                min_trough_age=int(getattr(cfg, "min_trough_age", 30)),
                require_positive_mom=bool(getattr(cfg, "require_positive_mom", True)),
                require_sma50_reclaim=bool(getattr(cfg, "require_sma50_reclaim", True)),
                splits_vals=arrays.get("splits"),
                min_cum_split_factor=float(getattr(cfg, "min_cum_split_factor", 0.05)),
                require_breakout_quality=bool(getattr(cfg, "require_breakout_quality", True)),
                min_breakout_vol_ratio=float(getattr(cfg, "min_breakout_vol_ratio", 1.1)),
                max_breakout_ext_atr=float(getattr(cfg, "max_breakout_ext_atr", 2.5)),
                min_stop_dist_pct=float(getattr(cfg, "min_stop_dist_pct", 0.01)),
                max_stop_dist_pct=float(getattr(cfg, "max_stop_dist_pct", 0.45)),
                min_stop_atr_mult=float(getattr(cfg, "min_stop_atr_mult", 1.5)),
            )
        if setup is None:
            return {"date": None}

        setup = self._apply_excess_rs(setup, int(dates_d[bar_idx]), bench_close, cfg)
        if (
            bool(getattr(cfg, "require_excess_rs_positive", True))
            and "excess_ret_126_pct" in setup
            and float(setup["excess_ret_126_pct"]) <= 0.0
        ):
            return {"date": None}
        return self._build_candidate(
            setup=setup,
            dates_d=dates_d,
            dollar_volume=dv20,
            sector=sector,
            sector_rs_pct=sector_rs_pct,
        )

    def init_position_fields(self, cand: dict[str, Any], session_str: str) -> dict[str, Any]:
        fields = super().init_position_fields(cand, session_str)
        fields.update({
            "pattern_type": str(cand.get("pattern_type", "REVERSAL_SQUEEZE_BASE")),
            "turnaround_score": round(float(cand.get("turnaround_score", 0.0)), 6),
            "turnaround_lead_score": round(float(cand.get("turnaround_lead_score", 0.0)), 6),
            "rs_126_sharpe": round(float(cand.get("rs_126_sharpe", 0.0)), 4),
            "near_52w_high": round(float(cand.get("near_52w_high", 0.0)), 4),
            "accum_ratio": round(float(cand.get("accum_ratio", 0.0)), 4),
            "contraction_ratio": round(float(cand.get("contraction_ratio", 0.0)), 4),
            "prior_drawdown_pct": round(float(cand.get("prior_drawdown_pct", 0.0)), 2),
            "down_bars_1y": int(cand.get("down_bars_1y", 0)),
            "trough_age": int(cand.get("trough_age", 0)),
            "sma200": round(float(cand.get("sma200", 0.0)), 2),
            "atr14": round(float(cand.get("atr14", 0.0)), 4),
            "stop_distance_pct": round(float(cand.get("stop_distance_pct", 0.0)), 2),
        })
        if "breakout_date" in cand:
            fields["breakout_date"] = str(cand["breakout_date"])
        if "retest_bars" in cand:
            fields["retest_bars"] = int(cand["retest_bars"])
        if "spy_ret_126_pct" in cand:
            fields["spy_ret_126_pct"] = float(cand["spy_ret_126_pct"])
        if "excess_ret_126_pct" in cand:
            fields["excess_ret_126_pct"] = float(cand["excess_ret_126_pct"])
        if "consol_low" in cand:
            fields["consol_low"] = round(float(cand["consol_low"]), 2)
        fields["peak_close"] = round(float(cand.get("close", 0.0)), 2)
        fields["below_base_mid_streak"] = 0
        return fields

    def update_trailing_stop(
        self,
        pos: dict[str, Any],
        bars_df: pd.DataFrame,
        as_of_day: pd.Timestamp,
        cfg: Any,
        precomputed: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """
        Causal `4.0× ATR14` ZigZag higher-swing-low trailing stop, `+3.0R`
        breakeven profit-lock (`RB_BREAKEVEN_LOCK_R`), and `90`-bar dead-money
        time stop (`RB_DEAD_MONEY_BARS`):
        1. If held `>= dead_money_bars` sessions and `close <= entry_price`,
           return a close-of-bar exit so stalled names free their slot.
        2. If close reaches `>= +be_lock_r` above entry, treat breakeven
           (`entry_price`) as a candidate stop floor.
        3. Also evaluate newly confirmed ZigZag swing lows strictly above
           `current_stop` and below current `close`, keeping whichever valid
           stop candidate is highest.
        """
        as_of_str = as_of_day.strftime("%Y-%m-%d")
        as_of_i64 = to_day_i64(as_of_str)
        entry_str = str(pos.get("entry_date") or "").strip()
        entry_i64 = to_day_i64(entry_str) if entry_str else -1
        entry_px = float(pos.get("entry_price", 0.0))
        init_stop = float(pos.get("initial_stop", 0.0))
        current_stop = float(pos.get("current_stop", init_stop))
        entry_atr14 = float(pos.get("atr14", 0.0) or 0.0)
        consol_high = float(pos.get("consol_high", 0.0) or 0.0)
        consol_low = float(pos.get("consol_low", init_stop) or init_stop)
        trail_mult = float(getattr(cfg, "trail_atr_mult", 4.0))
        chan_mult = max(0.0, float(getattr(cfg, "chandelier_atr_mult", 4.0)))
        be_lock_r = max(0.0, float(getattr(cfg, "be_lock_r", 2.5)))
        be_buffer_pct = max(0.0, float(getattr(cfg, "be_lock_buffer_pct", 0.0025)))
        be_risk_atr_cap = max(0.0, float(getattr(cfg, "be_risk_atr_cap", 2.5)))
        struct_stop_on = bool(getattr(cfg, "structure_stop_mode", False))
        struct_confirm_bars = max(1, int(getattr(cfg, "structure_stop_confirm_bars", 2)))
        dead_money_bars = max(0, int(getattr(cfg, "dead_money_bars", 90)))

        cur_close = float("nan")
        cur_atr14 = entry_atr14
        dates_d = None
        pivots: list[tuple[int, int, float, int]] = []

        if precomputed is not None and precomputed.get("zigzag_pivots") is not None:
            dates_d = precomputed["dates_d"]
            closes = precomputed["arrays"]["close"]
            idx = int(np.searchsorted(dates_d, as_of_i64, side="right")) - 1
            if idx < 0:
                return None
            cur_close = float(closes[idx])
            atr_arr = precomputed.get("atr_vals")
            if atr_arr is not None and idx < len(atr_arr) and math.isfinite(float(atr_arr[idx])) and float(atr_arr[idx]) > 0.0:
                cur_atr14 = float(atr_arr[idx])
            pivots = precomputed["zigzag_pivots"]
        else:
            if bars_df is None or bars_df.empty:
                return None
            work = prepare_ohlcv_df(bars_df, as_of_day)
            if len(work) < 30:
                return None
            arrays = work.attrs["_ohlc_arrays"]
            dates_d = series_to_day_i64(work["Date"])
            cur_close = float(arrays["close"][-1])
            atr_vals = compute_atr(
                arrays["high"], arrays["low"], arrays["close"],
                period=int(getattr(cfg, "atr_period", 14)),
            )
            if atr_vals and math.isfinite(float(atr_vals[-1])) and float(atr_vals[-1]) > 0.0:
                cur_atr14 = float(atr_vals[-1])
            pivots = compute_zigzag_pivots(
                arrays["high"], arrays["low"], arrays["close"],
                atr_vals, dates_d=dates_d, mult=trail_mult,
            )

        if not (math.isfinite(cur_close) and cur_close > 0.0):
            return None

        # Persist causal peak close & base-mid failure streak across sessions
        prev_peak = float(pos.get("peak_close", 0.0) or 0.0)
        peak_close = max(prev_peak, entry_px if math.isfinite(entry_px) and entry_px > 0.0 else 0.0, cur_close)
        prev_streak = max(0, int(pos.get("below_base_mid_streak", 0) or 0))
        base_mid = 0.5 * (consol_high + consol_low) if (consol_high > 0.0 and consol_low > 0.0 and consol_high > consol_low) else 0.0
        below_base_mid = bool(base_mid > 0.0 and math.isfinite(entry_px) and entry_px > 0.0 and cur_close < entry_px and cur_close < base_mid)
        new_streak = (prev_streak + 1) if below_base_mid else 0
        update_fields: dict[str, Any] = {}
        if round(peak_close, 2) > round(prev_peak, 2):
            update_fields["peak_close"] = round(peak_close, 2)
        if new_streak != prev_streak:
            update_fields["below_base_mid_streak"] = new_streak

        # Stage 1: Failed-breakout thesis invalidation (cut broken bases before full -1R stopout)
        if (
            struct_stop_on
            and math.isfinite(entry_px)
            and entry_px > 0.0
            and current_stop < entry_px
            and cur_close < entry_px
        ):
            if consol_low > 0.0 and cur_close < consol_low:
                return {
                    "exit": True,
                    "exit_reason": "FAILED_BREAKOUT_EXIT",
                    **({"update_fields": update_fields} if update_fields else {}),
                }
            if base_mid > 0.0 and new_streak >= struct_confirm_bars:
                return {
                    "exit": True,
                    "exit_reason": "FAILED_BREAKOUT_EXIT",
                    **({"update_fields": update_fields} if update_fields else {}),
                }

        # Stage 4: Opportunity-cost dead-money time stop
        if dead_money_bars > 0 and math.isfinite(entry_px) and entry_px > 0.0 and cur_close <= entry_px:
            bars_held = pos.get("bars_held")
            if bars_held is not None:
                held_n = int(bars_held)
            elif dates_d is not None and entry_i64 >= 0:
                e_pos = int(np.searchsorted(dates_d, entry_i64, side="right"))
                a_pos = int(np.searchsorted(dates_d, as_of_i64, side="right"))
                held_n = max(0, a_pos - e_pos)
            else:
                held_n = 0
            if held_n >= dead_money_bars:
                return {
                    "exit": True,
                    "exit_reason": f"DEAD_MONEY_{dead_money_bars}B",
                    **({"update_fields": update_fields} if update_fields else {}),
                }

        best_stop: float | None = None
        best_reason = ""

        # Stage 2: ATR-normalized net breakeven profit-lock (covers commissions + slippage)
        be_armed = bool(math.isfinite(entry_px) and entry_px > 0.0 and current_stop >= entry_px)
        if (
            be_lock_r > 0.0
            and math.isfinite(entry_px)
            and entry_px > 0.0
            and math.isfinite(init_stop)
            and init_stop > 0.0
            and entry_px > init_stop
        ):
            init_r = entry_px - init_stop
            eff_risk = init_r
            if be_risk_atr_cap > 0.0 and math.isfinite(entry_atr14) and entry_atr14 > 0.0:
                eff_risk = min(init_r, be_risk_atr_cap * entry_atr14)
            eff_gain_r = (cur_close - entry_px) / max(1e-6, eff_risk)
            if eff_gain_r >= be_lock_r:
                be_armed = True
                be_stop = round(entry_px * (1.0 + be_buffer_pct), 2)
                if be_stop > current_stop and be_stop < cur_close:
                    best_stop = be_stop
                    best_reason = f"Net breakeven lock @ ${be_stop:.2f} (+{eff_gain_r:.1f}R)"

        # Stage 3a: Hybrid Chandelier ATR trail once profit-lock is armed (eliminates 81d blind wait)
        if be_armed and chan_mult > 0.0 and math.isfinite(cur_atr14) and cur_atr14 > 0.0:
            chan_stop = round(peak_close - chan_mult * cur_atr14, 2)
            min_floor = round(entry_px * (1.0 + be_buffer_pct), 2) if (math.isfinite(entry_px) and entry_px > 0.0) else 0.0
            if chan_stop >= min_floor and chan_stop > current_stop and chan_stop < cur_close:
                if best_stop is None or chan_stop > best_stop:
                    best_stop = chan_stop
                    best_reason = f"Chandelier {chan_mult:.1f}x ATR @ ${chan_stop:.2f} (peak ${peak_close:.2f})"

        # Stage 3b: Causal ZigZag higher swing low (gated on net breakeven when entry_price > 0
        # so pre-BE swing noise never locks in a negative-R "trailing" loss)
        min_trail_floor = (
            round(entry_px * (1.0 + be_buffer_pct), 2)
            if (math.isfinite(entry_px) and entry_px > 0.0)
            else 0.0
        )
        allow_zz_trail = (not (math.isfinite(entry_px) and entry_px > 0.0)) or be_armed
        if allow_zz_trail:
            for _, conf_d, piv_px, piv_d in (pivots or ()):
                if conf_d > as_of_i64:
                    break
                if entry_i64 >= 0 and conf_d <= entry_i64:
                    continue
                cand_stop = round(float(piv_px), 2)
                if cand_stop >= min_trail_floor and cand_stop > current_stop and cand_stop < cur_close:
                    if best_stop is None or cand_stop > best_stop:
                        best_stop = cand_stop
                        piv_date_str = day_i64_to_str(piv_d)
                        best_reason = f"Higher swing low @ ${best_stop:.2f} ({piv_date_str})"

        if best_stop is None:
            return {"update_fields": update_fields} if update_fields else None

        out_res: dict[str, Any] = {
            "new_stop": best_stop,
            "reason": best_reason,
            "last_range_end_date": as_of_str,
        }
        if update_fields:
            out_res["update_fields"] = update_fields
        return out_res