"""
Reversal Breakout Strategy (`reversal_breakout`, Daily 1D)
==========================================================
Adaptive, strictly causal **Trough-to-Base** reversal strategy (Stage 1 -> Stage 2):

1. **Clear Prior Downtrend (Adaptive Span, `SMA200` only):**
   - Over the trailing 1-year window (`lookback_bars`, default `252`), find the
     actual **trough low** (`trough_idx`) and the **prior peak** (`peak_idx < trough_idx`).
   - Require `SMA200[trough_idx] < SMA200[peak_idx]` (or first valid `SMA200`
     before `trough_idx` during early history warm-up) and
     `close[trough_idx] < SMA200[trough_idx]`.
   - Automatically adapts whether the decline lasted 3 months or 11 months.
2. **Adaptive Stabilization (No Fixed Base Box):**
   - Everything between `trough_idx` and the breakout bar IS the base — works
     for 4-week, 2-month, or 6-month Double Bottoms, Higher Lows, Rounding
     Bases, and flat Stage 1 consolidations.
   - Requires:
     - **No new low** for at least `min_base_bars` (default `45`, ~2 months).
     - **Volatility cooled off and alive:** `ATR14[bar_idx] < ATR14[trough_idx]`,
       calm pre-breakout volatility (`ATR14[bar_idx - 1] / close[bar_idx - 1]`
       between `min_natr_pct` = `0.8%` to skip buyout flatlines and `max_natr_pct`
       = `4.5%` to skip unstable stocks).
     - **No extreme overnight shocks inside the base:** every overnight gap in
       `[trough_idx + 1, bar_idx - 1]` stays within `[-max_base_gap_down_pct,
       +max_base_gap_up_pct]` (defaults `-8%` / `+30%`). Constructive earnings
       gap-up shelves stay allowed; buyout jumps and crash shocks are skipped.
     - **Real pause under a ceiling:** `base_high_idx` (highest high since
       `trough_idx` prior to today) occurred at least `min_pause_bars` (default
       `8`, ~1.5–2 weeks) before the breakout bar so 2-day stalls in V-rallies
       don't trigger.
3. **Breakout Entry & Risk Rules:**
   - **Buy:** First daily close strictly above `base_high`.
   - **Stage 2 Trend Confirmation (Not Over-Extended):** Requires
     `close > SMA200` (`RB_REQUIRE_ABOVE_SMA200=true`), a flattened/rising
     `SMA200` over the last `sma200_slope_bars` (default `20`,
     `RB_REQUIRE_FLAT_SMA200=true`), and pre-breakout price not already
     over-extended above `SMA200` (`close[prev] / SMA200[prev] - 1 <= 0.30`,
     `RB_MAX_EXT_ABOVE_SMA200=0.30`).
   - **Market Regime Filter:** Requires `SPY > SMA200` (`RB_USE_SPY_REGIME=true`)
     so entries pause during bear markets like 2022.
   - **Stop Loss:** Just below the lowest low between `base_high_idx` and the
     breakout bar (tighter higher-low stop if formed, otherwise `trough_low`),
     with a `0.1 × ATR14` buffer.
   - **Stop-Width Cap:** Rejects entries wider than `max_stop_pct` (default
     `0.15` = `15%`) to keep out ultra-volatile speculative crashes.
   - **Sizing & Deployment:** Fixed **1% equity risk/trade**, capped at **`18%`
     max position weight** (so calm bases aren't under-sized), up to **`20` open
     positions**, idle cash swept into **`QQQ`**.
   - **Trailing Stop:** Ratchets strictly upward beneath newly confirmed
     **higher** major `4.0× ATR14` ZigZag swing lows after entry.
   - **Ranking:** Breakout participation (`vol_ratio`).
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
    spy_sma_regime_ok,
)
from strategies.base import BaseStrategy, BaseStrategyConfig
from time_utils import (
    day_i64_to_str,
    prepare_ohlcv_df,
    series_to_day_i64,
    to_day_i64,
    to_naive_market_ts,
)


@dataclass(frozen=True)
class PivotPoint:
    """A confirmed swing high or swing low (strictly visible only at `confirm_idx`)."""

    idx: int
    price: float
    confirm_idx: int
    kind: str  # "LOW" or "HIGH"


@dataclass(frozen=True)
class ReversalBreakoutConfig(BaseStrategyConfig):
    """Configuration for adaptive trough-to-base reversal breakouts."""

    timeframe: str = "daily"
    lookback_bars: int = 252
    min_base_bars: int = 45
    min_pause_bars: int = 8
    zigzag_atr_mult: float = 4.0
    stop_buffer_atr: float = 0.1
    max_stop_pct: float = 0.15
    min_natr_pct: float = 0.008
    max_natr_pct: float = 0.045
    max_base_gap_down_pct: float = 0.08
    max_base_gap_up_pct: float = 0.30
    max_ext_above_sma200: float = 0.30
    require_above_sma200: bool = True
    require_flat_sma200: bool = True
    sma200_slope_bars: int = 20
    risk_per_trade: float = 0.01
    max_pos_weight: float = 0.18
    max_open_positions: int = 20
    cash_sweep_symbol: str | None = "QQQ"
    use_spy_regime: bool = True

    @property
    def min_strategy_bars(self) -> int:
        return max(200, int(self.min_base_bars) + 2)

    @classmethod
    def from_env(cls, timeframe: str | None = None) -> "ReversalBreakoutConfig":
        base = BaseStrategyConfig.from_env(timeframe="daily")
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
            lookback_bars=max(60, int(os.environ.get("RB_LOOKBACK_BARS", 252))),
            min_base_bars=max(5, int(os.environ.get("RB_MIN_BASE_BARS", 45))),
            min_pause_bars=max(2, int(os.environ.get("RB_MIN_PAUSE_BARS", 8))),
            zigzag_atr_mult=float(os.environ.get("RB_ZIGZAG_ATR_MULT", 4.0)),
            stop_buffer_atr=float(os.environ.get("RB_STOP_BUFFER_ATR", 0.1)),
            max_stop_pct=float(os.environ.get("RB_MAX_STOP_PCT", 0.15)),
            min_natr_pct=max(0.0, float(os.environ.get("RB_MIN_NATR_PCT", 0.008))),
            max_natr_pct=float(os.environ.get("RB_MAX_NATR_PCT", 0.045)),
            max_base_gap_down_pct=float(os.environ.get("RB_MAX_BASE_GAP_DOWN_PCT", 0.08)),
            max_base_gap_up_pct=float(os.environ.get("RB_MAX_BASE_GAP_UP_PCT", 0.30)),
            max_ext_above_sma200=float(os.environ.get("RB_MAX_EXT_ABOVE_SMA200", 0.30)),
            require_above_sma200=resolve_bool_override("RB_REQUIRE_ABOVE_SMA200", True),
            require_flat_sma200=resolve_bool_override("RB_REQUIRE_FLAT_SMA200", True),
            sma200_slope_bars=max(5, int(os.environ.get("RB_SMA200_SLOPE_BARS", 20))),
            risk_per_trade=float(os.environ.get("RB_RISK_PER_TRADE", 0.01)),
            max_pos_weight=max(0.01, float(os.environ.get("RB_MAX_POSITION_WEIGHT", 0.18))),
            max_open_positions=int(os.environ.get("RB_MAX_POSITIONS", 20)),
            cash_sweep_symbol=resolve_cash_sweep_ticker(default="QQQ"),
            use_spy_regime=resolve_bool_override("RB_USE_SPY_REGIME", True),
        )


def compute_atr14(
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


def compute_sma(values: Sequence[float], window: int) -> list[float]:
    """Causal simple moving average."""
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


def compute_stop_price(
    pattern_low: float,
    atr_value: float,
    stop_buffer_atr: float = 0.1,
) -> float:
    """Place protective stop just below `pattern_low`."""
    atr_buf = (
        atr_value * max(0.0, float(stop_buffer_atr))
        if math.isfinite(atr_value) and atr_value > 0.0
        else 0.0
    )
    buf = max(0.01, atr_buf)
    return round(max(0.01, pattern_low - buf), 2)


def find_confirmed_pivots(
    highs: Sequence[float],
    lows: Sequence[float],
    atr_vals: Sequence[float],
    zigzag_atr_mult: float = 4.0,
) -> tuple[list[PivotPoint], list[PivotPoint]]:
    """
    Strictly causal ATR-based ZigZag major swing detector (used for trailing stops).

    A swing high or swing low is confirmed ONLY once price reverses away from
    it by at least `zigzag_atr_mult * ATR14[confirm_idx]`.
    """
    n = min(len(highs), len(lows), len(atr_vals))
    pivot_lows: list[PivotPoint] = []
    pivot_highs: list[PivotPoint] = []
    if n < 15 or zigzag_atr_mult <= 0.0:
        return pivot_lows, pivot_highs

    mode: str | None = None
    hi_idx = 0
    hi_val = float(highs[0])
    lo_idx = 0
    lo_val = float(lows[0])
    cand_idx = 0
    cand_val = 0.0

    for t in range(1, n):
        hi_t = float(highs[t])
        lo_t = float(lows[t])
        atr_t = float(atr_vals[t])
        if not (math.isfinite(hi_t) and math.isfinite(lo_t) and lo_t > 0.0):
            continue
        rev = zigzag_atr_mult * atr_t if math.isfinite(atr_t) and atr_t > 0.0 else float("inf")

        if mode is None:
            if hi_t > hi_val:
                hi_val = hi_t
                hi_idx = t
            if lo_t < lo_val:
                lo_val = lo_t
                lo_idx = t
            if t < 14 or not math.isfinite(rev):
                continue
            if t > hi_idx and (hi_val - lo_t) >= rev:
                pivot_highs.append(PivotPoint(idx=hi_idx, price=hi_val, confirm_idx=t, kind="HIGH"))
                mode = "LOW"
                cand_idx = t
                cand_val = lo_t
                for k in range(hi_idx + 1, t):
                    lk = float(lows[k])
                    if math.isfinite(lk) and lk > 0.0 and lk < cand_val:
                        cand_val = lk
                        cand_idx = k
            elif t > lo_idx and (hi_t - lo_val) >= rev:
                pivot_lows.append(PivotPoint(idx=lo_idx, price=lo_val, confirm_idx=t, kind="LOW"))
                mode = "HIGH"
                cand_idx = t
                cand_val = hi_t
                for k in range(lo_idx + 1, t):
                    hk = float(highs[k])
                    if math.isfinite(hk) and hk > cand_val:
                        cand_val = hk
                        cand_idx = k
        elif mode == "HIGH":
            if hi_t >= cand_val:
                cand_val = hi_t
                cand_idx = t
            elif t > cand_idx and (cand_val - lo_t) >= rev:
                pivot_highs.append(PivotPoint(idx=cand_idx, price=cand_val, confirm_idx=t, kind="HIGH"))
                prev_idx = cand_idx
                mode = "LOW"
                cand_idx = t
                cand_val = lo_t
                for k in range(prev_idx + 1, t):
                    lk = float(lows[k])
                    if math.isfinite(lk) and lk > 0.0 and lk < cand_val:
                        cand_val = lk
                        cand_idx = k
        else:  # mode == "LOW"
            if lo_t <= cand_val:
                cand_val = lo_t
                cand_idx = t
            elif t > cand_idx and (hi_t - cand_val) >= rev:
                pivot_lows.append(PivotPoint(idx=cand_idx, price=cand_val, confirm_idx=t, kind="LOW"))
                prev_idx = cand_idx
                mode = "HIGH"
                cand_idx = t
                cand_val = hi_t
                for k in range(prev_idx + 1, t):
                    hk = float(highs[k])
                    if math.isfinite(hk) and hk > cand_val:
                        cand_val = hk
                        cand_idx = k

    return pivot_lows, pivot_highs


def compute_trailing_stop_from_pivots(
    current_stop: float,
    close_now: float,
    entry_idx: int,
    last_idx: int,
    pivot_lows: Sequence[PivotPoint],
    atr_now: float,
    *,
    stop_buffer_atr: float = 0.1,
    ref_low: float = 0.0,
) -> tuple[float | None, PivotPoint | None]:
    """Ratchet stop strictly upward just below any newly confirmed higher major swing low after entry."""
    best_stop: float | None = None
    best_pivot: PivotPoint | None = None
    for p in pivot_lows:
        if p.confirm_idx > last_idx:
            break
        if p.idx <= entry_idx:
            continue
        if ref_low > 0.0 and p.price <= ref_low:
            continue
        cand_stop = compute_stop_price(pattern_low=p.price, atr_value=atr_now, stop_buffer_atr=stop_buffer_atr)
        if cand_stop > current_stop and cand_stop < close_now:
            if best_stop is None or cand_stop > best_stop:
                best_stop = cand_stop
                best_pivot = p
    return best_stop, best_pivot


def detect_adaptive_base_breakout(
    bar_idx: int,
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    volumes: Sequence[float],
    atr_vals: Sequence[float],
    sma200_vals: Sequence[float],
    *,
    opens: Sequence[float] | None = None,
    lookback_bars: int = 252,
    min_base_bars: int = 45,
    min_pause_bars: int = 8,
    stop_buffer_atr: float = 0.1,
    max_stop_pct: float = 0.15,
    min_natr_pct: float = 0.008,
    max_natr_pct: float = 0.045,
    max_base_gap_down_pct: float = 0.08,
    max_base_gap_up_pct: float = 0.30,
    max_ext_above_sma200: float = 0.30,
    require_above_sma200: bool = True,
    require_flat_sma200: bool = True,
    sma200_slope_bars: int = 20,
) -> dict[str, Any] | None:
    """
    Strictly causal Adaptive Trough-to-Base breakout check.

    1. Trailing `lookback_bars` (1Y) trough `trough_idx` and prior peak `peak_idx < trough_idx`.
    2. Clear prior downtrend using `SMA200` only: `SMA200[trough_idx] < SMA200[ref_peak_idx]`
       and `close[trough_idx] < SMA200[trough_idx]`.
    3. Adaptive stabilization since `trough_idx`:
       - Held without a new low for >= `min_base_bars`
       - Volatility cooled off (`ATR14[bar_idx] < ATR14[trough_idx]`), calm but
         not buyout-flatlined (`min_natr_pct <= ATR14[prev] / close[prev] <= max_natr_pct`)
       - Overnight gaps inside `[trough_idx + 1, bar_idx - 1]` stay within
         `[-max_base_gap_down_pct, +max_base_gap_up_pct]`
       - Ceiling `base_high` occurred at least `min_pause_bars` prior
    4. Fresh close strictly above `base_high`, above a flattened/rising `SMA200`
       without excessive pre-breakout extension above `SMA200`, stop below
       post-ceiling pullback low (or `trough_low`), capped at `max_stop_pct`.
    """
    if bar_idx < 2 or bar_idx >= len(closes):
        return None
    close_now = float(closes[bar_idx])
    close_prev = float(closes[bar_idx - 1])
    vol_now = float(volumes[bar_idx])
    if not (math.isfinite(close_now) and math.isfinite(close_prev) and close_now > 0.0 and vol_now > 0.0):
        return None

    lb = max(20, int(lookback_bars))
    min_base = max(5, int(min_base_bars))
    win_start = max(0, bar_idx - lb + 1)

    # 1. Actual lowest low in the trailing lookback window.
    trough_idx = -1
    trough_low = float("inf")
    for k in range(win_start, bar_idx + 1):
        lk = float(lows[k])
        if math.isfinite(lk) and lk > 0.0 and lk < trough_low:
            trough_low = lk
            trough_idx = k
    if trough_idx <= win_start or not math.isfinite(trough_low):
        return None

    # Must have held above the trough for at least `min_base` bars.
    base_bars = bar_idx - trough_idx
    if base_bars < min_base:
        return None

    # Prior peak strictly before the trough within the lookback window.
    peak_idx = -1
    peak_high = -float("inf")
    for k in range(win_start, trough_idx):
        hk = float(highs[k])
        if math.isfinite(hk) and hk > peak_high:
            peak_high = hk
            peak_idx = k
    if peak_idx < 0 or peak_high <= trough_low:
        return None

    # 2. Clear prior downtrend using SMA200 only (adaptive peak-to-trough span).
    if trough_idx >= len(sma200_vals):
        return None
    sma200_trough = float(sma200_vals[trough_idx])
    if not math.isfinite(sma200_trough):
        return None
    if float(closes[trough_idx]) >= sma200_trough:
        return None

    sma200_ref = float(sma200_vals[peak_idx]) if peak_idx < len(sma200_vals) else float("nan")
    if not math.isfinite(sma200_ref):
        # Warm-up fallback when peak_idx precedes the first valid SMA200 bar.
        for k in range(peak_idx + 1, trough_idx):
            sv = float(sma200_vals[k])
            if math.isfinite(sv):
                sma200_ref = sv
                break
    if not math.isfinite(sma200_ref) or sma200_trough >= sma200_ref:
        return None

    # 3. Volatility cooled off since trough panic, calm pre-breakout, and not buyout-flatlined.
    if bar_idx >= len(atr_vals) or trough_idx >= len(atr_vals):
        return None
    atr_now = float(atr_vals[bar_idx])
    atr_prev = float(atr_vals[bar_idx - 1])
    atr_trough = float(atr_vals[trough_idx])
    if not (math.isfinite(atr_now) and math.isfinite(atr_prev) and math.isfinite(atr_trough) and atr_now > 0.0 and atr_prev > 0.0 and atr_trough > 0.0):
        return None
    if atr_now >= atr_trough:
        return None
    pre_natr = atr_prev / close_prev if close_prev > 0.0 else float("inf")
    if min_natr_pct > 0.0 and pre_natr < min_natr_pct:
        return None
    if max_natr_pct > 0.0 and pre_natr > max_natr_pct:
        return None

    # No shock gap-downs or buyout-sized gap-ups inside the base.
    if opens is not None and (max_base_gap_down_pct > 0.0 or max_base_gap_up_pct > 0.0):
        for k in range(trough_idx + 1, bar_idx):
            prev_c = float(closes[k - 1])
            open_k = float(opens[k])
            if math.isfinite(prev_c) and math.isfinite(open_k) and prev_c > 0.0:
                gap_pct = (open_k - prev_c) / prev_c
                if max_base_gap_down_pct > 0.0 and gap_pct < -max_base_gap_down_pct:
                    return None
                if max_base_gap_up_pct > 0.0 and gap_pct > max_base_gap_up_pct:
                    return None

    # Ceiling (`base_high`) formed during stabilization strictly before today.
    base_high_idx = -1
    base_high = -float("inf")
    for k in range(trough_idx + 1, bar_idx):
        hk = float(highs[k])
        if math.isfinite(hk) and hk > base_high:
            base_high = hk
            base_high_idx = k
    if base_high_idx < 0 or base_high <= trough_low:
        return None

    # Require a meaningful pause/pullback under the ceiling (reject 2-day stalls in V-rallies).
    pause_bars = max(2, int(min_pause_bars))
    if base_high_idx > bar_idx - pause_bars:
        return None

    # Fresh daily close strictly above `base_high`.
    if close_now <= base_high or close_prev > base_high:
        return None

    # Stage 2 confirmation: above a flattened/rising SMA200 without excessive pre-breakout extension.
    if require_above_sma200 or require_flat_sma200 or max_ext_above_sma200 > 0.0:
        if bar_idx >= len(sma200_vals):
            return None
        sma200_now = float(sma200_vals[bar_idx])
        if not math.isfinite(sma200_now):
            return None
        if require_above_sma200 and close_now <= sma200_now:
            return None
        if require_flat_sma200:
            slope_idx = bar_idx - max(1, int(sma200_slope_bars))
            if slope_idx >= 0:
                sma200_prior = float(sma200_vals[slope_idx])
                if math.isfinite(sma200_prior) and sma200_now < sma200_prior:
                    return None
        if max_ext_above_sma200 > 0.0:
            sma200_prev = float(sma200_vals[bar_idx - 1])
            if math.isfinite(sma200_prev) and sma200_prev > 0.0:
                if (close_prev / sma200_prev) - 1.0 > max_ext_above_sma200:
                    return None

    # 4. Stop anchor: tighter higher low after the ceiling if one formed, else trough_low.
    pullback_idx = -1
    pullback_low = float("inf")
    for k in range(base_high_idx + 1, bar_idx):
        lk = float(lows[k])
        if math.isfinite(lk) and lk > 0.0 and lk < pullback_low:
            pullback_low = lk
            pullback_idx = k

    if pullback_idx >= 0 and pullback_low > trough_low:
        pattern_type = "HIGHER_LOW_BASE"
        pattern_low = pullback_low
        low2_idx = pullback_idx
    else:
        pattern_type = "TROUGH_BASE"
        pattern_low = trough_low
        low2_idx = trough_idx

    initial_stop = compute_stop_price(pattern_low=pattern_low, atr_value=atr_now, stop_buffer_atr=stop_buffer_atr)
    if initial_stop <= 0.0 or initial_stop >= close_now:
        return None
    stop_dist_frac = (close_now - initial_stop) / close_now
    if max_stop_pct > 0.0 and stop_dist_frac > max_stop_pct:
        return None

    # Observable breakout participation (20-bar avg volume for tie-break ranking only).
    v_start = max(0, bar_idx - 19)
    vol_slice = [float(volumes[k]) for k in range(v_start, bar_idx + 1) if math.isfinite(float(volumes[k]))]
    vol_ma20 = (sum(vol_slice) / len(vol_slice)) if vol_slice else vol_now
    vol_ratio = (vol_now / vol_ma20) if vol_ma20 > 0.0 else 1.0

    risk_per_share = close_now - initial_stop
    headroom_r = round((base_high - pattern_low) / risk_per_share, 2) if risk_per_share > 0.0 else 0.0
    stop_distance_pct = round(stop_dist_frac * 100.0, 2)

    return {
        "bar_idx": bar_idx,
        "pattern_type": pattern_type,
        "close": close_now,
        "volume": vol_now,
        "initial_stop": initial_stop,
        "consol_low": round(pattern_low, 2),
        "consol_high": round(base_high, 2),
        "signal_high": round(base_high, 2),
        "low1_idx": trough_idx,
        "low1_price": round(trough_low, 2),
        "low2_idx": low2_idx,
        "low2_price": round(pattern_low, 2),
        "neckline_idx": base_high_idx,
        "neckline_price": round(base_high, 2),
        "peak_idx": peak_idx,
        "peak_price": round(peak_high, 2),
        "base_bars": base_bars,
        "stop_distance_pct": stop_distance_pct,
        "natr_pct": round(pre_natr * 100.0, 2),
        "vol_ratio": round(vol_ratio, 2),
        "headroom_r": headroom_r,
        "potential": round(vol_ratio, 2),
        "conviction": round(vol_ratio, 2),
        "cleanliness_score": round(vol_ratio, 2),
        "is_recovery_base": True,
    }


def _spy_regime_allows(bench_close: pd.Series | None, target_day_i64: int, cfg: Any) -> bool:
    if not bool(getattr(cfg, "use_spy_regime", True)):
        return True
    if bench_close is None or len(bench_close) == 0:
        return True
    vals = bench_close.to_numpy(dtype=float)
    dates_d = series_to_day_i64(bench_close.index)
    return spy_sma_regime_ok(dates_d, vals, target_day_i64, sma_windows=(200,))


class ReversalBreakoutStrategy(BaseStrategy):
    """
    Daily 1D adaptive Trough-to-Base reversal strategy:
    falling SMA200 downtrend -> calm, alive base (>= 45d, 0.8% <= NATR <= 4.5%,
    no shock gap-downs or buyout gap-ups, >= 8d pause under ceiling) -> first close
    above ceiling & flat/rising SMA200 (pre-breakout ext <= 30%), SPY > SMA200 filter,
    15% max stop cap, 1% risk (18% max weight, 20 max positions), QQQ sweep,
    and 4.0x ATR14 higher-low trailing stop.
    """

    name = "reversal_breakout"
    timeframe = "daily"
    universe_scope = "all"
    description = (
        "Adaptive Trough-to-Base breakouts (falling SMA200 -> calm >=45d base with >=8d pause -> "
        "break ceiling near flat/rising SMA200) with SPY > SMA200, 15% stop cap, 18% weight cap, QQQ sweep."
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
        return int(getattr(cfg, "min_strategy_bars", 200))

    def max_positions(self, cfg: Any) -> int:
        return int(getattr(cfg, "max_open_positions", 20))

    def max_position_weight(self, cfg: Any) -> float:
        return float(getattr(cfg, "max_pos_weight", 0.18))

    def entry_risk_pct(self, cand: dict[str, Any], cfg: Any) -> float:
        return float(getattr(cfg, "risk_per_trade", 0.01))

    def entry_notional_pct(self, cand: dict[str, Any], cfg: Any) -> float | None:
        return None

    def cash_sweep_ticker(self, cfg: Any) -> str | None:
        return getattr(cfg, "cash_sweep_symbol", None)

    def accept_candidate(self, cand: dict[str, Any], cfg: Any) -> tuple[bool, str]:
        max_stop_pct = float(getattr(cfg, "max_stop_pct", 0.15))
        close_px = float(cand.get("close", 0.0))
        init_stop = float(cand.get("initial_stop", 0.0))
        if max_stop_pct > 0.0 and close_px > 0.0:
            stop_frac = (close_px - init_stop) / close_px
            if stop_frac > max_stop_pct:
                return False, f"stop {stop_frac * 100:.1f}% > max {max_stop_pct * 100:.1f}%"
        return True, ""

    def rank_key(self, cand: dict[str, Any]) -> tuple[Any, ...]:
        return (
            -float(cand.get("vol_ratio", 0.0)),
            str(cand.get("ticker", "")),
        )

    def _build_candidate(
        self,
        setup: dict[str, Any],
        dates_d: np.ndarray,
        dollar_volume: float,
        sector: str,
        sector_rs_pct: float | None,
    ) -> dict[str, Any]:
        bar_idx = int(setup["bar_idx"])
        return {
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
            "low1_date": day_i64_to_str(int(dates_d[int(setup["low1_idx"])])),
            "low1_price": float(setup["low1_price"]),
            "low2_date": day_i64_to_str(int(dates_d[int(setup["low2_idx"])])),
            "low2_price": float(setup["low2_price"]),
            "neckline_date": day_i64_to_str(int(dates_d[int(setup["neckline_idx"])])),
            "neckline_price": float(setup["neckline_price"]),
            "base_bars": int(setup["base_bars"]),
            "stop_distance_pct": float(setup["stop_distance_pct"]),
            "natr_pct": float(setup.get("natr_pct", 0.0)),
            "vol_ratio": float(setup["vol_ratio"]),
        }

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
        opens = arrays["open"]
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
        atr_vals = compute_atr14(highs, lows, closes, period=14)
        sma200_vals = compute_sma(closes, window=200)
        pivot_lows, pivot_highs = find_confirmed_pivots(
            highs,
            lows,
            atr_vals,
            zigzag_atr_mult=float(getattr(cfg, "zigzag_atr_mult", 4.0)),
        )

        dv = closes * vols
        dv_cs = np.empty(len(dv) + 1, dtype=float)
        dv_cs[0] = 0.0
        np.cumsum(dv, out=dv_cs[1:])

        lookback = int(getattr(cfg, "lookback_bars", 252))
        min_base = int(getattr(cfg, "min_base_bars", 45))
        min_pause = int(getattr(cfg, "min_pause_bars", 8))
        stop_buf = float(getattr(cfg, "stop_buffer_atr", 0.1))
        max_stop = float(getattr(cfg, "max_stop_pct", 0.15))
        min_natr = float(getattr(cfg, "min_natr_pct", 0.008))
        max_natr = float(getattr(cfg, "max_natr_pct", 0.045))
        max_gap_dn = float(getattr(cfg, "max_base_gap_down_pct", 0.08))
        max_gap_up = float(getattr(cfg, "max_base_gap_up_pct", 0.30))
        max_ext = float(getattr(cfg, "max_ext_above_sma200", 0.30))
        req_above = bool(getattr(cfg, "require_above_sma200", True))
        req_flat = bool(getattr(cfg, "require_flat_sma200", True))
        slope_bars = int(getattr(cfg, "sma200_slope_bars", 20))

        breakouts: dict[int, dict[str, Any]] = {}
        for bar_idx in range(max(min_bars - 1, 2), len(closes)):
            if float(vols[bar_idx]) <= 0.0 or float(closes[bar_idx]) < self.min_price(cfg):
                continue
            win_start = max(0, bar_idx - 19)
            dv20 = float(dv_cs[bar_idx + 1] - dv_cs[win_start]) / float(bar_idx + 1 - win_start)
            if dv20 < min_dv:
                continue

            setup = detect_adaptive_base_breakout(
                bar_idx=bar_idx,
                highs=highs,
                lows=lows,
                closes=closes,
                volumes=vols,
                atr_vals=atr_vals,
                sma200_vals=sma200_vals,
                opens=opens,
                lookback_bars=lookback,
                min_base_bars=min_base,
                min_pause_bars=min_pause,
                stop_buffer_atr=stop_buf,
                max_stop_pct=max_stop,
                min_natr_pct=min_natr,
                max_natr_pct=max_natr,
                max_base_gap_down_pct=max_gap_dn,
                max_base_gap_up_pct=max_gap_up,
                max_ext_above_sma200=max_ext,
                require_above_sma200=req_above,
                require_flat_sma200=req_flat,
                sma200_slope_bars=slope_bars,
            )
            if setup is not None:
                setup["dollar_volume"] = dv20
                breakouts[bar_idx] = setup

        out: dict[str, Any] = {
            "work": work,
            "arrays": arrays,
            "dates_d": dates_d,
            "pivot_lows": pivot_lows,
            "pivot_highs": pivot_highs,
            "atr_vals": atr_vals,
            "sma200_vals": sma200_vals,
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
        if not _spy_regime_allows(bench_close, int(dates_d[bar_idx]), cfg):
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
        opens = arrays["open"]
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

        atr_vals = compute_atr14(highs, lows, closes, period=14)
        sma200_vals = compute_sma(closes, window=200)
        setup = detect_adaptive_base_breakout(
            bar_idx=bar_idx,
            highs=highs,
            lows=lows,
            closes=closes,
            volumes=vols,
            atr_vals=atr_vals,
            sma200_vals=sma200_vals,
            opens=opens,
            lookback_bars=int(getattr(cfg, "lookback_bars", 252)),
            min_base_bars=int(getattr(cfg, "min_base_bars", 45)),
            min_pause_bars=int(getattr(cfg, "min_pause_bars", 8)),
            stop_buffer_atr=float(getattr(cfg, "stop_buffer_atr", 0.1)),
            max_stop_pct=float(getattr(cfg, "max_stop_pct", 0.15)),
            min_natr_pct=float(getattr(cfg, "min_natr_pct", 0.008)),
            max_natr_pct=float(getattr(cfg, "max_natr_pct", 0.045)),
            max_base_gap_down_pct=float(getattr(cfg, "max_base_gap_down_pct", 0.08)),
            max_base_gap_up_pct=float(getattr(cfg, "max_base_gap_up_pct", 0.30)),
            max_ext_above_sma200=float(getattr(cfg, "max_ext_above_sma200", 0.30)),
            require_above_sma200=bool(getattr(cfg, "require_above_sma200", True)),
            require_flat_sma200=bool(getattr(cfg, "require_flat_sma200", True)),
            sma200_slope_bars=int(getattr(cfg, "sma200_slope_bars", 20)),
        )
        if setup is None:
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
            "pattern_type": str(cand.get("pattern_type", "")),
            "low1_date": str(cand.get("low1_date", "")),
            "low1_price": round(float(cand.get("low1_price", 0.0)), 2),
            "low2_date": str(cand.get("low2_date", "")),
            "low2_price": round(float(cand.get("low2_price", 0.0)), 2),
            "neckline_date": str(cand.get("neckline_date", "")),
            "neckline_price": round(float(cand.get("neckline_price", 0.0)), 2),
            "base_bars": int(cand.get("base_bars", 0)),
            "stop_distance_pct": round(float(cand.get("stop_distance_pct", 0.0)), 2),
        })
        return fields

    def update_trailing_stop(
        self,
        pos: dict[str, Any],
        bars_df: pd.DataFrame,
        as_of_day: pd.Timestamp,
        cfg: Any,
        precomputed: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if bars_df is None or bars_df.empty:
            return None
        current_stop = float(pos.get("current_stop", pos.get("initial_stop", 0.0)))
        entry_date_str = str(pos.get("entry_date", "")).strip()
        if not entry_date_str:
            return None

        as_of_norm = to_naive_market_ts(as_of_day)
        entry_day_i64 = to_day_i64(entry_date_str)
        as_of_day_i64 = to_day_i64(as_of_norm)

        if precomputed is not None and "pivot_lows" in precomputed and "dates_d" in precomputed:
            dates_d = precomputed["dates_d"]
            last_idx = int(np.searchsorted(dates_d, as_of_day_i64, side="right")) - 1
            if last_idx < 1:
                return None
            entry_idx = int(np.searchsorted(dates_d, entry_day_i64, side="right")) - 1
            close_now = float(precomputed["arrays"]["close"][last_idx])
            pivot_lows = precomputed["pivot_lows"]
            atr_vals = precomputed["atr_vals"]
            atr_now = float(atr_vals[last_idx]) if last_idx < len(atr_vals) else float("nan")
        else:
            work = prepare_ohlcv_df(bars_df, as_of_norm)
            if len(work) < 15:
                return None
            arrays = work.attrs["_ohlc_arrays"]
            dates_d = series_to_day_i64(work["Date"])
            last_idx = len(dates_d) - 1
            entry_idx = int(np.searchsorted(dates_d, entry_day_i64, side="right")) - 1
            close_now = float(arrays["close"][last_idx])
            atr_vals = compute_atr14(arrays["high"], arrays["low"], arrays["close"], period=14)
            pivot_lows, _ = find_confirmed_pivots(
                arrays["high"],
                arrays["low"],
                atr_vals,
                zigzag_atr_mult=float(getattr(cfg, "zigzag_atr_mult", 4.0)),
            )
            atr_now = float(atr_vals[last_idx])

        ref_low = float(pos.get("consol_low", pos.get("low2_price", 0.0)) or 0.0)
        new_stop, piv = compute_trailing_stop_from_pivots(
            current_stop=current_stop,
            close_now=close_now,
            entry_idx=entry_idx,
            last_idx=last_idx,
            pivot_lows=pivot_lows,
            atr_now=atr_now,
            stop_buffer_atr=float(getattr(cfg, "stop_buffer_atr", 0.1)),
            ref_low=ref_low,
        )
        if new_stop is None or piv is None:
            return None

        piv_date = day_i64_to_str(int(dates_d[piv.idx]))
        return {
            "new_stop": new_stop,
            "reason": f"Higher swing low @ ${piv.price:.2f} ({piv_date})",
            "last_range_end_date": piv_date,
        }
