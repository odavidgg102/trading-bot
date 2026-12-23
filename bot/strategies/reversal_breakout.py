"""
Reversal Breakout Strategy (`reversal_breakout`, Daily 1D)
==========================================================
Strictly causal **200 DMA Downtrend → Tight Volatility-Contracted Shelf →
Breakout** strategy using only standard trading-calendar windows (**1 month = 20
bars**, **1 year = 252 bars**, **200 DMA**) and **zero hardcoded percentage
drop or box-height cutoffs**:

1. **Prior Downtrend (Smoothed 200 DMA):**
   - Within the trailing year (`[t - 252, t - 1]`), price traded **below a
     downward-sloping `SMA200`** (`close[k] < SMA200[k]` AND
     `SMA200[k] < SMA200[k - 20]`). Using a 1-month slope prevents single-day
     flickering while rejecting uptrends and buyout gap-ups (`PTC`).
   - At the breakout bar itself, **`SMA200` must still be sloping down**
     (`SMA200[t] < SMA200[t - 20]`) to catch true early reversals and skip
     late recoveries where the 200 DMA has already turned up.
2. **Tight Sideways Consolidation (Prior 1-Month Box `[t - 20, t - 1]`):**
   - **Fixed 20-bar box** (never expands backward to stale months-old lows):
     - `high_20 = max(highs[t - 20 : t])`, `low_20 = min(lows[t - 20 : t])`,
       `range_20 = high_20 - low_20`.
   - **True Volatility Contraction (self-normalizing per stock):**
     - `ATR(14)[t - 1] < ATR(252)[t - 1]` (current daily volatility calmed down
       below the stock's own 1-year baseline).
     - `range_20 < 0.5 × range_252` (the 1-month box is less than half the
       stock's own 1-year swing range — eliminates wide whipsaws like `AMPH`,
       `HNST`, `SGRY`, `ASTL`).
   - **Actually Sideways (not a V-rally or diagonal grind):**
     - `|close[t - 1] - close[t - 20]| < 0.5 × range_20` (net progress across
       the month is less than half its high-low range — eliminates `WDC`-style
       V-rallies and steady diagonal climbs).
   - **Pause under ceiling:** `high_20_idx < t - 1` (prevents chasing or
     re-triggering on continuation bars).
3. **Breakout, Tight Stop & Ranking:**
   - **Buy:** First daily close strictly above `high_20`, above `SMA200`
     (`RB_REQUIRE_ABOVE_SMA200=true`) to skip dead-cat bounces (`ACI`), and in
     the **upper half of the trailing 1-year range** (`close > 0.5 * (low_252 + high_252)`)
     so overhead supply has already been absorbed.
   - **Stop Loss:** Just below **`low_20`** (`min(lows[t - 20 : t]) - 0.1 × ATR14`)
     — always anchored to the recent tight shelf, never a stale low from months ago.
   - **Ranking:** Tightest base first (smallest `stop_distance_pct`), tie-broken
     by higher breakout `vol_ratio` — naturally demotes extreme news/biotech
     spikes with wide 35%–58% stops without arbitrary volume caps.
   - **Portfolio & Exit:** Fixed **1% risk/trade**, `18%` max weight
     (`RB_MAX_POSITION_WEIGHT`), `20` max positions (`RB_MAX_POSITIONS`), `QQQ`
     cash sweep, optional `SPY > SMA200` (`RB_USE_SPY_REGIME=false` default),
     and `4.0× ATR14` higher-low trailing stop.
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
    """Configuration for 200 DMA Downtrend → Tight Volatility-Contracted Shelf → Breakout."""

    timeframe: str = "daily"
    box_window: int = 20
    long_window: int = 252
    slope_window: int = 20
    zigzag_atr_mult: float = 4.0
    require_above_sma200: bool = True
    stop_buffer_atr: float = 0.1
    max_stop_pct: float = 0.0
    risk_per_trade: float = 0.01
    max_pos_weight: float = 0.18
    max_open_positions: int = 20
    cash_sweep_symbol: str | None = "QQQ"
    use_spy_regime: bool = False

    @property
    def min_strategy_bars(self) -> int:
        return max(200 + int(self.slope_window), int(self.long_window)) + 1

    @classmethod
    def from_env(cls, timeframe: str | None = None) -> "ReversalBreakoutConfig":
        base = BaseStrategyConfig.from_env(timeframe="daily")
        box_w = max(5, int(os.environ.get("RB_BOX_WINDOW", 20)))
        long_w = max(box_w + 20, int(os.environ.get("RB_LONG_WINDOW", 252)))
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
            box_window=box_w,
            long_window=long_w,
            slope_window=max(1, int(os.environ.get("RB_SLOPE_WINDOW", 20))),
            zigzag_atr_mult=float(os.environ.get("RB_ZIGZAG_ATR_MULT", 4.0)),
            require_above_sma200=resolve_bool_override("RB_REQUIRE_ABOVE_SMA200", True),
            stop_buffer_atr=float(os.environ.get("RB_STOP_BUFFER_ATR", 0.1)),
            max_stop_pct=max(0.0, float(os.environ.get("RB_MAX_STOP_PCT", 0.0))),
            risk_per_trade=float(os.environ.get("RB_RISK_PER_TRADE", 0.01)),
            max_pos_weight=max(0.01, float(os.environ.get("RB_MAX_POSITION_WEIGHT", 0.18))),
            max_open_positions=int(os.environ.get("RB_MAX_POSITIONS", 20)),
            cash_sweep_symbol=resolve_cash_sweep_ticker(default="QQQ"),
            use_spy_regime=resolve_bool_override("RB_USE_SPY_REGIME", False),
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


# Backwards-compatible alias used across tests/utilities.
compute_atr14 = compute_atr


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


def detect_tight_shelf_breakout(
    bar_idx: int,
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    volumes: Sequence[float],
    atr14_vals: Sequence[float],
    atr_long_vals: Sequence[float],
    sma200_vals: Sequence[float],
    *,
    box_window: int = 20,
    long_window: int = 252,
    slope_window: int = 20,
    require_above_sma200: bool = True,
    stop_buffer_atr: float = 0.1,
    max_stop_pct: float = 0.0,
) -> dict[str, Any] | None:
    """
    Strictly causal **200 DMA Downtrend → Tight Volatility-Contracted 20-Bar
    Shelf → Breakout** detector.

    1. Within `[bar_idx - long_window, bar_idx - 1]`, at least one bar had
       `close[k] < SMA200[k]` AND `SMA200[k] < SMA200[k - slope_window]`
       (price below a genuinely downward-sloping 200 DMA over 1 full month).
    2. Prior fixed `box_window` (20-bar) shelf `[bar_idx - box_window, bar_idx - 1]`:
       - `ATR14[bar_idx - 1] < ATR_long[bar_idx - 1]` (daily volatility calmed
         down below 1-year baseline).
       - `range_20 < 0.5 * range_long` (1-month range < half of 1-year range).
       - `|close[bar_idx - 1] - close[bar_idx - box_window]| < 0.5 * range_20`
         (truly sideways — rejects V-rallies & diagonal climbs).
       - `high_20_idx < bar_idx - 1` (pause under ceiling; no double-triggers).
    3. Fresh close strictly above `high_20` (and above `SMA200` when enabled),
       in the upper half of the trailing 1-year range (`close > 0.5 * (low_252 + high_252)`),
       with `SMA200[bar_idx] < SMA200[bar_idx - slope_window]` (200 DMA still
       sloping down — skips late recoveries).
    4. Stop just below `low_20` (always recent — never a stale months-old low).
    """
    bw = max(5, int(box_window))
    lw = max(bw + 20, int(long_window))
    sw = max(1, int(slope_window))
    if bar_idx < lw or bar_idx >= len(closes):
        return None

    close_now = float(closes[bar_idx])
    close_prev = float(closes[bar_idx - 1])
    vol_now = float(volumes[bar_idx])
    if not (math.isfinite(close_now) and math.isfinite(close_prev) and close_now > 0.0 and vol_now > 0.0):
        return None

    # Optional Stage 2 safety: skip dead-cat bounces still below SMA200.
    if require_above_sma200:
        if bar_idx >= len(sma200_vals):
            return None
        sma200_now = float(sma200_vals[bar_idx])
        if not math.isfinite(sma200_now) or close_now <= sma200_now:
            return None

    # True early reversal: 200 DMA must still be sloping down over `slope_window`
    # right as price breaks back above it (skips late recoveries after turn-up).
    if bar_idx < sw or bar_idx >= len(sma200_vals):
        return None
    sma200_cur = float(sma200_vals[bar_idx])
    sma200_ref = float(sma200_vals[bar_idx - sw])
    if not (math.isfinite(sma200_cur) and math.isfinite(sma200_ref)) or sma200_cur >= sma200_ref:
        return None

    atr14_now = float(atr14_vals[bar_idx]) if bar_idx < len(atr14_vals) else float("nan")
    atr14_prev = float(atr14_vals[bar_idx - 1]) if (bar_idx - 1) < len(atr14_vals) else float("nan")
    atr_long_prev = float(atr_long_vals[bar_idx - 1]) if (bar_idx - 1) < len(atr_long_vals) else float("nan")
    if not (math.isfinite(atr14_now) and atr14_now > 0.0 and math.isfinite(atr14_prev) and math.isfinite(atr_long_prev)):
        return None

    # True volatility contraction: short-term daily volatility cooled below 1Y baseline.
    if atr14_prev >= atr_long_prev:
        return None

    # 1. Fixed prior 20-bar (1-month) consolidation shelf `[box_start, bar_idx - 1]`.
    box_start = bar_idx - bw
    box_low = float("inf")
    box_low_idx = -1
    box_high = -float("inf")
    box_high_idx = -1
    for k in range(box_start, bar_idx):
        hk = float(highs[k])
        lk = float(lows[k])
        if not (math.isfinite(hk) and math.isfinite(lk) and lk > 0.0):
            return None
        if hk > box_high:
            box_high = hk
            box_high_idx = k
        if lk < box_low:
            box_low = lk
            box_low_idx = k
    if box_low_idx < 0 or box_high_idx < 0 or box_high <= box_low:
        return None

    range_20 = box_high - box_low
    # Must be fresh breakout above prior ceiling that formed before yesterday.
    if close_now <= box_high or close_prev > box_high:
        return None
    if box_high_idx >= bar_idx - 1:
        return None

    # Must actually trade sideways (rejects straight-line V-rallies & diagonal climbs).
    c_box_start = float(closes[box_start])
    if not math.isfinite(c_box_start):
        return None
    if abs(close_prev - c_box_start) >= 0.5 * range_20:
        return None

    # 2. Trailing 1-year window `[long_start, bar_idx - 1]` for range contraction & prior downtrend.
    long_start = max(0, bar_idx - lw)
    long_low = float("inf")
    long_high = -float("inf")
    long_high_idx = -1
    saw_downtrend = False
    for k in range(long_start, bar_idx):
        hk = float(highs[k])
        lk = float(lows[k])
        ck = float(closes[k])
        if math.isfinite(lk) and lk > 0.0 and lk < long_low:
            long_low = lk
        if math.isfinite(hk) and hk > long_high:
            long_high = hk
            long_high_idx = k
        if not saw_downtrend and k >= sw and k < len(sma200_vals):
            s_k = float(sma200_vals[k])
            s_prev = float(sma200_vals[k - sw])
            if math.isfinite(ck) and math.isfinite(s_k) and math.isfinite(s_prev):
                if ck < s_k and s_k < s_prev:
                    saw_downtrend = True

    if not saw_downtrend or not (math.isfinite(long_low) and math.isfinite(long_high) and long_high > long_low):
        return None

    range_long = long_high - long_low
    if range_20 >= 0.5 * range_long:
        return None

    # Upper half of trailing 1-year range: overhead supply absorbed; skips basement bounces.
    if close_now <= 0.5 * (long_low + long_high):
        return None
    pos_in_yr = (close_now - long_low) / range_long

    # 3. Stop strictly below the recent 20-bar shelf floor.
    initial_stop = compute_stop_price(pattern_low=box_low, atr_value=atr14_now, stop_buffer_atr=stop_buffer_atr)
    if initial_stop <= 0.0 or initial_stop >= close_now:
        return None
    stop_dist_frac = (close_now - initial_stop) / close_now
    if max_stop_pct > 0.0 and stop_dist_frac > max_stop_pct:
        return None

    # Informational metrics + 20-bar volume ratio tie-breaker.
    v_start = max(0, bar_idx - 19)
    vol_slice = [float(volumes[k]) for k in range(v_start, bar_idx + 1) if math.isfinite(float(volumes[k]))]
    vol_ma20 = (sum(vol_slice) / len(vol_slice)) if vol_slice else vol_now
    vol_ratio = (vol_now / vol_ma20) if vol_ma20 > 0.0 else 1.0

    drop_pct = (long_high - long_low) / long_high if long_high > 0.0 else 0.0
    box_height = range_20 / box_high if box_high > 0.0 else 0.0
    risk_ps = close_now - initial_stop
    headroom_r = round((long_high - box_high) / risk_ps, 2) if risk_ps > 0.0 else 0.0

    return {
        "bar_idx": bar_idx,
        "pattern_type": "TIGHT_SHELF_BREAKOUT",
        "close": close_now,
        "volume": vol_now,
        "initial_stop": initial_stop,
        "consol_low": round(box_low, 2),
        "consol_high": round(box_high, 2),
        "signal_high": round(box_high, 2),
        "low1_idx": long_high_idx,
        "low1_price": round(long_low, 2),
        "low2_idx": box_low_idx,
        "low2_price": round(box_low, 2),
        "neckline_idx": box_high_idx,
        "neckline_price": round(box_high, 2),
        "base_bars": bw,
        "drop_pct": round(drop_pct * 100.0, 1),
        "box_height_pct": round(box_height * 100.0, 2),
        "stop_distance_pct": round(stop_dist_frac * 100.0, 2),
        "vol_ratio": round(vol_ratio, 2),
        "headroom_r": headroom_r,
        "pos_in_yr": round(pos_in_yr, 3),
        "potential": round(vol_ratio, 2),
        "conviction": round(vol_ratio, 2),
        "cleanliness_score": round(1.0 - (range_20 / range_long), 3),
        "is_recovery_base": True,
    }


def _spy_regime_allows(bench_close: pd.Series | None, target_day_i64: int, cfg: Any) -> bool:
    if not bool(getattr(cfg, "use_spy_regime", False)):
        return True
    if bench_close is None or len(bench_close) == 0:
        return True
    vals = bench_close.to_numpy(dtype=float)
    dates_d = series_to_day_i64(bench_close.index)
    return spy_sma_regime_ok(dates_d, vals, target_day_i64, sma_windows=(200,))


class ReversalBreakoutStrategy(BaseStrategy):
    """
    Daily 1D **200 DMA Downtrend → Tight Volatility-Contracted Shelf → Breakout**:
    prior year included close below 1-month-falling SMA200 -> prior 20-bar box
    contracted (`ATR14 < ATR252`, `range_20 < 0.5 * range_252`, net move < 0.5 * range_20)
    -> fresh close above `high_20`, still-falling `SMA200`, and upper half of 1Y range,
    stop below `low_20`, ranked tightest base first (tie-broken by higher breakout volume ratio),
    1% risk (18% max weight, 20 max positions), QQQ sweep, 4.0× ATR14 higher-low trail.
    """

    name = "reversal_breakout"
    timeframe = "daily"
    universe_scope = "all"
    description = (
        "200 DMA Downtrend -> Tight Volatility-Contracted 20-bar Shelf -> Breakout "
        "(ATR14 < ATR252, range20 < 0.5*range252, sideways, upper half of 1Y range, close > still-falling SMA200), tightest-stop rank, QQQ sweep."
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
        return int(getattr(cfg, "min_strategy_bars", 253))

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
        max_stop_pct = float(getattr(cfg, "max_stop_pct", 0.0))
        close_px = float(cand.get("close", 0.0))
        init_stop = float(cand.get("initial_stop", 0.0))
        if max_stop_pct > 0.0 and close_px > 0.0:
            stop_frac = (close_px - init_stop) / close_px
            if stop_frac > max_stop_pct:
                return False, f"stop {stop_frac * 100:.1f}% > max {max_stop_pct * 100:.1f}%"
        return True, ""

    def rank_key(self, cand: dict[str, Any]) -> tuple[Any, ...]:
        # Tightest base/stop first: naturally demotes giant news/biotech spikes
        # (wide 35%-58% stops) without arbitrary volume cutoffs, tie-broken by higher volume.
        return (
            float(cand.get("stop_distance_pct", 999.0)),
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
            "drop_pct": float(setup.get("drop_pct", 0.0)),
            "box_height_pct": float(setup.get("box_height_pct", 0.0)),
            "stop_distance_pct": float(setup["stop_distance_pct"]),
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
        long_w = int(getattr(cfg, "long_window", 252))
        box_w = int(getattr(cfg, "box_window", 20))
        slope_w = int(getattr(cfg, "slope_window", 20))
        atr14_vals = compute_atr(highs, lows, closes, period=14)
        atr_long_vals = compute_atr(highs, lows, closes, period=long_w)
        sma200_vals = compute_sma(closes, window=200)
        pivot_lows, pivot_highs = find_confirmed_pivots(
            highs,
            lows,
            atr14_vals,
            zigzag_atr_mult=float(getattr(cfg, "zigzag_atr_mult", 4.0)),
        )

        dv = closes * vols
        dv_cs = np.empty(len(dv) + 1, dtype=float)
        dv_cs[0] = 0.0
        np.cumsum(dv, out=dv_cs[1:])

        req_above = bool(getattr(cfg, "require_above_sma200", True))
        stop_buf = float(getattr(cfg, "stop_buffer_atr", 0.1))
        max_stop = float(getattr(cfg, "max_stop_pct", 0.0))
        min_px = self.min_price(cfg)

        breakouts: dict[int, dict[str, Any]] = {}
        for bar_idx in range(max(min_bars - 1, long_w), len(closes)):
            if float(vols[bar_idx]) <= 0.0 or float(closes[bar_idx]) < min_px:
                continue
            win_start = max(0, bar_idx - 19)
            dv20 = float(dv_cs[bar_idx + 1] - dv_cs[win_start]) / float(bar_idx + 1 - win_start)
            if dv20 < min_dv:
                continue

            setup = detect_tight_shelf_breakout(
                bar_idx=bar_idx,
                highs=highs,
                lows=lows,
                closes=closes,
                volumes=vols,
                atr14_vals=atr14_vals,
                atr_long_vals=atr_long_vals,
                sma200_vals=sma200_vals,
                box_window=box_w,
                long_window=long_w,
                slope_window=slope_w,
                require_above_sma200=req_above,
                stop_buffer_atr=stop_buf,
                max_stop_pct=max_stop,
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
            "atr_vals": atr14_vals,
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

        long_w = int(getattr(cfg, "long_window", 252))
        atr14_vals = compute_atr(highs, lows, closes, period=14)
        atr_long_vals = compute_atr(highs, lows, closes, period=long_w)
        sma200_vals = compute_sma(closes, window=200)
        setup = detect_tight_shelf_breakout(
            bar_idx=bar_idx,
            highs=highs,
            lows=lows,
            closes=closes,
            volumes=vols,
            atr14_vals=atr14_vals,
            atr_long_vals=atr_long_vals,
            sma200_vals=sma200_vals,
            box_window=int(getattr(cfg, "box_window", 20)),
            long_window=long_w,
            slope_window=int(getattr(cfg, "slope_window", 20)),
            require_above_sma200=bool(getattr(cfg, "require_above_sma200", True)),
            stop_buffer_atr=float(getattr(cfg, "stop_buffer_atr", 0.1)),
            max_stop_pct=float(getattr(cfg, "max_stop_pct", 0.0)),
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
            "drop_pct": round(float(cand.get("drop_pct", 0.0)), 1),
            "box_height_pct": round(float(cand.get("box_height_pct", 0.0)), 2),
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
            atr_vals = compute_atr(arrays["high"], arrays["low"], arrays["close"], period=14)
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
