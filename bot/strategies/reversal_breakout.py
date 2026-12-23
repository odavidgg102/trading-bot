"""
Reversal Breakout Strategy (`reversal_breakout`, Daily 1D)
==========================================================
Pure Dow-Theory **Drop → Consolidation → Breakout** strategy with **zero
arbitrary percentage, bar-count, or ratio cutoffs**:

Everything adapts automatically to each stock's own volatility (`ATR14`) via
strictly causal confirmed swing pivots (`find_confirmed_pivots`):

1. **Dropped for a While (Confirmed Downtrend):**
   - Walk backward through strictly causal confirmed swing lows to locate the
     trough `L1` where price stopped making lower lows.
   - Require a confirmed prior swing low `L0` strictly above `L1` (`L1 < L0` —
     true Dow-Theory lower low, rejecting uptrend pullbacks and buyout gap-ups)
     and a prior swing peak `H0` strictly above the consolidation ceiling
     (`H0 > consol_high`).
2. **Consolidated for a While (Confirmed Base & Support Hold):**
   - After `L1`, price established at least one confirmed bounce ceiling
     (`consol_high` = highest confirmed swing high after `L1`, still `< H0`).
   - After `consol_high`, price pulled back to form a confirmed reversal low
     `>= L1` (support held — no straight-line V-rallies).
3. **Break the Consolidation & Risk Rules:**
   - **Buy:** First daily close strictly above `consol_high`, and above the
     standard `SMA200` (`RB_REQUIRE_ABOVE_SMA200=true`).
   - **Market Regime:** Disabled by default (`RB_USE_SPY_REGIME=false`).
   - **Stop Loss:** Just below the consolidation pullback low (`stop_low`),
     minus `0.1 × ATR14`. No arbitrary stop-% cutoff is imposed by default
     (`RB_MAX_STOP_PCT=0`), because fixed **1% equity risk/trade** sizing
     automatically reduces share count on wider bases.
   - **Trailing Stop:** Ratchets strictly upward beneath newly confirmed
     **higher** swing lows after entry.
   - **Ranking:** Breakout volume participation (`vol_ratio`).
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
    """Configuration for pure structural Drop → Consolidation → Breakout entries."""

    timeframe: str = "daily"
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
        return 200 if self.require_above_sma200 else 30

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
    Strictly causal ATR-based ZigZag major swing detector.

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


def detect_dow_consolidation_breakout(
    bar_idx: int,
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    volumes: Sequence[float],
    atr_vals: Sequence[float],
    sma200_vals: Sequence[float],
    pivot_lows: Sequence[PivotPoint],
    pivot_highs: Sequence[PivotPoint],
    *,
    require_above_sma200: bool = True,
    stop_buffer_atr: float = 0.1,
    max_stop_pct: float = 0.0,
) -> dict[str, Any] | None:
    """
    Pure Dow-Theory Drop → Consolidation → Breakout detector (strictly causal).

    Uses only confirmed ATR-scaled swing pivots — no arbitrary drop %, box height %,
    bar-count, pause, or horizontal ratio cutoffs:

    1. **Dropped:** Locate the trough `L1` by stepping backward through confirmed
       swing lows until hitting a higher prior low `L0` (`L1 < L0`), with a prior
       confirmed swing high `H0` strictly above the consolidation ceiling.
    2. **Consolidated:** At least one confirmed swing high formed after `L1`
       (`consol_high` = highest confirmed high after `L1`, strictly `< H0`),
       followed by a pullback/retest low strictly `>= L1` (support held).
    3. **Breakout:** First daily close strictly above `consol_high` (and above
       `SMA200` when `require_above_sma200=True`).
    4. **Stop:** Just below the pullback low (`stop_low`), minus `stop_buffer_atr * ATR14`.
    """
    if bar_idx < 2 or bar_idx >= len(closes):
        return None
    close_now = float(closes[bar_idx])
    close_prev = float(closes[bar_idx - 1])
    vol_now = float(volumes[bar_idx])
    if not (math.isfinite(close_now) and math.isfinite(close_prev) and close_now > 0.0 and vol_now > 0.0):
        return None

    atr_now = float(atr_vals[bar_idx]) if bar_idx < len(atr_vals) else float("nan")
    if not (math.isfinite(atr_now) and atr_now > 0.0):
        return None

    if require_above_sma200:
        if bar_idx >= len(sma200_vals):
            return None
        sma200_now = float(sma200_vals[bar_idx])
        if not math.isfinite(sma200_now) or close_now <= sma200_now:
            return None

    # Strictly causal confirmed pivots visible on `bar_idx`.
    known_lows = [p for p in pivot_lows if p.confirm_idx <= bar_idx]
    known_highs = [p for p in pivot_highs if p.confirm_idx <= bar_idx]
    if len(known_lows) < 2 or len(known_highs) < 2:
        return None

    # Must have a confirmed swing high after the trough — step backward through
    # confirmed lows strictly before the latest confirmed high to locate trough `L1`.
    latest_high = known_highs[-1]
    pre_high_lows = [p for p in known_lows if p.idx < latest_high.idx]
    if len(pre_high_lows) < 2:
        return None

    # Step backward from the low just before `latest_high` until hitting a higher low `L0`.
    trough_pos = len(pre_high_lows) - 1
    while trough_pos > 0 and pre_high_lows[trough_pos - 1].price <= pre_high_lows[trough_pos].price:
        trough_pos -= 1
    if trough_pos == 0:
        return None

    l1 = pre_high_lows[trough_pos]
    l0 = pre_high_lows[trough_pos - 1]
    if l1.price >= l0.price:
        return None

    # Consolidation highs = all confirmed highs strictly after trough `L1`.
    consol_highs = [p for p in known_highs if p.idx > l1.idx]
    if not consol_highs:
        return None
    ceil_piv = max(consol_highs, key=lambda p: p.price)
    consol_high = ceil_piv.price
    if consol_high <= l1.price:
        return None

    # Confirm a prior swing peak `H0` strictly before `L1` and above the consolidation ceiling.
    prior_highs = [p for p in known_highs if p.idx < l1.idx]
    if not prior_highs:
        return None
    peak_piv = max(prior_highs, key=lambda p: p.price)
    if peak_piv.price <= consol_high:
        return None

    # Fresh first daily close strictly above the consolidation ceiling.
    if close_now <= consol_high or close_prev > consol_high:
        return None
    for j in range(ceil_piv.idx + 1, bar_idx):
        cj = float(closes[j])
        if math.isfinite(cj) and cj > consol_high:
            return None

    # Stop anchor: pullback low after `ceil_piv` (confirmed low if present, else lowest bar low
    # between `ceil_piv` and yesterday — guaranteed >= 4x ATR pullback since `ceil_piv` is confirmed).
    post_ceil_lows = [p for p in known_lows if p.idx > ceil_piv.idx]
    if post_ceil_lows:
        stop_piv = post_ceil_lows[-1]
        stop_low = stop_piv.price
        stop_low_idx = stop_piv.idx
        # Ensure price did not undercut `stop_low` between the pivot and breakout.
        for j in range(stop_piv.idx + 1, bar_idx):
            lj = float(lows[j])
            if math.isfinite(lj) and lj > 0.0 and lj < stop_low:
                stop_low = lj
                stop_low_idx = j
    else:
        stop_low = float("inf")
        stop_low_idx = -1
        for j in range(ceil_piv.idx + 1, bar_idx):
            lj = float(lows[j])
            if math.isfinite(lj) and lj > 0.0 and lj < stop_low:
                stop_low = lj
                stop_low_idx = j
    if stop_low_idx < 0 or not math.isfinite(stop_low):
        return None

    # Support must have held at or above `L1` (no lower-low breakdown inside the consolidation).
    if stop_low < l1.price:
        return None

    initial_stop = compute_stop_price(pattern_low=stop_low, atr_value=atr_now, stop_buffer_atr=stop_buffer_atr)
    if initial_stop <= 0.0 or initial_stop >= close_now:
        return None

    stop_dist_frac = (close_now - initial_stop) / close_now
    if max_stop_pct > 0.0 and stop_dist_frac > max_stop_pct:
        return None

    pattern_type = "CONSOL_HIGHER_LOW" if stop_low > l1.price else "CONSOL_DOUBLE_BOTTOM"

    # Informational metrics (not used as arbitrary filter cutoffs).
    drop_pct = (peak_piv.price - l1.price) / peak_piv.price if peak_piv.price > 0.0 else 0.0
    box_height = (consol_high - l1.price) / consol_high if consol_high > 0.0 else 0.0
    base_bars = bar_idx - l1.idx

    v_start = max(0, bar_idx - 19)
    vol_slice = [float(volumes[k]) for k in range(v_start, bar_idx + 1) if math.isfinite(float(volumes[k]))]
    vol_ma20 = (sum(vol_slice) / len(vol_slice)) if vol_slice else vol_now
    vol_ratio = (vol_now / vol_ma20) if vol_ma20 > 0.0 else 1.0

    risk_per_share = close_now - initial_stop
    headroom_r = round((peak_piv.price - consol_high) / risk_per_share, 2) if risk_per_share > 0.0 else 0.0

    return {
        "bar_idx": bar_idx,
        "pattern_type": pattern_type,
        "close": close_now,
        "volume": vol_now,
        "initial_stop": initial_stop,
        "consol_low": round(stop_low, 2),
        "consol_high": round(consol_high, 2),
        "signal_high": round(consol_high, 2),
        "low1_idx": l1.idx,
        "low1_price": round(l1.price, 2),
        "low2_idx": stop_low_idx,
        "low2_price": round(stop_low, 2),
        "neckline_idx": ceil_piv.idx,
        "neckline_price": round(consol_high, 2),
        "peak_idx": peak_piv.idx,
        "peak_price": round(peak_piv.price, 2),
        "drop_pct": round(drop_pct * 100.0, 1),
        "base_bars": base_bars,
        "box_height_pct": round(box_height * 100.0, 2),
        "stop_distance_pct": round(stop_dist_frac * 100.0, 2),
        "vol_ratio": round(vol_ratio, 2),
        "headroom_r": headroom_r,
        "potential": round(vol_ratio, 2),
        "conviction": round(vol_ratio, 2),
        "cleanliness_score": round(vol_ratio, 2),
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
    Pure Dow-Theory Drop → Consolidation → Breakout strategy (Daily 1D):
    confirmed lower-low downtrend (L1 < L0, peak H0 > ceiling) -> confirmed
    bounce & support hold (>= L1) -> first close above consolidation ceiling
    and SMA200, 1% risk sizing (18% max weight, 20 max positions), QQQ cash
    sweep, and higher-low trailing stop (optional SPY > SMA200 off by default).
    """

    name = "reversal_breakout"
    timeframe = "daily"
    universe_scope = "all"
    description = (
        "Pure Dow-Theory Drop -> Consolidation -> Breakout using ATR-scaled confirmed swings "
        "(no arbitrary %/bar/ratio cutoffs), SMA200, 1% risk, QQQ sweep."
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
        max_stop_pct = float(getattr(cfg, "max_stop_pct", 0.0))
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

        req_above = bool(getattr(cfg, "require_above_sma200", True))
        stop_buf = float(getattr(cfg, "stop_buffer_atr", 0.1))
        max_stop = float(getattr(cfg, "max_stop_pct", 0.0))

        breakouts: dict[int, dict[str, Any]] = {}
        for bar_idx in range(max(min_bars - 1, 2), len(closes)):
            if float(vols[bar_idx]) <= 0.0 or float(closes[bar_idx]) < self.min_price(cfg):
                continue
            win_start = max(0, bar_idx - 19)
            dv20 = float(dv_cs[bar_idx + 1] - dv_cs[win_start]) / float(bar_idx + 1 - win_start)
            if dv20 < min_dv:
                continue

            setup = detect_dow_consolidation_breakout(
                bar_idx=bar_idx,
                highs=highs,
                lows=lows,
                closes=closes,
                volumes=vols,
                atr_vals=atr_vals,
                sma200_vals=sma200_vals,
                pivot_lows=pivot_lows,
                pivot_highs=pivot_highs,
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
        pivot_lows, pivot_highs = find_confirmed_pivots(
            highs,
            lows,
            atr_vals,
            zigzag_atr_mult=float(getattr(cfg, "zigzag_atr_mult", 4.0)),
        )
        setup = detect_dow_consolidation_breakout(
            bar_idx=bar_idx,
            highs=highs,
            lows=lows,
            closes=closes,
            volumes=vols,
            atr_vals=atr_vals,
            sma200_vals=sma200_vals,
            pivot_lows=pivot_lows,
            pivot_highs=pivot_highs,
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
