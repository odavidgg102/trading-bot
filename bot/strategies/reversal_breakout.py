"""
Reversal Breakout Strategy (`reversal_breakout`, Daily 1D)
==========================================================
Minimal, strictly causal Dow-Theory market-structure strategy with no arbitrary
percentage filters or magic scoring weights:

- **Major Swing Pivots (Causal ATR ZigZag):** A swing high or swing low is only
  confirmed once price reverses away from it by at least `zigzag_atr_mult * ATR14`
  (default `4.0`). Small pauses, inside ripples, and intraday chop are ignored,
  and confirmed swings strictly alternate `LOW -> HIGH -> LOW -> HIGH`.
- **Prior Clear Downtrend into `L1`** (strictly adjacent major swings + primary trend):
  - Major swing sequence `L0 -> H_prev -> L1 -> H` (where `H` is the neckline
    after `L1`) with lower major low (`L1 < L0`) and lower major high (`H < H_prev`).
  - Primary moving-average downtrend at `L1`: `close[L1] < SMA50[L1] < SMA200[L1]`
    and `SMA50[L1] < SMA50[L0]`.
- **Double Bottom vs Higher Low** (classified using 1 volatility unit = `ATR14`):
  - Uses `L2` whether already confirmed by ZigZag **or** still forming as the
    lowest low between the confirmed swing high `H` and the breakout bar
    (since `H` is confirmed, `L2` is already `>= zigzag_atr_mult * ATR14` below `H`).
  - **Double Bottom (`DOUBLE_BOTTOM`):** `|L2 - L1| <= db_tolerance_atr * ATR14`.
    Stop anchor = `min(L1, L2)`.
  - **Higher Low (`HIGHER_LOW`):** `L2 - L1 > db_tolerance_atr * ATR14` and `L2 < H`.
    Stop anchor = `L2`.
  - Otherwise (`L2` is a lower low): no reversal signal.
- **Entry:** First close strictly breaking above `H` since `L2` formed, with
  the pattern low unbroken since `L2`.
- **Stop Loss:** Just below the pattern low (`pattern_low - max(0.01, stop_buffer_atr * ATR14)`).
  Entries whose stop is wider than `max_stop_pct` (default `0.15` = 15%) are skipped
  so positions aren't shrunk into tiny slots by bloated stops.
- **Position Risk & Deployment:** Fixed **1% of account equity per trade**
  (`entry_notional_pct -> None`, `entry_risk_pct -> 0.01`), `max_positions = 20`
  (so capital can stay ~fully deployed at 1% risk per trade), and idle cash is
  swept into **`QQQ`** via `resolve_cash_sweep_ticker(default="QQQ")`.
- **Causal Quality Filter (Point-in-Time SEC EDGAR, `filed <= session_date`):**
  Requires operating company (`sec_sector_flag == 0`) with positive TTM
  Operating Income, positive TTM Free Cash Flow, and Piotroski F-Score
  `>= min_piotroski` (default `5`, when `piotroski_available >= 7`).
- **Trailing Stop:** Ratchets strictly upward just below each newly confirmed
  major swing low formed after entry (unchanged `4.0× ATR14` ZigZag).
- **Ranking:** Highest `piotroski_score`, then breakout participation (`vol_ratio`).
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
)
from strategies._sec_fundamentals import (
    FundamentalTimeline,
    get_fundamental_timeline,
    prefetch_fundamental_timelines,
)
from strategies.base import BaseStrategy, BaseStrategyConfig
from time_utils import day_i64_to_str, prepare_ohlcv_df, series_to_day_i64, to_day_i64, to_naive_market_ts


@dataclass(frozen=True)
class PivotPoint:
    """A confirmed swing high or swing low (strictly visible only at `confirm_idx`)."""

    idx: int
    price: float
    confirm_idx: int
    kind: str  # "LOW" or "HIGH"


@dataclass(frozen=True)
class ReversalBreakoutConfig(BaseStrategyConfig):
    """Minimal configuration for pure-structure Double Bottom / Higher Low breakouts."""

    timeframe: str = "daily"
    zigzag_atr_mult: float = 4.0
    db_tolerance_atr: float = 1.0
    stop_buffer_atr: float = 0.1
    max_stop_pct: float = 0.15
    risk_per_trade: float = 0.01
    max_open_positions: int = 20
    cash_sweep_symbol: str | None = "QQQ"
    use_quality_filter: bool = True
    min_piotroski: int = 5

    @property
    def min_strategy_bars(self) -> int:
        return 200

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
            db_tolerance_atr=float(os.environ.get("RB_DB_TOLERANCE_ATR", 1.0)),
            stop_buffer_atr=float(os.environ.get("RB_STOP_BUFFER_ATR", 0.1)),
            max_stop_pct=float(os.environ.get("RB_MAX_STOP_PCT", 0.15)),
            risk_per_trade=float(os.environ.get("RB_RISK_PER_TRADE", 0.01)),
            max_open_positions=int(os.environ.get("RB_MAX_POSITIONS", 20)),
            cash_sweep_symbol=resolve_cash_sweep_ticker(default="QQQ"),
            use_quality_filter=resolve_bool_override("RB_USE_QUALITY_FILTER", True),
            min_piotroski=int(os.environ.get("RB_MIN_PIOTROSKI", 5)),
        )


def find_confirmed_pivots(
    highs: Sequence[float],
    lows: Sequence[float],
    atr_vals: Sequence[float],
    zigzag_atr_mult: float = 4.0,
) -> tuple[list[PivotPoint], list[PivotPoint]]:
    """
    Strictly causal ATR-based ZigZag major swing detector.

    A swing high or swing low is confirmed ONLY once price reverses away from
    it by at least `zigzag_atr_mult * ATR14[confirm_idx]`. Confirmed swings
    strictly alternate `LOW -> HIGH -> LOW -> HIGH` in chronological order,
    eliminating minor ripples and sideways chop.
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


def detect_reversal_setup_at_bar(
    bar_idx: int,
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    volumes: Sequence[float],
    pivot_lows: Sequence[PivotPoint],
    pivot_highs: Sequence[PivotPoint],
    atr_vals: Sequence[float],
    sma50_vals: Sequence[float],
    sma200_vals: Sequence[float],
    *,
    db_tolerance_atr: float = 1.0,
    stop_buffer_atr: float = 0.1,
    max_stop_pct: float = 0.15,
    merged_pivots: Sequence[PivotPoint] | None = None,
    piv_end_pos: int | None = None,
) -> dict[str, Any] | None:
    """
    Strictly causal check for the first Double Bottom or Higher Low breakout
    after a clear Dow-Theory + primary SMA downtrend.

    Handles both:
    - Confirmed `L2`: trailing alternating sequence `L0 -> H_prev -> L1 -> H -> L2`
    - Pending `L2`: trailing alternating sequence `L0 -> H_prev -> L1 -> H`, where
      `L2` is the lowest low strictly between confirmed `H` and the breakout bar
      (already `>= zigzag_atr_mult * ATR14` below `H` because `H` is confirmed).
    """
    if bar_idx < 2 or bar_idx >= len(closes):
        return None
    close_now = float(closes[bar_idx])
    close_prev = float(closes[bar_idx - 1])
    vol_now = float(volumes[bar_idx])
    if not (math.isfinite(close_now) and math.isfinite(close_prev) and close_now > 0.0 and vol_now > 0.0):
        return None

    if merged_pivots is None:
        all_pivs = sorted(list(pivot_lows) + list(pivot_highs), key=lambda p: (p.confirm_idx, p.idx))
        confirmed = [p for p in all_pivs if p.confirm_idx <= bar_idx]
    elif piv_end_pos is None:
        confirmed = [p for p in merged_pivots if p.confirm_idx <= bar_idx]
    else:
        confirmed = merged_pivots[:piv_end_pos]

    if len(confirmed) < 4:
        return None

    last_piv = confirmed[-1]
    l2_idx: int
    l2_price: float
    if last_piv.kind == "LOW":
        if len(confirmed) < 5:
            return None
        l0, h_prev, l1, neckline, l2 = confirmed[-5:]
        if not (
            l0.kind == "LOW"
            and h_prev.kind == "HIGH"
            and l1.kind == "LOW"
            and neckline.kind == "HIGH"
            and l2.kind == "LOW"
        ):
            return None
        l2_idx = l2.idx
        l2_price = l2.price
        if l2_idx >= bar_idx:
            return None
    else:
        # Pending L2: the breakout bar closes above confirmed H, so the lowest
        # low between H.idx and bar_idx is the intervening pullback low L2.
        l0, h_prev, l1, neckline = confirmed[-4:]
        if not (
            l0.kind == "LOW"
            and h_prev.kind == "HIGH"
            and l1.kind == "LOW"
            and neckline.kind == "HIGH"
        ):
            return None
        if neckline.idx + 1 >= bar_idx:
            return None
        l2_idx = neckline.idx + 1
        l2_price = float(lows[l2_idx])
        for k in range(neckline.idx + 2, bar_idx):
            lk = float(lows[k])
            if math.isfinite(lk) and lk > 0.0 and lk < l2_price:
                l2_price = lk
                l2_idx = k

    if neckline.price <= 0.0 or not (math.isfinite(l2_price) and l2_price > 0.0):
        return None

    # 1. Clear adjacent Dow-Theory downtrend leading into L1 (no all-history max).
    if not (l1.price < l0.price and neckline.price < h_prev.price):
        return None

    # 2. Primary moving-average downtrend at L1 (below falling 50-DMA underneath 200-DMA).
    if l1.idx >= len(sma50_vals) or l1.idx >= len(sma200_vals) or l0.idx >= len(sma50_vals):
        return None
    sma50_l1 = float(sma50_vals[l1.idx])
    sma200_l1 = float(sma200_vals[l1.idx])
    sma50_l0 = float(sma50_vals[l0.idx])
    if not (math.isfinite(sma50_l1) and math.isfinite(sma200_l1) and math.isfinite(sma50_l0)):
        return None
    if not (float(closes[l1.idx]) < sma50_l1 < sma200_l1 and sma50_l1 < sma50_l0):
        return None

    # Fresh breakout: first close strictly above neckline since L2 formed.
    if close_now <= neckline.price or close_prev > neckline.price:
        return None
    for k in range(l2_idx, bar_idx):
        if float(closes[k]) > neckline.price:
            return None

    atr_now = float(atr_vals[bar_idx]) if bar_idx < len(atr_vals) else float("nan")
    tol = db_tolerance_atr * atr_now if math.isfinite(atr_now) and atr_now > 0.0 else 0.0

    # Mutually exclusive classification: Double Bottom vs Higher Low vs Lower Low.
    diff = l2_price - l1.price
    if abs(diff) <= tol and max(l1.price, l2_price) < neckline.price:
        pattern_type = "DOUBLE_BOTTOM"
        pattern_low = min(l1.price, l2_price)
    elif diff > tol and l2_price < neckline.price:
        pattern_type = "HIGHER_LOW"
        pattern_low = l2_price
    else:
        return None

    # Pattern low must have remained unbroken from L2 through the breakout bar.
    for k in range(l2_idx + 1, bar_idx + 1):
        if float(lows[k]) < pattern_low:
            return None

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
    headroom_r = round((neckline.price - pattern_low) / risk_per_share, 2) if risk_per_share > 0.0 else 0.0
    stop_distance_pct = round((risk_per_share / close_now) * 100.0, 2)

    return {
        "bar_idx": bar_idx,
        "pattern_type": pattern_type,
        "close": close_now,
        "volume": vol_now,
        "initial_stop": initial_stop,
        "consol_low": round(pattern_low, 2),
        "consol_high": round(neckline.price, 2),
        "signal_high": round(neckline.price, 2),
        "low1_idx": l1.idx,
        "low1_price": round(l1.price, 2),
        "low2_idx": l2_idx,
        "low2_price": round(l2_price, 2),
        "neckline_idx": neckline.idx,
        "neckline_price": round(neckline.price, 2),
        "stop_distance_pct": stop_distance_pct,
        "vol_ratio": round(vol_ratio, 2),
        "headroom_r": headroom_r,
        "potential": round(vol_ratio, 2),
        "conviction": round(vol_ratio, 2),
        "cleanliness_score": round(vol_ratio, 2),
        "is_recovery_base": True,
    }


def compute_trailing_stop_from_pivots(
    current_stop: float,
    close_now: float,
    entry_idx: int,
    last_idx: int,
    pivot_lows: Sequence[PivotPoint],
    atr_now: float,
    *,
    stop_buffer_atr: float = 0.1,
) -> tuple[float | None, PivotPoint | None]:
    """Ratchet stop strictly upward just below any newly confirmed swing low after entry."""
    best_stop: float | None = None
    best_pivot: PivotPoint | None = None
    for p in pivot_lows:
        if p.confirm_idx > last_idx:
            break
        if p.idx <= entry_idx:
            continue
        cand_stop = compute_stop_price(pattern_low=p.price, atr_value=atr_now, stop_buffer_atr=stop_buffer_atr)
        if cand_stop > current_stop and cand_stop < close_now:
            if best_stop is None or cand_stop > best_stop:
                best_stop = cand_stop
                best_pivot = p
    return best_stop, best_pivot


class ReversalBreakoutStrategy(BaseStrategy):
    """
    Daily 1D Dow-Theory reversal strategy: Double Bottom or Downtrend Higher Low,
    enter on the first close above the previous swing high, stop just below that
    low, risk 1% of account equity per trade, trail under new confirmed swing lows.
    """

    name = "reversal_breakout"
    timeframe = "daily"
    universe_scope = "all"
    description = (
        "ATR ZigZag Double Bottom & Higher Low breakouts with max stop cap, "
        "1% risk per trade (20 max positions), QQQ cash sweep, and SEC quality filter."
    )

    def __init__(self) -> None:
        self._timelines: dict[str, FundamentalTimeline | None] = {}

    def set_quality_timelines(self, timelines: dict[str, FundamentalTimeline | None]) -> None:
        """Inject preloaded/synthetic point-in-time SEC timelines (useful in tests)."""
        self._timelines = {
            str(k).upper().strip().replace(".", "-"): v for k, v in timelines.items()
        }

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

    def entry_risk_pct(self, cand: dict[str, Any], cfg: Any) -> float:
        return float(getattr(cfg, "risk_per_trade", 0.01))

    def entry_notional_pct(self, cand: dict[str, Any], cfg: Any) -> float | None:
        return None

    def cash_sweep_ticker(self, cfg: Any) -> str | None:
        return getattr(cfg, "cash_sweep_symbol", None)

    def prefetch_backtest_data(
        self,
        tickers: list[str],
        start_ts: pd.Timestamp,
        end_ts: pd.Timestamp,
        cfg: Any,
    ) -> None:
        if not bool(getattr(cfg, "use_quality_filter", True)):
            return
        missing = [
            str(t).upper().strip().replace(".", "-")
            for t in tickers
            if str(t).upper().strip().replace(".", "-") not in self._timelines
        ]
        if missing:
            loaded = prefetch_fundamental_timelines(missing)
            self._timelines.update(loaded)

    def _quality_snapshot_for(self, ticker: str, day_i64: int) -> dict[str, float] | None:
        tk = str(ticker or "").upper().strip().replace(".", "-")
        if not tk:
            return None
        if tk not in self._timelines:
            self._timelines[tk] = get_fundamental_timeline(tk)
        tl = self._timelines.get(tk)
        if tl is None:
            return None
        return tl.as_of(day_i64)

    def accept_candidate(self, cand: dict[str, Any], cfg: Any) -> tuple[bool, str]:
        max_stop_pct = float(getattr(cfg, "max_stop_pct", 0.15))
        close_px = float(cand.get("close", 0.0))
        init_stop = float(cand.get("initial_stop", 0.0))
        if max_stop_pct > 0.0 and close_px > 0.0:
            stop_frac = (close_px - init_stop) / close_px
            if stop_frac > max_stop_pct:
                return False, f"stop {stop_frac * 100:.1f}% > max {max_stop_pct * 100:.1f}%"

        if not bool(getattr(cfg, "use_quality_filter", True)):
            return True, ""

        tk = str(cand.get("ticker", "") or "").upper().strip()
        cand_date = cand.get("date")
        if not tk or cand_date is None:
            return False, "missing ticker/date for quality filter"

        snap = self._quality_snapshot_for(tk, to_day_i64(cand_date))
        if snap is None:
            return False, "missing SEC fundamentals"
        if float(snap.get("sec_sector_flag", 0.0)) != 0.0:
            return False, "non-operating sector (bank/REIT/utility)"

        ttm_op = float(snap.get("ttm_op_income", float("nan")))
        ttm_fcf = float(snap.get("ttm_fcf", float("nan")))
        if not (math.isfinite(ttm_op) and ttm_op > 0.0):
            return False, "non-positive TTM operating income"
        if not (math.isfinite(ttm_fcf) and ttm_fcf > 0.0):
            return False, "non-positive TTM free cash flow"

        min_pio = int(getattr(cfg, "min_piotroski", 5))
        pio_avail = float(snap.get("piotroski_available", 0.0))
        pio_score = float(snap.get("piotroski_score", float("nan")))
        if min_pio > 0 and pio_avail >= 7.0 and math.isfinite(pio_score) and pio_score < min_pio:
            return False, f"Piotroski {int(pio_score)}/{int(pio_avail)} < {min_pio}"

        cand["piotroski_score"] = int(pio_score) if math.isfinite(pio_score) else None
        cand["piotroski_available"] = int(pio_avail) if math.isfinite(pio_avail) else 0
        cand["ttm_fcf"] = round(ttm_fcf, 2)
        cand["ttm_op_income"] = round(ttm_op, 2)
        return True, ""

    def rank_key(self, cand: dict[str, Any]) -> tuple[Any, ...]:
        pio = cand.get("piotroski_score")
        pio_val = float(pio) if pio is not None and math.isfinite(float(pio)) else -1.0
        return (
            -pio_val,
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
        pivot_lows, pivot_highs = find_confirmed_pivots(
            highs,
            lows,
            atr_vals,
            zigzag_atr_mult=float(getattr(cfg, "zigzag_atr_mult", 4.0)),
        )
        merged_pivots = sorted(pivot_lows + pivot_highs, key=lambda p: (p.confirm_idx, p.idx))
        sma50_vals = compute_sma(closes, window=50)
        sma200_vals = compute_sma(closes, window=200)

        dv = closes * vols
        dv_cs = np.empty(len(dv) + 1, dtype=float)
        dv_cs[0] = 0.0
        np.cumsum(dv, out=dv_cs[1:])

        breakouts: dict[int, dict[str, Any]] = {}
        piv_pos = 0
        n_pivs = len(merged_pivots)

        for bar_idx in range(max(min_bars - 1, 2), len(closes)):
            while piv_pos < n_pivs and merged_pivots[piv_pos].confirm_idx <= bar_idx:
                piv_pos += 1
            if piv_pos < 4:
                continue

            if float(vols[bar_idx]) <= 0.0 or float(closes[bar_idx]) < self.min_price(cfg):
                continue
            win_start = max(0, bar_idx - 19)
            dv20 = float(dv_cs[bar_idx + 1] - dv_cs[win_start]) / float(bar_idx + 1 - win_start)
            if dv20 < min_dv:
                continue

            setup = detect_reversal_setup_at_bar(
                bar_idx=bar_idx,
                highs=highs,
                lows=lows,
                closes=closes,
                volumes=vols,
                pivot_lows=pivot_lows,
                pivot_highs=pivot_highs,
                atr_vals=atr_vals,
                sma50_vals=sma50_vals,
                sma200_vals=sma200_vals,
                db_tolerance_atr=float(getattr(cfg, "db_tolerance_atr", 1.0)),
                stop_buffer_atr=float(getattr(cfg, "stop_buffer_atr", 0.1)),
                max_stop_pct=float(getattr(cfg, "max_stop_pct", 0.15)),
                merged_pivots=merged_pivots,
                piv_end_pos=piv_pos,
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
            "sma50_vals": sma50_vals,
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
        return self._build_candidate(
            setup=setup,
            dates_d=precomp["dates_d"],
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

        atr_vals = compute_atr14(highs, lows, closes, period=14)
        pivot_lows, pivot_highs = find_confirmed_pivots(
            highs,
            lows,
            atr_vals,
            zigzag_atr_mult=float(getattr(cfg, "zigzag_atr_mult", 4.0)),
        )
        sma50_vals = compute_sma(closes, window=50)
        sma200_vals = compute_sma(closes, window=200)
        setup = detect_reversal_setup_at_bar(
            bar_idx=bar_idx,
            highs=highs,
            lows=lows,
            closes=closes,
            volumes=vols,
            pivot_lows=pivot_lows,
            pivot_highs=pivot_highs,
            atr_vals=atr_vals,
            sma50_vals=sma50_vals,
            sma200_vals=sma200_vals,
            db_tolerance_atr=float(getattr(cfg, "db_tolerance_atr", 1.0)),
            stop_buffer_atr=float(getattr(cfg, "stop_buffer_atr", 0.1)),
            max_stop_pct=float(getattr(cfg, "max_stop_pct", 0.15)),
        )
        if setup is None:
            return {"date": None}

        return self._build_candidate(
            setup=setup,
            dates_d=series_to_day_i64(work["Date"]),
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
            "stop_distance_pct": round(float(cand.get("stop_distance_pct", 0.0)), 2),
            "piotroski_score": cand.get("piotroski_score"),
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

        new_stop, piv = compute_trailing_stop_from_pivots(
            current_stop=current_stop,
            close_now=close_now,
            entry_idx=entry_idx,
            last_idx=last_idx,
            pivot_lows=pivot_lows,
            atr_now=atr_now,
            stop_buffer_atr=float(getattr(cfg, "stop_buffer_atr", 0.1)),
        )
        if new_stop is None or piv is None:
            return None

        piv_date = day_i64_to_str(int(dates_d[piv.idx]))
        return {
            "new_stop": new_stop,
            "reason": f"Higher swing low @ ${piv.price:.2f} ({piv_date})",
            "last_range_end_date": piv_date,
        }
