"""
Reversal Breakout Strategy (`reversal_breakout`, Daily 1D)
==========================================================
Minimal, strictly causal Dow-Theory market-structure strategy with no arbitrary
percentage filters or magic scoring weights:

- **Swing Pivots:** Confirmed swing highs/lows using `pivot_bars` (default 5,
  one trading week on each side). A pivot at `i` is only visible at `i + pivot_bars`.
- **Prior Clear Downtrend into `L1`** (strictly consecutive swings + primary trend, no all-history `max()` or fallback):
  - Consecutive confirmed swing lows immediately preceding `L2`: `L_prev2 > L_prev1 > L1`.
  - Consecutive confirmed swing highs strictly between them: `H_prev2 > H_prev1 > H` (where `H` is the neckline between `L1` and `L2`).
  - Primary moving-average downtrend at `L1`: `close[L1] < SMA50[L1] < SMA200[L1]` and `SMA50[L1] < SMA50[L_prev1]`.
- **Double Bottom vs Higher Low** (classified using 1 volatility unit = `ATR14`):
  - **Double Bottom (`DOUBLE_BOTTOM`):** `|L2 - L1| <= db_tolerance_atr * ATR14`.
    Stop anchor = `min(L1, L2)`.
  - **Higher Low (`HIGHER_LOW`):** `L2 - L1 > db_tolerance_atr * ATR14` and `L2 < H`.
    Stop anchor = `L2`.
  - Otherwise (`L2` is a lower low): no reversal signal.
- **Entry:** First close strictly breaking above `H` since `L2` formed, with
  the pattern low unbroken since `L2`.
- **Stop Loss:** Just below the pattern low (`pattern_low - max(0.01, stop_buffer_atr * ATR14)`).
- **Position Risk:** Fixed **1% of account equity per trade** (`entry_notional_pct -> None`,
  `entry_risk_pct -> 0.01`).
- **Trailing Stop:** Ratchets strictly upward just below each newly confirmed
  higher swing low formed after entry.
- **Tie-Break Ranking:** Pure breakout participation (`volume / 20-bar avg volume`),
  no composite score weights.

Only 4 explicit parameters exist across the entire strategy:
1. `risk_per_trade = 0.01` (user-specified)
2. `pivot_bars = 5` (swing definition: 1 trading week left/right)
3. `db_tolerance_atr = 1.0` (1 normal day's range separating Double Bottom from Higher/Lower Low)
4. `stop_buffer_atr = 0.1` (tiny volatility cushion placing the stop just below the low)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any, Sequence

import numpy as np
import pandas as pd

from strategies._common import NON_EQUITY_EXCLUSIONS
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
    pivot_bars: int = 5
    db_tolerance_atr: float = 1.0
    stop_buffer_atr: float = 0.1
    risk_per_trade: float = 0.01

    @property
    def min_strategy_bars(self) -> int:
        return max(200, 8 * self.pivot_bars + 2)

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
            pivot_bars=int(os.environ.get("RB_PIVOT_BARS", 5)),
            db_tolerance_atr=float(os.environ.get("RB_DB_TOLERANCE_ATR", 1.0)),
            stop_buffer_atr=float(os.environ.get("RB_STOP_BUFFER_ATR", 0.1)),
            risk_per_trade=float(os.environ.get("RB_RISK_PER_TRADE", 0.01)),
        )


def find_confirmed_pivots(
    highs: Sequence[float],
    lows: Sequence[float],
    pivot_bars: int = 5,
) -> tuple[list[PivotPoint], list[PivotPoint]]:
    """
    Identify strictly causal symmetric swing lows and swing highs.

    A pivot at `i` is confirmed strictly at `confirm_idx = i + pivot_bars`:
    - Low: strictly `<` every bar in `[i - pivot_bars, i - 1]` and `<=` every bar
      in `[i + 1, i + pivot_bars]`.
    - High: strictly `>` every bar in `[i - pivot_bars, i - 1]` and `>=` every bar
      in `[i + 1, i + pivot_bars]`.
    """
    n = min(len(highs), len(lows))
    pivot_lows: list[PivotPoint] = []
    pivot_highs: list[PivotPoint] = []
    if pivot_bars < 1 or n < 2 * pivot_bars + 1:
        return pivot_lows, pivot_highs

    for i in range(pivot_bars, n - pivot_bars):
        lo = float(lows[i])
        hi = float(highs[i])
        if math.isfinite(lo) and lo > 0.0:
            is_low = True
            for j in range(i - pivot_bars, i):
                vj = float(lows[j])
                if not math.isfinite(vj) or lo >= vj:
                    is_low = False
                    break
            if is_low:
                for j in range(i + 1, i + pivot_bars + 1):
                    vj = float(lows[j])
                    if not math.isfinite(vj) or lo > vj:
                        is_low = False
                        break
            if is_low:
                pivot_lows.append(PivotPoint(idx=i, price=lo, confirm_idx=i + pivot_bars, kind="LOW"))

        if math.isfinite(hi) and hi > 0.0:
            is_high = True
            for j in range(i - pivot_bars, i):
                vj = float(highs[j])
                if not math.isfinite(vj) or hi <= vj:
                    is_high = False
                    break
            if is_high:
                for j in range(i + 1, i + pivot_bars + 1):
                    vj = float(highs[j])
                    if not math.isfinite(vj) or hi < vj:
                        is_high = False
                        break
            if is_high:
                pivot_highs.append(PivotPoint(idx=i, price=hi, confirm_idx=i + pivot_bars, kind="HIGH"))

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


def _highest_high_between(
    pivot_highs: Sequence[PivotPoint],
    start_idx: int,
    end_idx: int,
) -> PivotPoint | None:
    """Return the highest confirmed swing high strictly inside `(start_idx, end_idx)`."""
    best: PivotPoint | None = None
    for h in pivot_highs:
        if h.idx <= start_idx:
            continue
        if h.idx >= end_idx:
            break
        if best is None or h.price > best.price:
            best = h
    return best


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
    low_end_pos: int | None = None,
    high_end_pos: int | None = None,
) -> dict[str, Any] | None:
    """
    Strictly causal check for a fresh Double Bottom or Downtrend Higher Low
    breakout on `bar_idx` after a clear Dow-Theory + primary SMA downtrend.
    """
    if bar_idx < 2 or bar_idx >= len(closes):
        return None
    close_now = float(closes[bar_idx])
    close_prev = float(closes[bar_idx - 1])
    vol_now = float(volumes[bar_idx])
    if not (math.isfinite(close_now) and math.isfinite(close_prev) and close_now > 0.0 and vol_now > 0.0):
        return None

    confirmed_lows = (
        [p for p in pivot_lows if p.confirm_idx <= bar_idx]
        if low_end_pos is None
        else pivot_lows[:low_end_pos]
    )
    confirmed_highs = (
        [p for p in pivot_highs if p.confirm_idx <= bar_idx]
        if high_end_pos is None
        else pivot_highs[:high_end_pos]
    )
    if len(confirmed_lows) < 4 or len(confirmed_highs) < 3:
        return None

    l_prev2 = confirmed_lows[-4]
    l_prev1 = confirmed_lows[-3]
    l1 = confirmed_lows[-2]
    l2 = confirmed_lows[-1]
    if l2.idx >= bar_idx:
        return None

    h_prev2 = _highest_high_between(confirmed_highs, l_prev2.idx, l_prev1.idx)
    h_prev1 = _highest_high_between(confirmed_highs, l_prev1.idx, l1.idx)
    neckline = _highest_high_between(confirmed_highs, l1.idx, l2.idx)
    if h_prev2 is None or h_prev1 is None or neckline is None or neckline.price <= 0.0:
        return None

    # 1. Clear consecutive Dow-Theory downtrend leading into L1 (strictly adjacent swings).
    if not (l_prev2.price > l_prev1.price > l1.price):
        return None
    if not (h_prev2.price > h_prev1.price > neckline.price):
        return None

    # 2. Primary moving-average downtrend at L1 (below falling 50-DMA underneath 200-DMA).
    if l1.idx >= len(sma50_vals) or l1.idx >= len(sma200_vals):
        return None
    sma50_l1 = float(sma50_vals[l1.idx])
    sma200_l1 = float(sma200_vals[l1.idx])
    sma50_prev = float(sma50_vals[l_prev1.idx])
    if not (math.isfinite(sma50_l1) and math.isfinite(sma200_l1) and math.isfinite(sma50_prev)):
        return None
    if not (float(closes[l1.idx]) < sma50_l1 < sma200_l1 and sma50_l1 < sma50_prev):
        return None

    # Fresh breakout: first close strictly above neckline since L2 formed.
    if close_now <= neckline.price or close_prev > neckline.price:
        return None
    for k in range(l2.idx, bar_idx):
        if float(closes[k]) > neckline.price:
            return None

    atr_now = float(atr_vals[bar_idx]) if bar_idx < len(atr_vals) else float("nan")
    tol = db_tolerance_atr * atr_now if math.isfinite(atr_now) and atr_now > 0.0 else 0.0

    # Mutually exclusive classification: Double Bottom vs Higher Low vs Lower Low.
    diff = l2.price - l1.price
    if abs(diff) <= tol and max(l1.price, l2.price) < neckline.price:
        pattern_type = "DOUBLE_BOTTOM"
        pattern_low = min(l1.price, l2.price)
    elif diff > tol and l2.price < neckline.price:
        pattern_type = "HIGHER_LOW"
        pattern_low = l2.price
    else:
        return None

    # Pattern low must have remained unbroken from L2 through the breakout bar.
    for k in range(l2.idx + 1, bar_idx + 1):
        if float(lows[k]) < pattern_low:
            return None

    initial_stop = compute_stop_price(pattern_low=pattern_low, atr_value=atr_now, stop_buffer_atr=stop_buffer_atr)
    if initial_stop <= 0.0 or initial_stop >= close_now:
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
        "low2_idx": l2.idx,
        "low2_price": round(l2.price, 2),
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
        "Pure-structure Double Bottom & Downtrend Higher Low breakouts above prior swing high, "
        "stop just below the low, 1% account risk per trade."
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
        return int(getattr(cfg, "min_strategy_bars", 30))

    def entry_risk_pct(self, cand: dict[str, Any], cfg: Any) -> float:
        return float(getattr(cfg, "risk_per_trade", 0.01))

    def entry_notional_pct(self, cand: dict[str, Any], cfg: Any) -> float | None:
        return None

    def cash_sweep_ticker(self, cfg: Any) -> str | None:
        return None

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
        p_bars = int(getattr(cfg, "pivot_bars", 5))
        pivot_lows, pivot_highs = find_confirmed_pivots(highs, lows, pivot_bars=p_bars)
        atr_vals = compute_atr14(highs, lows, closes, period=14)
        sma50_vals = compute_sma(closes, window=50)
        sma200_vals = compute_sma(closes, window=200)

        dv = closes * vols
        dv_cs = np.empty(len(dv) + 1, dtype=float)
        dv_cs[0] = 0.0
        np.cumsum(dv, out=dv_cs[1:])

        breakouts: dict[int, dict[str, Any]] = {}
        low_pos = 0
        high_pos = 0
        n_lows = len(pivot_lows)
        n_highs = len(pivot_highs)

        for bar_idx in range(max(min_bars - 1, 2), len(closes)):
            while low_pos < n_lows and pivot_lows[low_pos].confirm_idx <= bar_idx:
                low_pos += 1
            while high_pos < n_highs and pivot_highs[high_pos].confirm_idx <= bar_idx:
                high_pos += 1
            if low_pos < 4 or high_pos < 3:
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
                low_end_pos=low_pos,
                high_end_pos=high_pos,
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

        pivot_lows, pivot_highs = find_confirmed_pivots(
            highs,
            lows,
            pivot_bars=int(getattr(cfg, "pivot_bars", 5)),
        )
        atr_vals = compute_atr14(highs, lows, closes, period=14)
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
            pivot_lows, _ = find_confirmed_pivots(
                arrays["high"],
                arrays["low"],
                pivot_bars=int(getattr(cfg, "pivot_bars", 5)),
            )
            atr_vals = compute_atr14(arrays["high"], arrays["low"], arrays["close"], period=14)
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
