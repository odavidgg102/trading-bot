"""
Cross-Sectional Risk-Adjusted Momentum Strategy (`reversal_breakout`, Daily 1D)
===============================================================================
Strictly causal textbook **52-Week High × 6-Month Risk-Adjusted Momentum**
leader rotation designed for **tax-efficient compounding (Israeli 25% real
capital-gains tax)** with **zero arbitrary box-height, drop-%, or volume-spike
thresholds**:

1. **Structural Uptrend Filter (no falling knives or dead-cat bounces):**
   - Liquid US equity (`close >= MIN_PRICE`, 20-day avg dollar volume >=
     `MIN_DOLLAR_VOL`) trading strictly above its 200-day moving average
     (`close > SMA200`).
2. **Cross-Sectional Leader Ranking (George & Hwang 2004 × Sharpe Momentum):**
   - `near_52w = close[t] / max(highs[t - 252 : t])` (proximity to prior 1Y high)
   - `rs_126_sharpe = ret_126 / (std_126 * sqrt(126))` (6-month risk-adjusted
     return; zero-volatility buyout pegs are skipped)
   - `momentum_score = near_52w * rs_126_sharpe`
   - Flat, sideways range-bound stocks score near zero and are structurally
     excluded from top-20 leadership without hard-coded chop cutoffs.
3. **Volatility-Parity Risk Sizing & Wide Protective Stop:**
   - Initial protective stop placed at `close - 4.0 × ATR14` (`RB_STOP_ATR_MULT`).
   - Native `1%` account risk per trade (`RB_RISK_PER_TRADE=0.01`) automatically
     scales position size inversely with volatility (`weight ∝ 1 / ATR%`),
     capped at `12%` max weight (`RB_MAX_POSITION_WEIGHT=0.12`) across `20`
     positions (`RB_MAX_POSITIONS=20`).
   - Idle cash sweeps into `QQQ` (`CASH_SWEEP_TICKER=QQQ`).
4. **Low-Turnover Quarterly Rank-Decay Review (Tax Efficiency):**
   - Between reviews, only the hard `4.0× ATR14` protective stop exits a trade.
   - Every ~1 quarter (`RB_REVIEW_INTERVAL_BARS=60`, aligned with month-start
     scans in backtests), each due position is kept as long as it remains above
     `SMA200` and inside the top `3 × max_positions` (= top `60`,
     `RB_RANK_BUFFER_MULT=3`) leaders — letting true winners compound
     tax-deferred.
   - In backtests (`precompute_history`), full cross-sectional scans are indexed
     on the first trading day of each calendar month (~12×/yr) so empty slots
     refill promptly while keeping multi-year replays fast. In live daily mode
     (`evaluate_entry`), open slots can refill on any trading session.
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
)


@dataclass(frozen=True)
class ReversalBreakoutConfig(BaseStrategyConfig):
    """Configuration for 52W-High × 6M Risk-Adjusted Momentum rotation."""

    timeframe: str = "daily"
    mom_window: int = 126
    high_window: int = 252
    sma_window: int = 200
    atr_period: int = 14
    stop_atr_mult: float = 4.0
    review_interval_bars: int = 60
    rank_buffer_mult: int = 3
    risk_per_trade: float = 0.01
    max_pos_weight: float = 0.12
    max_open_positions: int = 20
    cash_sweep_symbol: str | None = "QQQ"
    use_spy_regime: bool = False

    @property
    def rank_buffer(self) -> int:
        return max(int(self.max_open_positions), int(self.max_open_positions) * max(1, int(self.rank_buffer_mult)))

    @property
    def min_strategy_bars(self) -> int:
        return max(int(self.high_window), int(self.sma_window), int(self.mom_window)) + 1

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
            mom_window=max(20, int(os.environ.get("RB_MOM_WINDOW", 126))),
            high_window=max(63, int(os.environ.get("RB_HIGH_WINDOW", 252))),
            sma_window=max(50, int(os.environ.get("RB_SMA_WINDOW", 200))),
            atr_period=max(5, int(os.environ.get("RB_ATR_PERIOD", 14))),
            stop_atr_mult=max(0.5, float(os.environ.get("RB_STOP_ATR_MULT", 4.0))),
            review_interval_bars=max(1, int(os.environ.get("RB_REVIEW_INTERVAL_BARS", 60))),
            rank_buffer_mult=max(1, int(os.environ.get("RB_RANK_BUFFER_MULT", 3))),
            risk_per_trade=max(0.001, float(os.environ.get("RB_RISK_PER_TRADE", 0.01))),
            max_pos_weight=max(0.01, float(os.environ.get("RB_MAX_POSITION_WEIGHT", 0.12))),
            max_open_positions=max(1, int(os.environ.get("RB_MAX_POSITIONS", 20))),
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


def _month_key_from_day_i64(day_i64: int) -> int:
    """Fast year-month key (`YYYY * 100 + MM`) from UTC midnight epoch-day integer."""
    # Convert epoch day -> ordinal via Python's date ordinal offset (1970-01-01 = 719163)
    dt = pd.Timestamp.fromordinal(719163 + int(day_i64))
    return dt.year * 100 + dt.month


def compute_momentum_setup(
    bar_idx: int,
    highs: Sequence[float],
    closes: Sequence[float],
    volumes: Sequence[float],
    atr_vals: Sequence[float],
    sma_vals: Sequence[float],
    *,
    mom_window: int = 126,
    high_window: int = 252,
    stop_atr_mult: float = 4.0,
) -> dict[str, Any] | None:
    """
    Strictly causal 52-week-high proximity × 6-month risk-adjusted momentum
    evaluator at `bar_idx`.
    """
    need = max(int(mom_window), int(high_window))
    if bar_idx < need or bar_idx >= len(closes):
        return None

    close_now = float(closes[bar_idx])
    vol_now = float(volumes[bar_idx])
    if not (math.isfinite(close_now) and close_now > 0.0 and math.isfinite(vol_now) and vol_now > 0.0):
        return None

    if bar_idx >= len(sma_vals):
        return None
    sma_now = float(sma_vals[bar_idx])
    if not math.isfinite(sma_now) or close_now <= sma_now:
        return None

    atr_now = float(atr_vals[bar_idx]) if bar_idx < len(atr_vals) else float("nan")
    if not (math.isfinite(atr_now) and atr_now > 0.0):
        return None

    base_close = float(closes[bar_idx - mom_window])
    if not (math.isfinite(base_close) and base_close > 0.0):
        return None
    ret_mom = (close_now / base_close) - 1.0

    # Realized daily return volatility over `[bar_idx - mom_window + 1, bar_idx]`
    start_r = bar_idx - mom_window + 1
    rets: list[float] = []
    for k in range(start_r, bar_idx + 1):
        c_prev = float(closes[k - 1])
        c_cur = float(closes[k])
        if not (math.isfinite(c_prev) and c_prev > 0.0 and math.isfinite(c_cur)):
            return None
        rets.append((c_cur / c_prev) - 1.0)
    if len(rets) != mom_window:
        return None
    mu = sum(rets) / float(mom_window)
    var = sum((r - mu) * (r - mu) for r in rets) / float(mom_window)
    sd = math.sqrt(var)
    if not math.isfinite(sd) or sd <= 1e-6:
        # Skip flatlined buyout-arbitrage pegs with near-zero volatility
        return None
    rs_sharpe = ret_mom / (sd * math.sqrt(float(mom_window)))

    # Prior 1-year high strictly excluding current bar
    hi_slice = highs[bar_idx - high_window:bar_idx]
    high_252 = -float("inf")
    for hv in hi_slice:
        fh = float(hv)
        if math.isfinite(fh) and fh > high_252:
            high_252 = fh
    if not (math.isfinite(high_252) and high_252 > 0.0):
        return None
    near_52w = close_now / high_252
    momentum_score = near_52w * rs_sharpe

    initial_stop = round(max(0.01, close_now - max(0.5, float(stop_atr_mult)) * atr_now), 2)
    if initial_stop <= 0.0 or initial_stop >= close_now:
        return None
    stop_dist_pct = ((close_now - initial_stop) / close_now) * 100.0

    # Prior 1-year low (informational only)
    v_start = max(0, bar_idx - 19)
    vol_slice = [float(volumes[k]) for k in range(v_start, bar_idx + 1) if math.isfinite(float(volumes[k]))]
    vol_ma20 = (sum(vol_slice) / len(vol_slice)) if vol_slice else vol_now
    vol_ratio = (vol_now / vol_ma20) if vol_ma20 > 0.0 else 1.0

    return {
        "bar_idx": bar_idx,
        "pattern_type": "MOMENTUM_LEADER",
        "close": close_now,
        "volume": vol_now,
        "initial_stop": initial_stop,
        "consol_low": initial_stop,
        "consol_high": round(high_252, 2),
        "signal_high": round(high_252, 2),
        "sma200": round(sma_now, 2),
        "atr14": round(atr_now, 4),
        "ret_126_pct": round(ret_mom * 100.0, 2),
        "rs_126_sharpe": round(rs_sharpe, 4),
        "near_52w_high": round(near_52w, 4),
        "momentum_score": round(momentum_score, 6),
        "stop_distance_pct": round(stop_dist_pct, 2),
        "vol_ratio": round(vol_ratio, 2),
        "potential": round(ret_mom * 100.0, 2),
        "conviction": round(momentum_score * 100.0, 2),
        "headroom_r": 0.0,
        "cleanliness_score": round(min(1.0, max(0.0, near_52w)), 3),
        "is_recovery_base": False,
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
    Daily 1D **52-Week High × 6-Month Risk-Adjusted Momentum** rotation:
    eligible liquid stocks above `SMA200`, ranked by `(close / high_252) *
    (ret_126 / vol_126)`, sized via native `1%` risk / `4.0× ATR14` stop
    (volatility parity, capped at `12%` weight across `20` positions), idle cash
    swept into `QQQ`, and quarterly rank-decay review retaining positions still
    above `SMA200` within the top `3 × max_positions` (= `60`) leaders.
    """

    name = "reversal_breakout"
    timeframe = "daily"
    universe_scope = "all"
    description = (
        "52W-High x 6M Risk-Adjusted Momentum rotation (close > SMA200, "
        "1% risk / 4x ATR14 stop, 12% cap, quarterly top-60 buffer, QQQ sweep)."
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
        return float(getattr(cfg, "max_pos_weight", 0.12))

    def entry_risk_pct(self, cand: dict[str, Any], cfg: Any) -> float:
        return float(getattr(cfg, "risk_per_trade", 0.01))

    def entry_notional_pct(self, cand: dict[str, Any], cfg: Any) -> float | None:
        return None

    def cash_sweep_ticker(self, cfg: Any) -> str | None:
        return getattr(cfg, "cash_sweep_symbol", None)

    def accept_candidate(self, cand: dict[str, Any], cfg: Any) -> tuple[bool, str]:
        score = float(cand.get("momentum_score", 0.0))
        if not math.isfinite(score) or score <= 0.0:
            return False, f"non-positive momentum score ({score:.4f})"
        return True, ""

    def rank_key(self, cand: dict[str, Any]) -> tuple[Any, ...]:
        return (
            -float(cand.get("momentum_score", -1e9)),
            -float(cand.get("rs_126_sharpe", -1e9)),
            str(cand.get("ticker", "")),
        )

    def positions_needing_rank_review(
        self,
        open_positions: list[dict[str, Any]],
        cfg: Any,
    ) -> list[str]:
        interval = max(1, int(getattr(cfg, "review_interval_bars", 60)))
        due: list[str] = []
        for pos in open_positions:
            if pos.get("is_cash_sweep"):
                continue
            tk = str(pos.get("ticker", "")).upper().strip()
            if not tk:
                continue
            bars_held = int(pos.get("bars_held", 0))
            last_rev = int(pos.get("last_rank_review_bars", 0))
            if (bars_held - last_rev) >= interval:
                due.append(tk)
        return due

    def select_rank_decay_exits(
        self,
        due_positions: list[dict[str, Any]],
        ranked_universe: list[dict[str, Any]],
        cfg: Any,
    ) -> tuple[dict[str, str], set[str]]:
        if not due_positions or not ranked_universe:
            # Non-scan day in backtest replay: do NOT exit or mark reviewed; retry on next month-start scan.
            return {}, set()

        rank_of: dict[str, int] = {}
        for idx, cand in enumerate(ranked_universe, start=1):
            tk = str(cand.get("ticker", "")).upper().strip()
            if tk and tk not in rank_of:
                rank_of[tk] = idx

        buf_limit = int(getattr(cfg, "rank_buffer", self.max_positions(cfg) * 3))
        exits: dict[str, str] = {}
        reviewed: set[str] = set()
        for pos in due_positions:
            tk = str(pos.get("ticker", "")).upper().strip()
            if not tk:
                continue
            reviewed.add(tk)
            r = rank_of.get(tk)
            if r is None:
                exits[tk] = "BELOW_SMA200_EXIT"
            elif r > buf_limit:
                exits[tk] = f"RANK_DECAY_EXIT (#{r} > top {buf_limit})"
        return exits, reviewed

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
            "is_recovery_base": False,
            "cleanliness_score": float(setup["cleanliness_score"]),
            "pattern_type": str(setup["pattern_type"]),
            "sma200": float(setup["sma200"]),
            "atr14": float(setup["atr14"]),
            "ret_126_pct": float(setup["ret_126_pct"]),
            "rs_126_sharpe": float(setup["rs_126_sharpe"]),
            "near_52w_high": float(setup["near_52w_high"]),
            "momentum_score": float(setup["momentum_score"]),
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
        mom_w = int(getattr(cfg, "mom_window", 126))
        high_w = int(getattr(cfg, "high_window", 252))
        sma_w = int(getattr(cfg, "sma_window", 200))
        atr_p = int(getattr(cfg, "atr_period", 14))
        stop_mult = float(getattr(cfg, "stop_atr_mult", 4.0))

        atr_vals = compute_atr(highs, lows, closes, period=atr_p)
        sma_vals = compute_sma(closes, window=sma_w)

        dv = closes * vols
        dv_cs = np.empty(len(dv) + 1, dtype=float)
        dv_cs[0] = 0.0
        np.cumsum(dv, out=dv_cs[1:])

        min_px = self.min_price(cfg)
        start_idx = max(min_bars - 1, high_w, mom_w)

        # Index month-start bars (~12x/yr) for fast full cross-sectional scans
        # supporting both quarterly rank-decay reviews and monthly slot refills.
        breakouts: dict[int, dict[str, Any]] = {}
        prev_ym = _month_key_from_day_i64(int(dates_d[start_idx - 1])) if start_idx > 0 else -1
        for bar_idx in range(start_idx, len(closes)):
            ym = _month_key_from_day_i64(int(dates_d[bar_idx]))
            is_month_start = (ym != prev_ym)
            prev_ym = ym
            if not is_month_start:
                continue
            if float(vols[bar_idx]) <= 0.0 or float(closes[bar_idx]) < min_px:
                continue
            win_start = max(0, bar_idx - 19)
            dv20 = float(dv_cs[bar_idx + 1] - dv_cs[win_start]) / float(bar_idx + 1 - win_start)
            if dv20 < min_dv:
                continue
            setup = compute_momentum_setup(
                bar_idx=bar_idx,
                highs=highs,
                closes=closes,
                volumes=vols,
                atr_vals=atr_vals,
                sma_vals=sma_vals,
                mom_window=mom_w,
                high_window=high_w,
                stop_atr_mult=stop_mult,
            )
            if setup is not None:
                setup["dollar_volume"] = dv20
                breakouts[bar_idx] = setup

        out: dict[str, Any] = {
            "work": work,
            "arrays": arrays,
            "dates_d": dates_d,
            "atr_vals": atr_vals,
            "sma200_vals": sma_vals,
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

        atr_vals = compute_atr(highs, lows, closes, period=int(getattr(cfg, "atr_period", 14)))
        sma_vals = compute_sma(closes, window=int(getattr(cfg, "sma_window", 200)))
        setup = compute_momentum_setup(
            bar_idx=bar_idx,
            highs=highs,
            closes=closes,
            volumes=vols,
            atr_vals=atr_vals,
            sma_vals=sma_vals,
            mom_window=int(getattr(cfg, "mom_window", 126)),
            high_window=int(getattr(cfg, "high_window", 252)),
            stop_atr_mult=float(getattr(cfg, "stop_atr_mult", 4.0)),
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
            "pattern_type": str(cand.get("pattern_type", "MOMENTUM_LEADER")),
            "momentum_score": round(float(cand.get("momentum_score", 0.0)), 6),
            "rs_126_sharpe": round(float(cand.get("rs_126_sharpe", 0.0)), 4),
            "near_52w_high": round(float(cand.get("near_52w_high", 0.0)), 4),
            "ret_126_pct": round(float(cand.get("ret_126_pct", 0.0)), 2),
            "sma200": round(float(cand.get("sma200", 0.0)), 2),
            "atr14": round(float(cand.get("atr14", 0.0)), 4),
            "stop_distance_pct": round(float(cand.get("stop_distance_pct", 0.0)), 2),
            "last_rank_review_bars": 0,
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
        # Hold winners tax-deferred between quarterly rank reviews; only the
        # initial 4.0x ATR14 protective stop guards against catastrophic drops.
        return None
