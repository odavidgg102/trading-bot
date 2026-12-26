"""
Smooth Large-Cap Trend Momentum (`trend_momentum`, Daily 1D)
============================================================
Single, minimal-parameter, strictly causal cross-sectional momentum strategy
built on the point-in-time **S&P 500** (`universe_scope = "sp500"`) for real
out-of-sample robustness, low turnover, and tax-deferred compounding under
Israeli 25% real-FX capital gains taxation.

Why v2 replaced v1 (`all`-US universe, `mom_12_1 / vol_126`, top-30 hold):
- In the actual 2014–2026 backtest, v1 returned +18.30% (66.06% max DD, 0.23
  Sharpe, 456 closed trades, 84-day avg hold) because `all` + linear
  `mom/vol` systematically selected volatile biotech/small-cap spikes
  (`TXG`, `RVMD`, `CDNA`, `ERAS`, `MRNA`, `ATEX`, `VSTS`, `LIND`, `ECO`) and
  a top-30 buffer out of ~2,500 stocks (~top 1.2%) caused ~50%/month churn.

Core Thesis (Jegadeesh & Titman 1993; Da, Gurun & Warachka 2014 "Frog in the
Pan"; Blitz, Huij & Martens 2011; Faber 2007):
- Trade **point-in-time S&P 500** liquid large-caps (`universe_scope="sp500"`),
  blocking binary biotech/micro-cap lottery tickets and surviving 2x–8x slippage.
- Rank by **smooth risk-adjusted momentum (`fip`)**:
  `(mom_12_1 / max(vol_126, 0.15)) * pct_positive_days_12_1`
  rewarding steady institutional compounders over one-day jump-and-bleed spikes.
- Cap extreme volatility (`vol_126 <= 0.60`).
- Use a wide **top-decile hold buffer** (`5 × 10 = top 50` of S&P 500 = 10%)
  so multi-year winners compound and defer 25% Israeli capital gains tax.
- Monthly `SPY > SMA200` regime gate halts *new entries* by default
  (`TM_RISK_OFF_ACTION=hold`; `exit` available for ablation testing).

Core parameters (all round textbook values):
  1. `TM_MOM_LOOKBACK` (252)    — 12-month momentum lookback.
  2. `TM_SKIP_BARS` (21)        — 1-month skip to avoid short-term reversal.
  3. `TM_VOL_WINDOW` (126)      — 6-month annualized realized log-return vol
                                  (`vol_floor=0.15`, `max_vol_ann=0.60`).
  4. `TM_SMA_WINDOW` (200)      — Structural uptrend & monthly SPY regime gate.
  5. `TM_MAX_POSITIONS` (10)    — Equal-weight 10% target slots (12% initial cap;
                                  winners are never trimmed while trending).
  6. `TM_RANK_HOLD_MULT` (5.0)  — Top-decile hold buffer (`5 × 10 = 50` of S&P 500).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any

import numpy as np
import pandas as pd

from strategies._common import (
    NON_EQUITY_EXCLUSIONS,
    rolling_mean,
    spy_sma_regime_ok,
)
from strategies.base import BaseStrategy, BaseStrategyConfig
from time_utils import (
    day_i64_to_str,
    prepare_ohlcv_df,
    series_to_day_i64,
    to_day_i64,
    to_naive_market_series,
)


def _valid_float(val: Any) -> float | None:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _ym_array(dates_col: pd.Series) -> np.ndarray:
    """Return integer YYYYMM array aligned with `dates_col`."""
    dt = pd.to_datetime(dates_col, errors="coerce")
    return (dt.dt.year.to_numpy(dtype=np.int64) * 100) + dt.dt.month.to_numpy(dtype=np.int64)


def _month_start_mask(ym: np.ndarray) -> np.ndarray:
    """Strictly causal mask: True on the first trading bar of a new calendar month."""
    n = len(ym)
    mask = np.zeros(n, dtype=bool)
    if n > 1:
        mask[1:] = ym[1:] != ym[:-1]
    return mask


def _compute_realized_vol_array(closes: np.ndarray, vol_window: int) -> np.ndarray:
    """O(N) causal annualized realized daily log-return volatility (Bessel-corrected)."""
    n = len(closes)
    out = np.full(n, np.nan, dtype=float)
    w = max(2, int(vol_window))
    if n <= w:
        return out
    log_r = np.zeros(n, dtype=float)
    prev_c = closes[:-1]
    cur_c = closes[1:]
    valid = np.isfinite(prev_c) & np.isfinite(cur_c) & (prev_c > 0.0) & (cur_c > 0.0)
    safe_prev = np.where(valid, prev_c, 1.0)
    safe_cur = np.where(valid, cur_c, 1.0)
    log_r[1:] = np.where(valid, np.log(safe_cur / safe_prev), 0.0)

    r_cs = np.empty(n + 1, dtype=float)
    r_cs[0] = 0.0
    np.cumsum(log_r, out=r_cs[1:])

    r2_cs = np.empty(n + 1, dtype=float)
    r2_cs[0] = 0.0
    np.cumsum(log_r * log_r, out=r2_cs[1:])

    # Trailing window of `w` daily returns ending at index `i` spans log_r[i - w + 1 : i + 1]
    s1 = r_cs[w + 1:] - r_cs[1:n - w + 1]
    s2 = r2_cs[w + 1:] - r2_cs[1:n - w + 1]
    mu = s1 / float(w)
    var = np.maximum(0.0, (s2 - float(w) * mu * mu) / float(w - 1))
    out[w:] = np.sqrt(var * 252.0)
    return out


def _compute_pos_day_prefix_sum(closes: np.ndarray) -> np.ndarray:
    """Prefix sum of strictly positive daily close-to-close changes."""
    n = len(closes)
    pos_flag = np.zeros(n, dtype=float)
    if n > 1:
        prev_c = closes[:-1]
        cur_c = closes[1:]
        valid = np.isfinite(prev_c) & np.isfinite(cur_c) & (prev_c > 0.0) & (cur_c > 0.0)
        pos_flag[1:] = np.where(valid & (cur_c > prev_c), 1.0, 0.0)
    cs = np.empty(n + 1, dtype=float)
    cs[0] = 0.0
    np.cumsum(pos_flag, out=cs[1:])
    return cs


def _compute_cum_split_array(splits_arr: np.ndarray | None, n: int) -> np.ndarray | None:
    """Cumulative split factor through each bar (<= 0.05 means >= 20:1 reverse split)."""
    if splits_arr is None or len(splits_arr) == 0:
        return None
    s = np.where(np.isfinite(splits_arr[:n]) & (splits_arr[:n] > 0.0), splits_arr[:n], 1.0)
    return np.cumprod(s)


def _spy_regime_ok(bench_close: pd.Series | None, target_day_i64: int, cfg: Any) -> bool:
    mode = str(getattr(cfg, "regime_mode", "spy_sma200") or "spy_sma200").strip().lower()
    if mode == "off":
        return True
    if bench_close is None or len(bench_close) == 0:
        return True
    sma_w = max(50, int(getattr(cfg, "sma_window", 200)))
    vals = bench_close.to_numpy(dtype=float)
    dates_d = series_to_day_i64(bench_close.index)
    return spy_sma_regime_ok(dates_d, vals, target_day_i64, sma_windows=(sma_w,))


@dataclass(frozen=True)
class TrendMomentumConfig(BaseStrategyConfig):
    """Minimal-parameter configuration for `trend_momentum`."""

    timeframe: str = "daily"
    min_dollar_vol: float = 20_000_000.0
    min_price: float = 10.0
    mom_lookback: int = 252
    skip_bars: int = 21
    vol_window: int = 126
    vol_floor: float = 0.15
    max_vol_ann: float = 0.60
    sma_window: int = 200
    max_open_positions: int = 10
    target_weight_pct: float = 0.10
    max_pos_weight: float = 0.12
    rank_hold_mult: float = 5.0
    max_per_sector: int = 4
    catastrophe_stop_pct: float = 0.25
    min_cum_split_factor: float = 0.05
    rank_mode: str = "fip"            # "fip" (default), "vol_adj", or "raw"
    regime_mode: str = "spy_sma200"   # "spy_sma200" (default) or "off"
    risk_off_action: str = "hold"     # "hold" (default, tax-aware) or "exit"
    rebalance_bars_fallback: int = 21

    @property
    def min_strategy_bars(self) -> int:
        return max(
            int(self.mom_lookback),
            int(self.sma_window),
            int(self.vol_window),
        ) + 2

    @property
    def rank_hold_limit(self) -> int:
        return max(
            int(self.max_open_positions),
            int(round(float(self.max_open_positions) * float(self.rank_hold_mult))),
        )

    @classmethod
    def from_env(cls, timeframe: str | None = None) -> "TrendMomentumConfig":
        base = BaseStrategyConfig.from_env(timeframe="daily")
        max_pos = max(1, int(os.environ.get("TM_MAX_POSITIONS", 10)))
        default_tw = round(1.0 / float(max_pos), 4)
        target_w = max(0.01, min(0.50, float(os.environ.get("TM_TARGET_WEIGHT", default_tw))))
        max_w = max(target_w, min(0.50, float(os.environ.get("TM_MAX_POSITION_WEIGHT", round(target_w * 1.2, 4)))))
        raw_rank = (os.environ.get("TM_RANK_MODE", "") or "fip").strip().lower()
        if raw_rank not in {"fip", "vol_adj", "raw"}:
            raise ValueError(f"Unsupported TM_RANK_MODE '{raw_rank}'. Expected 'fip', 'vol_adj', or 'raw'.")
        raw_regime = (os.environ.get("TM_REGIME_MODE", "") or "spy_sma200").strip().lower()
        if raw_regime not in {"spy_sma200", "off"}:
            raise ValueError(f"Unsupported TM_REGIME_MODE '{raw_regime}'. Expected 'spy_sma200' or 'off'.")
        raw_ro = (os.environ.get("TM_RISK_OFF_ACTION", "") or "hold").strip().lower()
        if raw_ro not in {"hold", "exit"}:
            raise ValueError(f"Unsupported TM_RISK_OFF_ACTION '{raw_ro}'. Expected 'hold' or 'exit'.")
        min_dv = float(os.environ.get("TM_MIN_DOLLAR_VOL", os.environ.get("MIN_DOLLAR_VOL", 20_000_000.0)))
        min_px = float(os.environ.get("TM_MIN_PRICE", os.environ.get("MIN_PRICE", 10.0)))
        mom_lb = max(63, int(os.environ.get("TM_MOM_LOOKBACK", 252)))
        skip_b = max(0, min(mom_lb - 21, int(os.environ.get("TM_SKIP_BARS", 21))))
        vol_w = max(21, int(os.environ.get("TM_VOL_WINDOW", 126)))
        vol_fl = max(0.05, min(0.50, float(os.environ.get("TM_VOL_FLOOR", 0.15))))
        max_vol = max(0.0, float(os.environ.get("TM_MAX_VOL_ANN", 0.60)))
        sma_w = max(50, int(os.environ.get("TM_SMA_WINDOW", 200)))
        hold_mult = max(1.0, float(os.environ.get("TM_RANK_HOLD_MULT", 5.0)))
        max_sec = max(0, int(os.environ.get("TM_MAX_PER_SECTOR", 4)))
        cat_stop = max(0.05, min(0.60, float(os.environ.get("TM_CATASTROPHE_STOP_PCT", 0.25))))
        min_split = max(0.0, float(os.environ.get("TM_MIN_CUM_SPLIT_FACTOR", 0.05)))
        return cls(
            timeframe="daily",
            min_dollar_vol=min_dv,
            min_price=min_px,
            use_adjusted_data=base.use_adjusted_data,
            history_calendar_days=base.history_calendar_days,
            yf_max_workers=base.yf_max_workers,
            yf_retries=base.yf_retries,
            yf_backoff_seconds=base.yf_backoff_seconds,
            yf_batch_size=base.yf_batch_size,
            eval_max_workers=base.eval_max_workers,
            request_sleep=base.request_sleep,
            finviz_min_avg_vol="Over 500K",
            finviz_min_price="Over $10",
            finviz_min_market_cap=base.finviz_min_market_cap,
            finviz_trend_filter="off",
            rs_benchmark=base.rs_benchmark,
            max_tickers=base.max_tickers,
            mom_lookback=mom_lb,
            skip_bars=skip_b,
            vol_window=vol_w,
            vol_floor=vol_fl,
            max_vol_ann=max_vol,
            sma_window=sma_w,
            max_open_positions=max_pos,
            target_weight_pct=target_w,
            max_pos_weight=max_w,
            rank_hold_mult=hold_mult,
            max_per_sector=max_sec,
            catastrophe_stop_pct=cat_stop,
            min_cum_split_factor=min_split,
            rank_mode=raw_rank,
            regime_mode=raw_regime,
            risk_off_action=raw_ro,
        )


def _score_candidate(
    mom_12_1: float,
    vol_ann: float,
    cfg: Any,
    pos_frac: float = 0.5,
) -> float:
    mode = str(getattr(cfg, "rank_mode", "fip") or "fip").strip().lower()
    if mode == "raw":
        return float(mom_12_1)
    floor = max(0.05, float(getattr(cfg, "vol_floor", 0.15)))
    denom = max(float(vol_ann), floor) if math.isfinite(vol_ann) and vol_ann > 0.0 else floor
    vol_adj = float(mom_12_1) / denom
    if mode == "vol_adj":
        return vol_adj
    # Default "fip": Frog-in-the-Pan smooth risk-adjusted momentum
    pf = min(1.0, max(0.0, float(pos_frac))) if math.isfinite(pos_frac) else 0.5
    return vol_adj * pf


def _build_candidate_dict(
    *,
    date_str: str,
    close_now: float,
    vol_now: float,
    dv20: float,
    sma_val: float,
    mom_12_1: float,
    vol_ann: float,
    pos_frac: float,
    score: float,
    regime_ok: bool,
    sector: str,
    sector_rs_pct: float | None,
    cfg: Any,
) -> dict[str, Any]:
    stop_pct = float(getattr(cfg, "catastrophe_stop_pct", 0.25))
    init_stop = round(max(0.01, close_now * (1.0 - stop_pct)), 2)
    return {
        "date": pd.Timestamp(date_str),
        "close": float(close_now),
        "volume": float(vol_now),
        "initial_stop": init_stop,
        "consol_low": init_stop,
        "consol_high": round(float(close_now), 2),
        "signal_high": round(float(close_now), 2),
        "dollar_volume": float(dv20),
        "conviction": round(float(score) * 100.0, 2),
        "potential": round(float(mom_12_1) * 100.0, 2),
        "headroom_r": 0.0,
        "sector": sector or "Unknown",
        "sector_rs_pct": sector_rs_pct,
        "is_recovery_base": False,
        "cleanliness_score": round(min(1.0, max(0.0, float(pos_frac))), 3),
        "pattern_type": "TREND_MOMENTUM",
        "mom_12_1_pct": round(float(mom_12_1) * 100.0, 2),
        "vol_ann_pct": round(float(vol_ann) * 100.0, 2),
        "pos_days_pct": round(float(pos_frac) * 100.0, 2),
        "rank_score": round(float(score), 6),
        "sma200": round(float(sma_val), 2),
        "regime_ok": bool(regime_ok),
        "stop_distance_pct": round(stop_pct * 100.0, 2),
    }


class TrendMomentumStrategy(BaseStrategy):
    """
    Daily 1D Smooth Large-Cap Trend Momentum (`trend_momentum`, S&P 500):
    - Point-in-time S&P 500 constituents only (`universe_scope = "sp500"`).
    - Monthly rebalance (1st trading day of each calendar month, strictly causal).
    - Structural trend & risk gates: `close > SMA200`, `mom_12_1 > 0`, `vol_126 <= 60%`.
    - Ranked by Frog-in-the-Pan smooth risk-adjusted momentum
      `mom_12_1 / max(vol_126, 0.15) * pct_pos_days_12_1` (`TM_RANK_MODE=fip`).
    - Equal-weight top-10 (`10%` target, `12%` initial cap, no winner trimming).
    - Wide top-decile hold buffer (`5 × 10 = top 50` of S&P 500 and `> SMA200`).
    - Monthly `SPY > SMA200` regime gate halts new buys by default (`hold` or `exit`).
    - Hard `-25%` catastrophe stop only; no cash-sweep ETF churn.
    """

    name = "trend_momentum"
    timeframe = "daily"
    universe_scope = "sp500"
    description = (
        "S&P 500 monthly 12-1 smooth vol-adjusted momentum (close > SMA200, mom_12_1 > 0, "
        "vol_126 <= 60%, ranked by mom_12_1 / max(vol_126, 15%) * pos_days_pct, "
        "top-10 equal-weight 10%, top-50 hold buffer, monthly SPY>SMA200 gate, -25% disaster stop)."
    )

    def __init__(self) -> None:
        super().__init__()
        self._is_rebalance_day: bool | None = None
        self._last_session_date: str | None = None

    def prepare_config(
        self,
        timeframe: str | None = None,
        max_tickers: int | None = None,
    ) -> TrendMomentumConfig:
        self.enforce_timeframe(timeframe)
        cfg = TrendMomentumConfig.from_env(timeframe="daily")
        if max_tickers is not None:
            return TrendMomentumConfig(**{**cfg.__dict__, "max_tickers": int(max_tickers)})
        return cfg

    def min_history_bars(self, cfg: Any) -> int:
        return int(getattr(cfg, "min_strategy_bars", 254))

    def max_positions(self, cfg: Any) -> int:
        return int(getattr(cfg, "max_open_positions", 10))

    def max_position_weight(self, cfg: Any) -> float:
        return float(getattr(cfg, "max_pos_weight", 0.12))

    def max_positions_per_sector(self, cfg: Any) -> int | None:
        v = int(getattr(cfg, "max_per_sector", 4))
        return v if v > 0 else None

    def entry_notional_pct(self, cand: dict[str, Any], cfg: Any) -> float | None:
        return float(getattr(cfg, "target_weight_pct", 0.10))

    def cash_sweep_ticker(self, cfg: Any) -> str | None:
        return None

    def set_qqq_data(self, qqq_bars: pd.DataFrame | None) -> None:
        """
        Infer strictly causal month-start rebalance status from the market calendar
        (`qqq_bars` contains finalized bars <= `session_date`).
        """
        if qqq_bars is None or qqq_bars.empty or len(qqq_bars) < 2 or "Date" not in qqq_bars.columns:
            self._is_rebalance_day = None
            self._last_session_date = None
            return
        d_last = pd.Timestamp(qqq_bars["Date"].iloc[-1])
        d_prev = pd.Timestamp(qqq_bars["Date"].iloc[-2])
        if pd.isna(d_last) or pd.isna(d_prev):
            self._is_rebalance_day = None
            self._last_session_date = None
            return
        self._last_session_date = d_last.strftime("%Y-%m-%d")
        self._is_rebalance_day = (d_last.year, d_last.month) != (d_prev.year, d_prev.month)

    def positions_needing_rank_review(
        self,
        open_positions: list[dict[str, Any]],
        cfg: Any,
    ) -> list[str]:
        stock_positions = [p for p in open_positions if not p.get("is_cash_sweep")]
        if not stock_positions:
            return []
        if self._is_rebalance_day is True:
            return [str(p["ticker"]).upper().strip() for p in stock_positions if p.get("ticker")]
        if self._is_rebalance_day is False:
            return []
        # Fallback when no calendar series was provided (e.g., isolated unit test)
        reb_bars = max(1, int(getattr(cfg, "rebalance_bars_fallback", 21)))
        due: list[str] = []
        for p in stock_positions:
            held = int(p.get("bars_held", 0) or 0)
            last_rev = int(p.get("last_rank_review_bars", -reb_bars) or -reb_bars)
            if held >= reb_bars and (held - last_rev) >= reb_bars:
                due.append(str(p["ticker"]).upper().strip())
        return due

    def select_rank_decay_exits(
        self,
        due_positions: list[dict[str, Any]],
        ranked_universe: list[dict[str, Any]],
        cfg: Any,
    ) -> tuple[dict[str, str], set[str]]:
        """
        Keep every held stock that remains inside the top `rank_hold_limit`
        (default top 30) AND above its `SMA200` (present in `ranked_universe`).
        Exit any holding that breaks its trend or decays out of the buffer.
        """
        if not due_positions:
            return {}, set()
        hold_limit = int(
            getattr(cfg, "rank_hold_limit", int(self.max_positions(cfg) * float(getattr(cfg, "rank_hold_mult", 5.0))))
        )
        risk_off_action = str(getattr(cfg, "risk_off_action", "hold") or "hold").strip().lower()
        regime_is_off = bool(
            ranked_universe and all(not bool(c.get("regime_ok", True)) for c in ranked_universe)
        )
        rank_by_tk: dict[str, int] = {}
        for idx, cand in enumerate(ranked_universe, start=1):
            tk = str(cand.get("ticker") or "").upper().strip()
            if tk and tk not in rank_by_tk:
                rank_by_tk[tk] = idx

        exits: dict[str, str] = {}
        reviewed: set[str] = set()
        for pos in due_positions:
            tk = str(pos.get("ticker") or "").upper().strip()
            if not tk:
                continue
            reviewed.add(tk)
            if risk_off_action == "exit" and regime_is_off:
                exits[tk] = "SPY_RISK_OFF_EXIT"
                continue
            r = rank_by_tk.get(tk)
            if r is None:
                exits[tk] = "TREND_BREAK_SMA200"
            elif r > hold_limit:
                exits[tk] = "RANK_DECAY_EXIT"
        return exits, reviewed

    def accept_candidate(self, cand: dict[str, Any], cfg: Any) -> tuple[bool, str]:
        if not bool(cand.get("regime_ok", True)):
            return False, "SPY below SMA200 (monthly risk-off)"
        close_px = _valid_float(cand.get("close"))
        stop_px = _valid_float(cand.get("initial_stop"))
        if close_px is None or stop_px is None or not (0.0 < stop_px < close_px):
            return False, "invalid stop/close relationship"
        return True, ""

    def rank_key(self, cand: dict[str, Any]) -> tuple[Any, ...]:
        score = _valid_float(cand.get("rank_score"))
        if score is None:
            mom = (_valid_float(cand.get("mom_12_1_pct")) or 0.0) / 100.0
            vol = (_valid_float(cand.get("vol_ann_pct")) or 15.0) / 100.0
            score = mom / max(0.15, vol)
        return (
            -float(score),
            -float(_valid_float(cand.get("mom_12_1_pct")) or -1e9),
            str(cand.get("ticker", "")),
        )

    def rank_candidates(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(candidates, key=self.rank_key)

    def precompute_history(
        self,
        df: pd.DataFrame,
        as_of_day: pd.Timestamp,
        cfg: Any,
    ) -> dict[str, Any] | None:
        """Vectorized O(N) precompute indexed strictly on calendar month-start bars."""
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
        closes = arrays["close"]
        vols = arrays["volume"]
        n = len(closes)
        min_px = self.min_price(cfg)
        min_dv = self.min_dollar_vol(cfg) * self.liquidity_scale(cfg)
        if float(np.max(closes)) < min_px or float(np.max(closes * vols)) < min_dv:
            return None

        dates_d = series_to_day_i64(work["Date"])
        ym = _ym_array(work["Date"])
        mstart = _month_start_mask(ym)

        sma_w = int(getattr(cfg, "sma_window", 200))
        mom_lb = int(getattr(cfg, "mom_lookback", 252))
        skip_b = int(getattr(cfg, "skip_bars", 21))
        vol_w = int(getattr(cfg, "vol_window", 126))
        min_split = float(getattr(cfg, "min_cum_split_factor", 0.05))

        sma_vals = rolling_mean(closes, sma_w)
        vol_vals = _compute_realized_vol_array(closes, vol_w)
        pos_cs = _compute_pos_day_prefix_sum(closes)
        cum_split = _compute_cum_split_array(arrays.get("splits"), n)

        raw_dv = closes * vols
        dv = np.where(np.isfinite(raw_dv), raw_dv, 0.0)
        dv_cs = np.empty(n + 1, dtype=float)
        dv_cs[0] = 0.0
        np.cumsum(dv, out=dv_cs[1:])

        # Only index month-start bars where basic liquidity & non-zero volume hold.
        # Full trend/momentum/vol-cap/score checks run dynamically in `evaluate_precomputed_entry`
        # so Attack 2 parameter plateau grids can vary lookback/skip/vol without re-indexing!
        breakouts: dict[int, float] = {}
        reb_indices = np.flatnonzero(mstart)
        min_idx = max(63, skip_b + 1)
        for bi_np in reb_indices:
            bi = int(bi_np)
            if bi < min_idx:
                continue
            if float(vols[bi]) <= 0.0 or not math.isfinite(float(closes[bi])) or float(closes[bi]) < min_px:
                continue
            if cum_split is not None and min_split > 0.0 and float(cum_split[bi]) <= min_split:
                continue
            win_start = max(0, bi - 19)
            dv20 = float(dv_cs[bi + 1] - dv_cs[win_start]) / float(bi + 1 - win_start)
            if dv20 >= min_dv:
                breakouts[bi] = dv20

        out: dict[str, Any] = {
            "work": work,
            "arrays": arrays,
            "dates_d": dates_d,
            "sma200_vals": sma_vals,
            "vol_ann_vals": vol_vals,
            "pos_day_cs": pos_cs,
            "cum_split_vals": cum_split,
            "cached_sma_w": sma_w,
            "cached_vol_w": vol_w,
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
        dv20 = bmap.get(bar_idx)
        if dv20 is None:
            return None

        sma_w = int(getattr(cfg, "sma_window", 200))
        mom_lb = int(getattr(cfg, "mom_lookback", 252))
        skip_b = int(getattr(cfg, "skip_bars", 21))
        vol_w = int(getattr(cfg, "vol_window", 126))
        need = max(sma_w, mom_lb, vol_w)
        arrays = precomp["arrays"]
        closes = arrays["close"]
        vols = arrays["volume"]
        if bar_idx < need or bar_idx >= len(closes):
            return None

        close_now = float(closes[bar_idx])
        vol_now = float(vols[bar_idx])
        if not (math.isfinite(close_now) and close_now >= self.min_price(cfg) and vol_now > 0.0):
            return None

        # Use cached SMA/vol when window matches, recompute cleanly for grid overrides
        if int(precomp.get("cached_sma_w", -1)) == sma_w and precomp.get("sma200_vals") is not None:
            sma_val = float(precomp["sma200_vals"][bar_idx])
        else:
            tail = closes[bar_idx - sma_w + 1:bar_idx + 1]
            sma_val = float(np.mean(tail)) if np.all(np.isfinite(tail)) else float("nan")
        if not (math.isfinite(sma_val) and sma_val > 0.0 and close_now > sma_val):
            return None

        c_end = float(closes[bar_idx - skip_b])
        c_start = float(closes[bar_idx - mom_lb])
        if not (math.isfinite(c_end) and math.isfinite(c_start) and c_start > 0.0):
            return None
        mom_12_1 = (c_end / c_start) - 1.0
        if not (math.isfinite(mom_12_1) and mom_12_1 > 0.0):
            return None

        if int(precomp.get("cached_vol_w", -1)) == vol_w and precomp.get("vol_ann_vals") is not None:
            vol_ann = float(precomp["vol_ann_vals"][bar_idx])
        else:
            seg = closes[bar_idx - vol_w:bar_idx + 1]
            if np.all(np.isfinite(seg) & (seg > 0.0)) and len(seg) >= 3:
                lr = np.diff(np.log(seg))
                vol_ann = float(np.std(lr, ddof=1) * math.sqrt(252.0))
            else:
                vol_ann = float("nan")
        if not (math.isfinite(vol_ann) and vol_ann >= 0.0):
            return None
        max_vol = float(getattr(cfg, "max_vol_ann", 0.60))
        if max_vol > 0.0 and vol_ann > max_vol:
            return None

        span_n = max(1, mom_lb - skip_b)
        pos_cs = precomp.get("pos_day_cs")
        if pos_cs is not None and (bar_idx - skip_b + 1) < len(pos_cs) and (bar_idx - mom_lb + 1) >= 0:
            pos_count = float(pos_cs[bar_idx - skip_b + 1] - pos_cs[bar_idx - mom_lb + 1])
            pos_frac = pos_count / float(span_n)
        else:
            seg_m = closes[bar_idx - mom_lb:bar_idx - skip_b + 1]
            pos_frac = float(np.sum(seg_m[1:] > seg_m[:-1])) / float(span_n) if len(seg_m) > 1 else 0.5

        score = _score_candidate(mom_12_1, vol_ann, cfg, pos_frac=pos_frac)
        dates_d = precomp["dates_d"]
        target_d = int(dates_d[bar_idx])
        regime_ok = _spy_regime_ok(bench_close, target_d, cfg)
        return _build_candidate_dict(
            date_str=day_i64_to_str(target_d),
            close_now=close_now,
            vol_now=vol_now,
            dv20=float(dv20),
            sma_val=sma_val,
            mom_12_1=mom_12_1,
            vol_ann=vol_ann,
            pos_frac=pos_frac,
            score=score,
            regime_ok=regime_ok,
            sector=sector,
            sector_rs_pct=sector_rs_pct,
            cfg=cfg,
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
        if self._is_rebalance_day is False:
            return {"date": None}

        work = df if pre_cleaned else prepare_ohlcv_df(df, as_of_day)
        min_bars = self.min_history_bars(cfg)
        if len(work) < min_bars:
            return {"date": None}
        arrays = work.attrs.get("_ohlc_arrays")
        if arrays is None:
            work = prepare_ohlcv_df(work, as_of_day)
            arrays = work.attrs["_ohlc_arrays"]

        closes = arrays["close"]
        vols = arrays["volume"]
        bar_idx = len(closes) - 1
        if bar_idx < 1:
            return {"date": None}

        # Check month-start causality directly when calendar series wasn't provided
        if self._is_rebalance_day is None:
            d_last = pd.Timestamp(work["Date"].iloc[-1])
            d_prev = pd.Timestamp(work["Date"].iloc[-2])
            if (d_last.year, d_last.month) == (d_prev.year, d_prev.month):
                return {"date": None}

        close_now = float(closes[bar_idx])
        vol_now = float(vols[bar_idx])
        if not (math.isfinite(close_now) and close_now >= self.min_price(cfg) and vol_now > 0.0):
            return {"date": None}

        min_split = float(getattr(cfg, "min_cum_split_factor", 0.05))
        splits_arr = arrays.get("splits")
        if splits_arr is not None and min_split > 0.0:
            s_valid = np.where(np.isfinite(splits_arr) & (splits_arr > 0.0), splits_arr, 1.0)
            if float(np.prod(s_valid)) <= min_split:
                return {"date": None}

        win_start = max(0, bar_idx - 19)
        dv20 = float(np.mean(closes[win_start:bar_idx + 1] * vols[win_start:bar_idx + 1]))
        if dv20 < self.min_dollar_vol(cfg) * self.liquidity_scale(cfg):
            return {"date": None}

        sma_w = int(getattr(cfg, "sma_window", 200))
        mom_lb = int(getattr(cfg, "mom_lookback", 252))
        skip_b = int(getattr(cfg, "skip_bars", 21))
        vol_w = int(getattr(cfg, "vol_window", 126))
        if bar_idx < max(sma_w, mom_lb, vol_w):
            return {"date": None}

        tail_sma = closes[bar_idx - sma_w + 1:bar_idx + 1]
        if not np.all(np.isfinite(tail_sma)):
            return {"date": None}
        sma_val = float(np.mean(tail_sma))
        if not (sma_val > 0.0 and close_now > sma_val):
            return {"date": None}

        c_end = float(closes[bar_idx - skip_b])
        c_start = float(closes[bar_idx - mom_lb])
        if not (math.isfinite(c_end) and math.isfinite(c_start) and c_start > 0.0):
            return {"date": None}
        mom_12_1 = (c_end / c_start) - 1.0
        if not (math.isfinite(mom_12_1) and mom_12_1 > 0.0):
            return {"date": None}

        seg = closes[bar_idx - vol_w:bar_idx + 1]
        if not np.all(np.isfinite(seg) & (seg > 0.0)):
            return {"date": None}
        lr = np.diff(np.log(seg))
        vol_ann = float(np.std(lr, ddof=1) * math.sqrt(252.0))
        if not (math.isfinite(vol_ann) and vol_ann >= 0.0):
            return {"date": None}
        max_vol = float(getattr(cfg, "max_vol_ann", 0.60))
        if max_vol > 0.0 and vol_ann > max_vol:
            return {"date": None}

        span_n = max(1, mom_lb - skip_b)
        seg_m = closes[bar_idx - mom_lb:bar_idx - skip_b + 1]
        pos_frac = float(np.sum(seg_m[1:] > seg_m[:-1])) / float(span_n) if len(seg_m) > 1 else 0.5

        score = _score_candidate(mom_12_1, vol_ann, cfg, pos_frac=pos_frac)
        last_dt = to_naive_market_series(work["Date"]).iloc[-1]
        regime_ok = _spy_regime_ok(bench_close, to_day_i64(last_dt), cfg)
        return _build_candidate_dict(
            date_str=last_dt.strftime("%Y-%m-%d"),
            close_now=close_now,
            vol_now=vol_now,
            dv20=dv20,
            sma_val=sma_val,
            mom_12_1=mom_12_1,
            vol_ann=vol_ann,
            pos_frac=pos_frac,
            score=score,
            regime_ok=regime_ok,
            sector=sector,
            sector_rs_pct=sector_rs_pct,
            cfg=cfg,
        )

    def init_position_fields(self, cand: dict[str, Any], session_str: str) -> dict[str, Any]:
        fields = super().init_position_fields(cand, session_str)
        fields.update({
            "pattern_type": "TREND_MOMENTUM",
            "mom_12_1_pct": round(float(cand.get("mom_12_1_pct", 0.0)), 2),
            "vol_ann_pct": round(float(cand.get("vol_ann_pct", 0.0)), 2),
            "pos_days_pct": round(float(cand.get("pos_days_pct", 50.0)), 2),
            "rank_score": round(float(cand.get("rank_score", 0.0)), 6),
            "sma200": round(float(cand.get("sma200", 0.0)), 2),
            "stop_distance_pct": round(float(cand.get("stop_distance_pct", 25.0)), 2),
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
        # No tight intra-month trailing stops or noise shakeouts: positions are
        # protected by the hard -25% disaster stop and reviewed strictly on the
        # monthly rank-buffer + SMA200 rebalance.
        return None
