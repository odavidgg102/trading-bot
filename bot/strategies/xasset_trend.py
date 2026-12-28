"""
Concentrated Leveraged Cross-Asset Trend Rotation Strategies
============================================================
Low-turnover, tax-deferred Top-2 momentum rotation across uncorrelated macro
asset classes using real daily-reset 2x/3x ETFs (backfilled pre-inception via
`bot/synthetic_etfs.py` with underlying total return + `^IRX` financing).

Two strategies share one causal engine (`_XassetLevTopNBase`):
1. `xasset_lev_top2_relvol` — Pure non-Nasdaq 5-asset macro universe:
   `SPY -> UPRO (3x)`, `IWM -> TNA (3x)`, `GLD -> UGL (2x)`,
   `TLT -> TMF (3x)`, `EEM -> EDC (3x)`.
2. `xasset_global_top2_relvol` — Global 6-asset macro universe adding
   `QQQ -> TQQQ (3x)` so trends dynamically rotate among Nasdaq-100, S&P 500,
   Small-Caps, Gold, Long Treasuries, and Emerging Markets.

Causal signal rules (evaluated strictly on each asset's 1x underlying <= `as_of_day`):
  - Trend gate: `EMA50 >= EMA200` (Golden Cross) AND `12-1` momentum > 0
    (`close[t-21] / close[t-252] - 1 > 0`).
  - Leverage step-down: scale-free `vol20 / vol252 <= 1.0 (±0.30, down-vol exit)`:
      - `calm_bull`     -> trade leveraged ETF (`2x`/`3x`)
      - `high_vol_bull` -> trade unlevered ETF (`1x`)
      - `defensive`     -> exit (`EMA50 < EMA200` death cross)
  - Allocation: up to `2` distinct macro assets (`50%` target weight each,
    `max_positions_per_sector = 1`). Any unfilled slot automatically sweeps
    into `SHY` (`cash_sweep_ticker = "SHY"`).
  - Tax deferral: zero forced monthly rebalancing. Open positions are held
    until their own underlying triggers a death cross or a vol-regime flip
    (`3x <-> 1x` swap on the same session).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from strategies.base import BaseStrategy, BaseStrategyConfig
from strategies._common import resolve_float_override, resolve_int_override
from strategies.regime_leverage import (
    STATE_CALM_BULL,
    STATE_DEFENSIVE,
    STATE_HIGH_VOL_BULL,
    _compute_regime_state,
    _normalize_ma_type,
)
from time_utils import (
    day_i64_to_str,
    prepare_ohlcv_df,
    series_to_day_i64,
    to_day_i64,
    to_naive_market_series,
    to_naive_market_ts,
)


@dataclass(frozen=True)
class _MacroAssetPair:
    signal_ticker: str
    lev_ticker: str
    sector: str


_NON_NASDAQ_PAIRS: tuple[_MacroAssetPair, ...] = (
    _MacroAssetPair("SPY", "UPRO", "Macro - US Large Cap"),
    _MacroAssetPair("IWM", "TNA", "Macro - US Small Cap"),
    _MacroAssetPair("GLD", "UGL", "Macro - Gold"),
    _MacroAssetPair("TLT", "TMF", "Macro - Long Treasury"),
    _MacroAssetPair("EEM", "EDC", "Macro - Emerging Markets"),
)

_GLOBAL_PAIRS: tuple[_MacroAssetPair, ...] = (
    _MacroAssetPair("QQQ", "TQQQ", "Macro - Nasdaq-100"),
    *_NON_NASDAQ_PAIRS,
)


def _compute_mom_12_1(closes: np.ndarray, lookback: int = 252, skip: int = 21) -> float | None:
    """Strictly causal Jegadeesh-Titman 12-1 momentum: close[t - skip] / close[t - lookback] - 1."""
    if lookback <= skip or skip < 0 or len(closes) <= lookback:
        return None
    recent_idx = len(closes) - 1 - skip
    base_idx = len(closes) - 1 - lookback
    recent = float(closes[recent_idx])
    base = float(closes[base_idx])
    if not math.isfinite(recent) or not math.isfinite(base) or base <= 0.0 or recent <= 0.0:
        return None
    return (recent / base) - 1.0


@dataclass(frozen=True)
class XassetTrendConfig(BaseStrategyConfig):
    timeframe: str = "daily"
    min_dollar_vol: float = 0.0
    min_price: float = 1.0
    max_open_positions: int = 2
    max_pos_weight: float = 0.55
    target_weight: float = 0.50
    fast_sma: int = 50
    slow_sma: int = 200
    ma_type: str = "ema"
    vol_window: int = 20
    rel_vol_window: int = 252
    vol_cap: float = 1.0
    vol_hyst: float = 0.30
    mom_lookback: int = 252
    mom_skip: int = 21
    cash_sweep_ticker: str = "SHY"
    min_cash_sweep_pct: float = 0.05

    @property
    def min_strategy_bars(self) -> int:
        return 2


class _XassetLevTopNBase(BaseStrategy):
    """Shared causal Top-N leveraged cross-asset trend rotation base."""

    timeframe: str = "daily"
    universe_scope: str = "custom"

    _pairs: tuple[_MacroAssetPair, ...] = _NON_NASDAQ_PAIRS
    _max_positions: int = 2
    _default_fast_sma: int = 50
    _default_slow_sma: int = 200
    _default_ma_type: str = "ema"
    _default_vol_window: int = 20
    _default_rel_vol_window: int = 252
    _default_vol_cap: float = 1.0
    _default_vol_hyst: float = 0.30
    _default_mom_lookback: int = 252
    _default_mom_skip: int = 21
    _default_cash_sweep: str = "SHY"

    def __init__(self) -> None:
        self._qqq_dates_d: np.ndarray | None = None
        self._qqq_closes: np.ndarray | None = None
        self._ref_series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._signal_cache: dict[tuple[Any, ...], tuple[str | None, float | None, dict[str, float]]] = {}
        self._ticker_to_pair: dict[str, _MacroAssetPair] = {}
        for p in self._pairs:
            self._ticker_to_pair[p.signal_ticker.upper()] = p
            self._ticker_to_pair[p.lev_ticker.upper()] = p

    def prepare_config(
        self,
        timeframe: str | None = None,
        max_tickers: int | None = None,
    ) -> XassetTrendConfig:
        self.enforce_timeframe(timeframe)
        base = BaseStrategyConfig.from_env(timeframe=self.timeframe)
        fast_sma = resolve_int_override("XA_FAST_SMA", self._default_fast_sma, lo=5, hi=500)
        slow_sma = max(fast_sma + 1, resolve_int_override("XA_SLOW_SMA", self._default_slow_sma, lo=10, hi=1000))
        vol_cap = resolve_float_override("XA_VOL_CAP", self._default_vol_cap, lo=0.2, hi=5.0)
        vol_hyst = resolve_float_override("XA_VOL_HYST", self._default_vol_hyst, lo=0.0, hi=2.0)
        k = max(1, int(self._max_positions))
        target_w = round(1.0 / float(k), 4)
        return XassetTrendConfig(
            timeframe=self.timeframe,
            min_dollar_vol=0.0,
            min_price=1.0,
            use_adjusted_data=base.use_adjusted_data,
            history_calendar_days=max(3000, base.history_calendar_days),
            yf_max_workers=base.yf_max_workers,
            yf_retries=base.yf_retries,
            yf_backoff_seconds=base.yf_backoff_seconds,
            yf_batch_size=base.yf_batch_size,
            eval_max_workers=base.eval_max_workers,
            request_sleep=base.request_sleep,
            rs_benchmark="SPY",
            max_tickers=max_tickers if max_tickers is not None else base.max_tickers,
            max_open_positions=k,
            max_pos_weight=min(1.0, target_w + 0.05),
            target_weight=target_w,
            fast_sma=fast_sma,
            slow_sma=slow_sma,
            ma_type=_normalize_ma_type(self._default_ma_type),
            vol_window=self._default_vol_window,
            rel_vol_window=self._default_rel_vol_window,
            vol_cap=vol_cap,
            vol_hyst=vol_hyst,
            mom_lookback=self._default_mom_lookback,
            mom_skip=self._default_mom_skip,
            cash_sweep_ticker=self._default_cash_sweep,
            min_cash_sweep_pct=0.05,
        )

    def min_history_bars(self, cfg: Any) -> int:
        return int(getattr(cfg, "min_strategy_bars", 2))

    def min_price(self, cfg: Any) -> float:
        return float(getattr(cfg, "min_price", 1.0))

    def min_dollar_vol(self, cfg: Any) -> float:
        return float(getattr(cfg, "min_dollar_vol", 0.0))

    def max_positions(self, cfg: Any) -> int:
        return int(getattr(cfg, "max_open_positions", self._max_positions))

    def max_position_weight(self, cfg: Any) -> float:
        return float(getattr(cfg, "max_pos_weight", 0.55))

    def max_positions_per_sector(self, cfg: Any) -> int | None:
        return 1

    def max_entries_per_session(self, cfg: Any) -> int | None:
        return self.max_positions(cfg)

    def cash_sweep_ticker(self, cfg: Any) -> str | None:
        tk = str(getattr(cfg, "cash_sweep_ticker", self._default_cash_sweep) or "").strip().upper()
        return tk or None

    def min_cash_sweep_usd(self, cfg: Any) -> float:
        return 500.0

    def custom_universe(self, cfg: Any) -> tuple[list[str], dict[str, str]] | None:
        tickers: list[str] = []
        sector_map: dict[str, str] = {}
        for p in self._pairs:
            for tk in (p.signal_ticker, p.lev_ticker):
                t_up = tk.upper().strip()
                if t_up and t_up not in sector_map:
                    tickers.append(t_up)
                    sector_map[t_up] = p.sector
        return tickers, sector_map

    def extra_reference_tickers(self, cfg: Any) -> list[str]:
        return [p.signal_ticker.upper().strip() for p in self._pairs]

    def set_qqq_data(self, qqq_bars: pd.DataFrame | None) -> None:
        if qqq_bars is None or qqq_bars.empty or "Date" not in qqq_bars.columns or "Close" not in qqq_bars.columns:
            self._qqq_dates_d = None
            self._qqq_closes = None
            return
        dates_d = series_to_day_i64(to_naive_market_series(qqq_bars["Date"]))
        closes = qqq_bars["Close"].to_numpy(dtype=float)
        valid = np.isfinite(closes) & (closes > 0.0)
        self._qqq_dates_d = dates_d[valid]
        self._qqq_closes = closes[valid]

    def set_reference_data(self, ref_bars: dict[str, pd.DataFrame], cfg: Any = None) -> None:
        self._ref_series.clear()
        self._signal_cache.clear()
        if not ref_bars:
            return
        for tk, df in ref_bars.items():
            if df is None or df.empty or "Date" not in df.columns or "Close" not in df.columns:
                continue
            dates_d = series_to_day_i64(to_naive_market_series(df["Date"]))
            closes = df["Close"].to_numpy(dtype=float)
            valid = np.isfinite(closes) & (closes > 0.0)
            if np.any(valid):
                self._ref_series[str(tk).upper().strip()] = (dates_d[valid], closes[valid])

    def _signal_closes_at(self, sig_tk: str, as_of_day: pd.Timestamp) -> tuple[np.ndarray | None, int]:
        sig_up = str(sig_tk).upper().strip()
        as_of_d = to_day_i64(to_naive_market_ts(as_of_day))
        dates_d: np.ndarray | None = None
        closes: np.ndarray | None = None
        if sig_up == "QQQ" and self._qqq_dates_d is not None and self._qqq_closes is not None:
            dates_d, closes = self._qqq_dates_d, self._qqq_closes
        elif sig_up in self._ref_series:
            dates_d, closes = self._ref_series[sig_up]
        if dates_d is None or closes is None or len(dates_d) == 0:
            return None, as_of_d
        end = int(np.searchsorted(dates_d, as_of_d, side="right"))
        if end <= 0:
            return None, as_of_d
        return closes[:end], as_of_d

    def _pair_signal(
        self,
        pair: _MacroAssetPair,
        as_of_day: pd.Timestamp,
        cfg: Any,
    ) -> tuple[str | None, float | None, dict[str, float]]:
        sig_tk = pair.signal_ticker.upper().strip()
        closes, as_of_d = self._signal_closes_at(sig_tk, as_of_day)
        if closes is None or len(closes) == 0:
            return None, None, {}
        fast_sma = int(getattr(cfg, "fast_sma", self._default_fast_sma))
        slow_sma = int(getattr(cfg, "slow_sma", self._default_slow_sma))
        ma_type = _normalize_ma_type(getattr(cfg, "ma_type", self._default_ma_type))
        vol_window = int(getattr(cfg, "vol_window", self._default_vol_window))
        rel_vol_window = int(getattr(cfg, "rel_vol_window", self._default_rel_vol_window))
        vol_cap = float(getattr(cfg, "vol_cap", self._default_vol_cap))
        vol_hyst = float(getattr(cfg, "vol_hyst", self._default_vol_hyst))
        mom_lb = int(getattr(cfg, "mom_lookback", self._default_mom_lookback))
        mom_skip = int(getattr(cfg, "mom_skip", self._default_mom_skip))
        cache_key = (
            sig_tk,
            as_of_d,
            len(closes),
            round(float(closes[-1]), 6),
            fast_sma,
            slow_sma,
            ma_type,
            vol_window,
            rel_vol_window,
            round(vol_cap, 6),
            round(vol_hyst, 6),
            mom_lb,
            mom_skip,
        )
        hit = self._signal_cache.get(cache_key)
        if hit is not None:
            return hit
        state, diag = _compute_regime_state(
            closes,
            fast_sma=fast_sma,
            slow_sma=slow_sma,
            vol_window=vol_window,
            vol_cap=vol_cap,
            vol_hyst=vol_hyst,
            rel_vol_window=rel_vol_window,
            ma_type=ma_type,
            require_neg_ret_for_vol_exit=True,
            require_pos_ret_for_vol_entry=False,
            use_trend_filter=True,
        )
        mom_12_1 = _compute_mom_12_1(closes, lookback=mom_lb, skip=mom_skip)
        res = (state, mom_12_1, diag)
        if len(self._signal_cache) > 256:
            self._signal_cache.clear()
        self._signal_cache[cache_key] = res
        return res

    def _active_ticker_for_state(self, pair: _MacroAssetPair, state: str | None) -> str | None:
        if state == STATE_CALM_BULL:
            return pair.lev_ticker.upper().strip()
        if state == STATE_HIGH_VOL_BULL:
            return pair.signal_ticker.upper().strip()
        return None

    def precompute_history(
        self,
        df: pd.DataFrame,
        as_of_day: pd.Timestamp,
        cfg: Any,
    ) -> dict[str, Any] | None:
        if df is None or df.empty:
            return None
        tk = str(df.attrs.get("ticker", "")).upper().strip()
        if tk and tk not in self._ticker_to_pair:
            return None
        work = prepare_ohlcv_df(df, as_of_day)
        if len(work) < self.min_history_bars(cfg):
            return None
        out: dict[str, Any] = {
            "work": work,
            "arrays": work.attrs["_ohlc_arrays"],
            "dates_d": series_to_day_i64(work["Date"]),
            "breakouts": None,
        }
        if tk:
            out["ticker"] = tk
        return out

    def _build_candidate(
        self,
        ticker: str,
        pair: _MacroAssetPair,
        as_of_ts: pd.Timestamp,
        close_now: float,
        vol_now: float,
        arrays: dict[str, np.ndarray],
        bar_idx: int,
        state: str,
        mom_12_1: float,
        diag: dict[str, float],
        cfg: Any,
        sector_rs_pct: float | None,
    ) -> dict[str, Any]:
        a = max(0, bar_idx - 19)
        c20 = arrays["close"][a:bar_idx + 1]
        v20 = arrays["volume"][a:bar_idx + 1]
        dv20 = float(np.mean(c20 * v20)) if len(c20) > 0 else close_now * vol_now
        spread = float(diag.get("spread_pct", 0.0))
        vol_ann = float(diag.get("vol_ann", 0.0))
        target_w = float(getattr(cfg, "target_weight", 1.0 / max(1, self._max_positions)))
        return {
            "date": as_of_ts.strftime("%Y-%m-%d"),
            "ticker": ticker,
            "signal_ticker": pair.signal_ticker,
            "close": round(close_now, 4),
            "volume": vol_now,
            "dollar_volume": dv20,
            "initial_stop": 0.0,
            "consol_low": 0.0,
            "consol_high": round(close_now, 2),
            "signal_high": round(close_now, 2),
            "target_weight": target_w,
            "regime_state": state,
            "mom_score": float(mom_12_1),
            "ret_12_1_pct": round(mom_12_1 * 100.0, 2),
            "regime_spread_pct": round(spread, 2),
            "regime_vol_ann": round(vol_ann * 100.0, 2),
            "conviction": round(max(0.0, min(100.0, 50.0 + mom_12_1 * 100.0)), 1),
            "potential": round(abs(spread), 1),
            "headroom_r": 0.0,
            "sector": pair.sector,
            "sector_rs_pct": sector_rs_pct,
            "is_recovery_base": False,
            "cleanliness_score": round(max(0.0, 100.0 - vol_ann * 100.0), 1),
        }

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
        if bar_idx < 0 or bar_idx + 1 < self.min_history_bars(cfg):
            return None
        arrays = precomp["arrays"]
        vol_now = float(arrays["volume"][bar_idx])
        close_now = float(arrays["close"][bar_idx])
        if vol_now <= 0.0 or not math.isfinite(close_now) or close_now <= 0.0:
            return None
        tk = str(precomp.get("ticker") or precomp["work"].attrs.get("ticker", "")).upper().strip()
        pair = self._ticker_to_pair.get(tk)
        if pair is None:
            return None
        as_of_ts = pd.Timestamp(day_i64_to_str(int(precomp["dates_d"][bar_idx])))
        state, mom_12_1, diag = self._pair_signal(pair, as_of_ts, cfg)
        if state is None or mom_12_1 is None or mom_12_1 <= 0.0:
            return None
        active_tk = self._active_ticker_for_state(pair, state)
        if active_tk != tk:
            return None
        return self._build_candidate(
            ticker=tk,
            pair=pair,
            as_of_ts=as_of_ts,
            close_now=close_now,
            vol_now=vol_now,
            arrays=arrays,
            bar_idx=bar_idx,
            state=state,
            mom_12_1=mom_12_1,
            diag=diag,
            cfg=cfg,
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
        work = df if pre_cleaned else prepare_ohlcv_df(df, as_of_day)
        if len(work) < self.min_history_bars(cfg):
            return {"date": None}
        tk = str(df.attrs.get("ticker") or work.attrs.get("ticker", "")).upper().strip()
        pair = self._ticker_to_pair.get(tk)
        if pair is None:
            return {"date": None}
        arrays = work.attrs.get("_ohlc_arrays")
        if arrays is None:
            arrays = {
                "close": work["Close"].to_numpy(dtype=float),
                "volume": work["Volume"].to_numpy(dtype=float),
            }
        bar_idx = len(arrays["close"]) - 1
        close_now = float(arrays["close"][bar_idx])
        vol_now = float(arrays["volume"][bar_idx])
        if vol_now <= 0.0 or not math.isfinite(close_now) or close_now <= 0.0:
            return {"date": None}
        as_of_ts = to_naive_market_ts(as_of_day)
        state, mom_12_1, diag = self._pair_signal(pair, as_of_ts, cfg)
        if state is None or mom_12_1 is None or mom_12_1 <= 0.0:
            return {"date": None}
        active_tk = self._active_ticker_for_state(pair, state)
        if active_tk != tk:
            return {"date": None}
        return self._build_candidate(
            ticker=tk,
            pair=pair,
            as_of_ts=as_of_ts,
            close_now=close_now,
            vol_now=vol_now,
            arrays=arrays,
            bar_idx=bar_idx,
            state=state,
            mom_12_1=mom_12_1,
            diag=diag,
            cfg=cfg,
            sector_rs_pct=sector_rs_pct,
        )

    def entry_notional_pct(self, cand: dict[str, Any], cfg: Any) -> float | None:
        tw = cand.get("target_weight")
        if tw is not None and float(tw) > 0.0:
            return float(tw)
        return float(getattr(cfg, "target_weight", 1.0 / max(1, self._max_positions)))

    def initial_stop_price(self, cand: dict[str, Any]) -> float:
        return 0.0

    def init_position_fields(self, cand: dict[str, Any], session_str: str) -> dict[str, Any]:
        fields = super().init_position_fields(cand, session_str)
        fields["signal_ticker"] = str(cand.get("signal_ticker", ""))
        fields["regime_state"] = str(cand.get("regime_state", ""))
        fields["target_weight"] = round(float(cand.get("target_weight", 0.5)), 4)
        fields["ret_12_1_pct"] = float(cand.get("ret_12_1_pct", 0.0))
        fields["regime_spread_pct"] = float(cand.get("regime_spread_pct", 0.0))
        fields["regime_vol_ann"] = float(cand.get("regime_vol_ann", 0.0))
        return fields

    def rank_key(self, cand: dict[str, Any]) -> tuple[Any, ...]:
        return (-float(cand.get("mom_score", -1e9)), str(cand.get("ticker", "")))

    def manage_position(
        self,
        pos: dict[str, Any],
        bars_df: pd.DataFrame,
        as_of_day: pd.Timestamp,
        cfg: Any,
        precomputed: dict[str, Any] | None = None,
        closed_trades: list[dict[str, Any]] | None = None,
        portfolio_equity: float | None = None,
    ) -> dict[str, Any] | None:
        tk = str(pos.get("ticker", "")).upper().strip()
        pair = self._ticker_to_pair.get(tk)
        if pair is None:
            return None
        state, _, _ = self._pair_signal(pair, as_of_day, cfg)
        if state is None:
            return None
        active_tk = self._active_ticker_for_state(pair, state)
        if active_tk == tk:
            return None
        if state == STATE_DEFENSIVE:
            return {"exit": True, "exit_reason": f"{pair.signal_ticker}_DEATH_CROSS"}
        if state == STATE_HIGH_VOL_BULL:
            return {"exit": True, "exit_reason": f"{pair.signal_ticker}_VOL_STEPDOWN"}
        if state == STATE_CALM_BULL:
            return {"exit": True, "exit_reason": f"{pair.signal_ticker}_VOL_STEPUP"}
        return {"exit": True, "exit_reason": "REGIME_EXIT"}


class XassetLevTop2RelVolStrategy(_XassetLevTopNBase):
    """Top-2 non-Nasdaq leveraged macro trend rotation: SPY/IWM/GLD/TLT/EEM."""

    name = "xasset_lev_top2_relvol"
    description = (
        "Concentrated Top-2 leveraged cross-asset trend rotation (zero Nasdaq-100): "
        "SPY->UPRO (3x), IWM->TNA (3x), GLD->UGL (2x), TLT->TMF (3x), EEM->EDC (3x). "
        "Enters top-2 positive 12-1 momentum assets with EMA50 >= EMA200; scales 3x/2x calm "
        "vs 1x elevated vol (vol20/vol252 <= 1.0 ±0.30, down-vol exit). Zero forced monthly "
        "rebalancing; exits only on death cross or vol-regime flip; SHY cash sweep for idle slots."
    )
    _pairs = _NON_NASDAQ_PAIRS
    _max_positions = 2


class XassetGlobalTop2RelVolStrategy(_XassetLevTopNBase):
    """Top-2 global leveraged macro trend rotation: QQQ/SPY/IWM/GLD/TLT/EEM."""

    name = "xasset_global_top2_relvol"
    description = (
        "Concentrated Top-2 global leveraged cross-asset trend rotation: "
        "QQQ->TQQQ (3x), SPY->UPRO (3x), IWM->TNA (3x), GLD->UGL (2x), TLT->TMF (3x), "
        "EEM->EDC (3x). Enters top-2 positive 12-1 momentum assets with EMA50 >= EMA200; "
        "scales 3x/2x calm vs 1x elevated vol (vol20/vol252 <= 1.0 ±0.30, down-vol exit). "
        "Zero forced monthly rebalancing; exits only on death cross or vol-regime flip; "
        "SHY cash sweep for idle slots."
    )
    _pairs = _GLOBAL_PAIRS
    _max_positions = 2
