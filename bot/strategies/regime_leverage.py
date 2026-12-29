"""
Golden Cross + Realized-Volatility Step-Down Leveraged ETF Strategies
=====================================================================
Four empirically validated, scale-free, low-turnover daily regime strategies
sharing one causal 3-state signal engine on `QQQ` (`vol20 / vol252 <= 1.0 ± 0.30`):

1. `tqqq_qqq_split_hedged_relvol` (default, 50/50 split: `stay_relvol` + `ema_relvol`) —
   Allocates 50% to `SMA50/200` stay-in-equity (`QQQ`) and 50% to `EMA50/200`
   `GLD/SHY` bear-hedged sleeves inside one account, resizing only on sleeve regime flips
   (zero drift-rebalance tax).
2. `tqqq_qqq_stay_relvol` (scale-free 3x SMA, stay-in-equity) —
   `SMA 50/200` + `vol20/vol252 <= 1.0 (±0.30)` with `TQQQ` (3x) in calm bull
   and `QQQ` (1x) in both elevated-vol bull and death cross.
3. `tqqq_qqq_ema_relvol` (scale-free 3x EMA, `GLD/SHY` bear hedge) —
   `EMA 50/200` + `vol20/vol252 <= 1.0 (±0.30)` with `TQQQ` (3x) / `QQQ` (1x) /
   `50% GLD + 50% SHY` in death cross for secular-bear protection.
4. `tqqq_qqq_split_growth_relvol` (50/50 split: `stay_relvol` + pure relative-vol no-MA) —
   Allocates 50% to `SMA50/200` stay-in-equity (`QQQ`) and 50% to pure relative-vol
   (`use_trend_filter = False`) sleeves inside one account, resizing only on sleeve regime flips
   (zero drift-rebalance tax).

Pairing a stay-in-equity strategy with a `GLD/SHY` bear-hedged counterpart in
separate accounts (or via `tqqq_qqq_split_hedged_relvol`) forms a
`50% QQQ / 25% GLD / 25% SHY` death-cross hybrid.

Signal Engine (computed strictly causally over `QQQ` closes <= `as_of_day`):
  - `MA_fast < MA_slow` (Death Cross; `SMA` or `EMA` via `ma_type`) -> `defensive`
  - `MA_fast >= MA_slow` (Golden Cross):
      - Fixed-vol mode (`rel_vol_window == 0`): compares `vol20` against `vol_cap ± vol_hyst`
      - Scale-free mode (`rel_vol_window > 0`): compares `vol20 / vol252` against `1.0 ± vol_hyst`
      - From `calm_bull`: step down to `high_vol_bull` if metric > `mid + vol_hyst`
      - From `high_vol_bull`: step up to `calm_bull` if metric < `mid - vol_hyst`
      - From `None` / `defensive`: enter `calm_bull` if metric <= `mid` else `high_vol_bull`
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any

import numpy as np
import pandas as pd

from strategies.base import BaseStrategy, BaseStrategyConfig
from strategies._common import resolve_bool_override, resolve_float_override, resolve_int_override
from time_utils import day_i64_to_str, prepare_ohlcv_df, series_to_day_i64, to_day_i64, to_naive_market_series, to_naive_market_ts

STATE_CALM_BULL = "calm_bull"
STATE_HIGH_VOL_BULL = "high_vol_bull"
STATE_DEFENSIVE = "defensive"

_ETF_SECTORS: dict[str, str] = {
    "QQQ": "ETF - Nasdaq-100",
    "QLD": "ETF - 2x Nasdaq-100",
    "TQQQ": "ETF - 3x Nasdaq-100",
    "GLD": "ETF - Gold",
    "UGL": "ETF - 2x Gold",
    "SHY": "ETF - Short Treasury",
    "IEF": "ETF - Treasury",
    "TLT": "ETF - Long Treasury",
    "TMF": "ETF - 3x Long Treasury",
    "UBT": "ETF - 2x Long Treasury",
    "SPY": "ETF - S&P 500",
    "SSO": "ETF - 2x S&P 500",
    "UPRO": "ETF - 3x S&P 500",
    "IWM": "ETF - Russell 2000",
    "UWM": "ETF - 2x Russell 2000",
    "TNA": "ETF - 3x Russell 2000",
    "EEM": "ETF - Emerging Markets",
    "EET": "ETF - 2x Emerging Markets",
    "EDC": "ETF - 3x Emerging Markets",
}


@dataclass(frozen=True)
class RegimeLeverageConfig(BaseStrategyConfig):
    """Configuration for Golden Cross + realized-vol step-down leveraged ETF strategies."""

    timeframe: str = "daily"
    min_dollar_vol: float = 0.0
    min_price: float = 1.0
    signal_ticker: str = "QQQ"
    bull_ticker: str = "QLD"
    mid_ticker: str = "QQQ"
    defensive_weights: tuple[tuple[str, float], ...] = (("GLD", 0.5), ("SHY", 0.5))
    fast_sma: int = 50
    slow_sma: int = 200
    ma_type: str = "sma"  # "sma" or "ema"
    vol_window: int = 20
    rel_vol_window: int = 0  # > 0 enables scale-free vol_short / vol_long comparison
    vol_cap: float = 0.28
    vol_hyst: float = 0.04
    require_neg_ret_for_vol_exit: bool = False  # Only step down on vol spike when vol_window return < 0
    require_pos_ret_for_vol_entry: bool = False  # Only step up into calm_bull when vol_window return > 0
    use_trend_filter: bool = True  # False disables the MA trend gate (pure relative-vol switching)
    catastrophe_stop_pct: float = 0.0  # 0.0 = pure regime exits (no hard stop)
    max_open_positions: int = 2
    max_pos_weight: float = 1.0

    @property
    def min_strategy_bars(self) -> int:
        # Individual leveraged ETFs (e.g., TQQQ post-2010) may have short histories
        # right after launch; the 200-day regime is evaluated strictly on `signal_ticker`.
        return 2

    def target_weights_for_state(self, state: str) -> dict[str, float]:
        if state == STATE_CALM_BULL:
            return {self.bull_ticker.upper().strip(): 1.0}
        if state == STATE_HIGH_VOL_BULL:
            return {self.mid_ticker.upper().strip(): 1.0}
        out: dict[str, float] = {}
        for tk, w in self.defensive_weights:
            t_up = str(tk).upper().strip()
            if t_up and w > 0.0:
                out[t_up] = out.get(t_up, 0.0) + float(w)
        return out

    def universe_tickers(self) -> list[str]:
        seen: list[str] = []
        for tk in [self.signal_ticker, self.bull_ticker, self.mid_ticker, *[t for t, _ in self.defensive_weights]]:
            t_up = str(tk).upper().strip()
            if t_up and t_up not in seen:
                seen.append(t_up)
        return seen


def _normalize_ma_type(raw: str | None) -> str:
    mt = str(raw or "sma").strip().lower()
    if mt not in ("sma", "ema"):
        raise ValueError(f"Invalid ma_type '{raw}'. Expected 'sma' or 'ema'.")
    return mt


def _compute_regime_state(
    closes: np.ndarray,
    fast_sma: int = 50,
    slow_sma: int = 200,
    vol_window: int = 20,
    vol_cap: float = 0.28,
    vol_hyst: float = 0.04,
    rel_vol_window: int = 0,
    ma_type: str = "sma",
    require_neg_ret_for_vol_exit: bool = False,
    require_pos_ret_for_vol_entry: bool = False,
    use_trend_filter: bool = True,
) -> tuple[str | None, dict[str, float]]:
    """
    Walk the causal 3-state Golden Cross (`sma` or `ema`) + volatility-hysteresis
    machine across `closes` and return `(current_state, diagnostics)`.
    When `rel_vol_window > 0`, evaluates the scale-free ratio
    `vol_ann(vol_window) / vol_ann(rel_vol_window)` against `vol_cap ± vol_hyst`
    (with default `vol_cap = 1.0`, `vol_hyst = 0.30`).
    When `require_neg_ret_for_vol_exit` is True, a `calm_bull -> high_vol_bull`
    volatility step-down only fires if the trailing `vol_window`-bar log return
    is negative (avoids selling leveraged uptrends into bullish melt-up vol).
    When `require_pos_ret_for_vol_entry` is True, stepping up into `calm_bull`
    only fires if the trailing `vol_window`-bar log return is positive (avoids
    re-leveraging into calm grinding downtrends).
    When `use_trend_filter` is False, skips the MA trend gate and switches purely
    between `calm_bull` and `high_vol_bull` using the volatility hysteresis rule.
    """
    mt = _normalize_ma_type(ma_type)
    n = int(len(closes))
    rw = int(rel_vol_window)
    trend_bars = int(slow_sma) if use_trend_filter else 0
    min_bars = max(trend_bars, int(vol_window) + 1, (rw + 1) if rw > 0 else 0)
    if n < min_bars or (use_trend_filter and (fast_sma <= 0 or slow_sma <= 0)) or vol_window < 2 or (rw > 0 and rw < 2):
        return None, {}

    arr = np.asarray(closes, dtype=float)
    valid_mask = np.isfinite(arr) & (arr > 0.0)
    if not np.all(valid_mask):
        arr = arr[valid_mask]
        n = int(len(arr))
        if n < min_bars:
            return None, {}

    close_s = pd.Series(arr, dtype=float)
    if use_trend_filter:
        if mt == "ema":
            fast_arr = close_s.ewm(span=int(fast_sma), adjust=False).mean().to_numpy(dtype=float)
            slow_arr = close_s.ewm(span=int(slow_sma), adjust=False).mean().to_numpy(dtype=float)
        else:
            fast_arr = close_s.rolling(int(fast_sma), min_periods=int(fast_sma)).mean().to_numpy(dtype=float)
            slow_arr = close_s.rolling(int(slow_sma), min_periods=int(slow_sma)).mean().to_numpy(dtype=float)
    else:
        fast_arr = np.zeros(n, dtype=float)
        slow_arr = np.zeros(n, dtype=float)

    w = int(vol_window)
    ann = math.sqrt(252.0)
    # Use pandas rolling sum/std (centered variance) instead of manual cumsum(x^2) to avoid cancellation
    log_ret_s = np.log(close_s).diff()
    ret_sum_arr = log_ret_s.rolling(w, min_periods=w).sum().to_numpy(dtype=float)
    vol_arr = (log_ret_s.rolling(w, min_periods=w).std(ddof=1) * ann).to_numpy(dtype=float)
    if rw > 0:
        vol_long_arr = (log_ret_s.rolling(rw, min_periods=rw).std(ddof=1) * ann).to_numpy(dtype=float)
    else:
        vol_long_arr = None

    state: str | None = None
    hi_th = float(vol_cap) + float(vol_hyst)
    lo_th = max(0.0, float(vol_cap) - float(vol_hyst))
    vc = float(vol_cap)

    for i in range(min_bars - 1, n):
        sf = float(fast_arr[i])
        ss = float(slow_arr[i])
        s1 = float(ret_sum_arr[i])
        vv = float(vol_arr[i])

        if vol_long_arr is not None:
            vl = float(vol_long_arr[i])
            metric = (vv / vl) if (math.isfinite(vl) and vl > 1e-8) else 1.0
        else:
            metric = vv

        if use_trend_filter and sf < ss:
            state = STATE_DEFENSIVE
        elif state == STATE_CALM_BULL:
            vol_exit = metric > hi_th and (not require_neg_ret_for_vol_exit or s1 < 0.0)
            state = STATE_HIGH_VOL_BULL if vol_exit else STATE_CALM_BULL
        elif state == STATE_HIGH_VOL_BULL:
            vol_enter = metric < lo_th and (not require_pos_ret_for_vol_entry or s1 > 0.0)
            state = STATE_CALM_BULL if vol_enter else STATE_HIGH_VOL_BULL
        else:
            vol_enter = metric <= vc and (not require_pos_ret_for_vol_entry or s1 > 0.0)
            state = STATE_CALM_BULL if vol_enter else STATE_HIGH_VOL_BULL

    last_idx = n - 1
    last_sf = float(fast_arr[last_idx])
    last_ss = float(slow_arr[last_idx])
    last_vol = float(vol_arr[last_idx])
    out_diag: dict[str, float] = {
        "close": float(arr[last_idx]),
        "sma_fast": last_sf,
        "sma_slow": last_ss,
        "ma_fast": last_sf,
        "ma_slow": last_ss,
        "vol_ann": last_vol,
        "spread_pct": float((last_sf / last_ss - 1.0) * 100.0) if last_ss > 0 else 0.0,
    }
    if vol_long_arr is not None:
        last_vl = float(vol_long_arr[last_idx])
        out_diag["vol_long_ann"] = last_vl
        out_diag["vol_ratio"] = float((last_vol / last_vl) if (math.isfinite(last_vl) and last_vl > 1e-8) else 1.0)
    return state, out_diag


class _RegimeLeverageBase(BaseStrategy):
    """Shared causal Golden Cross + volatility step-down ETF strategy base."""

    timeframe: str = "daily"
    universe_scope: str = "custom"

    _default_signal_ticker: str = "QQQ"
    _default_bull: str = "QLD"
    _default_mid: str = "QQQ"
    _default_defensive: tuple[tuple[str, float], ...] = (("GLD", 0.5), ("SHY", 0.5))
    _default_vol_cap: float = 0.28
    _default_vol_hyst: float = 0.04
    _default_fast_sma: int = 50
    _default_slow_sma: int = 200
    _default_ma_type: str = "sma"
    _default_vol_window: int = 20
    _default_rel_vol_window: int = 0
    _default_require_neg_ret_for_vol_exit: bool = False
    _default_require_pos_ret_for_vol_entry: bool = False
    _default_use_trend_filter: bool = True

    def __init__(self) -> None:
        self._qqq_dates_d: np.ndarray | None = None
        self._qqq_closes: np.ndarray | None = None
        self._ref_series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._regime_cache: dict[tuple[Any, ...], tuple[str | None, dict[str, float]]] = {}

    def prepare_config(
        self,
        timeframe: str | None = None,
        max_tickers: int | None = None,
    ) -> RegimeLeverageConfig:
        self.enforce_timeframe(timeframe)
        base = BaseStrategyConfig.from_env(timeframe=self.timeframe)
        fast_sma = resolve_int_override("RL_FAST_SMA", self._default_fast_sma, lo=1, hi=10_000)
        slow_sma = max(fast_sma + 1, resolve_int_override("RL_SLOW_SMA", self._default_slow_sma, lo=2, hi=10_000))
        ma_type_raw = os.environ.get("RL_MA_TYPE", "").strip()
        ma_type = _normalize_ma_type(ma_type_raw if ma_type_raw else self._default_ma_type)
        vol_window = resolve_int_override("RL_VOL_WINDOW", self._default_vol_window, lo=5, hi=10_000)
        rel_vol_raw = resolve_int_override("RL_REL_VOL_WINDOW", self._default_rel_vol_window, lo=0, hi=10_000)
        rel_vol_window = max(vol_window + 1, rel_vol_raw) if rel_vol_raw > 0 else 0
        vol_cap = resolve_float_override("RL_VOL_CAP", self._default_vol_cap, lo=0.05, hi=100.0)
        vol_hyst = resolve_float_override("RL_VOL_HYST", self._default_vol_hyst, lo=0.0, hi=100.0)
        require_neg_ret = resolve_bool_override("RL_REQUIRE_NEG_RET", self._default_require_neg_ret_for_vol_exit)
        require_pos_ret = resolve_bool_override("RL_REQUIRE_POS_RET", self._default_require_pos_ret_for_vol_entry)
        use_trend_filter = resolve_bool_override("RL_USE_TREND_FILTER", self._default_use_trend_filter)
        max_pos = max(1, len({t for t, _ in self._default_defensive}))
        return RegimeLeverageConfig(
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
            signal_ticker=self._default_signal_ticker,
            bull_ticker=self._default_bull,
            mid_ticker=self._default_mid,
            defensive_weights=self._default_defensive,
            fast_sma=fast_sma,
            slow_sma=slow_sma,
            ma_type=ma_type,
            vol_window=vol_window,
            rel_vol_window=rel_vol_window,
            vol_cap=vol_cap,
            vol_hyst=vol_hyst,
            require_neg_ret_for_vol_exit=require_neg_ret,
            require_pos_ret_for_vol_entry=require_pos_ret,
            use_trend_filter=use_trend_filter,
            catastrophe_stop_pct=0.0,
            max_open_positions=max_pos,
            max_pos_weight=1.0,
        )

    def min_history_bars(self, cfg: Any) -> int:
        return int(getattr(cfg, "min_strategy_bars", 2))

    def min_price(self, cfg: Any) -> float:
        return float(getattr(cfg, "min_price", 1.0))

    def min_dollar_vol(self, cfg: Any) -> float:
        return float(getattr(cfg, "min_dollar_vol", 0.0))

    def max_positions(self, cfg: Any) -> int:
        return int(getattr(cfg, "max_open_positions", max(1, len(getattr(cfg, "defensive_weights", (("SHY", 1.0),))))))

    def max_position_weight(self, cfg: Any) -> float:
        return float(getattr(cfg, "max_pos_weight", 1.0))

    def max_positions_per_sector(self, cfg: Any) -> int | None:
        return None

    def max_entries_per_session(self, cfg: Any) -> int | None:
        return None

    def custom_universe(self, cfg: Any) -> tuple[list[str], dict[str, str]] | None:
        tickers = cfg.universe_tickers() if hasattr(cfg, "universe_tickers") else [self._default_bull, self._default_mid, "SHY"]
        sector_map = {tk: _ETF_SECTORS.get(tk, "ETF") for tk in tickers}
        return tickers, sector_map

    def extra_reference_tickers(self, cfg: Any) -> list[str]:
        sig = str(getattr(cfg, "signal_ticker", "QQQ")).upper().strip()
        return [sig]

    def set_qqq_data(self, qqq_bars: pd.DataFrame | None) -> None:
        if qqq_bars is None or qqq_bars.empty or "Date" not in qqq_bars.columns or "Close" not in qqq_bars.columns:
            self._qqq_dates_d = None
            self._qqq_closes = None
            return
        dates_s = to_naive_market_series(qqq_bars["Date"])
        closes = qqq_bars["Close"].to_numpy(dtype=float)
        dates_d = series_to_day_i64(dates_s)
        valid = np.isfinite(closes) & (closes > 0.0)
        self._qqq_dates_d = dates_d[valid]
        self._qqq_closes = closes[valid]

    def set_reference_data(self, ref_bars: dict[str, pd.DataFrame], cfg: Any = None) -> None:
        self._ref_series.clear()
        self._regime_cache.clear()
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

    def _signal_series_for(self, signal_ticker: str, as_of_day: pd.Timestamp) -> tuple[np.ndarray | None, np.ndarray | None, int]:
        sig_tk = str(signal_ticker or "QQQ").upper().strip()
        as_of_d = to_day_i64(to_naive_market_ts(as_of_day))
        dates_d: np.ndarray | None = None
        closes: np.ndarray | None = None
        if sig_tk == "QQQ" and self._qqq_dates_d is not None and self._qqq_closes is not None:
            dates_d, closes = self._qqq_dates_d, self._qqq_closes
        elif sig_tk in self._ref_series:
            dates_d, closes = self._ref_series[sig_tk]
        if dates_d is None or closes is None or len(dates_d) == 0:
            return None, None, as_of_d
        end = int(np.searchsorted(dates_d, as_of_d, side="right"))
        if end <= 0:
            return None, None, as_of_d
        return dates_d[:end], closes[:end], as_of_d

    def _signal_closes_at(self, as_of_day: pd.Timestamp, cfg: Any) -> tuple[np.ndarray | None, int]:
        sig_tk = str(getattr(cfg, "signal_ticker", self._default_signal_ticker)).upper().strip()
        _, closes, as_of_d = self._signal_series_for(sig_tk, as_of_day)
        return closes, as_of_d

    def current_regime(self, as_of_day: pd.Timestamp, cfg: Any) -> tuple[str | None, dict[str, float]]:
        closes, as_of_d = self._signal_closes_at(as_of_day, cfg)
        if closes is None or len(closes) == 0:
            return None, {}
        fast_sma = int(getattr(cfg, "fast_sma", self._default_fast_sma))
        slow_sma = int(getattr(cfg, "slow_sma", self._default_slow_sma))
        ma_type = _normalize_ma_type(getattr(cfg, "ma_type", self._default_ma_type))
        vol_window = int(getattr(cfg, "vol_window", self._default_vol_window))
        rel_vol_window = int(getattr(cfg, "rel_vol_window", self._default_rel_vol_window))
        vol_cap = float(getattr(cfg, "vol_cap", self._default_vol_cap))
        vol_hyst = float(getattr(cfg, "vol_hyst", self._default_vol_hyst))
        require_neg_ret = bool(getattr(cfg, "require_neg_ret_for_vol_exit", self._default_require_neg_ret_for_vol_exit))
        require_pos_ret = bool(getattr(cfg, "require_pos_ret_for_vol_entry", self._default_require_pos_ret_for_vol_entry))
        use_trend_filter = bool(getattr(cfg, "use_trend_filter", self._default_use_trend_filter))
        cache_key = (
            str(getattr(cfg, "signal_ticker", "QQQ")).upper().strip(),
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
            require_neg_ret,
            require_pos_ret,
            use_trend_filter,
        )
        hit = self._regime_cache.get(cache_key)
        if hit is not None:
            return hit
        res = _compute_regime_state(
            closes,
            fast_sma=fast_sma,
            slow_sma=slow_sma,
            vol_window=vol_window,
            vol_cap=vol_cap,
            vol_hyst=vol_hyst,
            rel_vol_window=rel_vol_window,
            ma_type=ma_type,
            require_neg_ret_for_vol_exit=require_neg_ret,
            require_pos_ret_for_vol_entry=require_pos_ret,
            use_trend_filter=use_trend_filter,
        )
        # Keep cache bounded
        if len(self._regime_cache) > 64:
            self._regime_cache.clear()
        self._regime_cache[cache_key] = res
        return res

    def precompute_history(
        self,
        df: pd.DataFrame,
        as_of_day: pd.Timestamp,
        cfg: Any,
    ) -> dict[str, Any] | None:
        if df is None or df.empty:
            return None
        tk_attr = str(df.attrs.get("ticker", "")).upper().strip()
        work = prepare_ohlcv_df(df, as_of_day)
        if len(work) < self.min_history_bars(cfg):
            return None
        arrays = work.attrs["_ohlc_arrays"]
        out: dict[str, Any] = {
            "work": work,
            "arrays": arrays,
            "dates_d": series_to_day_i64(work["Date"]),
            "breakouts": None,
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
        if bar_idx < 0 or bar_idx + 1 < self.min_history_bars(cfg):
            return None
        arrays = precomp["arrays"]
        vol_now = float(arrays["volume"][bar_idx])
        close_now = float(arrays["close"][bar_idx])
        if vol_now <= 0.0 or not math.isfinite(close_now) or close_now <= 0.0:
            return None
        tk = str(precomp.get("ticker") or precomp["work"].attrs.get("ticker", "")).upper().strip()
        as_of_ts = pd.Timestamp(day_i64_to_str(int(precomp["dates_d"][bar_idx])))
        state, diag = self.current_regime(as_of_ts, cfg)
        if state is None:
            return None
        target_map = cfg.target_weights_for_state(state)
        target_w = target_map.get(tk, 0.0)
        if target_w <= 0.0:
            return None
        return self._build_candidate(
            ticker=tk,
            as_of_ts=as_of_ts,
            close_now=close_now,
            vol_now=vol_now,
            arrays=arrays,
            bar_idx=bar_idx,
            state=state,
            target_w=target_w,
            diag=diag,
            sector=sector or _ETF_SECTORS.get(tk, "ETF"),
            sector_rs_pct=sector_rs_pct,
        )

    def _build_candidate(
        self,
        ticker: str,
        as_of_ts: pd.Timestamp,
        close_now: float,
        vol_now: float,
        arrays: dict[str, np.ndarray],
        bar_idx: int,
        state: str,
        target_w: float,
        diag: dict[str, float],
        sector: str,
        sector_rs_pct: float | None,
    ) -> dict[str, Any]:
        a = max(0, bar_idx - 19)
        c20 = arrays["close"][a:bar_idx + 1]
        v20 = arrays["volume"][a:bar_idx + 1]
        dv20 = float(np.mean(c20 * v20)) if len(c20) > 0 else close_now * vol_now
        spread = float(diag.get("spread_pct", 0.0))
        vol_ann = float(diag.get("vol_ann", 0.0))
        return {
            "date": as_of_ts.strftime("%Y-%m-%d"),
            "ticker": ticker,
            "close": round(close_now, 4),
            "volume": vol_now,
            "dollar_volume": dv20,
            "initial_stop": 0.0,
            "consol_low": 0.0,
            "consol_high": round(close_now, 2),
            "signal_high": round(close_now, 2),
            "target_weight": float(target_w),
            "regime_state": state,
            "regime_spread_pct": round(spread, 2),
            "regime_vol_ann": round(vol_ann * 100.0, 2),
            "conviction": round(max(0.0, 50.0 + spread * 2.0), 1),
            "potential": round(abs(spread), 1),
            "headroom_r": 0.0,
            "sector": sector,
            "sector_rs_pct": sector_rs_pct,
            "is_recovery_base": False,
            "cleanliness_score": round(max(0.0, 100.0 - vol_ann * 100.0), 1),
        }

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

        tk = str(df.attrs.get("ticker") or work.attrs.get("ticker", "")).upper().strip()
        if not tk:
            return {"date": None}

        state, diag = self.current_regime(as_of_day, cfg)
        if state is None:
            return {"date": None}
        target_map = cfg.target_weights_for_state(state)
        target_w = target_map.get(tk, 0.0)
        if target_w <= 0.0:
            return {"date": None}

        return self._build_candidate(
            ticker=tk,
            as_of_ts=to_naive_market_ts(as_of_day),
            close_now=close_now,
            vol_now=vol_now,
            arrays=arrays,
            bar_idx=bar_idx,
            state=state,
            target_w=target_w,
            diag=diag,
            sector=sector or _ETF_SECTORS.get(tk, "ETF"),
            sector_rs_pct=sector_rs_pct,
        )

    def entry_notional_pct(self, cand: dict[str, Any], cfg: Any) -> float | None:
        tw = cand.get("target_weight")
        if tw is not None and float(tw) > 0.0:
            return float(tw)
        return 1.0

    def initial_stop_price(self, cand: dict[str, Any]) -> float:
        return 0.0

    def init_position_fields(self, cand: dict[str, Any], session_str: str) -> dict[str, Any]:
        fields = super().init_position_fields(cand, session_str)
        fields["regime_state"] = str(cand.get("regime_state", ""))
        fields["target_weight"] = round(float(cand.get("target_weight", 1.0)), 4)
        fields["regime_spread_pct"] = float(cand.get("regime_spread_pct", 0.0))
        fields["regime_vol_ann"] = float(cand.get("regime_vol_ann", 0.0))
        return fields

    def rank_key(self, cand: dict[str, Any]) -> tuple[Any, ...]:
        return (-float(cand.get("target_weight", 0.0)), str(cand.get("ticker", "")))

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
        if not tk:
            return None
        state, _ = self.current_regime(as_of_day, cfg)
        if state is None:
            return None
        target_map = cfg.target_weights_for_state(state)
        if target_map.get(tk, 0.0) <= 0.0:
            reason_map = {
                STATE_CALM_BULL: f"REGIME_TO_{str(cfg.bull_ticker).upper()}",
                STATE_HIGH_VOL_BULL: f"REGIME_TO_{str(cfg.mid_ticker).upper()}",
                STATE_DEFENSIVE: "REGIME_TO_DEFENSIVE",
            }
            return {"exit": True, "exit_reason": reason_map.get(state, "REGIME_EXIT")}
        return None


class TqqqQqqEmaRelVolStrategy(_RegimeLeverageBase):
    """Scale-free 3x EMA: QQQ EMA50/200 GC + vol20/vol252 <= 1.0 (±0.30, down-vol exit)."""

    name = "tqqq_qqq_ema_relvol"
    description = (
        "Scale-free QQQ EMA50/200 Golden Cross + relative vol (vol20/vol252 <= 1.0 ±0.30, "
        "exit only on negative 20d return): TQQQ (3x) when calm vs trailing year, QQQ (1x) "
        "on downside vol spikes, 50/50 GLD/SHY in death cross."
    )
    _default_bull = "TQQQ"
    _default_mid = "QQQ"
    _default_defensive = (("GLD", 0.5), ("SHY", 0.5))
    _default_ma_type = "ema"
    _default_rel_vol_window = 252
    _default_vol_cap = 1.0
    _default_vol_hyst = 0.30
    _default_require_neg_ret_for_vol_exit = True


class TqqqQqqStayRelVolStrategy(_RegimeLeverageBase):
    """Scale-free 3x SMA (stay-in-equity): TQQQ calm / QQQ downside-vol & death cross."""

    name = "tqqq_qqq_stay_relvol"
    description = (
        "Scale-free QQQ SMA50/200 Golden Cross + relative vol (vol20/vol252 <= 1.0 ±0.30, "
        "exit only on negative 20d return): TQQQ (3x) when calm vs trailing year, QQQ (1x) "
        "on downside vol spikes and death cross (avoids V-bottom & melt-up whipsaws)."
    )
    _default_bull = "TQQQ"
    _default_mid = "QQQ"
    _default_defensive = (("QQQ", 1.0),)
    _default_ma_type = "sma"
    _default_rel_vol_window = 252
    _default_vol_cap = 1.0
    _default_vol_hyst = 0.30
    _default_require_neg_ret_for_vol_exit = True


class UproSpyEmaRelVolStrategy(_RegimeLeverageBase):
    """Scale-free 3x S&P 500 EMA: SPY EMA50/200 GC + vol20/vol252 <= 1.0 (±0.30, down-vol exit)."""

    name = "upro_spy_ema_relvol"
    description = (
        "Standalone SPY sleeve of ultimate_relvol: SPY EMA50/200 Golden Cross + relative vol "
        "(vol20/vol252 <= 1.0 ±0.30, exit only on negative 20d return): UPRO (3x) calm / "
        "SPY (1x) downside vol spikes / SHY in death cross."
    )
    _default_signal_ticker = "SPY"
    _default_bull = "UPRO"
    _default_mid = "SPY"
    _default_defensive = (("SHY", 1.0),)
    _default_ma_type = "ema"
    _default_rel_vol_window = 252
    _default_vol_cap = 1.0
    _default_vol_hyst = 0.30
    _default_require_neg_ret_for_vol_exit = True


class UglGldEmaRelVolStrategy(_RegimeLeverageBase):
    """Scale-free 2x Gold EMA: GLD EMA50/200 GC + vol20/vol252 <= 1.0 (±0.30, down-vol exit)."""

    name = "ugl_gld_ema_relvol"
    description = (
        "Standalone GLD sleeve of ultimate_relvol: GLD EMA50/200 Golden Cross + relative vol "
        "(vol20/vol252 <= 1.0 ±0.30, exit only on negative 20d return): UGL (2x) calm / "
        "GLD (1x) downside vol spikes / SHY in death cross."
    )
    _default_signal_ticker = "GLD"
    _default_bull = "UGL"
    _default_mid = "GLD"
    _default_defensive = (("SHY", 1.0),)
    _default_ma_type = "ema"
    _default_rel_vol_window = 252
    _default_vol_cap = 1.0
    _default_vol_hyst = 0.30
    _default_require_neg_ret_for_vol_exit = True


@dataclass(frozen=True)
class _SplitSleeveSpec:
    """Configuration for one sleeve inside a multi-sleeve split regime strategy."""

    weight: float
    ma_type: str = "sma"
    use_trend_filter: bool = True
    defensive_weights: tuple[tuple[str, float], ...] = (("QQQ", 1.0),)
    require_neg_ret_for_vol_exit: bool = True
    require_pos_ret_for_vol_entry: bool = False
    bull_ticker: str = "TQQQ"
    mid_ticker: str = "QQQ"
    signal_ticker: str | None = None

    def target_weights_for_state(self, state: str) -> dict[str, float]:
        if state == STATE_CALM_BULL:
            return {self.bull_ticker.upper().strip(): self.weight}
        if state == STATE_HIGH_VOL_BULL:
            return {self.mid_ticker.upper().strip(): self.weight}
        out: dict[str, float] = {}
        for tk, w in self.defensive_weights:
            t_up = str(tk).upper().strip()
            if t_up and w > 0.0:
                out[t_up] = out.get(t_up, 0.0) + float(w) * self.weight
        return out


class _SplitRegimeLeverageBase(_RegimeLeverageBase):
    """
    Single-account multi-sleeve regime strategy blending two relative-vol
    sleeves (same-index or cross-index, e.g., `QQQ` + `SPY`).

    Resizes overlapping tickers via `trim_pct` / `add_pct` strictly when a sleeve
    changes regime (`target_weight != pos['target_weight']`) so ordinary market
    drift never triggers taxable rebalancing.
    """

    _sleeves: tuple[_SplitSleeveSpec, ...] = ()
    _rebalance_min_delta: float = 0.02
    _allow_partial_sleeves: bool = False

    def _sleeve_signal_ticker(self, sleeve: _SplitSleeveSpec, cfg: Any = None) -> str:
        raw = sleeve.signal_ticker or (getattr(cfg, "signal_ticker", None) if cfg is not None else None) or self._default_signal_ticker
        return str(raw).upper().strip()

    def _all_signal_tickers(self, cfg: Any = None) -> list[str]:
        seen: list[str] = []
        for sl in self._sleeves:
            sig = self._sleeve_signal_ticker(sl, cfg)
            if sig and sig not in seen:
                seen.append(sig)
        if not seen:
            sig = str((getattr(cfg, "signal_ticker", None) if cfg is not None else None) or self._default_signal_ticker).upper().strip()
            if sig:
                seen.append(sig)
        return seen

    def _split_universe_tickers(self, cfg: Any = None) -> list[str]:
        seen: list[str] = list(self._all_signal_tickers(cfg))
        for sl in self._sleeves:
            for tk in [sl.bull_ticker, sl.mid_ticker, *[t for t, _ in sl.defensive_weights]]:
                t_up = str(tk).upper().strip()
                if t_up and t_up not in seen:
                    seen.append(t_up)
        return seen

    def custom_universe(self, cfg: Any) -> tuple[list[str], dict[str, str]] | None:
        tickers = self._split_universe_tickers(cfg)
        sector_map = {tk: _ETF_SECTORS.get(tk, "ETF") for tk in tickers}
        return tickers, sector_map

    def extra_reference_tickers(self, cfg: Any) -> list[str]:
        return self._all_signal_tickers(cfg)

    def prepare_config(
        self,
        timeframe: str | None = None,
        max_tickers: int | None = None,
    ) -> RegimeLeverageConfig:
        cfg = super().prepare_config(timeframe=timeframe, max_tickers=max_tickers)
        traded_count = max(2, len(self._split_universe_tickers()))
        # Ensure defensive sleeves and universe_tickers() expose every sleeve ticker.
        merged_def: list[tuple[str, float]] = []
        seen_def: set[str] = set()
        for sl in self._sleeves:
            for tk, w in sl.defensive_weights:
                t_up = str(tk).upper().strip()
                if t_up and t_up not in seen_def and w > 0.0:
                    merged_def.append((t_up, float(w) * sl.weight))
                    seen_def.add(t_up)
        return RegimeLeverageConfig(
            timeframe=cfg.timeframe,
            min_dollar_vol=cfg.min_dollar_vol,
            min_price=cfg.min_price,
            use_adjusted_data=cfg.use_adjusted_data,
            history_calendar_days=cfg.history_calendar_days,
            yf_max_workers=cfg.yf_max_workers,
            yf_retries=cfg.yf_retries,
            yf_backoff_seconds=cfg.yf_backoff_seconds,
            yf_batch_size=cfg.yf_batch_size,
            eval_max_workers=cfg.eval_max_workers,
            request_sleep=cfg.request_sleep,
            rs_benchmark=cfg.rs_benchmark,
            max_tickers=cfg.max_tickers,
            signal_ticker=cfg.signal_ticker,
            bull_ticker=self._default_bull,
            mid_ticker=self._default_mid,
            defensive_weights=tuple(merged_def) if merged_def else (("QQQ", 1.0),),
            fast_sma=cfg.fast_sma,
            slow_sma=cfg.slow_sma,
            ma_type=cfg.ma_type,
            vol_window=cfg.vol_window,
            rel_vol_window=cfg.rel_vol_window,
            vol_cap=cfg.vol_cap,
            vol_hyst=cfg.vol_hyst,
            require_neg_ret_for_vol_exit=cfg.require_neg_ret_for_vol_exit,
            require_pos_ret_for_vol_entry=cfg.require_pos_ret_for_vol_entry,
            use_trend_filter=cfg.use_trend_filter,
            catastrophe_stop_pct=0.0,
            max_open_positions=traded_count,
            max_pos_weight=1.0,
        )

    def _sleeve_state(
        self,
        sleeve_idx: int,
        sleeve: _SplitSleeveSpec,
        closes: np.ndarray,
        as_of_d: int,
        cfg: Any,
    ) -> tuple[str | None, dict[str, float]]:
        fast_sma = int(getattr(cfg, "fast_sma", self._default_fast_sma))
        slow_sma = int(getattr(cfg, "slow_sma", self._default_slow_sma))
        vol_window = int(getattr(cfg, "vol_window", self._default_vol_window))
        rel_vol_window = int(getattr(cfg, "rel_vol_window", self._default_rel_vol_window))
        vol_cap = float(getattr(cfg, "vol_cap", self._default_vol_cap))
        vol_hyst = float(getattr(cfg, "vol_hyst", self._default_vol_hyst))
        sig_tk = self._sleeve_signal_ticker(sleeve, cfg)
        cache_key = (
            "split",
            sleeve_idx,
            sig_tk,
            as_of_d,
            len(closes),
            round(float(closes[-1]), 6),
            fast_sma,
            slow_sma,
            sleeve.ma_type,
            vol_window,
            rel_vol_window,
            round(vol_cap, 6),
            round(vol_hyst, 6),
            sleeve.require_neg_ret_for_vol_exit,
            sleeve.require_pos_ret_for_vol_entry,
            sleeve.use_trend_filter,
        )
        hit = self._regime_cache.get(cache_key)
        if hit is not None:
            return hit
        res = _compute_regime_state(
            closes,
            fast_sma=fast_sma,
            slow_sma=slow_sma,
            vol_window=vol_window,
            vol_cap=vol_cap,
            vol_hyst=vol_hyst,
            rel_vol_window=rel_vol_window,
            ma_type=sleeve.ma_type,
            require_neg_ret_for_vol_exit=sleeve.require_neg_ret_for_vol_exit,
            require_pos_ret_for_vol_entry=sleeve.require_pos_ret_for_vol_entry,
            use_trend_filter=sleeve.use_trend_filter,
        )
        if len(self._regime_cache) > 128:
            self._regime_cache.clear()
        self._regime_cache[cache_key] = res
        return res

    def current_regime_and_weights(
        self,
        as_of_day: pd.Timestamp,
        cfg: Any,
    ) -> tuple[str | None, dict[str, float], dict[str, float]]:
        if not self._sleeves:
            return None, {}, {}
        states: list[str] = []
        active_specs: list[tuple[_SplitSleeveSpec, str]] = []
        last_diag: dict[str, float] = {}
        for idx, sleeve in enumerate(self._sleeves):
            sig_tk = self._sleeve_signal_ticker(sleeve, cfg)
            _, closes, as_of_d = self._signal_series_for(sig_tk, as_of_day)
            if closes is None or len(closes) == 0:
                if self._allow_partial_sleeves:
                    states.append("na")
                    continue
                return None, {}, {}
            st, diag = self._sleeve_state(idx, sleeve, closes, as_of_d, cfg)
            if st is None:
                if self._allow_partial_sleeves:
                    states.append("na")
                    continue
                return None, {}, {}
            states.append(st)
            active_specs.append((sleeve, st))
            if diag:
                last_diag = diag
        if not active_specs:
            return None, {}, {}
        active_weight_sum = sum(float(sl.weight) for sl, _ in active_specs)
        scale = (1.0 / active_weight_sum) if (self._allow_partial_sleeves and active_weight_sum > 0.0) else 1.0
        merged_weights: dict[str, float] = {}
        for sleeve, st in active_specs:
            for tk, w in sleeve.target_weights_for_state(st).items():
                if w > 0.0:
                    merged_weights[tk] = merged_weights.get(tk, 0.0) + float(w) * scale
        return "|".join(states), merged_weights, last_diag

    def current_regime(self, as_of_day: pd.Timestamp, cfg: Any) -> tuple[str | None, dict[str, float]]:
        state, _, diag = self.current_regime_and_weights(as_of_day, cfg)
        return state, diag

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
        as_of_ts = pd.Timestamp(day_i64_to_str(int(precomp["dates_d"][bar_idx])))
        state, target_map, diag = self.current_regime_and_weights(as_of_ts, cfg)
        if state is None:
            return None
        target_w = target_map.get(tk, 0.0)
        if target_w <= 0.0:
            return None
        return self._build_candidate(
            ticker=tk,
            as_of_ts=as_of_ts,
            close_now=close_now,
            vol_now=vol_now,
            arrays=arrays,
            bar_idx=bar_idx,
            state=state,
            target_w=target_w,
            diag=diag,
            sector=sector or _ETF_SECTORS.get(tk, "ETF"),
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
        tk = str(df.attrs.get("ticker") or work.attrs.get("ticker", "")).upper().strip()
        if not tk:
            return {"date": None}
        state, target_map, diag = self.current_regime_and_weights(as_of_day, cfg)
        if state is None:
            return {"date": None}
        target_w = target_map.get(tk, 0.0)
        if target_w <= 0.0:
            return {"date": None}
        return self._build_candidate(
            ticker=tk,
            as_of_ts=to_naive_market_ts(as_of_day),
            close_now=close_now,
            vol_now=vol_now,
            arrays=arrays,
            bar_idx=bar_idx,
            state=state,
            target_w=target_w,
            diag=diag,
            sector=sector or _ETF_SECTORS.get(tk, "ETF"),
            sector_rs_pct=sector_rs_pct,
        )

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
        if not tk:
            return None
        state, target_map, _ = self.current_regime_and_weights(as_of_day, cfg)
        if state is None:
            return None
        target_w = float(target_map.get(tk, 0.0))
        if target_w <= 0.0:
            return {"exit": True, "exit_reason": f"SPLIT_EXIT_{tk}"}

        prev_target = float(pos.get("target_weight", target_w))
        if abs(target_w - prev_target) <= 1e-6:
            return None

        update = {
            "target_weight": round(target_w, 4),
            "target_weight_pct": round(target_w * 100.0, 2),
            "regime_state": state,
        }
        eq = float(portfolio_equity or 0.0)
        if eq <= 0.0:
            return {"update_fields": update}
        cur_val = float(pos.get("shares", 0)) * float(pos.get("current_price", 0.0))
        cur_w = cur_val / eq

        if target_w < prev_target:
            trim_delta = cur_w - target_w
            if trim_delta > self._rebalance_min_delta:
                return {
                    "trim_pct": trim_delta,
                    "trim_reason": "SPLIT_TRIM",
                    "update_fields": update,
                }
            return {"update_fields": update}

        add_delta = target_w - cur_w
        if add_delta > self._rebalance_min_delta:
            return {
                "add_pct": add_delta,
                "add_reason": "SPLIT_ADD",
                "add_update_fields": update,
            }
        return {"update_fields": update}


class TqqqQqqSplitHedgedRelVolStrategy(_SplitRegimeLeverageBase):
    """50/50 split: SMA50/200 stay-in-equity (`QQQ`) + EMA50/200 `GLD/SHY` bear hedge."""

    name = "tqqq_qqq_split_hedged_relvol"
    description = (
        "50/50 split combining QQQ SMA50/200 stay-in-equity (tqqq_qqq_stay_relvol) and "
        "EMA50/200 GLD/SHY bear-hedged (tqqq_qqq_ema_relvol) sleeves with vol20/vol252 <= 1.0 "
        "(±0.30, down-vol exit). Resizes only on sleeve regime flips."
    )
    _default_bull = "TQQQ"
    _default_mid = "QQQ"
    _default_defensive = (("QQQ", 0.5), ("GLD", 0.25), ("SHY", 0.25))
    _default_rel_vol_window = 252
    _default_vol_cap = 1.0
    _default_vol_hyst = 0.30
    _default_require_neg_ret_for_vol_exit = True
    _sleeves = (
        _SplitSleeveSpec(
            weight=0.5,
            ma_type="sma",
            use_trend_filter=True,
            defensive_weights=(("QQQ", 1.0),),
            require_neg_ret_for_vol_exit=True,
        ),
        _SplitSleeveSpec(
            weight=0.5,
            ma_type="ema",
            use_trend_filter=True,
            defensive_weights=(("GLD", 0.5), ("SHY", 0.5)),
            require_neg_ret_for_vol_exit=True,
        ),
    )


class TqqqQqqSplitGrowthRelVolStrategy(_SplitRegimeLeverageBase):
    """50/50 split: SMA50/200 stay-in-equity (`QQQ`) + pure relative-vol (no MA filter)."""

    name = "tqqq_qqq_split_growth_relvol"
    description = (
        "50/50 split combining QQQ SMA50/200 stay-in-equity (tqqq_qqq_stay_relvol) and "
        "pure relative-vol no-MA (use_trend_filter=False) sleeves with vol20/vol252 <= 1.0 "
        "(±0.30, down-vol exit). Resizes only on sleeve regime flips."
    )
    _default_bull = "TQQQ"
    _default_mid = "QQQ"
    _default_defensive = (("QQQ", 1.0),)
    _default_rel_vol_window = 252
    _default_vol_cap = 1.0
    _default_vol_hyst = 0.30
    _default_require_neg_ret_for_vol_exit = True
    _sleeves = (
        _SplitSleeveSpec(
            weight=0.5,
            ma_type="sma",
            use_trend_filter=True,
            defensive_weights=(("QQQ", 1.0),),
            require_neg_ret_for_vol_exit=True,
        ),
        _SplitSleeveSpec(
            weight=0.5,
            ma_type="sma",
            use_trend_filter=False,
            defensive_weights=(("QQQ", 1.0),),
            require_neg_ret_for_vol_exit=True,
        ),
    )


class Xasset3xSplitRelVolStrategy(_SplitRegimeLeverageBase):
    """Equal-weight 3-pillar cross-asset split: SPY->UPRO (3x), GLD->UGL (2x), TLT->TMF (3x)."""

    name = "xasset_3x_split_relvol"
    description = (
        "Equal-weight 3-pillar cross-asset leveraged split (zero Nasdaq-100): "
        "US Large-Cap (SPY->UPRO 3x), Gold (GLD->UGL 2x), and Long Treasuries (TLT->TMF 3x), "
        "each governed independently by EMA50/200 Golden Cross + vol20/vol252 <= 1.0 (±0.30, "
        "down-vol exit) with 1x in high-vol bull and SHY in death cross. Zero drift-rebalance tax; "
        "pre-inception active-sleeve scaling activates TLT (~2003) and GLD (~2005) as they launch."
    )
    _default_signal_ticker = "SPY"
    _default_bull = "UPRO"
    _default_mid = "SPY"
    _default_defensive = (("SHY", 1.0),)
    _default_ma_type = "ema"
    _default_rel_vol_window = 252
    _default_vol_cap = 1.0
    _default_vol_hyst = 0.30
    _default_require_neg_ret_for_vol_exit = True
    _allow_partial_sleeves = True
    _sleeves = (
        _SplitSleeveSpec(
            weight=1.0 / 3.0,
            ma_type="ema",
            use_trend_filter=True,
            defensive_weights=(("SHY", 1.0),),
            require_neg_ret_for_vol_exit=True,
            bull_ticker="UPRO",
            mid_ticker="SPY",
            signal_ticker="SPY",
        ),
        _SplitSleeveSpec(
            weight=1.0 / 3.0,
            ma_type="ema",
            use_trend_filter=True,
            defensive_weights=(("SHY", 1.0),),
            require_neg_ret_for_vol_exit=True,
            bull_ticker="UGL",
            mid_ticker="GLD",
            signal_ticker="GLD",
        ),
        _SplitSleeveSpec(
            weight=1.0 / 3.0,
            ma_type="ema",
            use_trend_filter=True,
            defensive_weights=(("SHY", 1.0),),
            require_neg_ret_for_vol_exit=True,
            bull_ticker="TMF",
            mid_ticker="TLT",
            signal_ticker="TLT",
        ),
    )


class UltimateRelVolStrategy(_SplitRegimeLeverageBase):
    """Unified 4-sleeve single-account strategy: 50% QQQ (split-hedged) + 25% SPY + 25% GLD."""

    name = "ultimate_relvol"
    description = (
        "Single unified low-turnover strategy combining 4 equal 25% sleeves across the 3 proven "
        "compounding pillars (zero TLT drag, zero IWM/EEM chop, zero drift-rebalance tax): "
        "25% QQQ SMA50/200 stay-in-equity (TQQQ/QQQ), 25% QQQ EMA50/200 hedged (TQQQ/QQQ/GLD+SHY), "
        "25% SPY EMA50/200 (UPRO/SPY/SHY), and 25% GLD EMA50/200 (UGL/GLD/SHY). All sleeves share "
        "scale-free vol20/vol252 <= 1.0 (±0.30, down-vol exit). Pre-inception active-sleeve scaling "
        "activates GLD (~2005) automatically."
    )
    _default_signal_ticker = "QQQ"
    _default_bull = "TQQQ"
    _default_mid = "QQQ"
    _default_defensive = (("QQQ", 0.25), ("GLD", 0.125), ("SHY", 0.625))
    _default_ma_type = "ema"
    _default_rel_vol_window = 252
    _default_vol_cap = 1.0
    _default_vol_hyst = 0.30
    _default_require_neg_ret_for_vol_exit = True
    _allow_partial_sleeves = True
    _sleeves = (
        _SplitSleeveSpec(
            weight=0.25,
            ma_type="sma",
            use_trend_filter=True,
            defensive_weights=(("QQQ", 1.0),),
            require_neg_ret_for_vol_exit=True,
            bull_ticker="TQQQ",
            mid_ticker="QQQ",
            signal_ticker="QQQ",
        ),
        _SplitSleeveSpec(
            weight=0.25,
            ma_type="ema",
            use_trend_filter=True,
            defensive_weights=(("GLD", 0.5), ("SHY", 0.5)),
            require_neg_ret_for_vol_exit=True,
            bull_ticker="TQQQ",
            mid_ticker="QQQ",
            signal_ticker="QQQ",
        ),
        _SplitSleeveSpec(
            weight=0.25,
            ma_type="ema",
            use_trend_filter=True,
            defensive_weights=(("SHY", 1.0),),
            require_neg_ret_for_vol_exit=True,
            bull_ticker="UPRO",
            mid_ticker="SPY",
            signal_ticker="SPY",
        ),
        _SplitSleeveSpec(
            weight=0.25,
            ma_type="ema",
            use_trend_filter=True,
            defensive_weights=(("SHY", 1.0),),
            require_neg_ret_for_vol_exit=True,
            bull_ticker="UGL",
            mid_ticker="GLD",
            signal_ticker="GLD",
        ),
    )

