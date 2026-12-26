"""
Golden Cross + Realized-Volatility Step-Down Leveraged ETF Strategies
=====================================================================
Three empirically validated, low-turnover daily regime strategies sharing one
causal 3-state signal engine on `QQQ`:

1. `qld_qqq_shy` (`C-SHY`) — Calm bull: `QLD` (2x), High-vol bull: `QQQ` (1x),
   Death-cross bear: `SHY` (100%). Zero gold reliance.
2. `qld_qqq_gld_shy` (`C`) — Calm bull: `QLD` (2x), High-vol bull: `QQQ` (1x),
   Death-cross bear: `50% GLD / 50% SHY`. Balanced 2x flagship.
3. `tqqq_qqq_gld_shy` (`E`) — Calm bull: `TQQQ` (3x), High-vol bull: `QQQ` (1x),
   Death-cross bear: `50% GLD / 50% SHY`. Aggressive 3x variant.
4. `qld_qqq_relvol` (scale-free 2x) — Same `50/200` SMA Golden Cross, replaces
   the hardcoded `28%` vol cutoff with `vol20 / vol252 <= 1.0 (±15%)`. Adapts
   automatically across indexes and macro volatility regimes (`2007-26` `$2,224k`,
   `38.1%` Max DD vs `53.4%` `QQQ`; `1991-2026` `NDX` Sharpe `0.82`).
5. `tqqq_qqq_relvol` (scale-free 3x SMA) — `SMA 50/200` + `vol20/vol252 <= 1.0 (±15%)`
   with `TQQQ` (3x) / `QQQ` (1x) / `50% GLD + 50% SHY`. Strongest prolonged-bear
   defense (`2000-09` dot-com `+40.0%` in `NDX` stress test).
6. `tqqq_qqq_ema_relvol` (scale-free 3x EMA) — `EMA 50/200` + `vol20/vol252 <= 1.0 (±20%)`
   with `TQQQ` (3x) / `QQQ` (1x) / `50% GLD + 50% SHY`. Faster V-bottom capture;
   beats `QLD` across `2010-26`, `2014-26`, `NDX 91-26`, and `SPX 91-26` with
   lower max drawdown. Running `tqqq_qqq_ema_relvol` + `tqqq_qqq_relvol` side by
   side forms a zero-cross-rebalance-tax 50/50 blend.
7. `qld_qqq_5050` (0 timing parameters) — Permanent `50% QLD / 50% QQQ`
   rebalanced once per calendar year (`100%` rolling 10-year win rate vs `QQQ`
   in `2007-26`, higher crash drawdowns).
8. `tqqq_qqq_stay_relvol` (scale-free 3x SMA, stay-in-equity) — Same `SMA 50/200`
   + `vol20/vol252 <= 1.0 (±15%)` signal, holding `QQQ` (1x) in both elevated-vol
   bull and death cross (avoids V-bottom taxable whipsaws; tradeoff: carries 1x
   `QQQ` risk in secular bears like `2000-02` / `2008`).
9. `tqqq_qqq_ema_stay_relvol` (scale-free 3x EMA, stay-in-equity) — Same
   `EMA 50/200` + `vol20/vol252 <= 1.0 (±20%)` signal, holding `QQQ` (1x) in both
   elevated-vol bull and death cross. Pairing with `tqqq_qqq_relvol` /
   `tqqq_qqq_ema_relvol` creates a zero-cross-rebalance-tax `50% QQQ / 25% GLD /
   25% SHY` death-cross hybrid.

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
from time_utils import day_i64_to_str, prepare_ohlcv_df, series_to_day_i64, to_day_i64, to_naive_market_series, to_naive_market_ts

STATE_CALM_BULL = "calm_bull"
STATE_HIGH_VOL_BULL = "high_vol_bull"
STATE_DEFENSIVE = "defensive"

_ETF_SECTORS: dict[str, str] = {
    "QQQ": "ETF - Nasdaq-100",
    "QLD": "ETF - 2x Nasdaq-100",
    "TQQQ": "ETF - 3x Nasdaq-100",
    "GLD": "ETF - Gold",
    "SHY": "ETF - Short Treasury",
    "IEF": "ETF - Treasury",
    "SPY": "ETF - S&P 500",
    "SSO": "ETF - 2x S&P 500",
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
) -> tuple[str | None, dict[str, float]]:
    """
    Walk the causal 3-state Golden Cross (`sma` or `ema`) + volatility-hysteresis
    machine across `closes` and return `(current_state, diagnostics)`.
    When `rel_vol_window > 0`, evaluates the scale-free ratio
    `vol_ann(vol_window) / vol_ann(rel_vol_window)` against `vol_cap ± vol_hyst`
    (with default `vol_cap = 1.0`, `vol_hyst = 0.15` or `0.20`).
    """
    mt = _normalize_ma_type(ma_type)
    n = int(len(closes))
    rw = int(rel_vol_window)
    min_bars = max(int(slow_sma), int(vol_window) + 1, (rw + 1) if rw > 0 else 0)
    if n < min_bars or fast_sma <= 0 or slow_sma <= 0 or vol_window < 2 or (rw > 0 and rw < 2):
        return None, {}

    arr = np.asarray(closes, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        valid_mask = np.isfinite(arr) & (arr > 0.0)
        arr = arr[valid_mask]
        n = int(len(arr))
        if n < min_bars:
            return None, {}

    # Exact cumulative sums matching the validated backtest engine
    cs = np.empty(n + 1, dtype=float)
    cs[0] = 0.0
    np.cumsum(arr, out=cs[1:])

    ema_fast: np.ndarray | None = None
    ema_slow: np.ndarray | None = None
    if mt == "ema":
        kf = 2.0 / (float(fast_sma) + 1.0)
        ks = 2.0 / (float(slow_sma) + 1.0)
        ef_arr = np.empty(n, dtype=float)
        es_arr = np.empty(n, dtype=float)
        ef = float(arr[0])
        es = float(arr[0])
        ef_arr[0] = ef
        es_arr[0] = es
        one_kf = 1.0 - kf
        one_ks = 1.0 - ks
        for j in range(1, n):
            px = float(arr[j])
            ef = kf * px + one_kf * ef
            es = ks * px + one_ks * es
            ef_arr[j] = ef
            es_arr[j] = es
        ema_fast = ef_arr
        ema_slow = es_arr

    lr = np.zeros(n, dtype=float)
    lr[1:] = np.log(arr[1:] / arr[:-1])
    lr_cs = np.empty(n + 1, dtype=float)
    lr_cs[0] = 0.0
    np.cumsum(lr, out=lr_cs[1:])

    lr2_cs = np.empty(n + 1, dtype=float)
    lr2_cs[0] = 0.0
    np.cumsum(lr * lr, out=lr2_cs[1:])

    state: str | None = None
    last_sf = 0.0
    last_ss = 0.0
    last_vol = 0.0
    last_vol_long = 0.0
    last_ratio = 0.0
    inv_f = 1.0 / float(fast_sma)
    inv_s = 1.0 / float(slow_sma)
    w = int(vol_window)
    denom = float(w - 1)
    rw_denom = float(rw - 1) if rw > 1 else 1.0
    hi_th = float(vol_cap) + float(vol_hyst)
    lo_th = max(0.0, float(vol_cap) - float(vol_hyst))
    vc = float(vol_cap)

    for i in range(min_bars - 1, n):
        if mt == "ema" and ema_fast is not None and ema_slow is not None:
            sf = float(ema_fast[i])
            ss = float(ema_slow[i])
        else:
            sf = (cs[i + 1] - cs[i + 1 - fast_sma]) * inv_f
            ss = (cs[i + 1] - cs[i + 1 - slow_sma]) * inv_s
        s1 = lr_cs[i + 1] - lr_cs[i + 1 - w]
        s2 = lr2_cs[i + 1] - lr2_cs[i + 1 - w]
        mu = s1 / float(w)
        var = max(0.0, (s2 - float(w) * mu * mu) / denom)
        vv = math.sqrt(var * 252.0)

        if rw > 0:
            ls1 = lr_cs[i + 1] - lr_cs[i + 1 - rw]
            ls2 = lr2_cs[i + 1] - lr2_cs[i + 1 - rw]
            lmu = ls1 / float(rw)
            lvar = max(0.0, (ls2 - float(rw) * lmu * lmu) / rw_denom)
            vl = math.sqrt(lvar * 252.0)
            metric = (vv / vl) if vl > 1e-8 else 1.0
            last_vol_long = vl
            last_ratio = metric
        else:
            metric = vv

        if sf < ss:
            state = STATE_DEFENSIVE
        elif state == STATE_CALM_BULL:
            state = STATE_HIGH_VOL_BULL if metric > hi_th else STATE_CALM_BULL
        elif state == STATE_HIGH_VOL_BULL:
            state = STATE_CALM_BULL if metric < lo_th else STATE_HIGH_VOL_BULL
        else:
            state = STATE_CALM_BULL if metric <= vc else STATE_HIGH_VOL_BULL

        last_sf = sf
        last_ss = ss
        last_vol = vv

    out_diag: dict[str, float] = {
        "close": float(arr[-1]),
        "sma_fast": float(last_sf),
        "sma_slow": float(last_ss),
        "ma_fast": float(last_sf),
        "ma_slow": float(last_ss),
        "vol_ann": float(last_vol),
        "spread_pct": float((last_sf / last_ss - 1.0) * 100.0) if last_ss > 0 else 0.0,
    }
    if rw > 0:
        out_diag["vol_long_ann"] = float(last_vol_long)
        out_diag["vol_ratio"] = float(last_ratio)
    return state, out_diag


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else float(default)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else int(default)


class _RegimeLeverageBase(BaseStrategy):
    """Shared causal Golden Cross + volatility step-down ETF strategy base."""

    timeframe: str = "daily"
    universe_scope: str = "custom"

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
        fast_sma = max(5, _env_int("RL_FAST_SMA", self._default_fast_sma))
        slow_sma = max(fast_sma + 1, _env_int("RL_SLOW_SMA", self._default_slow_sma))
        ma_type_raw = os.environ.get("RL_MA_TYPE", "").strip()
        ma_type = _normalize_ma_type(ma_type_raw if ma_type_raw else self._default_ma_type)
        vol_window = max(5, _env_int("RL_VOL_WINDOW", self._default_vol_window))
        rel_vol_raw = _env_int("RL_REL_VOL_WINDOW", self._default_rel_vol_window)
        rel_vol_window = max(vol_window + 1, rel_vol_raw) if rel_vol_raw > 0 else 0
        vol_cap = max(0.05, _env_float("RL_VOL_CAP", self._default_vol_cap))
        vol_hyst = max(0.0, _env_float("RL_VOL_HYST", self._default_vol_hyst))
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
            signal_ticker="QQQ",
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

    def _signal_closes_at(self, as_of_day: pd.Timestamp, cfg: Any) -> tuple[np.ndarray | None, int]:
        sig_tk = str(getattr(cfg, "signal_ticker", "QQQ")).upper().strip()
        as_of_d = to_day_i64(to_naive_market_ts(as_of_day))
        dates_d: np.ndarray | None = None
        closes: np.ndarray | None = None
        if sig_tk == "QQQ" and self._qqq_dates_d is not None and self._qqq_closes is not None:
            dates_d, closes = self._qqq_dates_d, self._qqq_closes
        elif sig_tk in self._ref_series:
            dates_d, closes = self._ref_series[sig_tk]
        if dates_d is None or closes is None or len(dates_d) == 0:
            return None, as_of_d
        end = int(np.searchsorted(dates_d, as_of_d, side="right"))
        if end <= 0:
            return None, as_of_d
        return closes[:end], as_of_d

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


class QldQqqShyStrategy(_RegimeLeverageBase):
    """C-SHY: QLD (2x) calm bull / QQQ (1x) high-vol bull / SHY (100%) death cross."""

    name = "qld_qqq_shy"
    description = (
        "QQQ 50/200 Golden Cross + vol20<28% step-down: QLD (2x) in calm bull, "
        "QQQ (1x) in high-vol bull, SHY (100%) in death cross."
    )
    _default_bull = "QLD"
    _default_mid = "QQQ"
    _default_defensive = (("SHY", 1.0),)
    _default_vol_cap = 0.28
    _default_vol_hyst = 0.04


class QldQqqGldShyStrategy(_RegimeLeverageBase):
    """C: QLD (2x) calm bull / QQQ (1x) high-vol bull / 50% GLD + 50% SHY death cross."""

    name = "qld_qqq_gld_shy"
    description = (
        "QQQ 50/200 Golden Cross + vol20<28% step-down: QLD (2x) in calm bull, "
        "QQQ (1x) in high-vol bull, 50/50 GLD/SHY in death cross."
    )
    _default_bull = "QLD"
    _default_mid = "QQQ"
    _default_defensive = (("GLD", 0.5), ("SHY", 0.5))
    _default_vol_cap = 0.28
    _default_vol_hyst = 0.04


class TqqqQqqGldShyStrategy(_RegimeLeverageBase):
    """E: TQQQ (3x) calm bull / QQQ (1x) high-vol bull / 50% GLD + 50% SHY death cross."""

    name = "tqqq_qqq_gld_shy"
    description = (
        "QQQ 50/200 Golden Cross + vol20<28% step-down: TQQQ (3x) in calm bull, "
        "QQQ (1x) in high-vol bull, 50/50 GLD/SHY in death cross."
    )
    _default_bull = "TQQQ"
    _default_mid = "QQQ"
    _default_defensive = (("GLD", 0.5), ("SHY", 0.5))
    _default_vol_cap = 0.28
    _default_vol_hyst = 0.04


class QldQqqRelVolStrategy(_RegimeLeverageBase):
    """Scale-free: QQQ 50/200 GC + vol20/vol252 <= 1.0 (±15%) — zero hardcoded vol %."""

    name = "qld_qqq_relvol"
    description = (
        "Scale-free QQQ 50/200 Golden Cross + relative vol (vol20/vol252 <= 1.0 ±15%): "
        "QLD (2x) when calm vs trailing year, QQQ (1x) when elevated, 50/50 GLD/SHY in death cross."
    )
    _default_bull = "QLD"
    _default_mid = "QQQ"
    _default_defensive = (("GLD", 0.5), ("SHY", 0.5))
    _default_rel_vol_window = 252
    _default_vol_cap = 1.0
    _default_vol_hyst = 0.15


class TqqqQqqRelVolStrategy(_RegimeLeverageBase):
    """Scale-free 3x SMA: QQQ SMA50/200 GC + vol20/vol252 <= 1.0 (±15%)."""

    name = "tqqq_qqq_relvol"
    description = (
        "Scale-free QQQ SMA50/200 Golden Cross + relative vol (vol20/vol252 <= 1.0 ±15%): "
        "TQQQ (3x) when calm vs trailing year, QQQ (1x) when elevated, 50/50 GLD/SHY in death cross."
    )
    _default_bull = "TQQQ"
    _default_mid = "QQQ"
    _default_defensive = (("GLD", 0.5), ("SHY", 0.5))
    _default_ma_type = "sma"
    _default_rel_vol_window = 252
    _default_vol_cap = 1.0
    _default_vol_hyst = 0.15


class TqqqQqqEmaRelVolStrategy(_RegimeLeverageBase):
    """Scale-free 3x EMA: QQQ EMA50/200 GC + vol20/vol252 <= 1.0 (±20%)."""

    name = "tqqq_qqq_ema_relvol"
    description = (
        "Scale-free QQQ EMA50/200 Golden Cross + relative vol (vol20/vol252 <= 1.0 ±20%): "
        "TQQQ (3x) when calm vs trailing year, QQQ (1x) when elevated, 50/50 GLD/SHY in death cross."
    )
    _default_bull = "TQQQ"
    _default_mid = "QQQ"
    _default_defensive = (("GLD", 0.5), ("SHY", 0.5))
    _default_ma_type = "ema"
    _default_rel_vol_window = 252
    _default_vol_cap = 1.0
    _default_vol_hyst = 0.20


class TqqqQqqStayRelVolStrategy(_RegimeLeverageBase):
    """Scale-free 3x SMA (stay-in-equity): TQQQ calm / QQQ elevated & death cross."""

    name = "tqqq_qqq_stay_relvol"
    description = (
        "Scale-free QQQ SMA50/200 Golden Cross + relative vol (vol20/vol252 <= 1.0 ±15%): "
        "TQQQ (3x) when calm vs trailing year, QQQ (1x) in high-vol bull and death cross "
        "(no GLD/SHY rotation; avoids V-bottom whipsaws & extra taxable round-trips)."
    )
    _default_bull = "TQQQ"
    _default_mid = "QQQ"
    _default_defensive = (("QQQ", 1.0),)
    _default_ma_type = "sma"
    _default_rel_vol_window = 252
    _default_vol_cap = 1.0
    _default_vol_hyst = 0.15


class TqqqQqqEmaStayRelVolStrategy(_RegimeLeverageBase):
    """Scale-free 3x EMA (stay-in-equity): TQQQ calm / QQQ elevated & death cross."""

    name = "tqqq_qqq_ema_stay_relvol"
    description = (
        "Scale-free QQQ EMA50/200 Golden Cross + relative vol (vol20/vol252 <= 1.0 ±20%): "
        "TQQQ (3x) when calm vs trailing year, QQQ (1x) in high-vol bull and death cross "
        "(no GLD/SHY rotation; avoids V-bottom whipsaws & extra taxable round-trips)."
    )
    _default_bull = "TQQQ"
    _default_mid = "QQQ"
    _default_defensive = (("QQQ", 1.0),)
    _default_ma_type = "ema"
    _default_rel_vol_window = 252
    _default_vol_cap = 1.0
    _default_vol_hyst = 0.20


class QldQqq5050Strategy(BaseStrategy):
    """Zero-timing-parameter permanent 50% QLD / 50% QQQ, rebalanced annually."""

    name = "qld_qqq_5050"
    description = (
        "Zero timing parameters: permanent 50% QLD (2x) / 50% QQQ (1x) "
        "rebalanced once per calendar year (~1.5x Nasdaq-100 exposure)."
    )
    timeframe: str = "daily"
    universe_scope: str = "custom"
    _target_weights: dict[str, float] = {"QLD": 0.5, "QQQ": 0.5}
    _rebal_drift_tol: float = 0.02

    def prepare_config(
        self,
        timeframe: str | None = None,
        max_tickers: int | None = None,
    ) -> RegimeLeverageConfig:
        self.enforce_timeframe(timeframe)
        base = BaseStrategyConfig.from_env(timeframe=self.timeframe)
        return RegimeLeverageConfig(
            timeframe=self.timeframe,
            min_dollar_vol=0.0,
            min_price=1.0,
            use_adjusted_data=base.use_adjusted_data,
            history_calendar_days=max(1000, base.history_calendar_days),
            yf_max_workers=base.yf_max_workers,
            yf_retries=base.yf_retries,
            yf_backoff_seconds=base.yf_backoff_seconds,
            yf_batch_size=base.yf_batch_size,
            eval_max_workers=base.eval_max_workers,
            request_sleep=base.request_sleep,
            rs_benchmark="SPY",
            max_tickers=max_tickers if max_tickers is not None else base.max_tickers,
            signal_ticker="QQQ",
            bull_ticker="QLD",
            mid_ticker="QQQ",
            defensive_weights=(("QLD", 0.5), ("QQQ", 0.5)),
            catastrophe_stop_pct=0.0,
            max_open_positions=2,
            max_pos_weight=1.0,
        )

    def min_history_bars(self, cfg: Any) -> int:
        return 2

    def min_price(self, cfg: Any) -> float:
        return 1.0

    def min_dollar_vol(self, cfg: Any) -> float:
        return 0.0

    def max_positions(self, cfg: Any) -> int:
        return 2

    def max_position_weight(self, cfg: Any) -> float:
        return 1.0

    def max_positions_per_sector(self, cfg: Any) -> int | None:
        return None

    def max_entries_per_session(self, cfg: Any) -> int | None:
        return None

    def custom_universe(self, cfg: Any) -> tuple[list[str], dict[str, str]]:
        return ["QLD", "QQQ"], {"QLD": _ETF_SECTORS["QLD"], "QQQ": _ETF_SECTORS["QQQ"]}

    def entry_notional_pct(self, cand: dict[str, Any], cfg: Any) -> float:
        return float(cand.get("target_weight", 0.5) or 0.5)

    def initial_stop_price(self, cand: dict[str, Any]) -> float:
        return 0.0

    def rank_key(self, cand: dict[str, Any]) -> tuple[Any, ...]:
        return (str(cand.get("ticker", "")),)

    def init_position_fields(self, cand: dict[str, Any], session_str: str) -> dict[str, Any]:
        fields = super().init_position_fields(cand, session_str)
        fields["target_weight"] = round(float(cand.get("target_weight", 0.5)), 4)
        fields["last_rebal_year"] = session_str[:4]
        return fields

    def _build_cand(self, tk: str, as_of_ts: pd.Timestamp, close_now: float, vol_now: float, dv20: float, sector: str, sector_rs_pct: float | None) -> dict[str, Any]:
        return {
            "date": as_of_ts.strftime("%Y-%m-%d"),
            "ticker": tk,
            "close": round(close_now, 4),
            "volume": vol_now,
            "dollar_volume": dv20,
            "initial_stop": 0.0,
            "consol_low": 0.0,
            "consol_high": round(close_now, 2),
            "signal_high": round(close_now, 2),
            "target_weight": float(self._target_weights[tk]),
            "conviction": 50.0,
            "potential": 0.0,
            "headroom_r": 0.0,
            "sector": sector or _ETF_SECTORS.get(tk, "ETF"),
            "sector_rs_pct": sector_rs_pct,
            "is_recovery_base": False,
            "cleanliness_score": 100.0,
        }

    def precompute_history(self, df: pd.DataFrame, as_of_day: pd.Timestamp, cfg: Any) -> dict[str, Any] | None:
        if df is None or df.empty:
            return None
        tk_attr = str(df.attrs.get("ticker", "")).upper().strip()
        work = prepare_ohlcv_df(df, as_of_day)
        if len(work) < self.min_history_bars(cfg):
            return None
        out: dict[str, Any] = {
            "work": work,
            "arrays": work.attrs["_ohlc_arrays"],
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
        tk = str(precomp.get("ticker") or precomp["work"].attrs.get("ticker", "")).upper().strip()
        if tk not in self._target_weights:
            return None
        arrays = precomp["arrays"]
        vol_now = float(arrays["volume"][bar_idx])
        close_now = float(arrays["close"][bar_idx])
        if vol_now <= 0.0 or not math.isfinite(close_now) or close_now <= 0.0:
            return None
        a = max(0, bar_idx - 19)
        dv20 = float(np.mean(arrays["close"][a:bar_idx + 1] * arrays["volume"][a:bar_idx + 1]))
        as_of_ts = pd.Timestamp(day_i64_to_str(int(precomp["dates_d"][bar_idx])))
        return self._build_cand(tk, as_of_ts, close_now, vol_now, dv20, sector, sector_rs_pct)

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
        tk = str(df.attrs.get("ticker", "")).upper().strip()
        if tk not in self._target_weights:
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
        vol_now = float(arrays["volume"][bar_idx])
        close_now = float(arrays["close"][bar_idx])
        if vol_now <= 0.0 or not math.isfinite(close_now) or close_now <= 0.0:
            return {"date": None}
        a = max(0, bar_idx - 19)
        dv20 = float(np.mean(arrays["close"][a:bar_idx + 1] * arrays["volume"][a:bar_idx + 1]))
        return self._build_cand(tk, to_naive_market_ts(as_of_day), close_now, vol_now, dv20, sector, sector_rs_pct)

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
        if tk not in self._target_weights:
            return None
        cur_year = to_naive_market_ts(as_of_day).strftime("%Y")
        last_yr = str(pos.get("last_rebal_year") or str(pos.get("entry_date", ""))[:4])
        if cur_year <= last_yr:
            return None
        eq = float(portfolio_equity or 0.0)
        cur_val = float(pos.get("shares", 0)) * float(pos.get("current_price", 0.0))
        if eq <= 0.0 or cur_val <= 0.0:
            return {"update_fields": {"last_rebal_year": cur_year}}
        target_w = self._target_weights[tk]
        drift = (cur_val / eq) - target_w
        if drift > self._rebal_drift_tol:
            return {
                "trim_pct": round(drift, 6),
                "trim_reason": "ANNUAL_REBALANCE",
                "update_fields": {"last_rebal_year": cur_year},
            }
        if drift < -self._rebal_drift_tol:
            dv20 = 0.0
            if precomputed is not None and "arrays" in precomputed:
                arr = precomputed["arrays"]
                c_a = arr["close"][-20:]
                v_a = arr["volume"][-20:]
                if len(c_a) > 0:
                    dv20 = float(np.mean(c_a * v_a))
            elif bars_df is not None and not bars_df.empty and "Close" in bars_df.columns and "Volume" in bars_df.columns:
                c_a = bars_df["Close"].to_numpy(dtype=float)[-20:]
                v_a = bars_df["Volume"].to_numpy(dtype=float)[-20:]
                if len(c_a) > 0:
                    dv20 = float(np.mean(c_a * v_a))
            return {
                "add_pct": round(-drift, 6),
                "add_reason": "ANNUAL_REBALANCE",
                "avg_dollar_volume": dv20,
                "update_fields": {"last_rebal_year": cur_year},
            }
        return {"update_fields": {"last_rebal_year": cur_year}}
