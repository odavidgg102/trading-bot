"""
Multi-Asset & Cross-Sector Monthly Trend Strategies
===================================================
Three genuinely non-Nasdaq-only, low-turnover monthly rotation strategies built
to diversify across asset classes, geographies, economic sectors, and signal
mechanics (zero dependence on `QQQ`/`TQQQ` beta):

1. `macro_aaa_invvol` (Adaptive Asset Allocation, 8 macro asset classes) —
   Ranks `SPY`, `EFA`, `EEM`, `TLT`, `IEF`, `GLD`, `DBC`, `VNQ` by trailing
   126-day risk-adjusted return (`ret_126 / vol_60`), keeps the top 3 that pass
   an absolute uptrend gate (`close > SMA200`), and weights passing slots
   inversely to 60-day realized volatility (empty slots rotate to `SHY`).
2. `global_allweather_trend` (3-sleeve structural trend: Equity / Real / Rates) —
   Allocates `1/3` to the strongest global equity (`SPY`, `EFA`, `EEM`, `IWM`),
   `1/3` to the strongest real asset (`GLD`, `DBC`, `VNQ`), and `1/3` to the
   strongest Treasury (`TLT`, `IEF`), each gated independently by
   `close > SMA200` with failing sleeves rotating to `SHY`.
3. `sector_rot_mom_ema` (9-sector US rotation, real ETFs since Dec 1998) —
   Ranks the 9 original SPDR sectors (`XLK`, `XLE`, `XLF`, `XLV`, `XLI`, `XLP`,
   `XLU`, `XLY`, `XLB`) by trailing 126-day risk-adjusted return, holds the
   top 2 passing `EMA50 >= EMA200` (`50%` each), and parks failing slots in
   `50% GLD + 50% SHY` (gracefully normalizing to whichever defensive ETF is
   already live prior to late 2004).

All signals are evaluated strictly at the **prior month's finalized close**
(`dates_d < YYYY-MM-01`), so target weights remain constant throughout each
calendar month (zero lookahead, zero mid-month churn, Israeli-tax friendly).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from strategies.base import BaseStrategy, BaseStrategyConfig
from time_utils import day_i64_to_str, prepare_ohlcv_df, series_to_day_i64, to_day_i64, to_naive_market_series, to_naive_market_ts

_MULTI_ASSET_SECTORS: dict[str, str] = {
    "SPY": "ETF - US Equity",
    "IWM": "ETF - US Small Cap",
    "EFA": "ETF - Int'l Developed",
    "EEM": "ETF - Emerging Markets",
    "TLT": "ETF - Long Treasury",
    "IEF": "ETF - Interm Treasury",
    "SHY": "ETF - Short Treasury",
    "GLD": "ETF - Gold",
    "DBC": "ETF - Commodities",
    "VNQ": "ETF - US REITs",
    "XLK": "Sector - Technology",
    "XLE": "Sector - Energy",
    "XLF": "Sector - Financials",
    "XLV": "Sector - Healthcare",
    "XLI": "Sector - Industrials",
    "XLP": "Sector - Staples",
    "XLU": "Sector - Utilities",
    "XLY": "Sector - Discretionary",
    "XLB": "Sector - Materials",
}


@dataclass(frozen=True)
class MultiAssetConfig(BaseStrategyConfig):
    """Configuration for monthly multi-asset and cross-sector rotation strategies."""

    timeframe: str = "daily"
    min_dollar_vol: float = 0.0
    min_price: float = 1.0
    risk_tickers: tuple[str, ...] = ()
    defensive_weights: tuple[tuple[str, float], ...] = (("SHY", 1.0),)
    mom_lookback: int = 126
    vol_lookback: int = 60
    trend_mode: str = "sma200"  # "sma200" or "ema50_200"
    fast_ma: int = 50
    slow_ma: int = 200
    top_k: int = 3
    max_open_positions: int = 4
    max_pos_weight: float = 1.0
    rebalance_min_delta: float = 0.04

    @property
    def min_strategy_bars(self) -> int:
        return 2

    def universe_tickers(self) -> list[str]:
        seen: list[str] = []
        for tk in [*self.risk_tickers, *[t for t, _ in self.defensive_weights]]:
            t_up = str(tk).upper().strip()
            if t_up and t_up not in seen:
                seen.append(t_up)
        return seen


def _compute_asset_metrics(
    closes: np.ndarray,
    mom_lookback: int = 126,
    vol_lookback: int = 60,
    trend_mode: str = "sma200",
    fast_ma: int = 50,
    slow_ma: int = 200,
) -> dict[str, float] | None:
    """
    Compute strictly causal month-end trend, momentum, and realized volatility
    metrics for a single asset. Returns `None` if insufficient history.
    """
    arr = np.asarray(closes, dtype=float)
    valid = np.isfinite(arr) & (arr > 0.0)
    if not np.all(valid):
        arr = arr[valid]
    min_bars = max(int(slow_ma), int(mom_lookback) + 1, int(vol_lookback) + 1)
    if len(arr) < min_bars:
        return None

    last_px = float(arr[-1])
    prev_px = float(arr[-1 - int(mom_lookback)])
    if prev_px <= 0.0:
        return None
    mom_ret = last_px / prev_px - 1.0

    log_rets = np.diff(np.log(arr[-(int(vol_lookback) + 1):]))
    if len(log_rets) < 2:
        return None
    vol_ann = float(np.std(log_rets, ddof=1) * math.sqrt(252.0))
    if not math.isfinite(vol_ann) or vol_ann <= 1e-6:
        vol_ann = 1e-4

    if trend_mode == "ema50_200":
        close_s = pd.Series(arr, dtype=float)
        ma_f = float(close_s.ewm(span=int(fast_ma), adjust=False).mean().iloc[-1])
        ma_s = float(close_s.ewm(span=int(slow_ma), adjust=False).mean().iloc[-1])
        trend_ok = ma_f >= ma_s
        spread_pct = (ma_f / ma_s - 1.0) * 100.0 if ma_s > 0 else 0.0
    else:
        ma_s = float(np.mean(arr[-int(slow_ma):]))
        trend_ok = last_px > ma_s
        spread_pct = (last_px / ma_s - 1.0) * 100.0 if ma_s > 0 else 0.0

    score = mom_ret / vol_ann
    return {
        "close": last_px,
        "mom_ret": mom_ret,
        "vol_ann": vol_ann,
        "score": score,
        "trend_ok": 1.0 if trend_ok else 0.0,
        "spread_pct": spread_pct,
    }


def _allocate_defensive(
    weights: dict[str, float],
    budget: float,
    preferred: tuple[tuple[str, float], ...],
    available: set[str],
) -> None:
    """
    Distribute defensive `budget` across launched defensive ETFs in `preferred`,
    normalizing cleanly if some defensive ETFs (e.g., `GLD` pre-2004) are not yet
    trading. Leaves `budget` in cash if none are trading yet.
    """
    if budget <= 1e-9:
        return
    live = [(str(tk).upper().strip(), float(w)) for tk, w in preferred if float(w) > 0.0 and str(tk).upper().strip() in available]
    if not live:
        return
    total_w = sum(w for _, w in live)
    if total_w <= 1e-9:
        return
    for tk, w in live:
        weights[tk] = weights.get(tk, 0.0) + budget * (w / total_w)


def _inverse_vol_weights(
    selected: list[tuple[str, dict[str, float]]],
    budget: float,
) -> dict[str, float]:
    """Allocate `budget` inversely proportional to `vol_ann` across `selected` assets."""
    if not selected or budget <= 1e-9:
        return {}
    invs = [(tk, 1.0 / max(0.03, float(m["vol_ann"]))) for tk, m in selected]
    total_inv = sum(v for _, v in invs)
    if total_inv <= 1e-12:
        eq = budget / len(selected)
        return {tk: eq for tk, _ in selected}
    return {tk: budget * (v / total_inv) for tk, v in invs}


class _MultiAssetMonthlyBase(BaseStrategy):
    """
    Shared causal month-end snapshot base for multi-asset & cross-sector ETF
    strategies. Target weights are frozen for each calendar month using closes
    strictly prior to `YYYY-MM-01`, eliminating lookahead and mid-month churn.
    """

    timeframe: str = "daily"
    universe_scope: str = "custom"

    _risk_tickers: tuple[str, ...] = ()
    _defensive_weights: tuple[tuple[str, float], ...] = (("SHY", 1.0),)
    _mom_lookback: int = 126
    _vol_lookback: int = 60
    _trend_mode: str = "sma200"
    _fast_ma: int = 50
    _slow_ma: int = 200
    _top_k: int = 3
    _rebalance_min_delta: float = 0.04
    _max_staleness_days: int = 15

    def __init__(self) -> None:
        self._ref_series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._month_cache: dict[tuple[Any, ...], tuple[str | None, dict[str, float], dict[str, dict[str, float]]]] = {}

    def _all_tickers(self) -> list[str]:
        seen: list[str] = []
        for tk in [*self._risk_tickers, *[t for t, _ in self._defensive_weights]]:
            t_up = str(tk).upper().strip()
            if t_up and t_up not in seen:
                seen.append(t_up)
        return seen

    def prepare_config(
        self,
        timeframe: str | None = None,
        max_tickers: int | None = None,
    ) -> MultiAssetConfig:
        self.enforce_timeframe(timeframe)
        base = BaseStrategyConfig.from_env(timeframe=self.timeframe)
        all_tks = self._all_tickers()
        max_pos = max(2, min(len(all_tks), int(self._top_k) + len(self._defensive_weights)))
        return MultiAssetConfig(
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
            risk_tickers=self._risk_tickers,
            defensive_weights=self._defensive_weights,
            mom_lookback=self._mom_lookback,
            vol_lookback=self._vol_lookback,
            trend_mode=self._trend_mode,
            fast_ma=self._fast_ma,
            slow_ma=self._slow_ma,
            top_k=self._top_k,
            max_open_positions=max_pos,
            max_pos_weight=1.0,
            rebalance_min_delta=self._rebalance_min_delta,
        )

    def min_history_bars(self, cfg: Any) -> int:
        return int(getattr(cfg, "min_strategy_bars", 2))

    def min_price(self, cfg: Any) -> float:
        return float(getattr(cfg, "min_price", 1.0))

    def min_dollar_vol(self, cfg: Any) -> float:
        return float(getattr(cfg, "min_dollar_vol", 0.0))

    def max_positions(self, cfg: Any) -> int:
        return int(getattr(cfg, "max_open_positions", max(2, len(self._all_tickers()))))

    def max_position_weight(self, cfg: Any) -> float:
        return float(getattr(cfg, "max_pos_weight", 1.0))

    def max_positions_per_sector(self, cfg: Any) -> int | None:
        return None

    def max_entries_per_session(self, cfg: Any) -> int | None:
        return None

    def custom_universe(self, cfg: Any) -> tuple[list[str], dict[str, str]] | None:
        tickers = cfg.universe_tickers() if hasattr(cfg, "universe_tickers") else self._all_tickers()
        sector_map = {tk: _MULTI_ASSET_SECTORS.get(tk, "ETF") for tk in tickers}
        return tickers, sector_map

    def extra_reference_tickers(self, cfg: Any) -> list[str]:
        return cfg.universe_tickers() if hasattr(cfg, "universe_tickers") else self._all_tickers()

    def set_reference_data(self, ref_bars: dict[str, pd.DataFrame], cfg: Any = None) -> None:
        self._ref_series.clear()
        self._month_cache.clear()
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

    def _month_end_snapshot(self, as_of_day: pd.Timestamp) -> tuple[int, dict[str, np.ndarray], set[str]]:
        ts = to_naive_market_ts(as_of_day)
        month_start_d = to_day_i64(pd.Timestamp(ts.year, ts.month, 1))
        month_key = ts.year * 100 + ts.month
        closes_map: dict[str, np.ndarray] = {}
        available: set[str] = set()
        for tk, (dates_d, closes) in self._ref_series.items():
            end = int(np.searchsorted(dates_d, month_start_d, side="left"))
            if end <= 0:
                continue
            if int(month_start_d - int(dates_d[end - 1])) > self._max_staleness_days:
                continue
            closes_map[tk] = closes[:end]
            available.add(tk)
        return month_key, closes_map, available

    def _compute_monthly_weights(
        self,
        closes_map: dict[str, np.ndarray],
        available: set[str],
        cfg: Any,
    ) -> tuple[str | None, dict[str, float], dict[str, dict[str, float]]]:
        raise NotImplementedError

    def current_targets(
        self,
        as_of_day: pd.Timestamp,
        cfg: Any,
    ) -> tuple[str | None, dict[str, float], dict[str, dict[str, float]]]:
        month_key, closes_map, available = self._month_end_snapshot(as_of_day)
        cache_key = (
            self.name,
            month_key,
            tuple(sorted((tk, len(c)) for tk, c in closes_map.items())),
        )
        hit = self._month_cache.get(cache_key)
        if hit is not None:
            return hit
        res = self._compute_monthly_weights(closes_map, available, cfg)
        if len(self._month_cache) > 64:
            self._month_cache.clear()
        self._month_cache[cache_key] = res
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
        metrics: dict[str, float],
        sector: str,
        sector_rs_pct: float | None,
    ) -> dict[str, Any]:
        a = max(0, bar_idx - 19)
        c20 = arrays["close"][a:bar_idx + 1]
        v20 = arrays["volume"][a:bar_idx + 1]
        dv20 = float(np.mean(c20 * v20)) if len(c20) > 0 else close_now * vol_now
        spread = float(metrics.get("spread_pct", 0.0))
        vol_ann = float(metrics.get("vol_ann", 0.0))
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
            "conviction": round(max(0.0, target_w * 100.0), 1),
            "potential": round(float(metrics.get("mom_ret", 0.0)) * 100.0, 1),
            "headroom_r": 0.0,
            "sector": sector,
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
        as_of_ts = pd.Timestamp(day_i64_to_str(int(precomp["dates_d"][bar_idx])))
        state, target_map, metrics_map = self.current_targets(as_of_ts, cfg)
        if state is None:
            return None
        target_w = float(target_map.get(tk, 0.0))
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
            metrics=metrics_map.get(tk, {}),
            sector=sector or _MULTI_ASSET_SECTORS.get(tk, "ETF"),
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
        state, target_map, metrics_map = self.current_targets(as_of_day, cfg)
        if state is None:
            return {"date": None}
        target_w = float(target_map.get(tk, 0.0))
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
            metrics=metrics_map.get(tk, {}),
            sector=sector or _MULTI_ASSET_SECTORS.get(tk, "ETF"),
            sector_rs_pct=sector_rs_pct,
        )

    def entry_notional_pct(self, cand: dict[str, Any], cfg: Any) -> float | None:
        tw = cand.get("target_weight")
        if tw is not None and float(tw) > 0.0:
            return float(tw)
        return None

    def initial_stop_price(self, cand: dict[str, Any]) -> float:
        return 0.0

    def init_position_fields(self, cand: dict[str, Any], session_str: str) -> dict[str, Any]:
        fields = super().init_position_fields(cand, session_str)
        fields["regime_state"] = str(cand.get("regime_state", ""))
        fields["target_weight"] = round(float(cand.get("target_weight", 0.0)), 4)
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
        state, target_map, _ = self.current_targets(as_of_day, cfg)
        if state is None:
            return None
        target_w = round(float(target_map.get(tk, 0.0)), 4)
        if target_w <= 0.0:
            return {"exit": True, "exit_reason": f"MONTHLY_ROTATE_OUT_{tk}"}

        prev_target = round(float(pos.get("target_weight", target_w)), 4)
        if abs(target_w - prev_target) <= 1e-6:
            return None

        update = {
            "target_weight": target_w,
            "target_weight_pct": round(target_w * 100.0, 2),
            "regime_state": state,
        }
        eq = float(portfolio_equity or 0.0)
        if eq <= 0.0:
            return {"update_fields": update}
        cur_val = float(pos.get("shares", 0)) * float(pos.get("current_price", 0.0))
        cur_w = cur_val / eq
        min_delta = float(getattr(cfg, "rebalance_min_delta", self._rebalance_min_delta))

        if target_w < prev_target:
            trim_delta = cur_w - target_w
            if trim_delta > min_delta:
                return {
                    "trim_pct": trim_delta,
                    "trim_reason": "MONTHLY_REBAL_TRIM",
                    "update_fields": update,
                }
            return {"update_fields": update}

        add_delta = target_w - cur_w
        if add_delta > min_delta:
            return {
                "add_pct": add_delta,
                "add_reason": "MONTHLY_REBAL_ADD",
                "add_update_fields": update,
            }
        return {"update_fields": update}


class MacroAaaInvVolStrategy(_MultiAssetMonthlyBase):
    """8-asset Adaptive Asset Allocation: top-3 trend-filtered, inverse-vol weighted."""

    name = "macro_aaa_invvol"
    description = (
        "Monthly Adaptive Asset Allocation across 8 uncorrelated asset classes "
        "(SPY, EFA, EEM, TLT, IEF, GLD, DBC, VNQ): selects top 3 by 126d risk-adjusted "
        "return passing close > SMA200, weights inversely to 60d volatility, and parks "
        "failing slots in SHY."
    )
    _risk_tickers = ("SPY", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC", "VNQ")
    _defensive_weights = (("SHY", 1.0),)
    _mom_lookback = 126
    _vol_lookback = 60
    _trend_mode = "sma200"
    _top_k = 3
    _rebalance_min_delta = 0.04

    def _compute_monthly_weights(
        self,
        closes_map: dict[str, np.ndarray],
        available: set[str],
        cfg: Any,
    ) -> tuple[str | None, dict[str, float], dict[str, dict[str, float]]]:
        metrics_map: dict[str, dict[str, float]] = {}
        for tk in self._risk_tickers:
            c = closes_map.get(tk)
            if c is None:
                continue
            m = _compute_asset_metrics(
                c,
                mom_lookback=int(getattr(cfg, "mom_lookback", self._mom_lookback)),
                vol_lookback=int(getattr(cfg, "vol_lookback", self._vol_lookback)),
                trend_mode=self._trend_mode,
                fast_ma=int(getattr(cfg, "fast_ma", self._fast_ma)),
                slow_ma=int(getattr(cfg, "slow_ma", self._slow_ma)),
            )
            if m is not None:
                metrics_map[tk] = m
        if not metrics_map:
            return None, {}, {}

        top_k = int(getattr(cfg, "top_k", self._top_k))
        ranked = sorted(metrics_map.items(), key=lambda kv: (-float(kv[1]["score"]), kv[0]))[:top_k]
        passing = [(tk, m) for tk, m in ranked if float(m["trend_ok"]) > 0.5]
        active_budget = float(len(passing)) / float(top_k)
        weights = _inverse_vol_weights(passing, active_budget)
        _allocate_defensive(weights, 1.0 - active_budget, self._defensive_weights, available)
        state = "AAA:" + (",".join(tk for tk, _ in passing) if passing else "DEFENSIVE")
        return state, weights, metrics_map


class GlobalAllWeatherTrendStrategy(_MultiAssetMonthlyBase):
    """3-sleeve structural trend: 1/3 Global Equity + 1/3 Real Assets + 1/3 Treasuries."""

    name = "global_allweather_trend"
    description = (
        "Monthly 3-sleeve all-weather trend portfolio forcing asset-class diversification: "
        "1/3 best global equity (SPY, EFA, EEM, IWM), 1/3 best real asset (GLD, DBC, VNQ), "
        "and 1/3 best Treasury (TLT, IEF). Each sleeve requires close > SMA200 or shifts to SHY."
    )
    _sleeves: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("EQ", ("SPY", "EFA", "EEM", "IWM")),
        ("REAL", ("GLD", "DBC", "VNQ")),
        ("RATE", ("TLT", "IEF")),
    )
    _risk_tickers = ("SPY", "EFA", "EEM", "IWM", "GLD", "DBC", "VNQ", "TLT", "IEF")
    _defensive_weights = (("SHY", 1.0),)
    _mom_lookback = 126
    _vol_lookback = 60
    _trend_mode = "sma200"
    _top_k = 3
    _rebalance_min_delta = 0.04

    def _compute_monthly_weights(
        self,
        closes_map: dict[str, np.ndarray],
        available: set[str],
        cfg: Any,
    ) -> tuple[str | None, dict[str, float], dict[str, dict[str, float]]]:
        metrics_map: dict[str, dict[str, float]] = {}
        for tk in self._risk_tickers:
            c = closes_map.get(tk)
            if c is None:
                continue
            m = _compute_asset_metrics(
                c,
                mom_lookback=int(getattr(cfg, "mom_lookback", self._mom_lookback)),
                vol_lookback=int(getattr(cfg, "vol_lookback", self._vol_lookback)),
                trend_mode=self._trend_mode,
                fast_ma=int(getattr(cfg, "fast_ma", self._fast_ma)),
                slow_ma=int(getattr(cfg, "slow_ma", self._slow_ma)),
            )
            if m is not None:
                metrics_map[tk] = m
        if not metrics_map:
            return None, {}, {}

        sleeve_w = 1.0 / float(len(self._sleeves))
        weights: dict[str, float] = {}
        labels: list[str] = []
        for label, group in self._sleeves:
            elig = [(tk, metrics_map[tk]) for tk in group if tk in metrics_map]
            if not elig:
                _allocate_defensive(weights, sleeve_w, self._defensive_weights, available)
                labels.append(f"{label}:CASH")
                continue
            best_tk, best_m = max(elig, key=lambda kv: (float(kv[1]["mom_ret"]), kv[0]))
            if float(best_m["trend_ok"]) > 0.5:
                weights[best_tk] = weights.get(best_tk, 0.0) + sleeve_w
                labels.append(f"{label}:{best_tk}")
            else:
                _allocate_defensive(weights, sleeve_w, self._defensive_weights, available)
                labels.append(f"{label}:SHY")
        return "|".join(labels), weights, metrics_map


class SectorRotMomEmaStrategy(_MultiAssetMonthlyBase):
    """9-sector US rotation (real ETFs since Dec 1998): top-2 EMA50/200 + GLD/SHY hedge."""

    name = "sector_rot_mom_ema"
    description = (
        "Monthly 9-sector SPDR rotation across XLK, XLE, XLF, XLV, XLI, XLP, XLU, XLY, XLB "
        "(real ETF bars since Dec 1998): ranks by 126d risk-adjusted return, holds top 2 "
        "passing EMA50 >= EMA200 (50% each), and rotates failing slots into 50% GLD / 50% SHY."
    )
    _risk_tickers = ("XLK", "XLE", "XLF", "XLV", "XLI", "XLP", "XLU", "XLY", "XLB")
    _defensive_weights = (("GLD", 0.5), ("SHY", 0.5))
    _mom_lookback = 126
    _vol_lookback = 60
    _trend_mode = "ema50_200"
    _fast_ma = 50
    _slow_ma = 200
    _top_k = 2
    _rebalance_min_delta = 0.04

    def _compute_monthly_weights(
        self,
        closes_map: dict[str, np.ndarray],
        available: set[str],
        cfg: Any,
    ) -> tuple[str | None, dict[str, float], dict[str, dict[str, float]]]:
        metrics_map: dict[str, dict[str, float]] = {}
        for tk in self._risk_tickers:
            c = closes_map.get(tk)
            if c is None:
                continue
            m = _compute_asset_metrics(
                c,
                mom_lookback=int(getattr(cfg, "mom_lookback", self._mom_lookback)),
                vol_lookback=int(getattr(cfg, "vol_lookback", self._vol_lookback)),
                trend_mode=self._trend_mode,
                fast_ma=int(getattr(cfg, "fast_ma", self._fast_ma)),
                slow_ma=int(getattr(cfg, "slow_ma", self._slow_ma)),
            )
            if m is not None:
                metrics_map[tk] = m
        if not metrics_map:
            return None, {}, {}

        top_k = int(getattr(cfg, "top_k", self._top_k))
        slot_w = 1.0 / float(top_k)
        ranked = sorted(metrics_map.items(), key=lambda kv: (-float(kv[1]["score"]), kv[0]))[:top_k]
        weights: dict[str, float] = {}
        labels: list[str] = []
        for tk, m in ranked:
            if float(m["trend_ok"]) > 0.5:
                weights[tk] = weights.get(tk, 0.0) + slot_w
                labels.append(tk)
            else:
                _allocate_defensive(weights, slot_w, self._defensive_weights, available)
                labels.append("DEF")
        return "SEC:" + ",".join(labels), weights, metrics_map
