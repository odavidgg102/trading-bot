"""
Concentrated Low-Turnover S&P 500 Momentum Trend Strategies
===========================================================
Two survivorship-aware (point-in-time `universe_scope = "sp500"`), multi-sector,
low-turnover individual-stock strategies built for **25% Israeli capital gains tax**:

1. `sp500_top5_mom_ema` — Top-5 S&P 500 by raw Jegadeesh-Titman `12-1` momentum
   (`close[t-21] / close[t-252] - 1`).
2. `sp500_top5_smooth_mom_ema` — Top-5 S&P 500 by risk-adjusted `12-1` momentum
   (`ret_12_1 / vol_126`), favoring smooth institutional compounders.

Design principles (engineered to compete with `tqqq_qqq_split_hedged_relvol`
without relying on Nasdaq-100 / 3x leveraged ETFs):
  - **Concentrated (`max_positions = 5`, `20%` each)** so multi-year secular winners
    move the needle meaningfully with **zero daily leverage decay or swap cost**.
  - **Cross-sector cap (`max_positions_per_sector = 2`)** forces at least 3 distinct
    S&P 500 sectors when fully invested (cannot collapse into 5 mega-cap tech names).
  - **Tax-deferred compounding (zero forced monthly rebalancing, zero hard stops)**:
    winners are held indefinitely until their primary trend breaks (`EMA50 < EMA200`).
  - **Entry gate (strictly causal on bar `t`)**:
    `EMA50 >= EMA200`, `Close > SMA200`, `ret_12_1 > 0`, `Close >= $5`, `dv20 >= $10M`.
  - **Idle cash protection**: sweeps uninvested cash into `SHY` (short Treasuries,
    min `5%` of equity to avoid churn) when fewer than 5 stocks qualify in severe bears.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from strategies._common import NON_EQUITY_EXCLUSIONS
from strategies.base import BaseStrategy, BaseStrategyConfig
from time_utils import day_i64_to_str, prepare_ohlcv_df, series_to_day_i64, to_day_i64, to_naive_market_ts


@dataclass(frozen=True)
class Sp500MomentumConfig(BaseStrategyConfig):
    """Configuration for concentrated low-turnover S&P 500 momentum strategies."""

    timeframe: str = "daily"
    min_dollar_vol: float = 10_000_000.0
    min_price: float = 5.0
    fast_ema: int = 50
    slow_ema: int = 200
    trend_sma: int = 200
    mom_long_lag: int = 252
    mom_skip_lag: int = 21
    vol_window: int = 126
    rank_mode: str = "raw"  # "raw" (12-1 return) or "smooth" (12-1 return / vol126)
    max_open_positions: int = 5
    max_pos_weight: float = 0.25
    target_notional_pct: float = 0.20
    max_per_sector: int = 2
    cash_sweep_ticker: str | None = "SHY"
    min_cash_sweep_pct: float = 0.05

    @property
    def min_strategy_bars(self) -> int:
        return max(int(self.mom_long_lag) + 1, int(self.slow_ema), int(self.trend_sma))


def _compute_stock_indicators(
    closes: np.ndarray,
    volumes: np.ndarray,
    fast_ema: int = 50,
    slow_ema: int = 200,
    trend_sma: int = 200,
    mom_long_lag: int = 252,
    mom_skip_lag: int = 21,
    vol_window: int = 126,
) -> dict[str, np.ndarray]:
    """Compute strictly causal vectorized trend, `12-1` momentum, and vol arrays."""
    c_arr = np.asarray(closes, dtype=float)
    v_arr = np.asarray(volumes, dtype=float)
    n = len(c_arr)
    close_s = pd.Series(c_arr, dtype=float)

    ema_fast = close_s.ewm(span=int(fast_ema), adjust=False).mean().to_numpy(dtype=float)
    ema_slow = close_s.ewm(span=int(slow_ema), adjust=False).mean().to_numpy(dtype=float)
    sma_trend = close_s.rolling(int(trend_sma), min_periods=int(trend_sma)).mean().to_numpy(dtype=float)

    ret_12_1 = np.full(n, np.nan, dtype=float)
    lg = int(mom_long_lag)
    sk = int(mom_skip_lag)
    if n > lg and lg > sk >= 0:
        base = c_arr[: n - lg]
        end = c_arr[lg - sk : n - sk] if sk > 0 else c_arr[lg:]
        valid = np.isfinite(base) & np.isfinite(end) & (base > 0.0)
        res = np.full(n - lg, np.nan, dtype=float)
        res[valid] = (end[valid] / base[valid]) - 1.0
        ret_12_1[lg:] = res

    log_ret_s = np.log(close_s.where(close_s > 0.0)).diff()
    vol_ann = (
        log_ret_s.rolling(int(vol_window), min_periods=int(vol_window)).std(ddof=1) * math.sqrt(252.0)
    ).to_numpy(dtype=float)

    dv20 = (pd.Series(c_arr * v_arr, dtype=float)).rolling(20, min_periods=1).mean().to_numpy(dtype=float)

    return {
        "ema_fast": ema_fast,
        "ema_slow": ema_slow,
        "sma_trend": sma_trend,
        "ret_12_1": ret_12_1,
        "vol_ann": vol_ann,
        "dv20": dv20,
    }


def _score_from_metrics(ret_12_1: float, vol_ann: float, rank_mode: str) -> float | None:
    if not math.isfinite(ret_12_1) or ret_12_1 <= 0.0:
        return None
    if rank_mode == "smooth":
        if not math.isfinite(vol_ann) or vol_ann <= 1e-6:
            return None
        return float(ret_12_1 / vol_ann)
    return float(ret_12_1)


class _Sp500MomentumBase(BaseStrategy):
    """Shared base for concentrated low-turnover point-in-time S&P 500 momentum."""

    timeframe: str = "daily"
    universe_scope: str = "sp500"
    _rank_mode: str = "raw"

    def prepare_config(
        self,
        timeframe: str | None = None,
        max_tickers: int | None = None,
    ) -> Sp500MomentumConfig:
        self.enforce_timeframe(timeframe)
        base = BaseStrategyConfig.from_env(timeframe=self.timeframe)
        return Sp500MomentumConfig(
            timeframe=self.timeframe,
            min_dollar_vol=10_000_000.0,
            min_price=5.0,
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
            rank_mode=self._rank_mode,
        )

    def min_history_bars(self, cfg: Any) -> int:
        return int(getattr(cfg, "min_strategy_bars", 253))

    def min_price(self, cfg: Any) -> float:
        return float(getattr(cfg, "min_price", 5.0))

    def min_dollar_vol(self, cfg: Any) -> float:
        return float(getattr(cfg, "min_dollar_vol", 10_000_000.0))

    def max_positions(self, cfg: Any) -> int:
        return int(getattr(cfg, "max_open_positions", 5))

    def max_position_weight(self, cfg: Any) -> float:
        return float(getattr(cfg, "max_pos_weight", 0.25))

    def max_positions_per_sector(self, cfg: Any) -> int | None:
        return int(getattr(cfg, "max_per_sector", 2))

    def max_entries_per_session(self, cfg: Any) -> int | None:
        return int(getattr(cfg, "max_open_positions", 5))

    def cash_sweep_ticker(self, cfg: Any) -> str | None:
        raw = getattr(cfg, "cash_sweep_ticker", "SHY")
        return str(raw).upper().strip() if raw else None

    def min_cash_sweep_pct(self, cfg: Any) -> float:
        return float(getattr(cfg, "min_cash_sweep_pct", 0.05))

    def entry_notional_pct(self, cand: dict[str, Any], cfg: Any) -> float | None:
        return float(getattr(cfg, "target_notional_pct", 0.20))

    def initial_stop_price(self, cand: dict[str, Any]) -> float:
        return 0.0

    def rank_key(self, cand: dict[str, Any]) -> tuple[Any, ...]:
        return (-float(cand.get("mom_score", 0.0)), str(cand.get("ticker", "")))

    def init_position_fields(self, cand: dict[str, Any], session_str: str) -> dict[str, Any]:
        fields = super().init_position_fields(cand, session_str)
        fields["mom_score"] = round(float(cand.get("mom_score", 0.0)), 4)
        fields["ret_12_1_pct"] = round(float(cand.get("ret_12_1_pct", 0.0)), 2)
        fields["vol_126_pct"] = round(float(cand.get("vol_126_pct", 0.0)), 2)
        return fields

    def precompute_history(
        self,
        df: pd.DataFrame,
        as_of_day: pd.Timestamp,
        cfg: Any,
    ) -> dict[str, Any] | None:
        if df is None or df.empty:
            return None
        tk_attr = str(df.attrs.get("ticker", "")).upper().strip()
        if tk_attr and tk_attr in NON_EQUITY_EXCLUSIONS:
            return None
        work = prepare_ohlcv_df(df, as_of_day)
        if len(work) < self.min_history_bars(cfg):
            return None
        arrays = work.attrs["_ohlc_arrays"]
        inds = _compute_stock_indicators(
            arrays["close"],
            arrays["volume"],
            fast_ema=int(getattr(cfg, "fast_ema", 50)),
            slow_ema=int(getattr(cfg, "slow_ema", 200)),
            trend_sma=int(getattr(cfg, "trend_sma", 200)),
            mom_long_lag=int(getattr(cfg, "mom_long_lag", 252)),
            mom_skip_lag=int(getattr(cfg, "mom_skip_lag", 21)),
            vol_window=int(getattr(cfg, "vol_window", 126)),
        )
        out: dict[str, Any] = {
            "work": work,
            "arrays": arrays,
            "dates_d": series_to_day_i64(work["Date"]),
            "breakouts": None,
            **inds,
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
        dv20: float,
        ema_fast: float,
        ema_slow: float,
        ret_12_1: float,
        vol_ann: float,
        score: float,
        sector: str,
        sector_rs_pct: float | None,
    ) -> dict[str, Any]:
        spread_pct = (ema_fast / ema_slow - 1.0) * 100.0 if ema_slow > 0.0 else 0.0
        vol_pct = vol_ann * 100.0 if math.isfinite(vol_ann) else 0.0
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
            "mom_score": float(score),
            "ret_12_1_pct": round(ret_12_1 * 100.0, 2),
            "vol_126_pct": round(vol_pct, 2),
            "conviction": round(min(100.0, max(0.0, ret_12_1 * 100.0)), 1),
            "potential": round(spread_pct, 1),
            "headroom_r": 0.0,
            "sector": sector,
            "sector_rs_pct": sector_rs_pct,
            "is_recovery_base": False,
            "cleanliness_score": round(max(0.0, 100.0 - vol_pct), 1),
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
        tk = str(precomp.get("ticker") or precomp["work"].attrs.get("ticker", "")).upper().strip()
        if not tk or tk in NON_EQUITY_EXCLUSIONS:
            return None
        arrays = precomp["arrays"]
        close_now = float(arrays["close"][bar_idx])
        vol_now = float(arrays["volume"][bar_idx])
        if vol_now <= 0.0 or not math.isfinite(close_now) or close_now < self.min_price(cfg):
            return None
        dv20 = float(precomp["dv20"][bar_idx])
        if not math.isfinite(dv20) or dv20 < self.min_dollar_vol(cfg):
            return None
        ef = float(precomp["ema_fast"][bar_idx])
        es = float(precomp["ema_slow"][bar_idx])
        st = float(precomp["sma_trend"][bar_idx])
        if not (math.isfinite(ef) and math.isfinite(es) and math.isfinite(st)):
            return None
        if ef < es or close_now <= st:
            return None
        r12_1 = float(precomp["ret_12_1"][bar_idx])
        va = float(precomp["vol_ann"][bar_idx])
        score = _score_from_metrics(r12_1, va, str(getattr(cfg, "rank_mode", self._rank_mode)))
        if score is None:
            return None
        as_of_ts = pd.Timestamp(day_i64_to_str(int(precomp["dates_d"][bar_idx])))
        return self._build_candidate(
            ticker=tk,
            as_of_ts=as_of_ts,
            close_now=close_now,
            vol_now=vol_now,
            dv20=dv20,
            ema_fast=ef,
            ema_slow=es,
            ret_12_1=r12_1,
            vol_ann=va,
            score=score,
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
        tk = str(df.attrs.get("ticker", "")).upper().strip()
        if not tk or tk in NON_EQUITY_EXCLUSIONS:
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
        if vol_now <= 0.0 or not math.isfinite(close_now) or close_now < self.min_price(cfg):
            return {"date": None}
        inds = _compute_stock_indicators(
            arrays["close"],
            arrays["volume"],
            fast_ema=int(getattr(cfg, "fast_ema", 50)),
            slow_ema=int(getattr(cfg, "slow_ema", 200)),
            trend_sma=int(getattr(cfg, "trend_sma", 200)),
            mom_long_lag=int(getattr(cfg, "mom_long_lag", 252)),
            mom_skip_lag=int(getattr(cfg, "mom_skip_lag", 21)),
            vol_window=int(getattr(cfg, "vol_window", 126)),
        )
        dv20 = float(inds["dv20"][bar_idx])
        if not math.isfinite(dv20) or dv20 < self.min_dollar_vol(cfg):
            return {"date": None}
        ef = float(inds["ema_fast"][bar_idx])
        es = float(inds["ema_slow"][bar_idx])
        st = float(inds["sma_trend"][bar_idx])
        if not (math.isfinite(ef) and math.isfinite(es) and math.isfinite(st)):
            return {"date": None}
        if ef < es or close_now <= st:
            return {"date": None}
        r12_1 = float(inds["ret_12_1"][bar_idx])
        va = float(inds["vol_ann"][bar_idx])
        score = _score_from_metrics(r12_1, va, str(getattr(cfg, "rank_mode", self._rank_mode)))
        if score is None:
            return {"date": None}
        return self._build_candidate(
            ticker=tk,
            as_of_ts=to_naive_market_ts(as_of_day),
            close_now=close_now,
            vol_now=vol_now,
            dv20=dv20,
            ema_fast=ef,
            ema_slow=es,
            ret_12_1=r12_1,
            vol_ann=va,
            score=score,
            sector=sector,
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
        if precomputed is not None and "ema_fast" in precomputed and "ema_slow" in precomputed and "dates_d" in precomputed:
            as_of_d = to_day_i64(to_naive_market_ts(as_of_day))
            dates_d = precomputed["dates_d"]
            idx = int(np.searchsorted(dates_d, as_of_d, side="right")) - 1
            if idx < 0 or idx >= len(precomputed["ema_fast"]):
                return None
            ef = float(precomputed["ema_fast"][idx])
            es = float(precomputed["ema_slow"][idx])
            if math.isfinite(ef) and math.isfinite(es) and ef < es:
                return {"exit": True, "exit_reason": "EMA_DEATH_CROSS"}
            return None

        if bars_df is None or bars_df.empty or "Close" not in bars_df.columns:
            return None
        work = prepare_ohlcv_df(bars_df, as_of_day)
        slow_ema = int(getattr(cfg, "slow_ema", 200))
        if len(work) < slow_ema:
            return None
        close_s = work["Close"].astype(float)
        ef = float(close_s.ewm(span=int(getattr(cfg, "fast_ema", 50)), adjust=False).mean().iloc[-1])
        es = float(close_s.ewm(span=slow_ema, adjust=False).mean().iloc[-1])
        if math.isfinite(ef) and math.isfinite(es) and ef < es:
            return {"exit": True, "exit_reason": "EMA_DEATH_CROSS"}
        return None


class Sp500Top5MomEmaStrategy(_Sp500MomentumBase):
    """Top-5 S&P 500 raw 12-1 momentum (`20%` each, max 2/sector), EMA50/200 exit."""

    name = "sp500_top5_mom_ema"
    description = (
        "Concentrated Top-5 point-in-time S&P 500 momentum strategy (20% each, max 2/sector): "
        "buys highest trailing 12-1 return stocks with EMA50 >= EMA200 and Close > SMA200, "
        "holding winners tax-deferred until EMA50 < EMA200 (zero forced rebalancing, SHY cash sweep)."
    )
    _rank_mode = "raw"


class Sp500Top5SmoothMomEmaStrategy(_Sp500MomentumBase):
    """Top-5 S&P 500 risk-adjusted 12-1 momentum (`ret_12_1 / vol_126`), EMA50/200 exit."""

    name = "sp500_top5_smooth_mom_ema"
    description = (
        "Concentrated Top-5 point-in-time S&P 500 risk-adjusted momentum strategy (20% each, max 2/sector): "
        "ranks by trailing 12-1 return / 126d volatility with EMA50 >= EMA200 and Close > SMA200, "
        "holding smooth winners tax-deferred until EMA50 < EMA200 (zero forced rebalancing, SHY cash sweep)."
    )
    _rank_mode = "smooth"
