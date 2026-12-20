"""
Pure Index ETF Dual Momentum Strategy (`dual_momentum`, Daily 1D)
=================================================================
Textbook Gary Antonacci (2012) Dual Momentum applied to `QQQ` and `SPY` with
cash defense (zero bonds, zero leverage, zero stock-picking noise):

  - Universe: `["QQQ", "SPY"]` (runs via `custom_universe()` — near-instant).
  - Evaluated monthly on the first trading day of each new calendar month
    (`YYYY-MM` rollover detected causally from bar dates):
      1. **Relative momentum:** compare trailing 12-month (`252`-bar) total
         returns of `QQQ` and `SPY`, selecting the leader.
      2. **Absolute momentum:** hold `100%` of the leader **only if** its
         trailing 12-month return is `> 0.0`.
      3. Otherwise hold `100%` cash (`cash_sweep_ticker = None`) until the next
         monthly check turns positive.

Ultra-low turnover, zero tuned thresholds, strong bear-market drawdown control,
and minimal Israeli tax churn.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from strategies.base import BaseStrategy, BaseStrategyConfig
from time_utils import day_i64_to_str, prepare_ohlcv_df, series_to_day_i64, to_day_i64

DM_LOOKBACK_BARS = 252  # 12 trading months
DM_UNIVERSE = ("QQQ", "SPY")


@dataclass(frozen=True)
class DualMomentumConfig(BaseStrategyConfig):
    """Configuration for the QQQ/SPY Dual Momentum ETF strategy."""

    timeframe: str = "daily"
    min_price: float = 1.0
    min_dollar_vol: float = 0.0
    max_positions: int = 1
    max_total_exposure: float = 1.0
    cash_sweep_ticker: str | None = None
    lookback_bars: int = DM_LOOKBACK_BARS

    @property
    def min_strategy_bars(self) -> int:
        return self.lookback_bars + 1


def _is_first_trading_day_of_month(dates_d: np.ndarray, bar_idx: int) -> bool:
    if bar_idx <= 0 or bar_idx >= len(dates_d):
        return False
    return day_i64_to_str(int(dates_d[bar_idx]))[:7] != day_i64_to_str(int(dates_d[bar_idx - 1]))[:7]


def _trailing_return_at_day(
    dates_d: np.ndarray | None,
    closes: np.ndarray | None,
    as_of_d: int,
    lookback: int = DM_LOOKBACK_BARS,
) -> float:
    if dates_d is None or closes is None or len(closes) <= lookback:
        return float("nan")
    end_idx = int(np.searchsorted(dates_d, as_of_d, side="right")) - 1
    if end_idx < lookback:
        return float("nan")
    c_now = float(closes[end_idx])
    c_base = float(closes[end_idx - lookback])
    if not (math.isfinite(c_now) and c_now > 0.0 and math.isfinite(c_base) and c_base > 0.0):
        return float("nan")
    return (c_now / c_base) - 1.0


def pick_dual_momentum_winner(
    ret_by_tk: dict[str, float],
) -> str | None:
    """
    Return the highest-return ETF if its trailing 12-month return is strictly
    positive (`> 0.0`), else `None` (move to 100% cash).
    """
    best_tk: str | None = None
    best_ret = 0.0
    for tk in DM_UNIVERSE:
        r = ret_by_tk.get(tk, float("nan"))
        if math.isfinite(r) and r > best_ret:
            best_ret = r
            best_tk = tk
    return best_tk


class DualMomentumStrategy(BaseStrategy):
    """Antonacci Dual Momentum on QQQ vs SPY with 100% cash bear protection."""

    name = "dual_momentum"
    timeframe = "daily"
    universe_scope = "custom"
    description = (
        "Monthly QQQ vs SPY Dual Momentum (Antonacci, 2012): holds 100% of whichever "
        "index leads on trailing 12-month return if positive (> 0%), else 100% cash."
    )

    def __init__(self) -> None:
        self._ref_series: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def custom_universe(self, cfg: Any) -> tuple[list[str], dict[str, str]] | None:
        return list(DM_UNIVERSE), {tk: "ETF" for tk in DM_UNIVERSE}

    def extra_reference_tickers(self, cfg: Any) -> list[str]:
        return list(DM_UNIVERSE)

    def set_reference_data(self, ref_bars: dict[str, pd.DataFrame], cfg: Any = None) -> None:
        for tk in DM_UNIVERSE:
            df = ref_bars.get(tk)
            if df is None or df.empty:
                continue
            self._ref_series[tk] = (
                series_to_day_i64(df["Date"]),
                df["Close"].to_numpy(dtype=float),
            )

    def prepare_config(
        self,
        timeframe: str | None = None,
        max_tickers: int | None = None,
    ) -> DualMomentumConfig:
        self.enforce_timeframe(timeframe)
        return DualMomentumConfig(timeframe="daily", max_tickers=max_tickers)

    def max_positions(self, cfg: Any) -> int:
        return 1

    def max_total_exposure(self, cfg: Any) -> float:
        return 1.0

    def max_position_weight(self, cfg: Any) -> float:
        return 1.0

    def entry_notional_pct(self, cand: dict[str, Any], cfg: Any) -> float | None:
        return 1.0

    def initial_stop_price(self, cand: dict[str, Any]) -> float:
        return 0.0

    def cash_sweep_ticker(self, cfg: Any) -> str | None:
        return None

    def min_history_bars(self, cfg: Any) -> int:
        return int(getattr(cfg, "min_strategy_bars", DM_LOOKBACK_BARS + 1))

    def min_dollar_vol(self, cfg: Any) -> float:
        return 0.0

    def _returns_as_of(self, as_of_d: int, cfg: Any) -> dict[str, float]:
        lb = int(getattr(cfg, "lookback_bars", DM_LOOKBACK_BARS))
        out: dict[str, float] = {}
        for tk in DM_UNIVERSE:
            pair = self._ref_series.get(tk)
            if pair is None:
                out[tk] = float("nan")
            else:
                out[tk] = _trailing_return_at_day(pair[0], pair[1], as_of_d, lookback=lb)
        return out

    def rank_candidates(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(
            candidates,
            key=lambda c: float(c.get("ret_12m", -1e9)),
            reverse=True,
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
        tk = str(df.attrs.get("ticker") or "").upper().strip()
        if tk not in DM_UNIVERSE:
            return {"date": None}
        work = df if pre_cleaned else prepare_ohlcv_df(df, as_of_day)
        if len(work) < self.min_history_bars(cfg):
            return {"date": None}
        dates_d = series_to_day_i64(work["Date"])
        bar_idx = len(dates_d) - 1
        if not _is_first_trading_day_of_month(dates_d, bar_idx):
            return {"date": None}

        as_of_d = int(to_day_i64(as_of_day))
        rets = self._returns_as_of(as_of_d, cfg)
        if not math.isfinite(rets.get(tk, float("nan"))):
            lb = int(getattr(cfg, "lookback_bars", DM_LOOKBACK_BARS))
            closes_fb = work["Close"].to_numpy(dtype=float)
            rets[tk] = _trailing_return_at_day(dates_d, closes_fb, as_of_d, lookback=lb)
        winner = pick_dual_momentum_winner(rets)
        if winner != tk:
            return {"date": None}

        closes = work["Close"].to_numpy(dtype=float)
        vols = work["Volume"].to_numpy(dtype=float)
        close_now = float(closes[-1])
        vol_now = float(vols[-1])
        if not (math.isfinite(close_now) and close_now > 0.0 and vol_now > 0.0):
            return {"date": None}
        dvol = float(np.mean(closes[-20:] * vols[-20:])) if len(closes) >= 20 else close_now * vol_now
        r_tk = float(rets[tk])
        return {
            "date": day_i64_to_str(int(dates_d[-1])),
            "ticker": tk,
            "close": close_now,
            "volume": vol_now,
            "dollar_volume": dvol,
            "initial_stop": 0.0,
            "consol_low": 0.0,
            "consol_high": close_now,
            "conviction": round(min(100.0, max(0.0, 50.0 + r_tk * 100.0)), 2),
            "potential": round(r_tk * 100.0, 2),
            "headroom_r": 0.0,
            "sector": "ETF",
            "sector_rs_pct": None,
            "is_recovery_base": False,
            "cleanliness_score": 100.0,
            "ret_12m": r_tk,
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
        tk = str(precomp.get("ticker") or "").upper().strip()
        if tk not in DM_UNIVERSE:
            return None
        dates_d = precomp["dates_d"]
        if bar_idx + 1 < self.min_history_bars(cfg):
            return None
        if not _is_first_trading_day_of_month(dates_d, bar_idx):
            return None

        as_of_d = int(dates_d[bar_idx])
        rets = self._returns_as_of(as_of_d, cfg)
        winner = pick_dual_momentum_winner(rets)
        if winner != tk:
            return None

        arrays = precomp["arrays"]
        closes = arrays["close"]
        vols = arrays["volume"]
        close_now = float(closes[bar_idx])
        vol_now = float(vols[bar_idx])
        if not (math.isfinite(close_now) and close_now > 0.0 and vol_now > 0.0):
            return None
        c20 = closes[max(0, bar_idx - 19):bar_idx + 1]
        v20 = vols[max(0, bar_idx - 19):bar_idx + 1]
        dvol = float(np.mean(c20 * v20))
        r_tk = float(rets[tk])
        return {
            "date": day_i64_to_str(as_of_d),
            "ticker": tk,
            "close": close_now,
            "volume": vol_now,
            "dollar_volume": dvol,
            "initial_stop": 0.0,
            "consol_low": 0.0,
            "consol_high": close_now,
            "conviction": round(min(100.0, max(0.0, 50.0 + r_tk * 100.0)), 2),
            "potential": round(r_tk * 100.0, 2),
            "headroom_r": 0.0,
            "sector": "ETF",
            "sector_rs_pct": None,
            "is_recovery_base": False,
            "cleanliness_score": 100.0,
            "ret_12m": r_tk,
        }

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
        tk = str(pos.get("ticker") or "").upper().strip()
        if bars_df is None or bars_df.empty:
            return None
        dates_d = series_to_day_i64(bars_df["Date"])
        bar_idx = len(dates_d) - 1
        if not _is_first_trading_day_of_month(dates_d, bar_idx):
            return None

        as_of_d = int(to_day_i64(as_of_day))
        rets = self._returns_as_of(as_of_d, cfg)
        winner = pick_dual_momentum_winner(rets)
        if winner is None:
            r_tk = rets.get(tk, float("nan"))
            return {
                "exit": True,
                "exit_reason": f"DM_ABS_MOM_OFF ({tk} 12m={r_tk * 100:+.1f}%)" if math.isfinite(r_tk) else "DM_ABS_MOM_OFF",
            }
        if winner != tk:
            return {
                "exit": True,
                "exit_reason": (
                    f"DM_ROTATE_TO_{winner} "
                    f"({winner}={rets.get(winner, 0.0) * 100:+.1f}%>{tk}={rets.get(tk, 0.0) * 100:+.1f}%)"
                ),
            }
        return None
