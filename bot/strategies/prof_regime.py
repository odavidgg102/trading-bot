"""
Profitability + Macro Regime Defense Strategy (`prof_regime`, Daily 1D)
=======================================================================
Controlled A/B variant of `profitability` (`v4`) isolating ONE addition:
a classic `SPY` `SMA(50) >= SMA(200)` Golden-Cross / Death-Cross macro regime
filter (zero magic percentages, zero daily 200-SMA whipsaws).

  - Bull regime (`SPY SMA50 >= SMA200`): identical to `profitability` (`v4`) —
    industry-adjusted `GP/OA`, `OCF/OA`, and `12-1` month momentum on the
    point-in-time S&P 500, 15 equal-weight slots, annual decay & 2Y vs-SPY exit.
  - Bear regime (`SPY SMA50 < SMA200`): blocks new entries and rotates open
    positions to **cash** (`cash_sweep_ticker = None`) until the next Golden Cross.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from strategies._common import resolve_float_override, resolve_int_override
from strategies.profitability import (
    ANNUAL_REVIEW_BARS,
    ProfitabilityConfig,
    ProfitabilityStrategy,
)
from time_utils import to_day_i64

REGIME_FAST_SMA = 50
REGIME_SLOW_SMA = 200


def spy_golden_cross_bull(
    dates_d: np.ndarray | None,
    closes: np.ndarray | None,
    as_of_d: int,
    fast_win: int = REGIME_FAST_SMA,
    slow_win: int = REGIME_SLOW_SMA,
) -> bool:
    """
    Strictly causal check: `True` when `SPY SMA(fast_win) >= SMA(slow_win)` using
    only closes dated `<= as_of_d` (defaults to `True` if insufficient history).
    """
    if dates_d is None or closes is None or len(closes) < slow_win:
        return True
    end_idx = int(np.searchsorted(dates_d, as_of_d, side="right")) - 1
    if end_idx + 1 < slow_win:
        return True
    fast_slice = closes[end_idx - fast_win + 1:end_idx + 1]
    slow_slice = closes[end_idx - slow_win + 1:end_idx + 1]
    if not (np.all(np.isfinite(fast_slice)) and np.all(np.isfinite(slow_slice))):
        return True
    return bool(float(np.mean(fast_slice)) >= float(np.mean(slow_slice)))


class ProfRegimeStrategy(ProfitabilityStrategy):
    """`profitability` v4 with SPY 50/200-day SMA Golden/Death-Cross cash protection."""

    name = "prof_regime"
    timeframe = "daily"
    universe_scope = "sp500"
    description = (
        "Profitability v4 (GP/OA + OCF/OA + 12-1 momentum) plus a classic SPY "
        "50/200-day SMA macro regime filter: rotates to 100% cash on Death Cross "
        "and re-enters on Golden Cross."
    )

    def __init__(self) -> None:
        super().__init__()
        self._spy_dates_d: np.ndarray | None = None
        self._spy_closes: np.ndarray | None = None

    def prepare_config(
        self,
        timeframe: str | None = None,
        max_tickers: int | None = None,
    ) -> ProfitabilityConfig:
        self.enforce_timeframe(timeframe)
        return ProfitabilityConfig(
            timeframe="daily",
            min_price=resolve_float_override("PROF_MIN_PRICE", 5.0, lo=1.0, hi=10_000.0),
            min_dollar_vol=resolve_float_override("PROF_MIN_DOLLAR_VOL", 3_000_000.0, lo=0.0, hi=1e12),
            max_positions=resolve_int_override("PROF_MAX_POSITIONS", 15, lo=1, hi=50),
            max_total_exposure=resolve_float_override("PROF_MAX_EXPOSURE", 1.0, lo=0.1, hi=1.0),
            cash_sweep_ticker=None,  # Stay in actual cash during bear regimes
            annual_review_bars=resolve_int_override("PROF_ANNUAL_REVIEW_BARS", ANNUAL_REVIEW_BARS, lo=20, hi=2_000),
            max_tickers=max_tickers,
        )

    def extra_reference_tickers(self, cfg: Any) -> list[str]:
        return ["SPY"]

    def set_reference_data(self, ref_bars: dict[str, pd.DataFrame], cfg: Any = None) -> None:
        spy_df = ref_bars.get("SPY")
        if spy_df is None or spy_df.empty:
            return
        from time_utils import series_to_day_i64

        self._spy_dates_d = series_to_day_i64(spy_df["Date"])
        self._spy_closes = spy_df["Close"].to_numpy(dtype=float)

    def _regime_ok_at_day(self, as_of_d: int, bench_close: pd.Series | None = None) -> bool:
        if self._spy_dates_d is not None and self._spy_closes is not None:
            return spy_golden_cross_bull(self._spy_dates_d, self._spy_closes, as_of_d)
        if bench_close is not None and len(bench_close) >= REGIME_SLOW_SMA:
            arr = bench_close.to_numpy(dtype=float)
            fast = arr[-REGIME_FAST_SMA:]
            slow = arr[-REGIME_SLOW_SMA:]
            if np.all(np.isfinite(fast)) and np.all(np.isfinite(slow)):
                return bool(float(np.mean(fast)) >= float(np.mean(slow)))
        return True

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
        if not self._regime_ok_at_day(int(to_day_i64(as_of_day)), bench_close):
            return {"date": None}
        return super().evaluate_entry(
            df=df,
            as_of_day=as_of_day,
            cfg=cfg,
            bench_close=bench_close,
            sector=sector,
            sector_rs_pct=sector_rs_pct,
            is_backtest=is_backtest,
            pre_cleaned=pre_cleaned,
        )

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
        as_of_d = int(precomp["dates_d"][bar_idx])
        if not self._regime_ok_at_day(as_of_d, bench_close):
            return None
        return super().evaluate_precomputed_entry(
            precomp=precomp,
            bar_idx=bar_idx,
            cfg=cfg,
            bench_close=bench_close,
            sector=sector,
            sector_rs_pct=sector_rs_pct,
            is_backtest=is_backtest,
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
        if not self._regime_ok_at_day(int(to_day_i64(as_of_day))):
            return {"exit": True, "exit_reason": "PROF_BEAR_REGIME (SPY SMA50<SMA200)"}
        return super().manage_position(
            pos=pos,
            bars_df=bars_df,
            as_of_day=as_of_day,
            cfg=cfg,
            precomputed=precomputed,
            closed_trades=closed_trades,
            portfolio_equity=portfolio_equity,
        )
