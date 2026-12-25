"""
Pluggable Trading Strategy Contract (`BaseStrategy` & `BaseStrategyConfig`)
===========================================================================
Isolates signal generation, ranking, initial stop placement, and trailing-stop
/ exit management from market data fetching, broker execution, risk sizing,
Israeli tax accounting, and Telegram reporting.

Each strategy declares a single native `timeframe` (`"daily"` or `"weekly"`)
and executes exclusively on that timeframe inside its own isolated $100,000
account (`data/accounts/<account_id>/portfolio_state.json`). All registered
strategies run together simultaneously in separate accounts.

To add a strategy:
  1. Create `bot/strategies/<my_strategy>.py` subclassing `BaseStrategy` with:
       - `name = "<my_strategy>"`
       - `timeframe = "daily"` (or `"weekly"`)
  2. Implement `prepare_config()`, `evaluate_entry()`, and optionally
     `manage_position()` / `update_trailing_stop()`, `accept_candidate()`,
     `rank_key()`, `custom_universe()`, and `precompute_history()`.
  3. Register it in `bot/strategies/__init__.py` (`STRATEGIES`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import os
import re
from typing import Any

import numpy as np
import pandas as pd

from time_utils import day_i64_to_str, prepare_ohlcv_df, series_to_day_i64

VALID_TIMEFRAMES = frozenset({"daily", "weekly"})

SECTOR_TO_ETF: dict[str, str] = {
    "technology": "XLK",
    "information technology": "XLK",
    "financial": "XLF",
    "financials": "XLF",
    "financial services": "XLF",
    "finance": "XLF",
    "healthcare": "XLV",
    "health care": "XLV",
    "consumer cyclical": "XLY",
    "consumer discretionary": "XLY",
    "consumer durables": "XLY",
    "consumer services": "XLY",
    "consumer defensive": "XLP",
    "consumer staples": "XLP",
    "consumer non-durables": "XLP",
    "energy": "XLE",
    "industrials": "XLI",
    "capital goods": "XLI",
    "transportation": "XLI",
    "basic materials": "XLB",
    "materials": "XLB",
    "basic industries": "XLB",
    "real estate": "XLRE",
    "utilities": "XLU",
    "public utilities": "XLU",
    "communication services": "XLC",
    "telecommunications": "XLC",
}


@dataclass(frozen=True)
class BaseStrategyConfig:
    """Shared universe, data download, liquidity, and timeframe configuration."""

    timeframe: str = "daily"
    min_dollar_vol: float = 3_000_000.0
    min_price: float = 5.0
    use_adjusted_data: bool = False
    history_calendar_days: int = 3000
    yf_max_workers: int = 5
    yf_retries: int = 4
    yf_backoff_seconds: float = 8.0
    yf_batch_size: int = 500
    eval_max_workers: int = 8
    request_sleep: float = 0.15
    finviz_min_avg_vol: str = "Over 500K"
    finviz_min_price: str = "Over $5"
    finviz_min_market_cap: str = ""
    finviz_trend_filter: str = "off"
    rs_benchmark: str = "SPY"
    max_tickers: int | None = None

    @property
    def is_weekly(self) -> bool:
        return self.timeframe == "weekly"

    @property
    def tf_name(self) -> str:
        return "Weekly" if self.is_weekly else "Daily"

    @property
    def tf_code(self) -> str:
        return "1W" if self.is_weekly else "1D"

    @property
    def liquidity_bar_scale(self) -> float:
        return 5.0 if self.is_weekly else 1.0

    @property
    def min_strategy_bars(self) -> int:
        return 250

    @property
    def pot_tf(self) -> dict[str, Any]:
        if self.is_weekly:
            return dict(
                vol_n=10, spread=(3, 5, 10), mid=10, long=30, vlong=40, shift=4,
                hi_n=52, rs_n=26, spread_scale=2.2, pre_n=10,
            )
        return dict(
            vol_n=50, spread=(10, 20, 50), mid=50, long=150, vlong=200, shift=20,
            hi_n=252, rs_n=126, spread_scale=1.0, pre_n=50,
        )

    @classmethod
    def from_env(cls, timeframe: str | None = None) -> "BaseStrategyConfig":
        tf = (timeframe or os.environ.get("TIMEFRAME", "daily")).strip().lower()
        if tf not in VALID_TIMEFRAMES:
            raise ValueError(f"Unsupported TIMEFRAME: {tf}")
        mt = os.environ.get("MAX_TICKERS", "").strip()
        return cls(
            timeframe=tf,
            use_adjusted_data=os.environ.get("USE_ADJUSTED_DATA", "false").strip().lower() in {"1", "true", "yes", "on", "enabled"},
            max_tickers=int(mt) if mt else None,
            min_dollar_vol=float(os.environ.get("MIN_DOLLAR_VOL", 3_000_000)),
            min_price=float(os.environ.get("MIN_PRICE", 5.0)),
            yf_max_workers=max(1, int(os.environ.get("YF_MAX_WORKERS", 5))),
            yf_retries=max(1, int(os.environ.get("YF_RETRIES", 4))),
            yf_backoff_seconds=max(1.0, float(os.environ.get("YF_BACKOFF_SECONDS", 8.0))),
            yf_batch_size=max(1, int(os.environ.get("YF_BATCH_SIZE", 500))),
            request_sleep=max(0.0, float(os.environ.get("REQUEST_SLEEP", 0.15))),
            finviz_min_avg_vol=os.environ.get("FINVIZ_MIN_AVG_VOL", "Over 500K"),
            finviz_min_price=os.environ.get("FINVIZ_MIN_PRICE", "Over $5"),
            finviz_min_market_cap=os.environ.get("FINVIZ_MIN_MARKET_CAP", ""),
            finviz_trend_filter=os.environ.get("FINVIZ_TREND_FILTER", "off").strip().lower(),
        )


class BaseStrategy(ABC):
    """Abstract interface implemented by every single-timeframe trading strategy."""

    name: str = "base"
    timeframe: str = "daily"  # Each strategy runs ONLY on its own timeframe ('daily' or 'weekly')
    universe_scope: str = "all"  # 'all' (point-in-time US equities) or 'sp500' (point-in-time S&P 500)
    description: str = ""

    @property
    def account_id(self) -> str:
        """Isolated filesystem/account identifier for this strategy."""
        slug = re.sub(r"[^a-z0-9_-]+", "_", str(self.name).strip().lower()).strip("_")
        return slug or "default"

    def enforce_timeframe(self, timeframe: str | None = None) -> str:
        """
        Validate that the strategy runs strictly on its own configured timeframe.
        Raises `ValueError` if an incompatible `--timeframe` is requested.
        """
        own_tf = str(self.timeframe).strip().lower()
        if own_tf not in VALID_TIMEFRAMES:
            raise ValueError(
                f"Strategy '{self.name}' has invalid native timeframe '{self.timeframe}'. "
                f"Expected 'daily' or 'weekly'."
            )
        if timeframe is not None:
            req_tf = str(timeframe).strip().lower()
            if req_tf not in VALID_TIMEFRAMES:
                raise ValueError(f"Unsupported timeframe '{timeframe}'. Expected 'daily' or 'weekly'.")
            if req_tf != own_tf:
                raise ValueError(
                    f"Strategy '{self.name}' is locked to timeframe '{own_tf}' "
                    f"and cannot run on '{req_tf}'."
                )
        return own_tf

    @abstractmethod
    def prepare_config(
        self,
        timeframe: str | None = None,
        max_tickers: int | None = None,
    ) -> BaseStrategyConfig:
        """Build runtime config strictly for this strategy's own `timeframe`."""

    def min_history_bars(self, cfg: Any) -> int:
        return int(getattr(cfg, "min_strategy_bars", 250))

    def min_price(self, cfg: Any) -> float:
        return float(getattr(cfg, "min_price", 5.0))

    def min_dollar_vol(self, cfg: Any) -> float:
        return float(getattr(cfg, "min_dollar_vol", 3_000_000.0))

    def liquidity_scale(self, cfg: Any) -> float:
        return float(getattr(cfg, "liquidity_bar_scale", 5.0 if getattr(cfg, "is_weekly", False) else 1.0))

    def rs_lookback_bars(self, cfg: Any) -> int:
        pot_tf = getattr(cfg, "pot_tf", None)
        if isinstance(pot_tf, dict) and "rs_n" in pot_tf:
            return int(pot_tf["rs_n"])
        return 26 if getattr(cfg, "is_weekly", False) else 126

    def max_total_exposure(self, cfg: Any) -> float:
        """Optional maximum total invested exposure as a fraction of equity."""
        return 1.0

    def entry_risk_pct(self, cand: dict[str, Any], cfg: Any) -> float:
        """Portfolio equity fraction risked per trade when using fixed-stop sizing."""
        return 0.01

    def position_risk_multiplier(
        self,
        open_positions: list[dict[str, Any]],
        equity: float,
        peak_equity: float,
        cfg: Any,
    ) -> float:
        """
        Optional portfolio-level risk scaling multiplier in `[0.0, 1.0]` applied
        to `entry_risk_pct` (e.g., open-heat cap and equity drawdown throttle).
        Returning `0.0` blocks new entries when the portfolio risk budget is full.
        """
        return 1.0

    @abstractmethod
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
        """
        Evaluate the latest bar of `df` (<= `as_of_day`) for a long entry signal.
        Return `{"date": None}` when no signal triggers.
        When triggered, return a dict with:
          date, close, volume, initial_stop (or consol_low), dollar_volume,
          conviction, potential, headroom_r, sector, sector_rs_pct,
          is_recovery_base, cleanliness_score.
        """

    def precompute_history(
        self,
        df: pd.DataFrame,
        as_of_day: pd.Timestamp,
        cfg: Any,
    ) -> dict[str, Any] | None:
        """
        Precompute per-symbol data once before multi-session historical replay.
        Default implementation prepares cleaned OHLCV arrays with `breakouts=None`,
        causing the simulator to evaluate `evaluate_precomputed_entry` per session
        so any strategy works in `--sim-start`/`--sim-end` out of the box.
        Override for O(N) causal signal indexing (`breakouts: dict[int, Any]`).
        """
        if df is None or df.empty:
            return None
        tk_attr = df.attrs.get("ticker")
        work = prepare_ohlcv_df(df, as_of_day)
        if len(work) < self.min_history_bars(cfg):
            return None
        arrays = work.attrs["_ohlc_arrays"]
        close_arr = arrays["close"]
        vol_arr = arrays["volume"]
        if float(np.max(close_arr)) < self.min_price(cfg):
            return None
        if float(np.max(close_arr * vol_arr)) < self.min_dollar_vol(cfg) * self.liquidity_scale(cfg):
            return None
        out: dict[str, Any] = {
            "work": work,
            "arrays": arrays,
            "dates_d": series_to_day_i64(work["Date"]),
            "breakouts": None,
        }
        if tk_attr:
            out["ticker"] = str(tk_attr)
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
        """
        Evaluate bar `bar_idx` using output from `precompute_history()`.
        Default slices `precomp["work"].iloc[:bar_idx + 1]` and calls `evaluate_entry()`.
        """
        if bar_idx + 1 < self.min_history_bars(cfg) or bar_idx < 1:
            return None
        arrays = precomp["arrays"]
        vol_now = float(arrays["volume"][bar_idx])
        close_now = float(arrays["close"][bar_idx])
        if vol_now <= 0 or close_now < self.min_price(cfg):
            return None
        c20 = arrays["close"][max(0, bar_idx - 19):bar_idx + 1]
        v20 = arrays["volume"][max(0, bar_idx - 19):bar_idx + 1]
        if float(np.mean(c20 * v20)) < self.min_dollar_vol(cfg) * self.liquidity_scale(cfg):
            return None

        sub = precomp["work"].iloc[:bar_idx + 1]
        sub.attrs = {"_ohlc_arrays": {k: v[:bar_idx + 1] for k, v in arrays.items()}}
        as_of_ts = pd.Timestamp(day_i64_to_str(int(precomp["dates_d"][bar_idx])))
        res = self.evaluate_entry(
            df=sub,
            as_of_day=as_of_ts,
            cfg=cfg,
            bench_close=bench_close,
            sector=sector,
            sector_rs_pct=sector_rs_pct,
            is_backtest=is_backtest,
            pre_cleaned=True,
        )
        if res.get("date") is not None and float(res.get("volume", 0)) > 0:
            return res
        return None

    def max_positions(self, cfg: Any) -> int:
        """Maximum concurrent open positions allowed for this strategy."""
        return 10

    def max_position_weight(self, cfg: Any) -> float:
        """Maximum portfolio weight (fraction of equity) allowed in a single position."""
        return 0.25

    def max_entries_per_session(self, cfg: Any) -> int | None:
        """Optional cap on new stock entries opened in a single session (None = unlimited)."""
        return None

    def max_positions_per_sector(self, cfg: Any) -> int | None:
        """Optional cap on concurrent open stock positions per sector (None = unlimited)."""
        return None

    def stopout_cooldown_bars(self, cfg: Any) -> int:
        """Optional cooldown in calendar/trading days after an initial/gap stop before re-entering the same ticker."""
        return 0

    def custom_universe(self, cfg: Any) -> tuple[list[str], dict[str, str]] | None:
        """
        Optional curated universe `(tickers, sector_map)`.
        When non-None, bypasses Finviz / full-US historical snapshots and trades
        strictly within this curated symbol list.
        """
        return None

    def historical_universe_snapshots(
        self,
        start_ts: pd.Timestamp,
        end_ts: pd.Timestamp,
        cfg: Any,
    ) -> tuple[list[str], list[tuple[pd.Timestamp, set[str]]], dict[str, str]] | None:
        """
        Optional dynamic point-in-time historical universe hook returning
        `(universe, pit_snapshots, sector_map)`. When non-None, overrides generic
        S&P 500 / All-US snapshot loading in `run_historical_simulation()`.
        """
        return None

    def session_universe(
        self,
        as_of_day: pd.Timestamp | None,
        cfg: Any,
    ) -> tuple[list[str], dict[str, str]] | None:
        """
        Optional dynamic single-session universe hook returning `(tickers, sector_map)`.
        When non-None (`as_of_day=None` in live mode), overrides Finviz / S&P 500 loading.
        """
        return None

    def extra_reference_tickers(self, cfg: Any) -> list[str]:
        """Auxiliary market symbols (e.g. 1x sector ETFs) required for signal evaluation."""
        return []

    def set_reference_data(self, ref_bars: dict[str, pd.DataFrame], cfg: Any = None) -> None:
        """Provide finalized OHLCV bars for `extra_reference_tickers` before scanning/stepping."""
        return None

    def get_reference_bars(self, ticker: str) -> pd.DataFrame | None:
        """Optional accessor returning pre-loaded finalized bars for a reference/leveraged ETF."""
        return None

    def set_qqq_data(self, qqq_bars: pd.DataFrame | None) -> None:
        """Provide causal QQQ close history (<= session_date) for RS and exit checks."""
        return None

    def cash_sweep_ticker(self, cfg: Any) -> str | None:
        """Optional ETF/equity symbol used to park idle portfolio cash (None = hold cash)."""
        return None

    def min_cash_sweep_usd(self, cfg: Any) -> float:
        """Minimum idle USD required before sweeping cash into `cash_sweep_ticker` (0 = sweep all whole shares)."""
        return 0.0

    def cash_sweep_regime_ok(
        self,
        cfg: Any,
        bench_close: pd.Series | None,
        sweep_close: pd.Series | None,
        session_day_i64: int,
    ) -> bool:
        """Optional regime gate allowing idle cash to be swept into `cash_sweep_ticker` (default True)."""
        return True

    def should_exit_cash_sweep(
        self,
        pos: dict[str, Any],
        cfg: Any,
        bench_close: pd.Series | None,
        sweep_close: pd.Series | None,
        session_day_i64: int,
    ) -> tuple[bool, str]:
        """Optional exit hook for an existing cash-sweep position (returns `(should_exit, reason)`)."""
        return False, ""

    def leveraged_etf_for_candidate(self, cand: dict[str, Any], cfg: Any) -> str | None:
        """Optional real 2x leveraged single-stock ETF ticker to use instead of `cand['ticker']`."""
        return None

    def min_leveraged_etf_dollar_vol(self, cfg: Any) -> float:
        """Minimum 20-day avg dollar volume required to trade a 2x leveraged single-stock ETF."""
        return 1_000_000.0

    def prepare_universe_metadata(
        self,
        tickers: list[str],
        as_of_day: pd.Timestamp,
        cfg: Any = None,
        sector_map: dict[str, str] | None = None,
    ) -> None:
        """Optional hook to pre-load universe metadata (e.g., Quality ETF stock holdings) before precomputing/stepping."""
        return None

    def prefetch_backtest_data(
        self,
        tickers: list[str],
        start_ts: pd.Timestamp,
        end_ts: pd.Timestamp,
        cfg: Any,
    ) -> None:
        """Optional hook to batch-prefetch auxiliary data (e.g. SEC filings) for active backtest candidate tickers."""
        return None

    def entry_notional_pct(self, cand: dict[str, Any], cfg: Any) -> float | None:
        """
        Optional target position notional as a fraction of portfolio equity
        (e.g. `0.01` = 1% of account). Return `None` to use fixed-stop risk sizing.
        """
        return None

    def accept_candidate(self, cand: dict[str, Any], cfg: Any) -> tuple[bool, str]:
        """Optional pre-sizing filter on a triggered entry candidate."""
        return True, ""

    def rank_key(self, cand: dict[str, Any]) -> tuple[Any, ...]:
        """Sort key (ascending -> best first) for ranking entry candidates."""
        return (
            -float(cand.get("conviction", 0.0)),
            -float(cand.get("potential", 0.0)),
            str(cand.get("ticker", "")),
        )

    def rank_candidates(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Rank all qualifying candidates for a session (best first). Defaults to
        sorting by `rank_key`; strategies may override for cross-sectional ranking.
        """
        return sorted(candidates, key=self.rank_key)

    def initial_stop_price(self, cand: dict[str, Any]) -> float:
        """Protective initial stop price used for position risk sizing."""
        if "initial_stop" in cand and cand["initial_stop"] is not None:
            return float(cand["initial_stop"])
        return float(cand["consol_low"])

    def init_position_fields(self, cand: dict[str, Any], session_str: str) -> dict[str, Any]:
        """Strategy-specific metadata persisted on each newly opened position."""
        return {
            "consol_high": round(float(cand.get("consol_high", cand.get("signal_high", cand["close"]))), 2),
            "last_range_end_date": session_str,
            "potential": round(float(cand.get("potential", 0.0)), 1),
            "conviction": round(float(cand.get("conviction", 0.0)), 1),
            "headroom_r": round(float(cand.get("headroom_r", 0.0)), 2),
            "is_recovery_base": bool(cand.get("is_recovery_base", False)),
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
        """
        Full open-position management hook (exits, scale-in adds, stop trails,
        and persistent position-state updates). Defaults to `update_trailing_stop()`.
        """
        return self.update_trailing_stop(
            pos=pos,
            bars_df=bars_df,
            as_of_day=as_of_day,
            cfg=cfg,
            precomputed=precomputed,
        )

    def update_trailing_stop(
        self,
        pos: dict[str, Any],
        bars_df: pd.DataFrame,
        as_of_day: pd.Timestamp,
        cfg: Any,
        precomputed: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """
        Inspect an open surviving position on `as_of_day`.
        Return:
          - `None`: keep existing stop unchanged.
          - `{"new_stop": float, ...}`: ratchet protective stop upward.
          - `{"exit": True, "exit_reason": str}`: trigger a discretionary close-of-bar exit.
        """
        return None

    def positions_needing_rank_review(
        self,
        open_positions: list[dict[str, Any]],
        cfg: Any,
    ) -> list[str]:
        """
        Optional hook returning tickers of open positions due for cross-sectional
        rank-decay review on this session. Empty list by default (zero extra scan cost).
        """
        return []

    def select_rank_decay_exits(
        self,
        due_positions: list[dict[str, Any]],
        ranked_universe: list[dict[str, Any]],
        cfg: Any,
    ) -> tuple[dict[str, str], set[str]]:
        """
        Optional cross-sectional exit hook called when `positions_needing_rank_review()`
        is non-empty. Receives the full ranked qualifying universe (including held peers).
        Returns `(exits_by_ticker, reviewed_tickers)` where `reviewed_tickers` marks
        positions successfully evaluated this session.
        """
        return {}, set()

