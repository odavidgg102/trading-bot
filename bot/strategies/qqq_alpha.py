"""
QQQ Alpha — Fundamental Compounding Strategy with QQQ Core (Daily 1D)
=======================================================================
Every rule derives from a corporate-finance identity, an accounting sign check
(`> 0`), the default holding (`QQQ`), or an explicit user constraint — zero
tuned magic thresholds, zero hand-picked pillar weights, and zero arbitrary clamps:

1. **QQQ Majority Core (Explicit Constraint + Exact Majority)**:
   - 100% of portfolio capital defaults to `QQQ` (`cash_sweep_ticker = "QQQ"`,
     `min_cash_sweep_usd = 0.0`).
   - Max `5` satellite positions (`max_positions = 5`).
   - Max `50%` total active exposure (`max_total_exposure = 0.50`), so `QQQ`
     always remains the majority (`>= 50%`) tax-deferred compounding core.
   - Equal slot budget: `slot_budget = max_total_exposure / max_positions` (`10%`).

2. **Accounting Validity, Durability & Expansion Sign Checks (`> 0`)**:
   - Excludes Financials, Real Estate, and Utilities (`sec_sector_flag in (1, 2, 3)`)
     where FCF and EV are structurally incomparable, and filings missing CapEx
     (`has_capex_data == 0`).
   - Exact sign checks (`> 0`): `TTM Revenue > 0`, `TTM Operating Income > 0`,
     `TTM FCF > 0`, `ROIC > 0`, and `Owner Return = (TTM FCF / EV) - share_dilution_yoy + sustainable_growth > 0`
     (dilution is evaluated inside total per-share return rather than falsely
     rejecting high-growth compounders whose SBC slightly exceeds cash yield).
   - Multi-year durability & expansion (when available): `prev_ttm_fcf > 0`,
     `avg_5y_fcf_roic > 0`, `consec_pos_fcf_years > 0`, `rev_growth > 0`, and
     `op_income_growth > 0` — blocks peak-cycle 1-year flukes and shrinking firms.

3. **First-Principles Hurdle vs QQQ's Causal CAGR (No Price-Spike Chasing)**:
   - `durable_roic = min(roic, avg_5y_fcf_roic)` (when both are finite; else `roic`).
   - `median_growth = median(rev_growth, op_income_growth, fcf_growth)`
     (outlier-proof without arbitrary clamping).
   - `sustainable_growth = min(median_growth, durable_roic)` (Higgins/Damodaran
     identity: a firm cannot sustainably outgrow its return on invested capital).
   - `owner_return = shareholder_yield + sustainable_growth` (Gordon/Buffett
     Owner Earnings total return identity).
   - Entry requires: `Close > SMA(252)` (1 trading year uptrend),
     `durable_roic > qqq_cagr`, and `owner_return > qqq_cagr`, where `qqq_cagr`
     is computed causally from all available `QQQ` bars (`>= 2` trading years,
     falling back to trailing `252`-day return on shorter histories).

4. **Unified Total-Return Ranking (Zero Weights, Zero Ordinal Distortion)**:
   - Ranks qualifying candidates directly by `owner_return` (`%/yr`), keeping
     `shareholder_yield` and `sustainable_growth` on their exact shared economic
     unit rather than inflating small yield differences into equaling large growth
     advantages. Ties break by `durable_roic`, `shareholder_yield`, then `ticker`.

5. **Adaptive Sizing (Expected Return Edge Inside `slot_budget`)**:
   - `edge_ratio = 1.0` if `qqq_cagr <= 0`, else `(owner_return - qqq_cagr) / owner_return`
     (fraction of the business's expected return that exceeds `QQQ`, in `[0, 1]`).
   - `alloc_pct = slot_budget * edge_ratio` (zero volatility penalty on fast compounders).

6. **Tax-Deferred Fundamental Hold (1x) + SMA(252) De-Leverage (2x)**:
   - Uses verified US-listed 2x daily long single-stock ETFs
     (`SINGLE_STOCK_LEVERAGED_ETFS`) strictly when real liquid bars exist and
     the underlying satisfies `Close > SMA(252)`. Zero synthetic history.
   - Immediate fundamental exit (1x & 2x): `TTM FCF <= 0`, `TTM EBIT <= 0`,
     `ROIC <= 0`, `Owner Return <= 0`, or simultaneous
     `rev_growth <= 0 AND op_income_growth <= 0`.
   - 1x stocks are held strictly as tax-deferred Fundamental Holds (no price-noise
     churn that destroys compounding via premature 25% Israeli capital gains tax).
   - 2x ETFs de-leverage immediately when `Close < SMA(252)` to prevent 2x daily
     volatility decay in sustained downtrends.
   - Concentration trim: only if one position exceeds half of the active sleeve
     (`weight > max_total_exposure / 2.0`), trim back to `slot_budget`.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any

import numpy as np
import pandas as pd

from strategies._common import (
    NON_EQUITY_EXCLUSIONS,
    SINGLE_STOCK_LEVERAGED_ETFS,
    extract_split_events,
    get_leveraged_etf,
    is_above_sma,
    resolve_bool_override,
    resolve_cash_sweep_ticker,
    resolve_float_override,
    resolve_int_override,
    rolling_median,
    split_mult_after,
    spy_return_at,
)
from strategies._sec_fundamentals import (
    FundamentalTimeline,
    get_fundamental_timeline,
    prefetch_fundamental_timelines,
)
from strategies.base import BaseStrategy, BaseStrategyConfig
from time_utils import day_i64_to_str, prepare_ohlcv_df, series_to_day_i64, to_day_i64, to_naive_market_ts

TRADING_YEAR_BARS = 252


@dataclass(frozen=True)
class QqqAlphaConfig(BaseStrategyConfig):
    timeframe: str = "daily"
    # Base execution hygiene (inherits BaseStrategyConfig defaults: min_price=5.0, min_dollar_vol=3M)
    finviz_min_avg_vol: str = "Over 500K"
    finviz_min_price: str = "Over $5"
    finviz_min_market_cap: str = ""

    # User constraints & mathematical majority core (QQQ >= 50%)
    max_positions: int = 5
    max_total_exposure: float = 0.50
    cash_sweep_ticker: str | None = "QQQ"
    min_cash_sweep_usd: float = 0.0

    # Exact 1-trading-year lookback for entry uptrend & 2x ETF de-leverage guard
    lookback_bars: int = TRADING_YEAR_BARS

    # Real 2x single-stock ETF execution (zero synthetic history)
    use_leveraged_etfs: bool = True
    min_lev_etf_dollar_vol: float = 1_000_000.0
    daily_checkpoints: bool = False

    excluded_sectors: frozenset[str] = frozenset({
        "real estate",
        "financial services",
        "financials",
        "financial",
        "finance",
        "utilities",
        "public utilities",
    })

    @property
    def slot_budget(self) -> float:
        return self.max_total_exposure / max(1, int(self.max_positions))

    @property
    def drift_trim_trigger(self) -> float:
        # One stock exceeding half of the entire active sleeve
        return self.max_total_exposure / 2.0


def _qqq_bench_as_of(
    qqq_dates_d: np.ndarray | None,
    qqq_closes: np.ndarray | None,
    target_day_i64: int,
    lookback: int = TRADING_YEAR_BARS,
) -> tuple[float | None, float | None]:
    """
    Return causal `(qqq_cagr, qqq_ret_1y)` for `QQQ` as of `target_day_i64`.
    Uses full-cycle available `QQQ` history (`>= 2 * lookback` bars) for `qqq_cagr`,
    falling back to trailing 1-year return on shorter histories.
    """
    if qqq_dates_d is None or qqq_closes is None or len(qqq_closes) <= lookback:
        return None, None
    end_idx = int(np.searchsorted(qqq_dates_d, target_day_i64, side="right")) - 1
    if end_idx < lookback:
        return None, None
    ret_1y_raw = spy_return_at(qqq_dates_d, qqq_closes, target_day_i64, lookback)
    ret_1y = float(ret_1y_raw) if (ret_1y_raw is not None and np.isfinite(ret_1y_raw)) else None

    bars_avail = end_idx + 1
    if bars_avail >= 2 * lookback:
        end_px = float(qqq_closes[end_idx])
        if np.isfinite(end_px) and end_px > 0.0:
            sub = qqq_closes[:end_idx + 1]
            valid_idx = np.flatnonzero(np.isfinite(sub) & (sub > 0.0))
            if len(valid_idx) >= 2 * lookback:
                first_idx = int(valid_idx[0])
                start_px = float(sub[first_idx])
                span_bars = end_idx - first_idx
                if span_bars >= lookback:
                    years = span_bars / float(lookback)
                    cagr = float((end_px / start_px) ** (1.0 / years) - 1.0)
                    if np.isfinite(cagr):
                        return cagr, ret_1y
    return ret_1y, ret_1y


def compute_adaptive_allocation_pct(
    slot_budget: float,
    owner_return: float | None,
    qqq_bench: float | None,
) -> float:
    """
    Parameter-free adaptive allocation inside `slot_budget`:
      - `edge_ratio = 1.0` if `qqq_bench <= 0`, else `(owner_return - qqq_bench) / owner_return`
      - `alloc_pct = slot_budget * edge_ratio`
    Returns `0.0` when expected fundamental return does not strictly exceed `QQQ`.
    """
    if slot_budget <= 0.0:
        return 0.0
    if owner_return is None or qqq_bench is None:
        return round(float(slot_budget), 4)
    if not (np.isfinite(owner_return) and np.isfinite(qqq_bench)):
        return round(float(slot_budget), 4)
    if owner_return <= qqq_bench or owner_return <= 0.0:
        return 0.0
    edge_ratio = 1.0 if qqq_bench <= 0.0 else (owner_return - qqq_bench) / owner_return
    return round(float(slot_budget * edge_ratio), 4)


def score_qqq_alpha(
    snap: dict[str, float] | None,
    price: float,
    sector: str,
    cfg: QqqAlphaConfig,
    share_split_mult: float = 1.0,
    above_sma: bool | None = None,
    qqq_bench: float | None = None,
    ret_qqq: float | None = None,
) -> dict[str, Any]:
    """
    Evaluate a causal SEC EDGAR snapshot against accounting/durability sign checks
    and corporate-finance return identities vs `QQQ`'s causal CAGR. Zero arbitrary
    thresholds, zero hand-picked weights, and zero clamping.
    """
    sec_norm = str(sector or "").strip().lower()
    if sec_norm in cfg.excluded_sectors:
        return {"qualified": False, "hold_ok": False, "score_100": 0.0, "exit_reason": "QQQ_ALPHA_EXCLUDED_SECTOR"}

    if snap is None or not np.isfinite(price) or price <= 0.0:
        return {"qualified": False, "hold_ok": False, "score_100": 0.0, "exit_reason": "QQQ_ALPHA_NO_FILING"}

    sec_flag = int(round(float(snap.get("sec_sector_flag", 0.0))))
    if sec_flag in (1, 2, 3):
        return {"qualified": False, "hold_ok": False, "score_100": 0.0, "exit_reason": "QQQ_ALPHA_EXCLUDED_SECTOR"}

    if float(snap.get("has_capex_data", 1.0)) == 0.0:
        return {"qualified": False, "hold_ok": False, "score_100": 0.0, "exit_reason": "QQQ_ALPHA_MISSING_CAPEX"}

    ttm_rev = float(snap.get("ttm_revenue", float("nan")))
    ttm_op = float(snap.get("ttm_op_income", float("nan")))
    ttm_fcf = float(snap.get("ttm_fcf", float("nan")))
    prev_fcf = float(snap.get("prev_ttm_fcf", float("nan")))
    roic = float(snap.get("roic", float("nan")))
    avg_5y_roic = float(snap.get("avg_5y_fcf_roic", float("nan")))
    consec_pos_fcf = float(snap.get("consec_pos_fcf_years", float("nan")))
    rev_g = float(snap.get("rev_growth", float("nan")))
    op_g = float(snap.get("op_income_growth", float("nan")))
    total_cash = float(snap.get("total_cash", 0.0))
    total_debt = float(snap.get("total_debt", 0.0))
    shares = float(snap.get("diluted_shares", float("nan")))
    dilution = float(snap.get("share_dilution_yoy", float("nan")))

    if not np.isfinite(total_cash):
        total_cash = 0.0
    if not np.isfinite(total_debt):
        total_debt = 0.0

    mkt_cap = float("nan")
    ev = float("nan")
    fcf_yield = float("nan")
    ebit_yield = float("nan")
    shareholder_yield = float("nan")
    eff_mult = float(share_split_mult) if (np.isfinite(share_split_mult) and share_split_mult > 0.0) else 1.0
    if np.isfinite(shares) and shares > 0.0:
        mkt_cap = float(price) * (shares * eff_mult)
        ev = mkt_cap + total_debt - total_cash
        if ev > 0.0:
            if np.isfinite(ttm_fcf):
                fcf_yield = ttm_fcf / ev
                shareholder_yield = (fcf_yield - dilution) if np.isfinite(dilution) else fcf_yield
            if np.isfinite(ttm_op):
                ebit_yield = ttm_op / ev

    # --- Fundamental Identity Calculations (Zero Weights, Zero Clamps) ---
    growth_terms: list[float] = []
    if np.isfinite(rev_g):
        growth_terms.append(rev_g)
    if np.isfinite(op_g):
        growth_terms.append(op_g)
    if np.isfinite(ttm_fcf) and np.isfinite(prev_fcf) and prev_fcf > 0.0:
        growth_terms.append((ttm_fcf / prev_fcf) - 1.0)
    median_growth = float(np.median(growth_terms)) if growth_terms else float("nan")

    if np.isfinite(roic) and np.isfinite(avg_5y_roic):
        durable_roic = float(min(roic, avg_5y_roic))
    elif np.isfinite(roic):
        durable_roic = float(roic)
    elif np.isfinite(avg_5y_roic):
        durable_roic = float(avg_5y_roic)
    else:
        durable_roic = float("nan")

    if np.isfinite(median_growth) and np.isfinite(durable_roic):
        sustainable_growth = float(min(median_growth, durable_roic))
    elif np.isfinite(durable_roic):
        sustainable_growth = float(durable_roic)
    else:
        sustainable_growth = float("nan")

    owner_return = (
        float(shareholder_yield + sustainable_growth)
        if (np.isfinite(shareholder_yield) and np.isfinite(sustainable_growth))
        else float("nan")
    )

    def _fail_hold(reason: str) -> dict[str, Any]:
        return {
            "qualified": False,
            "hold_ok": False,
            "score_100": 0.0,
            "roic": roic,
            "durable_roic": durable_roic,
            "fcf_yield": fcf_yield,
            "ebit_yield": ebit_yield,
            "shareholder_yield": shareholder_yield,
            "median_growth": median_growth,
            "sustainable_growth": sustainable_growth,
            "owner_return": owner_return,
            "exit_reason": reason,
        }

    # --- Exact Accounting Sign Checks (Exit & Entry) ---
    if not (np.isfinite(ttm_fcf) and ttm_fcf > 0.0 and np.isfinite(ttm_op) and ttm_op > 0.0):
        return _fail_hold("QQQ_ALPHA_NON_POSITIVE_CASH_OR_EBIT")

    if np.isfinite(roic) and roic <= 0.0:
        return _fail_hold("QQQ_ALPHA_NON_POSITIVE_ROIC")

    if np.isfinite(owner_return) and owner_return <= 0.0:
        return _fail_hold("QQQ_ALPHA_NON_POSITIVE_OWNER_RETURN")

    if np.isfinite(rev_g) and np.isfinite(op_g) and rev_g <= 0.0 and op_g <= 0.0:
        return _fail_hold("QQQ_ALPHA_FUNDAMENTAL_CONTRACTION")

    # --- Entry Qualifications (Multi-Year Durability + QQQ CAGR Hurdle) ---
    rev_ok = np.isfinite(ttm_rev) and ttm_rev > 0.0
    roic_ok = np.isfinite(roic) and roic > 0.0 and np.isfinite(durable_roic) and durable_roic > 0.0
    owner_ok = np.isfinite(owner_return) and owner_return > 0.0
    prev_fcf_ok = (not np.isfinite(prev_fcf)) or (prev_fcf > 0.0)
    roic_5y_ok = (not np.isfinite(avg_5y_roic)) or (avg_5y_roic > 0.0)
    streak_ok = (not np.isfinite(consec_pos_fcf)) or (consec_pos_fcf > 0.0)
    rev_g_ok = (not np.isfinite(rev_g)) or (rev_g > 0.0)
    op_g_ok = (not np.isfinite(op_g)) or (op_g > 0.0)
    trend_ok = above_sma is not False

    bench_val = float(qqq_bench) if (qqq_bench is not None and np.isfinite(qqq_bench)) else float("nan")
    if np.isfinite(bench_val) and bench_val > 0.0:
        roic_beats_qqq = np.isfinite(durable_roic) and durable_roic > bench_val
        return_beats_qqq = np.isfinite(owner_return) and owner_return > bench_val
        edge_ratio = ((owner_return - bench_val) / owner_return) if (return_beats_qqq and owner_return > 0.0) else 0.0
    elif np.isfinite(bench_val):
        roic_beats_qqq = np.isfinite(durable_roic) and durable_roic > 0.0
        return_beats_qqq = np.isfinite(owner_return) and owner_return > 0.0
        edge_ratio = 1.0 if return_beats_qqq else 0.0
    else:
        roic_beats_qqq = True
        return_beats_qqq = True
        edge_ratio = float("nan")

    qualified = bool(
        rev_ok
        and roic_ok
        and owner_ok
        and prev_fcf_ok
        and roic_5y_ok
        and streak_ok
        and rev_g_ok
        and op_g_ok
        and trend_ok
        and roic_beats_qqq
        and return_beats_qqq
    )
    score_100 = round(edge_ratio * 100.0, 2) if np.isfinite(edge_ratio) else (100.0 if qualified else 0.0)

    return {
        "qualified": qualified,
        "hold_ok": True,
        "score_100": score_100,
        "roic": float(roic) if np.isfinite(roic) else float("nan"),
        "durable_roic": float(durable_roic) if np.isfinite(durable_roic) else float("nan"),
        "fcf_yield": float(fcf_yield) if np.isfinite(fcf_yield) else float("nan"),
        "ebit_yield": float(ebit_yield) if np.isfinite(ebit_yield) else float("nan"),
        "shareholder_yield": float(shareholder_yield) if np.isfinite(shareholder_yield) else float("nan"),
        "median_growth": float(median_growth) if np.isfinite(median_growth) else float("nan"),
        "sustainable_growth": float(sustainable_growth) if np.isfinite(sustainable_growth) else float("nan"),
        "owner_return": float(owner_return) if np.isfinite(owner_return) else float("nan"),
        "qqq_bench": bench_val,
        "ret_qqq": float(ret_qqq) if (ret_qqq is not None and np.isfinite(ret_qqq)) else float("nan"),
        "edge_ratio": edge_ratio,
        "market_cap": float(mkt_cap) if np.isfinite(mkt_cap) else float("nan"),
        "filed_d": float(snap.get("filed_d", 0.0)),
        "exit_reason": "",
    }


class QqqAlphaStrategy(BaseStrategy):
    """Fundamental compounding QQQ-core strategy (`qqq_alpha`, Daily 1D) with zero tuned magic constants."""

    name = "qqq_alpha"
    timeframe = "daily"
    universe_scope = "all"
    description = (
        "QQQ Alpha (Fundamental Compounding): 100% QQQ default core (>=50% preserved via max 50% "
        "exposure and max 5 picks); rotates only into durable positive-FCF/EBIT/ROIC/owner-yield "
        "growers whose durable ROIC and sustainable owner return beat QQQ's causal CAGR above "
        "SMA(252), ranked directly by unified owner return (%/yr); tax-deferred Fundamental Hold "
        "on 1x and real 2x ETFs de-leveraged below SMA(252)"
    )

    def __init__(self) -> None:
        self._sector_map: dict[str, str] = {}
        self._sec_cache: dict[str, FundamentalTimeline | None] = {}
        self._sec_lock = threading.Lock()
        self._ref_bars: dict[str, pd.DataFrame] = {}
        self._qqq_dates_d: np.ndarray | None = None
        self._qqq_closes: np.ndarray | None = None
        self._ref_lock = threading.Lock()

    def prepare_config(
        self,
        timeframe: str | None = None,
        max_tickers: int | None = None,
    ) -> QqqAlphaConfig:
        self.enforce_timeframe(timeframe)
        base = BaseStrategyConfig.from_env(timeframe=self.timeframe)
        mt = max_tickers if max_tickers is not None else base.max_tickers
        max_pos = resolve_int_override("QQQ_ALPHA_MAX_POSITIONS", 5, lo=1, hi=20)
        max_exp = resolve_float_override("QQQ_ALPHA_MAX_EXPOSURE", 0.50, lo=0.0, hi=1.0)
        return QqqAlphaConfig(
            timeframe=self.timeframe,
            min_price=base.min_price,
            min_dollar_vol=base.min_dollar_vol,
            use_adjusted_data=base.use_adjusted_data,
            max_tickers=mt,
            history_calendar_days=base.history_calendar_days,
            yf_max_workers=base.yf_max_workers,
            yf_retries=base.yf_retries,
            yf_backoff_seconds=base.yf_backoff_seconds,
            yf_batch_size=base.yf_batch_size,
            eval_max_workers=base.eval_max_workers,
            request_sleep=base.request_sleep,
            rs_benchmark=base.rs_benchmark,
            max_positions=max_pos,
            max_total_exposure=max_exp,
            cash_sweep_ticker=resolve_cash_sweep_ticker("QQQ"),
            min_cash_sweep_usd=resolve_float_override("MIN_CASH_SWEEP_USD", 0.0, lo=0.0, hi=100_000.0),
            use_leveraged_etfs=resolve_bool_override("USE_LEVERAGED_ETFS", True),
            min_lev_etf_dollar_vol=resolve_float_override("LEV_ETF_MIN_DOLLAR_VOL", 1_000_000.0, lo=0.0, hi=1e9),
        )

    def max_positions(self, cfg: Any) -> int:
        return int(getattr(cfg, "max_positions", 5))

    def max_total_exposure(self, cfg: Any) -> float:
        return float(getattr(cfg, "max_total_exposure", 0.50))

    def max_position_weight(self, cfg: Any) -> float:
        max_exp = self.max_total_exposure(cfg)
        max_pos = max(1, self.max_positions(cfg))
        return max_exp / max_pos

    def cash_sweep_ticker(self, cfg: Any) -> str | None:
        return getattr(cfg, "cash_sweep_ticker", "QQQ")

    def min_cash_sweep_usd(self, cfg: Any) -> float:
        return float(getattr(cfg, "min_cash_sweep_usd", 0.0))

    def entry_notional_pct(self, cand: dict[str, Any], cfg: Any) -> float | None:
        slot_budget = self.max_position_weight(cfg)
        return compute_adaptive_allocation_pct(
            slot_budget=slot_budget,
            owner_return=cand.get("owner_return"),
            qqq_bench=cand.get("qqq_bench"),
        )

    def accept_candidate(self, cand: dict[str, Any], cfg: Any) -> tuple[bool, str]:
        if cand.get("above_sma") is False:
            return False, "below SMA(252) (keep in QQQ core)"
        bench = cand.get("qqq_bench")
        d_roic = cand.get("durable_roic")
        o_ret = cand.get("owner_return")
        if bench is not None and np.isfinite(float(bench)) and float(bench) > 0.0:
            b = float(bench)
            if d_roic is not None and np.isfinite(float(d_roic)) and float(d_roic) <= b:
                return False, "durable ROIC <= QQQ CAGR (keep in QQQ core)"
            if o_ret is not None and np.isfinite(float(o_ret)) and float(o_ret) <= b:
                return False, "owner return <= QQQ CAGR (keep in QQQ core)"
        return True, ""

    def min_history_bars(self, cfg: Any) -> int:
        return int(getattr(cfg, "lookback_bars", TRADING_YEAR_BARS)) + 1

    def extra_reference_tickers(self, cfg: Any) -> list[str]:
        if not bool(getattr(cfg, "use_leveraged_etfs", True)):
            return []
        return sorted(set(SINGLE_STOCK_LEVERAGED_ETFS.values()))

    def set_reference_data(self, ref_bars: dict[str, pd.DataFrame], cfg: Any = None) -> None:
        if not ref_bars:
            return
        with self._ref_lock:
            for tk, df in ref_bars.items():
                if df is not None and not df.empty:
                    self._ref_bars[str(tk).upper().strip()] = df

    def get_reference_bars(self, ticker: str) -> pd.DataFrame | None:
        with self._ref_lock:
            return self._ref_bars.get(str(ticker or "").upper().strip())

    def set_qqq_data(self, qqq_bars: pd.DataFrame | None) -> None:
        with self._ref_lock:
            if qqq_bars is None or qqq_bars.empty or "Close" not in qqq_bars.columns or "Date" not in qqq_bars.columns:
                self._qqq_dates_d = None
                self._qqq_closes = None
                return
            self._qqq_dates_d = series_to_day_i64(qqq_bars["Date"])
            self._qqq_closes = qqq_bars["Close"].to_numpy(dtype=float)

    def _qqq_snapshot(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        with self._ref_lock:
            return self._qqq_dates_d, self._qqq_closes

    def min_leveraged_etf_dollar_vol(self, cfg: Any) -> float:
        return float(getattr(cfg, "min_lev_etf_dollar_vol", 1_000_000.0))

    def leveraged_etf_for_candidate(self, cand: dict[str, Any], cfg: Any) -> str | None:
        if not bool(getattr(cfg, "use_leveraged_etfs", True)):
            return None
        if cand.get("above_sma") is False:
            return None
        return get_leveraged_etf(str(cand.get("ticker", "")))

    def prepare_universe_metadata(
        self,
        tickers: list[str],
        as_of_day: pd.Timestamp,
        cfg: Any = None,
        sector_map: dict[str, str] | None = None,
    ) -> None:
        if sector_map:
            self._sector_map = {str(k).upper().strip(): str(v) for k, v in sector_map.items()}
        if tickers:
            loaded = prefetch_fundamental_timelines(tickers, max_workers=6)
            with self._sec_lock:
                self._sec_cache.update(loaded)

    def prefetch_backtest_data(
        self,
        tickers: list[str],
        start_ts: pd.Timestamp,
        end_ts: pd.Timestamp,
        cfg: Any,
    ) -> None:
        if not tickers:
            return
        loaded = prefetch_fundamental_timelines(tickers, max_workers=6)
        with self._sec_lock:
            self._sec_cache.update(loaded)

    def set_fundamental_data(self, records_by_ticker: dict[str, list[dict[str, Any]]]) -> None:
        """Inject synthetic point-in-time SEC timelines for deterministic unit tests."""
        with self._sec_lock:
            for tk, recs in records_by_ticker.items():
                key = str(tk).upper().strip().replace(".", "-")
                self._sec_cache[key] = FundamentalTimeline.from_synthetic_records(recs)

    def _get_timeline(self, ticker: str) -> FundamentalTimeline | None:
        tk = str(ticker).upper().strip().replace(".", "-")
        if not tk:
            return None
        with self._sec_lock:
            if tk in self._sec_cache:
                return self._sec_cache[tk]
        tl = get_fundamental_timeline(tk)
        with self._sec_lock:
            self._sec_cache[tk] = tl
        return tl

    def rank_key(self, cand: dict[str, Any]) -> tuple[Any, ...]:
        o_ret = float(cand.get("owner_return", float("nan")))
        d_roic = float(cand.get("durable_roic", cand.get("roic", float("nan"))))
        sh_y = float(cand.get("shareholder_yield", float("nan")))
        return (
            -o_ret if np.isfinite(o_ret) else 1e9,
            -d_roic if np.isfinite(d_roic) else 1e9,
            -sh_y if np.isfinite(sh_y) else 1e9,
            str(cand.get("ticker", "")),
        )

    def rank_candidates(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Rank directly by unified `owner_return` (`%/yr`), zero weights or ordinal distortion."""
        return sorted(candidates, key=self.rank_key)

    def initial_stop_price(self, cand: dict[str, Any]) -> float:
        return 0.0

    def init_position_fields(self, cand: dict[str, Any], session_str: str) -> dict[str, Any]:
        fields = super().init_position_fields(cand, session_str)
        roic = float(cand.get("roic", float("nan")))
        d_roic = float(cand.get("durable_roic", float("nan")))
        fcf_y = float(cand.get("fcf_yield", float("nan")))
        ebit_y = float(cand.get("ebit_yield", float("nan")))
        sh_y = float(cand.get("shareholder_yield", float("nan")))
        sus_g = float(cand.get("sustainable_growth", float("nan")))
        o_ret = float(cand.get("owner_return", float("nan")))
        q_bench = float(cand.get("qqq_bench", float("nan")))
        fields.update({
            "qqq_alpha_score": round(float(cand.get("qqq_alpha_score", cand.get("conviction", 0.0))), 2),
            "roic_pct": round(roic * 100.0, 2) if np.isfinite(roic) else None,
            "durable_roic_pct": round(d_roic * 100.0, 2) if np.isfinite(d_roic) else None,
            "fcf_yield_pct": round(fcf_y * 100.0, 2) if np.isfinite(fcf_y) else None,
            "ebit_yield_pct": round(ebit_y * 100.0, 2) if np.isfinite(ebit_y) else None,
            "shareholder_yield_pct": round(sh_y * 100.0, 2) if np.isfinite(sh_y) else None,
            "sustainable_growth_pct": round(sus_g * 100.0, 2) if np.isfinite(sus_g) else None,
            "owner_return_pct": round(o_ret * 100.0, 2) if np.isfinite(o_ret) else None,
            "qqq_cagr_pct": round(q_bench * 100.0, 2) if np.isfinite(q_bench) else None,
            "last_checked_filed_d": int(cand.get("filed_d", 0)),
        })
        return fields

    def precompute_history(
        self,
        df: pd.DataFrame,
        as_of_day: pd.Timestamp,
        cfg: Any,
    ) -> dict[str, Any] | None:
        if df is None or df.empty:
            return None
        acfg = cfg if isinstance(cfg, QqqAlphaConfig) else self.prepare_config()
        tk = str(df.attrs.get("ticker", "")).upper().strip()
        if tk in NON_EQUITY_EXCLUSIONS:
            return None
        work = prepare_ohlcv_df(df, as_of_day)
        min_bars = self.min_history_bars(acfg)
        if len(work) < min_bars:
            return None

        arrays = work.attrs["_ohlc_arrays"]
        closes = arrays["close"]
        vols = arrays["volume"]
        dates_d = series_to_day_i64(work["Date"])
        dates_ts = pd.DatetimeIndex(work["Date"])
        split_events = extract_split_events(dates_d, arrays.get("splits"))

        dv = closes * vols
        if float(np.max(dv)) < self.min_dollar_vol(acfg):
            return None
        med_dv20 = rolling_median(dv, 20)

        breakouts: dict[int, bool] = {}
        start_idx = max(19, min_bars - 1)
        for i in range(start_idx, len(dates_ts)):
            if vols[i] <= 0.0 or closes[i] <= 0.0:
                continue
            if float(closes[i]) * split_mult_after(split_events, int(dates_d[i])) < acfg.min_price:
                continue
            cur_ts = dates_ts[i]
            prev_ts = dates_ts[i - 1]
            if not (acfg.daily_checkpoints or cur_ts.weekday() == 4 or cur_ts.month != prev_ts.month or i == start_idx):
                continue
            c20 = closes[i - 19:i + 1]
            v20 = vols[i - 19:i + 1]
            if float(np.mean(c20 * v20)) >= acfg.min_dollar_vol and np.isfinite(med_dv20[i]):
                breakouts[i] = True

        return {
            "work": work,
            "arrays": arrays,
            "dates_d": dates_d,
            "med_dv20": med_dv20,
            "split_events": split_events,
            "breakouts": breakouts,
            "ticker": tk,
        }

    def _build_candidate(
        self,
        tk: str,
        s_closes: np.ndarray,
        s_dates: np.ndarray,
        day_i64: int,
        date_str: str,
        close_now: float,
        vol_now: float,
        dollar_vol: float,
        split_events: list[tuple[int, float]],
        acfg: QqqAlphaConfig,
        sector: str,
        sector_rs_pct: float | None,
    ) -> dict[str, Any] | None:
        tl = self._get_timeline(tk) if tk else None
        snap = tl.as_of(day_i64) if tl is not None else None
        if snap is None:
            return None
        lb = int(acfg.lookback_bars)
        q_dates, q_closes = self._qqq_snapshot()
        above_sma = is_above_sma(s_closes, lb)
        qqq_bench, ret_qqq = _qqq_bench_as_of(q_dates, q_closes, day_i64, lb)
        sec_split_mult = split_mult_after(split_events, int(round(float(snap.get("filed_d", 0.0)))))
        sc = score_qqq_alpha(
            snap=snap,
            price=close_now,
            sector=sector,
            cfg=acfg,
            share_split_mult=sec_split_mult,
            above_sma=above_sma,
            qqq_bench=qqq_bench,
            ret_qqq=ret_qqq,
        )
        if not sc["qualified"]:
            return None
        o_ret = float(sc["owner_return"])
        sh_y = float(sc["shareholder_yield"])
        return {
            "date": date_str,
            "close": round(close_now, 4),
            "volume": vol_now,
            "dollar_volume": round(dollar_vol, 2),
            "initial_stop": 0.0,
            "consol_low": round(close_now * 0.50, 4),
            "consol_high": round(close_now, 4),
            "conviction": float(sc["score_100"]),
            "potential": round((o_ret if np.isfinite(o_ret) else 0.0) * 100.0, 2),
            "headroom_r": round(sh_y * 100.0, 2) if np.isfinite(sh_y) else 0.0,
            "sector": sector or "QQQ Alpha",
            "sector_rs_pct": sector_rs_pct,
            "is_recovery_base": False,
            "cleanliness_score": float(sc["score_100"]),
            "qqq_alpha_score": float(sc["score_100"]),
            "roic": float(sc["roic"]),
            "durable_roic": float(sc["durable_roic"]),
            "fcf_yield": float(sc["fcf_yield"]),
            "ebit_yield": float(sc["ebit_yield"]),
            "shareholder_yield": sh_y,
            "median_growth": float(sc["median_growth"]),
            "sustainable_growth": float(sc["sustainable_growth"]),
            "owner_return": o_ret,
            "qqq_bench": float(sc["qqq_bench"]),
            "ret_qqq": float(sc["ret_qqq"]),
            "above_sma": above_sma,
            "filed_d": int(round(float(sc.get("filed_d", 0.0)))),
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
        acfg = cfg if isinstance(cfg, QqqAlphaConfig) else self.prepare_config()
        if bar_idx + 1 < self.min_history_bars(acfg) or bar_idx < 19:
            return None
        tk = str(precomp.get("ticker", "")).upper().strip()
        if tk in NON_EQUITY_EXCLUSIONS:
            return None
        arrays = precomp["arrays"]
        close_now = float(arrays["close"][bar_idx])
        vol_now = float(arrays["volume"][bar_idx])
        day_i64 = int(precomp["dates_d"][bar_idx])
        split_events = precomp.get("split_events") or []
        if not np.isfinite(close_now) or close_now * split_mult_after(split_events, day_i64) < acfg.min_price or vol_now <= 0.0:
            return None
        c20 = arrays["close"][bar_idx - 19:bar_idx + 1]
        v20 = arrays["volume"][bar_idx - 19:bar_idx + 1]
        dollar_vol = float(np.mean(c20 * v20))
        if dollar_vol < acfg.min_dollar_vol:
            return None
        return self._build_candidate(
            tk=tk,
            s_closes=arrays["close"][:bar_idx + 1],
            s_dates=precomp["dates_d"][:bar_idx + 1],
            day_i64=day_i64,
            date_str=day_i64_to_str(day_i64),
            close_now=close_now,
            vol_now=vol_now,
            dollar_vol=dollar_vol,
            split_events=split_events,
            acfg=acfg,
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
        acfg = cfg if isinstance(cfg, QqqAlphaConfig) else self.prepare_config()
        if df is None or df.empty:
            return {"date": None}
        tk = str(df.attrs.get("ticker", "")).upper().strip()
        if tk in NON_EQUITY_EXCLUSIONS:
            return {"date": None}
        work = df if pre_cleaned else prepare_ohlcv_df(df, as_of_day)
        if len(work) < self.min_history_bars(acfg):
            return {"date": None}
        arrays = work.attrs.get("_ohlc_arrays")
        dates_d = series_to_day_i64(work["Date"])
        if arrays is None:
            closes = work["Close"].to_numpy(dtype=float)
            vols = work["Volume"].to_numpy(dtype=float)
            splits_arr = np.nan_to_num(work["Stock Splits"].to_numpy(dtype=float), nan=0.0) if "Stock Splits" in work.columns else None
        else:
            closes = arrays["close"]
            vols = arrays["volume"]
            splits_arr = arrays.get("splits")
        split_events = extract_split_events(dates_d, splits_arr)
        bar_ts = to_naive_market_ts(work["Date"].iloc[-1])
        day_i64 = to_day_i64(bar_ts)
        close_now = float(closes[-1])
        vol_now = float(vols[-1])
        if not np.isfinite(close_now) or close_now * split_mult_after(split_events, day_i64) < acfg.min_price or vol_now <= 0.0:
            return {"date": None}
        c20 = closes[max(0, len(closes) - 20):]
        v20 = vols[max(0, len(vols) - 20):]
        dollar_vol = float(np.mean(c20 * v20))
        if dollar_vol < acfg.min_dollar_vol:
            return {"date": None}
        cand = self._build_candidate(
            tk=tk,
            s_closes=closes,
            s_dates=dates_d,
            day_i64=day_i64,
            date_str=bar_ts.strftime("%Y-%m-%d"),
            close_now=close_now,
            vol_now=vol_now,
            dollar_vol=dollar_vol,
            split_events=split_events,
            acfg=acfg,
            sector=sector,
            sector_rs_pct=sector_rs_pct,
        )
        return cand if cand is not None else {"date": None}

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
        acfg = cfg if isinstance(cfg, QqqAlphaConfig) else self.prepare_config()
        ts = to_naive_market_ts(as_of_day)
        day_i64 = to_day_i64(ts)
        is_lev = bool(pos.get("is_leveraged_etf", False))
        tk = str(pos.get("underlying_ticker") or pos.get("ticker", "")).upper().strip()

        pos_mark_price = float(pos.get("current_price") or pos.get("entry_price") or 0.0)
        underlying_price = pos_mark_price
        split_events: list[tuple[int, float]] = []
        s_closes: np.ndarray | None = None
        if precomputed is not None and "dates_d" in precomputed:
            dates_d = precomputed["dates_d"]
            split_events = precomputed.get("split_events") or []
            bidx = int(np.searchsorted(dates_d, day_i64, side="right")) - 1
            if bidx >= 0:
                s_closes = precomputed["arrays"]["close"][:bidx + 1]
                if int(dates_d[bidx]) == day_i64:
                    underlying_price = float(precomputed["arrays"]["close"][bidx])
                    if not is_lev:
                        pos_mark_price = underlying_price
        elif bars_df is not None and not bars_df.empty:
            s_dates = series_to_day_i64(bars_df["Date"])
            s_closes = bars_df["Close"].to_numpy(dtype=float)
            if len(s_closes) > 0 and np.isfinite(float(s_closes[-1])) and float(s_closes[-1]) > 0.0:
                underlying_price = float(s_closes[-1])
                if not is_lev:
                    pos_mark_price = underlying_price
            if "Stock Splits" in bars_df.columns:
                split_events = extract_split_events(
                    s_dates,
                    np.nan_to_num(bars_df["Stock Splits"].to_numpy(dtype=float), nan=0.0),
                )

        lb = int(acfg.lookback_bars)
        q_dates, q_closes = self._qqq_snapshot()
        above_sma = is_above_sma(s_closes, lb)
        qqq_bench, ret_qqq = _qqq_bench_as_of(q_dates, q_closes, day_i64, lb)

        tl = self._get_timeline(tk) if tk else None
        snap = tl.as_of(day_i64) if tl is not None else None
        sc = None
        if snap is not None:
            sec_split_mult = split_mult_after(split_events, int(round(float(snap.get("filed_d", 0.0)))))
            sector = str(pos.get("sector") or self._sector_map.get(tk, ""))
            sc = score_qqq_alpha(
                snap=snap,
                price=underlying_price,
                sector=sector,
                cfg=acfg,
                share_split_mult=sec_split_mult,
                above_sma=above_sma,
                qqq_bench=qqq_bench,
                ret_qqq=ret_qqq,
            )

        # 1. Exact fundamental deterioration exit (1x & 2x)
        if sc is not None and not sc["hold_ok"]:
            reason = str(sc.get("exit_reason") or "QQQ_ALPHA_FUNDAMENTAL_EXIT")
            return {
                "exit": True,
                "exit_reason": f"LEV_ETF_EXIT ({reason})" if is_lev else reason,
            }

        # 2. De-leverage 2x ETFs below SMA(252) to prevent 2x daily volatility decay
        #    (1x stocks remain tax-deferred Fundamental Holds)
        if is_lev and above_sma is False:
            return {
                "exit": True,
                "exit_reason": "LEV_ETF_TREND_EXIT (below_SMA252)",
            }

        res: dict[str, Any] = {}

        if snap is not None and sc is not None:
            filed_d = int(round(float(snap.get("filed_d", 0.0))))
            if int(pos.get("last_checked_filed_d", -1)) != filed_d:
                res["update_fields"] = {
                    "qqq_alpha_score": round(float(sc["score_100"]), 2),
                    "roic_pct": round(float(sc["roic"]) * 100.0, 2) if np.isfinite(sc["roic"]) else None,
                    "durable_roic_pct": round(float(sc["durable_roic"]) * 100.0, 2) if np.isfinite(sc["durable_roic"]) else None,
                    "fcf_yield_pct": round(float(sc["fcf_yield"]) * 100.0, 2) if np.isfinite(sc["fcf_yield"]) else None,
                    "ebit_yield_pct": round(float(sc["ebit_yield"]) * 100.0, 2) if np.isfinite(sc["ebit_yield"]) else None,
                    "shareholder_yield_pct": round(float(sc["shareholder_yield"]) * 100.0, 2) if np.isfinite(sc["shareholder_yield"]) else None,
                    "sustainable_growth_pct": round(float(sc["sustainable_growth"]) * 100.0, 2) if np.isfinite(sc["sustainable_growth"]) else None,
                    "owner_return_pct": round(float(sc["owner_return"]) * 100.0, 2) if np.isfinite(sc["owner_return"]) else None,
                    "qqq_cagr_pct": round(float(sc["qqq_bench"]) * 100.0, 2) if np.isfinite(sc["qqq_bench"]) else None,
                    "last_checked_filed_d": filed_d,
                }

        # 3. Trim only if a single stock exceeds half of the entire active sleeve
        if portfolio_equity is not None and portfolio_equity > 0.0 and pos_mark_price > 0.0:
            shares = float(pos.get("shares", 0.0))
            weight = (shares * pos_mark_price) / float(portfolio_equity)
            if weight > acfg.drift_trim_trigger:
                trim_pct = round(weight - acfg.slot_budget, 4)
                if trim_pct > 0.0:
                    res["trim_pct"] = trim_pct
                    res["trim_reason"] = (
                        f"QQQ_ALPHA_CONCENTRATION_TRIM ({weight * 100:.1f}% > {acfg.drift_trim_trigger * 100:.1f}%)"
                    )

        return res if res else None
