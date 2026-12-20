"""
Quality-Value Factor Strategy (`quality_value`, Daily 1D)
=========================================================
Pure peer-reviewed, zero-magic-threshold fundamental stock-picking strategy
combining four independent, academically documented equity anomalies on the
point-in-time S&P 500 (`universe_scope = "sp500"`), indexed strictly by SEC
EDGAR XBRL `filed` dates (`filed <= session_date`) with split-adjusted EV:

  1. Gross Profitability (Novy-Marx, 2013):
       `TTM Gross Profit / Total Assets` (higher is better)
  2. Earnings Yield / Acquirer's Multiple (Greenblatt, 2005; Gray & Carlisle, 2012):
       `TTM EBIT / Enterprise Value` (higher is better)
  3. Conservative Asset Growth — FF5 CMA (Fama & French, 2015):
       `-asset_growth_yoy` (lower YoY asset expansion is better)
  4. Operating Cash Accruals (Sloan, 1996):
       `(TTM OCF - TTM Net Income) / Total Assets` (higher cash backing is better)

Accounting sign gates (zero tuned thresholds):
  - Excludes Financials (1), Real Estate (2), and Utilities (3).
  - Requires `has_capex_data == 1`, `TTM Revenue > 0`, `TTM Gross Profit > 0`,
    `TTM EBIT > 0`, `TTM FCF > 0`, `Total Assets > 0`, and `Enterprise Value > 0`.

Cross-sectional ranking & low-turnover Israeli-tax-aware execution:
  - Ranks all qualifying stocks equal-weight across the 4 percentile-ranked
    factor pillars (each pillar 25%, or equal share of available finite pillars).
  - Holds up to 15 equal-weight positions (`max_total_exposure = 1.0`,
    `slot_budget = 6.67%`), parking residual cash in `SPY` (overridable via
    `CASH_SWEEP_TICKER`).
  - No price-noise stop losses (`initial_stop = 0.0`). Exits immediately on
    accounting thesis breaks (non-positive Revenue, Gross Profit, EBIT, FCF,
    Total Assets, missing CapEx, or excluded sector). After 1 full year held
    (`>= 252` bars), exits if both revenue and operating income contract YoY.
  - Trims winners exceeding `2.5 * slot_budget` back to `slot_budget`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from strategies._common import (
    NON_EQUITY_EXCLUSIONS,
    extract_split_events,
    resolve_cash_sweep_ticker,
    resolve_float_override,
    resolve_int_override,
    split_mult_after,
)
from strategies._sec_fundamentals import (
    FundamentalTimeline,
    get_fundamental_timeline,
    prefetch_fundamental_timelines,
)
from strategies.base import BaseStrategy, BaseStrategyConfig
from time_utils import day_i64_to_str, prepare_ohlcv_df, series_to_day_i64, to_day_i64

EXCLUDED_SECTORS = frozenset({
    "financial",
    "financials",
    "financial services",
    "finance",
    "real estate",
    "reit",
    "utilities",
    "utility",
    "public utilities",
})
EXCLUDED_SEC_SECTOR_FLAGS = frozenset({1, 2, 3})  # Financials, REITs, Regulated Utilities
ANNUAL_REVIEW_BARS = 252
CONCENTRATION_TRIM_MULTIPLIER = 2.5


@dataclass(frozen=True)
class QualityValueConfig(BaseStrategyConfig):
    """Configuration for the academic Quality-Value 4-factor strategy."""

    timeframe: str = "daily"
    min_price: float = 5.0
    min_dollar_vol: float = 3_000_000.0
    max_positions: int = 15
    max_total_exposure: float = 1.0
    cash_sweep_ticker: str | None = "SPY"
    annual_review_bars: int = ANNUAL_REVIEW_BARS
    concentration_trim_mult: float = CONCENTRATION_TRIM_MULTIPLIER

    @property
    def slot_budget(self) -> float:
        return float(self.max_total_exposure) / float(max(1, self.max_positions))

    @property
    def min_strategy_bars(self) -> int:
        return 20


def _is_excluded_sector(sector: str, sec_sector_flag: float) -> bool:
    try:
        flag_int = int(round(float(sec_sector_flag)))
    except (TypeError, ValueError):
        flag_int = 0
    if flag_int in EXCLUDED_SEC_SECTOR_FLAGS:
        return True
    sec_norm = str(sector or "").strip().lower()
    if sec_norm in EXCLUDED_SECTORS:
        return True
    return any(tok in sec_norm for tok in ("bank", "insurance", "reit", "real estate", "utility", "utilities"))


def _finite_float(val: Any) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return f if math.isfinite(f) else float("nan")


def _compute_ev(
    snap: dict[str, Any],
    price: float,
    share_split_mult: float = 1.0,
) -> tuple[float, float]:
    """Return `(market_cap, enterprise_value)` using split-adjusted diluted shares."""
    px = _finite_float(price)
    shares = _finite_float(snap.get("diluted_shares"))
    mult = max(1e-9, _finite_float(share_split_mult)) if math.isfinite(_finite_float(share_split_mult)) else 1.0
    if not (math.isfinite(px) and px > 0.0 and math.isfinite(shares) and shares > 0.0):
        return float("nan"), float("nan")
    mkt_cap = px * (shares * mult)
    debt = _finite_float(snap.get("total_debt"))
    cash = _finite_float(snap.get("total_cash"))
    debt = max(0.0, debt) if math.isfinite(debt) else 0.0
    cash = max(0.0, cash) if math.isfinite(cash) else 0.0
    ev = mkt_cap + debt - cash
    return mkt_cap, ev


def score_quality_value(
    snap: dict[str, Any] | None,
    price: float,
    sector: str = "",
    cfg: QualityValueConfig | None = None,
    share_split_mult: float = 1.0,
) -> dict[str, Any]:
    """
    Evaluate a single point-in-time SEC snapshot against strict accounting sign
    gates and compute the 4 peer-reviewed factor inputs:
      - `gross_profitability` (Novy-Marx 2013): Gross Profit / Total Assets
      - `earnings_yield` (Greenblatt 2005 / Acquirer's Multiple): EBIT / EV
      - `conservative_asset_growth` (FF5 CMA 2015): -asset_growth_yoy
      - `cash_accruals_ratio` (Sloan 1996): (OCF - Net Income) / Total Assets
    """
    out: dict[str, Any] = {
        "qualified": False,
        "hold_ok": False,
        "exit_reason": "QV_MISSING_FUNDAMENTALS",
        "gross_profitability": float("nan"),
        "earnings_yield": float("nan"),
        "asset_growth_yoy": float("nan"),
        "conservative_asset_growth": float("nan"),
        "cash_accruals_ratio": float("nan"),
        "fcf_yield": float("nan"),
        "market_cap": float("nan"),
        "enterprise_value": float("nan"),
        "rev_growth": float("nan"),
        "op_income_growth": float("nan"),
    }
    if not snap:
        return out

    sec_flag = _finite_float(snap.get("sec_sector_flag", 0.0))
    if _is_excluded_sector(sector, sec_flag if math.isfinite(sec_flag) else 0.0):
        out["exit_reason"] = "QV_EXCLUDED_SECTOR"
        return out

    has_capex = _finite_float(snap.get("has_capex_data", 1.0))
    if math.isfinite(has_capex) and has_capex <= 0.0:
        out["exit_reason"] = "QV_MISSING_CAPEX"
        return out

    ttm_rev = _finite_float(snap.get("ttm_revenue"))
    ttm_op = _finite_float(snap.get("ttm_op_income"))
    ttm_fcf = _finite_float(snap.get("ttm_fcf"))
    total_assets = _finite_float(snap.get("total_assets"))

    ttm_gp = _finite_float(snap.get("ttm_gross_profit"))
    if not math.isfinite(ttm_gp):
        gm = _finite_float(snap.get("gross_margin"))
        if math.isfinite(gm) and math.isfinite(ttm_rev):
            ttm_gp = gm * ttm_rev

    if not (math.isfinite(ttm_rev) and ttm_rev > 0.0):
        out["exit_reason"] = "QV_NON_POSITIVE_REVENUE"
        return out
    if not (math.isfinite(ttm_gp) and ttm_gp > 0.0):
        out["exit_reason"] = "QV_NON_POSITIVE_GROSS_PROFIT"
        return out
    if not (math.isfinite(ttm_op) and ttm_op > 0.0 and math.isfinite(ttm_fcf) and ttm_fcf > 0.0):
        out["exit_reason"] = "QV_NON_POSITIVE_EBIT_OR_FCF"
        return out
    if not (math.isfinite(total_assets) and total_assets > 0.0):
        out["exit_reason"] = "QV_MISSING_ASSETS"
        return out

    # At this point core accounting durability passes for holding an open position
    gross_prof = _finite_float(snap.get("gross_profitability"))
    if not math.isfinite(gross_prof):
        gross_prof = ttm_gp / total_assets

    asset_g = _finite_float(snap.get("asset_growth_yoy"))
    cons_asset_g = -asset_g if math.isfinite(asset_g) else float("nan")

    cash_accr = _finite_float(snap.get("cash_accruals_ratio"))
    if not math.isfinite(cash_accr):
        ttm_ocf = _finite_float(snap.get("ttm_ocf"))
        ttm_ni = _finite_float(snap.get("ttm_net_income"))
        if math.isfinite(ttm_ocf) and math.isfinite(ttm_ni):
            cash_accr = (ttm_ocf - ttm_ni) / total_assets

    mkt_cap, ev = _compute_ev(snap, price, share_split_mult=share_split_mult)
    rev_g = _finite_float(snap.get("rev_growth"))
    op_g = _finite_float(snap.get("op_income_growth"))

    out.update({
        "hold_ok": True,
        "exit_reason": "",
        "gross_profitability": float(gross_prof),
        "asset_growth_yoy": float(asset_g),
        "conservative_asset_growth": float(cons_asset_g),
        "cash_accruals_ratio": float(cash_accr),
        "market_cap": float(mkt_cap),
        "enterprise_value": float(ev),
        "rev_growth": float(rev_g),
        "op_income_growth": float(op_g),
    })

    if not (math.isfinite(ev) and ev > 0.0):
        out["exit_reason"] = "QV_NON_POSITIVE_EV"
        return out

    ey = ttm_op / ev
    fcf_y = ttm_fcf / ev
    out["earnings_yield"] = float(ey)
    out["fcf_yield"] = float(fcf_y)
    out["qualified"] = True
    return out


def _percentile_ranks(values: list[float]) -> list[float | None]:
    """
    Assign average-tie percentile ranks in `[0.0, 1.0]` (higher value -> higher rank).
    Non-finite values return `None`. A single finite value returns `1.0`.
    """
    finite_idx = [i for i, v in enumerate(values) if math.isfinite(v)]
    out: list[float | None] = [None] * len(values)
    m = len(finite_idx)
    if m == 0:
        return out
    if m == 1:
        out[finite_idx[0]] = 1.0
        return out

    sorted_pairs = sorted((values[i], i) for i in finite_idx)
    pos = 0
    while pos < m:
        end = pos + 1
        while end < m and sorted_pairs[end][0] == sorted_pairs[pos][0]:
            end += 1
        avg_rank = 0.5 * (pos + (end - 1))
        pct = avg_rank / float(m - 1)
        for k in range(pos, end):
            out[sorted_pairs[k][1]] = pct
        pos = end
    return out


def compute_composite_factor_scores(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Compute cross-sectional equal-weight percentile rank across the 4 published
    academic pillars:
      1. `gross_profitability` (Novy-Marx 2013)
      2. `earnings_yield` (Greenblatt 2005 / Acquirer's Multiple)
      3. `conservative_asset_growth` (Fama-French 2015 CMA)
      4. `cash_accruals_ratio` (Sloan 1996)
    Sets `conviction` (`0..100`) and `potential` (`earnings_yield * 100`) on each candidate.
    """
    if not candidates:
        return []
    pillars = (
        "gross_profitability",
        "earnings_yield",
        "conservative_asset_growth",
        "cash_accruals_ratio",
    )
    pillar_ranks = {
        p: _percentile_ranks([_finite_float(c.get(p)) for c in candidates])
        for p in pillars
    }

    scored: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        avail = [r for p in pillars if (r := pillar_ranks[p][idx]) is not None]
        comp = float(sum(avail) / len(avail)) if avail else 0.0
        updated = dict(cand)
        updated["composite_factor_rank"] = round(comp, 6)
        updated["conviction"] = round(comp * 100.0, 2)
        ey = _finite_float(cand.get("earnings_yield"))
        if math.isfinite(ey):
            updated["potential"] = round(ey * 100.0, 2)
        scored.append(updated)

    scored.sort(
        key=lambda c: (
            -float(c.get("composite_factor_rank", 0.0)),
            -_finite_float(c.get("earnings_yield")) if math.isfinite(_finite_float(c.get("earnings_yield"))) else 0.0,
            -_finite_float(c.get("gross_profitability")) if math.isfinite(_finite_float(c.get("gross_profitability"))) else 0.0,
            str(c.get("ticker", "")),
        )
    )
    return scored


class QualityValueStrategy(BaseStrategy):
    """4-pillar academic Quality + Value factor strategy (Novy-Marx, Greenblatt, FF5 CMA, Sloan)."""

    name = "quality_value"
    timeframe = "daily"
    universe_scope = "sp500"
    description = (
        "Academic 4-pillar Quality+Value stock picker on point-in-time S&P 500: "
        "equal-weight cross-sectional rank of Novy-Marx Gross Profitability (GP/Assets), "
        "Greenblatt/Acquirer's Multiple (EBIT/EV), FF5 Conservative Asset Growth (-YoY Assets), "
        "and Sloan Operating Cash Accruals ((OCF-NI)/Assets)."
    )

    def __init__(self) -> None:
        self._timelines: dict[str, FundamentalTimeline | None] = {}
        self._override_mode: bool = False

    def prepare_config(
        self,
        timeframe: str | None = None,
        max_tickers: int | None = None,
    ) -> QualityValueConfig:
        tf = self.enforce_timeframe(timeframe)
        max_pos = resolve_int_override("QUALITY_VALUE_MAX_POSITIONS", 15, lo=1, hi=50)
        max_exp = resolve_float_override("QUALITY_VALUE_MAX_EXPOSURE", 1.0, lo=0.05, hi=1.0)
        sweep = resolve_cash_sweep_ticker(default="SPY")
        return QualityValueConfig(
            timeframe=tf,
            max_tickers=max_tickers,
            max_positions=max_pos,
            max_total_exposure=max_exp,
            cash_sweep_ticker=sweep,
        )

    def set_fundamental_data(self, records_by_ticker: dict[str, list[dict[str, Any]]]) -> None:
        """Inject synthetic/test SEC filing histories without making network requests."""
        self._override_mode = True
        self._timelines = {
            str(tk).upper().strip().replace(".", "-"): FundamentalTimeline.from_synthetic_records(recs)
            for tk, recs in records_by_ticker.items()
        }

    def _get_timeline(self, ticker: str) -> FundamentalTimeline | None:
        tk = str(ticker or "").upper().strip().replace(".", "-")
        if not tk:
            return None
        if tk in self._timelines:
            return self._timelines[tk]
        if self._override_mode:
            return None
        tl = get_fundamental_timeline(tk)
        self._timelines[tk] = tl
        return tl

    def prefetch_backtest_data(
        self,
        tickers: list[str],
        start_ts: pd.Timestamp,
        end_ts: pd.Timestamp,
        cfg: Any,
    ) -> None:
        if self._override_mode:
            return
        clean = [
            str(t).upper().strip().replace(".", "-")
            for t in tickers
            if str(t).upper().strip().replace(".", "-") not in NON_EQUITY_EXCLUSIONS
        ]
        loaded = prefetch_fundamental_timelines(clean)
        self._timelines.update(loaded)

    def max_positions(self, cfg: Any) -> int:
        return int(getattr(cfg, "max_positions", 15))

    def max_total_exposure(self, cfg: Any) -> float:
        return float(getattr(cfg, "max_total_exposure", 1.0))

    def max_position_weight(self, cfg: Any) -> float:
        return float(getattr(cfg, "slot_budget", self.max_total_exposure(cfg) / max(1, self.max_positions(cfg))))

    def cash_sweep_ticker(self, cfg: Any) -> str | None:
        return getattr(cfg, "cash_sweep_ticker", None)

    def min_cash_sweep_usd(self, cfg: Any) -> float:
        return 0.0

    def entry_notional_pct(self, cand: dict[str, Any], cfg: Any) -> float:
        return float(getattr(cfg, "slot_budget", self.max_total_exposure(cfg) / max(1, self.max_positions(cfg))))

    def initial_stop_price(self, cand: dict[str, Any]) -> float:
        # Fundamental hold — no price-noise stop losses triggering unnecessary tax drag
        return 0.0

    def rank_candidates(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return compute_composite_factor_scores(candidates)

    def _build_entry_candidate(
        self,
        ticker: str,
        as_of_d: int,
        session_str: str,
        close_now: float,
        vol_now: float,
        dollar_vol: float,
        split_events: list[tuple[int, float]],
        cfg: Any,
        sector: str,
        sector_rs_pct: float | None,
    ) -> dict[str, Any] | None:
        tk = str(ticker or "").upper().strip().replace(".", "-")
        if not tk or tk in NON_EQUITY_EXCLUSIONS:
            return None
        tl = self._get_timeline(tk)
        if tl is None:
            return None
        snap = tl.as_of(as_of_d)
        if snap is None:
            return None
        filed_d = int(snap.get("filed_d", as_of_d))
        mult = split_mult_after(split_events, filed_d)
        sc = score_quality_value(snap, close_now, sector=sector, cfg=cfg, share_split_mult=mult)
        if not sc["qualified"]:
            return None
        ey = _finite_float(sc["earnings_yield"])
        gp = _finite_float(sc["gross_profitability"])
        return {
            "date": session_str,
            "ticker": tk,
            "close": float(close_now),
            "volume": float(vol_now),
            "dollar_volume": float(dollar_vol),
            "initial_stop": 0.0,
            "consol_low": 0.0,
            "consol_high": float(close_now),
            "conviction": 50.0,  # Overwritten cross-sectionally in rank_candidates()
            "potential": round(ey * 100.0, 2) if math.isfinite(ey) else 0.0,
            "headroom_r": 0.0,
            "sector": sector or "Unknown",
            "sector_rs_pct": sector_rs_pct,
            "is_recovery_base": False,
            "cleanliness_score": round(min(100.0, max(0.0, gp * 100.0)), 1) if math.isfinite(gp) else 0.0,
            "gross_profitability": sc["gross_profitability"],
            "earnings_yield": sc["earnings_yield"],
            "asset_growth_yoy": sc["asset_growth_yoy"],
            "conservative_asset_growth": sc["conservative_asset_growth"],
            "cash_accruals_ratio": sc["cash_accruals_ratio"],
            "fcf_yield": sc["fcf_yield"],
            "filed_d": filed_d,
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
        tk = str(df.attrs.get("ticker") or "").upper().strip()
        if not tk or tk in NON_EQUITY_EXCLUSIONS:
            return {"date": None}
        work = df if pre_cleaned else prepare_ohlcv_df(df, as_of_day)
        if len(work) < self.min_history_bars(cfg):
            return {"date": None}

        arrays = work.attrs.get("_ohlc_arrays")
        if arrays is not None:
            closes = arrays["close"]
            vols = arrays["volume"]
            splits = arrays.get("stock_splits")
        else:
            closes = work["Close"].to_numpy(dtype=float)
            vols = work["Volume"].to_numpy(dtype=float)
            splits = work["Stock Splits"].to_numpy(dtype=float) if "Stock Splits" in work.columns else None

        close_now = float(closes[-1])
        vol_now = float(vols[-1])
        if not (math.isfinite(close_now) and close_now >= self.min_price(cfg) and vol_now > 0.0):
            return {"date": None}
        dvol = float(np.mean(closes[-20:] * vols[-20:]))
        if dvol < self.min_dollar_vol(cfg):
            return {"date": None}

        dates_d = series_to_day_i64(work["Date"])
        as_of_d = int(to_day_i64(as_of_day))
        session_str = day_i64_to_str(int(dates_d[-1]))
        split_events = extract_split_events(dates_d, splits)

        cand = self._build_entry_candidate(
            ticker=tk,
            as_of_d=as_of_d,
            session_str=session_str,
            close_now=close_now,
            vol_now=vol_now,
            dollar_vol=dvol,
            split_events=split_events,
            cfg=cfg,
            sector=sector,
            sector_rs_pct=sector_rs_pct,
        )
        return cand if cand is not None else {"date": None}

    def precompute_history(
        self,
        df: pd.DataFrame,
        as_of_day: pd.Timestamp,
        cfg: Any,
    ) -> dict[str, Any] | None:
        base = super().precompute_history(df, as_of_day, cfg)
        if base is None:
            return None
        tk = str(base.get("ticker") or df.attrs.get("ticker") or "").upper().strip().replace(".", "-")
        if not tk or tk in NON_EQUITY_EXCLUSIONS:
            return None
        arrays = base["arrays"]
        splits = arrays.get("stock_splits")
        if splits is None and "Stock Splits" in base["work"].columns:
            splits = base["work"]["Stock Splits"].to_numpy(dtype=float)
        base["ticker"] = tk
        base["split_events"] = extract_split_events(base["dates_d"], splits)
        return base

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
        if bar_idx + 1 < self.min_history_bars(cfg):
            return None
        tk = str(precomp.get("ticker") or "").upper().strip().replace(".", "-")
        if not tk or tk in NON_EQUITY_EXCLUSIONS:
            return None
        arrays = precomp["arrays"]
        close_now = float(arrays["close"][bar_idx])
        vol_now = float(arrays["volume"][bar_idx])
        if not (math.isfinite(close_now) and close_now >= self.min_price(cfg) and vol_now > 0.0):
            return None
        c20 = arrays["close"][max(0, bar_idx - 19):bar_idx + 1]
        v20 = arrays["volume"][max(0, bar_idx - 19):bar_idx + 1]
        dvol = float(np.mean(c20 * v20))
        if dvol < self.min_dollar_vol(cfg):
            return None

        as_of_d = int(precomp["dates_d"][bar_idx])
        session_str = day_i64_to_str(as_of_d)
        return self._build_entry_candidate(
            ticker=tk,
            as_of_d=as_of_d,
            session_str=session_str,
            close_now=close_now,
            vol_now=vol_now,
            dollar_vol=dvol,
            split_events=precomp.get("split_events") or [],
            cfg=cfg,
            sector=sector,
            sector_rs_pct=sector_rs_pct,
        )

    def init_position_fields(self, cand: dict[str, Any], session_str: str) -> dict[str, Any]:
        fields = super().init_position_fields(cand, session_str)
        fields.update({
            "gross_profitability": round(_finite_float(cand.get("gross_profitability")), 4)
            if math.isfinite(_finite_float(cand.get("gross_profitability"))) else None,
            "earnings_yield": round(_finite_float(cand.get("earnings_yield")), 4)
            if math.isfinite(_finite_float(cand.get("earnings_yield"))) else None,
            "asset_growth_yoy": round(_finite_float(cand.get("asset_growth_yoy")), 4)
            if math.isfinite(_finite_float(cand.get("asset_growth_yoy"))) else None,
            "cash_accruals_ratio": round(_finite_float(cand.get("cash_accruals_ratio")), 4)
            if math.isfinite(_finite_float(cand.get("cash_accruals_ratio"))) else None,
            "last_checked_filed_d": int(cand.get("filed_d", -1)),
        })
        return fields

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
        tk = str(pos.get("ticker") or "").upper().strip().replace(".", "-")
        sector = str(pos.get("sector") or "")
        bars_held = int(pos.get("bars_held", 0))
        as_of_d = int(to_day_i64(as_of_day))
        close_now = _finite_float(pos.get("current_price", 0.0))
        if precomputed is not None and "dates_d" in precomputed and "arrays" in precomputed:
            dates_d = precomputed["dates_d"]
            bar_idx = int(np.searchsorted(dates_d, as_of_d, side="right")) - 1
            if bar_idx >= 0:
                px_arr = _finite_float(precomputed["arrays"]["close"][bar_idx])
                if math.isfinite(px_arr) and px_arr > 0.0:
                    close_now = px_arr
        elif not (math.isfinite(close_now) and close_now > 0.0) and bars_df is not None and not bars_df.empty:
            if "Date" in bars_df.columns:
                sub = bars_df[series_to_day_i64(bars_df["Date"]) <= as_of_d]
                if not sub.empty:
                    close_now = _finite_float(sub["Close"].iloc[-1])
            else:
                close_now = _finite_float(bars_df["Close"].iloc[-1])
        if not math.isfinite(close_now):
            close_now = 0.0

        # 1) Concentration trim back to equal-weight slot budget
        slot_budget = float(getattr(cfg, "slot_budget", 1.0 / max(1, self.max_positions(cfg))))
        trim_mult = float(getattr(cfg, "concentration_trim_mult", CONCENTRATION_TRIM_MULTIPLIER))
        trim_trigger = min(0.95, slot_budget * trim_mult)
        eq = _finite_float(portfolio_equity)
        shares = _finite_float(pos.get("shares", 0.0))
        if math.isfinite(eq) and eq > 0.0 and math.isfinite(shares) and shares > 0.0 and close_now > 0.0:
            cur_weight = (shares * close_now) / eq
            if cur_weight > trim_trigger:
                trim_pct = cur_weight - slot_budget
                if trim_pct > 0.01:
                    return {
                        "trim_pct": round(trim_pct, 4),
                        "trim_reason": f"QV_CONCENTRATION_TRIM ({cur_weight * 100:.1f}%->{slot_budget * 100:.1f}%)",
                    }

        # 2) Fundamental thesis-break & annual contraction review on new SEC filings
        tl = self._get_timeline(tk)
        if tl is None:
            return None
        snap = tl.as_of(as_of_d)
        if snap is None:
            return None
        filed_d = int(snap.get("filed_d", -1))
        prev_filed_d = int(pos.get("last_checked_filed_d", -1))
        if filed_d <= prev_filed_d:
            return None

        split_events = (precomputed.get("split_events") if precomputed is not None else None) or []
        mult = split_mult_after(split_events, filed_d)
        sc = score_quality_value(snap, close_now, sector=sector, cfg=cfg, share_split_mult=mult)
        if not sc["hold_ok"]:
            return {"exit": True, "exit_reason": sc["exit_reason"]}

        review_bars = int(getattr(cfg, "annual_review_bars", ANNUAL_REVIEW_BARS))
        rev_g = _finite_float(sc.get("rev_growth"))
        op_g = _finite_float(sc.get("op_income_growth"))
        if bars_held >= review_bars and math.isfinite(rev_g) and math.isfinite(op_g) and rev_g < 0.0 and op_g < 0.0:
            return {"exit": True, "exit_reason": "QV_FUNDAMENTAL_CONTRACTION"}

        return {
            "update_fields": {
                "last_checked_filed_d": filed_d,
                "gross_profitability": round(_finite_float(sc["gross_profitability"]), 4)
                if math.isfinite(_finite_float(sc["gross_profitability"])) else None,
                "earnings_yield": round(_finite_float(sc["earnings_yield"]), 4)
                if math.isfinite(_finite_float(sc["earnings_yield"])) else None,
                "asset_growth_yoy": round(_finite_float(sc["asset_growth_yoy"]), 4)
                if math.isfinite(_finite_float(sc["asset_growth_yoy"])) else None,
                "cash_accruals_ratio": round(_finite_float(sc["cash_accruals_ratio"]), 4)
                if math.isfinite(_finite_float(sc["cash_accruals_ratio"])) else None,
            }
        }
