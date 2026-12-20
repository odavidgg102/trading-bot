"""
Pure Asset Profitability Strategy (`profitability`, Daily 1D)
=============================================================
Parsimonious, peer-reviewed, zero-magic-threshold fundamental stock-picking
strategy grounded in the empirical large-cap asset-pricing literature:

  1. Gross Profitability (Novy-Marx, 2013, JFE; Novy-Marx & Medhat, 2025, NBER):
       `TTM Gross Profit / Operating Assets` (sector-median adjusted)
     Top-line asset productivity; immune to R&D/SG&A expensing distortions and
     bottom-line accounting noise.

  2. Cash Operating Profitability (Ball, Gerakos, Linnainmaa & Nikolaev, 2016, JFE):
       `TTM Operating Cash Flow / Operating Assets` (sector-median adjusted)
     Strips out working-capital accruals directly, subsuming Sloan's (1996)
     standalone accruals anomaly without penalizing growth CapEx (uses OCF, not FCF).

  3. Classic 12-1 Month Momentum (Jegadeesh & Titman, 1993; Asness et al., 2013):
       `Close[t-21] / Close[t-252] - 1`
     Skips the most recent month to avoid short-term reversal. Paired with
     profitability ("Quality + Momentum"), avoids buying collapsing falling
     knives and stagnant monopolies.

Both profitability ratios use **Operating Assets** (`Total Assets - Cash & ST
Investments`, 10% floor guard) and are **industry-adjusted** by subtracting each
sector's median (Novy-Marx 2013, Sec. 3.3) to remove pre-ASC-842 retail lease
distortion without hardcoded sector quotas.

Execution & risk rules (zero tuned thresholds):
  - Point-in-time S&P 500 (`universe_scope = "sp500"`), indexed strictly by
    SEC EDGAR XBRL `filed` dates (`filed <= session_date`).
  - Excludes Financials (1), Real Estate (2), and Utilities (3).
  - Accounting sign gates only: `TTM Revenue > 0`, `TTM Gross Profit > 0`,
    `TTM OCF > 0`, `Total Assets > 0`.
  - Equal-weight cross-sectional percentile rank across the 3 pillars (1/3 each;
    averages available finite pillars for newer listings).
  - Positive time-series momentum entry gate (`mom_12_1 > 0.0`, when available)
    to avoid buying falling knives or flat dead-money stocks.
  - Up to 15 equal-weight positions (`6.67%` each), capped at 3 positions per
    normalized sector (20% max sector weight) to prevent single-theme crowding;
    residual cash swept into `SPY` (overridable via `CASH_SWEEP_TICKER`).
  - No price stop-losses (`initial_stop = 0.0`) and no arbitrary concentration
    trim. Exits immediately on a filing sign-gate failure or excluded sector;
    after 1 full year (`>= 252` bars), exits if both revenue and operating
    income contract YoY. On each **quarterly** review (`63` bars, aligned with
    SEC 10-Q filings), exits if:
      (a) industry-adjusted profitability falls below the S&P 500 median
          (`prof_pct < 50.0`), OR
      (b) held `>= 1 year` (`252` bars) with negative trailing 12m return AND
          12m lag vs `SPY` worse than the position's exact 25% Israeli exit-tax
          hurdle (`ret_12m < 0.0` and `rel_ret_1y_vs_spy < -tax_hurdle`), OR
      (c) held `>= 2 years` (`504` bars) with trailing 2y return lagging `SPY`
          by more than its exact 25% exit-tax hurdle
          (`rel_ret_2y_vs_spy < -tax_hurdle`).
    For flat/losing positions, `tax_hurdle = 0%` (dead money exits promptly);
    for large embedded winners, `tax_hurdle = 0.25 * gain / (1 + gain)` prevents
    tax-churning temporary dips while still evicting chronic stagnation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median
from typing import Any

import numpy as np
import pandas as pd

from strategies._common import (
    NON_EQUITY_EXCLUSIONS,
    resolve_cash_sweep_ticker,
    resolve_float_override,
    resolve_int_override,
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
RANK_REVIEW_BARS = 63  # Quarterly (aligned with SEC 10-Q cycle)
DEAD_MONEY_1Y_BARS = 252
DEAD_MONEY_LOOKBACK_BARS = 504  # 2 trading years
MOM_LONG_BARS = 252
MOM_SKIP_BARS = 21
ISRAELI_TAX_RATE = 0.25
MAX_POSITIONS_PER_SECTOR = 3  # 20% cap in a 15-stock portfolio


@dataclass(frozen=True)
class ProfitabilityConfig(BaseStrategyConfig):
    """Configuration for the pure asset profitability strategy."""

    timeframe: str = "daily"
    min_price: float = 5.0
    min_dollar_vol: float = 3_000_000.0
    max_positions: int = 15
    max_positions_per_sector: int = MAX_POSITIONS_PER_SECTOR
    max_total_exposure: float = 1.0
    cash_sweep_ticker: str | None = "SPY"
    annual_review_bars: int = ANNUAL_REVIEW_BARS
    rank_review_bars: int = RANK_REVIEW_BARS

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


def _operating_assets(total_assets: float, total_cash: float) -> float:
    """
    Exclude non-operating cash & ST investments from total assets so
    numerator (GP / OCF) matches denominator (operating assets).
    Guards against misaligned XBRL cash tags via a 10% total-asset floor.
    """
    if math.isfinite(total_cash) and total_cash > 0.0:
        return max(total_assets - total_cash, total_assets * 0.10)
    return total_assets


def score_profitability(
    snap: dict[str, Any] | None,
    sector: str = "",
) -> dict[str, Any]:
    """
    Evaluate a point-in-time SEC snapshot against minimal accounting sign gates
    and compute the two operating-asset-scaled profitability metrics:
      - `gross_profitability` (Novy-Marx, 2013): `TTM Gross Profit / Operating Assets`
      - `cash_profitability` (BGLN, 2016): `TTM OCF / Operating Assets`
    """
    out: dict[str, Any] = {
        "qualified": False,
        "hold_ok": False,
        "exit_reason": "PROF_MISSING_FUNDAMENTALS",
        "gross_profitability": float("nan"),
        "cash_profitability": float("nan"),
        "operating_assets": float("nan"),
        "rev_growth": float("nan"),
        "op_income_growth": float("nan"),
    }
    if not snap:
        return out

    sec_flag = _finite_float(snap.get("sec_sector_flag", 0.0))
    if _is_excluded_sector(sector, sec_flag if math.isfinite(sec_flag) else 0.0):
        out["exit_reason"] = "PROF_EXCLUDED_SECTOR"
        return out

    ttm_rev = _finite_float(snap.get("ttm_revenue"))
    ttm_ocf = _finite_float(snap.get("ttm_ocf"))
    total_assets = _finite_float(snap.get("total_assets"))

    ttm_gp = _finite_float(snap.get("ttm_gross_profit"))
    if not math.isfinite(ttm_gp):
        gm = _finite_float(snap.get("gross_margin"))
        if math.isfinite(gm) and math.isfinite(ttm_rev):
            ttm_gp = gm * ttm_rev

    if not (math.isfinite(ttm_rev) and ttm_rev > 0.0):
        out["exit_reason"] = "PROF_NON_POSITIVE_REVENUE"
        return out
    if not (math.isfinite(ttm_gp) and ttm_gp > 0.0):
        out["exit_reason"] = "PROF_NON_POSITIVE_GROSS_PROFIT"
        return out
    if not (math.isfinite(ttm_ocf) and ttm_ocf > 0.0):
        out["exit_reason"] = "PROF_NON_POSITIVE_OCF"
        return out
    if not (math.isfinite(total_assets) and total_assets > 0.0):
        out["exit_reason"] = "PROF_MISSING_ASSETS"
        return out

    total_cash = _finite_float(snap.get("total_cash"))
    op_assets = _operating_assets(total_assets, total_cash)
    gross_prof = ttm_gp / op_assets
    cash_prof = ttm_ocf / op_assets

    out.update({
        "qualified": True,
        "hold_ok": True,
        "exit_reason": "",
        "gross_profitability": float(gross_prof),
        "cash_profitability": float(cash_prof),
        "operating_assets": float(op_assets),
        "rev_growth": _finite_float(snap.get("rev_growth")),
        "op_income_growth": _finite_float(snap.get("op_income_growth")),
    })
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

    ordered = sorted(finite_idx, key=lambda idx: values[idx])
    pos = 0
    while pos < m:
        end = pos + 1
        while end < m and values[ordered[end]] == values[ordered[pos]]:
            end += 1
        avg_rank = 0.5 * (pos + (end - 1))
        pct = avg_rank / float(m - 1)
        for k in range(pos, end):
            out[ordered[k]] = pct
        pos = end
    return out


def _sector_median_adjusted(
    values: list[float],
    sectors: list[str],
    min_peer_count: int = 5,
) -> list[float]:
    """
    Novy-Marx (2013, Sec. 3.3) industry adjustment: subtract each sector's median
    so asset-light leased sectors do not dominate capital-intensive ones.
    Falls back to the cross-sectional median when a sector is unknown or has
    fewer than `min_peer_count` peers.
    """
    global_finite = [v for v in values if math.isfinite(v)]
    if not global_finite:
        return [float("nan")] * len(values)
    global_med = float(median(global_finite))

    by_sec: dict[str, list[float]] = {}
    for v, s in zip(values, sectors):
        if s and s != "unknown" and math.isfinite(v):
            by_sec.setdefault(s, []).append(v)

    sec_meds = {
        s: float(median(vals))
        for s, vals in by_sec.items()
        if len(vals) >= min_peer_count
    }

    out: list[float] = []
    for v, s in zip(values, sectors):
        if not math.isfinite(v):
            out.append(float("nan"))
        else:
            ref = sec_meds.get(s, global_med)
            out.append(v - ref)
    return out


def _exit_tax_hurdle_pct(pos: dict[str, Any]) -> float:
    """
    Exact fraction of current position value forfeited to the 25% Israeli
    real capital gains tax if liquidated today (`0.0` for flat/losing positions,
    approaching `0.25` only for very large unrealized gains).
    """
    entry_px = _finite_float(pos.get("entry_price"))
    cur_px = _finite_float(pos.get("current_price"))
    if not (math.isfinite(entry_px) and entry_px > 0.0 and math.isfinite(cur_px) and cur_px > 0.0):
        return 0.0
    gain = (cur_px / entry_px) - 1.0
    if gain <= 0.0:
        return 0.0
    return ISRAELI_TAX_RATE * (gain / (1.0 + gain))


def _compute_price_metrics(
    closes: np.ndarray,
    bar_idx: int,
    bench_close: pd.Series | None,
) -> tuple[float, float, float, float]:
    """
    Strictly causal price metrics at `bar_idx`:
      - `mom_12_1`: classic Jegadeesh-Titman `Close[t-21] / Close[t-252] - 1`
      - `ret_12m`: trailing 252-bar total return
      - `rel_ret_1y_vs_spy`: trailing 252-bar return minus SPY trailing 252-bar return
      - `rel_ret_2y_vs_spy`: trailing 504-bar return minus SPY trailing 504-bar return
    """
    mom_12_1 = float("nan")
    ret_12m = float("nan")
    rel_1y = float("nan")
    rel_2y = float("nan")

    c_now = _finite_float(closes[bar_idx])
    if bar_idx >= MOM_LONG_BARS:
        c_lag = _finite_float(closes[bar_idx - MOM_LONG_BARS])
        c_skip = _finite_float(closes[bar_idx - MOM_SKIP_BARS])
        if math.isfinite(c_lag) and c_lag > 0.0 and math.isfinite(c_skip) and c_skip > 0.0:
            mom_12_1 = (c_skip / c_lag) - 1.0
        if math.isfinite(c_now) and c_now > 0.0 and math.isfinite(c_lag) and c_lag > 0.0:
            ret_12m = (c_now / c_lag) - 1.0

    if (
        math.isfinite(ret_12m)
        and bench_close is not None
        and len(bench_close) > DEAD_MONEY_1Y_BARS
    ):
        b_now = _finite_float(bench_close.iloc[-1])
        b_1y = _finite_float(bench_close.iloc[-1 - DEAD_MONEY_1Y_BARS])
        if math.isfinite(b_now) and b_now > 0.0 and math.isfinite(b_1y) and b_1y > 0.0:
            rel_1y = ret_12m - ((b_now / b_1y) - 1.0)

    if (
        bar_idx >= DEAD_MONEY_LOOKBACK_BARS
        and bench_close is not None
        and len(bench_close) > DEAD_MONEY_LOOKBACK_BARS
    ):
        c_2y = _finite_float(closes[bar_idx - DEAD_MONEY_LOOKBACK_BARS])
        b_now = _finite_float(bench_close.iloc[-1])
        b_2y = _finite_float(bench_close.iloc[-1 - DEAD_MONEY_LOOKBACK_BARS])
        if (
            math.isfinite(c_now) and c_now > 0.0
            and math.isfinite(c_2y) and c_2y > 0.0
            and math.isfinite(b_now) and b_now > 0.0
            and math.isfinite(b_2y) and b_2y > 0.0
        ):
            rel_2y = ((c_now / c_2y) - 1.0) - ((b_now / b_2y) - 1.0)

    return mom_12_1, ret_12m, rel_1y, rel_2y


def compute_profitability_scores(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Cross-sectionally rank qualifying candidates equal-weight (1/3 each) on:
      1. Industry-adjusted Gross Profitability (`GP / Operating Assets`)
      2. Industry-adjusted Cash Operating Profitability (`OCF / Operating Assets`)
      3. Classic `12-1` Month Price Momentum (`Close[t-21] / Close[t-252] - 1`)

    Also records `prof_pct` (2-pillar profitability percentile in `[0, 100]`) so
    annual fundamental-decay exits never confuse a temporary price pullback with
    deteriorating profitability.
    """
    if not candidates:
        return []
    sectors = [str(c.get("sector") or "").strip().lower() for c in candidates]
    gp_vals = [_finite_float(c.get("gross_profitability")) for c in candidates]
    ocf_vals = [_finite_float(c.get("cash_profitability")) for c in candidates]
    mom_vals = [_finite_float(c.get("mom_12_1")) for c in candidates]

    gp_adj = _sector_median_adjusted(gp_vals, sectors)
    ocf_adj = _sector_median_adjusted(ocf_vals, sectors)

    gp_ranks = _percentile_ranks(gp_adj)
    ocf_ranks = _percentile_ranks(ocf_adj)
    mom_ranks = _percentile_ranks(mom_vals)

    for i, cand in enumerate(candidates):
        prof_parts = [r for r in (gp_ranks[i], ocf_ranks[i]) if r is not None]
        prof_01 = (sum(prof_parts) / float(len(prof_parts))) if prof_parts else 0.0
        all_parts = [r for r in (gp_ranks[i], ocf_ranks[i], mom_ranks[i]) if r is not None]
        score_01 = (sum(all_parts) / float(len(all_parts))) if all_parts else 0.0
        cand["sector_adj_gp"] = round(gp_adj[i], 4) if math.isfinite(gp_adj[i]) else None
        cand["sector_adj_ocf"] = round(ocf_adj[i], 4) if math.isfinite(ocf_adj[i]) else None
        cand["prof_pct"] = round(prof_01 * 100.0, 2)
        cand["conviction"] = round(score_01 * 100.0, 2)

    return sorted(
        candidates,
        key=lambda c: (
            float(c.get("conviction", 0.0)),
            float(c.get("prof_pct", 0.0)),
            _finite_float(c.get("sector_adj_gp")) if math.isfinite(_finite_float(c.get("sector_adj_gp"))) else -1e9,
            float(c.get("dollar_volume", 0.0)),
        ),
        reverse=True,
    )


class ProfitabilityStrategy(BaseStrategy):
    """Industry-adjusted operating-asset profitability + 12-1 momentum strategy (Daily 1D)."""

    name = "profitability"
    timeframe = "daily"
    universe_scope = "sp500"
    description = (
        "Industry-adjusted operating-asset profitability + classic 12-1 momentum on the "
        "point-in-time S&P 500: equal-weight rank of sector-median-adjusted GP/OA, OCF/OA, "
        "and 12-1 month momentum, positive-momentum entry gate, max 3 positions per sector, "
        "and quarterly tax-aware dead-money / rank-decay reviews."
    )

    def __init__(self) -> None:
        self._custom_timelines: dict[str, FundamentalTimeline | None] | None = None

    def set_fundamental_data(self, records_by_ticker: dict[str, list[dict[str, Any]]]) -> None:
        """Inject synthetic point-in-time SEC records for deterministic unit testing."""
        self._custom_timelines = {
            str(tk).upper().strip().replace(".", "-"): FundamentalTimeline.from_synthetic_records(recs)
            for tk, recs in records_by_ticker.items()
        }

    def prepare_config(
        self,
        timeframe: str | None = None,
        max_tickers: int | None = None,
    ) -> ProfitabilityConfig:
        self.enforce_timeframe(timeframe)
        sweep = resolve_cash_sweep_ticker(default="SPY")
        return ProfitabilityConfig(
            timeframe="daily",
            min_price=resolve_float_override("PROF_MIN_PRICE", 5.0, lo=1.0, hi=10_000.0),
            min_dollar_vol=resolve_float_override("PROF_MIN_DOLLAR_VOL", 3_000_000.0, lo=0.0, hi=1e12),
            max_positions=resolve_int_override("PROF_MAX_POSITIONS", 15, lo=1, hi=50),
            max_positions_per_sector=resolve_int_override(
                "PROF_MAX_PER_SECTOR", MAX_POSITIONS_PER_SECTOR, lo=0, hi=50
            ),
            max_total_exposure=resolve_float_override("PROF_MAX_EXPOSURE", 1.0, lo=0.1, hi=1.0),
            cash_sweep_ticker=sweep,
            annual_review_bars=resolve_int_override("PROF_ANNUAL_REVIEW_BARS", ANNUAL_REVIEW_BARS, lo=20, hi=2_000),
            rank_review_bars=resolve_int_override("PROF_RANK_REVIEW_BARS", RANK_REVIEW_BARS, lo=20, hi=2_000),
            max_tickers=max_tickers,
        )

    def prefetch_data(self, tickers: list[str], cfg: Any) -> None:
        if self._custom_timelines is not None:
            return
        clean = [
            str(tk).upper().strip().replace(".", "-")
            for tk in tickers
            if str(tk).strip() and str(tk).upper().strip() not in NON_EQUITY_EXCLUSIONS
        ]
        if clean:
            prefetch_fundamental_timelines(clean)

    def _get_timeline(self, ticker: str) -> FundamentalTimeline | None:
        tk = str(ticker or "").upper().strip().replace(".", "-")
        if self._custom_timelines is not None:
            return self._custom_timelines.get(tk)
        return get_fundamental_timeline(tk)

    def max_positions(self, cfg: Any) -> int:
        return int(getattr(cfg, "max_positions", 15))

    def max_positions_per_sector(self, cfg: Any) -> int:
        return int(getattr(cfg, "max_positions_per_sector", MAX_POSITIONS_PER_SECTOR))

    def max_total_exposure(self, cfg: Any) -> float:
        return float(getattr(cfg, "max_total_exposure", 1.0))

    def max_position_weight(self, cfg: Any) -> float:
        return float(getattr(cfg, "slot_budget", 1.0 / max(1, self.max_positions(cfg))))

    def entry_notional_pct(self, cand: dict[str, Any], cfg: Any) -> float | None:
        return float(getattr(cfg, "slot_budget", 1.0 / max(1, self.max_positions(cfg))))

    def initial_stop_price(self, cand: dict[str, Any]) -> float:
        return 0.0

    def cash_sweep_ticker(self, cfg: Any) -> str | None:
        return getattr(cfg, "cash_sweep_ticker", None)

    def min_cash_sweep_usd(self, cfg: Any) -> float:
        return 0.0

    def min_history_bars(self, cfg: Any) -> int:
        return int(getattr(cfg, "min_strategy_bars", 20))

    def min_dollar_vol(self, cfg: Any) -> float:
        return float(getattr(cfg, "min_dollar_vol", 3_000_000.0))

    def rank_candidates(
        self,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        return compute_profitability_scores(candidates)

    def accept_candidate(
        self,
        cand: dict[str, Any],
        cfg: Any,
    ) -> tuple[bool, str]:
        """Require positive 12-1 time-series momentum on new entries (when history allows)."""
        mom = _finite_float(cand.get("mom_12_1"))
        if math.isfinite(mom) and mom <= 0.0:
            return False, f"non-positive 12-1 momentum ({mom * 100:+.1f}%)"
        return True, ""

    def _build_entry_candidate(
        self,
        ticker: str,
        as_of_d: int,
        session_str: str,
        close_now: float,
        vol_now: float,
        dollar_vol: float,
        sector: str,
        sector_rs_pct: float | None,
        mom_12_1: float = float("nan"),
        ret_12m: float = float("nan"),
        rel_ret_1y_vs_spy: float = float("nan"),
        rel_ret_2y_vs_spy: float = float("nan"),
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
        sc = score_profitability(snap, sector=sector)
        if not sc["qualified"]:
            return None
        gp = _finite_float(sc["gross_profitability"])
        ocf = _finite_float(sc["cash_profitability"])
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
            "prof_pct": 50.0,
            "potential": round(ocf * 100.0, 2) if math.isfinite(ocf) else 0.0,
            "headroom_r": 0.0,
            "sector": sector or "Unknown",
            "sector_rs_pct": sector_rs_pct,
            "is_recovery_base": False,
            "cleanliness_score": round(min(100.0, max(0.0, gp * 100.0)), 1) if math.isfinite(gp) else 0.0,
            "gross_profitability": sc["gross_profitability"],
            "cash_profitability": sc["cash_profitability"],
            "mom_12_1": float(mom_12_1),
            "ret_12m": float(ret_12m),
            "rel_ret_1y_vs_spy": float(rel_ret_1y_vs_spy),
            "rel_ret_2y_vs_spy": float(rel_ret_2y_vs_spy),
            "filed_d": int(snap.get("filed_d", as_of_d)),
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
        else:
            closes = work["Close"].to_numpy(dtype=float)
            vols = work["Volume"].to_numpy(dtype=float)

        close_now = float(closes[-1])
        vol_now = float(vols[-1])
        if not (math.isfinite(close_now) and close_now >= self.min_price(cfg) and vol_now > 0.0):
            return {"date": None}
        dvol = float(np.mean(closes[-20:] * vols[-20:]))
        if dvol < self.min_dollar_vol(cfg):
            return {"date": None}

        mom_12_1, ret_12m, rel_1y, rel_2y = _compute_price_metrics(closes, len(closes) - 1, bench_close)
        dates_d = series_to_day_i64(work["Date"])
        as_of_d = int(to_day_i64(as_of_day))
        session_str = day_i64_to_str(int(dates_d[-1]))

        cand = self._build_entry_candidate(
            ticker=tk,
            as_of_d=as_of_d,
            session_str=session_str,
            close_now=close_now,
            vol_now=vol_now,
            dollar_vol=dvol,
            sector=sector,
            sector_rs_pct=sector_rs_pct,
            mom_12_1=mom_12_1,
            ret_12m=ret_12m,
            rel_ret_1y_vs_spy=rel_1y,
            rel_ret_2y_vs_spy=rel_2y,
        )
        return cand if cand is not None else {"date": None}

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
        closes = arrays["close"]
        close_now = float(closes[bar_idx])
        vol_now = float(arrays["volume"][bar_idx])
        if not (math.isfinite(close_now) and close_now >= self.min_price(cfg) and vol_now > 0.0):
            return None
        c20 = closes[max(0, bar_idx - 19):bar_idx + 1]
        v20 = arrays["volume"][max(0, bar_idx - 19):bar_idx + 1]
        dvol = float(np.mean(c20 * v20))
        if dvol < self.min_dollar_vol(cfg):
            return None

        mom_12_1, ret_12m, rel_1y, rel_2y = _compute_price_metrics(closes, bar_idx, bench_close)
        as_of_d = int(precomp["dates_d"][bar_idx])
        session_str = day_i64_to_str(as_of_d)
        return self._build_entry_candidate(
            ticker=tk,
            as_of_d=as_of_d,
            session_str=session_str,
            close_now=close_now,
            vol_now=vol_now,
            dollar_vol=dvol,
            sector=sector,
            sector_rs_pct=sector_rs_pct,
            mom_12_1=mom_12_1,
            ret_12m=ret_12m,
            rel_ret_1y_vs_spy=rel_1y,
            rel_ret_2y_vs_spy=rel_2y,
        )

    def init_position_fields(self, cand: dict[str, Any], session_str: str) -> dict[str, Any]:
        fields = super().init_position_fields(cand, session_str)
        gp = _finite_float(cand.get("gross_profitability"))
        ocf = _finite_float(cand.get("cash_profitability"))
        fields.update({
            "gross_profitability": round(gp, 4) if math.isfinite(gp) else None,
            "cash_profitability": round(ocf, 4) if math.isfinite(ocf) else None,
            "last_checked_filed_d": int(cand.get("filed_d", -1)),
            "last_rank_review_bars": 0,
        })
        return fields

    def positions_needing_rank_review(
        self,
        open_positions: list[dict[str, Any]],
        cfg: Any,
    ) -> list[str]:
        review_bars = int(getattr(cfg, "rank_review_bars", RANK_REVIEW_BARS))
        due: list[str] = []
        for pos in open_positions:
            if pos.get("is_cash_sweep"):
                continue
            bars_held = int(pos.get("bars_held", 0))
            last_rev = int(pos.get("last_rank_review_bars", 0))
            if bars_held >= review_bars and (bars_held - last_rev) >= review_bars:
                tk = str(pos.get("ticker") or "").upper().strip()
                if tk:
                    due.append(tk)
        return due

    def select_rank_decay_exits(
        self,
        due_positions: list[dict[str, Any]],
        ranked_universe: list[dict[str, Any]],
        cfg: Any,
    ) -> tuple[dict[str, str], set[str]]:
        if not due_positions or not ranked_universe:
            return {}, set()
        ranked_by_tk = {
            str(c.get("ticker") or "").upper().strip(): c
            for c in ranked_universe
            if str(c.get("ticker") or "").strip()
        }
        exits: dict[str, str] = {}
        reviewed: set[str] = set()
        for pos in due_positions:
            tk = str(pos.get("ticker") or "").upper().strip()
            rec = ranked_by_tk.get(tk)
            if rec is None:
                # Skip on a single-day halt/data gap; retry next trading session
                continue
            reviewed.add(tk)
            prof_pct = _finite_float(rec.get("prof_pct", rec.get("conviction")))
            if math.isfinite(prof_pct) and prof_pct < 50.0:
                exits[tk] = f"PROF_RANK_DECAY (prof_pct={prof_pct:.1f}<50)"
                continue
            bars_held = int(pos.get("bars_held", 0))
            tax_hurdle = _exit_tax_hurdle_pct(pos)
            ret_12m = _finite_float(rec.get("ret_12m"))
            rel_1y = _finite_float(rec.get("rel_ret_1y_vs_spy"))
            if (
                bars_held >= DEAD_MONEY_1Y_BARS
                and math.isfinite(ret_12m)
                and ret_12m < 0.0
                and math.isfinite(rel_1y)
                and rel_1y < -tax_hurdle
            ):
                exits[tk] = (
                    f"PROF_1Y_DEAD_MONEY (ret12m={ret_12m * 100:+.1f}%, "
                    f"vsSPY={rel_1y * 100:+.1f}%, tax_hurdle={tax_hurdle * 100:.1f}%)"
                )
                continue
            rel_2y = _finite_float(rec.get("rel_ret_2y_vs_spy"))
            if (
                bars_held >= DEAD_MONEY_LOOKBACK_BARS
                and math.isfinite(rel_2y)
                and rel_2y < -tax_hurdle
            ):
                exits[tk] = (
                    f"PROF_2Y_LAGGARD_VS_SPY (vsSPY={rel_2y * 100:+.1f}%, "
                    f"tax_hurdle={tax_hurdle * 100:.1f}%)"
                )
        return exits, reviewed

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
        tl = self._get_timeline(tk)
        if tl is None:
            return None
        as_of_d = int(to_day_i64(as_of_day))
        snap = tl.as_of(as_of_d)
        if snap is None:
            return None
        filed_d = int(snap.get("filed_d", -1))
        prev_filed_d = int(pos.get("last_checked_filed_d", -1))
        if filed_d <= prev_filed_d:
            return None

        sc = score_profitability(snap, sector=sector)
        if not sc["hold_ok"]:
            return {"exit": True, "exit_reason": sc["exit_reason"]}

        review_bars = int(getattr(cfg, "annual_review_bars", ANNUAL_REVIEW_BARS))
        rev_g = _finite_float(sc.get("rev_growth"))
        op_g = _finite_float(sc.get("op_income_growth"))
        if bars_held >= review_bars and math.isfinite(rev_g) and math.isfinite(op_g) and rev_g < 0.0 and op_g < 0.0:
            return {"exit": True, "exit_reason": "PROF_FUNDAMENTAL_CONTRACTION"}

        gp = _finite_float(sc["gross_profitability"])
        ocf = _finite_float(sc["cash_profitability"])
        return {
            "update_fields": {
                "last_checked_filed_d": filed_d,
                "gross_profitability": round(gp, 4) if math.isfinite(gp) else None,
                "cash_profitability": round(ocf, 4) if math.isfinite(ocf) else None,
            }
        }
