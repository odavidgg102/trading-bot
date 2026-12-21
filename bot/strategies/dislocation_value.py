"""
Quality Dislocation Value Strategy (`dislocation_value`, Daily 1D)
==================================================================
Five-step, strictly causal fundamental dislocation strategy operating across
the broad point-in-time US stock universe (`universe_scope = "all"`), using
official SEC EDGAR XBRL filings strictly indexed by `filed` date
(`filed <= session_date`) and split-adjusted OHLCV history:

  Step 1 — Universe
    Broad US equities (not a manually maintained list). Excludes ETFs/ETNs,
    Financials/Banks/Insurers, REITs, and Regulated Utilities. Requires
    established trading & filing history (>= 252 daily bars, YoY history),
    liquidity ($5+ price, $3M+ 20d avg dollar volume), positive EV, and
    financial significance (market cap >= $500M).

  Step 2 — Fundamental Screening
    - Piotroski (2000) F-Score >= 7 (exact 9-signal causal YoY evaluation).
    - Gross Profitability (`TTM Gross Profit / Operating Assets`) in the
      cross-sectional top 30% (`gp_pct >= 0.70`).
    - Positive Free Cash Flow (`TTM FCF > 0`, with reported CapEx).
    - ROIC strictly positive and above the sector peer median (global median
      fallback when a sector has fewer than 5 peers).
    - No serious deterioration in revenue (`>= -5%` YoY), operating margins
      (`>= -300 bps` YoY), or operating income (`>= -15%` YoY).

  Step 3 — Valuation
    - Causal `EV / EBIT` compared against the stock's own trailing 5-year
      historical `EV / EBIT` median (rebuilt strictly from prior SEC filings
      and historical split-adjusted closes up to each filing date).
    - Free Cash Flow yield (`TTM FCF / EV`).
    - Peer-relative valuation vs sector medians (`EV / EBIT` and `FCF yield`).

  Step 4 — Opportunity Detection
    - Significant price decline (`drawdown_52w <= -15%` from trailing 252-bar high).
    - No material deterioration in fundamentals (Step 2 re-verified).
    - No evidence of permanent impairment (positive equity, OCF, EBIT, FCF;
      no distress dilution or extreme net-debt/EBIT leverage).
    - Prefer broad-market, sector-wide, or external-event-driven declines via
      the external-drive ratio comparing SPY and sector-ETF 52-week drawdowns
      against the stock's own drawdown.

  Step 5 — Buy & Lifecycle Management
    - Rank buy-eligible opportunities equal-weight (1/3 each) across three
      cross-sectional percentile pillars: Quality, Valuation, and Dislocation.
    - Hold up to 15 equal-weight positions (6.67% each; idle cash swept into
      `SPY` or `CASH_SWEEP_TICKER`).
    - No tight technical stop-losses that whipsaw at dislocation troughs; exit
      immediately on a new filing showing sector exclusion, non-positive FCF/EBIT,
      material Piotroski breakdown (`< 5`), or permanent impairment, or after
      >= 252 bars once `EV / EBIT` normalizes back to or above the stock's own
      historical median.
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
from strategies.base import SECTOR_TO_ETF, BaseStrategy, BaseStrategyConfig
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

LOOKBACK_52W_BARS = 252
HIST_VALUATION_DAYS = 1825  # 5 calendar years of strictly causal prior SEC snapshots
MIN_HIST_VALUATION_SNAPSHOTS = 4  # ~1 year of quarterly/annual filings
MIN_SECTOR_PEERS = 5
GP_TOP_PCT_THRESHOLD = 0.70  # Top 30% gross profitability
EXTERNAL_SELLOFF_THRESHOLD = -0.10  # Broad-market / sector-wide correction label threshold
MIN_PIOTROSKI_ENTRY = 7
MIN_PIOTROSKI_HOLD = 5  # Material breakdown below midpoint of 0-9 scale
ANNUAL_REVIEW_BARS = 252


@dataclass(frozen=True)
class DislocationValueConfig(BaseStrategyConfig):
    """Configuration for `dislocation_value` (Daily 1D)."""

    timeframe: str = "daily"
    min_price: float = 5.0
    min_dollar_vol: float = 3_000_000.0
    min_market_cap: float = 500_000_000.0
    min_piotroski: int = MIN_PIOTROSKI_ENTRY
    min_piotroski_hold: int = MIN_PIOTROSKI_HOLD
    gp_top_pct: float = GP_TOP_PCT_THRESHOLD
    max_rev_decline: float = 0.05
    max_op_margin_drop: float = 0.03
    max_op_income_drop: float = 0.15
    max_share_dilution: float = 0.05
    max_net_debt_to_ebit: float = 5.0
    min_drawdown: float = 0.15
    min_hist_snapshots: int = MIN_HIST_VALUATION_SNAPSHOTS
    max_positions: int = 15
    max_total_exposure: float = 1.0
    cash_sweep_ticker: str | None = "SPY"
    annual_review_bars: int = ANNUAL_REVIEW_BARS

    @property
    def slot_budget(self) -> float:
        return float(self.max_total_exposure) / float(max(1, self.max_positions))

    @property
    def min_strategy_bars(self) -> int:
        return LOOKBACK_52W_BARS


def _finite_float(val: Any) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return f if math.isfinite(f) else float("nan")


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


def _operating_assets(total_assets: float, total_cash: float) -> float:
    """
    Exclude non-operating cash & ST investments from total assets so Gross
    Profitability (`GP / Operating Assets`) does not penalize cash-rich firms.
    Guards misaligned cash tags with a 10% total-asset floor.
    """
    if math.isfinite(total_cash) and total_cash > 0.0:
        return max(total_assets - total_cash, total_assets * 0.10)
    return total_assets


def _rolling_max(arr: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal trailing rolling maximum."""
    if window <= 0 or len(arr) == 0:
        return np.full(len(arr), np.nan, dtype=float)
    return pd.Series(arr).rolling(window, min_periods=1).max().to_numpy(dtype=float)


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


def _sector_medians(
    values: list[float],
    sectors: list[str],
    min_peer_count: int = MIN_SECTOR_PEERS,
) -> tuple[dict[str, float], float]:
    """Return `(sector_median_map, global_median)` falling back when `< min_peer_count` peers."""
    global_finite = [v for v in values if math.isfinite(v)]
    global_med = float(median(global_finite)) if global_finite else float("nan")

    by_sec: dict[str, list[float]] = {}
    for v, s in zip(values, sectors):
        if s and s != "unknown" and math.isfinite(v):
            by_sec.setdefault(s, []).append(v)

    sec_meds = {
        s: float(median(vals))
        for s, vals in by_sec.items()
        if len(vals) >= min_peer_count
    }
    return sec_meds, global_med


def _peer_threshold(
    sector: str,
    sec_meds: dict[str, float],
    global_med: float,
) -> float:
    sec_norm = str(sector or "").strip().lower()
    val = sec_meds.get(sec_norm)
    return val if val is not None and math.isfinite(val) else global_med


def _extract_split_events_from_df(df: pd.DataFrame, dates_d: np.ndarray) -> list[tuple[int, float]]:
    if df is None or df.empty:
        return []
    for col in ("Stock Splits", "Splits", "split_ratio"):
        if col in df.columns:
            try:
                return extract_split_events(dates_d, df[col].to_numpy(dtype=float))
            except Exception:
                return []
    return []


def compute_historical_ev_ebit_median(
    timeline: FundamentalTimeline | None,
    dates_d: np.ndarray,
    closes: np.ndarray,
    split_events: list[tuple[int, float]],
    current_filed_d: int,
    lookback_days: int = HIST_VALUATION_DAYS,
    min_snapshots: int = MIN_HIST_VALUATION_SNAPSHOTS,
) -> tuple[float, int]:
    """
    Reconstruct the stock's own strictly causal historical `EV / EBIT` median
    across prior SEC filing snapshots (`current_filed_d - lookback_days <= filed_d < current_filed_d`).
    Returns `(hist_median, observation_count)`.
    """
    if timeline is None or len(dates_d) == 0 or len(closes) == 0:
        return float("nan"), 0
    min_filed_d = int(current_filed_d) - int(lookback_days)
    vals: list[float] = []
    seen_periods: set[int] = set()

    for snap in timeline.snapshots:
        fd = int(snap.get("filed_d", -1))
        if fd < min_filed_d or fd >= int(current_filed_d):
            continue
        p_end = int(snap.get("period_end_d", fd))
        # Deduplicate repeated filings/restatements for the same fiscal period end
        if p_end in seen_periods:
            continue

        ebit = _finite_float(snap.get("ttm_op_income"))
        shares = _finite_float(snap.get("diluted_shares"))
        debt = _finite_float(snap.get("total_debt"))
        cash = _finite_float(snap.get("total_cash"))
        if not (
            math.isfinite(ebit) and ebit > 0.0
            and math.isfinite(shares) and shares > 0.0
            and math.isfinite(debt) and math.isfinite(cash)
        ):
            continue

        bar_idx = int(np.searchsorted(dates_d, fd, side="right")) - 1
        if bar_idx < 0:
            continue
        c_hist = _finite_float(closes[bar_idx])
        if not (math.isfinite(c_hist) and c_hist > 0.0):
            continue

        split_mult = split_mult_after(split_events, p_end)
        mcap_h = c_hist * shares * split_mult
        ev_h = mcap_h + debt - cash
        if not (math.isfinite(ev_h) and ev_h > 0.0):
            continue
        ev_ebit_h = ev_h / ebit
        if math.isfinite(ev_ebit_h) and ev_ebit_h > 0.0:
            vals.append(float(ev_ebit_h))
            seen_periods.add(p_end)

    if len(vals) < int(min_snapshots):
        return float("nan"), len(vals)
    return float(median(vals)), len(vals)


def compute_dislocation_context(
    stock_dd_52w: float,
    spy_dd_52w: float,
    sector_dd_52w: float,
) -> dict[str, Any]:
    """
    Quantify whether a stock's price decline occurred alongside a broad-market
    or sector-wide selloff vs an idiosyncratic company-specific drop.
    """
    ext_candidates = [d for d in (spy_dd_52w, sector_dd_52w) if math.isfinite(d)]
    external_dd = float(min(ext_candidates)) if ext_candidates else float("nan")

    if math.isfinite(stock_dd_52w) and stock_dd_52w < 0.0 and math.isfinite(external_dd):
        external_drive_ratio = min(1.0, max(0.0, (-external_dd) / max(0.01, -stock_dd_52w)))
    else:
        external_drive_ratio = 0.0

    if math.isfinite(spy_dd_52w) and spy_dd_52w <= EXTERNAL_SELLOFF_THRESHOLD:
        dislocation_type = "broad_market"
    elif math.isfinite(sector_dd_52w) and sector_dd_52w <= EXTERNAL_SELLOFF_THRESHOLD:
        dislocation_type = "sector_wide"
    else:
        dislocation_type = "idiosyncratic"

    return {
        "external_dd_52w": external_dd,
        "external_drive_ratio": float(external_drive_ratio),
        "dislocation_type": dislocation_type,
    }


def evaluate_fundamentals(
    snap: dict[str, Any] | None,
    sector: str = "",
    cfg: Any = None,
    for_holding: bool = False,
) -> dict[str, Any]:
    """
    Evaluate Step 2 (strong fundamentals) and Step 4 impairment guards on a
    strictly causal point-in-time SEC snapshot.
    """
    min_pio = int(
        getattr(cfg, "min_piotroski_hold", MIN_PIOTROSKI_HOLD)
        if for_holding
        else getattr(cfg, "min_piotroski", MIN_PIOTROSKI_ENTRY)
    )
    max_rev_drop = float(getattr(cfg, "max_rev_decline", 0.05))
    max_margin_drop = float(getattr(cfg, "max_op_margin_drop", 0.03))
    max_op_drop = float(getattr(cfg, "max_op_income_drop", 0.15))
    max_dilution = float(getattr(cfg, "max_share_dilution", 0.05))
    max_nd_ebit = float(getattr(cfg, "max_net_debt_to_ebit", 5.0))

    out: dict[str, Any] = {
        "qualified": False,
        "hold_ok": False,
        "exit_reason": "DV_MISSING_FUNDAMENTALS",
        "piotroski_score": float("nan"),
        "piotroski_available": 0,
        "gross_profitability": float("nan"),
        "operating_assets": float("nan"),
        "roic": float("nan"),
        "ttm_fcf": float("nan"),
        "ttm_op_income": float("nan"),
        "rev_growth": float("nan"),
        "op_margin": float("nan"),
        "op_margin_delta": float("nan"),
        "op_income_growth": float("nan"),
    }
    if not snap:
        return out

    sec_flag = _finite_float(snap.get("sec_sector_flag", 0.0))
    if _is_excluded_sector(sector, sec_flag if math.isfinite(sec_flag) else 0.0):
        out["exit_reason"] = "DV_EXCLUDED_SECTOR"
        return out

    ttm_rev = _finite_float(snap.get("ttm_revenue"))
    ttm_op = _finite_float(snap.get("ttm_op_income"))
    ttm_ocf = _finite_float(snap.get("ttm_ocf"))
    ttm_fcf = _finite_float(snap.get("ttm_fcf"))
    has_capex = _finite_float(snap.get("has_capex_data", 1.0))
    total_assets = _finite_float(snap.get("total_assets"))
    total_cash = _finite_float(snap.get("total_cash"))
    total_debt = _finite_float(snap.get("total_debt"))
    equity = _finite_float(snap.get("equity"))
    roic = _finite_float(snap.get("roic"))
    rev_growth = _finite_float(snap.get("rev_growth"))
    op_margin = _finite_float(snap.get("op_margin"))
    prev_op_margin = _finite_float(snap.get("prev_op_margin"))
    op_income_growth = _finite_float(snap.get("op_income_growth"))
    share_dilution = _finite_float(snap.get("share_dilution_yoy"))
    pio_score = _finite_float(snap.get("piotroski_score"))
    pio_avail = int(round(_finite_float(snap.get("piotroski_available", 0.0)))) if math.isfinite(_finite_float(snap.get("piotroski_available", 0.0))) else 0

    ttm_gp = _finite_float(snap.get("ttm_gross_profit"))
    if not math.isfinite(ttm_gp):
        gm = _finite_float(snap.get("gross_margin"))
        if math.isfinite(gm) and math.isfinite(ttm_rev):
            ttm_gp = gm * ttm_rev

    op_margin_delta = (
        float(op_margin - prev_op_margin)
        if math.isfinite(op_margin) and math.isfinite(prev_op_margin)
        else float("nan")
    )
    out.update({
        "piotroski_score": pio_score,
        "piotroski_available": pio_avail,
        "roic": roic,
        "ttm_fcf": ttm_fcf,
        "ttm_op_income": ttm_op,
        "rev_growth": rev_growth,
        "op_margin": op_margin,
        "op_margin_delta": op_margin_delta,
        "op_income_growth": op_income_growth,
    })

    # Core accounting & solvency gates
    if not (math.isfinite(ttm_rev) and ttm_rev > 0.0):
        out["exit_reason"] = "DV_NON_POSITIVE_REVENUE"
        return out
    if not (math.isfinite(ttm_gp) and ttm_gp > 0.0):
        out["exit_reason"] = "DV_NON_POSITIVE_GROSS_PROFIT"
        return out
    if not (math.isfinite(total_assets) and total_assets > 0.0):
        out["exit_reason"] = "DV_MISSING_ASSETS"
        return out

    op_assets = _operating_assets(total_assets, total_cash)
    gp_ratio = float(ttm_gp / op_assets)
    out["gross_profitability"] = gp_ratio
    out["operating_assets"] = float(op_assets)

    if not (math.isfinite(ttm_op) and ttm_op > 0.0):
        out["exit_reason"] = "DV_NON_POSITIVE_OP_INCOME"
        return out
    if not (math.isfinite(ttm_ocf) and ttm_ocf > 0.0):
        out["exit_reason"] = "DV_FUNDAMENTAL_IMPAIRMENT (non-positive OCF)"
        return out
    if not (math.isfinite(has_capex) and has_capex >= 0.5):
        out["exit_reason"] = "DV_MISSING_CAPEX"
        return out
    if not (math.isfinite(ttm_fcf) and ttm_fcf > 0.0):
        out["exit_reason"] = "DV_NON_POSITIVE_FCF"
        return out
    if not (math.isfinite(equity) and equity > 0.0):
        out["exit_reason"] = "DV_FUNDAMENTAL_IMPAIRMENT (non-positive equity)"
        return out
    if not (math.isfinite(roic) and roic > 0.0):
        out["exit_reason"] = "DV_NON_POSITIVE_ROIC"
        return out

    # Piotroski F-Score gate
    if not math.isfinite(pio_score) or int(round(pio_score)) < min_pio:
        label = "DV_PIOTROSKI_DECAY" if for_holding else "DV_LOW_PIOTROSKI"
        out["exit_reason"] = f"{label} ({pio_score:.0f}<{min_pio})" if math.isfinite(pio_score) else f"{label} (missing)"
        return out

    # No serious deterioration in revenue, operating margin, or operating income
    if not for_holding and not math.isfinite(rev_growth):
        out["exit_reason"] = "DV_MISSING_YOY_HISTORY"
        return out
    if math.isfinite(rev_growth) and rev_growth < -max_rev_drop:
        out["exit_reason"] = f"DV_FUNDAMENTAL_IMPAIRMENT (rev_growth={rev_growth * 100:+.1f}%)"
        return out
    if math.isfinite(op_margin_delta) and op_margin_delta < -max_margin_drop:
        out["exit_reason"] = f"DV_FUNDAMENTAL_IMPAIRMENT (op_margin_chg={op_margin_delta * 100:+.1f}pp)"
        return out
    if math.isfinite(op_income_growth) and op_income_growth < -max_op_drop:
        out["exit_reason"] = f"DV_FUNDAMENTAL_IMPAIRMENT (ebit_growth={op_income_growth * 100:+.1f}%)"
        return out

    # Permanent-impairment balance-sheet & dilution checks
    if math.isfinite(share_dilution) and share_dilution > max_dilution:
        out["exit_reason"] = f"DV_FUNDAMENTAL_IMPAIRMENT (dilution={share_dilution * 100:+.1f}%)"
        return out
    if math.isfinite(total_debt) and math.isfinite(total_cash):
        net_debt = total_debt - total_cash
        if (net_debt / ttm_op) > max_nd_ebit:
            out["exit_reason"] = f"DV_FUNDAMENTAL_IMPAIRMENT (net_debt_ebit={net_debt / ttm_op:.1f}x)"
            return out

    out["qualified"] = True
    out["hold_ok"] = True
    out["exit_reason"] = ""
    return out


def screen_and_rank_opportunities(
    candidates: list[dict[str, Any]],
    cfg: Any = None,
) -> list[dict[str, Any]]:
    """
    Execute the cross-sectional half of Steps 2, 3, 4, and Step 5 ranking:
      1. Across ALL fundamentally healthy Step-1+Step-2 candidates in the session:
         - Compute Gross Profitability (`GP / Operating Assets`) percentile and
           require top 30% (`gp_pct >= cfg.gp_top_pct`, default `0.70`).
         - Compute sector median ROIC (global fallback if `< 5` peers) and
           require `roic > industry_roic_threshold`.
         - Compute sector median `EV / EBIT` and sector median `FCF yield`.
      2. Enforce Step 3 valuation attractiveness:
         - If own historical `EV / EBIT` median exists: require
           `ev_to_ebit < hist_ev_ebit_median` AND (`ev_to_ebit < peer_med_ev_ebit`
           OR `fcf_yield > peer_med_fcf_yield`).
         - Otherwise: require BOTH `ev_to_ebit < peer_med_ev_ebit` AND
           `fcf_yield > peer_med_fcf_yield`.
      3. Enforce Step 4 temporary price dislocation (`drawdown_52w <= -min_drawdown`).
      4. Step 5 composite rank (equal-weight 1/3 each across Quality, Valuation,
         and Dislocation pillars, explicitly preferring broad-market / sector-wide
         declines via `external_drive_ratio`).
    Returns only buy-eligible opportunities sorted best-first.
    """
    if not candidates:
        return []

    gp_top_pct = float(getattr(cfg, "gp_top_pct", GP_TOP_PCT_THRESHOLD))
    min_dd = float(getattr(cfg, "min_drawdown", 0.15))

    sectors = [str(c.get("sector") or "").strip().lower() for c in candidates]
    gp_vals = [_finite_float(c.get("gross_profitability")) for c in candidates]
    roic_vals = [_finite_float(c.get("roic")) for c in candidates]
    ev_ebit_vals = [_finite_float(c.get("ev_to_ebit")) for c in candidates]
    fcf_yield_vals = [_finite_float(c.get("fcf_yield")) for c in candidates]

    gp_ranks = _percentile_ranks(gp_vals)
    roic_sec_meds, roic_glob_med = _sector_medians(roic_vals, sectors)
    eve_sec_meds, eve_glob_med = _sector_medians(ev_ebit_vals, sectors)
    fy_sec_meds, fy_glob_med = _sector_medians(fcf_yield_vals, sectors)

    eligible: list[dict[str, Any]] = []
    for i, cand in enumerate(candidates):
        gp_r = gp_ranks[i]
        roic_v = roic_vals[i]
        eve_v = ev_ebit_vals[i]
        fy_v = fcf_yield_vals[i]
        hist_eve = _finite_float(cand.get("hist_ev_ebit_median"))
        dd_52w = _finite_float(cand.get("drawdown_52w"))
        sec = sectors[i]

        roic_thr = _peer_threshold(sec, roic_sec_meds, roic_glob_med)
        peer_eve = _peer_threshold(sec, eve_sec_meds, eve_glob_med)
        peer_fy = _peer_threshold(sec, fy_sec_meds, fy_glob_med)

        ev_vs_hist = ((eve_v / hist_eve) - 1.0) if (math.isfinite(eve_v) and math.isfinite(hist_eve) and hist_eve > 0.0) else float("nan")
        ev_vs_peer = ((eve_v / peer_eve) - 1.0) if (math.isfinite(eve_v) and math.isfinite(peer_eve) and peer_eve > 0.0) else float("nan")
        fy_vs_peer = (fy_v - peer_fy) if (math.isfinite(fy_v) and math.isfinite(peer_fy)) else float("nan")

        cand["gp_pct"] = round(gp_r * 100.0, 2) if gp_r is not None else None
        cand["sector_median_roic"] = round(roic_thr, 4) if math.isfinite(roic_thr) else None
        cand["sector_median_ev_ebit"] = round(peer_eve, 2) if math.isfinite(peer_eve) else None
        cand["sector_median_fcf_yield"] = round(peer_fy, 4) if math.isfinite(peer_fy) else None
        cand["ev_ebit_vs_hist"] = round(ev_vs_hist, 4) if math.isfinite(ev_vs_hist) else None
        cand["ev_ebit_vs_peer"] = round(ev_vs_peer, 4) if math.isfinite(ev_vs_peer) else None
        cand["fcf_yield_vs_peer"] = round(fy_vs_peer, 4) if math.isfinite(fy_vs_peer) else None
        cand["buy_eligible"] = False

        # Step 2 cross-sectional gates: GP top 30% + ROIC above industry median
        if gp_r is None or gp_r < gp_top_pct:
            cand["reject_reason"] = "DV_GP_BELOW_TOP_30"
            continue
        if not (math.isfinite(roic_v) and math.isfinite(roic_thr) and roic_v > roic_thr):
            cand["reject_reason"] = "DV_ROIC_BELOW_INDUSTRY_THRESHOLD"
            continue

        # Step 3 valuation attractiveness vs own history and sector peers
        if not (math.isfinite(eve_v) and eve_v > 0.0 and math.isfinite(fy_v) and fy_v > 0.0):
            cand["reject_reason"] = "DV_INVALID_VALUATION"
            continue
        cheaper_than_peer_eve = math.isfinite(peer_eve) and eve_v < peer_eve
        higher_peer_fy = math.isfinite(peer_fy) and fy_v > peer_fy
        if math.isfinite(hist_eve) and hist_eve > 0.0:
            if not (eve_v < hist_eve and (cheaper_than_peer_eve or higher_peer_fy)):
                cand["reject_reason"] = "DV_NOT_ATTRACTIVELY_VALUED"
                continue
        else:
            if not (cheaper_than_peer_eve and higher_peer_fy):
                cand["reject_reason"] = "DV_NOT_ATTRACTIVELY_VALUED"
                continue

        # Step 4 price dislocation check
        if not (math.isfinite(dd_52w) and dd_52w <= -min_dd):
            cand["reject_reason"] = "DV_INSUFFICIENT_DRAWDOWN"
            continue

        cand["buy_eligible"] = True
        cand["reject_reason"] = ""
        eligible.append(cand)

    if not eligible:
        return []

    # Step 5: Equal-weight composite ranking across Quality, Valuation, and Dislocation
    pio_r = _percentile_ranks([_finite_float(c.get("piotroski_score")) for c in eligible])
    gp_er = _percentile_ranks([_finite_float(c.get("gross_profitability")) for c in eligible])
    roic_r = _percentile_ranks([_finite_float(c.get("roic")) for c in eligible])

    hist_disc_r = _percentile_ranks([
        -_finite_float(c.get("ev_ebit_vs_hist")) if math.isfinite(_finite_float(c.get("ev_ebit_vs_hist"))) else float("nan")
        for c in eligible
    ])
    peer_disc_r = _percentile_ranks([
        -_finite_float(c.get("ev_ebit_vs_peer")) if math.isfinite(_finite_float(c.get("ev_ebit_vs_peer"))) else float("nan")
        for c in eligible
    ])
    fy_r = _percentile_ranks([_finite_float(c.get("fcf_yield")) for c in eligible])

    dd_mag_r = _percentile_ranks([
        -_finite_float(c.get("drawdown_52w")) if math.isfinite(_finite_float(c.get("drawdown_52w"))) else float("nan")
        for c in eligible
    ])
    ext_r = _percentile_ranks([_finite_float(c.get("external_drive_ratio")) for c in eligible])

    def _avg(parts: list[float | None]) -> float:
        valid = [p for p in parts if p is not None]
        return (sum(valid) / float(len(valid))) if valid else 0.0

    for i, cand in enumerate(eligible):
        q_pct = _avg([pio_r[i], gp_er[i], roic_r[i]])
        v_pct = _avg([hist_disc_r[i], peer_disc_r[i], fy_r[i]])
        d_pct = _avg([dd_mag_r[i], ext_r[i]])
        composite = (q_pct + v_pct + d_pct) / 3.0

        cand["quality_pct"] = round(q_pct * 100.0, 2)
        cand["valuation_pct"] = round(v_pct * 100.0, 2)
        cand["dislocation_pct"] = round(d_pct * 100.0, 2)
        cand["conviction"] = round(composite * 100.0, 2)
        fy_now = _finite_float(cand.get("fcf_yield"))
        cand["potential"] = round(fy_now * 100.0, 2) if math.isfinite(fy_now) else 0.0

    return sorted(
        eligible,
        key=lambda c: (
            float(c.get("conviction", 0.0)),
            float(c.get("quality_pct", 0.0)),
            float(c.get("valuation_pct", 0.0)),
            float(c.get("dislocation_pct", 0.0)),
            float(c.get("dollar_volume", 0.0)),
        ),
        reverse=True,
    )


class DislocationValueStrategy(BaseStrategy):
    """Broad-US quality, valuation, and temporary dislocation strategy (Daily 1D)."""

    name = "dislocation_value"
    timeframe = "daily"
    universe_scope = "all"
    description = (
        "Broad US universe: Piotroski >= 7, top-30% gross profitability, positive FCF, "
        "above-sector ROIC, EV/EBIT below history & peers, bought during temporary "
        "price dislocations with preference for broad-market/sector-wide selloffs."
    )

    def __init__(self) -> None:
        self._custom_timelines: dict[str, FundamentalTimeline | None] | None = None
        self._ref_series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._hist_ev_cache: dict[tuple[str, int, int, int], tuple[float, int]] = {}
        self._last_cfg: DislocationValueConfig | None = None

    def set_fundamental_data(self, records_by_ticker: dict[str, list[dict[str, Any]]]) -> None:
        """Inject synthetic point-in-time SEC records for deterministic unit testing."""
        self._custom_timelines = {
            str(tk).upper().strip().replace(".", "-"): FundamentalTimeline.from_synthetic_records(recs)
            for tk, recs in records_by_ticker.items()
        }
        self._hist_ev_cache.clear()

    def prepare_config(
        self,
        timeframe: str | None = None,
        max_tickers: int | None = None,
    ) -> DislocationValueConfig:
        self.enforce_timeframe(timeframe)
        cfg = DislocationValueConfig(
            timeframe="daily",
            min_price=resolve_float_override("DV_MIN_PRICE", 5.0, lo=1.0, hi=10_000.0),
            min_dollar_vol=resolve_float_override("DV_MIN_DOLLAR_VOL", 3_000_000.0, lo=0.0, hi=1e12),
            min_market_cap=resolve_float_override("DV_MIN_MARKET_CAP", 500_000_000.0, lo=0.0, hi=1e15),
            min_piotroski=resolve_int_override("DV_MIN_PIOTROSKI", MIN_PIOTROSKI_ENTRY, lo=1, hi=9),
            min_piotroski_hold=resolve_int_override("DV_MIN_PIOTROSKI_HOLD", MIN_PIOTROSKI_HOLD, lo=0, hi=9),
            gp_top_pct=resolve_float_override("DV_GP_TOP_PCT", GP_TOP_PCT_THRESHOLD, lo=0.0, hi=0.99),
            max_rev_decline=resolve_float_override("DV_MAX_REV_DECLINE", 0.05, lo=0.0, hi=1.0),
            max_op_margin_drop=resolve_float_override("DV_MAX_OP_MARGIN_DROP", 0.03, lo=0.0, hi=1.0),
            max_op_income_drop=resolve_float_override("DV_MAX_OP_INCOME_DROP", 0.15, lo=0.0, hi=1.0),
            max_share_dilution=resolve_float_override("DV_MAX_SHARE_DILUTION", 0.05, lo=0.0, hi=1.0),
            max_net_debt_to_ebit=resolve_float_override("DV_MAX_NET_DEBT_TO_EBIT", 5.0, lo=0.0, hi=100.0),
            min_drawdown=resolve_float_override("DV_MIN_DRAWDOWN", 0.15, lo=0.0, hi=0.90),
            min_hist_snapshots=resolve_int_override("DV_MIN_HIST_SNAPSHOTS", MIN_HIST_VALUATION_SNAPSHOTS, lo=1, hi=20),
            max_positions=resolve_int_override("DV_MAX_POSITIONS", 15, lo=1, hi=50),
            max_total_exposure=resolve_float_override("DV_MAX_EXPOSURE", 1.0, lo=0.1, hi=1.0),
            cash_sweep_ticker=resolve_cash_sweep_ticker(default="SPY"),
            annual_review_bars=resolve_int_override("DV_ANNUAL_REVIEW_BARS", ANNUAL_REVIEW_BARS, lo=20, hi=2_000),
            max_tickers=max_tickers,
        )
        self._last_cfg = cfg
        return cfg

    def extra_reference_tickers(self, cfg: Any) -> list[str]:
        return sorted(set(SECTOR_TO_ETF.values()) | {"SPY", "QQQ"})

    def set_reference_data(self, ref_bars: dict[str, pd.DataFrame], cfg: Any = None) -> None:
        parsed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for tk, df in (ref_bars or {}).items():
            if df is None or df.empty or "Date" not in df.columns or "Close" not in df.columns:
                continue
            sym = str(tk).upper().strip()
            dates_d = series_to_day_i64(df["Date"])
            closes = df["Close"].to_numpy(dtype=float)
            highs = df["High"].to_numpy(dtype=float) if "High" in df.columns else closes
            roll_hi = _rolling_max(highs, LOOKBACK_52W_BARS)
            dd = np.where(
                np.isfinite(closes) & np.isfinite(roll_hi) & (roll_hi > 0.0),
                (closes / roll_hi) - 1.0,
                np.nan,
            )
            parsed[sym] = (dates_d, dd)
        self._ref_series = parsed

    def _ref_drawdown_as_of(self, symbol: str, as_of_d: int) -> float:
        entry = self._ref_series.get(str(symbol or "").upper().strip())
        if entry is None:
            return float("nan")
        dates_d, dd_arr = entry
        if len(dates_d) == 0:
            return float("nan")
        idx = int(np.searchsorted(dates_d, int(as_of_d), side="right")) - 1
        if idx < 0:
            return float("nan")
        val = _finite_float(dd_arr[idx])
        return val if math.isfinite(val) else float("nan")

    def prefetch_backtest_data(
        self,
        tickers: list[str],
        start_ts: pd.Timestamp,
        end_ts: pd.Timestamp,
        cfg: Any,
    ) -> None:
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
        return int(getattr(cfg, "min_strategy_bars", LOOKBACK_52W_BARS))

    def min_dollar_vol(self, cfg: Any) -> float:
        return float(getattr(cfg, "min_dollar_vol", 3_000_000.0))

    def precompute_history(
        self,
        df: pd.DataFrame,
        as_of_day: pd.Timestamp,
        cfg: Any,
    ) -> dict[str, Any] | None:
        pre = super().precompute_history(df, as_of_day, cfg)
        if pre is None:
            return None
        work = pre["work"]
        arrays = pre["arrays"]
        dates_d = pre["dates_d"]
        highs = arrays["high"]
        pre["roll_high_252"] = _rolling_max(highs, LOOKBACK_52W_BARS)
        pre["split_events"] = _extract_split_events_from_df(work, dates_d)
        return pre

    def _hist_ev_ebit_cached(
        self,
        ticker: str,
        timeline: FundamentalTimeline,
        dates_d: np.ndarray,
        closes: np.ndarray,
        split_events: list[tuple[int, float]],
        current_filed_d: int,
        min_snapshots: int,
    ) -> tuple[float, int]:
        key = (ticker, int(current_filed_d), int(dates_d[0]) if len(dates_d) else 0, len(split_events))
        cached = self._hist_ev_cache.get(key)
        if cached is not None:
            return cached
        res = compute_historical_ev_ebit_median(
            timeline=timeline,
            dates_d=dates_d,
            closes=closes,
            split_events=split_events,
            current_filed_d=current_filed_d,
            min_snapshots=min_snapshots,
        )
        self._hist_ev_cache[key] = res
        return res

    def _build_entry_candidate(
        self,
        ticker: str,
        as_of_d: int,
        session_str: str,
        close_now: float,
        vol_now: float,
        dollar_vol: float,
        high_252: float,
        dates_d: np.ndarray,
        closes: np.ndarray,
        split_events: list[tuple[int, float]],
        sector: str,
        sector_rs_pct: float | None,
        cfg: Any,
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

        ev_res = evaluate_fundamentals(snap, sector=sector, cfg=cfg, for_holding=False)
        if not ev_res["qualified"]:
            return None

        # Current causal Market Cap, Enterprise Value, EV/EBIT, and FCF yield
        shares_now = _finite_float(snap.get("diluted_shares"))
        total_debt = _finite_float(snap.get("total_debt"))
        total_cash = _finite_float(snap.get("total_cash"))
        ttm_op = _finite_float(snap.get("ttm_op_income"))
        ttm_fcf = _finite_float(snap.get("ttm_fcf"))
        if not (
            math.isfinite(shares_now) and shares_now > 0.0
            and math.isfinite(total_debt) and math.isfinite(total_cash)
            and math.isfinite(ttm_op) and ttm_op > 0.0
            and math.isfinite(ttm_fcf) and ttm_fcf > 0.0
        ):
            return None

        p_end_d = int(snap.get("period_end_d", snap.get("filed_d", as_of_d)))
        split_mult = split_mult_after(split_events, p_end_d)
        market_cap = close_now * shares_now * split_mult
        if not (math.isfinite(market_cap) and market_cap >= float(getattr(cfg, "min_market_cap", 500_000_000.0))):
            return None

        ev = market_cap + total_debt - total_cash
        if not (math.isfinite(ev) and ev > 0.0):
            return None
        ev_to_ebit = float(ev / ttm_op)
        fcf_yield = float(ttm_fcf / ev)

        filed_d = int(snap.get("filed_d", as_of_d))
        hist_ev_ebit, hist_count = self._hist_ev_ebit_cached(
            ticker=tk,
            timeline=tl,
            dates_d=dates_d,
            closes=closes,
            split_events=split_events,
            current_filed_d=filed_d,
            min_snapshots=int(getattr(cfg, "min_hist_snapshots", MIN_HIST_VALUATION_SNAPSHOTS)),
        )

        # Causal 52-week drawdown + broad-market/sector-wide decline context
        drawdown_52w = (
            float((close_now / high_252) - 1.0)
            if math.isfinite(high_252) and high_252 > 0.0
            else float("nan")
        )
        spy_dd_52w = self._ref_drawdown_as_of("SPY", as_of_d)
        sec_etf = SECTOR_TO_ETF.get(str(sector or "").strip().lower(), "")
        sec_dd_52w = self._ref_drawdown_as_of(sec_etf, as_of_d) if sec_etf else float("nan")
        ctx = compute_dislocation_context(drawdown_52w, spy_dd_52w, sec_dd_52w)

        gp = _finite_float(ev_res["gross_profitability"])
        roic = _finite_float(ev_res["roic"])
        pio = int(round(_finite_float(ev_res["piotroski_score"])))

        return {
            "date": session_str,
            "ticker": tk,
            "close": float(close_now),
            "volume": float(vol_now),
            "dollar_volume": float(dollar_vol),
            "initial_stop": 0.0,
            "consol_low": 0.0,
            "consol_high": round(high_252, 2) if math.isfinite(high_252) else float(close_now),
            "conviction": 50.0,
            "potential": round(fcf_yield * 100.0, 2),
            "headroom_r": 0.0,
            "sector": sector or "Unknown",
            "sector_rs_pct": sector_rs_pct,
            "is_recovery_base": False,
            "cleanliness_score": round(min(100.0, max(0.0, (pio / 9.0) * 100.0)), 1),
            "market_cap": float(market_cap),
            "enterprise_value": float(ev),
            "piotroski_score": pio,
            "piotroski_available": int(ev_res["piotroski_available"]),
            "gross_profitability": gp,
            "roic": roic,
            "ttm_fcf": float(ttm_fcf),
            "rev_growth": _finite_float(ev_res["rev_growth"]),
            "op_margin": _finite_float(ev_res["op_margin"]),
            "op_margin_delta": _finite_float(ev_res["op_margin_delta"]),
            "ev_to_ebit": ev_to_ebit,
            "hist_ev_ebit_median": hist_ev_ebit,
            "hist_ev_ebit_count": int(hist_count),
            "fcf_yield": fcf_yield,
            "drawdown_52w": drawdown_52w,
            "spy_dd_52w": spy_dd_52w,
            "sector_dd_52w": sec_dd_52w,
            "external_drive_ratio": ctx["external_drive_ratio"],
            "dislocation_type": ctx["dislocation_type"],
            "filed_d": filed_d,
            "buy_eligible": False,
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
        closes = arrays["close"] if arrays is not None else work["Close"].to_numpy(dtype=float)
        highs = arrays["high"] if arrays is not None else work["High"].to_numpy(dtype=float)
        vols = arrays["volume"] if arrays is not None else work["Volume"].to_numpy(dtype=float)
        dates_d = series_to_day_i64(work["Date"])
        as_of_d = int(to_day_i64(as_of_day))

        close_now = float(closes[-1])
        vol_now = float(vols[-1])
        if not (math.isfinite(close_now) and close_now >= self.min_price(cfg) and vol_now > 0.0):
            return {"date": None}
        dvol = float(np.mean(closes[-20:] * vols[-20:]))
        if dvol < self.min_dollar_vol(cfg):
            return {"date": None}

        high_252 = float(np.nanmax(highs[-LOOKBACK_52W_BARS:]))
        split_events = _extract_split_events_from_df(work, dates_d)
        cand = self._build_entry_candidate(
            ticker=tk,
            as_of_d=as_of_d,
            session_str=day_i64_to_str(int(dates_d[-1])),
            close_now=close_now,
            vol_now=vol_now,
            dollar_vol=dvol,
            high_252=high_252,
            dates_d=dates_d,
            closes=closes,
            split_events=split_events,
            sector=sector,
            sector_rs_pct=sector_rs_pct,
            cfg=cfg,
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
        vols = arrays["volume"]
        dates_d = precomp["dates_d"]
        as_of_d = int(dates_d[bar_idx])

        close_now = float(closes[bar_idx])
        vol_now = float(vols[bar_idx])
        if not (math.isfinite(close_now) and close_now >= self.min_price(cfg) and vol_now > 0.0):
            return None
        c20 = closes[max(0, bar_idx - 19):bar_idx + 1]
        v20 = vols[max(0, bar_idx - 19):bar_idx + 1]
        dvol = float(np.mean(c20 * v20))
        if dvol < self.min_dollar_vol(cfg):
            return None

        roll_hi = precomp.get("roll_high_252")
        high_252 = (
            float(roll_hi[bar_idx])
            if roll_hi is not None
            else float(np.nanmax(arrays["high"][max(0, bar_idx - LOOKBACK_52W_BARS + 1):bar_idx + 1]))
        )
        split_events = precomp.get("split_events") or []
        return self._build_entry_candidate(
            ticker=tk,
            as_of_d=as_of_d,
            session_str=day_i64_to_str(as_of_d),
            close_now=close_now,
            vol_now=vol_now,
            dollar_vol=dvol,
            high_252=high_252,
            dates_d=dates_d[:bar_idx + 1],
            closes=closes[:bar_idx + 1],
            split_events=split_events,
            sector=sector,
            sector_rs_pct=sector_rs_pct,
            cfg=cfg,
        )

    def rank_candidates(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return screen_and_rank_opportunities(candidates, cfg=self._last_cfg)

    def accept_candidate(self, cand: dict[str, Any], cfg: Any) -> tuple[bool, str]:
        if not cand.get("buy_eligible", False):
            return False, str(cand.get("reject_reason") or "DV_NOT_ELIGIBLE")
        return True, ""

    def init_position_fields(self, cand: dict[str, Any], session_str: str) -> dict[str, Any]:
        fields = super().init_position_fields(cand, session_str)
        gp = _finite_float(cand.get("gross_profitability"))
        roic = _finite_float(cand.get("roic"))
        eve = _finite_float(cand.get("ev_to_ebit"))
        hist_eve = _finite_float(cand.get("hist_ev_ebit_median"))
        fy = _finite_float(cand.get("fcf_yield"))
        dd = _finite_float(cand.get("drawdown_52w"))
        fields.update({
            "piotroski_score": int(round(_finite_float(cand.get("piotroski_score")))) if math.isfinite(_finite_float(cand.get("piotroski_score"))) else None,
            "gross_profitability": round(gp, 4) if math.isfinite(gp) else None,
            "roic": round(roic, 4) if math.isfinite(roic) else None,
            "ev_to_ebit": round(eve, 2) if math.isfinite(eve) else None,
            "hist_ev_ebit_median": round(hist_eve, 2) if math.isfinite(hist_eve) else None,
            "fcf_yield": round(fy, 4) if math.isfinite(fy) else None,
            "entry_drawdown_52w": round(dd, 4) if math.isfinite(dd) else None,
            "dislocation_type": str(cand.get("dislocation_type") or "unknown"),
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
        as_of_d = int(to_day_i64(as_of_day))
        sector = str(pos.get("sector") or "")
        bars_held = int(pos.get("bars_held", 0))
        tl = self._get_timeline(tk)
        if tl is None:
            return None
        snap = tl.as_of(as_of_d)
        if snap is None:
            return None

        filed_d = int(snap.get("filed_d", -1))
        has_new_filing = filed_d > int(pos.get("last_checked_filed_d", -1))

        # Re-check fundamentals & permanent impairment whenever a new SEC filing lands
        ev_res: dict[str, Any] | None = None
        if has_new_filing:
            ev_res = evaluate_fundamentals(snap, sector=sector, cfg=cfg, for_holding=True)
            if not ev_res["hold_ok"]:
                return {"exit": True, "exit_reason": ev_res["exit_reason"]}

        # Check valuation normalization after >= annual_review_bars (~1 year)
        review_bars = int(getattr(cfg, "annual_review_bars", ANNUAL_REVIEW_BARS))
        if bars_held >= review_bars and bars_df is not None and not bars_df.empty and "Close" in bars_df.columns:
            dates_d = series_to_day_i64(bars_df["Date"])
            closes = bars_df["Close"].to_numpy(dtype=float)
            close_now = _finite_float(closes[-1])
            shares_now = _finite_float(snap.get("diluted_shares"))
            total_debt = _finite_float(snap.get("total_debt"))
            total_cash = _finite_float(snap.get("total_cash"))
            ttm_op = _finite_float(snap.get("ttm_op_income"))
            split_events = (
                precomputed.get("split_events")
                if isinstance(precomputed, dict) and precomputed.get("split_events") is not None
                else _extract_split_events_from_df(bars_df, dates_d)
            )
            if (
                math.isfinite(close_now) and close_now > 0.0
                and math.isfinite(shares_now) and shares_now > 0.0
                and math.isfinite(total_debt) and math.isfinite(total_cash)
                and math.isfinite(ttm_op) and ttm_op > 0.0
            ):
                p_end_d = int(snap.get("period_end_d", filed_d))
                mcap = close_now * shares_now * split_mult_after(split_events, p_end_d)
                ev = mcap + total_debt - total_cash
                if math.isfinite(ev) and ev > 0.0:
                    cur_eve = float(ev / ttm_op)
                    hist_eve, _ = self._hist_ev_ebit_cached(
                        ticker=tk,
                        timeline=tl,
                        dates_d=dates_d,
                        closes=closes,
                        split_events=split_events,
                        current_filed_d=filed_d,
                        min_snapshots=int(getattr(cfg, "min_hist_snapshots", MIN_HIST_VALUATION_SNAPSHOTS)),
                    )
                    if not math.isfinite(hist_eve):
                        hist_eve = _finite_float(pos.get("hist_ev_ebit_median"))
                    if math.isfinite(hist_eve) and hist_eve > 0.0 and cur_eve >= hist_eve:
                        return {
                            "exit": True,
                            "exit_reason": f"DV_VALUATION_NORMALIZED (ev_ebit={cur_eve:.1f}x>=hist={hist_eve:.1f}x)",
                        }

        if not has_new_filing or ev_res is None:
            return None

        gp = _finite_float(ev_res["gross_profitability"])
        roic = _finite_float(ev_res["roic"])
        pio = int(round(_finite_float(ev_res["piotroski_score"])))
        return {
            "update_fields": {
                "last_checked_filed_d": filed_d,
                "piotroski_score": pio,
                "gross_profitability": round(gp, 4) if math.isfinite(gp) else None,
                "roic": round(roic, 4) if math.isfinite(roic) else None,
            }
        }
