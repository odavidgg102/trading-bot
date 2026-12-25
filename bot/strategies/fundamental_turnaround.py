"""
Fundamental Turnaround Strategy (`fundamental_turnaround`, Daily 1D)
====================================================================
Orthogonal, point-in-time SEC EDGAR fundamental confirmation layered onto
the causal `reversal_breakout` entry/exit engine as a separate A/B account.

Hypothesis (vs pure price-only `reversal_breakout`):
- Pure OHLCV reversal breakouts buy every beaten-down stock squeezing above
  its 200-DMA, including shrinking-revenue value traps, cash-burning zombies,
  and serial equity diluters. Those dragged 2014–2022 performance below `QQQ`.
- Two modes controlled by `FT_MODE`:
  - **`boost` (default):** eliminates the hard-veto starvation problem seen
    in 2014–2026 (`VSAT`, `VST`, `SUPN`, `HCI`, `GE`, foreign issuers `TD`,
    `B`, `TSM` missing US 10-K/10-Q EDGAR filings):
      1. Missing or stale filings score neutral (`f_score_norm = 0.5`).
      2. Hard-rejects **only** severe equity dilution (`share_dilution_yoy > 0.20`
         by default) and distressed composites (`F <= 3/9` AND shrinking TTM
         revenue AND negative OCF/OpInc without improving FCF).
      3. Ranks via `rank_score * (0.75 + 0.50 * f_score_norm)` so strong
         turnarounds (`F=8/9 -> 1.19x`) outrank neutral (`1.00x`) and weak
         (`F=4/9 -> 0.97x`) setups without shrinking the opportunity set.
  - **`strict` (legacy A/B):** requires a fresh filing (`<= 450d`),
    `Piotroski F >= 5/9`, non-shrinking TTM revenue, positive OCF/OpInc or
    improving FCF, and `dilution <= 15%`, ranked by
    `rank_score * (0.5 + 0.5 * f_score_norm)`.

Runs in its own isolated $100,000 account alongside `reversal_breakout` for a
clean apples-to-apples comparison against both baseline and `QQQ`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any

import pandas as pd

from strategies._sec_fundamentals import (
    FundamentalTimeline,
    get_fundamental_timeline,
    prefetch_fundamental_timelines,
)
from strategies._common import resolve_bool_override
from strategies.reversal_breakout import ReversalBreakoutConfig, ReversalBreakoutStrategy
from time_utils import day_i64_to_str, to_day_i64


@dataclass(frozen=True)
class FundamentalTurnaroundConfig(ReversalBreakoutConfig):
    """Inherits all `reversal_breakout` parameters plus causal SEC EDGAR gates."""

    fundamental_mode: str = "boost"
    require_fundamentals: bool = True
    max_filing_age_days: int = 450
    min_piotroski_score: int = 5
    min_piotroski_available: int = 5
    require_non_shrinking_rev: bool = True
    require_cash_or_op_turnaround: bool = True
    max_share_dilution_yoy: float = 0.20

    @classmethod
    def from_env(cls, timeframe: str | None = None) -> "FundamentalTurnaroundConfig":
        base = ReversalBreakoutConfig.from_env(timeframe="daily")
        raw_mode = (os.environ.get("FT_MODE", "") or "boost").strip().lower()
        if raw_mode not in {"boost", "strict"}:
            raise ValueError(
                f"Unsupported FT_MODE '{raw_mode}'. Expected 'boost' or 'strict'."
            )
        default_dil = 0.20 if raw_mode == "boost" else 0.15
        return cls(
            **base.__dict__,
            fundamental_mode=raw_mode,
            require_fundamentals=resolve_bool_override("FT_REQUIRE_FUNDAMENTALS", True),
            max_filing_age_days=max(90, int(os.environ.get("FT_MAX_FILING_AGE_DAYS", 450))),
            min_piotroski_score=max(0, min(9, int(os.environ.get("FT_MIN_PIOTROSKI_SCORE", 5)))),
            min_piotroski_available=max(1, min(9, int(os.environ.get("FT_MIN_PIOTROSKI_AVAILABLE", 5)))),
            require_non_shrinking_rev=resolve_bool_override("FT_REQUIRE_NON_SHRINKING_REV", True),
            require_cash_or_op_turnaround=resolve_bool_override("FT_REQUIRE_CASH_OR_OP_TURNAROUND", True),
            max_share_dilution_yoy=max(0.0, float(os.environ.get("FT_MAX_SHARE_DILUTION_YOY", default_dil))),
        )


def _finite(val: Any) -> float | None:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def evaluate_fundamental_snapshot(
    snap: dict[str, float] | None,
    signal_day_i64: int,
    cfg: FundamentalTurnaroundConfig | Any,
) -> tuple[bool, str, dict[str, Any]]:
    """
    Pure, causal evaluation of a single point-in-time SEC filing snapshot.
    Returns `(accepted, skip_reason, enrichment_fields)`.
    """
    mode = str(getattr(cfg, "fundamental_mode", "boost") or "boost").strip().lower()
    is_boost = mode == "boost"
    req_fund = bool(getattr(cfg, "require_fundamentals", True))
    max_age = int(getattr(cfg, "max_filing_age_days", 450))
    min_f = int(getattr(cfg, "min_piotroski_score", 5))
    min_avail = int(getattr(cfg, "min_piotroski_available", 5))
    req_rev = bool(getattr(cfg, "require_non_shrinking_rev", True))
    req_cf_op = bool(getattr(cfg, "require_cash_or_op_turnaround", True))
    max_dil = float(getattr(cfg, "max_share_dilution_yoy", 0.20 if is_boost else 0.15))

    if snap is None:
        if (not is_boost) and req_fund:
            return False, "missing causal SEC EDGAR filing", {"fund_present": False, "f_score_norm": 0.0}
        return True, "", {"fund_present": False, "f_score_norm": 0.5}

    filed_d_f = _finite(snap.get("filed_d"))
    if filed_d_f is None:
        if (not is_boost) and req_fund:
            return False, "invalid SEC filing date", {"fund_present": False, "f_score_norm": 0.0}
        return True, "", {"fund_present": False, "f_score_norm": 0.5}

    filed_d = int(filed_d_f)
    if filed_d > int(signal_day_i64):
        return False, "non-causal filing date after signal", {"fund_present": False, "f_score_norm": 0.0}

    age_days = int(signal_day_i64) - filed_d
    f_score = _finite(snap.get("piotroski_score"))
    f_avail = _finite(snap.get("piotroski_available"))
    has_f = (
        f_score is not None
        and f_avail is not None
        and int(round(f_avail)) >= min_avail
        and f_avail > 0
    )
    f_norm = (
        max(0.0, min(1.0, f_score / f_avail))
        if (f_score is not None and f_avail is not None and f_avail > 0)
        else (0.5 if is_boost else 0.0)
    )
    rev_g = _finite(snap.get("rev_growth"))
    ttm_ocf = _finite(snap.get("ttm_ocf"))
    ttm_op = _finite(snap.get("ttm_op_income"))
    ttm_fcf = _finite(snap.get("ttm_fcf"))
    prev_fcf = _finite(snap.get("prev_ttm_fcf"))
    dil = _finite(snap.get("share_dilution_yoy"))
    gp_assets = _finite(snap.get("gross_profitability"))

    fields: dict[str, Any] = {
        "fund_present": True,
        "fund_filed_date": day_i64_to_str(filed_d),
        "fund_stale_days": age_days,
        "f_score": int(round(f_score)) if f_score is not None else None,
        "f_available": int(round(f_avail)) if f_avail is not None else 0,
        "f_score_norm": round(f_norm, 4),
        "rev_growth_pct": round(rev_g * 100.0, 2) if rev_g is not None else None,
        "gross_profitability": round(gp_assets, 4) if gp_assets is not None else None,
        "share_dilution_pct": round(dil * 100.0, 2) if dil is not None else None,
    }

    if age_days > max_age:
        if is_boost:
            return True, "", {"fund_present": False, "fund_filed_date": fields["fund_filed_date"], "fund_stale_days": age_days, "f_score_norm": 0.5}
        if req_fund:
            return False, f"stale SEC filing ({age_days}d > {max_age}d)", fields

    # Boost mode: keep neutral on partial/missing fields, veto only severe dilution
    # or confirmed distressed composites (weak F-Score + shrinking rev + no cash inflection).
    if is_boost:
        if max_dil > 0.0 and dil is not None and dil > max_dil:
            return False, f"excess equity dilution ({dil * 100.0:+.1f}% YoY > {max_dil * 100.0:.0f}%)", fields
        distressed_f_cutoff = min(4, min_f) if min_f > 0 else 0
        weak_f = bool(distressed_f_cutoff > 0 and has_f and f_norm + 1e-9 < float(distressed_f_cutoff) / 9.0)
        shrinking_rev = bool(rev_g is not None and rev_g < 0.0)
        cf_ok = (ttm_ocf is not None and ttm_ocf > 0.0)
        op_ok = (ttm_op is not None and ttm_op > 0.0)
        fcf_improving = (ttm_fcf is not None and prev_fcf is not None and ttm_fcf > prev_fcf)
        no_inflection = (
            any(v is not None for v in (ttm_ocf, ttm_op, ttm_fcf))
            and not (cf_ok or op_ok or fcf_improving)
        )
        if weak_f and shrinking_rev and no_inflection:
            return (
                False,
                (
                    f"distressed SEC composite (F={int(round(f_score))}/{int(round(f_avail))}, "
                    f"rev={rev_g * 100.0:+.1f}% YoY, negative OCF/OpInc without FCF inflection)"
                ),
                fields,
            )
        if not has_f:
            fields["f_score_norm"] = 0.5
        return True, "", fields

    # Strict mode: hard binary confirmation on all textbook turnaround criteria.
    # 1. Piotroski (2000) F-Score turnaround threshold (normalized for partial availability)
    if min_f > 0:
        if not has_f:
            if req_fund:
                avail_int = int(round(f_avail)) if f_avail is not None else 0
                return False, f"insufficient Piotroski data ({avail_int}/{min_avail})", fields
        else:
            req_ratio = float(min_f) / 9.0
            if f_norm + 1e-9 < req_ratio:
                return (
                    False,
                    f"weak Piotroski F-Score ({int(round(f_score))}/{int(round(f_avail))}, need >= {min_f}/9)",
                    fields,
                )

    # 2. Non-shrinking top line (avoid shrinking-revenue dead-cat bounces)
    if req_rev:
        if rev_g is None:
            if req_fund:
                return False, "missing YoY revenue growth", fields
        elif rev_g < 0.0:
            return False, f"shrinking TTM revenue ({rev_g * 100.0:+.1f}% YoY)", fields

    # 3. Cash-flow / operating profitability or YoY FCF inflection
    if req_cf_op:
        cf_ok = (ttm_ocf is not None and ttm_ocf > 0.0)
        op_ok = (ttm_op is not None and ttm_op > 0.0)
        fcf_improving = (ttm_fcf is not None and prev_fcf is not None and ttm_fcf > prev_fcf)
        if not (cf_ok or op_ok or fcf_improving):
            if req_fund or any(v is not None for v in (ttm_ocf, ttm_op, ttm_fcf)):
                return False, "negative OCF/OpInc without FCF inflection", fields

    # 4. Guard against chronic equity-dilution traps
    if max_dil > 0.0 and dil is not None and dil > max_dil:
        return False, f"excess equity dilution ({dil * 100.0:+.1f}% YoY > {max_dil * 100.0:.0f}%)", fields

    return True, "", fields


class FundamentalTurnaroundStrategy(ReversalBreakoutStrategy):
    """
    `reversal_breakout` timing & risk/exit lifecycle paired with point-in-time
    SEC EDGAR fundamental confirmation (Piotroski F-Score, revenue stability,
    cash/operating inflection, and dilution guard).
    """

    name = "fundamental_turnaround"
    timeframe = "daily"
    universe_scope = "all"
    description = (
        "Reversal Squeeze Breakout + causal SEC EDGAR fundamentals "
        "(FT_MODE=boost default: neutral missing/stale filings, veto >20% dilution or "
        "distressed F<=3 + shrinking rev + negative OCF/OpInc/FCF, rank by "
        "rank_score * (0.75 + 0.50*F_norm); FT_MODE=strict restores hard F>=5/9 & rev>=0% gates)."
    )

    def __init__(self) -> None:
        super().__init__()
        self._timelines: dict[str, FundamentalTimeline | None] = {}

    def prepare_config(
        self,
        timeframe: str | None = None,
        max_tickers: int | None = None,
    ) -> FundamentalTurnaroundConfig:
        self.enforce_timeframe(timeframe)
        cfg = FundamentalTurnaroundConfig.from_env(timeframe="daily")
        if max_tickers is not None:
            return FundamentalTurnaroundConfig(**{**cfg.__dict__, "max_tickers": int(max_tickers)})
        return cfg

    def prefetch_backtest_data(
        self,
        tickers: list[str],
        start_ts: pd.Timestamp,
        end_ts: pd.Timestamp,
        cfg: Any,
    ) -> None:
        if not tickers:
            return
        loaded = prefetch_fundamental_timelines(tickers)
        for tk, tl in loaded.items():
            self._timelines[str(tk).upper().strip()] = tl

    def _get_timeline(self, ticker: str) -> FundamentalTimeline | None:
        tk = str(ticker or "").upper().strip().replace(".", "-")
        if not tk:
            return None
        if tk in self._timelines:
            return self._timelines[tk]
        tl = get_fundamental_timeline(tk)
        self._timelines[tk] = tl
        return tl

    def _ensure_fundamentals(self, cand: dict[str, Any], cfg: Any) -> tuple[bool, str]:
        if cand.get("_fund_checked"):
            return bool(cand.get("_fund_ok", False)), str(cand.get("_fund_reason", ""))

        tk = str(cand.get("ticker") or "").upper().strip()
        sig_dt = cand.get("date")
        if not tk or sig_dt is None:
            ok, reason = (not bool(getattr(cfg, "require_fundamentals", True))), "missing ticker or signal date"
            cand["_fund_checked"] = True
            cand["_fund_ok"] = ok
            cand["_fund_reason"] = reason
            return ok, reason

        sig_i64 = to_day_i64(sig_dt)
        tl = self._get_timeline(tk)
        snap = tl.as_of(sig_i64) if tl is not None else None
        ok, reason, fields = evaluate_fundamental_snapshot(snap, sig_i64, cfg)
        cand.update(fields)

        mode = str(getattr(cfg, "fundamental_mode", "boost") or "boost").strip().lower()
        base_lead = float(
            cand.get("rank_score")
            if cand.get("rank_score") is not None
            else (cand.get("turnaround_lead_score", 0.0) or 0.0)
        )
        f_norm = float(fields.get("f_score_norm", 0.5 if mode == "boost" else 0.0) or 0.0)
        mult = (0.75 + 0.50 * f_norm) if mode == "boost" else (0.5 + 0.5 * f_norm)
        cand["fund_lead_score"] = round(base_lead * mult, 6)
        cand["fundamental_mode"] = mode
        cand["_fund_checked"] = True
        cand["_fund_ok"] = ok
        cand["_fund_reason"] = reason
        return ok, reason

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
        cand = super().evaluate_precomputed_entry(
            precomp=precomp,
            bar_idx=bar_idx,
            cfg=cfg,
            bench_close=bench_close,
            sector=sector,
            sector_rs_pct=sector_rs_pct,
            is_backtest=is_backtest,
        )
        if cand is None:
            return None
        tk = str(precomp.get("ticker") or cand.get("ticker") or "").upper().strip()
        if tk:
            cand["ticker"] = tk
            ok, _ = self._ensure_fundamentals(cand, cfg)
            if not ok:
                return None
        return cand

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
        cand = super().evaluate_entry(
            df=df,
            as_of_day=as_of_day,
            cfg=cfg,
            bench_close=bench_close,
            sector=sector,
            sector_rs_pct=sector_rs_pct,
            is_backtest=is_backtest,
            pre_cleaned=pre_cleaned,
        )
        if cand.get("date") is None:
            return cand
        tk = str(df.attrs.get("ticker") or cand.get("ticker") or "").upper().strip()
        if tk:
            cand["ticker"] = tk
            ok, reason = self._ensure_fundamentals(cand, cfg)
            if not ok:
                return {"date": None, "skip_reason": reason}
        return cand

    def accept_candidate(self, cand: dict[str, Any], cfg: Any) -> tuple[bool, str]:
        ok, reason = super().accept_candidate(cand, cfg)
        if not ok:
            return False, reason
        return self._ensure_fundamentals(cand, cfg)

    def rank_key(self, cand: dict[str, Any]) -> tuple[Any, ...]:
        score = cand.get("fund_lead_score")
        if score is None:
            mode = str(cand.get("fundamental_mode", "boost") or "boost").strip().lower()
            base_lead = float(
                cand.get("rank_score")
                if cand.get("rank_score") is not None
                else (cand.get("turnaround_lead_score", 0.0) or 0.0)
            )
            f_norm = float(cand.get("f_score_norm", 0.5) or 0.5)
            mult = (0.75 + 0.50 * f_norm) if mode == "boost" else (0.5 + 0.5 * f_norm)
            score = base_lead * mult
        return (
            -float(score),
            -float(cand.get("f_score_norm", 0.0) or 0.0),
            -float(cand.get("accum_ratio", -1e9)),
            str(cand.get("ticker", "")),
        )

    def rank_candidates(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(candidates, key=self.rank_key)

    def init_position_fields(self, cand: dict[str, Any], session_str: str) -> dict[str, Any]:
        fields = super().init_position_fields(cand, session_str)
        for k in (
            "f_score",
            "f_available",
            "f_score_norm",
            "rev_growth_pct",
            "gross_profitability",
            "share_dilution_pct",
            "fund_filed_date",
            "fund_lead_score",
        ):
            if k in cand and cand[k] is not None:
                fields[k] = cand[k]
        return fields
