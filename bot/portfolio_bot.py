"""
Breakout Paper-Trading Bot (Daily & Weekly Separate Accounts)
=============================================================
Simulates two independent $100,000 USD trading accounts:
  - Daily (1D): Executes every US trading day at 23:30 Israel time
    (16:30 ET after US market close). Sends Daily report Mon–Fri and
    adds Weekly summary on Fridays.
  - Weekly (1W): Executes every Friday at 23:30 Israel time (after Friday
    close). Sends Weekly report on Fridays.

Key trading mechanics:
  1. Strict Finviz + official NASDAQ/NYSE universe (zero fallback; fails loudly).
  2. Risk-based sizing: 1% equity risked per trade (`consol_low` initial stop),
     max 10 open positions, max 20% equity weight, max 1% of 20-bar avg dollar vol,
     integer shares, no margin.
  3. Real-market execution: slippage (`SLIPPAGE_BPS`), commissions (`max($5, $0.01/sh)`),
     halt/zero-volume bar guards, and Regular Trading Hours stop-market gaps
     (gap-down opens fill at `Open`).
  4. Trailing stop-loss via clean, strictly non-overlapping higher consolidation
     ranges confirmed after entry.
  5. Real Israeli Capital Gains Tax (25% real gain, Bank of Israel USD/ILS FX,
     Mozes FX separation, Section 92 intra-year netting & loss carryforward).
  6. Test Mode: supports `--as-of-date YYYY-MM-DD` and chronological replay
     `--sim-start YYYY-MM-DD --sim-end YYYY-MM-DD`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import math
import os
import re
import sys
import time
import traceback
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from israeli_tax import (
    ISRAEL_CAP_GAINS_TAX_RATE,
    FxRateProvider,
    IsraeliTaxLedger,
    compute_mozes_real_ils_gain_loss,
)
from scanner import (
    SECTOR_TO_ETF,
    fetch_daily_raw_batch,
    fetch_single_symbol_daily,
    finalize_bars,
    get_historical_sp500_universe,
    get_historical_sp500_window_snapshots,
    get_historical_window_snapshots_with_sectors,
    get_universe,
)
from strategies import (
    BaseStrategy,
    BaseStrategyConfig,
    get_all_strategies,
    get_strategy,
    list_strategies,
)
from strategies._common import extract_split_events, split_mult_after
from synthetic_etfs import IRX_TICKER, backfill_leveraged_etfs, extra_calendar_days_for_span
from telegram_report import format_report_text, send_failure_alert, send_telegram_report
from time_utils import (
    _log,
    current_market_day,
    prepare_ohlcv_df,
    series_to_day_i64,
    to_day_i64,
    to_naive_market_series,
    to_naive_market_ts,
)

INITIAL_CAPITAL = 100_000.0
MAX_POSITIONS = 10
RISK_PCT_PER_TRADE = 0.01
MAX_POSITION_WEIGHT = 0.20
MAX_LIQUIDITY_PARTICIPATION = 0.01
MIN_POSITION_NOTIONAL = 1_000.0
SLIPPAGE_BPS = float(os.environ.get("SLIPPAGE_BPS", 5.0))
MIN_COMMISSION = 5.0
PER_SHARE_COMMISSION = 0.01
ISRAEL_TZ = ZoneInfo("Asia/Jerusalem")


def _configure_unbuffered_output() -> None:
    """Ensure stdout/stderr flush line-by-line in CI (GitHub Actions) and terminals."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(line_buffering=True)
            except Exception:
                pass


MAX_COMMISSION_PCT = 0.01  # IBKR Pro Fixed 1% notional cap


def calc_commission(
    shares: int,
    *,
    split_factor: float = 1.0,
    notional: float | None = None,
) -> float:
    """
    Compute per-side commission `max($5.00, $0.01/share)` on real historical share units.
    When backtesting backward split-adjusted OHLCV, pass `split_factor` (cumulative
    splits strictly after the trade date) so a split-adjusted `$1.26` ETF does not
    pay `$0.01` per post-split share (~40x-80x overstated commissions).
    If `notional` is provided, also caps commission at `MAX_COMMISSION_PCT` (1%).
    """
    sf = float(split_factor) if (split_factor is not None and math.isfinite(float(split_factor)) and float(split_factor) > 1e-6) else 1.0
    eff_shares = float(shares) / sf
    comm = max(MIN_COMMISSION, PER_SHARE_COMMISSION * eff_shares)
    if notional is not None and math.isfinite(float(notional)) and float(notional) > 0.0:
        comm = min(comm, max(MIN_COMMISSION, float(notional) * MAX_COMMISSION_PCT))
    return round(comm, 2)


def _split_factor_after_day(
    precomp: dict[str, Any] | None,
    raw_df: pd.DataFrame | None,
    session_day_i64: int,
) -> float:
    """
    Cumulative split factor strictly after `session_day_i64` for converting
    backward split-adjusted share counts back into historical real share counts
    when calculating brokerage commissions. Always returns 1.0 on the latest live bar.
    """
    splits_arr: Any = None
    dates_d: Any = None
    if precomp is not None:
        arr = precomp.get("arrays") or {}
        if "splits" in arr and "dates_d" in precomp:
            splits_arr = arr["splits"]
            dates_d = precomp["dates_d"]
    if (
        splits_arr is None
        and raw_df is not None
        and not raw_df.empty
        and "Stock Splits" in raw_df.columns
        and "Date" in raw_df.columns
    ):
        splits_arr = np.nan_to_num(raw_df["Stock Splits"].to_numpy(dtype=float), nan=0.0)
        dates_d = series_to_day_i64(to_naive_market_series(raw_df["Date"]))
    if splits_arr is None or dates_d is None or len(splits_arr) == 0:
        return 1.0
    events = extract_split_events(dates_d, splits_arr)
    mult = split_mult_after(events, int(session_day_i64))
    return mult if (np.isfinite(mult) and mult > 1e-6) else 1.0


def compute_shares_for_entry(
    equity: float,
    cash: float,
    raw_entry_price: float,
    initial_stop: float,
    avg_dollar_volume: float,
    slippage_bps: float = SLIPPAGE_BPS,
    risk_pct: float = RISK_PCT_PER_TRADE,
    max_position_weight: float = MAX_POSITION_WEIGHT,
    split_factor: float = 1.0,
) -> tuple[int, float, float]:
    """Compute real-market integer share count, slipped entry fill, and commission."""
    slip = slippage_bps / 10_000.0
    fill_price = round(raw_entry_price * (1.0 + slip), 4)
    risk_per_share = fill_price - initial_stop
    if fill_price <= 0 or risk_per_share <= 0 or risk_per_share / fill_price < 0.005:
        return 0, fill_price, 0.0

    risk_budget = equity * max(0.001, float(risk_pct))
    shares_risk = int(math.floor(risk_budget / risk_per_share))
    shares_cap = int(math.floor((equity * max(0.01, float(max_position_weight))) / fill_price))
    shares_liq = int(math.floor((avg_dollar_volume * MAX_LIQUIDITY_PARTICIPATION) / fill_price)) if avg_dollar_volume > 0 else shares_cap

    max_affordable = int(math.floor((cash - MIN_COMMISSION) / fill_price))
    shares = max(0, min(shares_risk, shares_cap, shares_liq, max_affordable))

    while shares > 0:
        notional = shares * fill_price
        comm = calc_commission(shares, split_factor=split_factor, notional=notional)
        if notional < MIN_POSITION_NOTIONAL:
            return 0, fill_price, 0.0
        if notional + comm <= cash + 1e-6:
            return shares, fill_price, comm
        shares -= 1
    return 0, fill_price, 0.0


def compute_shares_for_notional_pct(
    equity: float,
    cash: float,
    raw_entry_price: float,
    target_pct: float,
    avg_dollar_volume: float,
    current_pos_shares: int = 0,
    max_position_weight: float = 0.25,
    slippage_bps: float = SLIPPAGE_BPS,
    split_factor: float = 1.0,
) -> tuple[int, float, float]:
    """Compute integer share lot targeting `target_pct` of portfolio equity (with liquidity & cash caps)."""
    slip = slippage_bps / 10_000.0
    fill_price = round(raw_entry_price * (1.0 + slip), 4)
    if fill_price <= 0 or target_pct <= 0 or equity <= 0:
        return 0, fill_price, 0.0

    target_notional = equity * target_pct
    shares_target = int(math.floor(target_notional / fill_price))
    max_total_shares = int(math.floor((equity * max_position_weight) / fill_price))
    shares_cap = max(0, max_total_shares - int(current_pos_shares))
    shares_liq = (
        int(math.floor((avg_dollar_volume * MAX_LIQUIDITY_PARTICIPATION) / fill_price))
        if avg_dollar_volume > 0
        else max_total_shares
    )
    max_affordable = int(math.floor(max(0.0, cash - MIN_COMMISSION) / fill_price))
    shares = max(0, min(shares_target, shares_cap, shares_liq, max_affordable))

    min_lot_notional = max(100.0, min(MIN_POSITION_NOTIONAL, target_notional * 0.5))
    while shares > 0:
        notional = shares * fill_price
        comm = calc_commission(shares, split_factor=split_factor, notional=notional)
        if notional < min_lot_notional:
            return 0, fill_price, 0.0
        if notional + comm <= cash + 1e-6:
            return shares, fill_price, comm
        shares -= 1
    return 0, fill_price, 0.0


def evaluate_stop_on_bar(
    open_price: float,
    low_price: float,
    volume: float,
    current_stop: float,
    has_trailed: bool,
    slippage_bps: float = SLIPPAGE_BPS,
) -> tuple[bool, float, str]:
    """
    Real Regular Trading Hours (RTH) stop-market execution:
      - Unarmed stop (`current_stop <= 0`) or zero-volume / halted bar cannot execute.
      - Gap-down open (Open <= stop) fills at Open minus slippage.
      - Intraday breach (Low <= stop) fills at stop minus slippage.
    """
    if current_stop <= 0 or volume <= 0 or not np.isfinite(open_price) or not np.isfinite(low_price):
        return False, 0.0, ""
    slip = slippage_bps / 10_000.0
    if open_price <= current_stop:
        fill = round(max(0.01, open_price * (1.0 - slip)), 4)
        reason = "TRAILING_GAP_STOP" if has_trailed else "GAP_DOWN_STOP"
        return True, fill, reason
    if low_price <= current_stop:
        fill = round(max(0.01, current_stop * (1.0 - slip)), 4)
        reason = "TRAILING_CONSOL_STOP" if has_trailed else "INITIAL_STOP"
        return True, fill, reason
    return False, 0.0, ""


def _compute_benchmark_after_tax(
    base_price: float,
    cur_price: float,
    base_fx: float,
    cur_fx: float,
    initial_capital: float = INITIAL_CAPITAL,
    tax_rate: float = ISRAEL_CAP_GAINS_TAX_RATE,
) -> float:
    """Normalized buy-and-hold benchmark net of 25% Israeli Mozes real capital gains tax."""
    if base_price <= 0 or cur_price <= 0 or base_fx <= 0 or cur_fx <= 0:
        return round(initial_capital, 2)
    gross_usd_value = initial_capital * (cur_price / base_price)
    shares_equiv = initial_capital / base_price
    mozes = compute_mozes_real_ils_gain_loss(
        entry_price=base_price,
        exit_price=cur_price,
        shares=shares_equiv,
        entry_commission=0.0,
        exit_commission=0.0,
        entry_fx=base_fx,
        exit_fx=cur_fx,
    )
    tax_ils = max(0.0, float(mozes["real_gain_ils"]) * tax_rate)
    tax_usd = tax_ils / cur_fx
    return round(gross_usd_value - tax_usd, 2)


def _estimate_portfolio_liquidation_tax_usd(
    open_positions: list[dict[str, Any]],
    tax_ledger: IsraeliTaxLedger,
    session_date: str,
    session_fx: float,
    split_factors: dict[str, float] | None = None,
) -> tuple[float, float]:
    """
    Estimate `(exit_tax_usd, exit_commissions_usd)` if every open position were
    liquidated at `current_price` on `session_date`, respecting Sec. 92 netting,
    active loss carryforward, and Mozes FX neutralization without mutating state.
    """
    if not open_positions or session_fx <= 0:
        return 0.0, 0.0
    sim_ledger = IsraeliTaxLedger.from_dict(tax_ledger.to_dict())
    est_tax_usd = 0.0
    est_exit_comm = 0.0
    for p in open_positions:
        shares = int(p.get("shares", 0) or 0)
        entry_px = float(p.get("entry_price", 0.0) or 0.0)
        cur_px = float(p.get("current_price", entry_px) or entry_px)
        entry_fx = float(p.get("entry_fx", session_fx) or session_fx)
        entry_comm = float(p.get("entry_commission", 0.0) or 0.0)
        if shares <= 0 or entry_px <= 0 or cur_px <= 0 or entry_fx <= 0:
            continue
        tk = str(p.get("ticker", "")).upper().strip()
        sf = float((split_factors or {}).get(tk, 1.0))
        exit_comm = calc_commission(shares, split_factor=sf, notional=shares * cur_px)
        est_exit_comm += exit_comm
        t_info = sim_ledger.record_closed_trade(
            exit_date=session_date,
            entry_price=entry_px,
            exit_price=cur_px,
            shares=shares,
            entry_commission=entry_comm,
            exit_commission=exit_comm,
            entry_fx=entry_fx,
            exit_fx=session_fx,
        )
        est_tax_usd += float(t_info["tax_delta_usd"])
    return round(est_tax_usd, 2), round(est_exit_comm, 2)


def compute_portfolio_summary(
    initial_capital: float,
    cash: float,
    open_positions: list[dict[str, Any]],
    closed_trades: list[dict[str, Any]],
    equity_curve: list[dict[str, Any]],
    tax_ledger: IsraeliTaxLedger,
    timeframe: str,
    session_date: str | None = None,
    session_fx: float | None = None,
) -> dict[str, Any]:
    stock_open = [p for p in open_positions if not p.get("is_cash_sweep")]
    sweep_open = [p for p in open_positions if p.get("is_cash_sweep")]
    stock_closed = [
        t for t in closed_trades
        if not t.get("is_cash_sweep") and t.get("exit_reason") != "CASH_SWEEP_FUND_ENTRY"
    ]

    invested_value = round(sum(p["shares"] * p["current_price"] for p in open_positions), 2)
    cash_sweep_value = round(sum(p["shares"] * p["current_price"] for p in sweep_open), 2)
    total_equity = round(cash + invested_value, 2)
    total_profit_usd = round(total_equity - initial_capital, 2)
    total_return_pct = round((total_profit_usd / initial_capital) * 100.0, 2) if initial_capital else 0.0

    ref_date_ts: pd.Timestamp | None = None
    if equity_curve and equity_curve[-1].get("date"):
        ref_date_ts = pd.Timestamp(str(equity_curve[-1]["date"]))

    trade_views: list[dict[str, float]] = []
    realized_wins = 0
    realized_losses = 0
    realized_pnl_usd = 0.0
    for t in stock_closed:
        pnl = float(t["net_usd_gain"])
        realized_pnl_usd += pnl
        if pnl > 0:
            realized_wins += 1
        else:
            realized_losses += 1
        trade_views.append({
            "pnl_usd": pnl,
            "r_multiple": float(t.get("r_multiple", 0.0)),
            "duration_days": float(t.get("duration_days", 0.0)),
            "duration_bars": float(t.get("duration_bars", 0.0)),
        })

    open_wins = 0
    open_losses = 0
    unrealized_pnl_usd = 0.0
    for p in stock_open:
        shares = int(p.get("shares", 0) or 0)
        entry_px = float(p.get("entry_price", 0.0) or 0.0)
        cur_px = float(p.get("current_price", entry_px) or entry_px)
        entry_comm = float(p.get("entry_commission", 0.0) or 0.0)
        if entry_px > 0 and shares > 0:
            open_pnl = (cur_px - entry_px) * shares - entry_comm
        else:
            open_pnl = float(p.get("unrealized_pnl_usd", 0.0) or 0.0) - entry_comm
        unrealized_pnl_usd += open_pnl
        if open_pnl > 0:
            open_wins += 1
        else:
            open_losses += 1

        init_stop = float(p.get("initial_stop", 0.0) or 0.0)
        if init_stop > 0.0 and entry_px > init_stop and shares > 0:
            init_risk = max(1.0, (entry_px - init_stop) * shares)
        elif entry_px > 0 and shares > 0:
            init_risk = max(1.0, entry_px * shares * 0.10)
        else:
            init_risk = 1.0
        open_r = round(open_pnl / init_risk, 2)

        if ref_date_ts is not None and p.get("entry_date"):
            open_days = float(max(0, (ref_date_ts - pd.Timestamp(str(p["entry_date"]))).days))
        else:
            open_days = float(p.get("duration_days", p.get("bars_held", 0)) or 0)
        open_bars = float(max(1, int(p.get("bars_held", 0) or 0)))

        trade_views.append({
            "pnl_usd": open_pnl,
            "r_multiple": open_r,
            "duration_days": open_days,
            "duration_bars": open_bars,
        })

    closed_count = len(stock_closed)
    open_count = len(stock_open)
    total_trades = len(trade_views)
    wins = [t for t in trade_views if t["pnl_usd"] > 0]
    losses = [t for t in trade_views if t["pnl_usd"] <= 0]
    win_rate_pct = round((len(wins) / total_trades) * 100.0, 1) if total_trades > 0 else 0.0

    gross_wins = sum(t["pnl_usd"] for t in wins)
    gross_losses = abs(sum(t["pnl_usd"] for t in losses))
    profit_factor = (
        round(min(99.9, gross_wins / gross_losses), 2)
        if gross_losses > 0
        else (99.9 if gross_wins > 0 else 0.0)
    )

    avg_win_usd = round(gross_wins / len(wins), 2) if wins else 0.0
    avg_loss_usd = round(-gross_losses / len(losses), 2) if losses else 0.0
    payoff_ratio = round(avg_win_usd / abs(avg_loss_usd), 2) if avg_loss_usd < 0 else 0.0
    avg_r_multiple = round(float(np.mean([t["r_multiple"] for t in trade_views])), 2) if trade_views else 0.0

    avg_duration_days = round(float(np.mean([t["duration_days"] for t in trade_views])), 1) if trade_views else 0.0
    avg_duration_bars = round(float(np.mean([t["duration_bars"] for t in trade_views])), 1) if trade_views else 0.0

    # Drawdown & Sharpe ratio from equity curve
    if equity_curve:
        eq_series = pd.Series([float(p["equity"]) for p in equity_curve], dtype=float)
        peaks = eq_series.cummax()
        dd_usd = (peaks - eq_series).clip(lower=0.0)
        dd_pct = pd.Series(
            np.where(peaks > 0, (dd_usd / peaks) * 100.0, 0.0),
            index=eq_series.index,
            dtype=float,
        )
        current_dd_usd = round(float(dd_usd.iloc[-1]), 2)
        current_dd_pct = round(float(dd_pct.iloc[-1]), 2)
        max_dd_usd = round(float(dd_usd.max()), 2)
        max_dd_pct = round(float(dd_pct.max()), 2)

        rets = eq_series.pct_change().dropna()
        ann_factor = 52.0 if timeframe == "weekly" else 252.0
        if len(rets) >= 2 and float(rets.std(ddof=1)) > 0:
            sharpe = round(float((rets.mean() / rets.std(ddof=1)) * np.sqrt(ann_factor)), 2)
        else:
            sharpe = 0.0
    else:
        current_dd_usd = current_dd_pct = max_dd_usd = max_dd_pct = sharpe = 0.0

    # CAGR & Calmar ratio (real annualized compounding vs worst drawdown)
    cagr_pct = 0.0
    if len(equity_curve) >= 2 and initial_capital > 0 and total_equity > 0:
        d0 = pd.Timestamp(str(equity_curve[0]["date"]))
        d1 = pd.Timestamp(str(equity_curve[-1]["date"]))
        years = max(0.0, (d1 - d0).days / 365.25)
        if years >= 0.1:
            cagr_pct = round(((total_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0, 2)
    calmar_ratio = round(cagr_pct / max_dd_pct, 2) if max_dd_pct > 0 else 0.0

    # Fair after-tax liquidation metrics (net of latent exit tax on open positions)
    last_pt = equity_curve[-1] if equity_curve else {}
    est_exit_tax_usd = 0.0
    est_exit_comm_usd = 0.0
    eff_date = session_date or (str(last_pt["date"]) if last_pt.get("date") else None)
    if open_positions and eff_date and session_fx is not None and session_fx > 0:
        est_exit_tax_usd, est_exit_comm_usd = _estimate_portfolio_liquidation_tax_usd(
            open_positions=open_positions,
            tax_ledger=tax_ledger,
            session_date=eff_date,
            session_fx=session_fx,
        )
    after_exit_tax_equity = round(total_equity - est_exit_tax_usd - est_exit_comm_usd, 2)
    after_exit_tax_return_pct = (
        round(((after_exit_tax_equity / initial_capital) - 1.0) * 100.0, 2)
        if initial_capital
        else 0.0
    )

    spy_pre_eq = float(last_pt.get("benchmark_spy_norm", initial_capital)) if last_pt else initial_capital
    spy_tax_eq = (
        float(last_pt["benchmark_spy_after_tax"])
        if last_pt and last_pt.get("benchmark_spy_after_tax") is not None
        else None
    )
    qqq_pre_eq = (
        float(last_pt["benchmark_qqq_norm"])
        if last_pt and last_pt.get("benchmark_qqq_norm") is not None
        else None
    )
    qqq_tax_eq = (
        float(last_pt["benchmark_qqq_after_tax"])
        if last_pt and last_pt.get("benchmark_qqq_after_tax") is not None
        else None
    )
    qld_pre_eq = (
        float(last_pt["benchmark_qld_norm"])
        if last_pt and last_pt.get("benchmark_qld_norm") is not None
        else None
    )
    qld_tax_eq = (
        float(last_pt["benchmark_qld_after_tax"])
        if last_pt and last_pt.get("benchmark_qld_after_tax") is not None
        else None
    )
    tqqq_pre_eq = (
        float(last_pt["benchmark_tqqq_norm"])
        if last_pt and last_pt.get("benchmark_tqqq_norm") is not None
        else None
    )
    tqqq_tax_eq = (
        float(last_pt["benchmark_tqqq_after_tax"])
        if last_pt and last_pt.get("benchmark_tqqq_after_tax") is not None
        else None
    )

    out: dict[str, Any] = {
        "initial_capital": round(initial_capital, 2),
        "cash": round(cash, 2),
        "invested_value": invested_value,
        "cash_sweep_value": cash_sweep_value,
        "total_equity": total_equity,
        "total_profit_usd": total_profit_usd,
        "total_return_pct": total_return_pct,
        "cagr_pct": cagr_pct,
        "calmar_ratio": calmar_ratio,
        "estimated_exit_tax_usd": est_exit_tax_usd,
        "after_exit_tax_equity": after_exit_tax_equity,
        "after_exit_tax_return_pct": after_exit_tax_return_pct,
        "spy_pre_tax_equity": round(spy_pre_eq, 2),
        "spy_after_tax_equity": round(spy_tax_eq, 2) if spy_tax_eq is not None else None,
        "spy_after_tax_return_pct": (
            round(((spy_tax_eq / initial_capital) - 1.0) * 100.0, 2)
            if spy_tax_eq is not None and initial_capital
            else None
        ),
        "qqq_pre_tax_equity": round(qqq_pre_eq, 2) if qqq_pre_eq is not None else None,
        "qqq_after_tax_equity": round(qqq_tax_eq, 2) if qqq_tax_eq is not None else None,
        "qqq_after_tax_return_pct": (
            round(((qqq_tax_eq / initial_capital) - 1.0) * 100.0, 2)
            if qqq_tax_eq is not None and initial_capital
            else None
        ),
        "qld_pre_tax_equity": round(qld_pre_eq, 2) if qld_pre_eq is not None else None,
        "qld_after_tax_equity": round(qld_tax_eq, 2) if qld_tax_eq is not None else None,
        "qld_after_tax_return_pct": (
            round(((qld_tax_eq / initial_capital) - 1.0) * 100.0, 2)
            if qld_tax_eq is not None and initial_capital
            else None
        ),
        "tqqq_pre_tax_equity": round(tqqq_pre_eq, 2) if tqqq_pre_eq is not None else None,
        "tqqq_after_tax_equity": round(tqqq_tax_eq, 2) if tqqq_tax_eq is not None else None,
        "tqqq_after_tax_return_pct": (
            round(((tqqq_tax_eq / initial_capital) - 1.0) * 100.0, 2)
            if tqqq_tax_eq is not None and initial_capital
            else None
        ),
        "total_trades": total_trades,
        "closed_trades_count": closed_count,
        "open_positions_count": open_count,
        "stock_positions_count": open_count,
        "wins": len(wins),
        "losses": len(losses),
        "realized_wins": realized_wins,
        "realized_losses": realized_losses,
        "open_wins": open_wins,
        "open_losses": open_losses,
        "realized_pnl_usd": round(realized_pnl_usd, 2),
        "unrealized_pnl_usd": round(unrealized_pnl_usd, 2),
        "win_rate_pct": win_rate_pct,
        "profit_factor": profit_factor,
        "avg_win_usd": avg_win_usd,
        "avg_loss_usd": avg_loss_usd,
        "payoff_ratio": payoff_ratio,
        "avg_r_multiple": avg_r_multiple,
        "avg_duration_days": avg_duration_days,
        "avg_duration_bars": avg_duration_bars,
        "current_drawdown_usd": current_dd_usd,
        "current_drawdown_pct": current_dd_pct,
        "max_drawdown_usd": max_dd_usd,
        "max_drawdown_pct": max_dd_pct,
        "sharpe_ratio": sharpe,
        "paid_tax_usd": round(tax_ledger.cumulative_tax_paid_usd, 2),
        "paid_tax_ils": round(tax_ledger.cumulative_tax_paid_ils, 2),
        "active_loss_carryforward_ils": tax_ledger.active_loss_carryforward_ils(),
        "total_commissions_usd": round(
            sum(t["entry_commission"] + t["exit_commission"] for t in closed_trades)
            + sum(p["entry_commission"] for p in open_positions),
            2,
        ),
    }
    return out


def default_state_file_for_strategy(
    strategy: BaseStrategy,
    mode: str = "live",
    as_of_date: str | None = None,
    sim_start: str | None = None,
    sim_end: str | None = None,
) -> str:
    """Return the isolated per-strategy account state file (`accounts/` for tests, `data/accounts/` for live)."""
    if mode == "sim" and sim_start and sim_end:
        return os.path.join("accounts", strategy.account_id, f"test_sim_{sim_start}_to_{sim_end}.json")
    if mode == "backtest" and as_of_date:
        return os.path.join("accounts", strategy.account_id, f"test_{as_of_date}.json")
    return os.path.join("data", "accounts", strategy.account_id, "portfolio_state.json")


def create_empty_portfolio_state(
    timeframe: str,
    mode: str = "live",
    max_positions: int = MAX_POSITIONS,
    strategy_name: str | None = None,
    account_id: str | None = None,
) -> dict[str, Any]:
    tax = IsraeliTaxLedger()
    meta: dict[str, Any] = {
        "timeframe": timeframe,
        "tf_code": "1W" if timeframe == "weekly" else "1D",
        "initial_capital": INITIAL_CAPITAL,
        "max_positions": int(max_positions),
        "risk_pct_per_trade": RISK_PCT_PER_TRADE * 100.0,
        "slippage_bps": SLIPPAGE_BPS,
        "commission_rule": "max($5.00, $0.01/share) per side",
        "execution_timezone": "Asia/Jerusalem (23:30)",
        "entry_fill_mode": os.environ.get("ENTRY_FILL_MODE", "close"),
        "last_processed_date": None,
        "mode": mode,
    }
    if strategy_name:
        meta["strategy"] = strategy_name
    if account_id or strategy_name:
        meta["account_id"] = account_id or strategy_name
    return {
        "schema_version": "1.0",
        "metadata": meta,
        "cash": INITIAL_CAPITAL,
        "open_positions": [],
        "closed_trades": [],
        "tax_ledger": tax.to_dict(),
        "equity_curve": [],
        "summary": compute_portfolio_summary(INITIAL_CAPITAL, INITIAL_CAPITAL, [], [], [], tax, timeframe),
        "last_run_report": {},
    }


_EQUITY_CURVE_COLS: tuple[str, ...] = (
    "date",
    "equity",
    "equity_after_exit_tax",
    "cash",
    "invested",
    "drawdown_pct",
    "cumulative_tax_usd",
    "benchmark_spy_norm",
    "benchmark_spy_after_tax",
    "benchmark_qqq_norm",
    "benchmark_qqq_after_tax",
    "benchmark_qld_norm",
    "benchmark_qld_after_tax",
    "benchmark_tqqq_norm",
    "benchmark_tqqq_after_tax",
)

_OMIT_ZERO_TRADE_FIELDS: frozenset[str] = frozenset({
    "loss_offset_applied_ils",
    "real_gain_ils",
    "deductible_loss_ils",
    "tax_delta_ils",
    "tax_delta_usd",
    "carryforward_before_ils",
    "carryforward_after_ils",
    "fx_component_ils",
    "initial_stop",
    "final_stop",
})

_FOUR_DP_KEYS: frozenset[str] = frozenset({
    "entry_price",
    "exit_price",
    "current_price",
    "entry_fx",
    "exit_fx",
    "fx_entry",
    "fx_exit",
    "entry_underlying_price",
    "rs_126_sharpe",
    "near_52w_high",
    "accum_ratio",
    "contraction_ratio",
    "atr14",
    "cleanliness_score",
})

_SIX_DP_KEYS: frozenset[str] = frozenset({
    "turnaround_score",
    "turnaround_lead_score",
})


def _round_compact_value(key: str, val: Any) -> Any:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return val
    if isinstance(val, int):
        return val
    if not math.isfinite(val):
        return None
    if key in _SIX_DP_KEYS:
        return round(val, 6)
    if key in _FOUR_DP_KEYS or key.endswith("_price") or key.endswith("_fx"):
        return round(val, 4)
    return round(val, 2)


def _encode_equity_curve_columnar(curve: Any) -> dict[str, Any]:
    """Encode list-of-dicts equity curve into compact v2.0 columnar `{c, r}` format."""
    if isinstance(curve, dict) and isinstance(curve.get("c"), list) and isinstance(curve.get("r"), list):
        return curve
    if not isinstance(curve, list):
        return {"c": list(_EQUITY_CURVE_COLS), "r": []}
    rows: list[list[Any]] = []
    for pt in curve:
        if not isinstance(pt, dict):
            continue
        row: list[Any] = []
        for col in _EQUITY_CURVE_COLS:
            val = pt.get(col)
            if val is None:
                row.append(None)
            elif col == "date":
                row.append(str(val))
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                row.append(round(float(val), 2) if math.isfinite(float(val)) else None)
            else:
                row.append(val)
        rows.append(row)
    return {"c": list(_EQUITY_CURVE_COLS), "r": rows}


def _decode_equity_curve_columnar(raw: Any) -> list[dict[str, Any]]:
    """Decode either legacy v1.0 array or compact v2.0 columnar `{c, r}` equity curve."""
    if isinstance(raw, list):
        return list(raw)
    if isinstance(raw, dict) and isinstance(raw.get("c"), list) and isinstance(raw.get("r"), list):
        cols = [str(k) for k in raw["c"]]
        out: list[dict[str, Any]] = []
        for row in raw["r"]:
            if not isinstance(row, list):
                continue
            rec: dict[str, Any] = {}
            for i, col in enumerate(cols):
                if i < len(row) and row[i] is not None:
                    rec[col] = row[i]
            out.append(rec)
        return out
    return []


def _slim_stop_history(hist: Any) -> list[dict[str, Any]]:
    if not isinstance(hist, list):
        return []
    out: list[dict[str, Any]] = []
    for ev in hist:
        if not isinstance(ev, dict):
            continue
        slim_ev = {
            k: _round_compact_value(k, v)
            for k, v in ev.items()
            if k != "ticker"
        }
        out.append(slim_ev)
    return out


def _slim_trade_for_disk(
    rec: dict[str, Any],
    *,
    include_stop_history: bool = True,
    omit_zero_fields: bool = True,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in rec.items():
        if k == "stop_history":
            if not include_stop_history:
                continue
            slim_h = _slim_stop_history(v)
            if slim_h:
                out["stop_history"] = slim_h
            continue
        if k == "is_cash_sweep" and not v:
            continue
        if omit_zero_fields and k in _OMIT_ZERO_TRADE_FIELDS:
            if v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) == 0.0):
                continue
        out[k] = _round_compact_value(k, v)
    return out


def _prepare_state_for_save(state: dict[str, Any]) -> dict[str, Any]:
    """Build a non-mutating compact v2.0 representation for disk serialization."""
    out = dict(state)
    out["schema_version"] = "2.0"
    out["equity_curve"] = _encode_equity_curve_columnar(state.get("equity_curve", []))
    out["open_positions"] = [
        _slim_trade_for_disk(p, include_stop_history=True, omit_zero_fields=False)
        for p in (state.get("open_positions") or [])
        if isinstance(p, dict)
    ]
    out["closed_trades"] = [
        _slim_trade_for_disk(t, include_stop_history=True, omit_zero_fields=True)
        for t in (state.get("closed_trades") or [])
        if isinstance(t, dict)
    ]
    last_rep = state.get("last_run_report")
    if isinstance(last_rep, dict):
        rep_copy = dict(last_rep)
        if isinstance(last_rep.get("new_exits"), list):
            rep_copy["new_exits"] = [
                _slim_trade_for_disk(t, include_stop_history=False, omit_zero_fields=True)
                for t in last_rep["new_exits"]
                if isinstance(t, dict)
            ]
        out["last_run_report"] = rep_copy
    return out


def _stop_reason_category(reason: Any) -> str:
    txt = str(reason or "").strip().lower()
    if "breakeven" in txt:
        return "breakeven"
    if "chandelier" in txt:
        return "chandelier"
    if "higher swing low" in txt or "zigzag" in txt:
        return "swing_low"
    if "base" in txt:
        return "base"
    return txt.split("@", 1)[0].strip()


def load_portfolio_state(
    path: str,
    timeframe: str,
    strategy_name: str | None = None,
    account_id: str | None = None,
) -> dict[str, Any]:
    if not os.path.exists(path):
        return create_empty_portfolio_state(
            timeframe,
            strategy_name=strategy_name,
            account_id=account_id,
        )
    with open(path, "r", encoding="utf-8") as f:
        state = json.load(f)
    meta = state.get("metadata") or {}
    existing_strat = meta.get("strategy")
    if strategy_name and existing_strat and existing_strat != strategy_name:
        raise ValueError(
            f"Account state file '{path}' belongs to strategy '{existing_strat}', "
            f"cannot load it into strategy '{strategy_name}'."
        )
    existing_tf = meta.get("timeframe")
    if existing_tf and existing_tf != timeframe:
        raise ValueError(
            f"Account state file '{path}' is configured for timeframe '{existing_tf}', "
            f"cannot run on '{timeframe}'."
        )
    if strategy_name and not existing_strat:
        meta["strategy"] = strategy_name
    if (account_id or strategy_name) and not meta.get("account_id"):
        meta["account_id"] = account_id or strategy_name
    state["metadata"] = meta
    state["equity_curve"] = _decode_equity_curve_columnar(state.get("equity_curve", []))
    for pos in state.get("open_positions") or []:
        if isinstance(pos, dict):
            pos.setdefault("stop_history", [])
    return state


def save_portfolio_state(
    path: str,
    state: dict[str, Any],
    *,
    compact: bool | None = None,
) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if compact is None:
        compact = str(os.environ.get("BOT_PRETTY_JSON", "")).strip().lower() not in {"1", "true", "yes"}
    with open(path, "w", encoding="utf-8") as f:
        if compact:
            payload = _prepare_state_for_save(state)
            json.dump(payload, f, separators=(",", ":"), default=str, allow_nan=False)
        else:
            json.dump(state, f, indent=2, default=str, allow_nan=False)


def _compute_sector_rs_map(
    as_of_day: pd.Timestamp,
    cfg: BaseStrategyConfig,
    spy_series: pd.Series,
    raw_etf_cache: dict[str, pd.DataFrame] | None = None,
    pre_finalized_etfs: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    as_of_day_i64: int | None = None,
    use_cache: bool = False,
    strategy: BaseStrategy | None = None,
) -> dict[str, float]:
    """Compute excess return vs SPY over RS lookback for each SPDR Sector ETF."""
    etfs = sorted(set(SECTOR_TO_ETF.values()))
    rs_n = strategy.rs_lookback_bars(cfg) if strategy is not None else cfg.pot_tf["rs_n"]
    out: dict[str, float] = {}
    if len(spy_series) <= rs_n:
        return out
    spy_ret = float(spy_series.iloc[-1] / spy_series.iloc[-1 - rs_n] - 1.0)
    if pre_finalized_etfs is not None:
        target_d = as_of_day_i64 if as_of_day_i64 is not None else to_day_i64(as_of_day)
        for etf in etfs:
            item = pre_finalized_etfs.get(etf)
            if item is None:
                continue
            dates_d, close_arr = item
            end_idx = int(np.searchsorted(dates_d, target_d, side="right")) - 1
            if end_idx >= rs_n:
                r = float(close_arr[end_idx] / close_arr[end_idx - rs_n] - 1.0)
                out[etf] = (r - spy_ret) * 100.0
        return out

    etf_data = raw_etf_cache or fetch_daily_raw_batch(
        etfs, as_of_day, cfg, label="SPDR sector ETFs", use_cache=use_cache
    )
    for etf in etfs:
        df = etf_data.get(etf)
        if df is None or df.empty:
            continue
        bars = finalize_bars(df, cfg, is_backtest=True)
        bars = bars[bars["Date"] <= as_of_day]
        if len(bars) > rs_n:
            r = float(bars["Close"].iloc[-1] / bars["Close"].iloc[-1 - rs_n] - 1.0)
            out[etf] = (r - spy_ret) * 100.0
    return out


def _close_position_record(
    pos: dict[str, Any],
    exit_fill: float,
    exit_reason: str,
    session_date: pd.Timestamp,
    session_fx: float,
    tax_ledger: IsraeliTaxLedger,
    bars_held_override: int | None = None,
    shares_override: int | None = None,
    split_factor: float = 1.0,
) -> tuple[dict[str, Any], float]:
    """Compute exit proceeds net of commission & Israeli tax and build closed-trade record."""
    session_str = session_date.strftime("%Y-%m-%d")
    total_shares = int(pos["shares"])
    shares = int(shares_override) if shares_override is not None else total_shares
    if shares <= 0 or shares > total_shares:
        raise ValueError(f"Invalid close share count {shares} for {pos.get('ticker')} (held={total_shares})")
    is_partial = shares < total_shares
    entry_comm_used = (
        round(float(pos["entry_commission"]) * (shares / float(total_shares)), 2)
        if is_partial
        else float(pos["entry_commission"])
    )
    exit_comm = calc_commission(shares, split_factor=split_factor, notional=shares * exit_fill)
    gross_usd = round((exit_fill - float(pos["entry_price"])) * shares, 2)
    tax_info = tax_ledger.record_closed_trade(
        exit_date=session_str,
        entry_price=float(pos["entry_price"]),
        exit_price=exit_fill,
        shares=shares,
        entry_commission=entry_comm_used,
        exit_commission=exit_comm,
        entry_fx=float(pos["entry_fx"]),
        exit_fx=session_fx,
    )
    cash_delta = (shares * exit_fill - exit_comm) - tax_info["tax_delta_usd"]

    init_stop = float(pos.get("initial_stop", 0.0))
    entry_px = float(pos["entry_price"])
    if init_stop > 0.0 and entry_px > init_stop:
        initial_risk_usd = max(1.0, (entry_px - init_stop) * shares)
    else:
        initial_risk_usd = max(1.0, entry_px * shares * 0.10)
    r_mult = round(tax_info["net_usd_gain"] / initial_risk_usd, 2)
    dur_days = int((session_date - pd.Timestamp(pos["entry_date"])).days)
    dur_bars = int(bars_held_override) if bars_held_override is not None else int(pos["bars_held"] + 1)

    trade_rec = {
        "ticker": pos["ticker"],
        "sector": pos.get("sector", "Unknown"),
        "shares": shares,
        "entry_date": pos["entry_date"],
        "exit_date": session_str,
        "entry_price": pos["entry_price"],
        "exit_price": exit_fill,
        "initial_stop": pos["initial_stop"],
        "final_stop": pos["current_stop"],
        "entry_commission": entry_comm_used,
        "exit_commission": exit_comm,
        "entry_fx": pos["entry_fx"],
        "exit_fx": session_fx,
        "gross_usd_gain": gross_usd,
        "net_usd_gain": round(tax_info["net_usd_gain"], 2),
        "r_multiple": r_mult,
        "exit_reason": exit_reason,
        "duration_days": dur_days,
        "duration_bars": dur_bars,
        "stop_history": pos.get("stop_history", []),
        **tax_info,
    }
    if pos.get("is_cash_sweep"):
        trade_rec["is_cash_sweep"] = True
    if pos.get("is_leveraged_etf"):
        trade_rec["is_leveraged_etf"] = True
        trade_rec["underlying_ticker"] = pos.get("underlying_ticker")
        trade_rec["leverage_factor"] = float(pos.get("leverage_factor", 2.0))
    return trade_rec, cash_delta


def _canonical_sector_key(sector: Any) -> str:
    """Normalize raw Nasdaq/Finviz sector aliases into canonical SPDR ETF keys."""
    sec = str(sector or "").strip().lower()
    if not sec or sec == "unknown":
        return ""
    return SECTOR_TO_ETF.get(sec, sec)


_DUAL_CLASS_ISSUER_ALIASES: dict[str, str] = {
    "GOOGL": "GOOG",
    "GOOG": "GOOG",
    "FOXA": "FOX",
    "FOX": "FOX",
    "NWSA": "NWS",
    "NWS": "NWS",
    "ZG": "Z",
    "Z": "Z",
    "LBTYA": "LBTY",
    "LBTYK": "LBTY",
    "LILAK": "LILA",
    "LILA": "LILA",
    "FWONA": "FWON",
    "FWONK": "FWON",
    "LSXMA": "LSX",
    "LSXMK": "LSX",
    "UA": "UAA",
    "UAA": "UAA",
}


def _canonical_issuer_key(ticker: Any) -> str:
    """Collapse dual share-class tickers (e.g. HEI/HEI-A, BRK-B, GOOGL/GOOG) to one issuer key."""
    tk = str(ticker or "").upper().strip().replace(".", "-")
    if not tk:
        return ""
    if tk in _DUAL_CLASS_ISSUER_ALIASES:
        return _DUAL_CLASS_ISSUER_ALIASES[tk]
    if "-" in tk:
        base, suf = tk.rsplit("-", 1)
        if base and suf in {"A", "B", "C", "K"}:
            return base
    return tk


def _is_cash_sweep_pos(pos: dict[str, Any]) -> bool:
    return bool(pos.get("is_cash_sweep", False))


def _find_cash_sweep_pos(
    open_positions: list[dict[str, Any]],
    sweep_ticker: str | None = None,
) -> dict[str, Any] | None:
    target = str(sweep_ticker or "").upper().strip()
    for p in open_positions:
        if _is_cash_sweep_pos(p):
            if not target or str(p.get("ticker", "")).upper().strip() == target:
                return p
    return None


def _lookup_bar_at_date(
    ticker: str,
    session_date: pd.Timestamp,
    session_day_i64: int,
    raw_market_data: dict[str, pd.DataFrame] | None,
    precomputed_universe: dict[str, dict[str, Any]] | None,
    qqq_bars: pd.DataFrame | None,
    strategy: BaseStrategy | None,
    cfg: BaseStrategyConfig,
    bars_pre_finalized: bool = False,
    is_backtest: bool = False,
) -> tuple[float, float, float, float, float, pd.DataFrame | None, dict[str, Any] | None] | None:
    """
    Strictly causal exact-date bar lookup across precomputed_universe, raw_market_data,
    qqq_bars, and strategy.get_reference_bars.
    Returns `(open, low, close, volume, avg_dollar_vol_20, bars_df, precomp)` or None.
    """
    tk = str(ticker or "").upper().strip()
    if not tk:
        return None

    precomp = precomputed_universe.get(tk) if precomputed_universe is not None else None
    if precomp is not None and "dates_d" in precomp:
        dates_d = precomp["dates_d"]
        bar_idx = int(np.searchsorted(dates_d, session_day_i64, side="right")) - 1
        if bar_idx >= 0 and int(dates_d[bar_idx]) == session_day_i64:
            arrays = precomp["arrays"]
            open_px = float(arrays["open"][bar_idx])
            low_px = float(arrays["low"][bar_idx])
            close_px = float(arrays["close"][bar_idx])
            vol_px = float(arrays["volume"][bar_idx])
            c20 = arrays["close"][max(0, bar_idx - 19):bar_idx + 1]
            v20 = arrays["volume"][max(0, bar_idx - 19):bar_idx + 1]
            dv20 = float(np.mean(c20 * v20)) if len(c20) > 0 else 0.0
            if np.isfinite(close_px) and close_px > 0:
                work_df = precomp.get("work")
                causal_work = work_df.iloc[:bar_idx + 1] if isinstance(work_df, pd.DataFrame) else work_df
                return open_px, low_px, close_px, vol_px, dv20, causal_work, precomp
        return None

    src_df: pd.DataFrame | None = None
    src_pre_fin = bars_pre_finalized
    if raw_market_data and tk in raw_market_data and raw_market_data[tk] is not None and not raw_market_data[tk].empty:
        src_df = raw_market_data[tk]
    elif tk == "QQQ" and qqq_bars is not None and not qqq_bars.empty:
        src_df = qqq_bars
        src_pre_fin = True
    elif strategy is not None:
        ref_df = strategy.get_reference_bars(tk)
        if ref_df is not None and not ref_df.empty:
            src_df = ref_df
            src_pre_fin = True

    if src_df is None or src_df.empty:
        return None

    bars = src_df if src_pre_fin else finalize_bars(src_df, cfg, is_backtest=is_backtest)
    if bars is None or bars.empty:
        return None
    if not src_pre_fin:
        bars = bars.copy()
        bars["Date"] = to_naive_market_series(bars["Date"])
    bars = bars[bars["Date"] <= session_date]
    if bars.empty:
        return None
    last_dt = to_naive_market_ts(bars["Date"].iloc[-1])
    if to_day_i64(last_dt) != session_day_i64:
        return None
    cur_bar = bars.iloc[-1]
    open_px = float(cur_bar["Open"]) if "Open" in cur_bar else float(cur_bar["Close"])
    low_px = float(cur_bar["Low"]) if "Low" in cur_bar else float(cur_bar["Close"])
    close_px = float(cur_bar["Close"])
    vol_px = float(cur_bar["Volume"]) if "Volume" in cur_bar else 0.0
    if not np.isfinite(close_px) or close_px <= 0:
        return None
    tail = bars.tail(20)
    dv20 = float(np.mean(tail["Close"].to_numpy(dtype=float) * tail["Volume"].to_numpy(dtype=float))) if len(tail) > 0 else 0.0
    return open_px, low_px, close_px, vol_px, dv20, bars, None


def _estimate_sweep_net_cash(
    sweep_pos: dict[str, Any],
    shares: int,
    exit_fill: float,
    session_str: str,
    session_fx: float,
    tax_ledger: IsraeliTaxLedger,
    split_factor: float = 1.0,
) -> float:
    """Estimate exact net cash released from selling `shares` of `sweep_pos` without mutating `tax_ledger`."""
    total_shares = int(sweep_pos.get("shares", 0) or 0)
    if shares <= 0 or total_shares <= 0 or exit_fill <= 0:
        return 0.0
    shares = min(shares, total_shares)
    is_partial = shares < total_shares
    entry_comm_used = (
        round(float(sweep_pos["entry_commission"]) * (shares / float(total_shares)), 2)
        if is_partial
        else float(sweep_pos["entry_commission"])
    )
    exit_comm = calc_commission(shares, split_factor=split_factor, notional=shares * exit_fill)
    sim_ledger = IsraeliTaxLedger.from_dict(tax_ledger.to_dict())
    tax_info = sim_ledger.record_closed_trade(
        exit_date=session_str,
        entry_price=float(sweep_pos["entry_price"]),
        exit_price=exit_fill,
        shares=shares,
        entry_commission=entry_comm_used,
        exit_commission=exit_comm,
        entry_fx=float(sweep_pos["entry_fx"]),
        exit_fx=session_fx,
    )
    return (shares * exit_fill - exit_comm) - float(tax_info["tax_delta_usd"])


def _redeem_cash_sweep_for_need(
    open_positions: list[dict[str, Any]],
    sweep_pos: dict[str, Any],
    shortfall_usd: float,
    session_date: pd.Timestamp,
    session_fx: float,
    tax_ledger: IsraeliTaxLedger,
    closed_trades: list[dict[str, Any]],
    new_exits: list[dict[str, Any]],
    slippage_bps: float = SLIPPAGE_BPS,
) -> float:
    """
    Sell the minimum integer shares of `sweep_pos` needed to release at least
    `shortfall_usd` net of slippage, commission, and Israeli 25% real tax / Sec. 92.
    Returns exact net cash proceeds added.
    """
    total_shares = int(sweep_pos.get("shares", 0) or 0)
    cur_px = float(sweep_pos.get("current_price", 0.0) or 0.0)
    if total_shares <= 0 or cur_px <= 0 or shortfall_usd <= 0:
        return 0.0
    slip = slippage_bps / 10_000.0
    exit_fill = round(max(0.01, cur_px * (1.0 - slip)), 4)
    session_str = session_date.strftime("%Y-%m-%d")

    full_net = _estimate_sweep_net_cash(sweep_pos, total_shares, exit_fill, session_str, session_fx, tax_ledger)
    if full_net <= shortfall_usd:
        sell_shares = total_shares
    else:
        lo, hi = 1, total_shares
        sell_shares = total_shares
        while lo <= hi:
            mid = (lo + hi) // 2
            net_mid = _estimate_sweep_net_cash(sweep_pos, mid, exit_fill, session_str, session_fx, tax_ledger)
            if net_mid >= shortfall_usd:
                sell_shares = mid
                hi = mid - 1
            else:
                lo = mid + 1

    trade_rec, cash_delta = _close_position_record(
        pos=sweep_pos,
        exit_fill=exit_fill,
        exit_reason="CASH_SWEEP_FUND_ENTRY",
        session_date=session_date,
        session_fx=session_fx,
        tax_ledger=tax_ledger,
        bars_held_override=max(1, int(sweep_pos.get("bars_held", 0))),
        shares_override=sell_shares,
    )
    trade_rec["is_cash_sweep"] = True
    closed_trades.append(trade_rec)
    new_exits.append(trade_rec)

    if sell_shares >= total_shares:
        if sweep_pos in open_positions:
            open_positions.remove(sweep_pos)
    else:
        sweep_pos["shares"] = total_shares - sell_shares
        sweep_pos["entry_commission"] = round(
            max(0.0, float(sweep_pos["entry_commission"]) - float(trade_rec["entry_commission"])), 2
        )
        sweep_pos["unrealized_pnl_usd"] = round((cur_px - float(sweep_pos["entry_price"])) * int(sweep_pos["shares"]), 2)
        sweep_pos["unrealized_pnl_pct"] = round(((cur_px / float(sweep_pos["entry_price"])) - 1.0) * 100.0, 2)

    _log(
        "sweep",
        f"{session_str} REDEEM {sweep_pos['ticker']} -{sell_shares}sh @ ${exit_fill:.2f} "
        f"(need=${shortfall_usd:,.2f}, net=${cash_delta:,.2f}, tax=${trade_rec['tax_delta_usd']:+,.2f})",
    )
    return float(cash_delta)


def _sweep_idle_cash_to_etf(
    sweep_ticker: str,
    cash: float,
    min_sweep_usd: float,
    open_positions: list[dict[str, Any]],
    new_entries: list[dict[str, Any]],
    session_date: pd.Timestamp,
    session_day_i64: int,
    session_fx: float,
    raw_market_data: dict[str, pd.DataFrame] | None,
    precomputed_universe: dict[str, dict[str, Any]] | None,
    qqq_bars: pd.DataFrame | None,
    strategy: BaseStrategy,
    cfg: BaseStrategyConfig,
    bars_pre_finalized: bool,
    is_backtest: bool,
    slippage_bps: float = SLIPPAGE_BPS,
) -> float:
    """Park idle cash into real integer shares of `sweep_ticker` (e.g. QQQ). When min_sweep_usd <= 0, buys maximum whole shares."""
    if not sweep_ticker or cash <= MIN_COMMISSION:
        return cash
    if min_sweep_usd > 0.0 and cash < min_sweep_usd:
        return cash
    bar = _lookup_bar_at_date(
        ticker=sweep_ticker,
        session_date=session_date,
        session_day_i64=session_day_i64,
        raw_market_data=raw_market_data,
        precomputed_universe=precomputed_universe,
        qqq_bars=qqq_bars,
        strategy=strategy,
        cfg=cfg,
        bars_pre_finalized=bars_pre_finalized,
        is_backtest=is_backtest,
    )
    if bar is None:
        return cash
    _, _, close_px, vol_px, _, sw_bars, sw_precomp = bar
    if close_px <= 0 or vol_px <= 0:
        return cash

    sw_sf = _split_factor_after_day(sw_precomp, sw_bars, session_day_i64)
    slip = slippage_bps / 10_000.0
    fill_price = round(close_px * (1.0 + slip), 4)
    shares = int(math.floor(max(0.0, cash - MIN_COMMISSION) / fill_price))
    while shares > 0:
        notional = shares * fill_price
        comm = calc_commission(shares, split_factor=sw_sf, notional=notional)
        cost = notional + comm
        if min_sweep_usd > 0.0 and notional < min_sweep_usd:
            return cash
        if cost <= cash + 1e-6:
            break
        shares -= 1
    if shares <= 0:
        return cash

    comm = calc_commission(shares, split_factor=sw_sf, notional=shares * fill_price)
    cash = round(cash - (shares * fill_price + comm), 2)
    session_str = session_date.strftime("%Y-%m-%d")
    existing = _find_cash_sweep_pos(open_positions, sweep_ticker)
    if existing is not None:
        old_shares = int(existing["shares"])
        old_entry = float(existing["entry_price"])
        old_comm = float(existing["entry_commission"])
        old_fx = float(existing["entry_fx"])
        total_shares = old_shares + shares
        total_comm = round(old_comm + comm, 2)
        total_usd_cost = old_entry * old_shares + fill_price * shares
        new_entry_px = round(total_usd_cost / total_shares, 4)
        total_ils_cost = (
            (old_entry * old_shares + old_comm) * old_fx
            + (fill_price * shares + comm) * session_fx
        )
        existing["shares"] = total_shares
        existing["entry_price"] = new_entry_px
        existing["current_price"] = round(close_px, 2)
        existing["entry_commission"] = total_comm
        existing["entry_fx"] = round(total_ils_cost / (total_usd_cost + total_comm), 4)
        existing["unrealized_pnl_usd"] = round((close_px - new_entry_px) * total_shares, 2)
        existing["unrealized_pnl_pct"] = round(((close_px / new_entry_px) - 1.0) * 100.0, 2)
    else:
        open_positions.append({
            "ticker": sweep_ticker,
            "sector": "Cash Sweep",
            "is_cash_sweep": True,
            "shares": shares,
            "entry_date": session_str,
            "entry_price": fill_price,
            "current_price": round(close_px, 2),
            "entry_commission": comm,
            "entry_fx": session_fx,
            "initial_stop": 0.0,
            "current_stop": 0.0,
            "consol_high": round(close_px, 2),
            "last_range_end_date": session_str,
            "bars_held": 0,
            "unrealized_pnl_usd": round((close_px - fill_price) * shares, 2),
            "unrealized_pnl_pct": round(((close_px / fill_price) - 1.0) * 100.0, 2),
            "potential": 0.0,
            "conviction": 0.0,
            "headroom_r": 0.0,
            "is_recovery_base": False,
            "stop_history": [],
        })
    new_entries.append({
        "action": "SWEEP",
        "ticker": sweep_ticker,
        "shares": shares,
        "entry_price": fill_price,
        "initial_stop": 0.0,
        "commission": comm,
        "is_cash_sweep": True,
    })
    _log("sweep", f"{session_str} SWEEP {sweep_ticker} +{shares}sh @ ${fill_price:.2f} | comm=${comm:.2f} | cash_left=${cash:,.2f}")
    return cash


_BENCHMARK_TICKERS: tuple[str, ...] = ("QQQ", "QLD", "TQQQ")


def _resolve_benchmark_close_series(
    ticker: str,
    bars: pd.DataFrame | None,
    dates_d: np.ndarray | None,
    close_arr: np.ndarray | None,
    raw_market_data: dict[str, pd.DataFrame] | None,
    session_date: pd.Timestamp,
    session_day_i64: int,
    cfg: BaseStrategyConfig,
    is_backtest: bool,
    bars_pre_finalized: bool,
) -> tuple[pd.DataFrame | None, pd.Series]:
    if bars_pre_finalized and dates_d is not None and close_arr is not None and bars is not None:
        end_idx = int(np.searchsorted(dates_d, session_day_i64, side="right"))
        sub_df = bars.iloc[:end_idx]
        return sub_df, pd.Series(close_arr[:end_idx], index=pd.DatetimeIndex(sub_df["Date"]))
    if bars is not None and not bars.empty:
        if bars_pre_finalized:
            sub_df = bars[bars["Date"] <= session_date]
        else:
            work = bars.copy()
            work["Date"] = to_naive_market_series(work["Date"])
            sub_df = work[work["Date"] <= session_date].sort_values("Date")
        return sub_df, pd.Series(sub_df["Close"].to_numpy(dtype=float), index=pd.DatetimeIndex(sub_df["Date"]))
    if raw_market_data and ticker in raw_market_data and raw_market_data[ticker] is not None and not raw_market_data[ticker].empty:
        raw_df = raw_market_data[ticker]
        resolved = raw_df if bars_pre_finalized else finalize_bars(raw_df, cfg, is_backtest=is_backtest)
        if not bars_pre_finalized:
            resolved = resolved.copy()
            resolved["Date"] = to_naive_market_series(resolved["Date"])
        sub_df = resolved[resolved["Date"] <= session_date].sort_values("Date")
        return sub_df, pd.Series(sub_df["Close"].to_numpy(dtype=float), index=pd.DatetimeIndex(sub_df["Date"]))
    return None, pd.Series(dtype=float)


def _update_benchmark_point(
    meta: dict[str, Any],
    key: str,
    close_ser: pd.Series,
    session_date: pd.Timestamp,
    session_fx: float,
    initial_capital: float,
    tax_rate: float,
    has_curve: bool,
) -> tuple[float | None, float | None]:
    base_px_k = f"{key}_base_price"
    base_fx_k = f"{key}_base_fx"
    last_px_k = f"{key}_last_price"
    raw_val = close_ser.asof(session_date) if not close_ser.empty else np.nan
    if raw_val is not None and np.isfinite(float(raw_val)):
        val_now = float(raw_val)
        base_px = float(meta.get(base_px_k) or val_now) if has_curve else val_now
        base_fx = float(meta.get(base_fx_k) or session_fx) if has_curve else session_fx
        meta[base_px_k] = base_px
        meta[base_fx_k] = base_fx
        meta[last_px_k] = val_now
    elif meta.get(last_px_k) and meta.get(base_px_k):
        val_now = float(meta[last_px_k])
        base_px = float(meta[base_px_k])
        base_fx = float(meta.get(base_fx_k) or session_fx)
    else:
        return None, None
    norm = round(initial_capital * (val_now / base_px), 2) if base_px > 0 else initial_capital
    after_tax = _compute_benchmark_after_tax(
        base_price=base_px,
        cur_price=val_now,
        base_fx=base_fx,
        cur_fx=session_fx,
        initial_capital=initial_capital,
        tax_rate=tax_rate,
    )
    return norm, after_tax


def step_portfolio_session(
    state: dict[str, Any],
    session_date: pd.Timestamp,
    raw_market_data: dict[str, pd.DataFrame],
    sector_map: dict[str, str],
    spy_bars: pd.DataFrame,
    sector_rs_map: dict[str, float],
    fx_provider: FxRateProvider,
    cfg: BaseStrategyConfig,
    is_backtest: bool = False,
    eligible_scan_tickers: set[str] | None = None,
    bars_pre_finalized: bool = False,
    allow_new_entries: bool = True,
    log_verbose: bool = True,
    precomputed_universe: dict[str, dict[str, Any]] | None = None,
    breakouts_by_day: dict[int, list[tuple[str, int]]] | None = None,
    breakout_tickers: list[str] | None = None,
    spy_dates_d: np.ndarray | None = None,
    spy_close_arr: np.ndarray | None = None,
    strategy: BaseStrategy | None = None,
    has_unindexed_breakouts: bool = False,
    reference_data_ready: bool = False,
    qqq_bars: pd.DataFrame | None = None,
    qqq_dates_d: np.ndarray | None = None,
    qqq_close_arr: np.ndarray | None = None,
    qld_bars: pd.DataFrame | None = None,
    qld_dates_d: np.ndarray | None = None,
    qld_close_arr: np.ndarray | None = None,
    tqqq_bars: pd.DataFrame | None = None,
    tqqq_dates_d: np.ndarray | None = None,
    tqqq_close_arr: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Advance `state` by one completed trading session (`session_date`).
    Executes exits + strategy trailing stops/exits first, then enters
    top-ranked strategy candidates up to MAX_POSITIONS.
    """
    strategy = strategy or get_strategy()
    strategy.enforce_timeframe(cfg.timeframe)
    max_positions = int(strategy.max_positions(cfg))
    max_pos_weight = float(strategy.max_position_weight(cfg))
    state["metadata"]["max_positions"] = max_positions
    state["metadata"]["strategy"] = strategy.name
    state["metadata"]["account_id"] = strategy.account_id
    notional_rule = strategy.entry_notional_pct({}, cfg)
    if getattr(cfg, "cash_sweep_ticker", None) and getattr(cfg, "use_leveraged_etfs", False):
        state["metadata"]["sizing_rule"] = "Conviction-Scaled vs QQQ"
    elif getattr(cfg, "cash_sweep_ticker", None) and notional_rule == 0.0:
        state["metadata"]["sizing_rule"] = "Conviction-Scaled vs QQQ"
    elif notional_rule is not None:
        state["metadata"]["sizing_rule"] = f"{notional_rule * 100.0:.1f}% Target Weight"
    elif max_pos_weight >= 0.50:
        state["metadata"]["sizing_rule"] = f"{round(min(98.0, max_pos_weight * 100.0)):.0f}% Target Allocation"
    else:
        risk_pct_display = float(strategy.entry_risk_pct({}, cfg)) * 100.0
        state["metadata"]["risk_pct_per_trade"] = round(risk_pct_display, 2)
        state["metadata"]["sizing_rule"] = f"{risk_pct_display:.1f}% Risk"
    min_bars = strategy.min_history_bars(cfg)
    min_px = strategy.min_price(cfg)
    min_dol = strategy.min_dollar_vol(cfg)
    liq_scale = strategy.liquidity_scale(cfg)

    session_t0 = time.monotonic()
    session_date = to_naive_market_ts(session_date)
    session_day_i64 = to_day_i64(session_date)
    session_str = session_date.strftime("%Y-%m-%d")
    last_done = state["metadata"].get("last_processed_date")
    if last_done and session_str <= last_done:
        _log("bot", f"Session {session_str} already processed (last={last_done}). Skipping.")
        return state

    cash = float(state["cash"])
    tax_ledger = IsraeliTaxLedger.from_dict(state["tax_ledger"])
    open_positions: list[dict[str, Any]] = list(state["open_positions"])
    closed_trades: list[dict[str, Any]] = list(state["closed_trades"])
    equity_curve: list[dict[str, Any]] = list(state["equity_curve"])

    if bars_pre_finalized and spy_dates_d is not None and spy_close_arr is not None:
        spy_end = int(np.searchsorted(spy_dates_d, session_day_i64, side="right"))
        spy_close_ser = pd.Series(spy_close_arr[:spy_end], index=pd.DatetimeIndex(spy_bars["Date"].iloc[:spy_end]))
    elif bars_pre_finalized:
        spy_sub = spy_bars[spy_bars["Date"] <= session_date]
        spy_close_ser = pd.Series(spy_sub["Close"].to_numpy(dtype=float), index=pd.DatetimeIndex(spy_sub["Date"]))
    else:
        spy_work = spy_bars.copy()
        spy_work["Date"] = to_naive_market_series(spy_work["Date"])
        spy_sub = spy_work[spy_work["Date"] <= session_date].sort_values("Date")
        spy_close_ser = pd.Series(spy_sub["Close"].to_numpy(dtype=float), index=pd.DatetimeIndex(spy_sub["Date"]))
    _ = spy_close_ser.index.is_monotonic_increasing

    q_sub_df, qqq_close_ser = _resolve_benchmark_close_series(
        "QQQ", qqq_bars, qqq_dates_d, qqq_close_arr, raw_market_data,
        session_date, session_day_i64, cfg, is_backtest, bars_pre_finalized,
    )
    _, qld_close_ser = _resolve_benchmark_close_series(
        "QLD", qld_bars, qld_dates_d, qld_close_arr, raw_market_data,
        session_date, session_day_i64, cfg, is_backtest, bars_pre_finalized,
    )
    _, tqqq_close_ser = _resolve_benchmark_close_series(
        "TQQQ", tqqq_bars, tqqq_dates_d, tqqq_close_arr, raw_market_data,
        session_date, session_day_i64, cfg, is_backtest, bars_pre_finalized,
    )

    strategy.set_qqq_data(q_sub_df)

    sweep_tk_raw = strategy.cash_sweep_ticker(cfg)
    sweep_ticker = str(sweep_tk_raw).upper().strip() if sweep_tk_raw else None
    sweep_min_usd = float(strategy.min_cash_sweep_usd(cfg))
    redeemed_sweep_this_session = False

    extra_refs = list(strategy.extra_reference_tickers(cfg))
    if sweep_ticker and sweep_ticker not in extra_refs:
        extra_refs.append(sweep_ticker)
    if not reference_data_ready and extra_refs and (raw_market_data or (spy_bars is not None and not spy_bars.empty)):
        inline_refs: dict[str, pd.DataFrame] = {}
        for rtk in extra_refs:
            rdf = raw_market_data.get(rtk) if raw_market_data else None
            if (rdf is None or rdf.empty) and rtk == "SPY" and spy_bars is not None and not spy_bars.empty:
                rdf = spy_bars
            if (rdf is None or rdf.empty) and rtk == "QQQ" and q_sub_df is not None and not q_sub_df.empty:
                rdf = q_sub_df
            if rdf is not None and not rdf.empty:
                rb = rdf if bars_pre_finalized else finalize_bars(rdf, cfg, is_backtest=is_backtest)
                rb = prepare_ohlcv_df(rb, session_date)
                if not rb.empty:
                    inline_refs[rtk] = rb
        if inline_refs:
            strategy.set_reference_data(inline_refs, cfg=cfg)

    session_fx = fx_provider.get_rate(session_date)
    new_exits: list[dict[str, Any]] = []
    stop_ratchets: list[dict[str, Any]] = []
    new_entries: list[dict[str, Any]] = []
    pending_adds: list[tuple[dict[str, Any], dict[str, Any], float]] = []

    if log_verbose:
        start_inv = sum(float(p["shares"]) * float(p["current_price"]) for p in open_positions)
        stock_open_start = sum(1 for p in open_positions if not _is_cash_sweep_pos(p))
        _log(
            "session",
            f"=== {session_str} ({cfg.tf_code}) START | open={stock_open_start}/{max_positions} "
            f"| cash=${cash:,.2f} | equity=${cash + start_inv:,.2f} | fx={session_fx:.4f} ILS/USD ===",
        )

    # ------------------------------------------------------------------
    # 1. Process Open Positions: Real-Market Stops & Trailing Ranges
    # ------------------------------------------------------------------
    surviving_positions: list[dict[str, Any]] = []
    for pos_idx, pos in enumerate(open_positions):
        tk = pos["ticker"]
        exec_bar = _lookup_bar_at_date(
            ticker=tk,
            session_date=session_date,
            session_day_i64=session_day_i64,
            raw_market_data=raw_market_data,
            precomputed_universe=precomputed_universe,
            qqq_bars=qqq_bars,
            strategy=strategy,
            cfg=cfg,
            bars_pre_finalized=bars_pre_finalized,
            is_backtest=is_backtest,
        )
        if exec_bar is None:
            # Missing/halted bar for this exact session (or pre-listing); hold unchanged
            if (
                not _is_cash_sweep_pos(pos)
                and not pos.get("is_leveraged_etf")
                and (precomputed_universe is None or tk not in precomputed_universe)
                and (raw_market_data is None or tk not in raw_market_data or raw_market_data[tk] is None or raw_market_data[tk].empty)
            ):
                raise RuntimeError(f"Missing market bars for open position {tk} on {session_str}.")
            surviving_positions.append(pos)
            continue

        open_px, low_px, cur_close, vol_px, _, bars, precomp = exec_bar
        pos_split_factor = _split_factor_after_day(precomp, raw_market_data.get(tk) if raw_market_data else bars, session_day_i64)

        # Cash sweep position (e.g. QQQ): mark-to-market only (no trailing stop)
        if _is_cash_sweep_pos(pos):
            pos["current_price"] = round(cur_close, 4)
            pos["bars_held"] = int(pos.get("bars_held", 0)) + 1
            pos["unrealized_pnl_usd"] = round((cur_close - float(pos["entry_price"])) * int(pos["shares"]), 2)
            pos["unrealized_pnl_pct"] = round(((cur_close / float(pos["entry_price"])) - 1.0) * 100.0, 2)
            surviving_positions.append(pos)
            continue

        has_trailed = len(pos.get("stop_history", [])) > 0
        triggered, exit_fill, exit_reason = evaluate_stop_on_bar(
            open_price=open_px,
            low_price=low_px,
            volume=vol_px,
            current_stop=float(pos["current_stop"]),
            has_trailed=has_trailed,
        )

        if triggered:
            trade_rec, cash_delta = _close_position_record(
                pos=pos,
                exit_fill=exit_fill,
                exit_reason=exit_reason,
                session_date=session_date,
                session_fx=session_fx,
                tax_ledger=tax_ledger,
                split_factor=pos_split_factor,
            )
            cash = round(cash + cash_delta, 2)
            closed_trades.append(trade_rec)
            new_exits.append(trade_rec)
            _log(
                "trade",
                f"{session_str} EXIT {tk} ({exit_reason}) {trade_rec['shares']}sh @ ${exit_fill:.2f} | "
                f"net=${trade_rec['net_usd_gain']:+,.2f} ({trade_rec['r_multiple']:+.2f}R) | "
                f"tax=${trade_rec['tax_delta_usd']:+,.2f} (₪{trade_rec['tax_delta_ils']:+,.2f})",
            )
            continue

        # Still open: mark to market & ask strategy for position management (exit, add, trail)
        pos["current_price"] = round(cur_close, 4)
        pos["bars_held"] = int(pos["bars_held"]) + 1
        pos["unrealized_pnl_usd"] = round((cur_close - float(pos["entry_price"])) * int(pos["shares"]), 2)
        pos["unrealized_pnl_pct"] = round(((cur_close / float(pos["entry_price"])) - 1.0) * 100.0, 2)

        # For 2x leveraged ETFs, pass the underlying stock's bars/precomp for causal fundamentals & trend/RS checks
        mgmt_bars = bars
        mgmt_precomp = precomp
        if pos.get("is_leveraged_etf") and pos.get("underlying_ticker"):
            u_bar = _lookup_bar_at_date(
                ticker=str(pos["underlying_ticker"]),
                session_date=session_date,
                session_day_i64=session_day_i64,
                raw_market_data=raw_market_data,
                precomputed_universe=precomputed_universe,
                qqq_bars=qqq_bars,
                strategy=strategy,
                cfg=cfg,
                bars_pre_finalized=bars_pre_finalized,
                is_backtest=is_backtest,
            )
            if u_bar is not None:
                mgmt_bars = u_bar[5]
                mgmt_precomp = u_bar[6]

        running_equity = cash + sum(
            float(p["shares"]) * float(p["current_price"]) for p in surviving_positions
        ) + sum(float(p["shares"]) * float(p["current_price"]) for p in open_positions[pos_idx:])
        trail_res = strategy.manage_position(
            pos=pos,
            bars_df=mgmt_bars if mgmt_bars is not None else pd.DataFrame(),
            as_of_day=session_date,
            cfg=cfg,
            precomputed=mgmt_precomp,
            closed_trades=closed_trades,
            portfolio_equity=running_equity,
        )
        if trail_res is not None:
            if isinstance(trail_res.get("update_fields"), dict):
                for uk, uv in trail_res["update_fields"].items():
                    pos[uk] = uv

            if trail_res.get("exit") and vol_px > 0:
                slip = SLIPPAGE_BPS / 10_000.0
                exit_fill = round(max(0.01, cur_close * (1.0 - slip)), 4)
                exit_reason = str(trail_res.get("exit_reason") or "STRATEGY_EXIT")
                trade_rec, cash_delta = _close_position_record(
                    pos=pos,
                    exit_fill=exit_fill,
                    exit_reason=exit_reason,
                    session_date=session_date,
                    session_fx=session_fx,
                    tax_ledger=tax_ledger,
                    bars_held_override=int(pos["bars_held"]),
                    split_factor=pos_split_factor,
                )
                cash = round(cash + cash_delta, 2)
                closed_trades.append(trade_rec)
                new_exits.append(trade_rec)
                _log(
                    "trade",
                    f"{session_str} EXIT {tk} ({exit_reason}) {trade_rec['shares']}sh @ ${exit_fill:.2f} | "
                    f"net=${trade_rec['net_usd_gain']:+,.2f} ({trade_rec['r_multiple']:+.2f}R) | "
                    f"tax=${trade_rec['tax_delta_usd']:+,.2f} (₪{trade_rec['tax_delta_ils']:+,.2f})",
                )
                continue

            if trail_res.get("trim_pct") and not trail_res.get("exit") and vol_px > 0 and running_equity > 0:
                slip = SLIPPAGE_BPS / 10_000.0
                trim_fill = round(max(0.01, cur_close * (1.0 - slip)), 4)
                old_shares = int(pos["shares"])
                trim_shares = int(math.floor((running_equity * float(trail_res["trim_pct"])) / trim_fill))
                trim_shares = min(old_shares - 1, max(0, trim_shares))
                if (
                    trim_shares > 0
                    and (trim_shares * trim_fill) >= 100.0
                    and ((old_shares - trim_shares) * trim_fill) >= 100.0
                ):
                    trim_reason = str(trail_res.get("trim_reason") or "SCALE_OUT_TRIM")
                    trade_rec, cash_delta = _close_position_record(
                        pos=pos,
                        exit_fill=trim_fill,
                        exit_reason=trim_reason,
                        session_date=session_date,
                        session_fx=session_fx,
                        tax_ledger=tax_ledger,
                        bars_held_override=int(pos["bars_held"]),
                        shares_override=trim_shares,
                        split_factor=pos_split_factor,
                    )
                    cash = round(cash + cash_delta, 2)
                    pos["shares"] = old_shares - trim_shares
                    pos["entry_commission"] = round(max(0.0, float(pos["entry_commission"]) - float(trade_rec["entry_commission"])), 2)
                    pos["unrealized_pnl_usd"] = round((cur_close - float(pos["entry_price"])) * int(pos["shares"]), 2)
                    pos["unrealized_pnl_pct"] = round(((cur_close / float(pos["entry_price"])) - 1.0) * 100.0, 2)
                    closed_trades.append(trade_rec)
                    new_exits.append(trade_rec)
                    _log(
                        "trade",
                        f"{session_str} TRIM {tk} ({trim_reason}) -{trim_shares}sh @ ${trim_fill:.2f} | "
                        f"rem={pos['shares']}sh | net=${trade_rec['net_usd_gain']:+,.2f} | tax=${trade_rec['tax_delta_usd']:+,.2f}",
                    )

            if allow_new_entries and trail_res.get("add_pct") and vol_px > 0:
                pending_adds.append((pos, trail_res, cur_close))

            if "new_stop" in trail_res and trail_res["new_stop"] is not None:
                new_stop = round(float(trail_res["new_stop"]), 2)
                if new_stop > float(pos["current_stop"]) and new_stop < cur_close:
                    extra = {
                        k: v
                        for k, v in trail_res.items()
                        if k not in {
                            "new_stop", "last_range_end_date", "exit", "exit_reason",
                            "add_pct", "add_reason", "add_update_fields", "trim_pct", "trim_reason",
                            "avg_dollar_volume", "update_fields",
                        }
                    }
                    old_stop_val = float(pos["current_stop"])
                    ratchet = {
                        "ticker": tk,
                        "date": session_str,
                        "old_stop": old_stop_val,
                        "new_stop": new_stop,
                        **extra,
                    }
                    hist = pos.setdefault("stop_history", [])
                    entry_px_val = float(pos.get("entry_price", 0.0) or 0.0)
                    crossed_entry = bool(entry_px_val > 0.0 and old_stop_val < entry_px_val <= new_stop)
                    new_cat = _stop_reason_category(trail_res.get("reason", ""))
                    if not hist:
                        should_log_hist = True
                    else:
                        last_ev = hist[-1]
                        last_logged_stop = float(last_ev.get("new_stop", old_stop_val) or old_stop_val)
                        last_cat = _stop_reason_category(last_ev.get("reason", ""))
                        step_pct = (new_stop - last_logged_stop) / last_logged_stop if last_logged_stop > 0.0 else 1.0
                        should_log_hist = crossed_entry or (new_cat != last_cat) or (step_pct >= 0.01)
                    if should_log_hist:
                        hist.append({k: v for k, v in ratchet.items() if k != "ticker"})
                    pos["current_stop"] = new_stop
                    pos["last_range_end_date"] = str(trail_res.get("last_range_end_date") or session_str)
                    stop_ratchets.append(ratchet)
                    _log(
                        "trail",
                        f"{session_str} TRAIL {tk}: ${ratchet['old_stop']:.2f} -> ${ratchet['new_stop']:.2f} "
                        + (
                            f"(base {ratchet.get('range_start')}..{ratchet.get('range_end')}, "
                            f"rank={ratchet.get('compression_rank')}, drift={ratchet.get('drift')})"
                            if "range_start" in ratchet
                            else f"({trail_res.get('reason', 'strategy trail')})"
                        ),
                    )

        surviving_positions.append(pos)

    if pending_adds and allow_new_entries:
        post_exit_total_inv = sum(float(p["shares"]) * float(p["current_price"]) for p in surviving_positions)
        post_exit_stock_inv = sum(
            float(p["shares"]) * float(p["current_price"]) for p in surviving_positions if not _is_cash_sweep_pos(p)
        )
        post_exit_equity = cash + post_exit_total_inv
        max_exposure_cap = max(0.0, float(strategy.max_total_exposure(cfg))) * post_exit_equity
        for pos, trail_res, cur_close in pending_adds:
            tk = pos["ticker"]
            sweep_pos = _find_cash_sweep_pos(surviving_positions, sweep_ticker) if sweep_ticker else None
            est_sweep_net = 0.0
            if sweep_pos is not None:
                slip_s = SLIPPAGE_BPS / 10_000.0
                s_fill = round(max(0.01, float(sweep_pos["current_price"]) * (1.0 - slip_s)), 4)
                est_sweep_net = _estimate_sweep_net_cash(
                    sweep_pos, int(sweep_pos["shares"]), s_fill, session_str, session_fx, tax_ledger
                )
            avail_cash = min(cash + est_sweep_net, max(0.0, max_exposure_cap - post_exit_stock_inv))
            add_sf = _split_factor_after_day(
                precomputed_universe.get(tk) if precomputed_universe else None,
                raw_market_data.get(tk) if raw_market_data else None,
                session_day_i64,
            )
            add_shares, add_fill, add_comm = compute_shares_for_notional_pct(
                equity=post_exit_equity,
                cash=avail_cash,
                raw_entry_price=cur_close,
                target_pct=float(trail_res["add_pct"]),
                avg_dollar_volume=float(trail_res.get("avg_dollar_volume", 0.0)),
                current_pos_shares=int(pos["shares"]),
                max_position_weight=max_pos_weight,
                split_factor=add_sf,
            )
            if add_shares > 0:
                needed_usd = add_shares * add_fill + add_comm
                if needed_usd > cash and sweep_pos is not None:
                    got = _redeem_cash_sweep_for_need(
                        open_positions=surviving_positions,
                        sweep_pos=sweep_pos,
                        shortfall_usd=needed_usd - cash,
                        session_date=session_date,
                        session_fx=session_fx,
                        tax_ledger=tax_ledger,
                        closed_trades=closed_trades,
                        new_exits=new_exits,
                    )
                    cash = round(cash + got, 2)
                    redeemed_sweep_this_session = True
                while add_shares > 0 and (add_shares * add_fill + calc_commission(add_shares, split_factor=add_sf, notional=add_shares * add_fill)) > cash + 1e-6:
                    add_shares -= 1
                add_comm = calc_commission(add_shares, split_factor=add_sf, notional=add_shares * add_fill) if add_shares > 0 else 0.0
            if add_shares > 0:
                post_exit_stock_inv += add_shares * add_fill
                cash = round(cash - (add_shares * add_fill + add_comm), 2)
                old_shares = int(pos["shares"])
                old_entry = float(pos["entry_price"])
                old_comm = float(pos["entry_commission"])
                old_fx = float(pos["entry_fx"])

                total_shares = old_shares + add_shares
                total_comm = round(old_comm + add_comm, 2)
                total_usd_cost = old_entry * old_shares + add_fill * add_shares
                new_entry_px = round(total_usd_cost / total_shares, 4)
                total_ils_cost = (
                    (old_entry * old_shares + old_comm) * old_fx
                    + (add_fill * add_shares + add_comm) * session_fx
                )
                new_entry_fx = round(total_ils_cost / (total_usd_cost + total_comm), 4)

                pos["shares"] = total_shares
                pos["entry_price"] = new_entry_px
                pos["entry_commission"] = total_comm
                pos["entry_fx"] = new_entry_fx
                pos["add_count"] = int(pos.get("add_count", 0)) + 1
                if isinstance(trail_res.get("add_update_fields"), dict):
                    for uk, uv in trail_res["add_update_fields"].items():
                        pos[uk] = uv
                pos["unrealized_pnl_usd"] = round((cur_close - new_entry_px) * total_shares, 2)
                pos["unrealized_pnl_pct"] = round(((cur_close / new_entry_px) - 1.0) * 100.0, 2)

                add_reason = str(trail_res.get("add_reason") or "SCALE_IN")
                new_entries.append({
                    "action": "ADD",
                    "ticker": tk,
                    "shares": add_shares,
                    "entry_price": add_fill,
                    "initial_stop": pos["current_stop"],
                    "commission": add_comm,
                    "potential": float(pos.get("potential", 0.0)),
                    "conviction": float(pos.get("conviction", 0.0)),
                    "headroom_r": float(pos.get("headroom_r", 0.0)),
                    "reason": add_reason,
                })
                _log(
                    "trade",
                    f"{session_str} ADD {tk} +{add_shares}sh @ ${add_fill:.2f} ({add_reason}) | "
                    f"total={total_shares}sh @ avg=${new_entry_px:.2f} | comm=${add_comm:.2f} | cash_left=${cash:,.2f}",
                )

    if log_verbose:
        _log(
            "positions",
            f"Checked {len(open_positions)} open position(s): exits={len(new_exits)}, "
            f"trailed={len(stop_ratchets)}, surviving={len(surviving_positions)}",
        )
    open_positions = surviving_positions

    # ------------------------------------------------------------------
    # 2. Scan Universe for Fresh Signals & Select Top Candidates
    # ------------------------------------------------------------------
    # Exclude cash sweep from stock slot count and held_tickers; include both ETF and underlying
    # ticker for held 2x positions so the bot never double-buys an underlying alongside its 2x ETF.
    held_tickers: set[str] = set()
    stock_open_count = 0
    for p in open_positions:
        if _is_cash_sweep_pos(p):
            continue
        stock_open_count += 1
        held_tickers.add(str(p["ticker"]))
        if p.get("underlying_ticker"):
            held_tickers.add(str(p["underlying_ticker"]))
    candidates: list[dict[str, Any]] = []

    due_rank_tickers = {
        str(tk).upper().strip()
        for tk in strategy.positions_needing_rank_review(open_positions, cfg)
        if str(tk).strip()
    }
    skip_scan_when_full = bool(
        is_backtest and not log_verbose and stock_open_count >= max_positions and not due_rank_tickers
    )
    if allow_new_entries and not skip_scan_when_full:
        scan_t0 = time.monotonic()
        total_scan_pool = len(precomputed_universe) if precomputed_universe is not None else len(raw_market_data)
        passed_filters = 0

        if precomputed_universe is not None:
            if not cfg.is_weekly and breakouts_by_day is not None and not has_unindexed_breakouts:
                for tk, bar_idx in breakouts_by_day.get(session_day_i64, []):
                    if tk in held_tickers and not due_rank_tickers:
                        continue
                    if (
                        eligible_scan_tickers is not None
                        and tk not in eligible_scan_tickers
                        and str(tk).upper().strip() not in due_rank_tickers
                    ):
                        continue
                    precomp = precomputed_universe.get(tk)
                    if precomp is None:
                        continue
                    precomp.setdefault("ticker", tk)
                    passed_filters += 1
                    sec = sector_map.get(tk, "")
                    sec_etf = SECTOR_TO_ETF.get(sec.lower(), "")
                    sec_rs = sector_rs_map.get(sec_etf) if sec_etf else None
                    res = strategy.evaluate_precomputed_entry(
                        precomp=precomp,
                        bar_idx=bar_idx,
                        cfg=cfg,
                        bench_close=spy_close_ser,
                        sector=sec,
                        sector_rs_pct=sec_rs,
                        is_backtest=is_backtest,
                    )
                    if res is not None:
                        res["ticker"] = tk
                        candidates.append(res)
            else:
                scan_list = sorted(
                    precomputed_universe.keys()
                    if has_unindexed_breakouts
                    else (breakout_tickers if breakout_tickers is not None else precomputed_universe.keys())
                )
                for tk in scan_list:
                    if tk in held_tickers and not due_rank_tickers:
                        continue
                    if (
                        eligible_scan_tickers is not None
                        and tk not in eligible_scan_tickers
                        and str(tk).upper().strip() not in due_rank_tickers
                    ):
                        continue
                    precomp = precomputed_universe.get(tk)
                    if precomp is None:
                        continue
                    precomp.setdefault("ticker", tk)
                    bmap = precomp.get("breakouts")
                    if bmap is not None and not bmap:
                        continue
                    dates_d = precomp["dates_d"]
                    bar_idx = int(np.searchsorted(dates_d, session_day_i64, side="right")) - 1
                    if bar_idx < 0:
                        continue
                    last_day_i64 = int(dates_d[bar_idx])
                    if not cfg.is_weekly and last_day_i64 != session_day_i64:
                        continue
                    if cfg.is_weekly and abs(session_day_i64 - last_day_i64) > 4:
                        continue
                    if bmap is not None and bar_idx not in bmap:
                        continue
                    passed_filters += 1
                    sec = sector_map.get(tk, "")
                    sec_etf = SECTOR_TO_ETF.get(sec.lower(), "")
                    sec_rs = sector_rs_map.get(sec_etf) if sec_etf else None
                    res = strategy.evaluate_precomputed_entry(
                        precomp=precomp,
                        bar_idx=bar_idx,
                        cfg=cfg,
                        bench_close=spy_close_ser,
                        sector=sec,
                        sector_rs_pct=sec_rs,
                        is_backtest=is_backtest,
                    )
                    if res is not None:
                        res["ticker"] = tk
                        candidates.append(res)
        else:
            eligible_items = [
                (tk, raw_df)
                for tk, raw_df in raw_market_data.items()
                if (due_rank_tickers or tk not in held_tickers)
                and (
                    eligible_scan_tickers is None
                    or tk in eligible_scan_tickers
                    or str(tk).upper().strip() in due_rank_tickers
                )
                and raw_df is not None
                and not raw_df.empty
                and (cfg.is_weekly or len(raw_df) >= min_bars)
            ]
            scan_total = len(eligible_items)
            scan_progress_step = max(250, min(500, scan_total // 5)) if scan_total > 250 else max(1, scan_total)
            if log_verbose:
                _log(
                    "scan",
                    f"Scanning {total_scan_pool} symbol(s) ({scan_total} pre-eligible) for {cfg.tf_code} [{strategy.name}] signals "
                    f"(held={len(held_tickers)} skipped, workers={cfg.eval_max_workers})...",
                )

            def _scan_one(item: tuple[str, pd.DataFrame]) -> tuple[bool, dict[str, Any] | None]:
                tk, raw_df = item
                bars = raw_df if bars_pre_finalized else finalize_bars(raw_df, cfg, is_backtest=is_backtest)
                if bars.empty or len(bars) < min_bars:
                    return False, None
                work = prepare_ohlcv_df(bars, session_date)
                work.attrs["ticker"] = tk
                if len(work) < min_bars:
                    return False, None
                last_bar_dt = to_naive_market_ts(work["Date"].iloc[-1])
                if not cfg.is_weekly and last_bar_dt != session_date:
                    return False, None
                if cfg.is_weekly and abs((session_date - last_bar_dt).days) > 4:
                    return False, None
                arrays = work.attrs["_ohlc_arrays"]
                if float(arrays["close"][-1]) < min_px:
                    return False, None
                if float(np.mean(arrays["close"][-20:] * arrays["volume"][-20:])) < min_dol * liq_scale:
                    return False, None
                sec = sector_map.get(tk, "")
                sec_etf = SECTOR_TO_ETF.get(sec.lower(), "")
                sec_rs = sector_rs_map.get(sec_etf) if sec_etf else None
                res = strategy.evaluate_entry(
                    df=work,
                    as_of_day=session_date,
                    cfg=cfg,
                    bench_close=spy_close_ser,
                    sector=sec,
                    sector_rs_pct=sec_rs,
                    is_backtest=is_backtest,
                    pre_cleaned=True,
                )
                if res.get("date") is not None and float(res.get("volume", 0)) > 0:
                    res["ticker"] = tk
                    return True, res
                return True, None

            scanned_count = 0
            if cfg.eval_max_workers > 1 and scan_total > 16:
                with ThreadPoolExecutor(max_workers=cfg.eval_max_workers) as pool:
                    futures = [pool.submit(_scan_one, it) for it in eligible_items]
                    for fut in as_completed(futures):
                        scanned_count += 1
                        passed, cand = fut.result()
                        if passed:
                            passed_filters += 1
                        if cand is not None:
                            candidates.append(cand)
                        if log_verbose and scan_total > 250 and (
                            scanned_count % scan_progress_step == 0 or scanned_count == scan_total
                        ):
                            elapsed_scan = max(0.01, time.monotonic() - scan_t0)
                            rate_scan = scanned_count / elapsed_scan
                            eta_scan = (scan_total - scanned_count) / rate_scan if rate_scan > 0 else 0.0
                            _log(
                                "scan",
                                f"Progress: {scanned_count}/{scan_total} ({scanned_count / scan_total * 100:.0f}%) "
                                f"| liquid_checked={passed_filters} | signals={len(candidates)} "
                                f"| {rate_scan:.0f} sym/s | {elapsed_scan:.1f}s (~{eta_scan:.0f}s left)",
                            )
            else:
                for it in eligible_items:
                    scanned_count += 1
                    passed, cand = _scan_one(it)
                    if passed:
                        passed_filters += 1
                    if cand is not None:
                        candidates.append(cand)
                    if log_verbose and scan_total > 250 and (
                        scanned_count % scan_progress_step == 0 or scanned_count == scan_total
                    ):
                        elapsed_scan = max(0.01, time.monotonic() - scan_t0)
                        rate_scan = scanned_count / elapsed_scan
                        eta_scan = (scan_total - scanned_count) / rate_scan if rate_scan > 0 else 0.0
                        _log(
                            "scan",
                            f"Progress: {scanned_count}/{scan_total} ({scanned_count / scan_total * 100:.0f}%) "
                            f"| liquid_checked={passed_filters} | signals={len(candidates)} "
                            f"| {rate_scan:.0f} sym/s | {elapsed_scan:.1f}s (~{eta_scan:.0f}s left)",
                        )

        # Normalize by ticker first so even custom strategies without tiebreakers stay deterministic
        candidates.sort(key=lambda c: str(c.get("ticker", "")))
        # Deterministic strategy sort (best candidate first; supports cross-sectional ranking)
        candidates = strategy.rank_candidates(candidates)

        if due_rank_tickers:
            due_positions = [
                p for p in open_positions
                if not _is_cash_sweep_pos(p) and str(p.get("ticker", "")).upper().strip() in due_rank_tickers
            ]
            decay_exits, reviewed_tks = strategy.select_rank_decay_exits(due_positions, candidates, cfg)
            exited_by_decay: set[str] = set()
            if reviewed_tks or decay_exits:
                kept_after_review: list[dict[str, Any]] = []
                slip_d = SLIPPAGE_BPS / 10_000.0
                for pos in open_positions:
                    tk_p = str(pos.get("ticker", "")).upper().strip()
                    if not _is_cash_sweep_pos(pos) and tk_p in reviewed_tks:
                        pos["last_rank_review_bars"] = int(pos.get("bars_held", 0))
                    if not _is_cash_sweep_pos(pos) and tk_p in decay_exits:
                        bar_info = _lookup_bar_at_date(
                            ticker=tk_p,
                            session_date=session_date,
                            session_day_i64=session_day_i64,
                            raw_market_data=raw_market_data,
                            precomputed_universe=precomputed_universe,
                            qqq_bars=qqq_bars,
                            strategy=strategy,
                            cfg=cfg,
                            bars_pre_finalized=bars_pre_finalized,
                            is_backtest=is_backtest,
                        )
                        if bar_info is not None and bar_info[3] > 0:
                            exit_fill = round(max(0.01, bar_info[2] * (1.0 - slip_d)), 4)
                            exit_reason = str(decay_exits[tk_p] or "RANK_DECAY_EXIT")
                            trade_rec, cash_delta = _close_position_record(
                                pos=pos,
                                exit_fill=exit_fill,
                                exit_reason=exit_reason,
                                session_date=session_date,
                                session_fx=session_fx,
                                tax_ledger=tax_ledger,
                                bars_held_override=int(pos.get("bars_held", 0)),
                            )
                            cash = round(cash + cash_delta, 2)
                            closed_trades.append(trade_rec)
                            new_exits.append(trade_rec)
                            exited_by_decay.add(tk_p)
                            held_tickers.discard(str(pos["ticker"]))
                            if pos.get("underlying_ticker"):
                                held_tickers.discard(str(pos["underlying_ticker"]))
                            stock_open_count = max(0, stock_open_count - 1)
                            _log(
                                "trade",
                                f"{session_str} EXIT {tk_p} ({exit_reason}) {trade_rec['shares']}sh @ ${exit_fill:.2f} | "
                                f"net=${trade_rec['net_usd_gain']:+,.2f} ({trade_rec['r_multiple']:+.2f}R) | "
                                f"tax=${trade_rec['tax_delta_usd']:+,.2f} (₪{trade_rec['tax_delta_ils']:+,.2f})",
                            )
                            continue
                    kept_after_review.append(pos)
                open_positions = kept_after_review
            candidates = [
                c for c in candidates
                if str(c.get("ticker", "")) not in held_tickers
                and str(c.get("ticker", "")).upper().strip() not in exited_by_decay
                and (
                    eligible_scan_tickers is None
                    or str(c.get("ticker", "")).upper().strip() in eligible_scan_tickers
                )
            ]

        if log_verbose:
            _log(
                "scan",
                f"Scan done in {time.monotonic() - scan_t0:.1f}s | "
                f"universe={total_scan_pool}, passed_filters={passed_filters}, signals={len(candidates)}",
            )
            if candidates:
                top_str = ", ".join(
                    f"{c['ticker']}(conv={c.get('conviction', 0.0):.1f}, "
                    f"pot={c.get('potential', 0.0):.1f}, rr={c.get('headroom_r', 0.0):.1f}R)"
                    for c in candidates[:5]
                )
                _log("scan", f"Top candidates: {top_str}")

    # ------------------------------------------------------------------
    # 3. Execute New Entries Up to MAX_POSITIONS (+ Real 2x ETF & QQQ Redemption)
    # ------------------------------------------------------------------
    stock_invested = sum(p["shares"] * p["current_price"] for p in open_positions if not _is_cash_sweep_pos(p))
    total_invested_now = sum(p["shares"] * p["current_price"] for p in open_positions)
    current_equity = cash + total_invested_now
    max_exposure_ratio = max(0.0, float(strategy.max_total_exposure(cfg)))
    max_exposure_cap = max_exposure_ratio * current_equity
    stock_open_count = sum(1 for p in open_positions if not _is_cash_sweep_pos(p))

    max_entries_today = strategy.max_entries_per_session(cfg)
    max_per_sector = strategy.max_positions_per_sector(cfg)
    cooldown_days = max(0, int(strategy.stopout_cooldown_bars(cfg)))
    entries_opened_today = 0
    sector_counts: dict[str, int] = {}
    held_issuers: set[str] = set()
    for p in open_positions:
        if _is_cash_sweep_pos(p):
            continue
        iss_k = _canonical_issuer_key(p.get("underlying_ticker") or p.get("ticker"))
        if iss_k:
            held_issuers.add(iss_k)
        if max_per_sector is not None and max_per_sector > 0:
            sec_k = _canonical_sector_key(p.get("sector"))
            if sec_k:
                sector_counts[sec_k] = sector_counts.get(sec_k, 0) + 1
    stopped_recent: set[str] = set()
    if cooldown_days > 0 and closed_trades:
        cur_ord = session_date.toordinal()
        # Convert trading-bar cooldown approximately to calendar days (~1.42x) so weekends don't shorten cooldown
        cal_cooldown = int(math.ceil(cooldown_days * 1.42))
        for ct in reversed(closed_trades):
            if ct.get("is_cash_sweep"):
                continue
            ex_d_str = str(ct.get("exit_date") or "").strip()
            if not ex_d_str:
                continue
            try:
                ex_ord = pd.Timestamp(ex_d_str).toordinal()
            except Exception:
                continue
            if cur_ord - ex_ord > cal_cooldown:
                break
            reason_ct = str(ct.get("exit_reason") or "").upper()
            if reason_ct in {"INITIAL_STOP", "GAP_DOWN_STOP", "FAILED_BREAKOUT_EXIT"}:
                stopped_recent.add(str(ct.get("ticker") or "").upper().strip())

    for cand in (candidates if allow_new_entries else []):
        if stock_open_count >= max_positions:
            if log_verbose:
                _log("entry", f"Reached max_positions ({max_positions}); skipping remaining candidates.")
            break
        if max_entries_today is not None and max_entries_today > 0 and entries_opened_today >= max_entries_today:
            if log_verbose:
                _log("entry", f"Reached max_entries_per_session ({max_entries_today}); skipping remaining candidates.")
            break
        cand_tk = str(cand["ticker"]).upper().strip()
        cand_issuer = _canonical_issuer_key(cand_tk)
        if cand_tk in held_tickers or (sweep_ticker and cand_tk == sweep_ticker):
            continue
        if cand_issuer and cand_issuer in held_issuers:
            if log_verbose:
                _log("entry", f"SKIP {cand_tk}: duplicate share class for held issuer {cand_issuer}")
            continue
        if cand_tk in stopped_recent:
            if log_verbose:
                _log("entry", f"SKIP {cand_tk}: post-stopout cooldown ({cooldown_days}b active)")
            continue
        cand_sec = _canonical_sector_key(cand.get("sector"))
        if (
            max_per_sector is not None
            and max_per_sector > 0
            and cand_sec
            and sector_counts.get(cand_sec, 0) >= max_per_sector
        ):
            if log_verbose:
                _log("entry", f"SKIP {cand_tk}: sector cap reached ({cand.get('sector')} -> {cand_sec}, max {max_per_sector})")
            continue
        accepted, skip_reason = strategy.accept_candidate(cand, cfg)
        if not accepted:
            if log_verbose:
                _log("entry", f"SKIP {cand_tk}: {skip_reason or 'rejected by strategy'}")
            continue

        # Check for verified real 2x leveraged ETF (zero synthetic pre-inception data)
        exec_tk = cand_tk
        exec_price = float(cand["close"])
        exec_dv = float(cand["dollar_volume"])
        is_lev_entry = False
        lev_tk = strategy.leveraged_etf_for_candidate(cand, cfg)
        if lev_tk:
            lev_bar = _lookup_bar_at_date(
                ticker=lev_tk,
                session_date=session_date,
                session_day_i64=session_day_i64,
                raw_market_data=raw_market_data,
                precomputed_universe=precomputed_universe,
                qqq_bars=qqq_bars,
                strategy=strategy,
                cfg=cfg,
                bars_pre_finalized=bars_pre_finalized,
                is_backtest=is_backtest,
            )
            min_lev_dv = float(strategy.min_leveraged_etf_dollar_vol(cfg))
            if lev_bar is not None:
                _, _, l_close, l_vol, l_dv20, _, _ = lev_bar
                if l_vol > 0 and l_close > 0 and l_dv20 >= min_lev_dv:
                    exec_tk = str(lev_tk).upper().strip()
                    exec_price = l_close
                    exec_dv = l_dv20
                    is_lev_entry = True
        if exec_tk in held_tickers:
            continue

        initial_stop = 0.0 if is_lev_entry else strategy.initial_stop_price(cand)
        notional_pct = strategy.entry_notional_pct(cand, cfg)
        sweep_pos = _find_cash_sweep_pos(open_positions, sweep_ticker) if sweep_ticker else None
        est_sweep_net = 0.0
        if sweep_pos is not None:
            slip_s = SLIPPAGE_BPS / 10_000.0
            s_fill = round(max(0.01, float(sweep_pos["current_price"]) * (1.0 - slip_s)), 4)
            est_sweep_net = _estimate_sweep_net_cash(
                sweep_pos, int(sweep_pos["shares"]), s_fill, session_str, session_fx, tax_ledger
            )
        available_cash = min(cash + est_sweep_net, max(0.0, max_exposure_cap - stock_invested))
        entry_sf = _split_factor_after_day(
            precomputed_universe.get(exec_tk) if precomputed_universe else None,
            raw_market_data.get(exec_tk) if raw_market_data else None,
            session_day_i64,
        )
        if notional_pct is not None:
            shares, fill_price, entry_comm = compute_shares_for_notional_pct(
                equity=current_equity,
                cash=available_cash,
                raw_entry_price=exec_price,
                target_pct=float(notional_pct),
                avg_dollar_volume=exec_dv,
                max_position_weight=max_pos_weight,
                split_factor=entry_sf,
            )
        else:
            shares, fill_price, entry_comm = compute_shares_for_entry(
                equity=current_equity,
                cash=available_cash,
                raw_entry_price=exec_price,
                initial_stop=initial_stop,
                avg_dollar_volume=exec_dv,
                risk_pct=float(strategy.entry_risk_pct(cand, cfg)),
                max_position_weight=max_pos_weight,
                split_factor=entry_sf,
            )
        if shares <= 0:
            if log_verbose:
                _log(
                    "entry",
                    f"SKIP {exec_tk}: computed 0 shares "
                    f"(avail=${available_cash:,.2f}, price=${exec_price:.2f}, stop=${initial_stop:.2f})",
                )
            continue

        needed_usd = shares * fill_price + entry_comm
        if needed_usd > cash and sweep_pos is not None:
            got = _redeem_cash_sweep_for_need(
                open_positions=open_positions,
                sweep_pos=sweep_pos,
                shortfall_usd=needed_usd - cash,
                session_date=session_date,
                session_fx=session_fx,
                tax_ledger=tax_ledger,
                closed_trades=closed_trades,
                new_exits=new_exits,
            )
            cash = round(cash + got, 2)
            redeemed_sweep_this_session = True
            min_lot_notional = (
                max(100.0, min(MIN_POSITION_NOTIONAL, current_equity * float(notional_pct) * 0.5))
                if notional_pct is not None
                else MIN_POSITION_NOTIONAL
            )
            while shares > 0 and (shares * fill_price + calc_commission(shares, split_factor=entry_sf, notional=shares * fill_price)) > cash + 1e-6:
                shares -= 1
            if shares <= 0 or (shares * fill_price) < min_lot_notional:
                continue
            entry_comm = calc_commission(shares, split_factor=entry_sf, notional=shares * fill_price)

        stock_invested += shares * fill_price
        cash = round(cash - (shares * fill_price + entry_comm), 2)
        strat_fields = strategy.init_position_fields(cand, session_str)
        pos_rec: dict[str, Any] = {
            "ticker": exec_tk,
            "sector": cand.get("sector", "Unknown"),
            "shares": shares,
            "entry_date": session_str,
            "entry_price": fill_price,
            "current_price": round(exec_price, 4),
            "entry_commission": entry_comm,
            "entry_fx": session_fx,
            "initial_stop": round(initial_stop, 2),
            "current_stop": round(initial_stop, 2),
            "consol_high": round(float(cand.get("consol_high", exec_price)), 2),
            "last_range_end_date": session_str,
            "bars_held": 0,
            "unrealized_pnl_usd": round((exec_price - fill_price) * shares, 2),
            "unrealized_pnl_pct": round(((exec_price / fill_price) - 1.0) * 100.0, 2),
            "potential": float(cand.get("potential", 0.0)),
            "conviction": float(cand.get("conviction", 0.0)),
            "headroom_r": float(cand.get("headroom_r", 0.0)),
            "is_recovery_base": bool(cand.get("is_recovery_base", False)),
            "stop_history": [],
            **strat_fields,
        }
        if is_lev_entry:
            pos_rec["underlying_ticker"] = cand_tk
            pos_rec["is_leveraged_etf"] = True
            pos_rec["leverage_factor"] = 2.0
            pos_rec["entry_underlying_price"] = round(float(cand["close"]), 4)
        if notional_pct is not None:
            pos_rec["target_weight_pct"] = round(float(notional_pct) * 100.0, 2)
        if current_equity > 0:
            pos_rec["allocated_weight_pct"] = round(((shares * fill_price) / current_equity) * 100.0, 2)
        open_positions.append(pos_rec)
        stock_open_count += 1
        entries_opened_today += 1
        if cand_sec:
            sector_counts[cand_sec] = sector_counts.get(cand_sec, 0) + 1
        held_tickers.add(exec_tk)
        held_tickers.add(cand_tk)
        if cand_issuer:
            held_issuers.add(cand_issuer)

        entry_event: dict[str, Any] = {
            "ticker": exec_tk,
            "shares": shares,
            "entry_price": fill_price,
            "initial_stop": pos_rec["initial_stop"],
            "commission": entry_comm,
            "potential": pos_rec["potential"],
            "conviction": pos_rec["conviction"],
            "headroom_r": pos_rec["headroom_r"],
        }
        if "target_weight_pct" in pos_rec:
            entry_event["target_weight_pct"] = pos_rec["target_weight_pct"]
        if "allocated_weight_pct" in pos_rec:
            entry_event["allocated_weight_pct"] = pos_rec["allocated_weight_pct"]
        if is_lev_entry:
            entry_event["underlying_ticker"] = cand_tk
            entry_event["is_leveraged_etf"] = True
            entry_event["leverage_factor"] = 2.0
        new_entries.append(entry_event)
        lev_tag = f" [2X {cand_tk}]" if is_lev_entry else ""
        w_tag = f" | w={pos_rec['allocated_weight_pct']:.1f}%" if "allocated_weight_pct" in pos_rec else ""
        _log(
            "trade",
            f"{session_str} BUY {exec_tk}{lev_tag} {shares}sh @ ${fill_price:.2f} | "
            f"stop=${pos_rec['initial_stop']:.2f} | comm=${entry_comm:.2f} | "
            f"conv={pos_rec['conviction']:.1f} | pot={pos_rec['potential']:.1f}%{w_tag} | cash_left=${cash:,.2f}",
        )

    # Park remaining idle cash into default QQQ sweep (scaled floor avoids tiny churn round-trips at high equity)
    sweep_min_pct = max(0.0, float(strategy.min_cash_sweep_pct(cfg)))
    effective_sweep_min_usd = max(sweep_min_usd, round(current_equity * sweep_min_pct, 2))
    if sweep_ticker and not redeemed_sweep_this_session and cash > MIN_COMMISSION and (effective_sweep_min_usd <= 0.0 or cash >= effective_sweep_min_usd):
        cash = _sweep_idle_cash_to_etf(
            sweep_ticker=sweep_ticker,
            cash=cash,
            min_sweep_usd=effective_sweep_min_usd,
            open_positions=open_positions,
            new_entries=new_entries,
            session_date=session_date,
            session_day_i64=session_day_i64,
            session_fx=session_fx,
            raw_market_data=raw_market_data,
            precomputed_universe=precomputed_universe,
            qqq_bars=qqq_bars,
            strategy=strategy,
            cfg=cfg,
            bars_pre_finalized=bars_pre_finalized,
            is_backtest=is_backtest,
        )

    # ------------------------------------------------------------------
    # 4. Update Equity Curve & Summary
    # ------------------------------------------------------------------
    invested_val = round(sum(p["shares"] * p["current_price"] for p in open_positions), 2)
    total_equity = round(cash + invested_val, 2)

    prev_peak = max([float(p["equity"]) for p in equity_curve] + [INITIAL_CAPITAL, total_equity])
    dd_pct = round(((prev_peak - total_equity) / prev_peak) * 100.0, 2) if prev_peak > 0 else 0.0

    raw_spy_val = spy_close_ser.asof(session_date) if not spy_close_ser.empty else np.nan
    if raw_spy_val is not None and np.isfinite(float(raw_spy_val)):
        spy_val_now = float(raw_spy_val)
    elif equity_curve:
        spy_val_now = float(state["metadata"].get("spy_last_price") or INITIAL_CAPITAL)
    else:
        spy_val_now = INITIAL_CAPITAL

    if not equity_curve:
        spy_base = spy_val_now
        spy_base_fx = session_fx
    else:
        spy_base = float(state["metadata"].get("spy_base_price") or spy_val_now)
        spy_base_fx = float(state["metadata"].get("spy_base_fx") or session_fx)
    state["metadata"]["spy_base_price"] = spy_base
    state["metadata"]["spy_base_fx"] = spy_base_fx
    state["metadata"]["spy_last_price"] = spy_val_now
    spy_norm = round(INITIAL_CAPITAL * (spy_val_now / spy_base), 2) if spy_base > 0 else INITIAL_CAPITAL
    spy_after_tax = _compute_benchmark_after_tax(
        base_price=spy_base,
        cur_price=spy_val_now,
        base_fx=spy_base_fx,
        cur_fx=session_fx,
        initial_capital=INITIAL_CAPITAL,
        tax_rate=tax_ledger.tax_rate,
    )

    has_curve = bool(equity_curve)
    qqq_norm, qqq_after_tax = _update_benchmark_point(
        state["metadata"], "qqq", qqq_close_ser, session_date, session_fx,
        INITIAL_CAPITAL, tax_ledger.tax_rate, has_curve,
    )
    qld_norm, qld_after_tax = _update_benchmark_point(
        state["metadata"], "qld", qld_close_ser, session_date, session_fx,
        INITIAL_CAPITAL, tax_ledger.tax_rate, has_curve,
    )
    tqqq_norm, tqqq_after_tax = _update_benchmark_point(
        state["metadata"], "tqqq", tqqq_close_ser, session_date, session_fx,
        INITIAL_CAPITAL, tax_ledger.tax_rate, has_curve,
    )

    pt_split_factors = {
        str(p.get("ticker", "")).upper().strip(): _split_factor_after_day(
            precomputed_universe.get(str(p.get("ticker", "")).upper().strip()) if precomputed_universe else None,
            raw_market_data.get(str(p.get("ticker", "")).upper().strip()) if raw_market_data else None,
            session_day_i64,
        )
        for p in open_positions
    }
    est_exit_tax_pt, est_exit_comm_pt = _estimate_portfolio_liquidation_tax_usd(
        open_positions=open_positions,
        tax_ledger=tax_ledger,
        session_date=session_str,
        session_fx=session_fx,
        split_factors=pt_split_factors,
    )
    eq_after_exit_tax = round(total_equity - est_exit_tax_pt - est_exit_comm_pt, 2)

    curve_pt: dict[str, Any] = {
        "date": session_str,
        "equity": total_equity,
        "equity_after_exit_tax": eq_after_exit_tax,
        "cash": cash,
        "invested": invested_val,
        "drawdown_pct": dd_pct,
        "cumulative_tax_usd": round(tax_ledger.cumulative_tax_paid_usd, 2),
        "benchmark_spy_norm": spy_norm,
        "benchmark_spy_after_tax": spy_after_tax,
    }
    for key, norm_val, tax_val in (
        ("qqq", qqq_norm, qqq_after_tax),
        ("qld", qld_norm, qld_after_tax),
        ("tqqq", tqqq_norm, tqqq_after_tax),
    ):
        if norm_val is not None:
            curve_pt[f"benchmark_{key}_norm"] = norm_val
        if tax_val is not None:
            curve_pt[f"benchmark_{key}_after_tax"] = tax_val
    equity_curve.append(curve_pt)

    state["cash"] = cash
    state["open_positions"] = open_positions
    state["closed_trades"] = closed_trades
    state["tax_ledger"] = tax_ledger.to_dict()
    state["equity_curve"] = equity_curve
    state["metadata"]["last_processed_date"] = session_str
    state["summary"] = compute_portfolio_summary(
        INITIAL_CAPITAL,
        cash,
        open_positions,
        closed_trades,
        equity_curve,
        tax_ledger,
        cfg.timeframe,
        session_date=session_str,
        session_fx=session_fx,
    )
    state["last_run_report"] = {
        "session_date": session_str,
        "signals_detected": len(candidates),
        "top_candidates": [
            {
                "ticker": c["ticker"],
                "conviction": float(c.get("conviction", 0.0)),
                "potential": float(c.get("potential", 0.0)),
                "headroom_r": float(c.get("headroom_r", 0.0)),
                "sector": c.get("sector", "Unknown"),
                "sector_rs_pct": c.get("sector_rs_pct"),
                "is_recovery_base": bool(c.get("is_recovery_base", False)),
                "cleanliness_score": float(c.get("cleanliness_score", 0.0)),
            }
            for c in candidates[:15]
        ],
        "new_entries": new_entries,
        "new_exits": new_exits,
        "stop_ratchets": stop_ratchets,
    }
    state["last_run_report"]["telegram_text"] = format_report_text(
        state, report_kind="weekly" if cfg.is_weekly else "daily"
    )
    if log_verbose:
        _log(
            "session",
            f"=== {session_str} DONE in {time.monotonic() - session_t0:.1f}s | "
            f"equity=${total_equity:,.2f} (cash=${cash:,.2f}, inv=${invested_val:,.2f}) | "
            f"dd=-{dd_pct:.2f}% | open={len(open_positions)}/{max_positions} | "
            f"tax_paid=${tax_ledger.cumulative_tax_paid_usd:,.2f} (₪{tax_ledger.cumulative_tax_paid_ils:,.2f}) ===",
        )
    return state


def close_all_positions_at_session_close(
    state: dict[str, Any],
    session_date: pd.Timestamp,
    raw_market_data: dict[str, pd.DataFrame],
    fx_provider: FxRateProvider,
    cfg: BaseStrategyConfig,
    bars_pre_finalized: bool = False,
) -> dict[str, Any]:
    """
    Sell all remaining open positions at the closing price of `session_date`
    (with slippage, commission, and Israeli tax) at the end of a test period.
    """
    open_positions = list(state.get("open_positions", []))
    if not open_positions:
        return state

    session_date = to_naive_market_ts(session_date)
    session_str = session_date.strftime("%Y-%m-%d")
    _log("closeout", f"Liquidating {len(open_positions)} remaining open position(s) at {session_str} close (TEST_PERIOD_CLOSE)...")
    session_fx = fx_provider.get_rate(session_date)
    cash = float(state["cash"])
    tax_ledger = IsraeliTaxLedger.from_dict(state["tax_ledger"])
    closed_trades = list(state["closed_trades"])
    equity_curve = list(state["equity_curve"])
    slip = SLIPPAGE_BPS / 10_000.0
    closeout_exits: list[dict[str, Any]] = []

    for pos in open_positions:
        tk = pos["ticker"]
        close_px = float(pos["current_price"])
        raw_df = raw_market_data.get(tk)
        if raw_df is not None and not raw_df.empty:
            bars = raw_df if bars_pre_finalized else finalize_bars(raw_df, cfg, is_backtest=True)
            if not bars_pre_finalized:
                bars = bars.copy()
                bars["Date"] = to_naive_market_series(bars["Date"])
            bars = bars[bars["Date"] <= session_date]
            if not bars.empty and np.isfinite(float(bars["Close"].iloc[-1])):
                close_px = float(bars["Close"].iloc[-1])

        exit_fill = round(max(0.01, close_px * (1.0 - slip)), 4)
        exit_sf = _split_factor_after_day(None, raw_df, to_day_i64(session_date))
        trade_rec, cash_delta = _close_position_record(
            pos=pos,
            exit_fill=exit_fill,
            exit_reason="TEST_PERIOD_CLOSE",
            session_date=session_date,
            session_fx=session_fx,
            tax_ledger=tax_ledger,
            bars_held_override=max(1, int(pos.get("bars_held", 0))),
            split_factor=exit_sf,
        )
        cash = round(cash + cash_delta, 2)
        closed_trades.append(trade_rec)
        closeout_exits.append(trade_rec)
        _log(
            "closeout",
            f"CLOSED {tk} {trade_rec['shares']}sh @ ${exit_fill:.2f} | "
            f"net=${trade_rec['net_usd_gain']:+,.2f} ({trade_rec['r_multiple']:+.2f}R) | "
            f"tax=${trade_rec['tax_delta_usd']:+,.2f}",
        )

    if equity_curve and equity_curve[-1]["date"] == session_str:
        prior_peaks = [float(p["equity"]) for p in equity_curve[:-1]] + [INITIAL_CAPITAL, cash]
        peak = max(prior_peaks)
        dd_pct = round(((peak - cash) / peak) * 100.0, 2) if peak > 0 else 0.0
        equity_curve[-1].update({
            "equity": cash,
            "cash": cash,
            "invested": 0.0,
            "drawdown_pct": dd_pct,
            "cumulative_tax_usd": round(tax_ledger.cumulative_tax_paid_usd, 2),
        })

    state["cash"] = cash
    state["open_positions"] = []
    state["closed_trades"] = closed_trades
    state["tax_ledger"] = tax_ledger.to_dict()
    state["equity_curve"] = equity_curve
    state["summary"] = compute_portfolio_summary(
        INITIAL_CAPITAL, cash, [], closed_trades, equity_curve, tax_ledger, cfg.timeframe
    )
    last_run = dict(state.get("last_run_report") or {})
    existing_exits = list(last_run.get("new_exits", []))
    last_run["new_exits"] = existing_exits + closeout_exits
    state["last_run_report"] = last_run
    state["last_run_report"]["telegram_text"] = format_report_text(
        state, report_kind="weekly" if cfg.is_weekly else "daily"
    )
    return state


def run_historical_simulation(
    timeframe: str | None,
    sim_start: str,
    sim_end: str,
    output_path: str,
    max_tickers: int | None = None,
    strategy: BaseStrategy | None = None,
    strategy_name: str | None = None,
    close_positions_at_end: bool = False,
) -> dict[str, Any]:
    """
    Chronological historical test mode across `[sim_start, sim_end]` for a single
    strategy account running strictly on its own configured timeframe.
    """
    strategy = strategy or get_strategy(strategy_name)
    resolved_tf = strategy.enforce_timeframe(timeframe)
    cfg = strategy.prepare_config(resolved_tf, max_tickers=max_tickers)
    sim_t0 = time.monotonic()
    _log(
        "sim",
        f"Starting {resolved_tf.upper()} historical simulation: {sim_start} -> {sim_end} "
        f"(strategy={strategy.name}, account={strategy.account_id}, output={output_path})",
    )
    start_ts = to_naive_market_ts(sim_start)
    end_ts = to_naive_market_ts(sim_end)

    custom_u = strategy.custom_universe(cfg)
    hist_u = strategy.historical_universe_snapshots(start_ts, end_ts, cfg) if custom_u is None else None
    if custom_u is not None:
        universe, sector_map = custom_u
        pit_snapshots = [(start_ts, set(universe))]
        _log("sim", f"[{strategy.account_id}] Step 1/5: Using strategy-curated universe ({len(universe)} symbols).")
    elif hist_u is not None:
        universe, pit_snapshots, sector_map = hist_u
        if cfg.max_tickers:
            universe = universe[: cfg.max_tickers]
            u_cap = set(universe)
            pit_snapshots = [(dt, members & u_cap) for dt, members in pit_snapshots]
            _log("sim", f"[{strategy.account_id}] Applied max_tickers cap -> {len(universe)} stocks")
        _log("sim", f"[{strategy.account_id}] Step 1/5: Loaded strategy dynamic universe ({len(universe)} stocks, {len(pit_snapshots)} snapshots).")
    elif getattr(strategy, "universe_scope", "all") == "sp500":
        _log("sim", f"[{strategy.account_id}] Step 1/5: Loading point-in-time S&P 500 constituent snapshots...")
        universe, pit_snapshots, sector_map = get_historical_sp500_window_snapshots(start_ts, end_ts)
        if cfg.max_tickers:
            universe = universe[: cfg.max_tickers]
            _log("sim", f"[{strategy.account_id}] Applied max_tickers cap -> {len(universe)} symbols")
    else:
        _log("sim", f"[{strategy.account_id}] Step 1/5: Loading point-in-time ALL-US-Stocks universe snapshots...")
        universe, pit_snapshots, sector_map = get_historical_window_snapshots_with_sectors(start_ts, end_ts)
        if cfg.max_tickers:
            universe = universe[: cfg.max_tickers]
            _log("sim", f"[{strategy.account_id}] Applied max_tickers cap -> {len(universe)} symbols")
    universe_set = set(universe)
    strategy.prepare_universe_metadata(universe, end_ts, cfg=cfg, sector_map=sector_map)

    sweep_ref = strategy.cash_sweep_ticker(cfg)
    extra_ref_set = set(strategy.extra_reference_tickers(cfg))
    if sweep_ref:
        extra_ref_set.add(str(sweep_ref).upper().strip())
    ref_etf_tickers = sorted(set(SECTOR_TO_ETF.values()) | extra_ref_set | set(_BENCHMARK_TICKERS))
    _log(
        "sim",
        f"[{strategy.account_id}] Step 2/5: Downloading SPY/QQQ/QLD/TQQQ, {len(ref_etf_tickers)} reference ETFs, "
        f"and historical OHLCV for {len(universe)} symbols...",
    )
    sim_span_days = max(3000, int((end_ts - start_ts).days) + 450)
    batch_extra_days = extra_calendar_days_for_span(sim_span_days, int(getattr(cfg, "history_calendar_days", 3000)))
    spy_raw = fetch_single_symbol_daily(
        "SPY", end_ts, lookback_days=sim_span_days, auto_adjust=cfg.use_adjusted_data
    )
    etf_raw = fetch_daily_raw_batch(
        ref_etf_tickers, end_ts, cfg, extra_calendar_days=batch_extra_days, label="sector/reference ETFs", use_cache=True
    )
    for b_tk in _BENCHMARK_TICKERS:
        if etf_raw.get(b_tk) is None or etf_raw[b_tk].empty:
            try:
                b_fb = fetch_single_symbol_daily(
                    b_tk, end_ts, lookback_days=sim_span_days, auto_adjust=cfg.use_adjusted_data
                )
                if b_fb is not None and not b_fb.empty:
                    etf_raw[b_tk] = b_fb
            except Exception as exc:
                _log("sim", f"[{strategy.account_id}] Real {b_tk} unavailable for window ({type(exc).__name__}: {exc}); will synthesize if supported.")
    missing_from_etf = [tk for tk in universe if tk not in etf_raw or etf_raw[tk] is None]
    raw_data: dict[str, pd.DataFrame] = {
        tk: etf_raw[tk] for tk in universe if tk in etf_raw and etf_raw[tk] is not None
    }
    if missing_from_etf:
        raw_data.update(
            fetch_daily_raw_batch(
                missing_from_etf, end_ts, cfg, extra_calendar_days=batch_extra_days, label="tradable universe", use_cache=True
            )
        )
    synthetic_meta = backfill_leveraged_etfs(
        etf_raw=etf_raw,
        spy_raw=spy_raw,
        start_ts=start_ts,
        end_ts=end_ts,
        cfg=cfg,
        raw_data=raw_data,
        required_tickers=ref_etf_tickers,
        universe_tickers=universe,
        fetch_rf_fn=lambda: fetch_single_symbol_daily(IRX_TICKER, end_ts, lookback_days=sim_span_days, auto_adjust=False),
        fetch_underlying_fn=lambda u_tk: fetch_single_symbol_daily(
            u_tk, end_ts, lookback_days=sim_span_days, auto_adjust=cfg.use_adjusted_data
        ),
    )

    _log(
        "sim",
        f"[{strategy.account_id}] Step 3/5: Precomputing {resolved_tf} bars & signals [{strategy.name}] "
        f"for {len(raw_data)} symbols (workers={cfg.eval_max_workers})...",
    )
    pre_t0 = time.monotonic()
    if "SPY" in strategy.extra_reference_tickers(cfg) and (etf_raw.get("SPY") is None or etf_raw["SPY"].empty) and spy_raw is not None and not spy_raw.empty:
        etf_raw["SPY"] = spy_raw
    finalized_etfs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    finalized_ref_bars: dict[str, pd.DataFrame] = {}
    for etf, df in sorted(etf_raw.items()):
        if df is None or df.empty:
            continue
        bars = finalize_bars(df, cfg, is_backtest=True)
        bars = prepare_ohlcv_df(bars, end_ts)
        if not bars.empty:
            finalized_etfs[etf] = (
                series_to_day_i64(bars["Date"]),
                bars["Close"].to_numpy(dtype=float),
            )
            finalized_ref_bars[etf] = bars
    if finalized_ref_bars:
        strategy.set_reference_data(finalized_ref_bars, cfg=cfg)

    def _precompute_one(item: tuple[str, pd.DataFrame]) -> tuple[str, pd.DataFrame | None, dict[str, Any] | None]:
        tk, df = item
        if df is None or df.empty:
            return tk, None, None
        bars = finalize_bars(df, cfg, is_backtest=True)
        if bars.empty:
            return tk, None, None
        bars["Date"] = to_naive_market_series(bars["Date"])
        bars.attrs["ticker"] = tk
        precomp = strategy.precompute_history(bars, end_ts, cfg)
        if precomp is None:
            return tk, None, None
        precomp.setdefault("ticker", tk)
        return tk, precomp["work"], precomp

    precomputed_universe: dict[str, dict[str, Any]] = {}
    finalized_data: dict[str, pd.DataFrame] = {}
    breakouts_by_day: dict[int, list[tuple[str, int]]] = {}
    breakout_tickers: list[str] = []
    has_unindexed_breakouts = False
    total_breakout_events = 0

    raw_items = sorted(raw_data.items())
    total_raw = len(raw_items)
    pre_step = max(250, min(1000, total_raw // 8)) if total_raw > 250 else max(1, total_raw)
    done_pre = 0
    with ThreadPoolExecutor(max_workers=cfg.eval_max_workers) as pool:
        futures = [pool.submit(_precompute_one, it) for it in raw_items]
        for fut in as_completed(futures):
            done_pre += 1
            tk, work_df, precomp = fut.result()
            if precomp is not None and work_df is not None:
                precomp.setdefault("ticker", tk)
                precomputed_universe[tk] = precomp
                finalized_data[tk] = work_df
                bmap = precomp.get("breakouts")
                if bmap is None:
                    has_unindexed_breakouts = True
                    breakout_tickers.append(tk)
                elif bmap:
                    breakout_tickers.append(tk)
                    dates_d = precomp["dates_d"]
                    for bar_idx in bmap:
                        d_i64 = int(dates_d[bar_idx])
                        breakouts_by_day.setdefault(d_i64, []).append((tk, bar_idx))
                        total_breakout_events += 1
            if total_raw > 250 and (done_pre % pre_step == 0 or done_pre == total_raw):
                elapsed_pre = max(0.01, time.monotonic() - pre_t0)
                rate_pre = done_pre / elapsed_pre
                eta_pre = (total_raw - done_pre) / rate_pre if rate_pre > 0 else 0.0
                _log(
                    "sim",
                    f"[{strategy.account_id}] Precompute: {done_pre}/{total_raw} ({done_pre / total_raw * 100:.0f}%) "
                    f"| active={len(precomputed_universe)} | events={total_breakout_events} "
                    f"| {rate_pre:.0f} sym/s | {elapsed_pre:.1f}s (~{eta_pre:.0f}s left)",
                )
    breakout_tickers.sort()
    precomputed_universe = {k: precomputed_universe[k] for k in sorted(precomputed_universe)}
    finalized_data = {k: finalized_data[k] for k in sorted(finalized_data)}
    for d_i64 in breakouts_by_day:
        breakouts_by_day[d_i64].sort()
    raw_data.clear()
    _log(
        "sim",
        f"[{strategy.account_id}] Precomputed {len(precomputed_universe)}/{total_raw} eligible {resolved_tf} symbols "
        f"({total_breakout_events} indexed events across {len(breakout_tickers)} symbols) in {time.monotonic() - pre_t0:.1f}s.",
    )

    if not has_unindexed_breakouts:
        start_d_i64 = to_day_i64(start_ts)
        end_d_i64 = to_day_i64(end_ts)
        prefetch_tickers = sorted({
            tk
            for d_i64, items in breakouts_by_day.items()
            if start_d_i64 <= d_i64 <= end_d_i64
            for tk, _ in items
        })
    else:
        prefetch_tickers = list(breakout_tickers)
    if prefetch_tickers:
        strategy.prefetch_backtest_data(prefetch_tickers, start_ts, end_ts, cfg)

    fx_start = (start_ts - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    fx_end = end_ts.strftime("%Y-%m-%d")
    _log("sim", f"[{strategy.account_id}] Step 4/5: Loading USD/ILS FX rates ({fx_start} .. {fx_end})...")
    fx = FxRateProvider(preload_history=False)
    fx.load_rates(start_date=fx_start, end_date=fx_end)

    spy_bars = finalize_bars(spy_raw, cfg, is_backtest=True)
    spy_bars["Date"] = to_naive_market_series(spy_bars["Date"])
    spy_bars = spy_bars.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    spy_dates_d = series_to_day_i64(spy_bars["Date"])
    spy_close_arr = spy_bars["Close"].to_numpy(dtype=float)

    qqq_bars_sim = finalized_ref_bars.get("QQQ")
    qqq_dates_d, qqq_close_arr = finalized_etfs.get("QQQ", (None, None))
    qld_bars_sim = finalized_ref_bars.get("QLD")
    qld_dates_d, qld_close_arr = finalized_etfs.get("QLD", (None, None))
    tqqq_bars_sim = finalized_ref_bars.get("TQQQ")
    tqqq_dates_d, tqqq_close_arr = finalized_etfs.get("TQQQ", (None, None))

    sessions = spy_bars[(spy_bars["Date"] >= start_ts) & (spy_bars["Date"] <= end_ts)]["Date"].tolist()

    pit_elig_snapshots = [(to_day_i64(snap_dt), members & universe_set) for snap_dt, members in pit_snapshots]

    state = create_empty_portfolio_state(
        resolved_tf,
        mode="backtest",
        max_positions=strategy.max_positions(cfg),
        strategy_name=strategy.name,
        account_id=strategy.account_id,
    )
    if synthetic_meta:
        state["metadata"]["synthetic_etfs"] = synthetic_meta
    total_sessions = len(sessions)
    if total_sessions:
        _log(
            "sim",
            f"[{strategy.account_id}] Step 5/5: Replaying {total_sessions} {resolved_tf} session(s) "
            f"({to_naive_market_ts(sessions[0]).date()} -> {to_naive_market_ts(sessions[-1]).date()})...",
        )
    else:
        _log("sim", f"[{strategy.account_id}] Step 5/5: No SPY sessions found in range {sim_start} .. {sim_end}.")

    replay_t0 = time.monotonic()
    snap_idx = 0
    num_snaps = len(pit_elig_snapshots)
    for idx, sess in enumerate(sessions):
        sess_ts = to_naive_market_ts(sess)
        sess_d = to_day_i64(sess_ts)
        while snap_idx + 1 < num_snaps and pit_elig_snapshots[snap_idx + 1][0] <= sess_d:
            snap_idx += 1
        eligible_today = pit_elig_snapshots[snap_idx][1]

        spy_end = int(np.searchsorted(spy_dates_d, sess_d, side="right"))
        spy_ser = pd.Series(spy_close_arr[:spy_end], index=pd.DatetimeIndex(spy_bars["Date"].iloc[:spy_end]))
        sec_rs = _compute_sector_rs_map(
            sess_ts,
            cfg,
            spy_ser,
            pre_finalized_etfs=finalized_etfs,
            as_of_day_i64=sess_d,
            strategy=strategy,
        )
        is_final_session = (idx == total_sessions - 1) and total_sessions > 1
        state = step_portfolio_session(
            state=state,
            session_date=sess_ts,
            raw_market_data=finalized_data,
            sector_map=sector_map,
            spy_bars=spy_bars,
            sector_rs_map=sec_rs,
            fx_provider=fx,
            cfg=cfg,
            is_backtest=True,
            eligible_scan_tickers=eligible_today,
            bars_pre_finalized=True,
            allow_new_entries=not is_final_session,
            log_verbose=False,
            precomputed_universe=precomputed_universe,
            breakouts_by_day=breakouts_by_day,
            breakout_tickers=breakout_tickers,
            spy_dates_d=spy_dates_d,
            spy_close_arr=spy_close_arr,
            strategy=strategy,
            has_unindexed_breakouts=has_unindexed_breakouts,
            reference_data_ready=bool(finalized_ref_bars),
            qqq_bars=qqq_bars_sim,
            qqq_dates_d=qqq_dates_d,
            qqq_close_arr=qqq_close_arr,
            qld_bars=qld_bars_sim,
            qld_dates_d=qld_dates_d,
            qld_close_arr=qld_close_arr,
            tqqq_bars=tqqq_bars_sim,
            tqqq_dates_d=tqqq_dates_d,
            tqqq_close_arr=tqqq_close_arr,
        )
        lr = state.get("last_run_report", {})
        sm = state["summary"]
        pct = ((idx + 1) / total_sessions) * 100.0
        elapsed_rep = max(0.01, time.monotonic() - replay_t0)
        rate_rep = (idx + 1) / elapsed_rep
        eta_rep = (total_sessions - (idx + 1)) / rate_rep if rate_rep > 0 else 0.0
        _log(
            "sim",
            f"[{strategy.account_id} {idx + 1}/{total_sessions} {pct:4.0f}% | {elapsed_rep:5.1f}s (~{eta_rep:.0f}s left)] "
            f"{sess_ts.strftime('%Y-%m-%d')} | elig={len(eligible_today)} sigs={lr.get('signals_detected', 0)} "
            f"buy={len(lr.get('new_entries', []))} exit={len(lr.get('new_exits', []))} "
            f"trail={len(lr.get('stop_ratchets', []))} open={len(state['open_positions'])} | "
            f"eq=${sm['total_equity']:,.2f} ({sm['total_return_pct']:+.2f}%)",
        )

    if close_positions_at_end and sessions and state["open_positions"]:
        final_sess_ts = to_naive_market_ts(sessions[-1])
        state = close_all_positions_at_session_close(
            state=state,
            session_date=final_sess_ts,
            raw_market_data=finalized_data,
            fx_provider=fx,
            cfg=cfg,
            bars_pre_finalized=True,
        )

    save_portfolio_state(output_path, state)
    sm = state["summary"]
    _log(
        "sim",
        f"[{strategy.account_id}] Completed {len(sessions)} {resolved_tf} sessions across {len(precomputed_universe)} symbols "
        f"in {time.monotonic() - sim_t0:.1f}s | eq=${sm['total_equity']:,.2f} ({sm['total_return_pct']:+.2f}%) | "
        f"trades={sm['total_trades']} (win={sm['win_rate_pct']:.1f}%) | tax=${sm['paid_tax_usd']:,.2f} -> {output_path}",
    )
    return state


def _check_israel_execution_window(timeframe: str, now_il: datetime | None = None) -> bool:
    now_il = now_il or datetime.now(ISRAEL_TZ)
    if now_il.hour != 23:
        _log("schedule", f"Current Asia/Jerusalem time is {now_il:%Y-%m-%d %H:%M}. Waiting for 23:xx window. Skipping.")
        return False
    if now_il.weekday() >= 5:
        _log("schedule", f"Weekend ({now_il:%A}) in Asia/Jerusalem; US markets are closed. Skipping.")
        return False
    if timeframe == "weekly" and now_il.weekday() != 4:
        _log("schedule", f"Weekly strategy runs Friday 23:30 Israel time (today weekday={now_il.weekday()}). Skipping.")
        return False
    _log("schedule", f"Israel schedule check passed for {timeframe} ({now_il:%Y-%m-%d %H:%M} Asia/Jerusalem).")
    return True


def _env_slug(name: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", str(name).upper()).strip("_")


def resolve_telegram_credentials(timeframe: str = "daily", dry_run: bool = False) -> tuple[str, str]:
    """
    Resolve single shared Telegram `(token, chat_id)` for all bot alerts.
    Prefers `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` (with legacy fallback to
    `TELEGRAM_CHAT_ID_DAILY` / `TELEGRAM_CHAT_ID_WEEKLY` if set).
    """
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tf_var = "TELEGRAM_CHAT_ID_DAILY" if timeframe == "daily" else "TELEGRAM_CHAT_ID_WEEKLY"
    chat_id = (
        os.environ.get("TELEGRAM_CHAT_ID", "").strip()
        or os.environ.get(tf_var, "").strip()
        or os.environ.get("TELEGRAM_CHAT_ID_DAILY", "").strip()
        or os.environ.get("TELEGRAM_CHAT_ID_WEEKLY", "").strip()
    )

    if not dry_run and (not token or not chat_id):
        raise RuntimeError(
            "Missing Telegram configuration: ensure TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set."
        )
    return token, chat_id


def resolve_telegram_credentials_for_account(
    strategy_name: str,
    timeframe: str,
    dry_run: bool = False,
) -> tuple[str, str]:
    """
    Resolve `(token, chat_id)` for a strategy account using the single shared
    `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` configuration.
    """
    return resolve_telegram_credentials(timeframe=timeframe, dry_run=dry_run)


def validate_telegram_credentials(
    strategies: list[BaseStrategy],
    dry_run: bool = False,
) -> dict[str, tuple[str, str]]:
    """Resolve and validate the shared Telegram chat credentials before launching strategies."""
    token, chat_id = resolve_telegram_credentials(dry_run=dry_run)
    return {strat.name: (token, chat_id) for strat in strategies}


def run_single_strategy_session(
    strategy: BaseStrategy,
    requested_timeframe: str | None = None,
    state_file: str | None = None,
    as_of_date: str | None = None,
    sim_start: str | None = None,
    sim_end: str | None = None,
    fresh: bool = False,
    dry_run: bool = False,
    enforce_israel_schedule: bool = False,
    max_tickers: int | None = None,
) -> tuple[int, dict[str, Any] | None]:
    """
    Execute a single strategy inside its own separate account and strictly on its
    own native timeframe.
    Returns `(exit_code, final_state_or_None)`.
    """
    resolved_tf = strategy.enforce_timeframe(requested_timeframe)
    run_t0 = time.monotonic()
    mode_label = "historical-sim" if (sim_start or sim_end) else ("test-date" if as_of_date else "live")
    _log(
        "bot",
        f"[{strategy.account_id}] Starting | strategy={strategy.name} | timeframe={resolved_tf} | "
        f"mode={mode_label} | dry_run={dry_run} | fresh={fresh} | slippage={SLIPPAGE_BPS}bps",
    )

    token, chat_id = resolve_telegram_credentials_for_account(
        strategy.name, resolved_tf, dry_run=dry_run
    )
    try:
        if enforce_israel_schedule and not _check_israel_execution_window(resolved_tf):
            return 0, None

        if getattr(strategy, "is_intraday", False) and callable(getattr(strategy, "run_account_session", None)):
            rc, st = strategy.run_account_session(
                state_file=state_file,
                as_of_date=as_of_date,
                sim_start=sim_start,
                sim_end=sim_end,
                fresh=fresh,
                dry_run=dry_run,
                token=token,
                chat_id=chat_id,
                slippage_bps=SLIPPAGE_BPS,
                calc_commission_fn=calc_commission,
                create_empty_state_fn=create_empty_portfolio_state,
                load_state_fn=load_portfolio_state,
                save_state_fn=save_portfolio_state,
                default_state_file_fn=default_state_file_for_strategy,
                compute_summary_fn=compute_portfolio_summary,
                update_benchmark_point_fn=_update_benchmark_point,
                fetch_daily_fn=fetch_single_symbol_daily,
                format_report_fn=format_report_text,
                send_telegram_fn=send_telegram_report,
                log_fn=_log,
            )
            _log("bot", f"[{strategy.account_id}] Finished in {time.monotonic() - run_t0:.1f}s.")
            return rc, st

        if sim_start or sim_end:
            if not (sim_start and sim_end):
                raise ValueError("Both --sim-start and --sim-end are required for historical simulation.")
            out_path = state_file or default_state_file_for_strategy(
                strategy, mode="sim", sim_start=sim_start, sim_end=sim_end
            )
            state = run_historical_simulation(
                timeframe=resolved_tf,
                sim_start=sim_start,
                sim_end=sim_end,
                output_path=out_path,
                max_tickers=max_tickers,
                strategy=strategy,
            )
            _log("test", f"[{strategy.account_id}] Saved historical simulation JSON -> {out_path}")
            report_kind = "weekly" if resolved_tf == "weekly" else "daily"
            if not dry_run:
                send_telegram_report(token, chat_id, state, report_kind=report_kind)
            else:
                _log("bot", f"[{strategy.account_id}] Dry-run enabled: skipping Telegram send.")
                print(format_report_text(state, report_kind=report_kind), flush=True)
            _log("bot", f"[{strategy.account_id}] Finished in {time.monotonic() - run_t0:.1f}s.")
            return 0, state

        cfg = strategy.prepare_config(resolved_tf, max_tickers=max_tickers)
        is_backtest = as_of_date is not None
        as_of_day = to_naive_market_ts(as_of_date) if is_backtest else current_market_day()

        _log("bot", f"[{strategy.account_id}] Step 1/6: Checking SPY market session ({as_of_day.strftime('%Y-%m-%d')})...")
        spy_raw = fetch_single_symbol_daily(
            "SPY", as_of_day, lookback_days=3000, auto_adjust=cfg.use_adjusted_data
        )
        spy_bars = finalize_bars(spy_raw, cfg, is_backtest=is_backtest)
        spy_bars["Date"] = to_naive_market_series(spy_bars["Date"])
        latest_spy_date = to_naive_market_ts(spy_bars["Date"].iloc[-1])
        _log("market", f"[{strategy.account_id}] Latest completed SPY {cfg.tf_code} bar: {latest_spy_date.strftime('%Y-%m-%d')}")
        if not is_backtest and not cfg.is_weekly and latest_spy_date != as_of_day:
            _log("schedule", f"[{strategy.account_id}] US market closed on {as_of_day.date()} (latest SPY {latest_spy_date.date()}). Skipping.")
            return 0, None
        if not is_backtest and cfg.is_weekly and (as_of_day - latest_spy_date).days > 4:
            _log("schedule", f"[{strategy.account_id}] No completed weekly SPY bar near {as_of_day.date()}. Skipping.")
            return 0, None

        if is_backtest:
            state_path = state_file or default_state_file_for_strategy(
                strategy, mode="backtest", as_of_date=as_of_date
            )
            use_fresh = fresh or (state_file is None)
            state = (
                create_empty_portfolio_state(
                    resolved_tf,
                    mode="backtest",
                    max_positions=strategy.max_positions(cfg),
                    strategy_name=strategy.name,
                    account_id=strategy.account_id,
                )
                if use_fresh
                else load_portfolio_state(
                    state_path, resolved_tf, strategy_name=strategy.name, account_id=strategy.account_id
                )
            )
            state["metadata"]["mode"] = "backtest"
            _log(
                "test",
                f"[{strategy.account_id}] Test-date mode for {as_of_date} "
                f"(session={latest_spy_date.strftime('%Y-%m-%d')}, Finviz disabled, fresh={use_fresh}) -> {state_path}",
            )
        else:
            state_path = state_file or default_state_file_for_strategy(strategy, mode="live")
            state = (
                create_empty_portfolio_state(
                    resolved_tf,
                    mode="live",
                    max_positions=strategy.max_positions(cfg),
                    strategy_name=strategy.name,
                    account_id=strategy.account_id,
                )
                if fresh
                else load_portfolio_state(
                    state_path, resolved_tf, strategy_name=strategy.name, account_id=strategy.account_id
                )
            )
            _log(
                "state",
                f"[{strategy.account_id}] {'Initialized fresh' if fresh or not os.path.exists(state_path) else 'Loaded'} "
                f"{state_path} | last_processed={state['metadata'].get('last_processed_date')} | "
                f"open={len(state['open_positions'])} | cash=${state['cash']:,.2f}",
            )

        held_tickers = sorted({
            tk
            for p in state["open_positions"]
            for tk in (p["ticker"], p.get("underlying_ticker"))
            if tk
        })
        _log("bot", f"[{strategy.account_id}] Step 2/6: Resolving tradable universe (held={len(held_tickers)})...")
        custom_u = strategy.custom_universe(cfg)
        sess_u = strategy.session_universe(as_of_day if is_backtest else None, cfg) if custom_u is None else None
        if custom_u is not None:
            universe, sector_map = custom_u
            _log("bot", f"[{strategy.account_id}] Using strategy-curated universe ({len(universe)} symbols).")
        elif sess_u is not None:
            universe, sector_map = sess_u
            if cfg.max_tickers:
                universe = universe[: cfg.max_tickers]
            _log("bot", f"[{strategy.account_id}] Using strategy dynamic stock universe ({len(universe)} stocks).")
        elif is_backtest and getattr(strategy, "universe_scope", "all") == "sp500":
            universe, sector_map = get_historical_sp500_universe(as_of_day)
            if cfg.max_tickers:
                universe = universe[: cfg.max_tickers]
        else:
            universe, sector_map = get_universe(cfg, as_of_day=as_of_day if is_backtest else None)
        all_symbols = sorted(set(universe) | set(held_tickers))
        strategy.prepare_universe_metadata(all_symbols, as_of_day, cfg=cfg, sector_map=sector_map)
        _log("bot", f"[{strategy.account_id}] Symbol list: {len(universe)} universe + {len(held_tickers)} held -> {len(all_symbols)} unique.")

        _log("bot", f"[{strategy.account_id}] Step 3/6: Downloading OHLCV for {len(all_symbols)} symbol(s) + reference ETFs & FX...")
        raw_data = fetch_daily_raw_batch(all_symbols, as_of_day, cfg, label="tradable universe", use_cache=is_backtest)
        if is_backtest:
            fx_start = (as_of_day - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
            fx_end = as_of_day.strftime("%Y-%m-%d")
            fx = FxRateProvider(preload_history=False)
            fx.load_rates(start_date=fx_start, end_date=fx_end)
        else:
            fx = FxRateProvider(preload_history=True)

        spy_ser = pd.Series(spy_bars["Close"].to_numpy(dtype=float), index=pd.DatetimeIndex(spy_bars["Date"]))
        extra_refs = list(strategy.extra_reference_tickers(cfg))
        sweep_ref_live = strategy.cash_sweep_ticker(cfg)
        if sweep_ref_live and str(sweep_ref_live).upper().strip() not in extra_refs:
            extra_refs.append(str(sweep_ref_live).upper().strip())
        ref_tickers = sorted(set(SECTOR_TO_ETF.values()) | set(extra_refs) | set(_BENCHMARK_TICKERS))
        etf_raw_cache = fetch_daily_raw_batch(
            ref_tickers, as_of_day, cfg, label="sector/reference ETFs", use_cache=is_backtest
        )
        for b_tk in _BENCHMARK_TICKERS:
            if etf_raw_cache.get(b_tk) is None or etf_raw_cache[b_tk].empty:
                b_fb = fetch_single_symbol_daily(
                    b_tk, as_of_day, lookback_days=cfg.history_calendar_days, auto_adjust=cfg.use_adjusted_data
                )
                if b_fb is not None and not b_fb.empty:
                    etf_raw_cache[b_tk] = b_fb
        if extra_refs:
            ref_bars_live: dict[str, pd.DataFrame] = {}
            for rtk in extra_refs:
                rdf = etf_raw_cache.get(rtk)
                if (rdf is None or rdf.empty) and rtk == "SPY" and spy_bars is not None and not spy_bars.empty:
                    rdf = spy_bars
                if rdf is not None and not rdf.empty:
                    rb = prepare_ohlcv_df(finalize_bars(rdf, cfg, is_backtest=is_backtest), latest_spy_date)
                    if not rb.empty:
                        ref_bars_live[rtk] = rb
            strategy.set_reference_data(ref_bars_live, cfg=cfg)

        live_bench_bars: dict[str, pd.DataFrame | None] = {}
        for b_tk in _BENCHMARK_TICKERS:
            raw_b = etf_raw_cache.get(b_tk)
            if raw_b is not None and not raw_b.empty:
                b_bars = finalize_bars(raw_b, cfg, is_backtest=is_backtest)
                b_bars["Date"] = to_naive_market_series(b_bars["Date"])
                live_bench_bars[b_tk] = b_bars
            else:
                live_bench_bars[b_tk] = None

        sec_rs = _compute_sector_rs_map(
            latest_spy_date, cfg, spy_ser, raw_etf_cache=etf_raw_cache, use_cache=is_backtest, strategy=strategy
        )

        _log("bot", f"[{strategy.account_id}] Step 4/6: Stepping portfolio & scanning for {latest_spy_date.strftime('%Y-%m-%d')}...")
        state = step_portfolio_session(
            state=state,
            session_date=latest_spy_date,
            raw_market_data=raw_data,
            sector_map=sector_map,
            spy_bars=spy_bars,
            sector_rs_map=sec_rs,
            fx_provider=fx,
            cfg=cfg,
            is_backtest=is_backtest,
            log_verbose=True,
            strategy=strategy,
            reference_data_ready=bool(extra_refs),
            qqq_bars=live_bench_bars["QQQ"],
            qld_bars=live_bench_bars["QLD"],
            tqqq_bars=live_bench_bars["TQQQ"],
        )

        _log("bot", f"[{strategy.account_id}] Step 5/6: Persisting account state...")
        if is_backtest or not dry_run:
            save_portfolio_state(state_path, state)
            _log("state", f"[{strategy.account_id}] Saved portfolio state -> {state_path}")
        else:
            _log("bot", f"[{strategy.account_id}] Dry-run enabled: did not overwrite live state JSON.")

        _log("bot", f"[{strategy.account_id}] Step 6/6: Dispatching report...")
        report_kind = "weekly" if resolved_tf == "weekly" else "daily"
        if not dry_run:
            send_telegram_report(token, chat_id, state, report_kind=report_kind)
            if resolved_tf == "daily" and latest_spy_date.weekday() == 4:
                _log("bot", f"[{strategy.account_id}] Friday session: sending Weekly Summary as well.")
                send_telegram_report(token, chat_id, state, report_kind="weekly")
        else:
            _log("bot", f"[{strategy.account_id}] Dry-run enabled: skipping Telegram send.")
            print(format_report_text(state, report_kind=report_kind), flush=True)

        _log("bot", f"[{strategy.account_id}] Finished in {time.monotonic() - run_t0:.1f}s.")
        return 0, state
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        err_msg = f"[{strategy.account_id}] {type(exc).__name__}: {exc}"
        _log("FATAL", err_msg)
        if not dry_run:
            send_failure_alert(token, chat_id, f"{strategy.name} ({resolved_tf})", err_msg)
        return 1, None


def run_all_strategies(
    strategies: list[BaseStrategy] | None = None,
    timeframe_filter: str | None = None,
    as_of_date: str | None = None,
    sim_start: str | None = None,
    sim_end: str | None = None,
    fresh: bool = False,
    dry_run: bool = False,
    enforce_israel_schedule: bool = False,
    max_tickers: int | None = None,
    max_workers: int = 4,
    output_dir: str | None = None,
) -> tuple[int, dict[str, dict[str, Any] | None]]:
    """
    Execute all provided (or registered) strategies simultaneously, each in its own
    separate account directory and strictly on its own configured timeframe.
    """
    selected = list(strategies) if strategies is not None else get_all_strategies(timeframe_filter=timeframe_filter)
    if not selected:
        _log(
            "bot",
            "No strategies are currently registered in bot/strategies/. "
            "Register one or more BaseStrategy subclasses to execute.",
        )
        return 0, {}

    for strat in selected:
        strat.enforce_timeframe()

    validate_telegram_credentials(selected, dry_run=dry_run)

    mode = "sim" if (sim_start or sim_end) else ("backtest" if as_of_date else "live")
    _log(
        "bot",
        f"Launching {len(selected)} strategy account(s) simultaneously: "
        + ", ".join(f"{s.account_id}({s.enforce_timeframe()})" for s in selected),
    )

    def _run_one(strat: BaseStrategy) -> tuple[str, int, dict[str, Any] | None]:
        explicit_file = None
        if output_dir:
            rel_name = os.path.basename(
                default_state_file_for_strategy(
                    strat, mode=mode, as_of_date=as_of_date, sim_start=sim_start, sim_end=sim_end
                )
            )
            explicit_file = os.path.join(output_dir, strat.account_id, rel_name)
        rc, st = run_single_strategy_session(
            strategy=strat,
            requested_timeframe=None,  # Strictly enforce strategy's own native timeframe
            state_file=explicit_file,
            as_of_date=as_of_date,
            sim_start=sim_start,
            sim_end=sim_end,
            fresh=fresh,
            dry_run=dry_run,
            enforce_israel_schedule=enforce_israel_schedule,
            max_tickers=max_tickers,
        )
        return strat.name, rc, st

    all_t0 = time.monotonic()
    results: dict[str, dict[str, Any] | None] = {}
    rc_by_name: dict[str, int] = {}
    overall_rc = 0
    workers = max(1, min(int(max_workers), len(selected)))
    if workers == 1:
        for strat in selected:
            name, rc, st = _run_one(strat)
            results[name] = st
            rc_by_name[name] = rc
            if rc != 0:
                overall_rc = 1
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_one, strat) for strat in selected]
            for fut in as_completed(futs):
                name, rc, st = fut.result()
                results[name] = st
                rc_by_name[name] = rc
                if rc != 0:
                    overall_rc = 1

    total_elapsed = time.monotonic() - all_t0
    _log("bot", f"=== Multi-strategy run complete in {total_elapsed:.1f}s (exit_code={overall_rc}) ===")
    for strat in selected:
        st = results.get(strat.name)
        rc = rc_by_name.get(strat.name, 1)
        if st and isinstance(st.get("summary"), dict):
            sm = st["summary"]
            _log(
                "bot",
                f"  • {strat.account_id}: rc={rc} | eq=${sm['total_equity']:,.2f} "
                f"({sm['total_return_pct']:+.2f}%) | open={len(st.get('open_positions', []))} "
                f"| closed={sm.get('closed_trades_count', sm['total_trades'])} | win={sm['win_rate_pct']:.1f}%",
            )
        else:
            _log("bot", f"  • {strat.account_id}: rc={rc} | skipped or failed")

    return overall_rc, results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Multi-Strategy Per-Timeframe Separate-Account Paper-Trading Bot"
    )
    parser.add_argument(
        "--strategy",
        default=os.environ.get("BOT_STRATEGY", "").strip() or None,
        help=(
            "Single strategy name (or comma-separated list) from bot/strategies registry. "
            f"Omit or use --all to run all registered strategies simultaneously (available: {', '.join(list_strategies()) or 'none'})."
        ),
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all registered strategies simultaneously in separate accounts on their own timeframes.",
    )
    parser.add_argument(
        "--timeframe",
        choices=["daily", "weekly"],
        default=None,
        help=(
            "Optional timeframe validation/filter. Strategies strictly run only on their own configured "
            "timeframe and will error if mismatched with --strategy."
        ),
    )
    parser.add_argument("--state-file", default=None)
    parser.add_argument("--as-of-date", default=os.environ.get("AS_OF_DATE", "").strip() or None)
    parser.add_argument("--sim-start", default=os.environ.get("SIM_START", "").strip() or None)
    parser.add_argument("--sim-end", default=os.environ.get("SIM_END", "").strip() or None)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start from a fresh $100,000 portfolio instead of loading existing state.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip Telegram delivery and avoid modifying live portfolio_state.json.",
    )
    parser.add_argument("--max-workers", type=int, default=4, help="Parallel accounts to run when using --all.")
    parser.add_argument("--enforce-israel-schedule", action="store_true")
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Write indented legacy JSON instead of compact v2.0 columnar output.",
    )
    args = parser.parse_args()

    if args.pretty:
        os.environ["BOT_PRETTY_JSON"] = "1"

    _configure_unbuffered_output()

    try:
        raw_strat = (args.strategy or "").strip()
        if args.all or not raw_strat:
            if args.state_file:
                raise ValueError("--state-file can only be used with a single --strategy, not --all.")
            rc, _ = run_all_strategies(
                timeframe_filter=args.timeframe,
                as_of_date=args.as_of_date,
                sim_start=args.sim_start,
                sim_end=args.sim_end,
                fresh=args.fresh,
                dry_run=args.dry_run,
                enforce_israel_schedule=args.enforce_israel_schedule,
                max_workers=args.max_workers,
            )
            return rc

        names = [s.strip() for s in raw_strat.split(",") if s.strip()]
        if len(names) == 1:
            strat = get_strategy(names[0])
            rc, _ = run_single_strategy_session(
                strategy=strat,
                requested_timeframe=args.timeframe,
                state_file=args.state_file,
                as_of_date=args.as_of_date,
                sim_start=args.sim_start,
                sim_end=args.sim_end,
                fresh=args.fresh,
                dry_run=args.dry_run,
                enforce_israel_schedule=args.enforce_israel_schedule,
            )
            return rc

        if args.state_file:
            raise ValueError("--state-file cannot be specified when running multiple comma-separated strategies.")
        strats = [get_strategy(n) for n in names]
        if args.timeframe:
            for st in strats:
                st.enforce_timeframe(args.timeframe)
        rc, _ = run_all_strategies(
            strategies=strats,
            as_of_date=args.as_of_date,
            sim_start=args.sim_start,
            sim_end=args.sim_end,
            fresh=args.fresh,
            dry_run=args.dry_run,
            enforce_israel_schedule=args.enforce_israel_schedule,
            max_workers=args.max_workers,
        )
        return rc
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        err_msg = f"{type(exc).__name__}: {exc}"
        _log("FATAL", err_msg)
        return 1


if __name__ == "__main__":
    sys.exit(main())
