"""
QQQ 15-Minute Opening Range Breakout (ORB) Day-Trading Strategy
===============================================================
Intraday strategy (`qqq_orb_15m`):
  1. Every US regular session (`09:30–16:00 ET`), measure `QQQ`'s first
     15 minutes (`[09:30, 09:45)` ET) High and Low, including full wicks.
  2. Wait for the first subsequent intraday bar (`5m` default) whose **Close**
     is strictly above the opening-range high or strictly below the opening-
     range low (wick-only pierces do NOT trigger).
  3. Buy the matching leveraged Nasdaq-100 ETF on that breakout close:
       - Break **above** OR high -> buy `TQQQ` (3x long Nasdaq-100)
       - Break **below** OR low  -> buy `SQQQ` (3x inverse Nasdaq-100)
  4. Hold until the end of the regular trading day (last RTH bar close), then
     exit flat overnight. Maximum 1 trade per trading day.

Data note:
  Yahoo Finance (`yfinance`) serves only ~60 calendar days of `5m`/`15m`
  intraday bars (~7 days for `1m`). Multi-year backtests require user-supplied
  intraday CSV files via `ORB_DATA_DIR=<dir>` (`<TICKER>.csv`). In live
  nightly mode (`.github/workflows/run_strategies.yml`, 23:30 Asia/Jerusalem /
  after US close), each completed session is processed idempotently and
  accumulated in `data/accounts/qqq_orb_15m/portfolio_state.json`.
"""

from __future__ import annotations

import logging
import math
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime, time as dt_time
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pandas as pd

from israeli_tax import FxRateProvider, IsraeliTaxLedger
from strategies.base import BaseStrategy, BaseStrategyConfig

NY_TZ = ZoneInfo("America/New_York")
RTH_OPEN = dt_time(9, 30)
RTH_CLOSE = dt_time(16, 0)
HALF_DAY_CLOSE_HINT = dt_time(12, 55)

_INTERVAL_MINUTES: dict[str, int] = {
    "1m": 1,
    "2m": 2,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "60m": 60,
    "1h": 60,
}

_YF_MAX_DAYS_BY_INTERVAL: dict[str, int] = {
    "1m": 7,
    "2m": 59,
    "5m": 59,
    "15m": 59,
    "30m": 59,
    "60m": 729,
    "1h": 729,
}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return int(default)
    return int(raw)


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name, "").strip()
    return raw if raw else default


@dataclass
class QqqOrb15mConfig(BaseStrategyConfig):
    """Configuration for the QQQ 15m Opening Range Breakout intraday strategy."""

    timeframe: str = "daily"
    signal_ticker: str = "QQQ"
    long_ticker: str = "TQQQ"
    short_ticker: str = "SQQQ"
    interval: str = "5m"
    opening_range_minutes: int = 15
    position_pct: float = 1.0
    use_adjusted_data: bool = False
    allow_cash_sweep: bool = False
    data_dir: str | None = None


def _minutes_to_time(start: dt_time, add_minutes: int) -> dt_time:
    total = start.hour * 60 + start.minute + int(add_minutes)
    return dt_time(total // 60, total % 60)


def _interval_to_minutes(interval: str) -> int:
    key = str(interval or "5m").strip().lower()
    if key not in _INTERVAL_MINUTES:
        raise ValueError(
            f"Unsupported intraday interval '{interval}'. Supported: {sorted(_INTERVAL_MINUTES.keys())}."
        )
    return _INTERVAL_MINUTES[key]


def normalize_intraday_df(df: pd.DataFrame | None, tz: str = "America/New_York") -> pd.DataFrame:
    """
    Normalize an intraday OHLCV DataFrame to a sorted, deduplicated
    tz-aware `America/New_York` DatetimeIndex with canonical OHLCV columns.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[0] for c in out.columns]

    # Accept Datetime/Date/Timestamp column if index isn't already datetime-like
    if not isinstance(out.index, pd.DatetimeIndex):
        dt_col = next(
            (c for c in out.columns if str(c).strip().lower() in {"datetime", "date", "timestamp", "time"}),
            None,
        )
        if dt_col is not None:
            out.index = pd.to_datetime(out[dt_col], errors="coerce")
        else:
            out.index = pd.to_datetime(out.index, errors="coerce")

    out = out[out.index.notna()]
    if out.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    if out.index.tz is None:
        out.index = out.index.tz_localize(tz, nonexistent="shift_forward", ambiguous="NaT")
        out = out[out.index.notna()]
    else:
        out.index = out.index.tz_convert(tz)

    col_map: dict[str, str] = {}
    for c in out.columns:
        low = str(c).strip().lower()
        if low in {"open", "high", "low", "close", "volume"}:
            col_map[c] = low.capitalize()
    out = out.rename(columns=col_map)

    for col in ("Open", "High", "Low", "Close"):
        if col not in out.columns:
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "Volume" not in out.columns:
        out["Volume"] = 0.0
    else:
        out["Volume"] = pd.to_numeric(out["Volume"], errors="coerce").fillna(0.0)

    out = out[["Open", "High", "Low", "Close", "Volume"]]
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out = out[(out["Open"] > 0) & (out["High"] > 0) & (out["Low"] > 0) & (out["Close"] > 0)]
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out


def filter_rth_bars(df: pd.DataFrame | None, tz: str = "America/New_York") -> pd.DataFrame:
    """Keep strictly US Regular Trading Hours bars (`09:30 <= bar_time < 16:00` ET)."""
    norm = normalize_intraday_df(df, tz=tz)
    if norm.empty:
        return norm
    times = norm.index.time
    mask = [(t >= RTH_OPEN) and (t < RTH_CLOSE) for t in times]
    return norm.loc[mask].copy()


def group_bars_by_session_date(rth_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Partition an RTH intraday DataFrame into `{ 'YYYY-MM-DD': day_df }`."""
    if rth_df is None or rth_df.empty:
        return {}
    out: dict[str, pd.DataFrame] = {}
    dates = rth_df.index.strftime("%Y-%m-%d")
    for date_str, grp in rth_df.groupby(dates, sort=True):
        out[str(date_str)] = grp.sort_index()
    return out


def compute_day_orb_signal(
    qqq_day_df: pd.DataFrame,
    *,
    or_minutes: int = 15,
    interval_minutes: int = 5,
    long_ticker: str = "TQQQ",
    short_ticker: str = "SQQQ",
) -> dict[str, Any] | None:
    """
    Evaluate a single RTH session of `QQQ` intraday bars for the Opening Range Breakout:
      - Opening range = `[09:30, 09:30 + or_minutes)` ET full-wick High and Low.
      - Trigger = first bar at or after `09:30 + or_minutes` (and strictly before the
        final bar of the day, so we can enter and hold until EOD) whose **Close** is
        strictly above `or_high` (`LONG` -> `long_ticker`) or strictly below `or_low`
        (`SHORT` -> `short_ticker`).
      - Returns `None` if the opening range is incomplete or no close breaks out.
    """
    if qqq_day_df is None or qqq_day_df.empty:
        return None
    if or_minutes <= 0 or interval_minutes <= 0:
        raise ValueError("or_minutes and interval_minutes must be positive integers.")
    if or_minutes % interval_minutes != 0:
        raise ValueError(
            f"opening_range_minutes ({or_minutes}) must be divisible by interval_minutes ({interval_minutes})."
        )

    day = qqq_day_df.sort_index()
    expected_or_bars = or_minutes // interval_minutes
    or_end_time = _minutes_to_time(RTH_OPEN, or_minutes)
    or_start_limit = _minutes_to_time(RTH_OPEN, interval_minutes)

    or_mask = [(t >= RTH_OPEN) and (t < or_end_time) for t in day.index.time]
    or_bars = day.loc[or_mask]
    if len(or_bars) < expected_or_bars:
        return None
    # Require the opening bar near 09:30 ET so late-opening / truncated days are skipped
    first_or_time = or_bars.index[0].time()
    if first_or_time >= or_start_limit:
        return None

    or_high = float(or_bars["High"].max())
    or_low = float(or_bars["Low"].min())
    if not (math.isfinite(or_high) and math.isfinite(or_low)) or or_high <= 0 or or_low <= 0 or or_high < or_low:
        return None

    # Need at least 2 bars after OR? No: 1 breakout bar + 1 final EOD exit bar.
    # Scan post-OR bars strictly before the final bar of the day.
    last_ts = day.index[-1]
    post_mask = [(t >= or_end_time) and (ts < last_ts) for ts, t in zip(day.index, day.index.time)]
    post_bars = day.loc[post_mask]
    if post_bars.empty:
        return None

    for ts, row in post_bars.iterrows():
        close_px = float(row["Close"])
        if not math.isfinite(close_px) or close_px <= 0:
            continue
        if close_px > or_high:
            return {
                "date": ts.strftime("%Y-%m-%d"),
                "direction": "LONG",
                "trade_ticker": long_ticker,
                "or_high": round(or_high, 4),
                "or_low": round(or_low, 4),
                "or_bars_count": int(len(or_bars)),
                "or_range_pct": round(((or_high - or_low) / or_low) * 100.0, 4),
                "breakout_ts": ts,
                "breakout_time": ts.strftime("%H:%M"),
                "breakout_close": round(close_px, 4),
                "exit_ts": last_ts,
                "exit_time": last_ts.strftime("%H:%M"),
            }
        if close_px < or_low:
            return {
                "date": ts.strftime("%Y-%m-%d"),
                "direction": "SHORT",
                "trade_ticker": short_ticker,
                "or_high": round(or_high, 4),
                "or_low": round(or_low, 4),
                "or_bars_count": int(len(or_bars)),
                "or_range_pct": round(((or_high - or_low) / or_low) * 100.0, 4),
                "breakout_ts": ts,
                "breakout_time": ts.strftime("%H:%M"),
                "breakout_close": round(close_px, 4),
                "exit_ts": last_ts,
                "exit_time": last_ts.strftime("%H:%M"),
            }

    return None


def _is_sqlite_lock_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "database is locked" in msg or "database is busy" in msg


def fetch_intraday_bars(
    ticker: str,
    *,
    interval: str = "5m",
    start: str | None = None,
    end: str | None = None,
    data_dir: str | None = None,
    log_fn: Callable[[str, str], None] | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    Fetch RTH intraday OHLCV bars for `ticker`.
    Checks optional local `data_dir` (`<TICKER>.csv` / `<TICKER>.parquet`) first,
    then falls back to Yahoo Finance (`yfinance`) honoring Yahoo's intraday
    lookback limit (~60d for `5m`/`15m`, ~7d for `1m`).
    Returns `(rth_df, source_description)`.
    """
    sym = str(ticker).upper().strip()
    iv = str(interval or "5m").strip().lower()
    max_days = _YF_MAX_DAYS_BY_INTERVAL.get(iv, 59)

    if data_dir:
        csv_path = os.path.join(data_dir, f"{sym}.csv")
        pq_path = os.path.join(data_dir, f"{sym}.parquet")
        if os.path.exists(csv_path):
            raw = pd.read_csv(csv_path)
            rth = filter_rth_bars(raw)
            return rth, f"local_csv:{csv_path}"
        if os.path.exists(pq_path):
            raw = pd.read_parquet(pq_path)
            rth = filter_rth_bars(raw)
            return rth, f"local_parquet:{pq_path}"

    import yfinance as yf

    today_ny = pd.Timestamp.now(tz=NY_TZ).normalize().tz_localize(None)
    earliest_allowed = today_ny - pd.Timedelta(days=max_days)

    use_period = True
    yf_start: str | None = None
    yf_end: str | None = None
    if start and end:
        s_ts = pd.Timestamp(start)
        e_ts = pd.Timestamp(end)
        if s_ts >= earliest_allowed and e_ts >= s_ts:
            use_period = False
            yf_start = s_ts.strftime("%Y-%m-%d")
            # yfinance end date is exclusive
            yf_end = (e_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        elif log_fn is not None and s_ts < earliest_allowed:
            log_fn(
                "orb",
                f"Yahoo Finance serves only ~{max_days}d of {iv} intraday bars for {sym}; "
                f"requested start {start} exceeds limit, downloading latest {max_days}d window instead.",
            )

    period_str = "7d" if max_days <= 7 else ("60d" if max_days <= 59 else f"{max_days}d")
    yf_logger = logging.getLogger("yfinance")
    prev_level = yf_logger.level
    last_exc: Exception | None = None
    raw_df = pd.DataFrame()
    for attempt in range(5):
        try:
            yf_logger.setLevel(logging.CRITICAL)
            try:
                t = yf.Ticker(sym)
                if use_period:
                    raw_df = t.history(
                        interval=iv,
                        period=period_str,
                        auto_adjust=False,
                        prepost=False,
                        actions=False,
                    )
                else:
                    raw_df = t.history(
                        interval=iv,
                        start=yf_start,
                        end=yf_end,
                        auto_adjust=False,
                        prepost=False,
                        actions=False,
                    )
            finally:
                yf_logger.setLevel(prev_level)
            if raw_df is not None and not raw_df.empty:
                break
            if attempt < 4:
                time.sleep(0.6 * (2 ** attempt) + random.uniform(0.05, 0.25))
        except Exception as exc:
            yf_logger.setLevel(prev_level)
            last_exc = exc
            if (_is_sqlite_lock_error(exc) or "rate" in str(exc).lower() or "timeout" in str(exc).lower()) and attempt < 4:
                time.sleep(0.4 * (2 ** attempt) + random.uniform(0.05, 0.35))
                continue
            raise

    if raw_df is None or raw_df.empty:
        if last_exc is not None:
            raise RuntimeError(f"Failed to download {iv} intraday bars for {sym}: {last_exc}") from last_exc
        raise RuntimeError(f"Yahoo Finance returned 0 {iv} intraday bars for {sym}.")

    rth = filter_rth_bars(raw_df)
    src = f"yfinance:{iv}:{period_str if use_period else f'{yf_start}..{yf_end}'}"
    return rth, src


def _max_affordable_shares(
    cash: float,
    fill_price: float,
    calc_commission_fn: Callable[..., float],
) -> tuple[int, float]:
    """Return `(shares, entry_commission)` for the max whole-share purchase within `cash`."""
    if cash <= 0 or fill_price <= 0:
        return 0, 0.0
    shares = int(math.floor(cash / fill_price))
    while shares > 0:
        comm = float(calc_commission_fn(shares, notional=shares * fill_price))
        if shares * fill_price + comm <= cash + 1e-9:
            return shares, comm
        shares -= 1
    return 0, 0.0


def _lookup_entry_and_exit_bars(
    etf_day: pd.DataFrame,
    breakout_ts: pd.Timestamp,
) -> tuple[pd.Timestamp, float, pd.Timestamp, float, int] | None:
    """
    Find the execution bar for `TQQQ`/`SQQQ` at `breakout_ts` (or strictly next bar
    before EOD if the exact timestamp is absent) and the session's final RTH bar.
    Returns `(entry_ts, entry_close, exit_ts, exit_close, duration_bars)` or `None`.
    """
    if etf_day is None or etf_day.empty or len(etf_day) < 2:
        return None
    day = etf_day.sort_index()
    last_pos = len(day) - 1
    exit_ts = day.index[last_pos]
    exit_close = float(day["Close"].iloc[last_pos])
    if not math.isfinite(exit_close) or exit_close <= 0:
        return None

    # Prefer exact timestamp match; otherwise first bar strictly after breakout_ts and before EOD
    entry_pos: int | None = None
    if breakout_ts in day.index:
        pos = int(day.index.get_loc(breakout_ts))
        if pos < last_pos:
            entry_pos = pos
    else:
        for i, ts in enumerate(day.index):
            if ts > breakout_ts and i < last_pos:
                entry_pos = i
                break

    if entry_pos is None or entry_pos >= last_pos:
        return None
    entry_ts = day.index[entry_pos]
    entry_close = float(day["Close"].iloc[entry_pos])
    if not math.isfinite(entry_close) or entry_close <= 0:
        return None

    return entry_ts, entry_close, exit_ts, exit_close, int(last_pos - entry_pos)


def _session_is_complete(session_str: str, last_bar_ts: pd.Timestamp, now_ny: datetime | None = None) -> bool:
    """Return True if the US regular session for `session_str` has finished."""
    now = now_ny if now_ny is not None else datetime.now(tz=NY_TZ)
    today_str = now.strftime("%Y-%m-%d")
    if session_str < today_str:
        return True
    if session_str > today_str:
        return False
    # Same calendar date: complete after 16:00 ET, or if it's a 13:00 half-day close already past 13:05 ET
    if now.time() >= RTH_CLOSE:
        return True
    if last_bar_ts.time() >= HALF_DAY_CLOSE_HINT and now.time() >= dt_time(13, 5):
        return True
    return False


def simulate_orb_sessions(
    *,
    state: dict[str, Any],
    qqq_rth: pd.DataFrame,
    long_rth: pd.DataFrame,
    short_rth: pd.DataFrame,
    fx_provider: FxRateProvider,
    cfg: QqqOrb15mConfig,
    slippage_bps: float,
    calc_commission_fn: Callable[..., float],
    compute_summary_fn: Callable[..., dict[str, Any]],
    update_benchmark_point_fn: Callable[..., tuple[float | None, float | None]] | None = None,
    benchmark_close_series: dict[str, pd.Series] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    skip_already_processed: bool = True,
    completed_only: bool = False,
    now_ny: datetime | None = None,
    history_note: str | None = None,
    data_source: str | None = None,
    format_report_fn: Callable[..., str] | None = None,
    log_fn: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """
    Replay one or more completed intraday sessions for `qqq_orb_15m`.
    Updates `state` in place (cash, closed_trades, tax_ledger, equity_curve,
    summary, metadata, last_run_report) and returns it.
    """
    interval_min = _interval_to_minutes(cfg.interval)
    meta = state.setdefault("metadata", {})
    meta["strategy"] = "qqq_orb_15m"
    meta["account_id"] = "qqq_orb_15m"
    meta["timeframe"] = "daily"
    meta["tf_code"] = "1D"
    meta["execution_mode"] = "intraday_orb"
    meta["intraday_interval"] = cfg.interval
    meta["opening_range_minutes"] = int(cfg.opening_range_minutes)
    meta["signal_ticker"] = cfg.signal_ticker
    meta["long_ticker"] = cfg.long_ticker
    meta["short_ticker"] = cfg.short_ticker
    meta["slippage_bps"] = float(slippage_bps)
    if data_source:
        meta["intraday_data_source"] = data_source
    if history_note:
        meta["intraday_history_note"] = history_note

    initial_capital = float(meta.get("initial_capital", 100_000.0))
    cash = float(state.get("cash", initial_capital))
    closed_trades: list[dict[str, Any]] = list(state.get("closed_trades", []))
    equity_curve: list[dict[str, Any]] = list(state.get("equity_curve", []))
    tax_ledger = IsraeliTaxLedger.from_dict(state.get("tax_ledger")) if state.get("tax_ledger") else IsraeliTaxLedger()
    last_processed = str(meta.get("last_processed_date") or "").strip() or None

    qqq_days = group_bars_by_session_date(qqq_rth)
    long_days = group_bars_by_session_date(long_rth)
    short_days = group_bars_by_session_date(short_rth)

    all_dates = sorted(qqq_days.keys())
    if start_date:
        all_dates = [d for d in all_dates if d >= start_date]
    if end_date:
        all_dates = [d for d in all_dates if d <= end_date]

    peak_equity = max([initial_capital] + [float(p["equity"]) for p in equity_curve])
    slip = float(slippage_bps) / 10_000.0

    last_new_entries: list[dict[str, Any]] = []
    last_new_exits: list[dict[str, Any]] = []
    last_orb_info: dict[str, Any] = {}
    processed_count = 0
    trades_executed = 0

    for session_str in all_dates:
        if skip_already_processed and last_processed and session_str <= last_processed:
            continue
        q_day = qqq_days[session_str]
        if completed_only and not _session_is_complete(session_str, q_day.index[-1], now_ny=now_ny):
            if log_fn is not None:
                log_fn("orb", f"Skipping in-progress US session {session_str} (last bar {q_day.index[-1].strftime('%H:%M')} ET).")
            continue

        session_ts = pd.Timestamp(session_str)
        session_fx = float(fx_provider.get_rate(session_str))
        sig = compute_day_orb_signal(
            q_day,
            or_minutes=cfg.opening_range_minutes,
            interval_minutes=interval_min,
            long_ticker=cfg.long_ticker,
            short_ticker=cfg.short_ticker,
        )

        day_entries: list[dict[str, Any]] = []
        day_exits: list[dict[str, Any]] = []
        day_info: dict[str, Any] = {"session_date": session_str, "triggered": False}

        if sig is not None:
            trade_tk = sig["trade_ticker"]
            etf_days = long_days if sig["direction"] == "LONG" else short_days
            etf_day = etf_days.get(session_str)
            exec_bars = _lookup_entry_and_exit_bars(etf_day, sig["breakout_ts"]) if etf_day is not None else None
            if exec_bars is None:
                if log_fn is not None:
                    log_fn(
                        "orb",
                        f"{session_str}: ORB {sig['direction']} triggered on {cfg.signal_ticker} "
                        f"at {sig['breakout_time']} ET, but {trade_tk} intraday bars were unavailable — skipped.",
                    )
            else:
                entry_ts, entry_raw, exit_ts, exit_raw, dur_bars = exec_bars
                entry_fill = round(entry_raw * (1.0 + slip), 4)
                exit_fill = round(exit_raw * (1.0 - slip), 4)
                alloc_cash = cash * max(0.0, min(1.0, float(cfg.position_pct)))
                shares, entry_comm = _max_affordable_shares(alloc_cash, entry_fill, calc_commission_fn)
                if shares >= 1:
                    entry_cost = shares * entry_fill + entry_comm
                    cash -= entry_cost
                    exit_comm = float(calc_commission_fn(shares, notional=shares * exit_fill))
                    gross_usd = round((exit_fill - entry_fill) * shares, 2)
                    tax_info = tax_ledger.record_closed_trade(
                        exit_date=session_str,
                        entry_price=entry_fill,
                        exit_price=exit_fill,
                        shares=shares,
                        entry_commission=entry_comm,
                        exit_commission=exit_comm,
                        entry_fx=session_fx,
                        exit_fx=session_fx,
                    )
                    cash += (shares * exit_fill - exit_comm) - float(tax_info["tax_delta_usd"])
                    cash = round(cash, 4)

                    initial_risk_usd = max(1.0, entry_fill * shares * 0.10)
                    r_mult = round(float(tax_info["net_usd_gain"]) / initial_risk_usd, 2)
                    exit_reason = f"EOD_CLOSE (ORB {sig['direction']})"
                    trade_rec: dict[str, Any] = {
                        "ticker": trade_tk,
                        "sector": "Broad Market ETF",
                        "shares": shares,
                        "entry_date": session_str,
                        "exit_date": session_str,
                        "entry_time": entry_ts.strftime("%H:%M"),
                        "exit_time": exit_ts.strftime("%H:%M"),
                        "entry_price": entry_fill,
                        "exit_price": exit_fill,
                        "initial_stop": 0.0,
                        "final_stop": 0.0,
                        "entry_commission": entry_comm,
                        "exit_commission": exit_comm,
                        "entry_fx": session_fx,
                        "exit_fx": session_fx,
                        "gross_usd_gain": gross_usd,
                        "net_usd_gain": round(float(tax_info["net_usd_gain"]), 2),
                        "r_multiple": r_mult,
                        "exit_reason": exit_reason,
                        "duration_days": 0,
                        "duration_bars": dur_bars,
                        "direction": sig["direction"],
                        "signal_ticker": cfg.signal_ticker,
                        "or_high": sig["or_high"],
                        "or_low": sig["or_low"],
                        "or_range_pct": sig["or_range_pct"],
                        "signal_breakout_close": sig["breakout_close"],
                        "is_leveraged_etf": True,
                        "underlying_ticker": cfg.signal_ticker,
                        "leverage_factor": 3.0 if sig["direction"] == "LONG" else -3.0,
                        "stop_history": [],
                        **tax_info,
                    }
                    closed_trades.append(trade_rec)
                    day_entries.append({
                        "ticker": trade_tk,
                        "shares": shares,
                        "entry_price": entry_fill,
                        "entry_date": session_str,
                        "entry_time": entry_ts.strftime("%H:%M"),
                        "direction": sig["direction"],
                        "or_high": sig["or_high"],
                        "or_low": sig["or_low"],
                        "stop": 0.0,
                        "entry_commission": entry_comm,
                    })
                    day_exits.append(trade_rec)
                    day_info = {
                        "session_date": session_str,
                        "triggered": True,
                        "direction": sig["direction"],
                        "trade_ticker": trade_tk,
                        "or_high": sig["or_high"],
                        "or_low": sig["or_low"],
                        "breakout_time": sig["breakout_time"],
                        "breakout_close": sig["breakout_close"],
                        "entry_time": entry_ts.strftime("%H:%M"),
                        "exit_time": exit_ts.strftime("%H:%M"),
                        "shares": shares,
                        "net_usd_gain": trade_rec["net_usd_gain"],
                    }
                    trades_executed += 1

        total_equity = round(cash, 2)
        if total_equity > peak_equity:
            peak_equity = total_equity
        dd_pct = round(((peak_equity - total_equity) / peak_equity) * 100.0, 2) if peak_equity > 0 else 0.0

        curve_pt: dict[str, Any] = {
            "date": session_str,
            "equity": total_equity,
            "equity_after_exit_tax": total_equity,
            "cash": round(cash, 2),
            "invested": 0.0,
            "drawdown_pct": dd_pct,
            "cumulative_tax_usd": round(tax_ledger.cumulative_tax_paid_usd, 2),
        }

        if update_benchmark_point_fn is not None and benchmark_close_series:
            has_curve = bool(equity_curve)
            for b_key, b_ser in benchmark_close_series.items():
                if b_ser is None or b_ser.empty:
                    continue
                norm_val, at_val = update_benchmark_point_fn(
                    meta=meta,
                    key=b_key,
                    close_ser=b_ser,
                    session_date=session_ts,
                    session_fx=session_fx,
                    initial_capital=initial_capital,
                    tax_rate=tax_ledger.tax_rate,
                    has_curve=has_curve,
                )
                if norm_val is not None:
                    curve_pt[f"benchmark_{b_key}_norm"] = norm_val
                if at_val is not None:
                    curve_pt[f"benchmark_{b_key}_after_tax"] = at_val

        equity_curve.append(curve_pt)
        last_processed = session_str
        meta["last_processed_date"] = session_str
        last_new_entries = day_entries
        last_new_exits = day_exits
        last_orb_info = day_info
        processed_count += 1

    if processed_count == 0 and equity_curve:
        if log_fn is not None:
            log_fn("orb", f"[{cfg.signal_ticker} ORB] No new completed session after {last_processed}.")
        return state

    state["cash"] = round(cash, 2)
    state["open_positions"] = []
    state["closed_trades"] = closed_trades
    state["tax_ledger"] = tax_ledger.to_dict()
    state["equity_curve"] = equity_curve

    final_date = meta.get("last_processed_date")
    final_fx = float(fx_provider.get_rate(final_date)) if final_date else None
    state["summary"] = compute_summary_fn(
        initial_capital,
        state["cash"],
        [],
        closed_trades,
        equity_curve,
        tax_ledger,
        "daily",
        session_date=final_date,
        session_fx=final_fx,
    )

    state["last_run_report"] = {
        "session_date": final_date,
        "signals_detected": 1 if last_orb_info.get("triggered") else 0,
        "top_candidates": [],
        "new_entries": last_new_entries,
        "new_exits": last_new_exits,
        "stop_ratchets": [],
        "orb_last_session": last_orb_info,
        "sessions_processed_in_run": processed_count,
        "trades_executed_in_run": trades_executed,
    }
    if format_report_fn is not None:
        state["last_run_report"]["telegram_text"] = format_report_fn(state, report_kind="daily")
    return state


def _daily_close_series_from_rth(rth_df: pd.DataFrame | None) -> pd.Series:
    """Collapse an RTH intraday DataFrame to session-end daily closes (naive DatetimeIndex)."""
    if rth_df is None or rth_df.empty:
        return pd.Series(dtype=float)
    grouped = rth_df.groupby(rth_df.index.strftime("%Y-%m-%d"), sort=True)["Close"].last()
    grouped.index = pd.DatetimeIndex(pd.to_datetime(grouped.index))
    return grouped.astype(float)


class QqqOrb15mStrategy(BaseStrategy):
    """
    Day-trading Opening Range Breakout strategy:
      - `QQQ` first 15 minutes (`[09:30, 09:45)` ET) full-wick High/Low range.
      - First `5m` bar close strictly above OR high -> buy `TQQQ`.
      - First `5m` bar close strictly below OR low -> buy `SQQQ` (inverse 3x).
      - Exit at end of the US regular trading day; flat overnight.
    """

    name = "qqq_orb_15m"
    account_id = "qqq_orb_15m"
    timeframe = "daily"
    universe_scope = "custom"
    is_intraday = True

    def __init__(self, config: QqqOrb15mConfig | None = None) -> None:
        super().__init__()
        self._base_config = config or QqqOrb15mConfig(
            signal_ticker=_env_str("ORB_SIGNAL_TICKER", "QQQ").upper(),
            long_ticker=_env_str("ORB_LONG_TICKER", "TQQQ").upper(),
            short_ticker=_env_str("ORB_SHORT_TICKER", "SQQQ").upper(),
            interval=_env_str("ORB_INTERVAL", "5m").lower(),
            opening_range_minutes=_env_int("ORB_OR_MINUTES", 15),
            data_dir=os.environ.get("ORB_DATA_DIR", "").strip() or None,
        )

    def prepare_config(self, timeframe: str | None = None, max_tickers: int | None = None) -> QqqOrb15mConfig:
        tf = self.enforce_timeframe(timeframe)
        return QqqOrb15mConfig(
            timeframe=tf,
            max_tickers=max_tickers,
            signal_ticker=self._base_config.signal_ticker,
            long_ticker=self._base_config.long_ticker,
            short_ticker=self._base_config.short_ticker,
            interval=self._base_config.interval,
            opening_range_minutes=self._base_config.opening_range_minutes,
            position_pct=self._base_config.position_pct,
            use_adjusted_data=False,
            allow_cash_sweep=False,
            data_dir=self._base_config.data_dir,
        )

    def max_positions(self, cfg: BaseStrategyConfig) -> int:
        return 1

    def custom_universe(self, cfg: BaseStrategyConfig) -> tuple[list[str], dict[str, str]]:
        c = cfg if isinstance(cfg, QqqOrb15mConfig) else self._base_config
        syms = [c.signal_ticker, c.long_ticker, c.short_ticker]
        return syms, {s: "Broad Market ETF" for s in syms}

    def evaluate_entry(self, df: pd.DataFrame, as_of_day: pd.Timestamp, cfg: BaseStrategyConfig, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError(
            "qqq_orb_15m is an intraday strategy; run it via portfolio_bot.py "
            "(run_account_session / simulate_orb_sessions), not the daily scanner."
        )

    def run_account_session(
        self,
        *,
        state_file: str | None = None,
        as_of_date: str | None = None,
        sim_start: str | None = None,
        sim_end: str | None = None,
        fresh: bool = False,
        dry_run: bool = False,
        token: str = "",
        chat_id: str = "",
        slippage_bps: float = 5.0,
        calc_commission_fn: Callable[..., float],
        create_empty_state_fn: Callable[..., dict[str, Any]],
        load_state_fn: Callable[..., dict[str, Any]],
        save_state_fn: Callable[..., None],
        default_state_file_fn: Callable[..., str],
        compute_summary_fn: Callable[..., dict[str, Any]],
        update_benchmark_point_fn: Callable[..., tuple[float | None, float | None]] | None = None,
        fetch_daily_fn: Callable[..., pd.DataFrame] | None = None,
        format_report_fn: Callable[..., str] | None = None,
        send_telegram_fn: Callable[..., Any] | None = None,
        log_fn: Callable[[str, str], None],
    ) -> tuple[int, dict[str, Any] | None]:
        """End-to-end execution handler for live, test-date, and simulation modes."""
        cfg = self.prepare_config("daily")
        is_sim = bool(sim_start or sim_end)
        is_backtest = as_of_date is not None

        if is_sim:
            if not (sim_start and sim_end):
                raise ValueError("Both --sim-start and --sim-end are required for historical simulation.")
            mode = "sim"
            out_path = state_file or default_state_file_fn(
                self, mode="sim", sim_start=sim_start, sim_end=sim_end
            )
            state = create_empty_state_fn(
                "daily", mode="sim", max_positions=1, strategy_name=self.name, account_id=self.account_id
            )
            fetch_start, fetch_end = sim_start, sim_end
            skip_already = False
            completed_only = False
        elif is_backtest:
            mode = "backtest"
            out_path = state_file or default_state_file_fn(self, mode="backtest", as_of_date=as_of_date)
            use_fresh = fresh or (state_file is None)
            state = (
                create_empty_state_fn(
                    "daily", mode="backtest", max_positions=1, strategy_name=self.name, account_id=self.account_id
                )
                if use_fresh
                else load_state_fn(out_path, "daily", strategy_name=self.name, account_id=self.account_id)
            )
            state["metadata"]["mode"] = "backtest"
            fetch_start = fetch_end = as_of_date
            skip_already = False
            completed_only = False
        else:
            mode = "live"
            out_path = state_file or default_state_file_fn(self, mode="live")
            state = (
                create_empty_state_fn(
                    "daily", mode="live", max_positions=1, strategy_name=self.name, account_id=self.account_id
                )
                if fresh
                else load_state_fn(out_path, "daily", strategy_name=self.name, account_id=self.account_id)
            )
            fetch_start = fetch_end = None
            skip_already = True
            completed_only = True

        log_fn(
            "orb",
            f"[{self.account_id}] Fetching {cfg.interval} intraday bars for "
            f"{cfg.signal_ticker}/{cfg.long_ticker}/{cfg.short_ticker} (mode={mode})...",
        )
        qqq_rth, q_src = fetch_intraday_bars(
            cfg.signal_ticker,
            interval=cfg.interval,
            start=fetch_start,
            end=fetch_end,
            data_dir=cfg.data_dir,
            log_fn=log_fn,
        )
        long_rth, _ = fetch_intraday_bars(
            cfg.long_ticker,
            interval=cfg.interval,
            start=fetch_start,
            end=fetch_end,
            data_dir=cfg.data_dir,
            log_fn=log_fn,
        )
        short_rth, _ = fetch_intraday_bars(
            cfg.short_ticker,
            interval=cfg.interval,
            start=fetch_start,
            end=fetch_end,
            data_dir=cfg.data_dir,
            log_fn=log_fn,
        )
        if qqq_rth.empty:
            raise RuntimeError(f"No regular-hours intraday bars returned for {cfg.signal_ticker} ({q_src}).")

        avail_start = qqq_rth.index[0].strftime("%Y-%m-%d")
        avail_end = qqq_rth.index[-1].strftime("%Y-%m-%d")
        history_note: str | None = None
        if is_sim and sim_start and avail_start > sim_start:
            history_note = (
                f"Yahoo Finance {cfg.interval} intraday history only starts on {avail_start} "
                f"(requested {sim_start}..{sim_end}). Provide local CSVs via ORB_DATA_DIR for longer backtests."
            )
            log_fn("orb", f"[{self.account_id}] NOTE: {history_note}")

        run_start = fetch_start if (is_sim or is_backtest) else None
        run_end = fetch_end if (is_sim or is_backtest) else None
        if mode == "live" and not state.get("equity_curve") and not state.get("metadata", {}).get("last_processed_date"):
            # Brand-new live account starts from the latest completed US session rather than backfilling 60d
            complete_dates = [
                d_str
                for d_str, d_df in group_bars_by_session_date(qqq_rth).items()
                if _session_is_complete(d_str, d_df.index[-1])
            ]
            if complete_dates:
                run_start = complete_dates[-1]

        prev_processed = int(len(state.get("equity_curve", [])))

        fx_start = (pd.Timestamp(avail_start) - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
        fx = FxRateProvider(preload_history=False)
        fx.load_rates(start_date=fx_start, end_date=avail_end)

        # Build benchmark daily close series (prefer daily fetch for exact parity; fallback to RTH EOD close)
        bench_series: dict[str, pd.Series] = {}
        bench_end_ts = pd.Timestamp(avail_end)
        lookback_days = max(120, int((bench_end_ts - pd.Timestamp(avail_start)).days) + 30)
        if fetch_daily_fn is not None:
            for b_key, b_tk in (("spy", "SPY"), ("qqq", "QQQ"), ("qld", "QLD"), ("tqqq", "TQQQ")):
                try:
                    bdf = fetch_daily_fn(b_tk, bench_end_ts, lookback_days=lookback_days, auto_adjust=False)
                    if bdf is not None and not bdf.empty:
                        s = pd.Series(
                            pd.to_numeric(bdf["Close"], errors="coerce").to_numpy(dtype=float),
                            index=pd.DatetimeIndex(pd.to_datetime(bdf["Date"]).dt.tz_localize(None)),
                        ).dropna().sort_index()
                        bench_series[b_key] = s[~s.index.duplicated(keep="last")]
                except Exception as exc:
                    log_fn("orb", f"[{self.account_id}] Benchmark {b_tk} daily fetch skipped: {exc}")
        if "qqq" not in bench_series:
            bench_series["qqq"] = _daily_close_series_from_rth(qqq_rth)
        if "tqqq" not in bench_series and cfg.long_ticker == "TQQQ":
            bench_series["tqqq"] = _daily_close_series_from_rth(long_rth)

        state = simulate_orb_sessions(
            state=state,
            qqq_rth=qqq_rth,
            long_rth=long_rth,
            short_rth=short_rth,
            fx_provider=fx,
            cfg=cfg,
            slippage_bps=slippage_bps,
            calc_commission_fn=calc_commission_fn,
            compute_summary_fn=compute_summary_fn,
            update_benchmark_point_fn=update_benchmark_point_fn,
            benchmark_close_series=bench_series,
            start_date=run_start,
            end_date=run_end,
            skip_already_processed=skip_already,
            completed_only=completed_only,
            history_note=history_note,
            data_source=q_src,
            format_report_fn=format_report_fn,
            log_fn=log_fn,
        )

        new_sessions_added = len(state.get("equity_curve", [])) - prev_processed
        if mode == "live" and new_sessions_added == 0 and prev_processed > 0:
            log_fn("schedule", f"[{self.account_id}] Already up to date (last_processed={state['metadata'].get('last_processed_date')}). Skipping save/alert.")
            return 0, state

        # In live/test-date mode, save state; respect --dry-run for live mode
        if is_sim or is_backtest or not dry_run:
            save_state_fn(out_path, state)
            log_fn("state", f"[{self.account_id}] Saved intraday ORB state -> {out_path}")
        else:
            log_fn("bot", f"[{self.account_id}] Dry-run enabled: did not overwrite live state JSON.")

        if not dry_run and send_telegram_fn is not None:
            send_telegram_fn(token, chat_id, state, report_kind="daily")
        elif format_report_fn is not None:
            log_fn("bot", f"[{self.account_id}] Dry-run enabled: skipping Telegram send.")
            print(format_report_fn(state, report_kind="daily"), flush=True)

        return 0, state
