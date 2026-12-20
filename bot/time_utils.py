"""
Shared Market Timestamp, Integer-Day, OHLCV Preparation & Logging Helpers
===========================================================================
Zero internal strategy or broker dependencies so both data providers
(`scanner.py`) and pluggable strategies (`strategies/*`) can share these
utilities without circular imports.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import threading
from typing import Any

import numpy as np
import pandas as pd

_LOG_LOCK = threading.Lock()
_EPOCH_DATE = date(1970, 1, 1)


def _log(tag: str, message: str) -> None:
    line = f"[{datetime.now().strftime('%H:%M:%S')}][{tag}] {message}"
    with _LOG_LOCK:
        print(line, flush=True)


def to_day_i64(val: Any) -> int:
    ts = to_naive_market_ts(val)
    return int(np.datetime64(ts.strftime("%Y-%m-%d"), "D").astype("int64"))


def series_to_day_i64(values: Any) -> np.ndarray:
    arr = pd.to_datetime(values, errors="coerce").to_numpy()
    return arr.astype("datetime64[D]").astype("int64")


def day_i64_to_str(day_val: int) -> str:
    return str(np.datetime64(int(day_val), "D"))


def to_naive_market_ts(val: Any, tz: str = "America/New_York") -> pd.Timestamp:
    ts = pd.Timestamp(val)
    if pd.isna(ts):
        return ts
    if ts.tzinfo is not None:
        ts = ts.tz_convert(tz).tz_localize(None)
    return ts.normalize()


def to_naive_market_series(values: Any, tz: str = "America/New_York") -> pd.Series:
    dt = pd.to_datetime(values, errors="coerce")
    if isinstance(dt, pd.Series):
        if dt.dt.tz is not None:
            dt = dt.dt.tz_convert(tz).dt.tz_localize(None)
        return dt.dt.normalize()
    if getattr(dt, "tz", None) is not None:
        dt = dt.tz_convert(tz).tz_localize(None)
    return dt.normalize()


def current_market_day() -> pd.Timestamp:
    return pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)


def prepare_ohlcv_df(df: pd.DataFrame, as_of_day: pd.Timestamp) -> pd.DataFrame:
    """Normalize dates, sort/dedup, filter <= `as_of_day`, and cache numpy OHLCV views."""
    work = df.copy()
    work["Date"] = to_naive_market_series(work["Date"])
    work = work.dropna(subset=["Date"])
    work = work[work["Date"] <= to_naive_market_ts(as_of_day)].copy()
    work = work.sort_values("Date").drop_duplicates("Date", keep="last")
    needed = ["Date", "Open", "High", "Low", "Close", "Volume"]
    if any(col not in work.columns for col in needed):
        return pd.DataFrame(columns=needed)
    work = work.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).reset_index(drop=True)
    arrays: dict[str, Any] = {
        "open": work["Open"].to_numpy(dtype=float),
        "high": work["High"].to_numpy(dtype=float),
        "low": work["Low"].to_numpy(dtype=float),
        "close": work["Close"].to_numpy(dtype=float),
        "volume": work["Volume"].to_numpy(dtype=float),
    }
    if "Stock Splits" in work.columns:
        arrays["splits"] = np.nan_to_num(work["Stock Splits"].to_numpy(dtype=float), nan=0.0)
    work.attrs["_ohlc_arrays"] = arrays
    return work


def week_index_from_day_i64(day_i64: int) -> int:
    """Mon–Sun ISO-aligned week index from Unix epoch day integer (1970-01-01 was Thursday)."""
    return (int(day_i64) + 3) // 7


def _easter_sunday_ymd(year: int) -> tuple[int, int, int]:
    """Anonymous Gregorian Easter algorithm (valid across all Gregorian years)."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return year, month, day


def is_us_good_friday(ts_or_date: Any) -> bool:
    """Return True if the date falls on Good Friday (NYSE/NASDAQ market holiday)."""
    ts = to_naive_market_ts(ts_or_date)
    if pd.isna(ts) or ts.weekday() != 4:
        return False
    ey, em, ed = _easter_sunday_ymd(int(ts.year))
    good_friday = pd.Timestamp(year=ey, month=em, day=ed) - pd.Timedelta(days=2)
    return ts == good_friday


def is_week_final_trading_day(sorted_days: list[int], idx: int) -> bool:
    """
    Return True when `sorted_days[idx]` is Friday OR the Thursday immediately
    preceding Good Friday (either because the next trading bar jumps to next week,
    or in live mode when tomorrow is Good Friday).
    """
    day_i64 = int(sorted_days[idx])
    weekday = (day_i64 + 3) % 7  # 0=Mon .. 4=Fri
    if weekday == 4:
        return True
    if idx + 1 < len(sorted_days):
        return week_index_from_day_i64(int(sorted_days[idx + 1])) > week_index_from_day_i64(day_i64)
    if weekday == 3:
        tomorrow = pd.Timestamp(day_i64_to_str(day_i64 + 1))
        return is_us_good_friday(tomorrow)
    return False


def is_month_final_trading_day(sorted_days: list[int], idx: int) -> bool:
    """
    Return True when `sorted_days[idx]` is the final trading day of its calendar month
    (either because the next session is in a new month, or in live mode when no NYSE
    weekday/non-Good-Friday trading day remains in the current month).
    """
    day_i64 = int(sorted_days[idx])
    cur_d = _EPOCH_DATE + timedelta(days=day_i64)
    if idx + 1 < len(sorted_days):
        nxt_d = _EPOCH_DATE + timedelta(days=int(sorted_days[idx + 1]))
        return (nxt_d.year, nxt_d.month) != (cur_d.year, cur_d.month)

    probe = cur_d + timedelta(days=1)
    while probe.weekday() >= 5 or is_us_good_friday(probe.isoformat()):
        probe += timedelta(days=1)
    return (probe.year, probe.month) != (cur_d.year, cur_d.month)

