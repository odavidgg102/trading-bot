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

Data providers (priority order):
  1. Local CSV / Parquet directory (`ORB_DATA_DIR=<dir>`, `<TICKER>.csv`/`.parquet`).
  2. Alpaca Market Data API v2 (optional; only if `ALPACA_API_KEY` +
     `ALPACA_SECRET_KEY` are configured).
  3. **Public Hugging Face `syncster-data/historical-market-data` (default for
     multi-year backtests — 100% keyless, zero signup, zero API key!)**:
     downloads raw unadjusted `1m` Parquet bars for `QQQ` (17 MB), `TQQQ`
     (15 MB), and `SQQQ` (15 MB) covering **2016-01-04 .. 2026-10-24**, caches
     them under `/tmp/breakout_ledger_cache/orb_hf/`, resamples causally to
     `5m`/`15m`/`1m`, and splices newer days from `yfinance` automatically.
  4. Yahoo Finance (`yfinance`) — fast default for live nightly runs and
     recent `<= 59d` windows.

In live nightly mode (`.github/workflows/run_strategies.yml`, 23:30 Asia/Jerusalem /
after US close), each completed session is processed idempotently and accumulated
in `data/accounts/qqq_orb_15m/portfolio_state.json`.
"""

from __future__ import annotations

import logging
import math
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime, time as dt_time, timedelta, timezone
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from israeli_tax import FxRateProvider, IsraeliTaxLedger
from strategies.base import BaseStrategy, BaseStrategyConfig

HF_PARQUET_URL_TEMPLATE = (
    "https://huggingface.co/datasets/syncster-data/historical-market-data/"
    "resolve/main/data/stocks/1m/{initial}/{symbol}.parquet"
)
_DEFAULT_HF_CACHE_DIR = "/tmp/breakout_ledger_cache/orb_hf"
ALPACA_BARS_URL = "https://data.alpaca.markets/v2/stocks/{symbol}/bars"
_DEFAULT_ORB_CACHE_DIR = "/tmp/breakout_ledger_cache/orb_intraday"
_ALPACA_TIMEFRAME_MAP: dict[str, str] = {
    "1m": "1Min",
    "2m": "2Min",
    "5m": "5Min",
    "15m": "15Min",
    "30m": "30Min",
    "60m": "1Hour",
    "1h": "1Hour",
}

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


@dataclass(frozen=True)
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


def normalize_intraday_df(
    df: pd.DataFrame | None,
    tz: str = "America/New_York",
    *,
    utc_source: bool = False,
) -> pd.DataFrame:
    """
    Normalize an intraday OHLCV DataFrame to a sorted, deduplicated
    tz-aware `America/New_York` DatetimeIndex with canonical OHLCV columns.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[0] for c in out.columns]

    # Accept Datetime/Date/Timestamp/ts column if index isn't already datetime-like
    if not isinstance(out.index, pd.DatetimeIndex):
        dt_col = next(
            (c for c in out.columns if str(c).strip().lower() in {"ts", "datetime", "date", "timestamp", "time"}),
            None,
        )
        if dt_col is not None:
            out.index = pd.to_datetime(out[dt_col], errors="coerce", utc=utc_source)
        else:
            out.index = pd.to_datetime(out.index, errors="coerce", utc=utc_source)

    out = out[out.index.notna()]
    if out.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    if out.index.tz is None:
        localize_tz = "UTC" if utc_source else tz
        out.index = out.index.tz_localize(localize_tz, nonexistent="shift_forward", ambiguous="NaT")
        out = out[out.index.notna()]
        if utc_source:
            out.index = out.index.tz_convert(tz)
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


def filter_rth_bars(
    df: pd.DataFrame | None,
    tz: str = "America/New_York",
    *,
    utc_source: bool = False,
) -> pd.DataFrame:
    """Keep strictly US Regular Trading Hours bars (`09:30 <= bar_time < 16:00` ET)."""
    norm = normalize_intraday_df(df, tz=tz, utc_source=utc_source)
    if norm.empty:
        return norm
    mins = norm.index.hour * 60 + norm.index.minute
    return norm.loc[(mins >= 570) & (mins < 960)].copy()


def resample_intraday_bars(rth_df: pd.DataFrame, interval: str = "5m") -> pd.DataFrame:
    """
    Resample `1m` RTH OHLCV bars into `interval` (`1m`, `2m`, `5m`, `15m`, `30m`, `60m`/`1h`)
    aligned to the `09:30 ET` regular market open (`label='left', closed='left'`).
    """
    if rth_df is None or rth_df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    mins = _interval_to_minutes(interval)
    if mins == 1:
        return rth_df.sort_index()
    offset = "30min" if mins == 60 else "0min"
    agg = (
        rth_df.sort_index()
        .resample(f"{mins}min", label="left", closed="left", offset=offset)
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        .dropna(subset=["Open", "High", "Low", "Close"])
    )
    bar_mins = agg.index.hour * 60 + agg.index.minute
    return agg.loc[(bar_mins >= 570) & (bar_mins < 960)].copy()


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

    # Scan post-OR bars strictly before the final bar of the day (vectorized).
    last_ts = day.index[-1]
    bar_mins = day.index.hour * 60 + day.index.minute
    or_end_min = 570 + or_minutes
    post_bars = day.loc[(bar_mins >= or_end_min) & (day.index < last_ts)]
    if post_bars.empty:
        return None

    closes = post_bars["Close"].to_numpy(dtype=float)
    valid = np.isfinite(closes) & (closes > 0)
    hits = np.flatnonzero(valid & ((closes > or_high) | (closes < or_low)))
    if hits.size == 0:
        return None

    first_i = int(hits[0])
    close_px = float(closes[first_i])
    ts = post_bars.index[first_i]
    is_long = close_px > or_high
    return {
        "date": ts.strftime("%Y-%m-%d"),
        "direction": "LONG" if is_long else "SHORT",
        "trade_ticker": long_ticker if is_long else short_ticker,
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


def _is_sqlite_lock_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "database is locked" in msg or "database is busy" in msg


def _resolve_alpaca_credentials() -> tuple[str, str] | None:
    """Read Alpaca API credentials from env (`ALPACA_API_KEY`/`SECRET_KEY` or `APCA_*` aliases)."""
    key = (os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID") or "").strip()
    secret = (os.environ.get("ALPACA_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY") or "").strip()
    if key and secret:
        return key, secret
    return None


def _alpaca_end_iso(end_date: str | None, now_utc: datetime | None = None) -> str:
    """
    Build an RFC3339 UTC `end` timestamp clamped to at least 16 minutes before `now_utc`
    so Alpaca's free plan can query consolidated `feed=sip` historical bars cleanly.
    """
    now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    safe_latest = now - timedelta(minutes=16)
    if end_date:
        end_ny = datetime.combine(pd.Timestamp(end_date).date(), dt_time(23, 59, 59), tzinfo=NY_TZ)
        req_utc = end_ny.astimezone(timezone.utc)
        eff = min(req_utc, safe_latest)
    else:
        eff = safe_latest
    return eff.strftime("%Y-%m-%dT%H:%M:%SZ")


def _fetch_alpaca_intraday_bars(
    ticker: str,
    *,
    interval: str,
    start: str | None,
    end: str | None,
    api_key: str,
    api_secret: str,
    feed: str | None = None,
    adjustment: str = "raw",
    cache_dir: str | None = None,
    now_utc: datetime | None = None,
    log_fn: Callable[[str, str], None] | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    Fetch paginated historical intraday bars from Alpaca Market Data API v2.
    Uses `adjustment=raw` by default so intraday `TQQQ`/`SQQQ` trades reflect exact
    real share prices (avoiding split-adjusted `$0.01/share` commission distortion).
    """
    sym = str(ticker).upper().strip()
    iv = str(interval or "5m").strip().lower()
    tf_code = _ALPACA_TIMEFRAME_MAP.get(iv)
    if not tf_code:
        raise ValueError(f"Unsupported Alpaca intraday interval '{interval}'.")

    now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    today_ny_str = now.astimezone(NY_TZ).strftime("%Y-%m-%d")

    eff_start = start or (now.astimezone(NY_TZ).date() - timedelta(days=14)).strftime("%Y-%m-%d")
    eff_end = end or today_ny_str
    start_iso = f"{eff_start}T00:00:00Z"
    end_iso = _alpaca_end_iso(end, now_utc=now)

    req_feed = (feed or os.environ.get("ORB_ALPACA_FEED", "sip")).strip().lower() or "sip"
    if req_feed not in {"sip", "iex"}:
        req_feed = "sip"

    eff_cache_dir = cache_dir if cache_dir is not None else (os.environ.get("ORB_CACHE_DIR", _DEFAULT_ORB_CACHE_DIR).strip() or None)
    use_cache = bool(eff_cache_dir and start and end and eff_end < today_ny_str)
    cache_path = (
        os.path.join(eff_cache_dir, f"{sym}_{iv}_{req_feed}_{eff_start}_{eff_end}_{adjustment}.csv")
        if use_cache and eff_cache_dir
        else None
    )
    if cache_path and os.path.exists(cache_path):
        cached = pd.read_csv(cache_path)
        rth_cached = filter_rth_bars(cached)
        if not rth_cached.empty:
            if log_fn is not None:
                log_fn("orb", f"[{sym}] Loaded {len(rth_cached)} cached Alpaca {iv} ({req_feed}) bars from {cache_path}.")
            return rth_cached, f"alpaca:{req_feed}:cache:{iv}"

    headers = {
        "APCA-API-KEY-ID": api_key,
        "APCA-API-SECRET-KEY": api_secret,
    }
    url = ALPACA_BARS_URL.format(symbol=sym)

    def _download_with_feed(active_feed: str) -> tuple[list[dict[str, Any]], int | None]:
        bars: list[dict[str, Any]] = []
        page_token: str | None = None
        pages = 0
        while True:
            params: dict[str, Any] = {
                "timeframe": tf_code,
                "start": start_iso,
                "end": end_iso,
                "limit": 10000,
                "adjustment": adjustment,
                "feed": active_feed,
                "sort": "asc",
            }
            if page_token:
                params["page_token"] = page_token
            resp = None
            for attempt in range(5):
                resp = requests.get(url, headers=headers, params=params, timeout=30)
                if resp.status_code == 429:
                    wait_s = float(resp.headers.get("Retry-After", "2") or 2)
                    time.sleep(min(30.0, max(1.0, wait_s)))
                    continue
                if resp.status_code >= 500 and attempt < 4:
                    time.sleep(0.8 * (2 ** attempt) + random.uniform(0.05, 0.3))
                    continue
                break
            assert resp is not None
            if resp.status_code == 403 and pages == 0:
                return [], 403
            resp.raise_for_status()
            payload = resp.json() or {}
            batch = payload.get("bars") or []
            if isinstance(batch, list):
                bars.extend(batch)
            pages += 1
            page_token = payload.get("next_page_token")
            if not page_token:
                break
            if log_fn is not None and pages % 10 == 0:
                log_fn("orb", f"[{sym}] Alpaca {iv} ({active_feed}): fetched {len(bars):,} bars ({pages} pages)...")
        return bars, 200

    active_feed = req_feed
    raw_bars, status = _download_with_feed(active_feed)
    if status == 403 and active_feed == "sip":
        if log_fn is not None:
            log_fn(
                "orb",
                f"[{sym}] Alpaca returned 403 for feed=sip; falling back to free feed=iex.",
            )
        active_feed = "iex"
        raw_bars, status = _download_with_feed(active_feed)
    if status == 403:
        raise RuntimeError(
            f"Alpaca API rejected access (HTTP 403) for {sym} on feed={active_feed}. Check ALPACA_API_KEY/ALPACA_SECRET_KEY."
        )
    if not raw_bars:
        raise RuntimeError(
            f"Alpaca returned 0 {iv} bars for {sym} ({eff_start}..{eff_end}, feed={active_feed})."
        )

    df = pd.DataFrame([
        {
            "Datetime": b["t"],
            "Open": b["o"],
            "High": b["h"],
            "Low": b["l"],
            "Close": b["c"],
            "Volume": b.get("v", 0.0),
        }
        for b in raw_bars
    ])
    rth = filter_rth_bars(df)
    if log_fn is not None:
        log_fn(
            "orb",
            f"[{sym}] Alpaca {iv} ({active_feed}, {adjustment}): loaded {len(rth):,} RTH bars "
            f"({rth.index[0].strftime('%Y-%m-%d')} .. {rth.index[-1].strftime('%Y-%m-%d')})."
            if not rth.empty
            else f"[{sym}] Alpaca {iv} ({active_feed}): 0 RTH bars after filtering.",
        )

    if use_cache and eff_cache_dir and not rth.empty:
        try:
            os.makedirs(eff_cache_dir, exist_ok=True)
            final_cache = os.path.join(eff_cache_dir, f"{sym}_{iv}_{active_feed}_{eff_start}_{eff_end}_{adjustment}.csv")
            tmp_path = f"{final_cache}.{os.getpid()}.tmp"
            out_df = rth.copy()
            out_df.index.name = "Datetime"
            out_df.to_csv(tmp_path)
            os.replace(tmp_path, final_cache)
        except Exception as exc:
            if log_fn is not None:
                log_fn("orb", f"[{sym}] Warning: could not write Alpaca cache ({exc}).")

    return rth, f"alpaca:{active_feed}:{iv}"


def _splice_by_session_date(primary: pd.DataFrame, tail: pd.DataFrame) -> pd.DataFrame:
    """
    Append rows from `tail` strictly on calendar dates after `primary`'s last date
    so no single trading day ever mixes two data providers.
    """
    if primary is None or primary.empty:
        return tail if tail is not None else pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    if tail is None or tail.empty:
        return primary
    last_date_str = primary.index[-1].strftime("%Y-%m-%d")
    tail_dates = tail.index.strftime("%Y-%m-%d")
    newer = tail.loc[tail_dates > last_date_str]
    if newer.empty:
        return primary
    return pd.concat([primary, newer]).sort_index()


def _fetch_hf_intraday_bars(
    ticker: str,
    *,
    interval: str = "5m",
    start: str | None = None,
    end: str | None = None,
    cache_dir: str | None = None,
    log_fn: Callable[[str, str], None] | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    Keyless, zero-signup multi-year `1m` Parquet loader from Hugging Face
    `syncster-data/historical-market-data` (raw unadjusted prices, UTC timestamps,
    covering `2016-01-04 .. 2026-10-24`), cached locally and resampled to `interval`.
    """
    sym = str(ticker).upper().strip()
    initial = sym[0] if sym and sym[0].isalpha() else "0-9"
    url = HF_PARQUET_URL_TEMPLATE.format(initial=initial, symbol=sym)
    eff_cache_dir = cache_dir or os.environ.get("ORB_HF_CACHE_DIR", _DEFAULT_HF_CACHE_DIR).strip() or _DEFAULT_HF_CACHE_DIR
    os.makedirs(eff_cache_dir, exist_ok=True)
    local_pq = os.path.join(eff_cache_dir, f"{sym}.parquet")

    if not os.path.exists(local_pq) or os.path.getsize(local_pq) < 10_000:
        if log_fn is not None:
            log_fn("orb", f"[{sym}] Downloading keyless 1m historical Parquet from Hugging Face ({url})...")
        tmp_path = f"{local_pq}.{os.getpid()}.tmp"
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                with requests.get(url, stream=True, timeout=60, headers={"User-Agent": "Mozilla/5.0"}) as resp:
                    resp.raise_for_status()
                    with open(tmp_path, "wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1024 * 256):
                            if chunk:
                                fh.write(chunk)
                os.replace(tmp_path, local_pq)
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
                if attempt < 3:
                    time.sleep(1.5 * (attempt + 1))
        if last_exc is not None:
            raise RuntimeError(f"Failed to download {sym}.parquet from Hugging Face: {last_exc}") from last_exc
    elif log_fn is not None:
        size_mb = os.path.getsize(local_pq) / (1024 * 1024)
        log_fn("orb", f"[{sym}] Using cached Hugging Face 1m Parquet ({size_mb:.1f} MB): {local_pq}")

    raw_df = pd.read_parquet(local_pq)
    rth_1m = filter_rth_bars(raw_df, utc_source=True)
    if rth_1m.empty:
        raise RuntimeError(f"Hugging Face Parquet for {sym} contained 0 RTH bars.")

    # Slice before resampling for speed on multi-year 1m series (keep 1-day margin)
    if start:
        s_ny = pd.Timestamp(start, tz=NY_TZ)
        rth_1m = rth_1m.loc[rth_1m.index >= s_ny]
    if end:
        e_ny = pd.Timestamp(end, tz=NY_TZ) + pd.Timedelta(days=1)
        rth_1m = rth_1m.loc[rth_1m.index < e_ny]

    if rth_1m.empty:
        return rth_1m, f"huggingface:syncster:{interval}"

    resampled = resample_intraday_bars(rth_1m, interval=interval)
    if log_fn is not None and not resampled.empty:
        log_fn(
            "orb",
            f"[{sym}] Loaded {len(resampled):,} RTH {interval} bars from Hugging Face "
            f"({resampled.index[0].strftime('%Y-%m-%d')} .. {resampled.index[-1].strftime('%Y-%m-%d')}, raw prices).",
        )
    return resampled, f"huggingface:syncster:{interval}"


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
    Priority:
      1. Optional local `data_dir` (`<TICKER>.csv` / `<TICKER>.parquet`).
      2. Optional Alpaca Market Data API v2 (when `ALPACA_API_KEY` + `ALPACA_SECRET_KEY` are set).
      3. Keyless Hugging Face `syncster-data/historical-market-data` `1m` Parquet
         (default when `start` predates Yahoo Finance's ~59d intraday limit; zero signup),
         automatically spliced with recent `yfinance` bars if `end` is newer.
      4. Yahoo Finance (`yfinance`) — fast default for live nightly runs & recent windows.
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

    alpaca_creds = _resolve_alpaca_credentials()
    if alpaca_creds is not None:
        api_key, api_secret = alpaca_creds
        return _fetch_alpaca_intraday_bars(
            sym,
            interval=iv,
            start=start,
            end=end,
            api_key=api_key,
            api_secret=api_secret,
            log_fn=log_fn,
        )

    today_ny = pd.Timestamp.now(tz=NY_TZ).normalize().tz_localize(None)
    earliest_yf = today_ny - pd.Timedelta(days=max_days)
    hf_disabled = os.environ.get("ORB_DISABLE_HF", "0").strip().lower() in {"1", "true", "yes"}

    if not hf_disabled and start and pd.Timestamp(start) < earliest_yf:
        try:
            hf_df, hf_src = _fetch_hf_intraday_bars(
                sym, interval=iv, start=start, end=end, log_fn=log_fn
            )
            if not hf_df.empty:
                # If requested `end` extends past the HF snapshot, splice recent yfinance days cleanly
                hf_last = pd.Timestamp(hf_df.index[-1].strftime("%Y-%m-%d"))
                if end and pd.Timestamp(end) > hf_last and pd.Timestamp(end) >= earliest_yf:
                    try:
                        yf_tail, _ = _fetch_yf_intraday_bars(
                            sym, interval=iv, start=None, end=None, max_days=max_days, log_fn=log_fn
                        )
                        if not yf_tail.empty:
                            e_ny = pd.Timestamp(end, tz=NY_TZ) + pd.Timedelta(days=1)
                            yf_tail = yf_tail.loc[yf_tail.index < e_ny]
                            before_n = len(hf_df)
                            hf_df = _splice_by_session_date(hf_df, yf_tail)
                            if len(hf_df) > before_n:
                                hf_src = f"{hf_src}+yfinance"
                                if log_fn is not None:
                                    log_fn(
                                        "orb",
                                        f"[{sym}] Spliced {len(hf_df) - before_n} newer {iv} bars from yfinance after {hf_last.date()}.",
                                    )
                    except Exception as tail_exc:
                        if log_fn is not None:
                            log_fn("orb", f"[{sym}] Optional yfinance tail splice skipped: {tail_exc}")
                return hf_df, hf_src
        except Exception as hf_exc:
            if log_fn is not None:
                log_fn("orb", f"[{sym}] Keyless Hugging Face download warning ({hf_exc}); falling back to yfinance.")

    return _fetch_yf_intraday_bars(sym, interval=iv, start=start, end=end, max_days=max_days, log_fn=log_fn)


def _fetch_yf_intraday_bars(
    sym: str,
    *,
    interval: str,
    start: str | None,
    end: str | None,
    max_days: int,
    log_fn: Callable[[str, str], None] | None = None,
) -> tuple[pd.DataFrame, str]:
    iv = interval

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
    *,
    split_factor: float = 1.0,
) -> tuple[int, float]:
    """Return `(shares, entry_commission)` for the max whole-share purchase within `cash`."""
    if cash <= 0 or fill_price <= 0:
        return 0, 0.0
    shares = int(math.floor(cash / fill_price))
    while shares > 0:
        try:
            comm = float(calc_commission_fn(shares, split_factor=split_factor, notional=shares * fill_price))
        except TypeError:
            comm = float(calc_commission_fn(shares, notional=shares * fill_price))
        if shares * fill_price + comm <= cash + 1e-9:
            return shares, comm
        shares -= 1
    return 0, 0.0


def _call_commission(
    calc_commission_fn: Callable[..., float],
    shares: int,
    *,
    split_factor: float = 1.0,
    notional: float,
) -> float:
    try:
        return float(calc_commission_fn(shares, split_factor=split_factor, notional=notional))
    except TypeError:
        return float(calc_commission_fn(shares, notional=notional))


def _cum_splits_after_date(daily_df: pd.DataFrame | None, session_str: str) -> float:
    """
    Compute cumulative product of splits strictly after `session_str` using
    yfinance's `Stock Splits` column (`> 1` forward split, `< 1` reverse split).
    """
    if daily_df is None or daily_df.empty or "Stock Splits" not in daily_df.columns:
        return 1.0
    splits = pd.to_numeric(daily_df["Stock Splits"], errors="coerce").fillna(0.0)
    dates = pd.to_datetime(daily_df["Date"], errors="coerce").dt.tz_localize(None)
    cutoff = pd.Timestamp(session_str)
    mask = (dates > cutoff) & (splits > 0.0) & (splits != 1.0)
    if not bool(mask.any()):
        return 1.0
    return float(np.prod(splits.loc[mask].to_numpy(dtype=float)))


def _detect_price_scale_info(
    intraday_rth: pd.DataFrame | None,
    daily_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """
    Compare intraday EOD closes against yfinance split-adjusted daily closes to
    determine whether the intraday source is `raw` (unadjusted) or `split_adjusted`.
    """
    if intraday_rth is None or intraday_rth.empty:
        return {"scale": "unknown", "first_close": None, "last_close": None, "sample_ratio": None}
    intra_daily = _daily_close_series_from_rth(intraday_rth)
    first_px = round(float(intra_daily.iloc[0]), 4)
    last_px = round(float(intra_daily.iloc[-1]), 4)
    if daily_df is None or daily_df.empty or "Close" not in daily_df.columns or "Date" not in daily_df.columns:
        return {"scale": "unknown", "first_close": first_px, "last_close": last_px, "sample_ratio": None}

    yf_ser = pd.Series(
        pd.to_numeric(daily_df["Close"], errors="coerce").to_numpy(dtype=float),
        index=pd.DatetimeIndex(pd.to_datetime(daily_df["Date"]).dt.tz_localize(None)),
    ).dropna().sort_index()
    yf_ser = yf_ser[~yf_ser.index.duplicated(keep="last")]
    common = intra_daily.index.intersection(yf_ser.index)
    if common.empty:
        return {"scale": "unknown", "first_close": first_px, "last_close": last_px, "sample_ratio": None}
    probe_dt = common[0]
    i_px = float(intra_daily.loc[probe_dt])
    y_px = float(yf_ser.loc[probe_dt])
    cum_sf = _cum_splits_after_date(daily_df, probe_dt.strftime("%Y-%m-%d"))
    ratio = (i_px / y_px) if y_px > 0 else 1.0
    if abs(cum_sf - 1.0) < 0.01:
        scale = "no_splits_in_range"
    elif 0.80 <= ratio <= 1.25:
        scale = "split_adjusted"
    elif 0.80 <= (ratio / cum_sf) <= 1.25:
        scale = "raw"
    else:
        scale = "mixed_or_unknown"
    return {
        "scale": scale,
        "probe_date": probe_dt.strftime("%Y-%m-%d"),
        "first_close": first_px,
        "last_close": last_px,
        "yf_probe_close": round(y_px, 4),
        "cum_splits_from_probe": round(cum_sf, 6),
        "sample_ratio": round(ratio, 4),
    }


def _build_split_factor_for_session(
    daily_df: pd.DataFrame | None,
    scale_info: dict[str, Any] | None,
    session_str: str,
) -> float:
    """
    Return the `split_factor` to pass to `calc_commission(shares, split_factor=...)`.
    Only applies cumulative split adjustment when the intraday feed was detected as
    `split_adjusted` (raw prices already represent real historical share units).
    """
    if not scale_info or scale_info.get("scale") != "split_adjusted":
        return 1.0
    sf = _cum_splits_after_date(daily_df, session_str)
    return sf if (math.isfinite(sf) and sf > 1e-6) else 1.0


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
    long_daily_df: pd.DataFrame | None = None,
    short_daily_df: pd.DataFrame | None = None,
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

    long_scale_info = _detect_price_scale_info(long_rth, long_daily_df)
    short_scale_info = _detect_price_scale_info(short_rth, short_daily_df)

    last_new_entries: list[dict[str, Any]] = []
    last_new_exits: list[dict[str, Any]] = []
    last_orb_info: dict[str, Any] = {}
    processed_count = 0
    trades_executed = 0
    skipped_no_breakout = 0
    skipped_no_etf_bars = 0
    skipped_no_cash = 0
    suspect_divergence_count = 0
    suspect_examples: list[str] = []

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

        if sig is None:
            skipped_no_breakout += 1
        else:
            trade_tk = sig["trade_ticker"]
            etf_days = long_days if sig["direction"] == "LONG" else short_days
            etf_day = etf_days.get(session_str)
            exec_bars = _lookup_entry_and_exit_bars(etf_day, sig["breakout_ts"]) if etf_day is not None else None
            if exec_bars is None:
                skipped_no_etf_bars += 1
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
                sf_daily = long_daily_df if sig["direction"] == "LONG" else short_daily_df
                sf_scale = long_scale_info if sig["direction"] == "LONG" else short_scale_info
                split_factor = _build_split_factor_for_session(sf_daily, sf_scale, session_str)
                alloc_cash = cash * max(0.0, min(1.0, float(cfg.position_pct)))
                shares, entry_comm = _max_affordable_shares(
                    alloc_cash, entry_fill, calc_commission_fn, split_factor=split_factor
                )
                if shares < 1:
                    skipped_no_cash += 1
                else:
                    entry_cost = shares * entry_fill + entry_comm
                    cash -= entry_cost
                    exit_comm = _call_commission(
                        calc_commission_fn, shares, split_factor=split_factor, notional=shares * exit_fill
                    )
                    gross_usd = round((exit_fill - entry_fill) * shares, 2)
                    gross_raw_usd = round((exit_raw - entry_raw) * shares, 2)
                    gross_raw_ret_pct = round(((exit_raw / entry_raw) - 1.0) * 100.0, 4) if entry_raw > 0 else 0.0
                    slippage_usd = round((entry_fill - entry_raw) * shares + (exit_raw - exit_fill) * shares, 2)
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

                    # Sanity check: compare intraday ETF return against ±3x QQQ move over same window
                    if sig["breakout_ts"] in q_day.index:
                        q_entry = float(q_day.loc[sig["breakout_ts"], "Close"])
                        q_exit = float(q_day["Close"].iloc[-1])
                        if q_entry > 0:
                            q_ret_pct = ((q_exit / q_entry) - 1.0) * 100.0
                            expected_etf_ret = (3.0 if sig["direction"] == "LONG" else -3.0) * q_ret_pct
                            if abs(gross_raw_ret_pct - expected_etf_ret) > 10.0:
                                suspect_divergence_count += 1
                                if len(suspect_examples) < 5:
                                    suspect_examples.append(
                                        f"{session_str} {trade_tk}: {gross_raw_ret_pct:+.2f}% vs 3x QQQ {expected_etf_ret:+.2f}%"
                                    )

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
                        "entry_raw_price": round(entry_raw, 4),
                        "exit_raw_price": round(exit_raw, 4),
                        "initial_stop": 0.0,
                        "final_stop": 0.0,
                        "entry_commission": entry_comm,
                        "exit_commission": exit_comm,
                        "split_factor_used": round(split_factor, 6),
                        "slippage_usd": slippage_usd,
                        "gross_raw_usd": gross_raw_usd,
                        "gross_raw_ret_pct": gross_raw_ret_pct,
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

    # Build transparent ORB diagnostics (gross vs slippage vs commissions, LONG vs SHORT, scale detection)
    total_comm_usd = round(sum(float(t.get("entry_commission", 0.0)) + float(t.get("exit_commission", 0.0)) for t in closed_trades), 2)
    total_slip_usd = round(sum(float(t.get("slippage_usd", 0.0)) for t in closed_trades), 2)
    total_gross_raw_usd = round(sum(float(t.get("gross_raw_usd", t.get("gross_usd_gain", 0.0))) for t in closed_trades), 2)
    raw_rets = [float(t["gross_raw_ret_pct"]) for t in closed_trades if "gross_raw_ret_pct" in t]
    gross_wr = round((sum(1 for r in raw_rets if r > 0) / len(raw_rets)) * 100.0, 1) if raw_rets else 0.0
    gross_avg_pct = round(sum(raw_rets) / len(raw_rets), 3) if raw_rets else 0.0

    # Zero-cost hypothetical compounded equity (exact gross return compounding from raw entry->exit)
    gross_comp_eq = initial_capital
    for r_pct in raw_rets:
        gross_comp_eq *= (1.0 + r_pct / 100.0)
    gross_comp_eq = round(gross_comp_eq, 2)

    def _side_stats(side_label: str) -> dict[str, Any]:
        sub = [t for t in closed_trades if t.get("direction") == side_label]
        if not sub:
            return {"count": 0, "net_win_rate_pct": 0.0, "gross_win_rate_pct": 0.0, "avg_gross_pct": 0.0, "net_usd": 0.0}
        s_raw = [float(t.get("gross_raw_ret_pct", 0.0)) for t in sub]
        return {
            "count": len(sub),
            "net_win_rate_pct": round((sum(1 for t in sub if float(t.get("net_usd_gain", 0.0)) > 0) / len(sub)) * 100.0, 1),
            "gross_win_rate_pct": round((sum(1 for r in s_raw if r > 0) / len(s_raw)) * 100.0, 1),
            "avg_gross_pct": round(sum(s_raw) / len(s_raw), 3),
            "net_usd": round(sum(float(t.get("net_usd_gain", 0.0)) for t in sub), 2),
        }

    long_stats = _side_stats("LONG")
    short_stats = _side_stats("SHORT")
    first_trade = closed_trades[0] if closed_trades else None
    last_trade = closed_trades[-1] if closed_trades else None
    orb_diag: dict[str, Any] = {
        "signal_ticker": cfg.signal_ticker,
        "long_ticker": cfg.long_ticker,
        "short_ticker": cfg.short_ticker,
        "slippage_bps": round(float(slippage_bps), 2),
        "long_price_scale": long_scale_info,
        "short_price_scale": short_scale_info,
        "gross_no_cost_compounded_equity": gross_comp_eq,
        "gross_no_cost_pnl_usd": total_gross_raw_usd,
        "gross_win_rate_pct": gross_wr,
        "gross_avg_ret_pct": gross_avg_pct,
        "total_commissions_usd": total_comm_usd,
        "total_slippage_usd": total_slip_usd,
        "long_stats": long_stats,
        "short_stats": short_stats,
        "first_trade_date": first_trade["entry_date"] if first_trade else None,
        "last_trade_date": last_trade["exit_date"] if last_trade else None,
        "skipped_no_breakout": skipped_no_breakout,
        "skipped_no_etf_bars": skipped_no_etf_bars,
        "skipped_no_cash": skipped_no_cash,
        "suspect_divergence_count": suspect_divergence_count,
        "suspect_examples": suspect_examples,
    }
    meta["orb_diagnostics"] = orb_diag

    state["last_run_report"] = {
        "session_date": final_date,
        "signals_detected": 1 if last_orb_info.get("triggered") else 0,
        "top_candidates": [],
        "new_entries": last_new_entries,
        "new_exits": last_new_exits,
        "stop_ratchets": [],
        "orb_last_session": last_orb_info,
        "orb_diagnostics": orb_diag,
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
        if is_sim and sim_start and (pd.Timestamp(avail_start) - pd.Timestamp(sim_start)).days > 10:
            history_note = (
                f"Intraday source ({q_src}) for {cfg.interval} starts on {avail_start} "
                f"(requested {sim_start}..{sim_end}). Public Hugging Face data starts on 2016-01-04 "
                f"with zero signup; supply local CSVs via ORB_DATA_DIR for earlier history."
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

        # Build benchmark daily close series + keep daily split-history DataFrames for commission accuracy
        bench_series: dict[str, pd.Series] = {}
        daily_dfs: dict[str, pd.DataFrame] = {}
        bench_end_ts = pd.Timestamp(avail_end)
        lookback_days = max(120, int((bench_end_ts - pd.Timestamp(avail_start)).days) + 30)
        if fetch_daily_fn is not None:
            daily_targets = list(dict.fromkeys(["SPY", "QQQ", "QLD", "TQQQ", cfg.long_ticker, cfg.short_ticker]))
            for b_tk in daily_targets:
                try:
                    bdf = fetch_daily_fn(b_tk, bench_end_ts, lookback_days=lookback_days, auto_adjust=False)
                    if bdf is not None and not bdf.empty:
                        daily_dfs[b_tk] = bdf
                        if b_tk in {"SPY", "QQQ", "QLD", "TQQQ"}:
                            s = pd.Series(
                                pd.to_numeric(bdf["Close"], errors="coerce").to_numpy(dtype=float),
                                index=pd.DatetimeIndex(pd.to_datetime(bdf["Date"]).dt.tz_localize(None)),
                            ).dropna().sort_index()
                            bench_series[b_tk.lower()] = s[~s.index.duplicated(keep="last")]
                except Exception as exc:
                    log_fn("orb", f"[{self.account_id}] Daily fetch for {b_tk} skipped: {exc}")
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
            long_daily_df=daily_dfs.get(cfg.long_ticker),
            short_daily_df=daily_dfs.get(cfg.short_ticker),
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
