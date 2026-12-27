"""
Audited Consolidation Breakout Scanner & Clean Trailing Range Engine
====================================================================
Upgrades over original scanner:
1. Strict Fail-Loudly Live Universe: Finviz + official NASDAQ/NYSE validation
   with ZERO silent fallback. Any failure raises immediately so CI fails loudly.
2. Runtime Configuration (`ScannerConfig`): Fixes `--timeframe=weekly` / module
   import state freezing so both daily (1D) and weekly (1W) run cleanly.
3. Session-Date Freshness Guard: Prevents daily runs from re-triggering on a
   prior session's bar during US market holidays.
4. Trade-Potential & Alpha Conviction Ranking: Extends the original Potential
   score with Overhead Resistance R:R Headroom, Strong-Stock-in-Strong-Sector
   RS, Recovery/Stabilization base detection, and Clean Range Structure.
5. Clean, Non-Overlapping Trailing Consolidation Tracker: Evaluates open
   positions strictly forward from `last_range_end_date` with zero overlap and
   strict cleanliness checks before ratcheting stops upward.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, time as dtime, timedelta
import hashlib
import io
import json
import logging
import os
import pickle
import random
import re
import subprocess
import tempfile
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from strategies.base import BaseStrategyConfig, SECTOR_TO_ETF
from time_utils import (
    _log,
    current_market_day,
    day_i64_to_str,
    prepare_ohlcv_df,
    series_to_day_i64,
    to_day_i64,
    to_naive_market_series,
    to_naive_market_ts,
)

# Backwards-compatible alias for universe & data helpers
ScannerConfig = BaseStrategyConfig

TICKER_REGEX = re.compile(r"^[A-Z]{1,5}([.\-][A-Z]{1,2})?$")
NASDAQ_TRADER_URLS = [
    "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
    "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
]
US_STOCK_SYMBOLS_REPO = "rreichel3/US-Stock-Symbols"
US_STOCK_SYMBOLS_START_DATE = pd.Timestamp("2021-01-30")
US_STOCK_SYMBOLS_EXCHANGE_PATHS = (
    "nasdaq/nasdaq_full_tickers.json",
    "nyse/nyse_full_tickers.json",
    "amex/amex_full_tickers.json",
)
FINRA_REGSHO_BASE = "https://cdn.finra.org/equity/regsho/daily"
FINRA_CNMS_START_DATE = pd.Timestamp("2018-08-01")
FINRA_MIN_DATE = pd.Timestamp("2009-08-03")
HISTORICAL_SP500_URL = (
    "https://raw.githubusercontent.com/hanshof/sp500_constituents/main/sp_500_historical_components.csv"
)




# ============================================================================
# Official Symbol Validation & Strict Fail-Loudly Universe
# ============================================================================
_NON_COMMON_NAME_PATTERN = re.compile(
    r"(?:"
    r"\bwarrants?\b|\brights?\b|\bunits?\b|\bpreferred\b|\bdepositary\b|"
    r"\bnextshares\b|\bnotes\s+due\b|\bdebentures?\b|\bsenior\s+notes\b|\bsubordinated\s+notes\b|"
    r"\betfs?\b|\betns?\b|\bexchange[- ]traded\b|"
    r"\b(?:proshares|direxion|ishares|spdr|wisdomtree|vaneck|kraneshares|yieldmax|graniteshares|global\s+x|"
    r"currencyshares|powershares|invesco|pimco|nuveen|eaton\s+vance|john\s+hancock|cohen\s*&\s*steers|"
    r"aberdeen|templeton|blackrock\s+(?:mun|income|credit|corporate|enhanced|float|debt|capital|energy|health|science|multi|util))\b|"
    r"\b(?:ultrashort|ultrapro|daily\s+bull|daily\s+bear|inverse|leveraged|2x|3x|-2x|-3x)\b|"
    r"\b(?:acquisition\s+corp(?:oration)?|blank\s+check|merger\s+corp(?:oration)?)\b|"
    r"\b(?:closed[- ]end\s+fund|municipal\s+(?:bond|income|fund)|treasury\s+(?:bond|bill|note)|"
    r"bond\s+fund|income\s+fund|income\s+trust|royalty\s+trust|mortgage\s+trust|"
    r"preferred\s+stock|exchange[- ]traded\s+notes?|china\s+fund|india\s+fund|tax[- ]free)\b"
    r")",
    re.IGNORECASE,
)

# Shared ETFs/ETNs/leveraged-inverse/bond/commodity/CEF exclusions for FINRA Reg SHO
# archives (which omit Security Name / ETF flags).
from strategies._common import NON_EQUITY_EXCLUSIONS as _FINRA_NON_EQUITY_EXCLUSIONS


def _is_likely_common_stock(symbol: str, security_name: str = "") -> bool:
    val = str(symbol).upper().strip().replace(".", "-")
    if not (TICKER_REGEX.match(val.replace("-", ".")) or TICKER_REGEX.match(val)):
        return False
    if val.endswith(("-W", "-WT", "-WS", "-U", "-R", "-P")) or "$" in val:
        return False
    if security_name and _NON_COMMON_NAME_PATTERN.search(str(security_name)):
        return False
    return True



def _normalize_us_symbol(raw_symbol: Any) -> str:
    return str(raw_symbol or "").upper().strip().replace("/", "-").replace(".", "-")


def _parse_nasdaq_trader_df(raw_text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(raw_text), sep="|")
    df = df[~df.iloc[:, 0].astype(str).str.contains("File Creation", na=False)]
    if "Test Issue" in df.columns:
        df = df[df["Test Issue"].astype(str).str.upper().str.strip() != "Y"]
    if "ETF" in df.columns:
        df = df[df["ETF"].astype(str).str.upper().str.strip() != "Y"]
    return df


def _extract_common_stocks_from_df(df: pd.DataFrame) -> list[str]:
    col = "Symbol" if "Symbol" in df.columns else "ACT Symbol"
    name_col = "Security Name" if "Security Name" in df.columns else None
    out: set[str] = set()
    for _, row in df.iterrows():
        raw_sym = row.get(col)
        if pd.isna(raw_sym):
            continue
        sym = _normalize_us_symbol(raw_sym)
        sec_name = str(row.get(name_col, "")) if name_col else ""
        if _is_likely_common_stock(sym, sec_name):
            out.add(sym)
    return sorted(out)


def _read_nasdaq_trader_table(url: str) -> pd.DataFrame:
    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            resp = requests.get(url, timeout=20)
            status = int(getattr(resp, "status_code", 200))
            if status in {429, 500, 502, 503, 504} and attempt < 3:
                time.sleep(1.0 * attempt)
                continue
            resp.raise_for_status()
            return _parse_nasdaq_trader_df(resp.text)
        except requests.RequestException as exc:
            last_exc = exc
            if attempt >= 3:
                raise
            time.sleep(1.0 * attempt)
    assert last_exc is not None
    raise last_exc


def get_official_symbol_set() -> set[str]:
    symbols: set[str] = set()
    for idx, url in enumerate(NASDAQ_TRADER_URLS, start=1):
        _log("universe", f"Fetching official NASDAQ/NYSE symbol directory ({idx}/{len(NASDAQ_TRADER_URLS)})...")
        df = _read_nasdaq_trader_table(url)
        col = "Symbol" if "Symbol" in df.columns else "ACT Symbol"
        for raw_sym in df[col].dropna().tolist():
            norm = _normalize_us_symbol(raw_sym)
            if norm:
                symbols.add(norm)
    if not symbols:
        raise RuntimeError("Official NASDAQ/NYSE symbol directory returned 0 symbols.")
    return symbols


def _fix_duplicated_first_letter(t: str, official: set[str]) -> str | None:
    if len(t) >= 2 and t[0] == t[1]:
        candidate = t[1:]
        if candidate in official:
            return candidate
    return None


def sanitize_and_validate(tickers: list[str], official: set[str]) -> list[str]:
    official_norm = {_normalize_us_symbol(s) for s in official if str(s).strip()}
    seen: set[str] = set()
    regex_ok: list[str] = []
    for raw_t in tickers:
        t = _normalize_us_symbol(raw_t)
        if not t or t in seen:
            continue
        seen.add(t)
        if TICKER_REGEX.match(t.replace("-", ".")) or TICKER_REGEX.match(t):
            regex_ok.append(t)

    final: list[str] = []
    for t in regex_ok:
        base = t.split("-")[0]
        if t in official_norm or base in official_norm:
            final.append(t)
            continue
        fixed = _fix_duplicated_first_letter(t, official_norm)
        if fixed:
            final.append(fixed)
    return final


def _sp500_cache_dir() -> str:
    d = os.path.join(tempfile.gettempdir(), "breakout_ledger_cache", "sp500_v1")
    os.makedirs(d, exist_ok=True)
    return d


def load_historical_sp500_table() -> pd.DataFrame:
    use_disk_cache = "PYTEST_CURRENT_TEST" not in os.environ and os.environ.get("BOT_DISABLE_CACHE", "").strip() != "1"
    cache_path = os.path.join(_sp500_cache_dir(), "sp500_components.csv") if use_disk_cache else ""
    if use_disk_cache and cache_path and os.path.exists(cache_path):
        try:
            age_s = time.time() - os.path.getmtime(cache_path)
            if age_s < 12.0 * 3600.0:
                with open(cache_path, "r", encoding="utf-8") as fh:
                    cached_text = fh.read()
                if cached_text.strip():
                    df_cached = pd.read_csv(io.StringIO(cached_text))
                    df_cached["date"] = to_naive_market_series(df_cached["date"])
                    return df_cached.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
        except Exception:
            pass

    _log("universe", "Loading historical S&P 500 constituent timeline...")
    last_exc: Exception | None = None
    csv_text = ""
    for attempt in range(1, 5):
        try:
            resp = requests.get(HISTORICAL_SP500_URL, timeout=30)
            status = int(getattr(resp, "status_code", 200))
            if status in _GH_TRANSIENT_STATUSES and attempt < 4:
                time.sleep(_github_retry_delay(attempt, resp))
                continue
            resp.raise_for_status()
            csv_text = resp.text
            break
        except requests.RequestException as exc:
            last_exc = exc
            if attempt >= 4:
                raise
            time.sleep(_github_retry_delay(attempt, getattr(exc, "response", None)))
    if not csv_text.strip():
        raise RuntimeError(
            f"STRICT HISTORICAL S&P 500 FAILURE: Empty response from {HISTORICAL_SP500_URL}"
            + (f" ({last_exc})" if last_exc else "")
        )
    if use_disk_cache and cache_path:
        try:
            tmp_path = f"{cache_path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as fh:
                fh.write(csv_text)
            os.replace(tmp_path, cache_path)
        except Exception:
            pass
    df = pd.read_csv(io.StringIO(csv_text))
    df["date"] = to_naive_market_series(df["date"])
    return df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


def sp500_members_on_date(table: pd.DataFrame, as_of_day: pd.Timestamp) -> tuple[pd.Timestamp, list[str]]:
    target = to_naive_market_ts(as_of_day)
    available = table[table["date"] <= target]
    if available.empty:
        return target, []
    row = available.iloc[-1]
    tickers = sorted({
        _normalize_us_symbol(t)
        for t in str(row["tickers"]).split(",")
        if t.strip()
    })
    return to_naive_market_ts(row["date"]), tickers


def _load_reference_sector_map(ref_date: pd.Timestamp) -> dict[str, str]:
    """Best-effort sector lookup from cached US-Stock-Symbols snapshots for index/ETF exclusion filters."""
    try:
        eff_date = max(to_naive_market_ts(ref_date), US_STOCK_SYMBOLS_START_DATE)
        sha, _ = _find_github_commit_for_date(eff_date)
        _, sec_map = _fetch_github_exchange_snapshot(sha, eff_date)
        return dict(sec_map)
    except Exception as exc:
        _log("universe", f"WARNING: Reference sector map lookup failed ({type(exc).__name__}: {exc}).")
        return {}


def get_historical_sp500_universe(as_of_day: pd.Timestamp) -> tuple[list[str], dict[str, str]]:
    """Return survivorship-free point-in-time S&P 500 constituents on/before `as_of_day`."""
    target = to_naive_market_ts(as_of_day)
    table = load_historical_sp500_table()
    snap_dt, members = sp500_members_on_date(table, target)
    clean = [tk for tk in members if _is_likely_common_stock(tk)]
    if not clean:
        raise RuntimeError(f"STRICT HISTORICAL S&P 500 FAILURE: 0 constituents on/before {target.date()}.")
    sector_map = _load_reference_sector_map(target)
    _log(
        "universe",
        f"Point-in-time S&P 500 universe ({snap_dt.date()} <= {target.date()}): "
        f"{len(clean)} stocks ({sum(1 for t in clean if t in sector_map)} with sector metadata)",
    )
    return clean, sector_map


def get_historical_sp500_window_snapshots(
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> tuple[list[str], list[tuple[pd.Timestamp, set[str]]], dict[str, str]]:
    """
    Build exact point-in-time S&P 500 constituent snapshots across `[start_ts, end_ts]`
    with zero survivorship bias and zero Finviz dependency.
    """
    start_ts = to_naive_market_ts(start_ts)
    end_ts = to_naive_market_ts(end_ts)
    table = load_historical_sp500_table()
    init_dt, init_members = sp500_members_on_date(table, start_ts)
    init_set = {tk for tk in init_members if _is_likely_common_stock(tk)}
    snapshots: list[tuple[pd.Timestamp, set[str]]] = [(start_ts, init_set)]
    union_stocks: set[str] = set(init_set)

    in_win = table[(table["date"] > start_ts) & (table["date"] <= end_ts)]
    for _, row in in_win.iterrows():
        snap_dt = to_naive_market_ts(row["date"])
        members = {
            _normalize_us_symbol(t)
            for t in str(row["tickers"]).split(",")
            if t.strip()
        }
        members = {tk for tk in members if _is_likely_common_stock(tk)}
        if members:
            union_stocks.update(members)
            snapshots.append((snap_dt, members))

    snapshots.sort(key=lambda item: item[0])
    if not union_stocks:
        raise RuntimeError(
            f"STRICT HISTORICAL S&P 500 FAILURE: 0 constituents across {start_ts.date()} .. {end_ts.date()}."
        )
    sector_map = _load_reference_sector_map(end_ts)
    _log(
        "universe",
        f"Loaded {len(snapshots)} point-in-time S&P 500 snapshot(s) ({init_dt.date()} -> {end_ts.date()}, "
        f"{len(union_stocks)} unique constituents, {sum(1 for t in union_stocks if t in sector_map)} with sector metadata).",
    )
    return sorted(union_stocks), snapshots, sector_map


def _fetch_alphavantage_listing_csv(api_key: str, state: str = "active", date_str: str | None = None) -> pd.DataFrame:
    params: dict[str, str] = {
        "function": "LISTING_STATUS",
        "state": state,
        "apikey": api_key,
    }
    if date_str:
        params["date"] = date_str
    resp = requests.get("https://www.alphavantage.co/query", params=params, timeout=30)
    resp.raise_for_status()
    text = resp.text.strip()
    if text.startswith("{"):
        raise RuntimeError(f"AlphaVantage LISTING_STATUS returned JSON error: {text[:250]}")
    df = pd.read_csv(io.StringIO(text))
    if "symbol" not in df.columns:
        raise RuntimeError("AlphaVantage LISTING_STATUS CSV missing 'symbol' column.")
    if "assetType" in df.columns:
        df = df[df["assetType"].astype(str).str.strip().str.lower() == "stock"]
    return df


def _fetch_alphavantage_historical_stocks(as_of_day: pd.Timestamp, api_key: str) -> list[str]:
    target = to_naive_market_ts(as_of_day)
    df = _fetch_alphavantage_listing_csv(api_key, state="active", date_str=target.strftime("%Y-%m-%d"))
    if "ipoDate" in df.columns:
        ipo = to_naive_market_series(df["ipoDate"])
        df = df[ipo.isna() | (ipo <= target)]
    name_col = "name" if "name" in df.columns else None
    out: set[str] = set()
    for _, row in df.iterrows():
        sym = _normalize_us_symbol(row["symbol"])
        sec_name = str(row.get(name_col, "")) if name_col else ""
        if _is_likely_common_stock(sym, sec_name):
            out.add(sym)
    return sorted(out)


def _fetch_alphavantage_lifecycle(api_key: str) -> list[tuple[str, pd.Timestamp | None, pd.Timestamp | None]]:
    """
    Fetch active + delisted US common stock lifecycle intervals `[ipoDate, delistingDate]`
    using 2 API calls total (works across arbitrarily long date ranges back to 2010).
    """
    frames = [
        _fetch_alphavantage_listing_csv(api_key, state="active"),
        _fetch_alphavantage_listing_csv(api_key, state="delisted"),
    ]
    combined = pd.concat(frames, ignore_index=True)
    ipo_ser = to_naive_market_series(combined["ipoDate"]) if "ipoDate" in combined.columns else pd.Series(pd.NaT, index=combined.index)
    delist_ser = to_naive_market_series(combined["delistingDate"]) if "delistingDate" in combined.columns else pd.Series(pd.NaT, index=combined.index)
    name_col = "name" if "name" in combined.columns else None

    rows: list[tuple[str, pd.Timestamp | None, pd.Timestamp | None]] = []
    for idx, row in combined.iterrows():
        sym = _normalize_us_symbol(row["symbol"])
        sec_name = str(row.get(name_col, "")) if name_col else ""
        if not _is_likely_common_stock(sym, sec_name):
            continue
        ipo_dt = None if pd.isna(ipo_ser.iloc[idx]) else to_naive_market_ts(ipo_ser.iloc[idx])
        delist_dt = None if pd.isna(delist_ser.iloc[idx]) else to_naive_market_ts(delist_ser.iloc[idx])
        rows.append((sym, ipo_dt, delist_dt))
    return rows


_GH_GIT_LOCK = threading.Lock()
_RAW_GH_SEM = threading.Semaphore(2)
_GH_TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})


def _github_cache_dir() -> str:
    d = os.path.join(tempfile.gettempdir(), "breakout_ledger_cache", "github_symbols_v1")
    os.makedirs(d, exist_ok=True)
    return d


def _is_github_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return ("403" in msg and "rate limit" in msg) or ("429" in msg) or ("secondary rate limit" in msg)


def _github_headers(url: str = "") -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "BreakoutLedgerBot/1.0",
    }
    if not url or "api.github.com" in url:
        gh_token = (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()
        if gh_token:
            headers["Authorization"] = f"Bearer {gh_token}"
    return headers


def _github_retry_delay(attempt: int, resp: Any = None) -> float:
    if resp is not None:
        hdrs = getattr(resp, "headers", {}) or {}
        ra = str(hdrs.get("Retry-After", "")).strip()
        if ra:
            try:
                return min(30.0, max(0.5, float(ra)))
            except ValueError:
                pass
    base = min(15.0, 1.0 * (2 ** (attempt - 1)))
    return base + random.uniform(0.0, 0.5)


def _github_get_json(url: str, params: dict[str, Any] | None = None, timeout: int = 30) -> Any:
    last_exc: Exception | None = None
    max_attempts = 6
    is_raw = "raw.githubusercontent.com" in str(url)
    for attempt in range(1, max_attempts + 1):
        try:
            if is_raw:
                with _RAW_GH_SEM:
                    try:
                        resp = requests.get(url, params=params, headers=_github_headers(url), timeout=timeout)
                    except TypeError:
                        resp = requests.get(url, params=params, timeout=timeout)
            else:
                try:
                    resp = requests.get(url, params=params, headers=_github_headers(url), timeout=timeout)
                except TypeError:
                    resp = requests.get(url, params=params, timeout=timeout)
            status = int(getattr(resp, "status_code", 200))
            if status == 403:
                hdrs = getattr(resp, "headers", {}) or {}
                rem = str(hdrs.get("X-RateLimit-Remaining", "")).strip()
                txt = str(getattr(resp, "text", "") or "").lower()
                if rem == "0" or "rate limit" in txt:
                    resp.raise_for_status()
            if status in _GH_TRANSIENT_STATUSES and attempt < max_attempts:
                time.sleep(_github_retry_delay(attempt, resp))
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            last_exc = exc
            resp_obj = getattr(exc, "response", None)
            resp_status = getattr(resp_obj, "status_code", None)
            is_non_transient_4xx = (
                resp_status is not None
                and 400 <= int(resp_status) < 500
                and int(resp_status) != 429
            )
            if _is_github_rate_limit_error(exc) or is_non_transient_4xx or attempt >= max_attempts:
                raise
            time.sleep(_github_retry_delay(attempt, resp_obj))
    assert last_exc is not None
    raise last_exc


def _fetch_github_commits_via_git(
    start_ts: pd.Timestamp | None,
    end_ts: pd.Timestamp,
) -> list[tuple[pd.Timestamp, str]]:
    """
    Zero-API-quota fallback: fetches commit metadata only (`--bare --filter=blob:none`)
    from GitHub Git Smart HTTP (`https://github.com/rreichel3/US-Stock-Symbols.git`),
    which is completely independent of `api.github.com` REST rate limits and yields
    the exact same commit SHAs and committer dates.
    """
    repo_url = f"https://github.com/{US_STOCK_SYMBOLS_REPO}.git"
    repo_dir = os.path.join(_github_cache_dir(), "us_stock_symbols_meta.git")
    git_env = dict(os.environ)
    git_env["GIT_TERMINAL_PROMPT"] = "0"
    end_naive = to_naive_market_ts(end_ts)
    start_naive = to_naive_market_ts(start_ts) if start_ts is not None else None

    with _GH_GIT_LOCK:
        if not os.path.isdir(os.path.join(repo_dir, "objects")):
            os.makedirs(os.path.dirname(repo_dir), exist_ok=True)
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--bare",
                    "--quiet",
                    "--filter=blob:none",
                    "--no-tags",
                    repo_url,
                    repo_dir,
                ],
                check=True,
                env=git_env,
                timeout=90,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        else:
            stamp_path = os.path.join(repo_dir, "FETCH_HEAD")
            ref_path = stamp_path if os.path.exists(stamp_path) else os.path.join(repo_dir, "HEAD")
            age_s = time.time() - os.path.getmtime(ref_path) if os.path.exists(ref_path) else 999999.0
            if age_s > 6.0 * 3600.0:
                try:
                    subprocess.run(
                        [
                            "git",
                            "-C",
                            repo_dir,
                            "fetch",
                            "--quiet",
                            "--filter=blob:none",
                            "--no-tags",
                            "origin",
                            "+refs/heads/*:refs/heads/*",
                        ],
                        check=True,
                        env=git_env,
                        timeout=90,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                    )
                except Exception:
                    pass

        proc = subprocess.run(
            ["git", "-C", repo_dir, "log", "HEAD", "--format=%H %cI"],
            check=True,
            capture_output=True,
            text=True,
            env=git_env,
            timeout=60,
        )

    out: list[tuple[pd.Timestamp, str]] = []
    for line in proc.stdout.splitlines():
        parts = line.strip().split(" ", 1)
        if len(parts) != 2:
            continue
        sha, iso_dt = parts[0].strip(), parts[1].strip()
        if not sha or not iso_dt:
            continue
        try:
            cdt = to_naive_market_ts(iso_dt)
        except Exception:
            continue
        if cdt > end_naive:
            continue
        if start_naive is not None and cdt <= start_naive:
            continue
        out.append((cdt, sha))
    return out


def _is_transient_github_error(exc: Exception) -> bool:
    resp_obj = getattr(exc, "response", None)
    resp_status = getattr(resp_obj, "status_code", None)
    if resp_status is not None and int(resp_status) in _GH_TRANSIENT_STATUSES:
        return True
    msg = str(exc).lower()
    return (
        _is_github_rate_limit_error(exc)
        or "backend.max_conn" in msg
        or "503" in msg
        or "502" in msg
        or "504" in msg
        or "500" in msg
        or "timed out" in msg
        or "timeout" in msg
        or "connection" in msg
    )


def _read_github_file_via_git(commit_sha: str, rel_path: str) -> Any:
    """
    Read the exact immutable JSON file for `(commit_sha, rel_path)` directly via
    Git Smart HTTP (`github.com`), bypassing Fastly `raw.githubusercontent.com`
    `503 Backend.max_conn reached` limits while returning identical bytes.
    """
    sha = str(commit_sha).strip()
    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", sha):
        raise ValueError(f"Invalid commit SHA: {commit_sha!r}")
    repo_url = f"https://github.com/{US_STOCK_SYMBOLS_REPO}.git"
    repo_dir = os.path.join(_github_cache_dir(), "us_stock_symbols_meta.git")
    git_env = dict(os.environ)
    git_env["GIT_TERMINAL_PROMPT"] = "0"

    with _GH_GIT_LOCK:
        if not os.path.isdir(os.path.join(repo_dir, "objects")):
            os.makedirs(os.path.dirname(repo_dir), exist_ok=True)
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--bare",
                    "--quiet",
                    "--filter=blob:none",
                    "--no-tags",
                    repo_url,
                    repo_dir,
                ],
                check=True,
                env=git_env,
                timeout=90,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        proc = subprocess.run(
            ["git", "-C", repo_dir, "show", f"{sha}:{rel_path}"],
            capture_output=True,
            text=True,
            env=git_env,
            timeout=60,
        )
        if proc.returncode != 0:
            subprocess.run(
                [
                    "git",
                    "-C",
                    repo_dir,
                    "fetch",
                    "--quiet",
                    "--filter=blob:none",
                    "--no-tags",
                    "origin",
                    "+refs/heads/*:refs/heads/*",
                ],
                check=True,
                env=git_env,
                timeout=90,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            proc = subprocess.run(
                ["git", "-C", repo_dir, "show", f"{sha}:{rel_path}"],
                check=True,
                capture_output=True,
                text=True,
                env=git_env,
                timeout=60,
            )
    return json.loads(proc.stdout)


def _fetch_github_exchange_snapshot(commit_sha: str, as_of_day: pd.Timestamp) -> tuple[list[str], dict[str, str]]:
    target_year = int(to_naive_market_ts(as_of_day).year)
    use_disk_cache = "PYTEST_CURRENT_TEST" not in os.environ
    cache_path = os.path.join(_github_cache_dir(), f"snap_{commit_sha[:12]}_{target_year}.pkl") if use_disk_cache else ""
    if use_disk_cache and cache_path and os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as fh:
                cached = pickle.load(fh)
            if isinstance(cached, tuple) and len(cached) == 2 and isinstance(cached[0], list) and isinstance(cached[1], dict):
                return cached
        except Exception:
            pass

    stocks: set[str] = set()
    sector_map: dict[str, str] = {}
    for rel_path in US_STOCK_SYMBOLS_EXCHANGE_PATHS:
        raw_url = f"https://raw.githubusercontent.com/{US_STOCK_SYMBOLS_REPO}/{commit_sha}/{rel_path}"
        try:
            entries = _github_get_json(raw_url, timeout=30)
        except Exception as exc:
            if not _is_transient_github_error(exc):
                raise
            _log(
                "universe",
                f"raw.githubusercontent.com transiently failed for {commit_sha[:8]}:{rel_path} "
                f"({type(exc).__name__}: {exc}); reading exact commit blob via git...",
            )
            entries = _read_github_file_via_git(commit_sha, rel_path)
        if not isinstance(entries, list):
            raise RuntimeError(f"Unexpected payload from {raw_url}")
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            raw_sym = str(entry.get("symbol", "")).strip()
            if not raw_sym or "^" in raw_sym:
                continue
            sym = _normalize_us_symbol(raw_sym)
            name = str(entry.get("name", ""))
            ipo_raw = str(entry.get("ipoyear", "")).strip()
            if ipo_raw.isdigit() and int(ipo_raw) > target_year:
                continue
            if not _is_likely_common_stock(sym, name):
                continue
            stocks.add(sym)
            sec = str(entry.get("sector", "")).strip()
            if sec and sec.lower() not in {"", "miscellaneous", "n/a", "none"}:
                sector_map.setdefault(sym, sec)
    result = (sorted(stocks), sector_map)
    if use_disk_cache and cache_path:
        try:
            tmp = f"{cache_path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "wb") as fh:
                pickle.dump(result, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, cache_path)
        except Exception:
            pass
    return result


def _parse_finra_regsho_text(raw_text: str) -> list[str]:
    out: set[str] = set()
    lines = raw_text.splitlines()
    for line in lines[1:]:
        parts = line.split("|")
        if len(parts) < 5:
            continue
        raw_sym = parts[1].strip()
        if not raw_sym:
            continue
        # FINRA encodes preferreds with lowercase 'p', rights 'r', when-issued 'w', warrants '+/WS/WT/W', units '=/U'
        if any(ch.islower() or ch in "^+=" for ch in raw_sym):
            continue
        if raw_sym.endswith(("/WS", "/WT", "/W", "/R", "/U")):
            continue
        sym = _normalize_us_symbol(raw_sym)
        if not sym or not sym.replace("-", "").isalnum():
            continue
        if len(sym) == 5 and sym.isalpha() and sym[-1] in {"W", "R", "U"}:
            continue
        if sym in _FINRA_NON_EQUITY_EXCLUSIONS:
            continue
        if not _is_likely_common_stock(sym):
            continue
        out.add(sym)
    return sorted(out)


def _finra_cache_dir() -> str:
    d = os.path.join(tempfile.gettempdir(), "breakout_ledger_cache", "finra_regsho_v1")
    os.makedirs(d, exist_ok=True)
    return d


def _fetch_finra_regsho_stocks(as_of_day: pd.Timestamp) -> tuple[list[str], pd.Timestamp]:
    """
    Fetch point-in-time US equities traded on or immediately before `as_of_day`
    directly from FINRA's official daily Reg SHO CDN (no API key, no Wayback):
      - >= 2018-08-01: Consolidated NMS (`CNMSshvolYYYYMMDD.txt`)
      - 2009-08-03 .. 2018-07-31: FINRA/Nasdaq + FINRA/NYSE TRFs (`FNSQshvol` + `FNYXshvol`)
    Steps backward up to 10 calendar days ONLY on genuine holiday/weekend 403/404 misses.
    Fails loudly on transient errors or partial TRF downloads so pre-2018 runs never
    silently drop half the market.
    """
    target = to_naive_market_ts(as_of_day)
    if target < FINRA_MIN_DATE:
        raise RuntimeError(
            f"STRICT HISTORICAL UNIVERSE FAILURE: FINRA point-in-time archive starts on "
            f"{FINRA_MIN_DATE.date()} (requested {target.date()})."
        )

    use_disk_cache = (
        "PYTEST_CURRENT_TEST" not in os.environ
        and os.environ.get("BOT_DISABLE_CACHE", "").strip() != "1"
        and target <= (current_market_day() - pd.Timedelta(days=2))
    )
    cache_path = os.path.join(_finra_cache_dir(), f"finra_{target.strftime('%Y%m%d')}.pkl") if use_disk_cache else ""
    if use_disk_cache and cache_path and os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as fh:
                cached = pickle.load(fh)
            if (
                isinstance(cached, tuple)
                and len(cached) == 2
                and isinstance(cached[0], list)
                and cached[0]
            ):
                return cached[0], to_naive_market_ts(cached[1])
        except Exception:
            pass

    headers = {"User-Agent": "BreakoutLedgerBot/1.0"}
    for offset in range(10):
        probe = (target - pd.Timedelta(days=offset)).normalize()
        if probe.weekday() >= 5:
            continue
        ymd = probe.strftime("%Y%m%d")
        prefixes = ["CNMSshvol"] if probe >= FINRA_CNMS_START_DATE else ["FNSQshvol", "FNYXshvol"]
        combined: set[str] = set()
        present_prefixes: list[str] = []
        missing_prefixes: list[str] = []
        transient_errors: list[str] = []
        for pref in prefixes:
            url = f"{FINRA_REGSHO_BASE}/{pref}{ymd}.txt"
            pref_resolved = False
            last_err = ""
            for attempt in range(1, 5):
                try:
                    try:
                        resp = requests.get(url, headers=headers, timeout=25)
                    except TypeError:
                        resp = requests.get(url, timeout=25)
                    status = int(getattr(resp, "status_code", 200))
                    if status in _GH_TRANSIENT_STATUSES:
                        last_err = f"{pref}{ymd}: HTTP {status}"
                        if attempt < 4:
                            time.sleep(min(10.0, 0.8 * (2 ** (attempt - 1))))
                            continue
                        break
                    if status in {403, 404}:
                        missing_prefixes.append(pref)
                        pref_resolved = True
                        break
                    text = getattr(resp, "text", "")
                    if status == 200 and text.startswith("Date|Symbol"):
                        combined.update(_parse_finra_regsho_text(text))
                        present_prefixes.append(pref)
                        pref_resolved = True
                        break
                    last_err = f"{pref}{ymd}: HTTP {status} (unexpected payload)"
                    if attempt < 4:
                        time.sleep(min(10.0, 0.8 * (2 ** (attempt - 1))))
                        continue
                    break
                except requests.RequestException as exc:
                    last_err = f"{pref}{ymd}: {type(exc).__name__}: {exc}"
                    if attempt < 4:
                        time.sleep(min(10.0, 0.8 * (2 ** (attempt - 1))))
                        continue
                    break
            if not pref_resolved:
                transient_errors.append(last_err or f"{pref}{ymd}: unresolved error")

        # Never silently step back over a trading day or keep half of a dual-TRF day
        if transient_errors:
            raise RuntimeError(
                f"STRICT HISTORICAL UNIVERSE FAILURE: Transient FINRA error(s) for {probe.date()} "
                f"({'; '.join(transient_errors)})."
            )
        if present_prefixes and missing_prefixes:
            raise RuntimeError(
                f"STRICT HISTORICAL UNIVERSE FAILURE: Incomplete FINRA dual-TRF snapshot for {probe.date()} "
                f"(present={present_prefixes}, missing={missing_prefixes})."
            )
        if present_prefixes and combined:
            result_list = sorted(combined)
            if offset > 0:
                _log("universe", f"FINRA Reg SHO resolved holiday/weekend {target.date()} -> {probe.date()} ({len(result_list)} equities).")
            if use_disk_cache and cache_path:
                try:
                    tmp_path = f"{cache_path}.{os.getpid()}.{threading.get_ident()}.tmp"
                    with open(tmp_path, "wb") as fh:
                        pickle.dump((result_list, probe), fh, protocol=pickle.HIGHEST_PROTOCOL)
                    os.replace(tmp_path, cache_path)
                except Exception:
                    pass
            return result_list, probe

    raise RuntimeError(
        f"STRICT HISTORICAL UNIVERSE FAILURE: Could not locate FINRA Reg SHO daily file "
        f"within 10 days on/before {target.date()}."
    )


def _find_github_commit_for_date(as_of_day: pd.Timestamp) -> tuple[str, pd.Timestamp]:
    target = to_naive_market_ts(as_of_day)
    api_url = f"https://api.github.com/repos/{US_STOCK_SYMBOLS_REPO}/commits"
    try:
        commits = _github_get_json(
            api_url,
            params={"until": target.strftime("%Y-%m-%d") + "T23:59:59Z", "per_page": "1"},
            timeout=25,
        )
        if not isinstance(commits, list) or not commits:
            raise RuntimeError(
                f"STRICT HISTORICAL UNIVERSE FAILURE: No {US_STOCK_SYMBOLS_REPO} commit found on or before {target.date()}."
            )
        sha = str(commits[0]["sha"])
        commit_dt = to_naive_market_ts(commits[0]["commit"]["committer"]["date"])
        return sha, commit_dt
    except Exception as exc:
        if not _is_github_rate_limit_error(exc):
            raise
        _log("universe", f"GitHub REST API rate-limited on single-date lookup ({target.date()}); switching to zero-quota git metadata...")
        git_commits = _fetch_github_commits_via_git(None, target)
        if not git_commits:
            raise
        commit_dt, sha = max(git_commits, key=lambda x: x[0])
        return sha, commit_dt


def _fetch_github_window_commits(start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> list[tuple[pd.Timestamp, str]]:
    """
    Collect up to 1 commit per month across `(start_ts, end_ts]` from GitHub API,
    automatically falling back to zero-quota treeless `git` metadata if `api.github.com`
    hits a 403/429 rate limit.
    """
    api_url = f"https://api.github.com/repos/{US_STOCK_SYMBOLS_REPO}/commits"
    monthly_commits: dict[str, tuple[pd.Timestamp, str]] = {}
    since_iso = (to_naive_market_ts(start_ts) + pd.Timedelta(days=1)).strftime("%Y-%m-%d") + "T00:00:00Z"
    until_iso = to_naive_market_ts(end_ts).strftime("%Y-%m-%d") + "T23:59:59Z"

    page = 1
    while page <= 40:
        try:
            commits = _github_get_json(
                api_url,
                params={"since": since_iso, "until": until_iso, "per_page": "100", "page": str(page)},
                timeout=25,
            )
        except Exception as exc:
            if _is_github_rate_limit_error(exc):
                _log(
                    "universe",
                    f"GitHub REST API rate-limited on page {page}; fetching full commit history via zero-quota treeless git...",
                )
                try:
                    git_commits = _fetch_github_commits_via_git(start_ts, end_ts)
                    for cdt, sha in git_commits:
                        ym = cdt.strftime("%Y-%m")
                        if ym not in monthly_commits or cdt < monthly_commits[ym][0]:
                            monthly_commits[ym] = (cdt, sha)
                    if monthly_commits:
                        break
                    raise RuntimeError(
                        f"Zero-quota git metadata returned 0 commits for {start_ts.date()} .. {end_ts.date()}."
                    )
                except Exception as git_exc:
                    raise RuntimeError(
                        f"STRICT HISTORICAL UNIVERSE FAILURE: GitHub REST API rate-limited on page {page} "
                        f"and zero-quota git metadata fallback failed ({type(git_exc).__name__}: {git_exc})."
                    ) from git_exc
            raise
        if not isinstance(commits, list) or not commits:
            break
        earliest_on_page: pd.Timestamp | None = None
        for c in commits:
            cdt = to_naive_market_ts(c["commit"]["committer"]["date"])
            if earliest_on_page is None or cdt < earliest_on_page:
                earliest_on_page = cdt
            ym = cdt.strftime("%Y-%m")
            sha = str(c["sha"])
            if ym not in monthly_commits or cdt < monthly_commits[ym][0]:
                monthly_commits[ym] = (cdt, sha)
        if len(commits) < 100 or (earliest_on_page is not None and earliest_on_page <= to_naive_market_ts(start_ts)):
            break
        if page == 1 or page % 5 == 0:
            _log("universe", f"GitHub commits pagination page {page}: collected {len(monthly_commits)} monthly checkpoint(s)...")
        page += 1

    return sorted(monthly_commits.values(), key=lambda x: x[0])


def get_historical_us_universe(as_of_day: pd.Timestamp) -> tuple[list[str], dict[str, str]]:
    """
    Build a true point-in-time ALL-US-Stocks historical universe for `as_of_day`
    with ZERO current-day data, ZERO Finviz, ZERO Wayback Machine, and ZERO
    required API keys:
      - If ALPHAVANTAGE_API_KEY is optionally configured: uses AlphaVantage LISTING_STATUS.
      - Else if as_of_day >= 2021-01-30: uses rreichel3/US-Stock-Symbols point-in-time
        GitHub commits (NASDAQ + NYSE + AMEX common stocks + sectors), falling back to
        official FINRA Reg SHO point-in-time files only if GitHub is unreachable.
      - Else (2009-08-03 .. 2021-01-29): uses official FINRA Reg SHO daily consolidated
        US equity files (`CNMSshvol` / `FNSQshvol` + `FNYXshvol`).
      - Supplements with point-in-time historical S&P 500 constituents (<= as_of_day).
    """
    target = to_naive_market_ts(as_of_day)
    _log("universe", f"Building point-in-time ALL-US-Stocks universe for {target.date()} (zero current data / zero Finviz)...")

    all_us: set[str] = set()
    sector_map: dict[str, str] = {}
    av_key = os.environ.get("ALPHAVANTAGE_API_KEY", "").strip()
    if av_key:
        av_stocks = _fetch_alphavantage_historical_stocks(target, av_key)
        all_us.update(av_stocks)
        _log("universe", f"AlphaVantage historical LISTING_STATUS ({target.date()}) -> {len(av_stocks)} US stocks")
    elif target >= US_STOCK_SYMBOLS_START_DATE:
        try:
            sha, commit_dt = _find_github_commit_for_date(target)
            gh_stocks, gh_sectors = _fetch_github_exchange_snapshot(sha, target)
            all_us.update(gh_stocks)
            sector_map.update(gh_sectors)
            _log(
                "universe",
                f"GitHub {US_STOCK_SYMBOLS_REPO} snapshot ({commit_dt.date()} <= {target.date()}, sha={sha[:8]}) -> "
                f"{len(gh_stocks)} US stocks",
            )
        except Exception as exc:
            allow_finra_fb = os.environ.get("ALLOW_FINRA_FALLBACK", "0").strip().lower() in {"1", "true", "yes", "on"}
            if not _is_github_rate_limit_error(exc) or not allow_finra_fb:
                raise
            _log(
                "universe",
                f"GitHub {US_STOCK_SYMBOLS_REPO} unavailable due to rate limit ({exc}); "
                f"ALLOW_FINRA_FALLBACK=1 -> using official FINRA Reg SHO archive for {target.date()}...",
            )
            finra_stocks, finra_dt = _fetch_finra_regsho_stocks(target)
            all_us.update(finra_stocks)
            _log(
                "universe",
                f"FINRA Reg SHO daily archive ({finra_dt.date()} <= {target.date()}) -> "
                f"{len(finra_stocks)} US equities",
            )
    else:
        finra_stocks, finra_dt = _fetch_finra_regsho_stocks(target)
        all_us.update(finra_stocks)
        _log(
            "universe",
            f"FINRA Reg SHO daily archive ({finra_dt.date()} <= {target.date()}) -> "
            f"{len(finra_stocks)} US equities",
        )

    table = load_historical_sp500_table()
    snap_dt, sp500_tickers = sp500_members_on_date(table, target)
    if sp500_tickers:
        all_us.update(sp500_tickers)
        _log("universe", f"Historical S&P 500 union ({snap_dt.date()}) -> {len(sp500_tickers)} tickers")

    if not all_us:
        raise RuntimeError(
            f"STRICT HISTORICAL UNIVERSE FAILURE: Could not load any point-in-time US stock "
            f"universe for {target.date()} without using current listings."
        )

    tickers = sorted(all_us)
    _log("universe", f"Total point-in-time ALL-US historical universe ({target.date()}): {len(tickers)} symbols")
    return tickers, sector_map


def get_historical_window_snapshots_with_sectors(
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> tuple[list[str], list[tuple[pd.Timestamp, set[str]]], dict[str, str]]:
    """
    Build monthly point-in-time US equity membership snapshots across `[start_ts, end_ts]`
    and retain point-in-time sector metadata returned by GitHub exchange snapshots.
    """
    start_ts = to_naive_market_ts(start_ts)
    end_ts = to_naive_market_ts(end_ts)

    av_key = os.environ.get("ALPHAVANTAGE_API_KEY", "").strip()
    if av_key:
        lifecycle = _fetch_alphavantage_lifecycle(av_key)
        checkpoints = [start_ts]
        probe = (start_ts + pd.offsets.MonthBegin(1)).normalize()
        while probe <= end_ts:
            checkpoints.append(probe)
            probe = (probe + pd.offsets.MonthBegin(1)).normalize()

        sp500_table = load_historical_sp500_table()

        snapshots: list[tuple[pd.Timestamp, set[str]]] = []
        union_stocks: set[str] = set()
        for cp in checkpoints:
            active_cp = {
                sym
                for sym, ipo_dt, delist_dt in lifecycle
                if (ipo_dt is None or ipo_dt <= cp) and (delist_dt is None or delist_dt > cp)
            }
            if sp500_table is not None:
                _, sp_members = sp500_members_on_date(sp500_table, cp)
                active_cp.update(sp_members)
            union_stocks.update(active_cp)
            snapshots.append((cp, active_cp))

        _log("universe", f"AlphaVantage lifecycle built {len(snapshots)} point-in-time monthly snapshots ({len(union_stocks)} total US stocks).")
        return sorted(union_stocks), snapshots, {}

    # Keyless mode: FINRA Reg SHO (< 2021-01-30) + rreichel3/US-Stock-Symbols (>= 2021-01-30)
    _log("universe", f"Building monthly point-in-time snapshots for window {start_ts.date()} .. {end_ts.date()}...")
    base_stocks, base_sectors = get_historical_us_universe(start_ts)
    snapshots = [(start_ts, set(base_stocks))]
    union_stocks = set(base_stocks)
    sector_map: dict[str, str] = dict(base_sectors)

    sp500_table = load_historical_sp500_table()

    # Pre-2021-01-30 monthly checkpoints via FINRA Reg SHO
    probe = (start_ts + pd.offsets.MonthBegin(1)).normalize()
    finra_end = min(end_ts, US_STOCK_SYMBOLS_START_DATE - pd.Timedelta(days=1))
    while probe <= finra_end:
        f_stocks, f_dt = _fetch_finra_regsho_stocks(probe)
        snap_set = set(f_stocks)
        if sp500_table is not None:
            _, sp_members = sp500_members_on_date(sp500_table, f_dt)
            snap_set.update(sp_members)
        if snap_set:
            union_stocks.update(snap_set)
            snapshots.append((probe, snap_set))
            _log("universe", f"FINRA monthly snapshot {probe.date()} (archive {f_dt.date()}): {len(snap_set)} equities")
        probe = (probe + pd.offsets.MonthBegin(1)).normalize()

    # >= 2021-01-30 monthly checkpoints via GitHub commit snapshots (with FINRA Reg SHO point-in-time fallback)
    if end_ts >= US_STOCK_SYMBOLS_START_DATE:
        if start_ts >= US_STOCK_SYMBOLS_START_DATE:
            gh_start = (start_ts + pd.offsets.MonthBegin(1)).normalize() - pd.Timedelta(days=1)
        else:
            gh_start = US_STOCK_SYMBOLS_START_DATE - pd.Timedelta(days=1)
        monthly_commits: list[tuple[pd.Timestamp, str]] | None = None
        try:
            monthly_commits = _fetch_github_window_commits(gh_start, end_ts)
        except Exception as exc:
            allow_finra_fb = os.environ.get("ALLOW_FINRA_FALLBACK", "0").strip().lower() in {"1", "true", "yes", "on"}
            if not _is_github_rate_limit_error(exc) or not allow_finra_fb:
                raise
            _log(
                "universe",
                f"GitHub {US_STOCK_SYMBOLS_REPO} window commits rate-limited ({exc}); "
                f"ALLOW_FINRA_FALLBACK=1 -> falling back to official FINRA Reg SHO monthly archives...",
            )

        if monthly_commits is not None:
            _log("universe", f"Fetching {len(monthly_commits)} monthly GitHub US-Stock-Symbols snapshots...")
            fetched_snaps: list[tuple[pd.Timestamp, str, list[str], dict[str, str]]] = []
            if len(monthly_commits) > 4:
                def _load_one(item: tuple[pd.Timestamp, str]) -> tuple[pd.Timestamp, str, list[str], dict[str, str]]:
                    cdt_i, sha_i = item
                    s_i, sec_i = _fetch_github_exchange_snapshot(sha_i, cdt_i)
                    return cdt_i, sha_i, s_i, sec_i

                with ThreadPoolExecutor(max_workers=2) as pool:
                    fetched_snaps = list(pool.map(_load_one, monthly_commits))
            else:
                for cdt, sha in monthly_commits:
                    gh_stocks, gh_sectors = _fetch_github_exchange_snapshot(sha, cdt)
                    fetched_snaps.append((cdt, sha, gh_stocks, gh_sectors))

            for idx, (cdt, sha, gh_stocks, gh_sectors) in enumerate(fetched_snaps, start=1):
                for sym, sec in gh_sectors.items():
                    sector_map.setdefault(sym, sec)
                snap_set = set(gh_stocks)
                if sp500_table is not None:
                    _, sp_members = sp500_members_on_date(sp500_table, cdt)
                    snap_set.update(sp_members)
                if snap_set:
                    union_stocks.update(snap_set)
                    snapshots.append((cdt, snap_set))
                    if idx == 1 or idx == len(fetched_snaps) or idx % 10 == 0:
                        _log("universe", f"GitHub snapshot {idx}/{len(fetched_snaps)} ({cdt.date()}, sha={sha[:8]}): {len(snap_set)} stocks")
        else:
            finra_probe = (gh_start + pd.Timedelta(days=1)).normalize()
            if finra_probe.day != 1:
                finra_probe = (finra_probe + pd.offsets.MonthBegin(1)).normalize()
            while finra_probe <= end_ts:
                f_stocks, f_dt = _fetch_finra_regsho_stocks(finra_probe)
                snap_set = set(f_stocks)
                if sp500_table is not None:
                    _, sp_members = sp500_members_on_date(sp500_table, f_dt)
                    snap_set.update(sp_members)
                if snap_set:
                    union_stocks.update(snap_set)
                    snapshots.append((finra_probe, snap_set))
                    _log("universe", f"FINRA monthly snapshot {finra_probe.date()} (archive {f_dt.date()}): {len(snap_set)} equities")
                finra_probe = (finra_probe + pd.offsets.MonthBegin(1)).normalize()

    if len(sector_map) < len(union_stocks) // 2:
        for sym, sec in _load_reference_sector_map(end_ts).items():
            sector_map.setdefault(sym, sec)

    snapshots.sort(key=lambda x: x[0])
    _log(
        "universe",
        f"Completed {len(snapshots)} point-in-time snapshots ({len(union_stocks)} unique US symbols, "
        f"{len(sector_map)} with sector metadata).",
    )
    return sorted(union_stocks), snapshots, sector_map


def get_historical_window_snapshots(
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> tuple[list[str], list[tuple[pd.Timestamp, set[str]]]]:
    """
    Build monthly point-in-time US equity membership snapshots across `[start_ts, end_ts]`
    so multi-month simulations never evaluate future IPOs before their actual listing date.
    """
    tickers, snapshots, _ = get_historical_window_snapshots_with_sectors(start_ts, end_ts)
    return tickers, snapshots


def get_universe(cfg: ScannerConfig, as_of_day: pd.Timestamp | None = None) -> tuple[list[str], dict[str, str]]:
    """
    - Historical/test mode (as_of_day provided): Point-in-time archived ALL US
      stocks on/before `as_of_day` (NEVER uses current listings or Finviz).
    - Live mode (as_of_day is None): STRICT Finviz + official NASDAQ/NYSE
      validation. ZERO fallback. Any failure raises immediately.
    """
    if as_of_day is not None:
        tickers, sector_map = get_historical_us_universe(as_of_day)
        if cfg.max_tickers:
            tickers = tickers[: cfg.max_tickers]
        return tickers, sector_map

    filters = {
        "Average Volume": cfg.finviz_min_avg_vol,
        "Price": cfg.finviz_min_price,
        "Country": "USA",
    }
    if cfg.finviz_min_market_cap:
        filters["Market Cap."] = cfg.finviz_min_market_cap
    if cfg.finviz_trend_filter != "off":
        filters["200-Day Simple Moving Average"] = "Price above SMA200"

    _log("universe", f"Querying Finviz (strict mode, no fallback): {filters}")
    try:
        from finvizfinance.screener.overview import Overview

        overview = Overview()
        overview.set_filter(filters_dict=filters)
        df = overview.screener_view()
    except Exception as exc:
        raise RuntimeError(f"STRICT UNIVERSE FAILURE: Finviz query failed ({type(exc).__name__}: {exc})") from exc

    if df is None or df.empty or "Ticker" not in df.columns:
        raise RuntimeError("STRICT UNIVERSE FAILURE: Finviz screener returned no valid rows.")

    _log("universe", f"Finviz returned {len(df)} raw rows; fetching official NASDAQ/NYSE symbol directory for validation...")
    sector_map: dict[str, str] = {}
    if "Sector" in df.columns:
        for _, row in df[["Ticker", "Sector"]].dropna().iterrows():
            tk = _normalize_us_symbol(row["Ticker"])
            sector_map[tk] = str(row["Sector"]).strip()

    raw_tickers = [_normalize_us_symbol(tk) for tk in df["Ticker"].dropna().tolist()]
    official = get_official_symbol_set()
    _log("universe", f"Official NASDAQ/NYSE directory loaded ({len(official)} symbols); validating tickers...")
    clean = sanitize_and_validate(raw_tickers, official)
    if not clean:
        raise RuntimeError("STRICT UNIVERSE FAILURE: 0 tickers survived official NASDAQ/NYSE validation.")

    if cfg.max_tickers:
        clean = clean[: cfg.max_tickers]
    _log("universe", f"Validated {len(clean)} Finviz tickers.")
    return clean, sector_map


# ============================================================================
# Market Data Fetching & Bar Resampling
# ============================================================================
_OHLCV_FIELDS = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}


def _flatten_single_ticker_columns(data: pd.DataFrame) -> pd.DataFrame:
    if isinstance(data.columns, pd.MultiIndex):
        data = data.copy()
        level0 = set(data.columns.get_level_values(0))
        level_last = set(data.columns.get_level_values(-1))
        if level0 & _OHLCV_FIELDS:
            data.columns = data.columns.get_level_values(0)
        elif level_last & _OHLCV_FIELDS:
            data.columns = data.columns.get_level_values(-1)
        else:
            data.columns = [c[-1] if isinstance(c, tuple) else c for c in data.columns]
    return data





def drop_unfinished_bar(sub: pd.DataFrame, is_backtest: bool) -> pd.DataFrame:
    if is_backtest or sub.empty:
        return sub
    now = pd.Timestamp.now(tz="America/New_York")
    today = now.normalize().tz_localize(None)
    if now.weekday() < 5 and now.time() < dtime(16, 5) and sub["Date"].iloc[-1] == today:
        return sub.iloc[:-1]
    return sub


def to_weekly_bars(sub: pd.DataFrame) -> pd.DataFrame:
    work = sub.copy()
    work["Date"] = to_naive_market_series(work["Date"])
    work = work.dropna(subset=["Date"]).sort_values("Date").drop_duplicates("Date", keep="last").set_index("Date")
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    wk = work.resample("W-FRI", label="right", closed="right").agg(agg)
    wk = wk.dropna(subset=["Open", "High", "Low", "Close"])
    return wk.reset_index()


def drop_unfinished_weekly(wk: pd.DataFrame, is_backtest: bool) -> pd.DataFrame:
    if is_backtest or wk.empty:
        return wk
    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    friday_close = to_naive_market_ts(wk["Date"].iloc[-1]) + pd.Timedelta(hours=16, minutes=5)
    if now < friday_close:
        return wk.iloc[:-1]
    return wk


def finalize_bars(sub: pd.DataFrame, cfg: ScannerConfig, is_backtest: bool) -> pd.DataFrame:
    if cfg.is_weekly:
        return drop_unfinished_weekly(to_weekly_bars(sub), is_backtest=is_backtest)
    return drop_unfinished_bar(sub, is_backtest=is_backtest)


_YF_TICKER_PREFIX_RE = re.compile(r"\$[A-Za-z0-9.\-^]+=?\s*:\s*")
_TRANSIENT_YF_RE = re.compile(
    r"(?:"
    r"rate\s*limit|"
    r"too\s+many\s+requests|"
    r"yfratelimiterror|"
    r"\b(?:429|401|502|503|504)\b|"
    r"timed?\s*out|"
    r"timeout|"
    r"connection(?:error|reset|aborted|refused|\s+pool|\s+closed|\s+lost|\s+error|\s+reset|\s+timed)|"
    r"temporarily\s+unavailable|"
    r"jsondecodeerror|"
    r"expecting\s+value|"
    r"invalid\s+cookie|"
    r"\bcrumb\b|"
    r"\bunauthorized\b|"
    r"reset\s+by\s+peer|"
    r"database\s+is\s+(?:locked|busy)|"
    r"operationalerror|"
    r"\bssl(?:error|_error|eofexception|eof|[:\s]+(?:error|cert|handshake|timeout|connection|protocol|module|version))|\bsslexception\b"
    r")",
    re.IGNORECASE,
)


def _is_transient_yf_message(msg: str) -> bool:
    cleaned = _YF_TICKER_PREFIX_RE.sub("", str(msg or ""))
    return bool(_TRANSIENT_YF_RE.search(cleaned))


def _is_definitive_unavailable_yf_message(msg: str) -> bool:
    low = str(msg or "").lower()
    return (
        "possibly delisted" in low
        or "no price data" in low
        or "no timezone found" in low
        or "symbol may be delisted" in low
    )


def _is_sqlite_lock_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "database is locked" in msg or "database is busy" in msg


def _history_daily(symbol: str, start: str, end: str, auto_adjust: bool) -> pd.DataFrame:
    """Thread-safe daily OHLCV fetch with jittered retry on yfinance SQLite cache locks."""
    max_lock_attempts = 6
    for attempt in range(max_lock_attempts):
        try:
            try:
                return yf.Ticker(symbol).history(
                    interval="1d",
                    start=start,
                    end=end,
                    auto_adjust=auto_adjust,
                    actions=True,
                )
            except (AttributeError, TypeError, KeyError):
                return yf.download(
                    symbol,
                    interval="1d",
                    start=start,
                    end=end,
                    progress=False,
                    auto_adjust=auto_adjust,
                    actions=True,
                    threads=False,
                )
        except Exception as exc:
            if not _is_sqlite_lock_error(exc) or attempt + 1 >= max_lock_attempts:
                raise
            time.sleep(0.2 * (2 ** attempt) + random.uniform(0.05, 0.35))
    raise RuntimeError(f"Unreachable retry loop exit for '{symbol}'.")


_SINGLE_INFLIGHT_LOCK = threading.Lock()
_SINGLE_INFLIGHT: dict[tuple[str, str, str, bool], dict[str, Any]] = {}


def fetch_single_symbol_daily(
    symbol: str,
    as_of_day: pd.Timestamp,
    lookback_days: int = 3000,
    auto_adjust: bool = False,
) -> pd.DataFrame:
    target_day = to_naive_market_ts(as_of_day)
    start = (target_day - timedelta(days=lookback_days * 2)).strftime("%Y-%m-%d")
    end = (target_day + timedelta(days=1)).strftime("%Y-%m-%d")
    key = (str(symbol).upper().strip(), start, end, bool(auto_adjust))

    with _SINGLE_INFLIGHT_LOCK:
        existing = _SINGLE_INFLIGHT.get(key)
        if existing is not None:
            inflight = existing
            is_leader = False
        else:
            inflight = {"event": threading.Event(), "data": None, "error": None}
            _SINGLE_INFLIGHT[key] = inflight
            is_leader = True

    if not is_leader:
        inflight["event"].wait()
        if inflight["error"] is not None:
            raise inflight["error"]
        return inflight["data"].copy()

    try:
        data = _history_daily(symbol, start=start, end=end, auto_adjust=auto_adjust)
        if data is None or data.empty:
            raise RuntimeError(f"yfinance returned no data for '{symbol}'.")
        data = _flatten_single_ticker_columns(data).dropna(how="all").reset_index()
        data = data.rename(columns={data.columns[0]: "Date"})
        data["Date"] = to_naive_market_series(data["Date"])
        req_cols = [c for c in ("Date", "Open", "High", "Low", "Close") if c in data.columns]
        data = data.dropna(subset=req_cols)
        data = data[data["Date"] <= target_day].sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
        if data.empty:
            raise RuntimeError(f"No rows for '{symbol}' on or before {target_day.date()}.")
        inflight["data"] = data
        return data.copy()
    except Exception as exc:
        inflight["error"] = exc
        raise
    finally:
        with _SINGLE_INFLIGHT_LOCK:
            if _SINGLE_INFLIGHT.get(key) is inflight:
                _SINGLE_INFLIGHT.pop(key, None)
        inflight["event"].set()


def _clear_yf_thread_errors() -> None:
    errs = getattr(_YF_THREAD_LOCAL, "errors", None)
    if errs is not None:
        errs.clear()


def _pop_yf_thread_errors() -> list[str]:
    errs = getattr(_YF_THREAD_LOCAL, "errors", None)
    if not errs:
        return []
    out = list(errs)
    errs.clear()
    return out


def _download_one_daily_raw(
    ticker: str,
    start: str,
    end: str,
    cfg: ScannerConfig,
) -> tuple[str, pd.DataFrame | None, str | None]:
    last_error: str | None = None
    for attempt in range(1, cfg.yf_retries + 1):
        _clear_yf_thread_errors()
        try:
            data = _history_daily(
                ticker,
                start=start,
                end=end,
                auto_adjust=cfg.use_adjusted_data,
            )
            captured = _pop_yf_thread_errors()
            if data is None or data.empty:
                transient_logs = [m for m in captured if _is_transient_yf_message(m)]
                if transient_logs:
                    last_error = f"YFinanceLogError: {transient_logs[-1][:240]}"
                    if attempt >= cfg.yf_retries:
                        break
                    rate_limited = any(
                        k in transient_logs[-1].lower()
                        for k in ("rate limit", "too many requests", "429", "yfratelimiterror")
                    )
                    base_sleep = (
                        cfg.yf_backoff_seconds * (2 ** (attempt - 1))
                        if rate_limited
                        else max(1.0, cfg.yf_backoff_seconds / 2) * attempt
                    )
                    time.sleep(base_sleep + random.uniform(0.0, 0.75))
                    continue
                return ticker, None, None
            sub = _flatten_single_ticker_columns(data).dropna(how="all").reset_index()
            sub = sub.rename(columns={sub.columns[0]: "Date"})
            sub["Date"] = to_naive_market_series(sub["Date"])
            req_cols = [c for c in ("Date", "Open", "High", "Low", "Close") if c in sub.columns]
            sub = sub.dropna(subset=req_cols)
            end_inclusive = to_naive_market_ts(end) - pd.Timedelta(days=1)
            sub = sub[sub["Date"] <= end_inclusive].sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
            if sub.empty:
                return ticker, None, None
            return ticker, sub, None
        except Exception as exc:
            _pop_yf_thread_errors()
            msg = str(exc)
            last_error = f"{type(exc).__name__}: {msg}"
            if _is_definitive_unavailable_yf_message(msg) and not _is_transient_yf_message(msg):
                return ticker, None, None
            rate_limited = any(k in msg.lower() for k in ("rate limit", "too many requests", "429", "yfratelimiterror"))
            transient = _is_transient_yf_message(msg)
            if not transient or attempt >= cfg.yf_retries:
                break
            sleep_s = cfg.yf_backoff_seconds * (2 ** (attempt - 1)) if rate_limited else max(1.0, cfg.yf_backoff_seconds / 2) * attempt
            time.sleep(sleep_s + random.uniform(0.0, 0.75))
    return ticker, None, last_error


class _YfThreadErrorCapture(logging.Handler):
    """Captures yfinance logger errors per worker thread without printing spam."""

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno < logging.ERROR:
            return
        try:
            msg = self.format(record)
        except Exception:
            msg = str(record.getMessage())
        errs = getattr(_YF_THREAD_LOCAL, "errors", None)
        if errs is None:
            errs = []
            _YF_THREAD_LOCAL.errors = errs
        if len(errs) < 20:
            errs.append(msg)


_YF_THREAD_LOCAL = threading.local()
_YF_CAPTURE_HANDLER = _YfThreadErrorCapture()
_YF_LOG_LOCK = threading.Lock()
_YF_LOG_ACTIVE = 0
_YF_LOG_PREV_LEVEL: int | None = None
_YF_LOG_PREV_PROPAGATE: bool | None = None

_BATCH_INFLIGHT_LOCK = threading.Lock()
_BATCH_INFLIGHT: dict[str, dict[str, Any]] = {}


def _enter_yf_quiet() -> None:
    global _YF_LOG_ACTIVE, _YF_LOG_PREV_LEVEL, _YF_LOG_PREV_PROPAGATE
    with _YF_LOG_LOCK:
        yf_logger = logging.getLogger("yfinance")
        if _YF_LOG_ACTIVE == 0:
            _YF_LOG_PREV_LEVEL = yf_logger.level
            _YF_LOG_PREV_PROPAGATE = yf_logger.propagate
            yf_logger.setLevel(logging.ERROR)
            yf_logger.propagate = False
            if _YF_CAPTURE_HANDLER not in yf_logger.handlers:
                yf_logger.addHandler(_YF_CAPTURE_HANDLER)
        _YF_LOG_ACTIVE += 1


def _exit_yf_quiet() -> None:
    global _YF_LOG_ACTIVE, _YF_LOG_PREV_LEVEL, _YF_LOG_PREV_PROPAGATE
    with _YF_LOG_LOCK:
        _YF_LOG_ACTIVE = max(0, _YF_LOG_ACTIVE - 1)
        if _YF_LOG_ACTIVE == 0:
            yf_logger = logging.getLogger("yfinance")
            if _YF_CAPTURE_HANDLER in yf_logger.handlers:
                yf_logger.removeHandler(_YF_CAPTURE_HANDLER)
            if _YF_LOG_PREV_LEVEL is not None:
                yf_logger.setLevel(_YF_LOG_PREV_LEVEL)
                _YF_LOG_PREV_LEVEL = None
            if _YF_LOG_PREV_PROPAGATE is not None:
                yf_logger.propagate = _YF_LOG_PREV_PROPAGATE
                _YF_LOG_PREV_PROPAGATE = None


def _backtest_cache_path(cache_key: str) -> str:
    cache_dir = os.path.join(tempfile.gettempdir(), "breakout_ledger_cache")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"{cache_key}.pkl")


def fetch_daily_raw_batch(
    tickers: list[str],
    as_of_day: pd.Timestamp,
    cfg: BaseStrategyConfig,
    extra_calendar_days: int = 0,
    label: str = "symbols",
    use_cache: bool = False,
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    target_day = to_naive_market_ts(as_of_day)
    total_days_needed = (
        max(
            getattr(cfg, "history_calendar_days", 3000),
            getattr(cfg, "atr_length", 0)
            + getattr(cfg, "base_length", 0) * 3
            + getattr(cfg, "calibration_len", 0)
            + 50,
        )
        + extra_calendar_days
    )
    start = (target_day - timedelta(days=total_days_needed * 2)).strftime("%Y-%m-%d")
    end = (target_day + timedelta(days=1)).strftime("%Y-%m-%d")

    key_payload = f"v2|{start}|{end}|{bool(cfg.use_adjusted_data)}|{','.join(sorted(tickers))}"
    cache_key = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:24]
    cache_enabled = use_cache and os.environ.get("BOT_DISABLE_CACHE", "").strip() != "1"
    cache_path = _backtest_cache_path(f"ohlcv_{cache_key}") if cache_enabled else ""

    tickers = sorted(tickers)
    if cache_enabled and os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as fh:
                cached = pickle.load(fh)
            if isinstance(cached, dict) and cached:
                _log("data", f"Loaded cached historical OHLCV for {len(cached)}/{len(tickers)} {label} ({cache_path}).")
                return {k: cached[k].copy() for k in sorted(cached)}
        except Exception:
            pass

    inflight_entry: dict[str, Any] | None = None
    is_leader = True
    with _BATCH_INFLIGHT_LOCK:
        existing = _BATCH_INFLIGHT.get(cache_key)
        if existing is not None:
            inflight_entry = existing
            is_leader = False
        else:
            inflight_entry = {"event": threading.Event(), "data": None, "error": None}
            _BATCH_INFLIGHT[cache_key] = inflight_entry

    if not is_leader:
        _log("data", f"Waiting for in-flight {label} download ({len(tickers)} symbols) already running in parallel...")
        inflight_entry["event"].wait()
        if inflight_entry["error"] is not None:
            raise inflight_entry["error"]
        shared = inflight_entry["data"] or {}
        _log("data", f"Reused {len(shared)}/{len(tickers)} {label} from parallel download.")
        return {k: shared[k].copy() for k in sorted(shared)}

    try:
        total = len(tickers)
        _log(
            "data",
            f"Starting OHLCV download for {total} {label} ({start} -> {end}, "
            f"batch={cfg.yf_batch_size}, workers={cfg.yf_max_workers})...",
        )
        t0 = time.monotonic()
        progress_step = max(25, min(200, total // 10)) if total > 25 else max(1, total)

        failed: dict[str, str] = {}
        completed = 0
        _enter_yf_quiet()
        try:
            with ThreadPoolExecutor(max_workers=cfg.yf_max_workers) as pool:
                for i in range(0, total, cfg.yf_batch_size):
                    chunk = tickers[i:i + cfg.yf_batch_size]
                    futures = {pool.submit(_download_one_daily_raw, t, start, end, cfg): t for t in chunk}
                    for future in as_completed(futures):
                        tk, sub, err = future.result()
                        completed += 1
                        if sub is not None and not sub.empty:
                            out[tk] = sub
                        elif err:
                            failed[tk] = err
                        if total > 15 and (completed % progress_step == 0 or completed == total):
                            pct = (completed / total) * 100.0
                            elapsed = max(0.01, time.monotonic() - t0)
                            rate = completed / elapsed
                            eta = (total - completed) / rate if rate > 0 else 0.0
                            unavail = completed - len(out) - len(failed)
                            _log(
                                "data",
                                f"{label}: {completed}/{total} ({pct:.0f}%) | ok={len(out)} "
                                f"unavail={unavail} err={len(failed)} | {rate:.1f} sym/s | "
                                f"{elapsed:.1f}s elapsed (~{eta:.0f}s left)",
                            )
                    if cfg.request_sleep > 0:
                        time.sleep(cfg.request_sleep)
        finally:
            _exit_yf_quiet()

        # Progressive retry passes: reduced concurrency (3 workers), then sequential (1 worker)
        retry_schedule = (
            (min(3, max(1, cfg.yf_max_workers)), 3.0),
            (1, 8.0),
        )
        for pass_idx, (retry_workers, pause_s) in enumerate(retry_schedule, start=1):
            if not failed or len(failed) > total * 0.5:
                break
            retry_list = sorted(failed.keys())
            _log(
                "data",
                f"Retry pass {pass_idx}/{len(retry_schedule)}: {len(retry_list)} transiently failed {label} "
                f"(workers={retry_workers}, pause={pause_s:.0f}s)...",
            )
            time.sleep(pause_s)
            still_failed: dict[str, str] = {}
            _enter_yf_quiet()
            try:
                with ThreadPoolExecutor(max_workers=retry_workers) as retry_pool:
                    retry_futs = {
                        retry_pool.submit(_download_one_daily_raw, t, start, end, cfg): t
                        for t in retry_list
                    }
                    for future in as_completed(retry_futs):
                        tk, sub, err = future.result()
                        if sub is not None and not sub.empty:
                            out[tk] = sub
                        elif err:
                            still_failed[tk] = err
            finally:
                _exit_yf_quiet()
            recovered = len(retry_list) - len(still_failed)
            _log("data", f"Retry pass {pass_idx} recovered {recovered}/{len(retry_list)} {label} ({len(still_failed)} still failed).")
            failed = still_failed

        out = {k: out[k] for k in sorted(out)}
        elapsed_total = time.monotonic() - t0
        _log(
            "data",
            f"Downloaded historical OHLCV for {len(out)}/{total} {label} "
            f"({total - len(out) - len(failed)} delisted/unavailable on Yahoo, {len(failed)} errors) in {elapsed_total:.1f}s.",
        )
        if not out:
            raise RuntimeError(f"DATA FETCH FAILURE: 0 of {total} {label} returned usable market data.")
        strict_env = os.environ.get("BOT_STRICT_DOWNLOADS", "1").strip().lower() in {"1", "true", "yes", "on"}
        if len(failed) > total * 0.5 or (failed and use_cache and strict_env):
            sample = sorted(failed.items())[:5]
            raise RuntimeError(
                f"DATA FETCH FAILURE: {len(failed)}/{total} {label} failed download after retries "
                f"(sample: {sample}). Aborting to prevent non-deterministic results."
            )
        if failed:
            sample = sorted(failed.items())[:5]
            _log(
                "data",
                f"WARNING: Skipping disk cache because {len(failed)}/{total} {label} failed download "
                f"(sample: {sample}). Results may differ between runs.",
            )
        elif cache_enabled and cache_path:
            try:
                tmp_path = f"{cache_path}.{os.getpid()}.{threading.get_ident()}.tmp"
                with open(tmp_path, "wb") as fh:
                    pickle.dump(out, fh, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp_path, cache_path)
                _log("data", f"Cached historical OHLCV snapshot -> {cache_path}")
            except Exception as cache_exc:
                _log("data", f"Cache write warning (non-fatal): {cache_exc}")

        inflight_entry["data"] = out
        return {k: out[k].copy() for k in sorted(out)}
    except Exception as exc:
        inflight_entry["error"] = exc
        raise
    finally:
        with _BATCH_INFLIGHT_LOCK:
            if _BATCH_INFLIGHT.get(cache_key) is inflight_entry:
                _BATCH_INFLIGHT.pop(cache_key, None)
        inflight_entry["event"].set()

