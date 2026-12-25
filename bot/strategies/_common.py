"""Shared causal vectorized technical indicators and universe helpers for legendary trader strategies."""

from __future__ import annotations

import math
import os

import numpy as np

NON_EQUITY_EXCLUSIONS = frozenset({
    "BIL", "SHY", "SGOV", "SHV", "VGSH", "IEI", "IEF", "TLT", "TLH", "EDV", "ZROZ",
    "TMF", "TMV", "TBT", "TYD", "TYO", "UST", "TBIL", "USFR", "TFLO", "GOVT",
    "AGG", "BND", "BNDX", "LQD", "HYG", "JNK", "SJNK", "USHY", "SHYG", "EMB",
    "TIP", "SCHP", "MINT", "JPST", "NEAR", "MUB", "SUB", "VTEB", "TFI", "HYD",
    "FLOT", "VCIT", "VCSH", "BSV", "BIV", "BLV", "VGLT", "VGIT", "SRLN", "BKLN",
    "SCHO", "SCHR", "SCHZ", "SPAB", "SPTI", "SPTL", "SPTS", "IGSB", "IGIB", "IGLB",
    "BWX", "VWOB", "PCY", "CWB", "PFF", "PFFD", "PGX", "PZA",
    "SPY", "IVV", "VOO", "SPLG", "QQQ", "QQQM", "ONEQ", "DIA", "IWM", "VTWO",
    "IWB", "IWF", "IWD", "IJH", "MDY", "IJR", "VTI", "VXUS", "VEA", "VWO",
    "EFA", "EEM", "IEFA", "IEMG", "FXI", "KWEB", "EWJ", "EWZ", "EWG", "EWU",
    "EIDO", "THD", "EWQ", "EWW", "EWP", "EWI", "EWC", "EWA", "EWH", "EWT", "EWY",
    "INDA", "MCHI", "ASHR", "RSX", "GREK", "ARGT", "ECH", "TUR", "EPHE", "VNM",
    "ILF", "FEZ", "EZU", "VGK", "SCZ", "ACWI", "VT",
    "HDV", "SCHD", "VYM", "DVY", "SDY", "NOBL", "USMV", "MTUM", "QUAL", "VLUE",
    "SPLV", "RSP", "SPYD", "SPHD", "DGRO", "VIG", "JEPI", "JEPQ", "QYLD", "XYLD", "RYLD",
    "XLE", "XLF", "XLK", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB", "XLRE", "XLC", "VNQ",
    "SMH", "SOXX", "XBI", "IBB", "XOP", "OIH", "XHB", "ITB", "XRT", "KRE", "KBE",
    "ARKK", "ARKW", "ARKG", "ARKF", "ARKQ",
    "TQQQ", "SQQQ", "QLD", "QID", "PSQ", "UPRO", "SPXL", "SPXU", "SPXS",
    "SSO", "SDS", "SH", "UDOW", "SDOW", "DOG", "DXD", "TNA", "TZA", "UWM",
    "TWM", "RWM", "SOXL", "SOXS", "LABU", "LABD", "FAS", "FAZ", "ERX", "ERY",
    "NUGT", "DUST", "JNUG", "JDST", "UVXY", "SVXY", "VXX", "VIXY", "VIXM", "SVIX", "UVIX",
    "SCO", "UCO", "DUG", "DIG", "YANG", "YINN", "BIS", "BIB", "EUO", "ULE",
    "EDC", "EDZ", "INDL", "BRZU", "BZQ", "CURE", "DRV", "TECL", "TECS", "DPST",
    "DRN", "NAIL", "GUSH", "DRIP", "GASL", "GASX", "YCS", "ZSL", "AGQ", "UGL", "KMLM",
    "GLD", "IAU", "SLV", "GDX", "GDXJ", "USO", "UNG", "BOIL", "KOLD", "DBA",
    "DBC", "PDBC", "BNO", "CORN", "WEAT", "SOYB", "CPER",
    "UUP", "UDN", "FXE", "FXY", "FXB", "FXC", "FXA", "FXF",
    "GBTC", "ETHE", "IBIT", "FBTC", "BITO",
    # Closed-end bond/income/country funds commonly lacking ETF flags in Reg SHO archives
    "PHK", "CAF", "NVG", "NEA", "NAD", "PDI", "PTY", "GOF", "UTG", "UTF", "DNP",
    "BST", "EOS", "EOI", "ETO", "ETV", "ETG", "ETJ", "EXG", "ETW", "RQI", "RNP",
    "EVT", "THQ", "THW", "HQH", "HQL", "CRF", "CLM", "OXLC", "ECC",
    # Additional ETFs/ETNs/CEFs/inverse/leveraged/preferreds caught leaking from Reg SHO archives
    "BBN", "DGP", "EZA", "FDL", "FXN", "FXP", "GGN", "GXC", "IDX", "ITM",
    "PEY", "SCHH", "SGOL", "SLMBP", "TBF", "URE",
})


def rolling_mean(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    if window <= 0 or n < window:
        return out
    cs = np.empty(n + 1, dtype=float)
    cs[0] = 0.0
    np.cumsum(arr, out=cs[1:])
    out[window - 1:] = (cs[window:] - cs[:-window]) / float(window)
    return out


def rolling_median(arr: np.ndarray, window: int) -> np.ndarray:
    import pandas as pd

    if window <= 0 or len(arr) < window:
        return np.full(len(arr), np.nan, dtype=float)
    return pd.Series(arr).rolling(window, min_periods=window).median().to_numpy(dtype=float)


def shifted_arr(arr: np.ndarray, lag: int) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=float)
    if len(arr) > lag and lag > 0:
        out[lag:] = arr[:-lag]
    elif lag == 0:
        out[:] = arr
    return out


def shifted_ret(closes: np.ndarray, lag: int) -> np.ndarray:
    n = len(closes)
    out = np.full(n, np.nan, dtype=float)
    if n <= lag or lag <= 0:
        return out
    base = closes[:-lag]
    cur = closes[lag:]
    valid = np.isfinite(base) & np.isfinite(cur) & (base > 0)
    res = np.full(n - lag, np.nan, dtype=float)
    res[valid] = (cur[valid] / base[valid]) - 1.0
    out[lag:] = res
    return out


def true_range(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray) -> np.ndarray:
    n = len(closes)
    tr = np.empty(n, dtype=float)
    if n == 0:
        return tr
    tr[0] = max(0.0, float(highs[0] - lows[0]))
    if n > 1:
        tr[1:] = np.maximum(
            highs[1:] - lows[1:],
            np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1])),
        )
    return tr


def wilder_rsi(closes: np.ndarray, period: int = 2) -> np.ndarray:
    """Exact Wilder smoothed RSI."""
    n = len(closes)
    out = np.full(n, np.nan, dtype=float)
    if n <= period or period <= 0:
        return out
    deltas = np.diff(closes)
    gains = np.where(deltas > 0.0, deltas, 0.0)
    losses = np.where(deltas < 0.0, -deltas, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))
    out[period] = 100.0 if avg_loss == 0.0 else 100.0 - (100.0 / (1.0 + (avg_gain / avg_loss)))

    alpha = 1.0 / float(period)
    one_m = 1.0 - alpha
    for i in range(period, len(deltas)):
        avg_gain = one_m * avg_gain + alpha * float(gains[i])
        avg_loss = one_m * avg_loss + alpha * float(losses[i])
        if avg_loss == 0.0:
            out[i + 1] = 100.0
        elif avg_gain == 0.0:
            out[i + 1] = 0.0
        else:
            rs = avg_gain / avg_loss
            out[i + 1] = 100.0 - (100.0 / (1.0 + rs))
    return out


def spy_sma_regime_ok(
    dates_d: np.ndarray | None,
    closes: np.ndarray | None,
    target_day_i64: int,
    sma_windows: tuple[int, ...] = (50, 200),
) -> bool:
    """Check that SPY Close holds above every requested SMA (only when history is long enough)."""
    if dates_d is None or closes is None or len(closes) == 0:
        return True
    end_idx = int(np.searchsorted(dates_d, target_day_i64, side="right")) - 1
    if end_idx < 0:
        return True
    c_now = float(closes[end_idx])
    if not np.isfinite(c_now) or c_now <= 0:
        return True
    for win in sma_windows:
        if end_idx + 1 >= win:
            sma = float(np.mean(closes[end_idx - win + 1:end_idx + 1]))
            if c_now < sma:
                return False
    return True


def spy_return_at(
    dates_d: np.ndarray | None,
    closes: np.ndarray | None,
    target_day_i64: int,
    lookback: int,
) -> float | None:
    if dates_d is None or closes is None or len(closes) <= lookback:
        return None
    end_idx = int(np.searchsorted(dates_d, target_day_i64, side="right")) - 1
    if end_idx < lookback:
        return None
    base = float(closes[end_idx - lookback])
    cur = float(closes[end_idx])
    if not np.isfinite(base) or not np.isfinite(cur) or base <= 0:
        return None
    return (cur / base) - 1.0


def extract_split_events(dates_d: np.ndarray, splits_arr: np.ndarray | None) -> list[tuple[int, float]]:
    """Extract `(day_i64, split_ratio)` events from a bar history for SEC share alignment."""
    if splits_arr is None or len(splits_arr) == 0:
        return []
    events: list[tuple[int, float]] = []
    n = min(len(dates_d), len(splits_arr))
    for i in range(n):
        ratio = float(splits_arr[i])
        if np.isfinite(ratio) and ratio > 0.0 and abs(ratio - 1.0) > 1e-6:
            events.append((int(dates_d[i]), ratio))
    return events


def split_mult_after(split_events: list[tuple[int, float]], cutoff_day_i64: int) -> float:
    """Cumulative split factor strictly after `cutoff_day_i64` to align SEC shares to split-adjusted prices."""
    mult = 1.0
    for s_day, ratio in split_events:
        if s_day > cutoff_day_i64:
            mult *= ratio
    return mult


# Verified real US-listed 2x daily long single-stock ETFs (Direxion, GraniteShares, Defiance).
# Used ONLY when real market bars exist on session_date with sufficient liquidity (zero synthetic history).
SINGLE_STOCK_LEVERAGED_ETFS: dict[str, str] = {
    "NVDA": "NVDL",
    "AAPL": "AAPU",
    "MSFT": "MSFU",
    "AMZN": "AMZU",
    "GOOGL": "GGLL",
    "GOOG": "GGLL",
    "META": "METU",
    "TSLA": "TSLL",
    "AVGO": "AVL",
    "AMD": "AMDL",
    "COIN": "CONL",
    "NFLX": "NFXL",
    "MU": "MUU",
    "PLTR": "PLTU",
    "LLY": "LLYX",
    "BRK-B": "BRKU",
    "TSM": "TSMX",
    "MSTR": "MSTU",
    "NOW": "NOWL",
    "CRWD": "CRWL",
}


def get_leveraged_etf(ticker: str) -> str | None:
    """Return the verified 2x long single-stock ETF ticker for an underlying equity, or None."""
    tk = str(ticker or "").upper().strip().replace(".", "-")
    return SINGLE_STOCK_LEVERAGED_ETFS.get(tk)


def is_above_sma(closes: np.ndarray | None, window: int = 200) -> bool | None:
    """Causal check whether the latest close is strictly above its trailing SMA(`window`)."""
    if closes is None or len(closes) < window or window <= 0:
        return None
    tail = closes[-window:]
    cur = float(tail[-1])
    if not np.isfinite(cur) or cur <= 0.0:
        return None
    if not np.all(np.isfinite(tail)):
        valid = tail[np.isfinite(tail)]
        if len(valid) < max(20, window // 2):
            return None
        sma = float(np.mean(valid))
    else:
        sma = float(np.mean(tail))
    if not np.isfinite(sma) or sma <= 0.0:
        return None
    return bool(cur > sma)


def compute_trailing_return(closes: np.ndarray | None, lookback: int) -> float | None:
    """Causal trailing return over `lookback` bars (`closes[-1] / closes[-1 - lookback] - 1`)."""
    if closes is None or lookback <= 0 or len(closes) <= lookback:
        return None
    base = float(closes[-1 - lookback])
    cur = float(closes[-1])
    if not np.isfinite(base) or not np.isfinite(cur) or base <= 0.0:
        return None
    return float((cur / base) - 1.0)


def relative_return_vs_qqq(
    stock_closes: np.ndarray | None,
    stock_dates_d: np.ndarray | None,
    qqq_dates_d: np.ndarray | None,
    qqq_closes: np.ndarray | None,
    target_day_i64: int,
    lookback: int = 126,
) -> float | None:
    """Causal excess return (stock - QQQ) over `lookback` trailing bars ending <= `target_day_i64`."""
    if (
        stock_closes is None
        or stock_dates_d is None
        or qqq_dates_d is None
        or qqq_closes is None
        or lookback <= 0
    ):
        return None
    s_ret = spy_return_at(stock_dates_d, stock_closes, target_day_i64, lookback)
    q_ret = spy_return_at(qqq_dates_d, qqq_closes, target_day_i64, lookback)
    if s_ret is None or q_ret is None:
        return None
    return float(s_ret - q_ret)


def annualized_volatility(closes: np.ndarray | None, lookback: int = 126) -> float | None:
    """Causal annualized realized volatility from trailing daily log returns."""
    if closes is None or len(closes) < 22:
        return None
    tail = closes[-min(len(closes), max(22, int(lookback) + 1)):]
    tail = tail[np.isfinite(tail) & (tail > 0.0)]
    if len(tail) < 22:
        return None
    rets = np.diff(np.log(tail))
    rets = rets[np.isfinite(rets)]
    if len(rets) < 20:
        return None
    vol = float(np.std(rets, ddof=1) * math.sqrt(252.0))
    return vol if np.isfinite(vol) and vol > 0.0 else None


def compute_conviction_allocation_pct(
    conviction: float | None,
    min_conviction: float = 72.0,
    max_conviction: float = 95.0,
    min_alloc_pct: float = 0.05,
    max_alloc_pct: float = 0.15,
) -> float:
    """
    Monotonically scale satellite allocation rotated out of the QQQ core from
    `min_alloc_pct` (at `min_conviction`) up to `max_alloc_pct` (at `max_conviction`+).
    Returns `0.0` when `conviction` is missing or below `min_conviction`.
    """
    if conviction is None:
        return 0.0
    try:
        conv = float(conviction)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(conv) or conv < float(min_conviction):
        return 0.0
    lo_w = max(0.0, float(min_alloc_pct))
    hi_w = max(lo_w, float(max_alloc_pct))
    span = max(1e-4, float(max_conviction) - float(min_conviction))
    ratio = max(0.0, min(1.0, (conv - float(min_conviction)) / span))
    return round(lo_w + (hi_w - lo_w) * ratio, 4)


def estimate_expected_return(
    snap: dict[str, float] | None,
    fcf_yield: float,
) -> tuple[float, float]:
    """
    Estimate annualized fundamental expected return `(expected_return, est_growth)`
    as decimals (e.g. `0.16, 0.12`) with zero lookahead bias:
      `expected_return = fcf_yield + est_growth`
    where `est_growth` blends clamped causal YoY operating income growth (45%),
    revenue growth (35%), and FCF growth (20%) across available finite signals
    within `[-15%, +25%]`. Falls back conservatively to `min(0.10, max(0, roic * 0.30))`
    when no growth history is present.
    """
    if snap is None:
        return float("nan"), float("nan")

    def _clamped(val: float, lo: float = -0.15, hi: float = 0.25) -> float:
        return max(lo, min(hi, float(val)))

    weighted: list[tuple[float, float]] = []
    op_g = float(snap.get("op_income_growth", float("nan")))
    if np.isfinite(op_g):
        weighted.append((0.45, _clamped(op_g)))

    rev_g = float(snap.get("rev_growth", float("nan")))
    if np.isfinite(rev_g):
        weighted.append((0.35, _clamped(rev_g)))

    ttm_fcf = float(snap.get("ttm_fcf", float("nan")))
    prev_fcf = float(snap.get("prev_ttm_fcf", float("nan")))
    if np.isfinite(ttm_fcf) and np.isfinite(prev_fcf) and prev_fcf > 0.0:
        fcf_g = (ttm_fcf / prev_fcf) - 1.0
        weighted.append((0.20, _clamped(fcf_g)))

    if weighted:
        w_sum = sum(w for w, _ in weighted)
        est_growth = sum(w * g for w, g in weighted) / w_sum
    else:
        roic = float(snap.get("roic", float("nan")))
        if not np.isfinite(roic):
            roic = float(snap.get("avg_5y_fcf_roic", float("nan")))
        est_growth = _clamped(roic * 0.30, 0.0, 0.10) if np.isfinite(roic) else 0.0

    if not np.isfinite(fcf_yield):
        return float("nan"), float(est_growth)
    return float(fcf_yield + est_growth), float(est_growth)


def resolve_cash_sweep_ticker(default: str | None = "QQQ") -> str | None:
    """
    Read optional `CASH_SWEEP_TICKER` env override (`off`/`none`/`false`/`0`/`""` disables;
    `on`/`true`/`yes`/`1` maps safely to `default` so `"on"` never becomes ticker `"ON"`).
    """
    raw = os.environ.get("CASH_SWEEP_TICKER")
    if raw is None:
        return default
    cleaned = raw.strip().upper()
    if cleaned in ("", "OFF", "NONE", "FALSE", "0", "DISABLED", "NO"):
        return None
    if cleaned in ("ON", "TRUE", "YES", "1", "ENABLED", "DEFAULT"):
        return default
    return cleaned


def resolve_bool_override(env_name: str, default: bool) -> bool:
    raw = os.environ.get(env_name)
    if raw is None or not raw.strip():
        return bool(default)
    low = raw.strip().lower()
    if low in {"1", "true", "yes", "on", "enabled"}:
        return True
    if low in {"0", "false", "no", "off", "disabled"}:
        return False
    return bool(default)


def resolve_int_override(env_name: str, default: int, lo: int = 1, hi: int = 100) -> int:
    """Read optional bounded integer override from environment."""
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default
    try:
        return max(lo, min(hi, int(raw)))
    except ValueError:
        return default


def resolve_float_override(env_name: str, default: float, lo: float = 0.0, hi: float = 100.0) -> float:
    """Read optional bounded float override from environment."""
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        if not np.isfinite(val):
            return default
        return max(lo, min(hi, val))
    except ValueError:
        return default

