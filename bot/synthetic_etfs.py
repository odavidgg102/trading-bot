"""
Synthetic Leveraged ETF Backfill & Real-Data Splice Utility
===========================================================
Simulates daily-reset leveraged ETFs (`TQQQ`, `QLD`, `SSO`, `UPRO`) prior to
their real launch dates using their underlying ETF total return (`QQQ` / `SPY`)
and historical financing rates (`^IRX`, 13-week US T-Bill yield), then splices
seamlessly onto the real ETF history starting on the very first real bar.

Why backward-chaining from the first real close matters:
  - Guarantees zero price discontinuity on the synthetic -> real switch date.
  - Keeps synthetic pre-inception prices on the exact same split-adjusted scale
    as Yahoo Finance's real ETF bars, so `_split_factor_after_day()` converts
    synthetic share counts back to realistic historical share units when
    computing brokerage commissions.

Daily replication model (strictly causal, ACT/360 swap financing + ACT/365 ER):
  r_syn(t) = L * r_u_tr(t)
             - ER * (dt_days / 365)
             - (L - 1) * rf(t-1) * (dt_days / 360)
             - L * swap_spread * (dt_days / 360)
where:
  - `L` is the daily leverage target (2.0 or 3.0).
  - `r_u_tr(t)` is the underlying daily total return (includes cash dividends
    from `Dividends` when `auto_adjust=False`).
  - `rf(t-1)` is the prior session's annualized 13-week T-Bill yield (`^IRX`).
  - `ER` is the fund's historical expense ratio and `swap_spread` is the
    institutional total-return swap markup over the risk-free rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from time_utils import _log, to_naive_market_series, to_naive_market_ts

IRX_TICKER = "^IRX"
DEFAULT_RF_FALLBACK = 0.03
_MIN_PRICE_FLOOR = 1e-8
_MIN_RET_MULT_FLOOR = 1e-6


@dataclass(frozen=True)
class LeveragedEtfSpec:
    ticker: str
    underlying: str
    leverage: float
    expense_ratio: float
    swap_spread: float


SYNTHETIC_LEVERAGED_ETFS: dict[str, LeveragedEtfSpec] = {
    "TQQQ": LeveragedEtfSpec("TQQQ", "QQQ", leverage=3.0, expense_ratio=0.0095, swap_spread=0.0040),
    "QLD": LeveragedEtfSpec("QLD", "QQQ", leverage=2.0, expense_ratio=0.0095, swap_spread=0.0040),
    "SSO": LeveragedEtfSpec("SSO", "SPY", leverage=2.0, expense_ratio=0.0091, swap_spread=0.0040),
    "UPRO": LeveragedEtfSpec("UPRO", "SPY", leverage=3.0, expense_ratio=0.0095, swap_spread=0.0040),
    "UGL": LeveragedEtfSpec("UGL", "GLD", leverage=2.0, expense_ratio=0.0095, swap_spread=0.0045),
    "TMF": LeveragedEtfSpec("TMF", "TLT", leverage=3.0, expense_ratio=0.0104, swap_spread=0.0040),
    "UBT": LeveragedEtfSpec("UBT", "TLT", leverage=2.0, expense_ratio=0.0095, swap_spread=0.0040),
    "TNA": LeveragedEtfSpec("TNA", "IWM", leverage=3.0, expense_ratio=0.0108, swap_spread=0.0050),
    "UWM": LeveragedEtfSpec("UWM", "IWM", leverage=2.0, expense_ratio=0.0095, swap_spread=0.0045),
    "EDC": LeveragedEtfSpec("EDC", "EEM", leverage=3.0, expense_ratio=0.0118, swap_spread=0.0065),
    "EET": LeveragedEtfSpec("EET", "EEM", leverage=2.0, expense_ratio=0.0095, swap_spread=0.0055),
}


def extra_calendar_days_for_span(sim_span_days: int, base_history_days: int = 3000) -> int:
    """
    Compute `extra_calendar_days` for `fetch_daily_raw_batch` so its
    `total_days_needed * 2` lookback covers long windows starting back in 1999
    without altering cache keys for standard post-2008 runs.
    """
    return max(400, (int(sim_span_days) + 1) // 2 + 200 - int(base_history_days))


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["Date"] = to_naive_market_series(work["Date"])
    req_cols = [c for c in ("Date", "Open", "High", "Low", "Close") if c in work.columns]
    work = work.dropna(subset=req_cols)
    work = work.sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    return work


def _prepare_rf_series(
    rf_df: pd.DataFrame | None,
    target_dates: pd.DatetimeIndex,
    fallback_rate: float = DEFAULT_RF_FALLBACK,
) -> tuple[np.ndarray, str]:
    """
    Align `^IRX` annualized percentage yield (e.g. 4.50 -> 0.045) causally onto
    `target_dates`, shifting by 1 session so day `t` accrues using day `t-1`'s rate.
    """
    n = len(target_dates)
    if n == 0:
        return np.array([], dtype=float), "none"
    if rf_df is None or rf_df.empty or "Date" not in rf_df.columns or "Close" not in rf_df.columns:
        return np.full(n, float(fallback_rate), dtype=float), f"flat:{fallback_rate * 100:.2f}%"

    rf_work = rf_df[["Date", "Close"]].copy()
    rf_work["Date"] = to_naive_market_series(rf_work["Date"])
    rf_work["Close"] = pd.to_numeric(rf_work["Close"], errors="coerce")
    rf_work = rf_work.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date", keep="last")
    if rf_work.empty:
        return np.full(n, float(fallback_rate), dtype=float), f"flat:{fallback_rate * 100:.2f}%"

    # ^IRX quotes annualized discount rate in percent (e.g., 5.25 -> 0.0525)
    vals = (rf_work["Close"].to_numpy(dtype=float) / 100.0).clip(0.0, 0.25)
    ser = pd.Series(vals, index=pd.DatetimeIndex(rf_work["Date"]))
    union_idx = ser.index.union(target_dates).sort_values()
    aligned = ser.reindex(union_idx).ffill().shift(1).bfill().reindex(target_dates)
    arr = aligned.to_numpy(dtype=float)
    arr = np.where(np.isfinite(arr), arr, float(fallback_rate))
    return arr, IRX_TICKER


def _underlying_total_returns(u_df: pd.DataFrame, use_adjusted_data: bool) -> np.ndarray:
    closes = u_df["Close"].to_numpy(dtype=float)
    n = len(closes)
    rets = np.zeros(n, dtype=float)
    if n < 2:
        return rets
    prev = closes[:-1]
    curr = closes[1:].copy()
    if not use_adjusted_data and "Dividends" in u_df.columns:
        divs = np.nan_to_num(u_df["Dividends"].to_numpy(dtype=float), nan=0.0)[1:]
        curr = curr + np.maximum(0.0, divs)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(prev > 0.0, curr / prev - 1.0, 0.0)
    rets[1:] = np.where(np.isfinite(r), r, 0.0)
    return rets


def _daily_drag(spec: LeveragedEtfSpec, dates: pd.Series, rf_prev: np.ndarray) -> np.ndarray:
    n = len(dates)
    drag = np.zeros(n, dtype=float)
    if n < 2:
        return drag
    dt_days = dates.diff().dt.days.to_numpy(dtype=float)
    dt_days = np.where(np.isfinite(dt_days), dt_days, 1.0)
    dt_days = np.clip(dt_days, 1.0, 10.0)
    er_drag = spec.expense_ratio * (dt_days / 365.0)
    fin_drag = (spec.leverage - 1.0) * rf_prev * (dt_days / 360.0)
    spread_drag = spec.leverage * spec.swap_spread * (dt_days / 360.0)
    drag[1:] = er_drag[1:] + fin_drag[1:] + spread_drag[1:]
    return drag


def validate_synthetic_match(
    spec: LeveragedEtfSpec,
    real_df: pd.DataFrame,
    underlying_df: pd.DataFrame,
    rf_df: pd.DataFrame | None = None,
    use_adjusted_data: bool = False,
    fallback_rf: float = DEFAULT_RF_FALLBACK,
) -> dict[str, Any] | None:
    """
    Compare daily returns of the synthetic replication model against actual
    post-inception ETF returns over all overlapping trading dates.
    """
    if real_df is None or real_df.empty or underlying_df is None or underlying_df.empty:
        return None
    r_work = _normalize_ohlcv(real_df)
    u_work = _normalize_ohlcv(underlying_df)
    u_cols = ["Date", "Close"] + (["Dividends"] if "Dividends" in u_work.columns else [])
    r_cols = ["Date", "Close"] + (["Dividends"] if "Dividends" in r_work.columns else [])
    merged = pd.merge(
        r_work[r_cols],
        u_work[u_cols],
        on="Date",
        how="inner",
        suffixes=("_real", "_u"),
    ).sort_values("Date").reset_index(drop=True)
    if len(merged) < 3:
        return None

    u_sub = pd.DataFrame({"Date": merged["Date"], "Close": merged["Close_u"]})
    if "Dividends_u" in merged.columns:
        u_sub["Dividends"] = merged["Dividends_u"]
    r_sub = pd.DataFrame({"Date": merged["Date"], "Close": merged["Close_real"]})
    if "Dividends_real" in merged.columns:
        r_sub["Dividends"] = merged["Dividends_real"]

    u_ret = _underlying_total_returns(u_sub, use_adjusted_data=use_adjusted_data)[1:]
    real_ret = _underlying_total_returns(r_sub, use_adjusted_data=use_adjusted_data)[1:]
    rf_prev, rf_source = _prepare_rf_series(rf_df, pd.DatetimeIndex(merged["Date"]), fallback_rate=fallback_rf)
    drag = _daily_drag(spec, merged["Date"], rf_prev)[1:]
    syn_ret = np.maximum(_MIN_RET_MULT_FLOOR - 1.0, spec.leverage * u_ret - drag)

    diff = syn_ret - real_ret
    rmse_bps = float(np.sqrt(np.mean(diff ** 2)) * 10_000.0)
    ann_bias_bps = float(np.mean(diff) * 252.0 * 10_000.0)
    corr = float(np.corrcoef(syn_ret, real_ret)[0, 1]) if (np.std(syn_ret) > 0 and np.std(real_ret) > 0) else 0.0
    u_var = float(np.var(u_ret))
    real_beta = float(np.cov(real_ret, u_ret, ddof=0)[0, 1] / u_var) if u_var > 0 else 0.0
    real_mult = float(np.prod(1.0 + real_ret))
    syn_mult = float(np.prod(1.0 + syn_ret))
    cum_ratio = (syn_mult / real_mult) if real_mult > 0 else 0.0
    return {
        "overlap_bars": int(len(real_ret)),
        "overlap_start": merged["Date"].iloc[0].strftime("%Y-%m-%d"),
        "overlap_end": merged["Date"].iloc[-1].strftime("%Y-%m-%d"),
        "corr": round(corr, 6),
        "rmse_bps": round(rmse_bps, 2),
        "ann_bias_bps": round(ann_bias_bps, 1),
        "real_beta": round(real_beta, 4),
        "cum_ratio": round(cum_ratio, 4),
        "rf_source": rf_source,
    }


def synthesize_leveraged_etf_bars(
    spec: LeveragedEtfSpec,
    underlying_df: pd.DataFrame,
    real_df: pd.DataFrame | None = None,
    rf_df: pd.DataFrame | None = None,
    use_adjusted_data: bool = False,
    fallback_rf: float = DEFAULT_RF_FALLBACK,
    anchor_price: float = 100.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Build synthetic pre-inception OHLCV bars for `spec.ticker` from
    `underlying_df` and splice seamlessly onto `real_df` on its first real date.
    If `real_df` is empty/None, synthesizes the full series forward from
    `anchor_price`.
    """
    if underlying_df is None or underlying_df.empty:
        if real_df is not None and not real_df.empty:
            out = _normalize_ohlcv(real_df)
            out.attrs["ticker"] = spec.ticker
            return out, {
                "ticker": spec.ticker,
                "underlying": spec.underlying,
                "leverage": spec.leverage,
                "n_synthetic_bars": 0,
                "n_real_bars": int(len(out)),
                "synthetic_start": None,
                "synthetic_end": None,
                "first_real_date": out["Date"].iloc[0].strftime("%Y-%m-%d"),
                "rf_source": "none",
                "overlap": None,
            }
        raise ValueError(f"Cannot synthesize {spec.ticker}: both underlying ({spec.underlying}) and real data are empty.")

    u_work = _normalize_ohlcv(underlying_df)
    has_real = real_df is not None and not real_df.empty
    r_work = _normalize_ohlcv(real_df) if has_real else pd.DataFrame()
    if has_real and r_work.empty:
        has_real = False

    if has_real:
        first_real_ts = to_naive_market_ts(r_work["Date"].iloc[0])
        first_real_close = float(r_work["Close"].iloc[0])
        u_pre = u_work[u_work["Date"] <= first_real_ts].reset_index(drop=True)
        # Keep strictly pre-inception bars only; if underlying has no bar before inception, leave real untouched.
        if u_pre.empty or to_naive_market_ts(u_pre["Date"].iloc[0]) >= first_real_ts:
            out = r_work.copy()
            out.attrs["ticker"] = spec.ticker
            meta = {
                "ticker": spec.ticker,
                "underlying": spec.underlying,
                "leverage": spec.leverage,
                "n_synthetic_bars": 0,
                "n_real_bars": int(len(out)),
                "synthetic_start": None,
                "synthetic_end": None,
                "first_real_date": first_real_ts.strftime("%Y-%m-%d"),
                "rf_source": "none",
                "overlap": validate_synthetic_match(
                    spec, r_work, u_work, rf_df=rf_df, use_adjusted_data=use_adjusted_data, fallback_rf=fallback_rf
                ),
            }
            out.attrs["synthetic_backfill"] = meta
            return out, meta

        dates_pre = pd.DatetimeIndex(u_pre["Date"])
        u_ret = _underlying_total_returns(u_pre, use_adjusted_data=use_adjusted_data)
        rf_prev, rf_source = _prepare_rf_series(rf_df, dates_pre, fallback_rate=fallback_rf)
        drag = _daily_drag(spec, u_pre["Date"], rf_prev)
        mult = np.maximum(_MIN_RET_MULT_FLOOR, 1.0 + spec.leverage * u_ret - drag)

        n_pre = len(u_pre)
        syn_close_all = np.empty(n_pre, dtype=float)
        syn_close_all[-1] = first_real_close
        for i in range(n_pre - 1, 0, -1):
            syn_close_all[i - 1] = max(_MIN_PRICE_FLOOR, syn_close_all[i] / mult[i])

        # Exclude first_real_ts from synthetic rows so the real ETF bar is used verbatim from day 0 onward.
        keep_mask = (u_pre["Date"] < first_real_ts).to_numpy(dtype=bool)
        n_syn = int(np.sum(keep_mask))
        u_syn = u_pre.iloc[:n_syn].reset_index(drop=True)
        syn_close = syn_close_all[:n_syn]
        drag_syn = drag[:n_syn]
    else:
        n_syn = len(u_work)
        u_syn = u_work.reset_index(drop=True)
        u_ret = _underlying_total_returns(u_syn, use_adjusted_data=use_adjusted_data)
        rf_prev, rf_source = _prepare_rf_series(rf_df, pd.DatetimeIndex(u_syn["Date"]), fallback_rate=fallback_rf)
        drag_syn = _daily_drag(spec, u_syn["Date"], rf_prev)
        mult = np.maximum(_MIN_RET_MULT_FLOOR, 1.0 + spec.leverage * u_ret - drag_syn)
        syn_close = np.empty(n_syn, dtype=float)
        syn_close[0] = float(anchor_price)
        for i in range(1, n_syn):
            syn_close[i] = max(_MIN_PRICE_FLOOR, syn_close[i - 1] * mult[i])

    u_open = u_syn["Open"].to_numpy(dtype=float)
    u_high = u_syn["High"].to_numpy(dtype=float)
    u_low = u_syn["Low"].to_numpy(dtype=float)
    u_close = u_syn["Close"].to_numpy(dtype=float)
    u_vol = u_syn["Volume"].to_numpy(dtype=float) if "Volume" in u_syn.columns else np.zeros(n_syn, dtype=float)

    syn_open = np.empty(n_syn, dtype=float)
    syn_high = np.empty(n_syn, dtype=float)
    syn_low = np.empty(n_syn, dtype=float)
    if n_syn > 0:
        c0 = u_close[0] if u_close[0] > 0 else 1.0
        syn_open[0] = max(_MIN_PRICE_FLOOR, syn_close[0] * (u_open[0] / c0))
        syn_high[0] = max(syn_open[0], syn_close[0], syn_close[0] * (u_high[0] / c0))
        syn_low[0] = max(_MIN_PRICE_FLOOR, min(syn_open[0], syn_close[0], syn_close[0] * (u_low[0] / c0)))
    if n_syn > 1:
        prev_u_c = np.where(u_close[:-1] > 0.0, u_close[:-1], 1.0)
        prev_s_c = syn_close[:-1]
        d_tail = drag_syn[1:]
        o_mult = np.maximum(_MIN_RET_MULT_FLOOR, 1.0 + spec.leverage * (u_open[1:] / prev_u_c - 1.0) - d_tail)
        h_mult = np.maximum(_MIN_RET_MULT_FLOOR, 1.0 + spec.leverage * (u_high[1:] / prev_u_c - 1.0) - d_tail)
        l_mult = np.maximum(_MIN_RET_MULT_FLOOR, 1.0 + spec.leverage * (u_low[1:] / prev_u_c - 1.0) - d_tail)
        raw_o = np.maximum(_MIN_PRICE_FLOOR, prev_s_c * o_mult)
        raw_h = np.maximum(_MIN_PRICE_FLOOR, prev_s_c * h_mult)
        raw_l = np.maximum(_MIN_PRICE_FLOOR, prev_s_c * l_mult)
        syn_open[1:] = raw_o
        syn_high[1:] = np.maximum.reduce([raw_h, raw_o, syn_close[1:]])
        syn_low[1:] = np.maximum(_MIN_PRICE_FLOOR, np.minimum.reduce([raw_l, raw_o, syn_close[1:]]))

    # Preserve underlying dollar volume so liquidity checks behave uniformly across split-adjusted prices.
    with np.errstate(divide="ignore", invalid="ignore"):
        syn_vol = np.where(syn_close > 0.0, (np.maximum(0.0, u_vol) * np.maximum(0.0, u_close)) / syn_close, 0.0)
    syn_vol = np.where(np.isfinite(syn_vol) & (syn_vol > 0.0), syn_vol, 1.0)

    syn_df = pd.DataFrame({
        "Date": u_syn["Date"],
        "Open": syn_open,
        "High": syn_high,
        "Low": syn_low,
        "Close": syn_close,
        "Volume": syn_vol,
    })

    if has_real:
        for col in r_work.columns:
            if col not in syn_df.columns:
                syn_df[col] = 0.0
        syn_df = syn_df[list(r_work.columns)]
        out = pd.concat([syn_df, r_work], ignore_index=True)
        out = out.sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
        overlap = validate_synthetic_match(
            spec, r_work, u_work, rf_df=rf_df, use_adjusted_data=use_adjusted_data, fallback_rf=fallback_rf
        )
        first_real_str = r_work["Date"].iloc[0].strftime("%Y-%m-%d")
        n_real = int(len(r_work))
    else:
        for col in ("Dividends", "Stock Splits"):
            if col in u_syn.columns and col not in syn_df.columns:
                syn_df[col] = 0.0
        out = syn_df
        overlap = None
        first_real_str = None
        n_real = 0

    meta: dict[str, Any] = {
        "ticker": spec.ticker,
        "underlying": spec.underlying,
        "leverage": spec.leverage,
        "expense_ratio": spec.expense_ratio,
        "swap_spread": spec.swap_spread,
        "n_synthetic_bars": n_syn,
        "n_real_bars": n_real,
        "synthetic_start": syn_df["Date"].iloc[0].strftime("%Y-%m-%d") if n_syn > 0 else None,
        "synthetic_end": syn_df["Date"].iloc[-1].strftime("%Y-%m-%d") if n_syn > 0 else None,
        "first_real_date": first_real_str,
        "rf_source": rf_source,
        "overlap": overlap,
    }
    out.attrs["ticker"] = spec.ticker
    out.attrs["synthetic_backfill"] = meta
    return out, meta


def backfill_leveraged_etfs(
    etf_raw: dict[str, pd.DataFrame],
    spy_raw: pd.DataFrame | None,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    cfg: Any,
    raw_data: dict[str, pd.DataFrame] | None = None,
    required_tickers: Iterable[str] = (),
    universe_tickers: Iterable[str] = (),
    fetch_rf_fn: Callable[[], pd.DataFrame | None] | None = None,
    fetch_underlying_fn: Callable[[str], pd.DataFrame | None] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Backfill any leveraged ETF in `SYNTHETIC_LEVERAGED_ETFS` whose real data is
    missing or starts after `start_ts`. Updates `etf_raw` (and `raw_data` for
    tradable tickers) in place and returns per-ticker backfill metadata.
    """
    del end_ts  # Real data is already bounded by fetch end_ts.
    start_norm = to_naive_market_ts(start_ts)
    use_adj = bool(getattr(cfg, "use_adjusted_data", False))
    universe_set = {str(t).upper().strip() for t in universe_tickers}
    candidates = sorted(
        (
            set(etf_raw.keys())
            | set(raw_data.keys() if raw_data is not None else ())
            | {str(t).upper().strip() for t in required_tickers}
        )
        & set(SYNTHETIC_LEVERAGED_ETFS.keys())
    )
    needed: list[str] = []
    for tk in candidates:
        real_df = etf_raw.get(tk)
        if real_df is None or real_df.empty:
            needed.append(tk)
            continue
        dates = to_naive_market_series(real_df["Date"]).dropna()
        if dates.empty or to_naive_market_ts(dates.min()) > start_norm:
            needed.append(tk)
    if not needed:
        return {}

    rf_df: pd.DataFrame | None = None
    if fetch_rf_fn is not None:
        try:
            rf_df = fetch_rf_fn()
        except Exception as exc:
            _log("synth", f"WARNING: Could not fetch {IRX_TICKER} financing rate ({type(exc).__name__}: {exc}); using flat {DEFAULT_RF_FALLBACK * 100:.2f}% fallback.")
            rf_df = None

    synthetic_meta: dict[str, dict[str, Any]] = {}
    for tk in needed:
        spec = SYNTHETIC_LEVERAGED_ETFS[tk]
        u_df = etf_raw.get(spec.underlying)
        if (u_df is None or u_df.empty) and spec.underlying == "SPY":
            u_df = spy_raw
        if (u_df is None or u_df.empty) and fetch_underlying_fn is not None:
            try:
                u_df = fetch_underlying_fn(spec.underlying)
                if u_df is not None and not u_df.empty:
                    etf_raw[spec.underlying] = u_df
            except Exception as exc:
                _log("synth", f"WARNING: Could not fetch underlying {spec.underlying} for {tk}: {type(exc).__name__}: {exc}")
                u_df = None
        if u_df is None or u_df.empty:
            _log("synth", f"WARNING: Skipping synthetic backfill for {tk}; underlying {spec.underlying} unavailable.")
            continue

        real_df = etf_raw.get(tk)
        spliced_df, meta = synthesize_leveraged_etf_bars(
            spec=spec,
            underlying_df=u_df,
            real_df=real_df,
            rf_df=rf_df,
            use_adjusted_data=use_adj,
        )
        if meta["n_synthetic_bars"] <= 0:
            continue
        etf_raw[tk] = spliced_df
        if raw_data is not None and (tk in raw_data or tk in universe_set):
            raw_data[tk] = spliced_df
        synthetic_meta[tk] = meta

        ov = meta.get("overlap")
        ov_str = (
            f" | overlap({ov['overlap_bars']}d): corr={ov['corr']:.5f}, rmse={ov['rmse_bps']:.1f}bps, "
            f"bias={ov['ann_bias_bps']:+.0f}bps/yr, beta={ov['real_beta']:.3f}, cum_ratio={ov['cum_ratio']:.3f}"
            if isinstance(ov, dict)
            else ""
        )
        real_str = (
            f" -> real {meta['first_real_date']}.. ({meta['n_real_bars']} bars)"
            if meta["first_real_date"]
            else " (no real bars in window)"
        )
        _log(
            "synth",
            f"{tk}: simulated {meta['synthetic_start']}..{meta['synthetic_end']} "
            f"({meta['n_synthetic_bars']} bars from {spec.underlying}, rf={meta['rf_source']}){real_str}{ov_str}",
        )
    return synthetic_meta
