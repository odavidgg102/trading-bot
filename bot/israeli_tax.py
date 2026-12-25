"""
Israeli Capital Gains Tax Engine (Sections 91–92 & Mozes Precedent)
===================================================================
Models Israeli individual (non-substantial <10% shareholder) capital gains
taxation for USD-denominated US equities:
  - Fetches official Bank of Israel (BOI) representative USD/ILS exchange rates
    via BOI Public/SDMX APIs, falling back to yfinance ILS=X for historical gaps.
  - Deducts brokerage commissions from cost basis and net proceeds.
  - Applies Mozes-style USD/ILS separation:
      * Artificial currency gains when the stock lost in USD are not taxed.
      * Artificial currency losses when the stock gained in USD cannot be claimed.
      * Real taxable gain in ILS = min(nominal_ils_gain, net_usd_gain * exit_fx)
        when both USD gain and nominal ILS gain are positive.
      * Deductible real loss in ILS = min(|nominal_ils_gain|, |net_usd_gain * exit_fx|)
        when both USD gain and nominal ILS gain are negative.
  - Applies Section 92 intra-year netting and indefinite loss carryforward
    across calendar tax years (no carryback) at the 25% statutory rate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
import io
import logging
import os
import tempfile
import threading
import time
from typing import Any

import pandas as pd
import requests
import yfinance as yf

from time_utils import _log

ISRAEL_CAP_GAINS_TAX_RATE = 0.25

BOI_PUBLIC_RATES_URL = "https://boi.org.il/PublicApi/GetExchangeRates"
BOI_SDMX_USD_CSV_URL = (
    "https://edge.boi.gov.il/FusionEdgeServer/sdmx/v2/data/dataflow/"
    "BOI.STATISTICS/EXR/1.0/?c[DATA_TYPE]=OF00&c[BASE_CURRENCY]=USD&format=csv"
)

_FX_CACHE_LOCK = threading.Lock()
_FX_SERIES_CACHE: dict[tuple[str, str], pd.Series] = {}


def _to_naive_date(val: Any, tz: str = "Asia/Jerusalem") -> pd.Timestamp:
    ts = pd.Timestamp(val)
    if pd.isna(ts):
        return ts
    if ts.tzinfo is not None:
        ts = ts.tz_convert(tz).tz_localize(None)
    return ts.normalize()


class FxRateProvider:
    """Provides Bank of Israel USD/ILS representative rates with historical cache."""

    def __init__(self, preload_history: bool = True, static_rates: dict[str, float] | None = None):
        self._series: pd.Series = pd.Series(dtype=float)
        if static_rates:
            s = pd.Series(
                {_to_naive_date(k): float(v) for k, v in static_rates.items()}
            ).sort_index()
            self._series = s[~s.index.duplicated(keep="last")]
        elif preload_history:
            self.load_rates()

    def load_rates(self, start_date: str | None = None, end_date: str | None = None) -> None:
        dl_start = start_date or "2018-01-01"
        today_naive = pd.Timestamp.now("UTC").tz_localize(None).normalize()
        dl_end = end_date or (today_naive + timedelta(days=2)).strftime("%Y-%m-%d")
        cache_key = (dl_start, dl_end)

        with _FX_CACHE_LOCK:
            cached = _FX_SERIES_CACHE.get(cache_key)
            if cached is not None and not cached.empty:
                self._series = cached.copy()
                _log("fx", f"Reused cached {len(self._series)} USD/ILS rates ({dl_start}..{dl_end}).")
                return

            rates: dict[pd.Timestamp, float] = {}
            _log("fx", f"Loading USD/ILS FX rates (window={dl_start}..{dl_end})...")

            # 1. Try Bank of Israel SDMX historical time-series (official representative rates)
            sdmx_csv_text = ""
            sdmx_err: Exception | None = None
            use_fx_disk_cache = (
                "PYTEST_CURRENT_TEST" not in os.environ
                and os.environ.get("BOT_DISABLE_CACHE", "").strip() != "1"
            )
            fx_cache_path = ""
            stale_csv_text = ""
            stale_age_hours = 0.0
            if use_fx_disk_cache:
                fx_cache_dir = os.path.join(tempfile.gettempdir(), "breakout_ledger_cache", "boi_fx_v1")
                os.makedirs(fx_cache_dir, exist_ok=True)
                fx_cache_path = os.path.join(fx_cache_dir, "boi_sdmx_usd.csv")
                if os.path.exists(fx_cache_path):
                    try:
                        age_s = max(0.0, time.time() - os.path.getmtime(fx_cache_path))
                        with open(fx_cache_path, "r", encoding="utf-8") as fh:
                            cached_csv = fh.read()
                        if cached_csv.strip():
                            if age_s < 6.0 * 3600.0:
                                sdmx_csv_text = cached_csv
                            else:
                                stale_csv_text = cached_csv
                                stale_age_hours = age_s / 3600.0
                    except Exception:
                        pass

            if not sdmx_csv_text:
                for attempt in range(1, 4):
                    try:
                        resp = requests.get(BOI_SDMX_USD_CSV_URL, timeout=25)
                        resp.raise_for_status()
                        sdmx_csv_text = resp.text
                        if sdmx_csv_text.strip() and use_fx_disk_cache and fx_cache_path:
                            try:
                                tmp_path = f"{fx_cache_path}.{os.getpid()}.{threading.get_ident()}.tmp"
                                with open(tmp_path, "w", encoding="utf-8") as fh:
                                    fh.write(sdmx_csv_text)
                                os.replace(tmp_path, fx_cache_path)
                            except Exception:
                                pass
                        break
                    except Exception as exc:
                        sdmx_err = exc
                        _log("fx", f"BOI SDMX attempt {attempt}/3 warning: {type(exc).__name__}: {exc}")
                        if attempt < 3:
                            time.sleep(1.5 * attempt)

            if not sdmx_csv_text.strip() and stale_csv_text.strip():
                sdmx_csv_text = stale_csv_text
                _log(
                    "fx",
                    f"WARNING: edge.boi.gov.il unreachable; reusing stale official BOI SDMX cache "
                    f"(age={stale_age_hours:.1f}h).",
                )

            sdmx_count = 0
            if sdmx_csv_text.strip():
                try:
                    df = pd.read_csv(io.StringIO(sdmx_csv_text))
                    cols_upper = {c.upper(): c for c in df.columns}
                    date_col = cols_upper.get("TIME_PERIOD") or next(
                        (c for c in df.columns if "TIME_PERIOD" in c.upper() or "DATE" in c.upper()),
                        None,
                    )
                    val_col = cols_upper.get("OBS_VALUE") or next(
                        (c for c in df.columns if "OBS_VALUE" in c.upper() or "VALUE" in c.upper()),
                        None,
                    )
                    if date_col and val_col:
                        parsed_dates = pd.to_datetime(df[date_col], errors="coerce")
                        parsed_vals = pd.to_numeric(df[val_col], errors="coerce")
                        for raw_dt, val in zip(parsed_dates, parsed_vals):
                            if pd.notna(raw_dt) and pd.notna(val) and float(val) > 0:
                                dt = _to_naive_date(raw_dt)
                                rates[dt] = float(val)
                                sdmx_count += 1
                    _log("fx", f"BOI SDMX historical feed returned {sdmx_count} observations.")
                except Exception as exc:
                    sdmx_err = exc
                    _log("fx", f"BOI SDMX parse warning: {type(exc).__name__}: {exc}")

            if sdmx_count == 0 and os.environ.get("ALLOW_FX_YF_FALLBACK", "0").strip().lower() not in {"1", "true", "yes", "on"}:
                raise RuntimeError(
                    f"FX FETCH FAILURE: Bank of Israel SDMX returned 0 USD/ILS observations ({sdmx_err}). "
                    f"Aborting to prevent silent substitution with Yahoo ILS=X."
                )

            # 2. Try Bank of Israel Lightweight Public API for the latest spot representative rate
            try:
                resp = requests.get(BOI_PUBLIC_RATES_URL, timeout=15)
                resp.raise_for_status()
                payload = resp.json()
                items = payload.get("exchangeRates", []) if isinstance(payload, dict) else payload
                if isinstance(items, list):
                    for item in items:
                        if str(item.get("key", "")).upper() == "USD":
                            rate = float(item["currentExchangeRate"])
                            last_update = _to_naive_date(item.get("lastUpdate"))
                            if pd.notna(last_update) and rate > 0:
                                rates[last_update] = rate
                                _log("fx", f"BOI PublicApi spot rate: {last_update.date()} = {rate:.4f} ILS/USD")
            except Exception as exc:
                _log("fx", f"BOI PublicApi latest warning: {type(exc).__name__}: {exc}")

            # 3. Backfill any missing dates via yfinance ILS=X if needed
            try:
                yf_logger = logging.getLogger("yfinance")
                prev_level = yf_logger.level
                yf_logger.setLevel(logging.CRITICAL)
                try:
                    yf_df = yf.download("ILS=X", interval="1d", start=dl_start, end=dl_end, progress=False, threads=False)
                finally:
                    yf_logger.setLevel(prev_level)
                backfilled = 0
                if yf_df is not None and not yf_df.empty:
                    close_ser = yf_df["Close"]
                    if isinstance(close_ser, pd.DataFrame):
                        close_ser = close_ser.iloc[:, 0]
                    for idx, val in close_ser.dropna().items():
                        dt = _to_naive_date(idx, tz="UTC")
                        if dt not in rates and float(val) > 0:
                            rates[dt] = float(val)
                            backfilled += 1
                if backfilled:
                    _log("fx", f"Backfilled {backfilled} missing dates via yfinance ILS=X.")
            except Exception as exc:
                _log("fx", f"yfinance ILS=X fallback warning: {type(exc).__name__}: {exc}")

            if not rates:
                raise RuntimeError("Failed to retrieve USD/ILS exchange rates from both Bank of Israel and Yahoo Finance.")

            ser = pd.Series(rates, dtype=float)
            ser.index = pd.DatetimeIndex([_to_naive_date(i) for i in ser.index])
            ser = ser.sort_index()
            clean_ser = ser[~ser.index.duplicated(keep="last")]
            _FX_SERIES_CACHE[cache_key] = clean_ser
            self._series = clean_ser.copy()
            _log("fx", f"Loaded {len(self._series)} USD/ILS rates ({self._series.index[0].date()} .. {self._series.index[-1].date()} = {self._series.iloc[-1]:.4f}).")

    def get_rate(self, on_date: str | pd.Timestamp) -> float:
        if self._series.empty:
            raise RuntimeError("FX rate table is empty.")
        target = _to_naive_date(on_date)
        val = self._series.asof(target)
        if pd.isna(val) or float(val) <= 0:
            # If target precedes earliest loaded BOI point, use earliest available rate
            val = self._series.iloc[0]
        if pd.isna(val) or float(val) <= 0:
            raise RuntimeError(f"No valid USD/ILS FX rate available for {target.date()}.")
        return round(float(val), 4)


def compute_mozes_real_ils_gain_loss(
    entry_price: float,
    exit_price: float,
    shares: int,
    entry_commission: float,
    exit_commission: float,
    entry_fx: float,
    exit_fx: float,
) -> dict[str, float]:
    """
    Compute USD net P&L, nominal ILS P&L, and Mozes-adjusted real taxable gain
    or deductible capital loss in ILS.
    """
    entry_cost_usd = entry_price * shares + entry_commission
    exit_proceeds_usd = exit_price * shares - exit_commission
    net_usd_gain = exit_proceeds_usd - entry_cost_usd

    entry_cost_ils = entry_cost_usd * entry_fx
    exit_proceeds_ils = exit_proceeds_usd * exit_fx
    nominal_ils_gain = exit_proceeds_ils - entry_cost_ils
    usd_gain_in_exit_ils = net_usd_gain * exit_fx

    if net_usd_gain > 0 and nominal_ils_gain > 0:
        # Both USD economic result and nominal ILS result are positive.
        # Real gain cannot exceed nominal ILS gain when USD weakened.
        real_gain_ils = min(nominal_ils_gain, usd_gain_in_exit_ils)
        deductible_loss_ils = 0.0
    elif net_usd_gain > 0 and nominal_ils_gain <= 0:
        # Stock appreciated in USD, but ILS strengthened enough to show nominal ILS loss.
        # Under Mozes, no tax is owed and no artificial FX loss may be claimed.
        real_gain_ils = 0.0
        deductible_loss_ils = 0.0
    elif net_usd_gain <= 0 and nominal_ils_gain >= 0:
        # Stock declined in USD, but USD strengthened enough to create nominal ILS gain.
        # No real economic gain on the security -> no tax, no deductible loss.
        real_gain_ils = 0.0
        deductible_loss_ils = 0.0
    else:
        # Real loss in both USD and nominal ILS; cap deductible loss to avoid
        # claiming a pure-currency loss beyond the USD loss at exit FX.
        real_gain_ils = 0.0
        deductible_loss_ils = min(abs(nominal_ils_gain), abs(usd_gain_in_exit_ils))

    return {
        "entry_cost_usd": round(entry_cost_usd, 4),
        "exit_proceeds_usd": round(exit_proceeds_usd, 4),
        "net_usd_gain": round(net_usd_gain, 4),
        "entry_cost_ils": round(entry_cost_ils, 2),
        "exit_proceeds_ils": round(exit_proceeds_ils, 2),
        "nominal_ils_gain": round(nominal_ils_gain, 2),
        "usd_gain_in_exit_ils": round(usd_gain_in_exit_ils, 2),
        "real_gain_ils": round(real_gain_ils, 2),
        "deductible_loss_ils": round(deductible_loss_ils, 2),
        "fx_component_ils": round(nominal_ils_gain - usd_gain_in_exit_ils, 2),
    }


@dataclass
class IsraeliTaxLedger:
    """
    Stateful Israeli Section 92 capital gains & loss-carryforward ledger.
    Tracks intra-year YTD gain/loss netting and year-end indefinite loss carryforward.
    """
    tax_rate: float = ISRAEL_CAP_GAINS_TAX_RATE
    current_tax_year: int | None = None
    prior_year_loss_carryforward_ils: float = 0.0
    ytd_real_gains_ils: float = 0.0
    ytd_deductible_losses_ils: float = 0.0
    ytd_tax_paid_ils: float = 0.0
    cumulative_tax_paid_ils: float = 0.0
    cumulative_tax_paid_usd: float = 0.0
    yearly_history: list[dict[str, Any]] = field(default_factory=list)

    def _roll_year_if_needed(self, trade_year: int) -> None:
        if self.current_tax_year is None:
            self.current_tax_year = trade_year
            return
        if trade_year < self.current_tax_year:
            raise ValueError(f"Out-of-order trade year {trade_year} < active tax year {self.current_tax_year}.")
        while self.current_tax_year < trade_year:
            net_year = (
                self.ytd_real_gains_ils
                - self.ytd_deductible_losses_ils
                - self.prior_year_loss_carryforward_ils
            )
            unused_loss = max(0.0, -net_year)
            self.yearly_history.append({
                "year": self.current_tax_year,
                "real_gains_ils": round(self.ytd_real_gains_ils, 2),
                "deductible_losses_ils": round(self.ytd_deductible_losses_ils, 2),
                "prior_carryforward_used_ils": round(
                    max(0.0, self.prior_year_loss_carryforward_ils - unused_loss), 2
                ),
                "tax_paid_ils": round(self.ytd_tax_paid_ils, 2),
                "ending_carryforward_ils": round(unused_loss, 2),
            })
            _log(
                "tax",
                f"Rolled tax year {self.current_tax_year} -> {self.current_tax_year + 1} | "
                f"tax_paid=₪{self.ytd_tax_paid_ils:,.2f} | ending_carryforward=₪{unused_loss:,.2f}",
            )
            self.prior_year_loss_carryforward_ils = round(unused_loss, 2)
            self.ytd_real_gains_ils = 0.0
            self.ytd_deductible_losses_ils = 0.0
            self.ytd_tax_paid_ils = 0.0
            self.current_tax_year += 1

    def active_loss_carryforward_ils(self) -> float:
        """Current remaining loss shield (prior years + current YTD unused losses)."""
        net_after_gains = (
            self.prior_year_loss_carryforward_ils
            + self.ytd_deductible_losses_ils
            - self.ytd_real_gains_ils
        )
        return round(max(0.0, net_after_gains), 2)

    def record_closed_trade(
        self,
        exit_date: str | pd.Timestamp,
        entry_price: float,
        exit_price: float,
        shares: int,
        entry_commission: float,
        exit_commission: float,
        entry_fx: float,
        exit_fx: float,
    ) -> dict[str, Any]:
        exit_ts = pd.Timestamp(exit_date)
        self._roll_year_if_needed(int(exit_ts.year))

        carryforward_before = self.active_loss_carryforward_ils()
        mozes = compute_mozes_real_ils_gain_loss(
            entry_price=entry_price,
            exit_price=exit_price,
            shares=shares,
            entry_commission=entry_commission,
            exit_commission=exit_commission,
            entry_fx=entry_fx,
            exit_fx=exit_fx,
        )

        self.ytd_real_gains_ils = round(self.ytd_real_gains_ils + mozes["real_gain_ils"], 2)
        self.ytd_deductible_losses_ils = round(
            self.ytd_deductible_losses_ils + mozes["deductible_loss_ils"], 2
        )

        net_taxable_ytd_ils = max(
            0.0,
            self.ytd_real_gains_ils
            - self.ytd_deductible_losses_ils
            - self.prior_year_loss_carryforward_ils,
        )
        target_ytd_tax_ils = round(net_taxable_ytd_ils * self.tax_rate, 2)
        delta_tax_ils = round(target_ytd_tax_ils - self.ytd_tax_paid_ils, 2)
        delta_tax_usd = round(delta_tax_ils / exit_fx, 2) if exit_fx > 0 else 0.0

        self.ytd_tax_paid_ils = target_ytd_tax_ils
        self.cumulative_tax_paid_ils = round(self.cumulative_tax_paid_ils + delta_tax_ils, 2)
        self.cumulative_tax_paid_usd = round(self.cumulative_tax_paid_usd + delta_tax_usd, 2)
        carryforward_after = self.active_loss_carryforward_ils()

        loss_offset_applied_ils = round(
            max(0.0, mozes["real_gain_ils"] - max(0.0, delta_tax_ils / self.tax_rate))
            if mozes["real_gain_ils"] > 0 and delta_tax_ils >= 0
            else 0.0,
            2,
        )

        return {
            **mozes,
            "tax_year": int(exit_ts.year),
            "carryforward_before_ils": carryforward_before,
            "carryforward_after_ils": carryforward_after,
            "loss_offset_applied_ils": loss_offset_applied_ils,
            "tax_delta_ils": delta_tax_ils,
            "tax_delta_usd": delta_tax_usd,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "tax_rate": self.tax_rate,
            "current_tax_year": self.current_tax_year,
            "prior_year_loss_carryforward_ils": round(self.prior_year_loss_carryforward_ils, 2),
            "ytd_real_gains_ils": round(self.ytd_real_gains_ils, 2),
            "ytd_deductible_losses_ils": round(self.ytd_deductible_losses_ils, 2),
            "ytd_tax_paid_ils": round(self.ytd_tax_paid_ils, 2),
            "active_loss_carryforward_ils": self.active_loss_carryforward_ils(),
            "cumulative_tax_paid_ils": round(self.cumulative_tax_paid_ils, 2),
            "cumulative_tax_paid_usd": round(self.cumulative_tax_paid_usd, 2),
            "yearly_history": list(self.yearly_history),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IsraeliTaxLedger":
        return cls(
            tax_rate=float(data.get("tax_rate", ISRAEL_CAP_GAINS_TAX_RATE)),
            current_tax_year=data.get("current_tax_year"),
            prior_year_loss_carryforward_ils=float(data.get("prior_year_loss_carryforward_ils", 0.0)),
            ytd_real_gains_ils=float(data.get("ytd_real_gains_ils", 0.0)),
            ytd_deductible_losses_ils=float(data.get("ytd_deductible_losses_ils", 0.0)),
            ytd_tax_paid_ils=float(data.get("ytd_tax_paid_ils", 0.0)),
            cumulative_tax_paid_ils=float(data.get("cumulative_tax_paid_ils", 0.0)),
            cumulative_tax_paid_usd=float(data.get("cumulative_tax_paid_usd", 0.0)),
            yearly_history=list(data.get("yearly_history", [])),
        )
