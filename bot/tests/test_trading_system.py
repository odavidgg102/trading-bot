"""
Unit tests verifying:
1. Israeli Capital Gains Tax Engine (Mozes FX neutralization + Section 92 carryforward).
2. Real-market order sizing, commissions, slippage, halt skips, and gap-down stops.
3. Strict fail-loudly live Finviz handling & keyless point-in-time historical universes.
4. SEC EDGAR point-in-time causality, Piotroski F-Score, and trend momentum strategy.
"""

from __future__ import annotations

import json
import math
import os
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from israeli_tax import FxRateProvider, IsraeliTaxLedger, compute_mozes_real_ils_gain_loss
from portfolio_bot import (
    calc_commission,
    close_all_positions_at_session_close,
    compute_shares_for_entry,
    compute_shares_for_notional_pct,
    create_empty_portfolio_state,
    default_state_file_for_strategy,
    evaluate_stop_on_bar,
    load_portfolio_state,
    resolve_telegram_credentials,
    resolve_telegram_credentials_for_account,
    run_all_strategies,
    step_portfolio_session,
    validate_telegram_credentials,
)
from scanner import ScannerConfig, get_universe
from strategies import (
    DEFAULT_STRATEGY,
    STRATEGIES,
    BaseStrategy,
    BaseStrategyConfig,
    get_all_strategies,
    get_strategy,
    list_strategies,
    register_strategy,
    unregister_strategy,
)
from time_utils import prepare_ohlcv_df


def test_commission_schedule():
    assert calc_commission(100) == 5.00
    assert calc_commission(500) == 5.00
    assert calc_commission(850) == 8.50
    # Split-adjusted 2014 TQQQ (~48x forward splits): 78,542 adj shares == ~1,636 real shares
    assert calc_commission(78542, split_factor=48.0, notional=100_000.0) == 16.36
    # Reverse split (<1.0): fewer adj shares represent more real historical shares
    assert calc_commission(100, split_factor=0.1) == 10.00
    # IBKR-style 1% notional cap applies when notional is passed
    assert calc_commission(50_000, notional=10_000.0) == 100.00


def test_mozes_fx_neutralizes_artificial_currency_loss_and_gain():
    # Case 1: Stock gained in USD (+$1000 gross before comm), ILS strengthened so nominal ILS is negative.
    # Must NOT create artificial deductible capital loss, and 0 tax owed.
    res = compute_mozes_real_ils_gain_loss(
        entry_price=100.0,
        exit_price=110.0,
        shares=100,
        entry_commission=5.0,
        exit_commission=5.0,
        entry_fx=4.00,  # cost = 40,020 ILS
        exit_fx=3.50,   # proceeds = 38,482.5 ILS
    )
    assert res["net_usd_gain"] > 0
    assert res["nominal_ils_gain"] < 0
    assert res["real_gain_ils"] == 0.0
    assert res["deductible_loss_ils"] == 0.0

    # Case 2: Stock lost in USD, USD strengthened so nominal ILS is positive -> 0 tax, 0 loss.
    res2 = compute_mozes_real_ils_gain_loss(
        entry_price=100.0,
        exit_price=95.0,
        shares=100,
        entry_commission=5.0,
        exit_commission=5.0,
        entry_fx=3.50,
        exit_fx=4.00,
    )
    assert res2["net_usd_gain"] < 0
    assert res2["nominal_ils_gain"] > 0
    assert res2["real_gain_ils"] == 0.0
    assert res2["deductible_loss_ils"] == 0.0


def test_section92_intra_year_offset_and_carryforward():
    ledger = IsraeliTaxLedger()
    # Year 2025 Trade 1: +$2,000 net gain @ FX 3.70 = 7,400 ILS -> 1,850 ILS tax
    t1 = ledger.record_closed_trade("2025-03-10", 100.0, 120.10, 100, 5.0, 5.0, 3.70, 3.70)
    assert t1["tax_delta_ils"] == pytest.approx(1850.0, abs=1.0)

    # Year 2025 Trade 2: -$3,000 loss @ FX 3.70 = -11,100 ILS -> refunds 1,850 ILS intra-year, leaves 3,700 ILS loss
    t2 = ledger.record_closed_trade("2025-06-15", 100.0, 70.10, 100, 5.0, 5.0, 3.70, 3.70)
    assert t2["tax_delta_ils"] == pytest.approx(-1850.0, abs=1.0)
    assert ledger.active_loss_carryforward_ils() == pytest.approx(3700.0, abs=1.0)

    # Year 2026 Trade 3: +$2,000 gain (7,400 ILS) -> offsets 3,700 carryforward -> 25% of 3,700 = 925 ILS
    t3 = ledger.record_closed_trade("2026-02-10", 100.0, 120.10, 100, 5.0, 5.0, 3.70, 3.70)
    assert t3["tax_delta_ils"] == pytest.approx(925.0, abs=1.0)
    assert ledger.active_loss_carryforward_ils() == 0.0


def test_real_market_stops_and_gap_down_and_halt():
    # Halted zero-volume bar must NOT trigger stop
    hit, _, _ = evaluate_stop_on_bar(open_price=90.0, low_price=85.0, volume=0.0, current_stop=95.0, has_trailed=False)
    assert hit is False

    # Overnight gap-down below stop fills at Open minus slippage (worse than stop price!)
    hit, fill, reason = evaluate_stop_on_bar(open_price=88.0, low_price=86.0, volume=100_000, current_stop=95.0, has_trailed=False, slippage_bps=5.0)
    assert hit is True
    assert reason == "GAP_DOWN_STOP"
    assert fill == pytest.approx(88.0 * 0.9995, rel=1e-4)

    # Intraday stop breach fills at stop minus slippage
    hit, fill, reason = evaluate_stop_on_bar(open_price=97.0, low_price=94.5, volume=100_000, current_stop=95.0, has_trailed=True, slippage_bps=5.0)
    assert hit is True
    assert reason == "TRAILING_CONSOL_STOP"
    assert fill == pytest.approx(95.0 * 0.9995, rel=1e-4)


def test_risk_based_sizing_and_caps():
    # Equity $100k -> 1% risk = $1,000. Risk per share ~$5 -> 200 shares (~$20k = 20% cap)
    shares, fill, comm = compute_shares_for_entry(
        equity=100_000.0,
        cash=100_000.0,
        raw_entry_price=100.0,
        initial_stop=95.0,
        avg_dollar_volume=50_000_000.0,
        slippage_bps=0.0,
    )
    assert shares == 200
    assert comm == 5.0

    # Ultra-tight 0.8% stop is capped at 20% equity weight ($20k / $100 = 200 shares)
    shares_tight, _, _ = compute_shares_for_entry(
        equity=100_000.0,
        cash=100_000.0,
        raw_entry_price=100.0,
        initial_stop=99.2,
        avg_dollar_volume=50_000_000.0,
        slippage_bps=0.0,
    )
    assert shares_tight == 200

    # Custom risk_pct & max_position_weight are respected when passed by strategies
    shares_custom, _, _ = compute_shares_for_entry(
        equity=100_000.0,
        cash=100_000.0,
        raw_entry_price=100.0,
        initial_stop=85.0,
        avg_dollar_volume=50_000_000.0,
        slippage_bps=0.0,
        risk_pct=0.024,
        max_position_weight=0.18,
    )
    assert shares_custom == 160

    # Leftover dust cash (< $1,000 notional) must not open tiny positions with high commission drag
    shares_dust, _, _ = compute_shares_for_entry(
        equity=100_000.0,
        cash=25.0,
        raw_entry_price=8.78,
        initial_stop=8.51,
        avg_dollar_volume=50_000_000.0,
        slippage_bps=0.0,
    )
    assert shares_dust == 0


def test_strict_universe_fails_loudly_with_no_fallback():
    cfg = ScannerConfig(timeframe="daily")
    with patch.dict("sys.modules", {"finvizfinance.screener.overview": None}):
        with pytest.raises(RuntimeError, match="STRICT UNIVERSE FAILURE"):
            get_universe(cfg, as_of_day=None)


def test_historical_universe_uses_github_commits_and_never_uses_finviz():
    cfg = ScannerConfig(timeframe="daily", max_tickers=20)
    nasdaq_json = [
        {"symbol": "AAPL", "name": "Apple Inc. Common Stock", "ipoyear": "1980", "sector": "Technology"},
        {"symbol": "PLTR", "name": "Palantir Technologies Inc.", "ipoyear": "2020", "sector": "Technology"},
        {"symbol": "FUTR", "name": "Future IPO Corp", "ipoyear": "2025", "sector": "Finance"},
        {"symbol": "ABCDW", "name": "Some Warrant", "ipoyear": "2021", "sector": "Finance"},
        {"symbol": "SQQQ", "name": "ProShares UltraPro Short QQQ", "ipoyear": "2010", "sector": "Finance"},
        {"symbol": "SPAC", "name": "Example Acquisition Corp", "ipoyear": "2021", "sector": "Finance"},
    ]
    nyse_json = [
        {"symbol": "BRK/B", "name": "Berkshire Hathaway Inc.", "ipoyear": "1996", "sector": "Finance"},
        {"symbol": "UNH", "name": "UnitedHealth Group Incorporated Common Stock", "ipoyear": "1984", "sector": "Health Care"},
        {"symbol": "BFAM", "name": "Bright Horizons Family Solutions Inc.", "ipoyear": "2013", "sector": "Consumer Discretionary"},
        {"symbol": "BFH^A", "name": "Preferred Shares", "ipoyear": "2020", "sector": "Finance"},
        {"symbol": "BIL", "name": "SPDR Bloomberg 1-3 Month T-Bill ETF", "ipoyear": "2007", "sector": "Finance"},
    ]
    amex_json = [
        {"symbol": "SENS", "name": "Senseonics Holdings Inc.", "ipoyear": "2016", "sector": "Health Care"},
    ]

    class _Resp:
        def __init__(self, text: str = "", json_data=None):
            self.text = text
            self._json = json_data

        def raise_for_status(self) -> None:
            return None

        def json(self):
            return self._json

    def fake_get(url: str, params=None, headers=None, timeout=20):
        # Prove historical mode NEVER queries Finviz, Wayback, or current Nasdaq directories
        assert "web.archive.org" not in url
        assert "nasdaqtrader.com" not in url
        assert "finviz" not in url
        if "api.github.com/repos/rreichel3/US-Stock-Symbols/commits" in url:
            return _Resp(json_data=[{
                "sha": "abc1234567890",
                "commit": {"committer": {"date": "2022-03-14T23:00:00Z"}},
            }])
        if "nasdaq/nasdaq_full_tickers.json" in url:
            return _Resp(json_data=nasdaq_json)
        if "nyse/nyse_full_tickers.json" in url:
            return _Resp(json_data=nyse_json)
        if "amex/amex_full_tickers.json" in url:
            return _Resp(json_data=amex_json)
        if "sp_500_historical_components.csv" in url:
            return _Resp(text="date,tickers\n2022-03-01,\"AAPL,MSFT\"\n2026-01-01,\"AAPL,FUTR26\"\n")
        raise AssertionError(f"Unexpected URL in historical mode: {url}")

    with patch.dict("sys.modules", {"finvizfinance": None, "finvizfinance.screener.overview": None}):
        with patch.dict(os.environ, {"ALPHAVANTAGE_API_KEY": ""}, clear=False):
            with patch("scanner.requests.get", side_effect=fake_get):
                tickers, sector_map = get_universe(cfg, as_of_day=pd.Timestamp("2022-03-15"))

    assert "AAPL" in tickers
    assert "MSFT" in tickers
    assert "PLTR" in tickers
    assert "BRK-B" in tickers
    assert "UNH" in tickers
    assert "BFAM" in tickers
    assert "SENS" in tickers
    assert "FUTR" not in tickers
    assert "FUTR26" not in tickers
    assert "ABCDW" not in tickers
    assert "BFH^A" not in tickers
    assert "SQQQ" not in tickers
    assert "BIL" not in tickers
    assert "SPAC" not in tickers
    assert sector_map.get("AAPL") == "Technology"
    assert sector_map.get("BRK-B") == "Finance"


def test_pre_2021_keyless_uses_finra_regsho_and_optional_alphavantage_works():
    from scanner import _fetch_github_window_commits, get_historical_window_snapshots

    cfg = ScannerConfig(timeframe="daily")
    finra_20191231 = (
        "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
        "20191231|AAPL|1000|0|50000|Q,N\n"
        "20191231|BRK/B|100|0|20000|N\n"
        "20191231|ABRpB|50|0|500|N\n"
        "20191231|AIG/WS|50|0|500|N\n"
        "20191231|BLNKW|50|0|500|Q\n"
        "20191231|BIL|50000|0|100000|P\n"
        "20191231|SQQQ|50000|0|100000|Q\n"
        "20191231|UVXY|50000|0|100000|P\n"
    )

    class _Resp:
        def __init__(self, text: str = "", status_code: int = 200):
            self.text = text
            self.status_code = status_code

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    def fake_finra_get(url: str, params=None, headers=None, timeout=25):
        assert "web.archive.org" not in url
        assert "finviz" not in url
        assert "nasdaqtrader.com" not in url
        if "CNMSshvol20191231.txt" in url:
            return _Resp(finra_20191231, 200)
        if "cdn.finra.org" in url:
            return _Resp("AccessDenied", 403)
        if "sp_500_historical_components.csv" in url:
            return _Resp("date,tickers\n2019-12-31,\"AAPL,MSFT\"\n2026-01-01,\"AAPL,FUTR\"\n", 200)
        raise AssertionError(f"Unexpected URL: {url}")

    with patch.dict(os.environ, {"ALPHAVANTAGE_API_KEY": ""}, clear=False):
        with patch("scanner.requests.get", side_effect=fake_finra_get):
            # 2020-01-01 is a holiday -> automatically resolves to 2019-12-31 FINRA trading file
            tickers, _ = get_universe(cfg, as_of_day=pd.Timestamp("2020-01-01"))

    assert "AAPL" in tickers
    assert "MSFT" in tickers
    assert "BRK-B" in tickers
    assert "ABRpB" not in tickers
    assert "AIG-WS" not in tickers
    assert "BLNKW" not in tickers
    assert "BIL" not in tickers
    assert "SQQQ" not in tickers
    assert "UVXY" not in tickers
    assert "FUTR" not in tickers

    # Verify GitHub window commit pagination does not stop at 1,000 commits (page 10)
    all_days = pd.date_range("2021-02-01", "2024-06-30", freq="D")[::-1]  # >1,200 daily commits newest-first
    def fake_gh_commits(url: str, params=None, timeout=25):
        p = int((params or {}).get("page", "1"))
        chunk = all_days[(p - 1) * 100 : p * 100]
        return [
            {"sha": f"sha_{d.strftime('%Y%m%d')}", "commit": {"committer": {"date": d.strftime("%Y-%m-%dT23:00:00Z")}}}
            for d in chunk
        ]

    with patch("scanner._github_get_json", side_effect=fake_gh_commits):
        commits = _fetch_github_window_commits(pd.Timestamp("2021-01-30"), pd.Timestamp("2024-06-30"))
    months_covered = {dt.strftime("%Y-%m") for dt, _ in commits}
    assert "2021-02" in months_covered
    assert "2022-06" in months_covered
    assert "2024-06" in months_covered

    # Also verify optional ALPHAVANTAGE_API_KEY lifecycle window when provided
    active_csv = (
        "symbol,name,exchange,assetType,ipoDate,delistingDate,status\n"
        "AAPL,Apple Inc,NASDAQ,Stock,1980-12-12,null,Active\n"
        "ABNB,Airbnb Inc,NASDAQ,Stock,2020-12-10,null,Active\n"
        "SPY,SPDR S&P 500,NYSE ARCA,ETF,1993-01-22,null,Active\n"
    )
    delisted_csv = (
        "symbol,name,exchange,assetType,ipoDate,delistingDate,status\n"
        "TIF,Tiffany & Co,NYSE,Stock,1987-05-05,2021-01-07,Delisted\n"
    )

    def fake_av_get(url: str, params=None, headers=None, timeout=30):
        assert "web.archive.org" not in url
        if "alphavantage.co" in url:
            state = (params or {}).get("state")
            return _Resp(active_csv if state == "active" else delisted_csv)
        if "sp_500_historical_components.csv" in url:
            return _Resp("date,tickers\n2019-12-31,\"AAPL,TIF\"\n")
        raise AssertionError(f"Unexpected URL: {url}")

    with patch.dict(os.environ, {"ALPHAVANTAGE_API_KEY": "test_key"}, clear=False):
        with patch("scanner.requests.get", side_effect=fake_av_get):
            universe, snaps = get_historical_window_snapshots(
                pd.Timestamp("2020-01-02"), pd.Timestamp("2021-02-01")
            )

    assert set(universe) >= {"AAPL", "ABNB", "TIF"}
    assert "SPY" not in universe
    jan_2020 = snaps[0][1]
    feb_2021 = snaps[-1][1]
    assert "TIF" in jan_2020 and "ABNB" not in jan_2020
    assert "ABNB" in feb_2021 and "TIF" not in feb_2021


def test_tz_aware_and_naive_timestamps_do_not_conflict():
    fx = FxRateProvider(
        preload_history=False,
        static_rates={
            "2026-12-10": 3.65,
            "2026-12-11T13:30:00Z": 3.66,
            "2026-12-12T15:30:00+02:00": 3.67,
        },
    )
    assert fx.get_rate("2026-12-11") == 3.66
    assert fx.get_rate(pd.Timestamp("2026-12-12T16:00:00-05:00")) == 3.67

    df = pd.DataFrame({
        "Date": pd.to_datetime(["2026-12-10T00:00:00-05:00", "2026-12-11T00:00:00-05:00"]),
        "Open": [100.0, 101.0],
        "High": [102.0, 103.0],
        "Low": [99.0, 100.0],
        "Close": [101.0, 102.0],
        "Volume": [1_000_000.0, 1_200_000.0],
    })
    out = prepare_ohlcv_df(df, pd.Timestamp("2026-12-11"))
    assert len(out) == 2
    assert out["Date"].dt.tz is None


def test_telegram_uses_single_shared_chat():
    with patch.dict(
        os.environ,
        {
            "TELEGRAM_BOT_TOKEN": "tok",
            "TELEGRAM_CHAT_ID": "555",
        },
        clear=True,
    ):
        assert resolve_telegram_credentials("daily", dry_run=False) == ("tok", "555")
        assert resolve_telegram_credentials("weekly", dry_run=False) == ("tok", "555")

    with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "tok"}, clear=True):
        with pytest.raises(RuntimeError, match="TELEGRAM_CHAT_ID"):
            resolve_telegram_credentials("daily", dry_run=False)


def test_close_all_positions_at_test_period_end():
    fx = FxRateProvider(preload_history=False, static_rates={"2020-06-30": 3.50})
    state = create_empty_portfolio_state("daily", mode="backtest")
    state["cash"] = 80_000.0
    state["open_positions"] = [{
        "ticker": "AAPL",
        "sector": "Information Technology",
        "shares": 200,
        "entry_date": "2020-02-03",
        "entry_price": 100.0,
        "current_price": 120.0,
        "entry_commission": 5.0,
        "entry_fx": 3.50,
        "initial_stop": 95.0,
        "current_stop": 110.0,
        "consol_high": 100.0,
        "last_range_end_date": "2020-02-03",
        "bars_held": 100,
        "unrealized_pnl_usd": 4_000.0,
        "unrealized_pnl_pct": 20.0,
        "stop_history": [],
    }]
    state["equity_curve"] = [{
        "date": "2020-06-30",
        "equity": 104_000.0,
        "cash": 80_000.0,
        "invested": 24_000.0,
        "drawdown_pct": 0.0,
        "cumulative_tax_usd": 0.0,
        "benchmark_spy_norm": 100_000.0,
    }]
    bars = {
        "AAPL": pd.DataFrame({
            "Date": pd.to_datetime(["2020-06-30"]),
            "Open": [124.0],
            "High": [126.0],
            "Low": [123.0],
            "Close": [125.0],
            "Volume": [5_000_000.0],
        })
    }
    out = close_all_positions_at_session_close(
        state=state,
        session_date=pd.Timestamp("2020-06-30"),
        raw_market_data=bars,
        fx_provider=fx,
        cfg=ScannerConfig(timeframe="daily"),
        bars_pre_finalized=True,
    )
    assert out["open_positions"] == []
    assert len(out["closed_trades"]) == 1
    assert out["closed_trades"][0]["exit_reason"] == "TEST_PERIOD_CLOSE"
    assert out["summary"]["paid_tax_usd"] > 0
    assert out["equity_curve"][-1]["invested"] == 0.0

    import inspect
    from portfolio_bot import run_historical_simulation
    assert inspect.signature(run_historical_simulation).parameters["close_positions_at_end"].default is False


def test_built_in_strategies_registry_and_single_timeframe_enforcement():
    expected = [
        "qqq_orb_15m",
        "tqqq_qqq_ema_relvol",
        "tqqq_qqq_stay_relvol",
        "ugl_gld_ema_relvol",
        "ultimate_relvol",
        "upro_spy_ema_relvol",
    ]
    assert DEFAULT_STRATEGY == "ultimate_relvol"
    assert list_strategies() == expected
    assert [s.name for s in get_all_strategies("daily")] == expected
    assert get_all_strategies("weekly") == []

    strat = get_strategy()
    assert strat.name == "ultimate_relvol"
    assert strat.timeframe == "daily"
    with pytest.raises(ValueError, match="locked to timeframe 'daily'"):
        strat.prepare_config("weekly")

    class _InvalidTfStrategy(BaseStrategy):
        name = "bad_tf"
        timeframe = "hourly"

        def prepare_config(self, timeframe=None, max_tickers=None):
            return BaseStrategyConfig(timeframe="daily")

        def evaluate_entry(self, df, as_of_day, cfg, **kwargs):
            return {"date": None}

    with pytest.raises(ValueError, match="valid single timeframe"):
        register_strategy(_InvalidTfStrategy)


def test_pluggable_strategy_swapping_and_execution():
    class _SimpleBreakoutStrategy(BaseStrategy):
        name = "test_simple_ma"
        timeframe = "daily"

        def prepare_config(self, timeframe: str | None = None, max_tickers: int | None = None) -> BaseStrategyConfig:
            tf = self.enforce_timeframe(timeframe)
            return BaseStrategyConfig(timeframe=tf, max_tickers=max_tickers, min_price=5.0, min_dollar_vol=1_000_000.0)

        def min_history_bars(self, cfg) -> int:
            return 30

        def evaluate_entry(self, df, as_of_day, cfg, bench_close=None, sector="", sector_rs_pct=None, is_backtest=False, pre_cleaned=False):
            c = float(df["Close"].iloc[-1])
            prev_hi = float(df["High"].iloc[-11:-1].max())
            if c > prev_hi:
                return {
                    "date": df["Date"].iloc[-1],
                    "close": c,
                    "volume": float(df["Volume"].iloc[-1]),
                    "initial_stop": round(c * 0.95, 2),
                    "dollar_volume": float((df["Close"].tail(20) * df["Volume"].tail(20)).mean()),
                    "conviction": 80.0,
                    "potential": 75.0,
                    "headroom_r": 2.0,
                    "sector": sector or "Technology",
                    "sector_rs_pct": sector_rs_pct,
                    "is_recovery_base": False,
                    "cleanliness_score": 90.0,
                }
            return {"date": None}

        def update_trailing_stop(self, pos, bars_df, as_of_day, cfg, precomputed=None):
            close_now = float(bars_df["Close"].iloc[-1])
            if pos["bars_held"] == 1:
                return {"new_stop": round(close_now * 0.97, 2), "reason": "step1 ratchet"}
            if pos["bars_held"] >= 2:
                return {"exit": True, "exit_reason": "CUSTOM_TARGET_HIT"}
            return None

    strat_key = "_simplebreakoutstrategy"
    try:
        register_strategy(_SimpleBreakoutStrategy, name=strat_key)
        strat = get_strategy(strat_key)
        cfg = strat.prepare_config()
        assert cfg.timeframe == "daily"

        # Incompatible timeframe must strictly fail
        with pytest.raises(ValueError, match="locked to timeframe 'daily'"):
            strat.prepare_config("weekly")

        dates = pd.bdate_range("2025-01-02", periods=35)
        closes = np.full(35, 100.0)
        highs = np.full(35, 101.0)
        lows = np.full(35, 99.0)
        opens = np.full(35, 100.0)
        vols = np.full(35, 1_000_000.0)
        closes[32], highs[32], lows[32], opens[32] = 105.0, 106.0, 101.0, 101.5
        closes[33], highs[33], lows[33], opens[33] = 110.0, 111.0, 104.5, 105.0
        closes[34], highs[34], lows[34], opens[34] = 112.0, 113.0, 109.0, 110.0

        raw_data = {
            "TEST": pd.DataFrame({
                "Date": dates, "Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": vols,
            })
        }
        spy_bars = pd.DataFrame({
            "Date": dates, "Open": np.full(35, 500.0), "High": np.full(35, 502.0),
            "Low": np.full(35, 498.0), "Close": np.full(35, 500.0), "Volume": np.full(35, 50_000_000.0),
        })
        fx = FxRateProvider(
            preload_history=False,
            static_rates={d.strftime("%Y-%m-%d"): 3.60 for d in dates},
        )
        state = create_empty_portfolio_state("daily", mode="backtest", strategy_name=strat.name, account_id=strat.account_id)

        # Incompatible cfg passed directly to step_portfolio_session must also fail
        with pytest.raises(ValueError, match="locked to timeframe 'daily'"):
            step_portfolio_session(
                state=state, session_date=dates[32], raw_market_data=raw_data, sector_map={"TEST": "Technology"},
                spy_bars=spy_bars, sector_rs_map={}, fx_provider=fx, cfg=BaseStrategyConfig(timeframe="weekly"),
                is_backtest=True, bars_pre_finalized=True, log_verbose=False, strategy=strat,
            )

        # Day 32: entry triggers
        state = step_portfolio_session(
            state=state, session_date=dates[32], raw_market_data=raw_data, sector_map={"TEST": "Technology"},
            spy_bars=spy_bars, sector_rs_map={}, fx_provider=fx, cfg=cfg,
            is_backtest=True, bars_pre_finalized=True, log_verbose=False, strategy=strat,
        )
        assert len(state["open_positions"]) == 1
        assert state["open_positions"][0]["initial_stop"] == pytest.approx(round(105.0 * 0.95, 2), abs=0.01)

        # Day 33: trailing stop ratchets upward
        state = step_portfolio_session(
            state=state, session_date=dates[33], raw_market_data=raw_data, sector_map={"TEST": "Technology"},
            spy_bars=spy_bars, sector_rs_map={}, fx_provider=fx, cfg=cfg,
            is_backtest=True, bars_pre_finalized=True, allow_new_entries=False, log_verbose=False, strategy=strat,
        )
        assert len(state["open_positions"]) == 1
        assert state["open_positions"][0]["current_stop"] == pytest.approx(round(110.0 * 0.97, 2), abs=0.01)
        assert len(state["open_positions"][0]["stop_history"]) == 1

        # Day 34: custom strategy exit triggers
        state = step_portfolio_session(
            state=state, session_date=dates[34], raw_market_data=raw_data, sector_map={"TEST": "Technology"},
            spy_bars=spy_bars, sector_rs_map={}, fx_provider=fx, cfg=cfg,
            is_backtest=True, bars_pre_finalized=True, allow_new_entries=False, log_verbose=False, strategy=strat,
        )
        assert state["open_positions"] == []
        assert len(state["closed_trades"]) == 1
        assert state["closed_trades"][0]["exit_reason"] == "CUSTOM_TARGET_HIT"
    finally:
        unregister_strategy(strat_key)


def test_simultaneous_multi_strategy_separate_accounts(tmp_path):
    class _DailyMomentumStrat(BaseStrategy):
        name = "test_daily_mom"
        timeframe = "daily"

        def prepare_config(self, timeframe: str | None = None, max_tickers: int | None = None) -> BaseStrategyConfig:
            tf = self.enforce_timeframe(timeframe)
            return BaseStrategyConfig(timeframe=tf, max_tickers=max_tickers, min_price=5.0, min_dollar_vol=1_000_000.0)

        def min_history_bars(self, cfg) -> int:
            return 25

        def custom_universe(self, cfg):
            return ["DLM"], {"DLM": "Technology"}

        def evaluate_entry(self, df, as_of_day, cfg, bench_close=None, sector="", sector_rs_pct=None, is_backtest=False, pre_cleaned=False):
            c = float(df["Close"].iloc[-1])
            return {
                "date": df["Date"].iloc[-1],
                "close": c,
                "volume": float(df["Volume"].iloc[-1]),
                "initial_stop": round(c * 0.90, 2),
                "dollar_volume": 50_000_000.0,
                "conviction": 85.0,
                "potential": 80.0,
                "headroom_r": 2.5,
                "sector": sector or "Technology",
            }

    class _WeeklyBreakoutStrat(BaseStrategy):
        name = "test_weekly_brk"
        timeframe = "weekly"

        def prepare_config(self, timeframe: str | None = None, max_tickers: int | None = None) -> BaseStrategyConfig:
            tf = self.enforce_timeframe(timeframe)
            return BaseStrategyConfig(timeframe=tf, max_tickers=max_tickers, min_price=5.0, min_dollar_vol=1_000_000.0)

        def min_history_bars(self, cfg) -> int:
            return 25

        def custom_universe(self, cfg):
            return ["WKL"], {"WKL": "Industrials"}

        def evaluate_entry(self, df, as_of_day, cfg, bench_close=None, sector="", sector_rs_pct=None, is_backtest=False, pre_cleaned=False):
            c = float(df["Close"].iloc[-1])
            return {
                "date": df["Date"].iloc[-1],
                "close": c,
                "volume": float(df["Volume"].iloc[-1]),
                "initial_stop": round(c * 0.92, 2),
                "dollar_volume": 50_000_000.0,
                "conviction": 88.0,
                "potential": 82.0,
                "headroom_r": 3.0,
                "sector": sector or "Industrials",
            }

    try:
        register_strategy(_DailyMomentumStrat)
        register_strategy(_WeeklyBreakoutStrat)

        assert "test_daily_mom" in list_strategies()
        assert "test_weekly_brk" in list_strategies()

        dates = pd.bdate_range("2024-06-03", "2025-02-21")  # ends on Friday 2025-02-21
        n = len(dates)

        def _make_bars(px: float) -> pd.DataFrame:
            return pd.DataFrame({
                "Date": dates,
                "Open": np.full(n, px),
                "High": np.full(n, px * 1.01),
                "Low": np.full(n, px * 0.99),
                "Close": np.full(n, px),
                "Volume": np.full(n, 2_000_000.0),
            })

        bars_map = {
            "SPY": _make_bars(500.0),
            "DLM": _make_bars(100.0),
            "WKL": _make_bars(200.0),
        }

        class _StaticFx(FxRateProvider):
            def __init__(self, preload_history: bool = True):
                super().__init__(
                    preload_history=False,
                    static_rates={d.strftime("%Y-%m-%d"): 3.65 for d in dates},
                )

        with (
            patch("portfolio_bot.fetch_single_symbol_daily", side_effect=lambda tk, *a, **kw: bars_map[tk].copy()),
            patch("portfolio_bot.fetch_daily_raw_batch", side_effect=lambda tks, *a, **kw: {t: bars_map[t].copy() for t in tks if t in bars_map}),
            patch("portfolio_bot.FxRateProvider", _StaticFx),
        ):
            rc, results = run_all_strategies(
                strategies=[get_strategy("test_daily_mom"), get_strategy("test_weekly_brk")],
                as_of_date="2025-02-21",
                dry_run=True,
                max_workers=2,
                output_dir=str(tmp_path),
            )

        assert rc == 0
        assert set(results.keys()) == {"test_daily_mom", "test_weekly_brk"}

        daily_path = tmp_path / "test_daily_mom" / "test_2025-02-21.json"
        weekly_path = tmp_path / "test_weekly_brk" / "test_2025-02-21.json"
        assert daily_path.exists()
        assert weekly_path.exists()

        daily_state = json.loads(daily_path.read_text(encoding="utf-8"))
        weekly_state = json.loads(weekly_path.read_text(encoding="utf-8"))

        assert daily_state["metadata"]["timeframe"] == "daily"
        assert daily_state["metadata"]["tf_code"] == "1D"
        assert daily_state["metadata"]["account_id"] == "test_daily_mom"
        assert [p["ticker"] for p in daily_state["open_positions"]] == ["DLM"]

        assert weekly_state["metadata"]["timeframe"] == "weekly"
        assert weekly_state["metadata"]["tf_code"] == "1W"
        assert weekly_state["metadata"]["account_id"] == "test_weekly_brk"
        assert [p["ticker"] for p in weekly_state["open_positions"]] == ["WKL"]

        # Separate cash balances verify complete account isolation
        assert daily_state["cash"] != weekly_state["cash"]

        # State files refuse accidental cross-strategy or cross-timeframe loads
        with pytest.raises(ValueError, match="belongs to strategy"):
            load_portfolio_state(str(daily_path), "daily", strategy_name="test_weekly_brk")
        with pytest.raises(ValueError, match="configured for timeframe 'daily'"):
            load_portfolio_state(str(daily_path), "weekly", strategy_name="test_daily_mom")
    finally:
        unregister_strategy("test_daily_mom")
        unregister_strategy("test_weekly_brk")


def test_multi_account_single_telegram_chat_routing():
    class _StratA(BaseStrategy):
        name = "alpha_daily"
        timeframe = "daily"

        def prepare_config(self, timeframe=None, max_tickers=None):
            return BaseStrategyConfig(timeframe=self.enforce_timeframe(timeframe))

        def evaluate_entry(self, df, as_of_day, cfg, **kwargs):
            return {"date": None}

    class _StratB(BaseStrategy):
        name = "beta_weekly"
        timeframe = "weekly"

        def prepare_config(self, timeframe=None, max_tickers=None):
            return BaseStrategyConfig(timeframe=self.enforce_timeframe(timeframe))

        def evaluate_entry(self, df, as_of_day, cfg, **kwargs):
            return {"date": None}

    a, b = _StratA(), _StratB()
    assert default_state_file_for_strategy(a) == os.path.join("data", "accounts", "alpha_daily", "portfolio_state.json")

    with patch.dict(
        os.environ,
        {
            "TELEGRAM_BOT_TOKEN": "tok",
            "TELEGRAM_CHAT_ID": "999",
        },
        clear=True,
    ):
        creds = validate_telegram_credentials([a, b], dry_run=False)
        assert creds == {"alpha_daily": ("tok", "999"), "beta_weekly": ("tok", "999")}
        assert resolve_telegram_credentials_for_account("alpha_daily", "daily", dry_run=False) == ("tok", "999")
        assert resolve_telegram_credentials_for_account("beta_weekly", "weekly", dry_run=False) == ("tok", "999")


def test_official_share_class_validation_and_nan_json_guard(tmp_path):
    from portfolio_bot import save_portfolio_state
    from scanner import sanitize_and_validate

    # Dot/slash share classes in NASDAQ directory (e.g. BRK.B) must match normalized BRK-B
    cleaned = sanitize_and_validate(["BRK-B", "BF-B", "AAPL", "FAKE"], {"BRK.B", "BF.B", "AAPL"})
    assert cleaned == ["BRK-B", "BF-B", "AAPL"]

    bad_state = create_empty_portfolio_state("daily", mode="backtest")
    bad_state["cash"] = float("nan")
    with pytest.raises(ValueError):
        save_portfolio_state(str(tmp_path / "bad.json"), bad_state)


def test_good_friday_week_final_trading_day_and_dual_spy_qqq_benchmarks():
    from portfolio_bot import compute_portfolio_summary
    from telegram_report import render_equity_chart_png
    from time_utils import is_us_good_friday, is_week_final_trading_day, to_day_i64

    # 2024 Easter was 2024-03-31 -> Good Friday was 2024-03-29; week ends on Thu 2024-03-28
    assert is_us_good_friday("2024-03-29") is True
    assert is_us_good_friday("2024-03-28") is False
    assert is_us_good_friday("2024-04-05") is False

    week_days = [
        to_day_i64(pd.Timestamp("2024-03-25")),
        to_day_i64(pd.Timestamp("2024-03-26")),
        to_day_i64(pd.Timestamp("2024-03-27")),
        to_day_i64(pd.Timestamp("2024-03-28")),  # Thu before Good Friday
        to_day_i64(pd.Timestamp("2024-04-01")),  # Mon next week
    ]
    assert is_week_final_trading_day(week_days, 2) is False
    assert is_week_final_trading_day(week_days, 3) is True
    # Live mode last bar on Thu 2024-03-28 (no Mon bar yet) also evaluates week-end
    assert is_week_final_trading_day(week_days[:4], 3) is True

    # Zero-loss profit_factor and payoff_ratio must avoid returning dollar profit or 99.9 payoff
    tx = IsraeliTaxLedger()
    s_empty_loss = compute_portfolio_summary(
        initial_capital=100_000.0,
        cash=105_000.0,
        open_positions=[],
        closed_trades=[{"net_usd_gain": 5000.0, "r_multiple": 0.5, "duration_days": 20, "duration_bars": 15, "entry_commission": 5.0, "exit_commission": 5.0}],
        equity_curve=[
            {"date": "2024-01-02", "equity": 100_000.0},
            {"date": "2024-01-22", "equity": 105_000.0},
        ],
        tax_ledger=tx,
        timeframe="daily",
    )
    assert s_empty_loss["profit_factor"] == 99.9
    assert s_empty_loss["payoff_ratio"] == 0.0

    # step_portfolio_session records both benchmark_spy_norm and benchmark_qqq_norm
    class _NoOpDailyStrategy(BaseStrategy):
        name = "noop_daily"
        timeframe = "daily"

        def prepare_config(self, timeframe=None, max_tickers=None):
            return BaseStrategyConfig(timeframe=self.enforce_timeframe(timeframe), max_tickers=max_tickers)

        def evaluate_entry(self, df, as_of_day, cfg, **kwargs):
            return {"date": None}

    strat = _NoOpDailyStrategy()
    cfg = strat.prepare_config()
    n = 150
    dates = pd.bdate_range("2025-05-01", periods=n)

    def _df(c0: float, c1: float, tk: str) -> pd.DataFrame:
        cl = np.linspace(c0, c1, n)
        df = pd.DataFrame({
            "Date": dates,
            "Open": cl * 0.999,
            "High": cl * 1.005,
            "Low": cl * 0.995,
            "Close": cl,
            "Volume": np.full(n, 10_000_000.0),
        })
        df.attrs["ticker"] = tk
        return df

    spy_df = _df(450.0, 540.0, "SPY")
    qqq_df = _df(400.0, 520.0, "QQQ")
    qld_df = _df(50.0, 80.0, "QLD")
    tqqq_df = _df(30.0, 60.0, "TQQQ")
    aa_df = _df(100.0, 120.0, "AAA")
    strat.set_reference_data({"SPY": spy_df}, cfg=cfg)
    fx = FxRateProvider(
        preload_history=False,
        static_rates={dates[-2].strftime("%Y-%m-%d"): 3.65, dates[-1].strftime("%Y-%m-%d"): 3.65},
    )
    st = create_empty_portfolio_state("daily", mode="backtest", max_positions=10, strategy_name=strat.name, account_id=strat.account_id)
    for d in dates[-2:]:
        st = step_portfolio_session(
            state=st,
            session_date=d,
            raw_market_data={"AAA": aa_df},
            sector_map={"AAA": "Technology"},
            spy_bars=spy_df,
            qqq_bars=qqq_df,
            qld_bars=qld_df,
            tqqq_bars=tqqq_df,
            sector_rs_map={},
            fx_provider=fx,
            cfg=cfg,
            is_backtest=True,
            bars_pre_finalized=True,
            log_verbose=False,
            strategy=strat,
            reference_data_ready=True,
        )

    assert len(st["equity_curve"]) == 2
    assert st["equity_curve"][0]["benchmark_spy_norm"] == 100_000.0
    assert st["equity_curve"][0]["benchmark_qqq_norm"] == 100_000.0
    assert st["equity_curve"][0]["benchmark_qld_norm"] == 100_000.0
    assert st["equity_curve"][0]["benchmark_tqqq_norm"] == 100_000.0
    assert st["equity_curve"][1]["benchmark_qqq_norm"] > 100_000.0
    assert st["equity_curve"][1]["benchmark_qld_norm"] > 100_000.0
    assert st["equity_curve"][1]["benchmark_tqqq_norm"] > 100_000.0

    png_bytes = render_equity_chart_png(st)
    assert png_bytes is not None and png_bytes.startswith(b"\x89PNG")


def test_historical_sp500_window_snapshots():
    from scanner import get_historical_sp500_window_snapshots

    csv_text = (
        "date,tickers\n"
        '2019-12-31,"AAPL,BRK.B,MSFT"\n'
        '2022-06-01,"AAPL,BRK.B,MSFT,ON"\n'
    )

    class _Resp:
        text = csv_text

        def raise_for_status(self) -> None:
            return None

    with patch("scanner.requests.get", return_value=_Resp()):
        union, snaps, _ = get_historical_sp500_window_snapshots(
            pd.Timestamp("2020-01-02"), pd.Timestamp("2024-01-02")
        )

    assert union == ["AAPL", "BRK-B", "MSFT", "ON"]
    assert len(snaps) == 2
    assert "ON" not in snaps[0][1]
    assert "BRK-B" in snaps[0][1]
    assert "ON" in snaps[1][1]


def test_sec_edgar_causal_ttm_and_zero_lookahead():
    from strategies._sec_fundamentals import FundamentalTimeline, _extract_raw_fact_series

    # Simulated SEC companyfacts JSON: FY2024 10-K + Q1 2025 10-Q (YTD Cash Flow) + future Q2 2025 10-Q
    companyfacts = {
        "facts": {
            "us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-15", "val": 800_000_000.0},
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-14", "val": 1_000_000_000.0},
                            {"form": "10-Q", "start": "2024-01-01", "end": "2024-03-31", "filed": "2024-05-01", "val": 200_000_000.0},
                            {"form": "10-Q", "start": "2025-01-01", "end": "2025-03-31", "filed": "2025-05-01", "val": 260_000_000.0},
                            # Future filing on 2025-08-01 showing collapse — must NOT leak before 2025-08-01
                            {"form": "10-Q", "start": "2024-01-01", "end": "2024-06-30", "filed": "2024-08-01", "val": 420_000_000.0},
                            {"form": "10-Q", "start": "2025-01-01", "end": "2025-06-30", "filed": "2025-08-01", "val": 350_000_000.0},
                        ]
                    }
                },
                "OperatingIncomeLoss": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-15", "val": 180_000_000.0},
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-14", "val": 260_000_000.0},
                            {"form": "10-Q", "start": "2024-01-01", "end": "2024-03-31", "filed": "2024-05-01", "val": 50_000_000.0},
                            {"form": "10-Q", "start": "2025-01-01", "end": "2025-03-31", "filed": "2025-05-01", "val": 75_000_000.0},
                            {"form": "10-Q", "start": "2024-01-01", "end": "2024-06-30", "filed": "2024-08-01", "val": 110_000_000.0},
                            {"form": "10-Q", "start": "2025-01-01", "end": "2025-06-30", "filed": "2025-08-01", "val": 40_000_000.0},
                        ]
                    }
                },
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-15", "val": 200_000_000.0},
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-14", "val": 280_000_000.0},
                            {"form": "10-Q", "start": "2024-01-01", "end": "2024-03-31", "filed": "2024-05-01", "val": 55_000_000.0},
                            {"form": "10-Q", "start": "2025-01-01", "end": "2025-03-31", "filed": "2025-05-01", "val": 80_000_000.0},
                            {"form": "10-Q", "start": "2024-01-01", "end": "2024-06-30", "filed": "2024-08-01", "val": 120_000_000.0},
                            {"form": "10-Q", "start": "2025-01-01", "end": "2025-06-30", "filed": "2025-08-01", "val": 10_000_000.0},
                        ]
                    }
                },
                "PaymentsToAcquirePropertyPlantAndEquipment": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-15", "val": 40_000_000.0},
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-14", "val": 50_000_000.0},
                            {"form": "10-Q", "start": "2024-01-01", "end": "2024-03-31", "filed": "2024-05-01", "val": 10_000_000.0},
                            {"form": "10-Q", "start": "2025-01-01", "end": "2025-03-31", "filed": "2025-05-01", "val": 12_000_000.0},
                            {"form": "10-Q", "start": "2024-01-01", "end": "2024-06-30", "filed": "2024-08-01", "val": 20_000_000.0},
                            {"form": "10-Q", "start": "2025-01-01", "end": "2025-06-30", "filed": "2025-08-01", "val": 40_000_000.0},
                        ]
                    }
                },
                "CashAndCashEquivalentsAtCarryingValue": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "end": "2024-12-31", "filed": "2025-02-14", "val": 400_000_000.0},
                            {"form": "10-Q", "end": "2025-03-31", "filed": "2025-05-01", "val": 450_000_000.0},
                        ]
                    }
                },
                "LongTermDebtNoncurrent": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "end": "2024-12-31", "filed": "2025-02-14", "val": 100_000_000.0},
                            {"form": "10-Q", "end": "2025-03-31", "filed": "2025-05-01", "val": 90_000_000.0},
                        ]
                    }
                },
                "StockholdersEquity": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "end": "2024-12-31", "filed": "2025-02-14", "val": 600_000_000.0},
                            {"form": "10-Q", "end": "2025-03-31", "filed": "2025-05-01", "val": 650_000_000.0},
                        ]
                    }
                },
            }
        }
    }

    from time_utils import to_day_i64

    extracted = _extract_raw_fact_series(companyfacts)
    tl = FundamentalTimeline.from_raw_series(extracted)
    assert tl is not None

    # On 2025-05-15 (after Q1 filing, before Q2): TTM Rev = 1000 + 260 - 200 = 1060M; TTM OCF = 280 + 80 - 55 = 305M
    snap_may = tl.as_of(to_day_i64(pd.Timestamp("2025-05-15")))
    assert snap_may is not None
    assert snap_may["ttm_revenue"] == pytest.approx(1_060_000_000.0, rel=1e-4)
    assert snap_may["ttm_fcf"] == pytest.approx((280 + 80 - 55 - (50 + 12 - 10)) * 1_000_000.0, rel=1e-4)
    assert snap_may["total_cash"] == pytest.approx(450_000_000.0)
    assert snap_may["total_debt"] == pytest.approx(90_000_000.0)

    # On 2025-08-05 (after Q2 filing): TTM Rev = 1000 + 350 - 420 = 930M (saw Q2 contraction only after filed!)
    snap_aug = tl.as_of(to_day_i64(pd.Timestamp("2025-08-05")))
    assert snap_aug is not None
    assert snap_aug["ttm_revenue"] == pytest.approx(930_000_000.0, rel=1e-4)


def test_sec_multi_year_fcf_streak_gross_margin_and_cash_conversion():
    from strategies._sec_fundamentals import FundamentalTimeline
    from time_utils import to_day_i64

    duration = {
        "revenue": [],
        "gross_profit": [],
        "op_income": [],
        "net_income": [],
        "ocf": [],
        "capex": [],
        "diluted_shares_dur": [],
    }
    for idx, yr in enumerate(range(2015, 2025)):
        s_d = to_day_i64(pd.Timestamp(f"{yr}-01-01"))
        e_d = to_day_i64(pd.Timestamp(f"{yr}-12-31"))
        f_d = to_day_i64(pd.Timestamp(f"{yr + 1}-02-15"))
        # Annual values (~20% FCF margin, 60% gross margin, 95% cash conversion)
        # Tuple schema: duration=(prio, start_d, end_d, filed_d, val), instant=(prio, end_d, filed_d, val)
        rev = 1_000_000_000.0 + idx * 50_000_000.0
        duration["revenue"].append((0, s_d, e_d, f_d, rev))
        duration["gross_profit"].append((0, s_d, e_d, f_d, rev * 0.60))
        duration["op_income"].append((0, s_d, e_d, f_d, rev * 0.25))
        duration["net_income"].append((0, s_d, e_d, f_d, rev * 0.21))
        duration["ocf"].append((0, s_d, e_d, f_d, rev * 0.24))
        duration["capex"].append((0, s_d, e_d, f_d, rev * 0.04))
        duration["diluted_shares_dur"].append((0, s_d, e_d, f_d, 100_000_000.0))

    raw = {
        "duration": duration,
        "instant": {
            "cash": [(0, to_day_i64(pd.Timestamp("2024-12-31")), to_day_i64(pd.Timestamp("2025-02-15")), 500_000_000.0)],
            "lt_debt_noncur": [(0, to_day_i64(pd.Timestamp("2024-12-31")), to_day_i64(pd.Timestamp("2025-02-15")), 200_000_000.0)],
            "equity": [(0, to_day_i64(pd.Timestamp("2024-12-31")), to_day_i64(pd.Timestamp("2025-02-15")), 800_000_000.0)],
        },
    }
    tl = FundamentalTimeline.from_raw_series(raw)
    assert tl is not None
    snap = tl.as_of(to_day_i64(pd.Timestamp("2025-03-01")))
    assert snap is not None
    assert snap["consec_pos_fcf_years"] == 10.0
    assert snap["gross_margin"] == pytest.approx(0.60, rel=1e-3)
    assert snap["cash_conversion"] == pytest.approx(0.20 / 0.21, rel=1e-2)
    assert snap["avg_5y_fcf_margin"] == pytest.approx(0.20, rel=1e-3)
    assert snap["avg_5y_fcf_roic"] > 0.20


def test_sec_sector_flag_reit_financial_utility_exclusion():
    from strategies._sec_fundamentals import FundamentalTimeline, _extract_raw_fact_series

    def _companyfacts_with_tag(extra_tag: str) -> dict:
        rev_entries = []
        gp_entries = []
        op_entries = []
        ni_entries = []
        ocf_entries = []
        capex_entries = []
        sh_entries = []
        for yr in range(2015, 2025):
            s = f"{yr}-01-01"
            e = f"{yr}-12-31"
            f = f"{yr + 1}-02-15"
            rev_entries.append({"start": s, "end": e, "filed": f, "form": "10-K", "val": 1_000_000_000.0})
            gp_entries.append({"start": s, "end": e, "filed": f, "form": "10-K", "val": 600_000_000.0})
            op_entries.append({"start": s, "end": e, "filed": f, "form": "10-K", "val": 250_000_000.0})
            ni_entries.append({"start": s, "end": e, "filed": f, "form": "10-K", "val": 200_000_000.0})
            ocf_entries.append({"start": s, "end": e, "filed": f, "form": "10-K", "val": 240_000_000.0})
            capex_entries.append({"start": s, "end": e, "filed": f, "form": "10-K", "val": 40_000_000.0})
            sh_entries.append({"start": s, "end": e, "filed": f, "form": "10-K", "val": 50_000_000.0})
        return {
            "facts": {
                "us-gaap": {
                    "Revenues": {"units": {"USD": rev_entries}},
                    "GrossProfit": {"units": {"USD": gp_entries}},
                    "OperatingIncomeLoss": {"units": {"USD": op_entries}},
                    "NetIncomeLoss": {"units": {"USD": ni_entries}},
                    "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": ocf_entries}},
                    "PaymentsToAcquirePropertyPlantAndEquipment": {"units": {"USD": capex_entries}},
                    "WeightedAverageNumberOfDilutedSharesOutstanding": {"units": {"shares": sh_entries}},
                    "CashAndCashEquivalentsAtCarryingValue": {
                        "units": {"USD": [{"end": "2024-12-31", "filed": "2025-02-15", "form": "10-K", "val": 200_000_000.0}]}
                    },
                    "LongTermDebtNoncurrent": {
                        "units": {"USD": [{"end": "2024-12-31", "filed": "2025-02-15", "form": "10-K", "val": 100_000_000.0}]}
                    },
                    "StockholdersEquity": {
                        "units": {"USD": [{"end": "2024-12-31", "filed": "2025-02-15", "form": "10-K", "val": 800_000_000.0}]}
                    },
                    extra_tag: {"units": {"USD": [{"end": "2024-12-31", "filed": "2025-02-15", "form": "10-K", "val": 500_000_000.0}]}},
                }
            }
        }

    check_day = to_day_i64(pd.Timestamp("2025-03-01"))

    for tag, expected_flag in (
        ("RealEstateInvestmentPropertyNet", 2.0),
        ("PolicyholderBenefitsAndClaimsIncurredNet", 1.0),
        ("RegulatoryAssets", 3.0),
    ):
        raw = _extract_raw_fact_series(_companyfacts_with_tag(tag))
        assert raw["sec_sector_flag"] == expected_flag
        tl = FundamentalTimeline.from_raw_series(raw)
        assert tl is not None
        snap = tl.as_of(check_day)
        assert snap is not None
        assert snap["sec_sector_flag"] == expected_flag


def test_summary_includes_open_positions_mark_to_market_metrics():
    from portfolio_bot import compute_portfolio_summary, create_empty_portfolio_state
    from telegram_report import format_report_text

    tx = IsraeliTaxLedger()
    open_pos = [
        {
            "ticker": "AAPL",
            "shares": 100,
            "entry_date": "2020-01-02",
            "entry_price": 50.0,
            "current_price": 250.0,  # +$20,000 - $5 comm = +$19,995; init_risk=$500 -> +39.99R
            "entry_commission": 5.0,
            "initial_stop": 0.0,
            "current_stop": 0.0,
            "bars_held": 1000,
            "unrealized_pnl_usd": 20_000.0,
            "unrealized_pnl_pct": 400.0,
        },
        {
            "ticker": "MA",
            "shares": 50,
            "entry_date": "2020-01-02",
            "entry_price": 100.0,
            "current_price": 300.0,  # +$10,000 - $5 comm = +$9,995; init_risk=$500 -> +19.99R
            "entry_commission": 5.0,
            "initial_stop": 0.0,
            "current_stop": 0.0,
            "bars_held": 1000,
            "unrealized_pnl_usd": 10_000.0,
            "unrealized_pnl_pct": 200.0,
        },
    ]
    closed = [
        {
            "net_usd_gain": -1_000.0,
            "r_multiple": -2.0,
            "duration_days": 100,
            "duration_bars": 70,
            "entry_commission": 5.0,
            "exit_commission": 5.0,
        }
    ]
    curve = [
        {"date": "2020-01-02", "equity": 100_000.0},
        {"date": "2024-01-02", "equity": 128_990.0},  # 1461 days held for 2020-01-02 entries
    ]
    sm = compute_portfolio_summary(
        initial_capital=100_000.0,
        cash=88_990.0,
        open_positions=open_pos,
        closed_trades=closed,
        equity_curve=curve,
        tax_ledger=tx,
        timeframe="daily",
    )
    assert sm["total_trades"] == 3
    assert sm["closed_trades_count"] == 1
    assert sm["open_positions_count"] == 2
    assert sm["wins"] == 2
    assert sm["losses"] == 1
    assert sm["win_rate_pct"] == pytest.approx(66.7, abs=0.1)
    assert sm["profit_factor"] == pytest.approx(29.99, rel=1e-2)
    assert sm["avg_win_usd"] == pytest.approx(14_995.0, rel=1e-3)
    assert sm["avg_loss_usd"] == pytest.approx(-1_000.0, rel=1e-3)
    assert sm["payoff_ratio"] == pytest.approx(15.0, rel=1e-2)
    assert sm["avg_r_multiple"] > 18.0
    assert sm["avg_duration_days"] > 900.0
    assert sm["avg_duration_bars"] > 600.0

    state = create_empty_portfolio_state("daily", mode="backtest", max_positions=3, strategy_name="test_strategy")
    state["metadata"]["last_processed_date"] = "2024-01-02"
    state["open_positions"] = open_pos
    state["closed_trades"] = closed
    state["equity_curve"] = curve
    state["summary"] = sm
    txt = format_report_text(state, report_kind="daily")
    assert "66.7% (2W / 1L of 3 trades: 1 closed, 2 open)" in txt
    assert "Fundamental Hold" in txt


def test_sec_audit_fixes_debt_capex_ni_and_capital_floor():
    from strategies._sec_fundamentals import FundamentalTimeline, _extract_raw_fact_series
    from time_utils import to_day_i64

    # 1) LongTermDebt (total) + LongTermDebtCurrent must NOT double-count current portion
    # 2) Missing CapEx must flag has_capex_data = 0.0
    # 3) Negative NetIncomeLoss must NOT fall back to FCF / OpIncome (cash_conversion = 0.0)
    # 4) Negative equity must floor total_capital so fcf_roic does not blow up
    # 5) Mismatched share durations (3M vs 12M) must NOT compute bogus dilution
    companyfacts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-15", "val": 1_000_000_000.0},
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 1_000_000_000.0},
                        ]
                    }
                },
                "OperatingIncomeLoss": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-15", "val": 200_000_000.0},
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 200_000_000.0},
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": -50_000_000.0},
                        ]
                    }
                },
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 250_000_000.0},
                        ]
                    }
                },
                "WeightedAverageNumberOfDilutedSharesOutstanding": {
                    "units": {
                        "shares": [
                            {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-15", "val": 100_000_000.0},
                            {"form": "10-Q", "start": "2024-10-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 120_000_000.0},
                        ]
                    }
                },
                "CashAndCashEquivalentsAtCarryingValue": {
                    "units": {"USD": [{"form": "10-K", "end": "2024-12-31", "filed": "2025-02-15", "val": 100_000_000.0}]}
                },
                "LongTermDebt": {
                    "units": {"USD": [{"form": "10-K", "end": "2024-12-31", "filed": "2025-02-15", "val": 500_000_000.0}]}
                },
                "LongTermDebtCurrent": {
                    "units": {"USD": [{"form": "10-K", "end": "2024-12-31", "filed": "2025-02-15", "val": 150_000_000.0}]}
                },
                "StockholdersEquity": {
                    "units": {"USD": [{"form": "10-K", "end": "2024-12-31", "filed": "2025-02-15", "val": -600_000_000.0}]}
                },
            }
        }
    }
    extracted = _extract_raw_fact_series(companyfacts)
    tl = FundamentalTimeline.from_raw_series(extracted)
    assert tl is not None
    snap = tl.as_of(to_day_i64(pd.Timestamp("2025-03-01")))
    assert snap is not None
    assert snap["total_debt"] == pytest.approx(500_000_000.0)
    assert snap["has_capex_data"] == 0.0
    assert snap["cash_conversion"] == 0.0
    assert np.isnan(snap["share_dilution_yoy"])
    # Negative equity (-600M) + 500M debt = -100M -> floored at max(debt=500M, 20% rev=200M) = 500M -> FCF ROIC = 250/500 = 0.50
    assert snap["fcf_roic"] == pytest.approx(0.50, rel=1e-4)


def test_after_tax_benchmarks_exit_tax_and_report_entry_dates():
    from portfolio_bot import _compute_benchmark_after_tax, compute_portfolio_summary
    from telegram_report import format_report_text

    # Same USD/ILS -> 25% of gain taxed: $100k -> $200k => $25k tax => $175k after tax
    assert _compute_benchmark_after_tax(100.0, 200.0, 3.60, 3.60) == pytest.approx(175_000.0)
    # Day 0: exact initial capital
    assert _compute_benchmark_after_tax(100.0, 100.0, 3.60, 3.60) == pytest.approx(100_000.0)
    # USD strengthened 100% (3.60 -> 7.20): ILS gain is FX-only => 0 real tax => full $200k kept
    assert _compute_benchmark_after_tax(100.0, 200.0, 3.60, 7.20) == pytest.approx(200_000.0)

    # Latent open-position exit tax must reduce after_exit_tax_equity without mutating tax_ledger
    tx = IsraeliTaxLedger()
    open_pos = [{
        "ticker": "VRSN",
        "sector": "Technology",
        "shares": 100,
        "entry_date": "2020-04-06",
        "entry_price": 100.0,
        "current_price": 200.0,
        "entry_commission": 5.0,
        "entry_fx": 3.60,
        "initial_stop": 0.0,
        "current_stop": 0.0,
        "bars_held": 500,
        "unrealized_pnl_usd": 10_000.0,
        "unrealized_pnl_pct": 100.0,
    }]
    curve = [
        {
            "date": "2020-01-02",
            "equity": 100_000.0,
            "equity_after_exit_tax": 100_000.0,
            "cash": 100_000.0,
            "invested": 0.0,
            "drawdown_pct": 0.0,
            "cumulative_tax_usd": 0.0,
            "benchmark_spy_norm": 100_000.0,
            "benchmark_spy_after_tax": 100_000.0,
            "benchmark_qqq_norm": 100_000.0,
            "benchmark_qqq_after_tax": 100_000.0,
            "benchmark_qld_norm": 100_000.0,
            "benchmark_qld_after_tax": 100_000.0,
            "benchmark_tqqq_norm": 100_000.0,
            "benchmark_tqqq_after_tax": 100_000.0,
        },
        {
            "date": "2025-01-02",
            "equity": 110_000.0,
            "equity_after_exit_tax": 107_497.50,
            "cash": 90_000.0,
            "invested": 20_000.0,
            "drawdown_pct": 0.0,
            "cumulative_tax_usd": 0.0,
            "benchmark_spy_norm": 120_000.0,
            "benchmark_spy_after_tax": 115_000.0,
            "benchmark_qqq_norm": 140_000.0,
            "benchmark_qqq_after_tax": 130_000.0,
            "benchmark_qld_norm": 180_000.0,
            "benchmark_qld_after_tax": 160_000.0,
            "benchmark_tqqq_norm": 220_000.0,
            "benchmark_tqqq_after_tax": 190_000.0,
        },
    ]
    summary = compute_portfolio_summary(
        initial_capital=100_000.0,
        cash=90_000.0,
        open_positions=open_pos,
        closed_trades=[],
        equity_curve=curve,
        tax_ledger=tx,
        timeframe="daily",
        session_date="2025-01-02",
        session_fx=3.60,
    )
    assert tx.cumulative_tax_paid_usd == 0.0
    assert summary["estimated_exit_tax_usd"] > 2_400.0
    assert summary["after_exit_tax_equity"] < summary["total_equity"]
    assert summary["spy_after_tax_equity"] == 115_000.0
    assert summary["qqq_after_tax_equity"] == 130_000.0
    assert summary["qld_after_tax_equity"] == 160_000.0
    assert summary["tqqq_after_tax_equity"] == 190_000.0
    assert summary["cagr_pct"] > 0.0

    state = create_empty_portfolio_state("daily", mode="backtest", max_positions=3, strategy_name="test_strategy", account_id="test_strategy")
    state["metadata"]["last_processed_date"] = "2025-01-02"
    state["open_positions"] = open_pos
    state["equity_curve"] = curve
    state["summary"] = summary
    txt = format_report_text(state)
    assert "Entered 2020-04-06 @ $100.00" in txt
    assert "SPY Benchmark ($100k): After-Tax $115,000.00" in txt
    assert "QQQ Benchmark ($100k): After-Tax $130,000.00" in txt
    assert "QLD Benchmark ($100k): After-Tax $160,000.00" in txt
    assert "TQQQ Benchmark ($100k): After-Tax $190,000.00" in txt
    assert "After-Exit-Tax Equity:" in txt
    assert "(no-stop; 10% notional basis)" in txt
    assert "CAGR:" in txt and "Calmar:" in txt


def test_remaining_slot_sizing():
    from strategies.base import BaseStrategy, BaseStrategyConfig

    # Replacement entry respects exact strategy notional_pct (no timing-luck cash dump into 1 slot)
    class _FakeSlotStrategy(BaseStrategy):
        name = "fake_slot"
        timeframe = "daily"

        def prepare_config(self, timeframe=None, max_tickers=None):
            return BaseStrategyConfig(timeframe="daily", min_price=1.0, min_dollar_vol=1_000.0)

        def max_positions(self, _cfg):
            return 2

        def max_position_weight(self, _cfg):
            return 0.50

        def min_history_bars(self, _cfg):
            return 20

        def evaluate_entry(self, df, as_of_day, cfg, bench_close=None, sector="", sector_rs_pct=None, is_backtest=False, pre_cleaned=False):
            return {
                "date": as_of_day,
                "close": float(df["Close"].iloc[-1]),
                "volume": float(df["Volume"].iloc[-1]),
                "dollar_volume": 50_000_000.0,
                "sector": sector,
                "conviction": 90.0,
                "potential": 10.0,
                "headroom_r": 3.0,
            }

        def initial_stop_price(self, _cand):
            return 0.0

        def entry_notional_pct(self, _cand, _cfg):
            return 0.05

    n = 140
    sdates = pd.bdate_range("2025-01-01", periods=n)

    def _mk_df(px: float, tk: str) -> pd.DataFrame:
        arr = np.full(n, px)
        d = pd.DataFrame({
            "Date": sdates,
            "Open": arr,
            "High": arr * 1.01,
            "Low": arr * 0.99,
            "Close": arr,
            "Volume": np.full(n, 2_000_000.0),
        })
        d.attrs["ticker"] = tk
        return d

    fake_strat = _FakeSlotStrategy()
    fx = FxRateProvider(preload_history=False, static_rates={sdates[-1].strftime("%Y-%m-%d"): 3.60})
    st = create_empty_portfolio_state("daily", mode="backtest", max_positions=2, strategy_name="fake_slot", account_id="fake_slot")
    st["open_positions"] = [
        {"ticker": "A1", "sector": "Technology", "shares": 600, "entry_date": "2025-01-02", "entry_price": 100.0, "current_price": 100.0, "entry_commission": 6.0, "entry_fx": 3.60, "initial_stop": 0.0, "current_stop": 0.0, "bars_held": 10, "unrealized_pnl_usd": 0.0, "unrealized_pnl_pct": 0.0, "stop_history": []},
    ]
    st["cash"] = 40_000.0  # 40% cash, 1 remaining slot -> B1 still sized at 5% (~50sh), NOT $40k cash dump
    st = step_portfolio_session(
        state=st,
        session_date=sdates[-1],
        raw_market_data={"A1": _mk_df(100.0, "A1"), "B1": _mk_df(100.0, "B1")},
        sector_map={"A1": "Technology", "B1": "Healthcare"},
        spy_bars=_mk_df(500.0, "SPY"),
        qqq_bars=_mk_df(450.0, "QQQ"),
        sector_rs_map={},
        fx_provider=fx,
        cfg=fake_strat.prepare_config(),
        is_backtest=True,
        bars_pre_finalized=True,
        log_verbose=False,
        strategy=fake_strat,
        reference_data_ready=True,
    )
    b1 = [p for p in st["open_positions"] if p["ticker"] == "B1"]
    assert len(b1) == 1 and 45 <= b1[0]["shares"] <= 51


def test_expected_return_ranking_and_env_overrides(monkeypatch):
    from strategies._common import estimate_expected_return

    exp_ret, est_g = estimate_expected_return(
        {
            "op_income_growth": 0.20,
            "rev_growth": 0.10,
            "ttm_fcf": 115.0,
            "prev_ttm_fcf": 100.0,
            "roic": 0.30,
        },
        fcf_yield=0.04,
    )
    assert est_g == pytest.approx(0.45 * 0.20 + 0.35 * 0.10 + 0.20 * 0.15, abs=1e-6)
    assert exp_ret == pytest.approx(0.04 + est_g, abs=1e-6)


def test_cash_sweep_excluded_from_stock_trade_stats():
    from israeli_tax import IsraeliTaxLedger
    from portfolio_bot import compute_portfolio_summary

    # Stock-level trade metrics exclude QQQ cash-sweep sleeves while equity keeps them
    ledger = IsraeliTaxLedger()
    sm = compute_portfolio_summary(
        initial_capital=100_000.0,
        cash=500.0,
        open_positions=[
            {
                "ticker": "MSFT",
                "shares": 100,
                "entry_date": "2024-01-02",
                "entry_price": 400.0,
                "current_price": 450.0,
                "entry_commission": 1.0,
                "entry_fx": 3.65,
                "initial_stop": 0.0,
                "bars_held": 100,
            },
            {
                "ticker": "QQQ",
                "shares": 100,
                "entry_date": "2024-01-02",
                "entry_price": 500.0,
                "current_price": 480.0,
                "entry_commission": 1.0,
                "entry_fx": 3.65,
                "initial_stop": 0.0,
                "bars_held": 100,
                "is_cash_sweep": True,
            },
        ],
        closed_trades=[
            {
                "ticker": "QQQ",
                "net_usd_gain": -1_000.0,
                "exit_reason": "CASH_SWEEP_FUND_ENTRY",
                "r_multiple": 0.0,
                "duration_days": 20,
                "duration_bars": 14,
                "is_cash_sweep": True,
            },
            {
                "ticker": "AAPL",
                "net_usd_gain": 5_000.0,
                "exit_reason": "FUNDAMENTAL_EXIT",
                "r_multiple": 2.5,
                "duration_days": 200,
                "duration_bars": 140,
            },
        ],
        equity_curve=[{"date": "2024-01-02", "equity": 100_000.0}, {"date": "2024-07-01", "equity": 93_500.0}],
        tax_ledger=ledger,
        timeframe="daily",
    )
    assert sm["invested_value"] == pytest.approx(93_000.0)
    assert sm["total_equity"] == pytest.approx(93_500.0)
    assert sm["cash_sweep_value"] == pytest.approx(48_000.0)
    assert sm["stock_positions_count"] == 1
    assert sm["open_positions_count"] == 1
    assert sm["closed_trades_count"] == 1
    assert sm["total_trades"] == 2
    assert sm["wins"] == 2
    assert sm["losses"] == 0
    assert sm["win_rate_pct"] == pytest.approx(100.0)


def test_sec_assets_asset_growth_gross_profitability_and_accruals():
    from strategies._sec_fundamentals import FundamentalTimeline, _extract_raw_fact_series
    from time_utils import to_day_i64

    companyfacts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-15", "val": 1_000_000_000.0},
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 1_200_000_000.0},
                        ]
                    }
                },
                "GrossProfit": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-15", "val": 500_000_000.0},
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 660_000_000.0},
                        ]
                    }
                },
                "OperatingIncomeLoss": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-15", "val": 200_000_000.0},
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 300_000_000.0},
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 200_000_000.0},
                        ]
                    }
                },
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 310_000_000.0},
                        ]
                    }
                },
                "PaymentsToAcquirePropertyPlantAndEquipment": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 50_000_000.0},
                        ]
                    }
                },
                "CashAndCashEquivalentsAtCarryingValue": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "end": "2023-12-31", "filed": "2024-02-15", "val": 100_000_000.0},
                            {"form": "10-K", "end": "2024-12-31", "filed": "2025-02-15", "val": 200_000_000.0},
                        ]
                    }
                },
                "Assets": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "end": "2023-12-31", "filed": "2024-02-15", "val": 1_000_000_000.0},
                            {"form": "10-K", "end": "2024-12-31", "filed": "2025-02-15", "val": 1_100_000_000.0},
                        ]
                    }
                },
                "StockholdersEquity": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "end": "2023-12-31", "filed": "2024-02-15", "val": 600_000_000.0},
                            {"form": "10-K", "end": "2024-12-31", "filed": "2025-02-15", "val": 700_000_000.0},
                        ]
                    }
                },
            }
        }
    }
    raw = _extract_raw_fact_series(companyfacts)
    tl = FundamentalTimeline.from_raw_series(raw)
    assert tl is not None
    snap = tl.as_of(to_day_i64(pd.Timestamp("2025-03-01")))
    assert snap is not None
    assert snap["total_assets"] == pytest.approx(1_100_000_000.0)
    assert snap["asset_growth_yoy"] == pytest.approx(0.10, rel=1e-4)
    assert snap["gross_profitability"] == pytest.approx(660_000_000.0 / 1_100_000_000.0, rel=1e-4)
    # Sloan operating cash accruals: (OCF 310M - NI 200M) / Assets 1.1B = +0.10
    assert snap["cash_accruals_ratio"] == pytest.approx(0.10, rel=1e-4)


def test_sec_piotroski_f_score_is_exact_and_causal():
    from strategies._sec_fundamentals import FundamentalTimeline, _extract_raw_fact_series
    from time_utils import to_day_i64

    companyfacts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2022-01-01", "end": "2022-12-31", "filed": "2023-02-15", "val": 900.0},
                            {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-15", "val": 1_000.0},
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 1_200.0},
                        ]
                    }
                },
                "GrossProfit": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-15", "val": 500.0},  # 50.0%
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 660.0},  # 55.0% (+)
                        ]
                    }
                },
                "OperatingIncomeLoss": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-15", "val": 180.0},
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 240.0},
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-15", "val": 100.0},  # ROA = 100/950 = 10.5%
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 150.0},  # ROA = 150/1000 = 15.0% (+)
                        ]
                    }
                },
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-15", "val": 140.0},
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 220.0},  # CFO>0 (+), CFO>NI (+)
                        ]
                    }
                },
                "PaymentsToAcquirePropertyPlantAndEquipment": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-15", "val": 40.0},
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 50.0},
                        ]
                    }
                },
                "WeightedAverageNumberOfDilutedSharesOutstanding": {
                    "units": {
                        "shares": [
                            {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-15", "val": 100.0},
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 98.0},  # buyback (+)
                        ]
                    }
                },
                "CashAndCashEquivalentsAtCarryingValue": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "end": "2022-12-31", "filed": "2023-02-15", "val": 80.0},
                            {"form": "10-K", "end": "2023-12-31", "filed": "2024-02-15", "val": 100.0},
                            {"form": "10-K", "end": "2024-12-31", "filed": "2025-02-15", "val": 180.0},
                        ]
                    }
                },
                "LongTermDebtNoncurrent": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "end": "2023-12-31", "filed": "2024-02-15", "val": 200.0},  # 20%
                            {"form": "10-K", "end": "2024-12-31", "filed": "2025-02-15", "val": 150.0},  # 13.6% (dLev <= 0 +)
                        ]
                    }
                },
                "Assets": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "end": "2022-12-31", "filed": "2023-02-15", "val": 950.0},
                            {"form": "10-K", "end": "2023-12-31", "filed": "2024-02-15", "val": 1_000.0},
                            {"form": "10-K", "end": "2024-12-31", "filed": "2025-02-15", "val": 1_100.0},
                        ]
                    }
                },
                "AssetsCurrent": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "end": "2023-12-31", "filed": "2024-02-15", "val": 300.0},  # CR = 1.5
                            {"form": "10-K", "end": "2024-12-31", "filed": "2025-02-15", "val": 400.0},  # CR = 2.0 (+)
                        ]
                    }
                },
                "LiabilitiesCurrent": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "end": "2023-12-31", "filed": "2024-02-15", "val": 200.0},
                            {"form": "10-K", "end": "2024-12-31", "filed": "2025-02-15", "val": 200.0},
                        ]
                    }
                },
                "StockholdersEquity": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "end": "2022-12-31", "filed": "2023-02-15", "val": 500.0},
                            {"form": "10-K", "end": "2023-12-31", "filed": "2024-02-15", "val": 600.0},
                            {"form": "10-K", "end": "2024-12-31", "filed": "2025-02-15", "val": 750.0},
                        ]
                    }
                },
            }
        }
    }
    tl = FundamentalTimeline.from_raw_series(_extract_raw_fact_series(companyfacts))
    assert tl is not None

    # Before FY2024 filing, only FY2023 is visible (zero lookahead)
    snap_2024 = tl.as_of(to_day_i64(pd.Timestamp("2025-02-01")))
    assert snap_2024 is not None
    assert snap_2024["ttm_revenue"] == pytest.approx(1_000.0)
    assert snap_2024["piotroski_available"] < 9.0

    # After FY2024 filing, all 9 Piotroski signals pass: ROA+, CFO+, dROA+, Accruals+, dLev<=0, dCR+, no dilution, dGM+, dAT+
    snap_2025 = tl.as_of(to_day_i64(pd.Timestamp("2025-03-01")))
    assert snap_2025 is not None
    assert snap_2025["piotroski_available"] == pytest.approx(9.0)
    assert snap_2025["piotroski_score"] == pytest.approx(9.0)
    assert snap_2025["current_ratio"] == pytest.approx(2.0)
    assert snap_2025["prev_current_ratio"] == pytest.approx(1.5)


def test_backtest_lookup_is_strictly_causal():
    """Future prices later in precomputed history must never leak out of _lookup_bar_at_date."""
    from portfolio_bot import _lookup_bar_at_date
    from time_utils import to_day_i64

    class _CausalDummyStrategy(BaseStrategy):
        name = "causal_dummy"
        timeframe = "daily"

        def prepare_config(self, timeframe=None, max_tickers=None):
            return BaseStrategyConfig(timeframe=self.enforce_timeframe(timeframe), max_tickers=max_tickers)

        def evaluate_entry(self, df, as_of_day, cfg, **kwargs):
            return {"date": None}

    dates = pd.bdate_range("2024-01-02", periods=280)
    closes = [100.0] * 260 + [1000.0] * 20  # 10x future jump after bar 260
    df = pd.DataFrame({
        "Date": dates,
        "Open": closes,
        "High": [c * 1.01 for c in closes],
        "Low": [c * 0.99 for c in closes],
        "Close": closes,
        "Volume": [2_000_000.0] * 280,
    })
    df.attrs["ticker"] = "GWW"

    strat = _CausalDummyStrategy()
    cfg = strat.prepare_config()
    precomp = strat.precompute_history(df, dates[-1], cfg)
    assert precomp is not None

    as_of = dates[255]
    as_of_d = to_day_i64(as_of)
    hit = _lookup_bar_at_date(
        ticker="GWW",
        session_date=as_of,
        session_day_i64=as_of_d,
        raw_market_data=None,
        precomputed_universe={"GWW": precomp},
        qqq_bars=None,
        strategy=strat,
        cfg=cfg,
        is_backtest=True,
    )
    assert hit is not None
    causal_bars = hit[5]
    assert causal_bars is not None
    assert len(causal_bars) == 256
    assert float(causal_bars["Close"].iloc[-1]) == pytest.approx(100.0)


def test_sec_sector_flag_avoids_operating_company_false_positives():
    from strategies._sec_fundamentals import _extract_raw_fact_series

    def _facts(entries: dict[str, list[dict]]) -> dict:
        return {"facts": {"us-gaap": {k: {"units": {"USD": v}} for k, v in entries.items()}}}

    cogs_history = [
        {"form": "10-K", "start": f"{yr}-01-01", "end": f"{yr}-12-31", "filed": f"{yr + 1}-02-01", "val": 100.0}
        for yr in range(2020, 2024)
    ]

    # Cash-rich tech/consumer/industrial firm with interest income, customer Deposits, and captive-finance loans
    operating_tech = _facts({
        "CostOfRevenue": cogs_history,
        "InterestAndDividendIncomeOperating": [{"form": "10-K", "val": 5.0}],
        "Deposits": [{"form": "10-K", "val": 10.0}],
        "LoansAndLeasesReceivableNetReportedAmount": [{"form": "10-K", "val": 2.0}],
    })
    assert _extract_raw_fact_series(operating_tech)["sec_sector_flag"] == 0.0

    # Real bank (no COGS/GrossProfit, reports DepositsDomestic)
    bank = _facts({"DepositsDomestic": [{"form": "10-K", "val": 1_000.0}]})
    assert _extract_raw_fact_series(bank)["sec_sector_flag"] == 1.0

    # Insurer (flagged even if ancillary COGS exists)
    insurer = _facts({"CostOfRevenue": cogs_history, "PremiumsEarnedNet": [{"form": "10-K", "val": 500.0}]})
    assert _extract_raw_fact_series(insurer)["sec_sector_flag"] == 1.0

    # REIT and regulated utility remain excluded
    reit = _facts({"RealEstateInvestmentPropertyNet": [{"form": "10-K", "val": 800.0}]})
    assert _extract_raw_fact_series(reit)["sec_sector_flag"] == 2.0
    utility = _facts({"RegulatedOperatingRevenueElectric": [{"form": "10-K", "val": 600.0}]})
    assert _extract_raw_fact_series(utility)["sec_sector_flag"] == 3.0


def test_sec_stale_gross_profit_falls_back_to_cost_of_revenue():
    from strategies._sec_fundamentals import FundamentalTimeline, _extract_raw_fact_series
    from time_utils import to_day_i64

    companyfacts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2020-01-01", "end": "2020-12-31", "filed": "2021-02-15", "val": 100.0},
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 1_000.0},
                        ]
                    }
                },
                "GrossProfit": {
                    "units": {
                        "USD": [
                            # Stale FY2020 tag; company later switched to CostOfRevenue
                            {"form": "10-K", "start": "2020-01-01", "end": "2020-12-31", "filed": "2021-02-15", "val": 50.0},
                        ]
                    }
                },
                "CostOfRevenue": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 300.0},
                        ]
                    }
                },
                "OperatingIncomeLoss": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 250.0},
                        ]
                    }
                },
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-15", "val": 280.0},
                        ]
                    }
                },
                "CashAndCashEquivalentsAtCarryingValue": {
                    "units": {
                        "USD": [{"form": "10-K", "end": "2024-12-31", "filed": "2025-02-15", "val": 100.0}]
                    }
                },
                "Assets": {
                    "units": {
                        "USD": [{"form": "10-K", "end": "2024-12-31", "filed": "2025-02-15", "val": 900.0}]
                    }
                },
                "StockholdersEquity": {
                    "units": {
                        "USD": [{"form": "10-K", "end": "2024-12-31", "filed": "2025-02-15", "val": 500.0}]
                    }
                },
            }
        }
    }
    tl = FundamentalTimeline.from_raw_series(_extract_raw_fact_series(companyfacts))
    assert tl is not None
    snap = tl.as_of(to_day_i64(pd.Timestamp("2025-03-01")))
    assert snap is not None
    assert snap["ttm_gross_profit"] == pytest.approx(700.0)
    assert snap["gross_margin"] == pytest.approx(0.70)


def _build_ohlcv_from_anchors(anchors: list[tuple[int, float]], volume: float = 1_500_000.0) -> pd.DataFrame:
    """Linearly interpolate daily OHLCV bars between `(bar_index, price)` anchors."""
    total = anchors[-1][0] + 1
    closes = [0.0] * total
    for (i0, p0), (i1, p1) in zip(anchors, anchors[1:]):
        span = i1 - i0
        for k in range(span + 1):
            frac = k / float(span) if span > 0 else 0.0
            closes[i0 + k] = p0 + (p1 - p0) * frac
    dates = pd.bdate_range("2024-01-02", periods=total)
    return pd.DataFrame({
        "Date": dates,
        "Open": closes,
        "High": [c + 0.5 for c in closes],
        "Low": [max(0.5, c - 0.5) for c in closes],
        "Close": closes,
        "Volume": [volume] * total,
    })


def _make_adaptive_base_df(
    anchors: list[tuple[int, float]],
    panic_range: tuple[int, int] | None = (195, 220),
    panic_spread: float = 3.0,
    ticker: str = "BASE",
) -> pd.DataFrame:
    df = _build_ohlcv_from_anchors(anchors)
    if panic_range is not None:
        lo_i, hi_i = panic_range
        mask = (df.index >= lo_i) & (df.index <= hi_i)
        df.loc[mask, "High"] = df.loc[mask, "Close"] + panic_spread
        df.loc[mask, "Low"] = (df.loc[mask, "Close"] - panic_spread).clip(lower=0.5)
    df.attrs["ticker"] = ticker
    return df


def _build_etf_df(
    ticker: str,
    closes: np.ndarray,
    *,
    dates: pd.DatetimeIndex | None = None,
    start_date: str = "2023-01-02",
    volume: float = 2_000_000.0,
) -> pd.DataFrame:
    """Deterministic OHLCV fixture for ETF regime-leverage strategy tests."""
    c = np.asarray(closes, dtype=float)
    dt_idx = dates if dates is not None else pd.bdate_range(start_date, periods=len(c))
    df = pd.DataFrame({
        "Date": dt_idx,
        "Open": c * 0.999,
        "High": c * 1.005,
        "Low": c * 0.995,
        "Close": c,
        "Volume": np.full(len(c), volume, dtype=float),
    })
    df.attrs["ticker"] = ticker
    return df


def _make_regime_closes() -> tuple[np.ndarray, int, int, int, int]:
    """
    Build a deterministic QQQ close path with 4 clear milestones:
      - idx_calm: steady uptrend (SMA50 > SMA200, low vol <= 28%) -> calm_bull
      - idx_hyst_up: elevated vol ~29% inside hysteresis band (24%..32%) -> stays calm_bull
      - idx_high_vol: sharp spike vol > 32% while SMA50 >= SMA200 -> high_vol_bull
      - idx_bear: sustained selloff so SMA50 < SMA200 -> defensive
    """
    closes = [100.0]
    # 220 calm rising bars
    for _ in range(220):
        closes.append(closes[-1] * 1.0025)
    idx_calm = len(closes) - 1

    # 20 alternating bars with ~1.83% daily move (~29% annualized vol): inside (24%, 32%)
    for i in range(20):
        r = 0.0183 if i % 2 == 0 else -0.0180
        closes.append(closes[-1] * math.exp(r))
    idx_hyst_up = len(closes) - 1

    # 20 alternating bars with ~2.6% daily move (~41% annualized vol): exceeds 32%
    for i in range(20):
        r = 0.026 if i % 2 == 0 else -0.0255
        closes.append(closes[-1] * math.exp(r))
    idx_high_vol = len(closes) - 1

    # 90-bar selloff to drive SMA50 firmly below SMA200
    for _ in range(90):
        closes.append(closes[-1] * 0.992)
    idx_bear = len(closes) - 1

    return np.asarray(closes, dtype=float), idx_calm, idx_hyst_up, idx_high_vol, idx_bear


def test_regime_leverage_defaults_and_universe_contracts():
    from strategies.regime_leverage import (
        TqqqQqqEmaRelVolStrategy,
        TqqqQqqStayRelVolStrategy,
    )
    from telegram_report import format_report_text

    cases = [
        (TqqqQqqStayRelVolStrategy(), "tqqq_qqq_stay_relvol", 50, "sma", True, False, (("QQQ", 1.0),), 1, ["QQQ", "TQQQ"]),
        (TqqqQqqEmaRelVolStrategy(), "tqqq_qqq_ema_relvol", 50, "ema", True, False, (("GLD", 0.5), ("SHY", 0.5)), 2, ["QQQ", "TQQQ", "GLD", "SHY"]),
    ]
    for strat, exp_name, exp_fast, exp_ma, exp_trend, exp_pos_ret, exp_def, exp_max_pos, exp_univ in cases:
        cfg = strat.prepare_config()
        assert strat.name == exp_name
        assert strat.timeframe == "daily"
        assert strat.universe_scope == "custom"
        assert cfg.bull_ticker == "TQQQ"
        assert cfg.mid_ticker == "QQQ"
        assert cfg.defensive_weights == exp_def
        assert cfg.fast_sma == exp_fast
        assert cfg.slow_sma == 200
        assert cfg.ma_type == exp_ma
        assert cfg.use_trend_filter is exp_trend
        assert cfg.vol_window == 20
        assert cfg.rel_vol_window == 252
        assert cfg.vol_cap == pytest.approx(1.0)
        assert cfg.vol_hyst == pytest.approx(0.30)
        assert cfg.require_neg_ret_for_vol_exit is True
        assert cfg.require_pos_ret_for_vol_entry is exp_pos_ret
        assert cfg.catastrophe_stop_pct == 0.0
        assert strat.max_positions(cfg) == exp_max_pos
        assert strat.max_position_weight(cfg) == pytest.approx(1.0)
        assert strat.max_positions_per_sector(cfg) is None
        assert strat.extra_reference_tickers(cfg) == ["QQQ"]
        assert strat.min_history_bars(cfg) == 2
        tickers, sec_map = strat.custom_universe(cfg)
        assert tickers == exp_univ
        assert all(tk in sec_map for tk in exp_univ)
        assert strat.initial_stop_price({"initial_stop": 0.0}) == 0.0

    # Target weights & sizing support both 100% bull and 50%/50% defensive slots
    hedged = TqqqQqqEmaRelVolStrategy()
    cfg_f = hedged.prepare_config()
    assert cfg_f.target_weights_for_state("calm_bull") == {"TQQQ": 1.0}
    assert cfg_f.target_weights_for_state("high_vol_bull") == {"QQQ": 1.0}
    assert cfg_f.target_weights_for_state("defensive") == {"GLD": 0.5, "SHY": 0.5}
    assert hedged.entry_notional_pct({"target_weight": 0.5}, cfg_f) == pytest.approx(0.5)
    assert hedged.entry_notional_pct({}, cfg_f) == pytest.approx(1.0)

    shares_full, fill_full, _ = compute_shares_for_notional_pct(
        equity=100_000.0,
        cash=100_000.0,
        raw_entry_price=100.0,
        target_pct=1.0,
        avg_dollar_volume=1_000_000_000.0,
        max_position_weight=hedged.max_position_weight(cfg_f),
    )
    assert shares_full > 990 and shares_full * fill_full <= 100_000.0

    # Report renders cleanly when initial_stop == 0.0 (pure regime exits)
    fake_state = {
        "metadata": {"strategy": "tqqq_qqq_stay_relvol", "account_id": "tqqq_qqq_stay_relvol", "timeframe": "daily", "mode": "backtest", "max_positions": 1, "last_processed_date": "2026-12-11"},
        "summary": {
            "total_equity": 100_000.0, "cash": 0.0, "invested_value": 100_000.0,
            "total_profit_usd": 0.0, "total_return_pct": 0.0, "win_rate_pct": 0.0,
            "wins": 0, "losses": 0, "total_trades": 1, "profit_factor": 0.0,
            "payoff_ratio": 0.0, "avg_r_multiple": 0.0, "avg_win_usd": 0.0, "avg_loss_usd": 0.0,
            "avg_duration_days": 0.0, "avg_duration_bars": 0.0, "sharpe_ratio": 0.0,
            "current_drawdown_pct": 0.0, "current_drawdown_usd": 0.0,
            "max_drawdown_pct": 0.0, "max_drawdown_usd": 0.0,
            "paid_tax_usd": 0.0, "paid_tax_ils": 0.0, "active_loss_carryforward_ils": 0.0,
        },
        "open_positions": [{
            "ticker": "TQQQ", "shares": 1000, "entry_date": "2026-12-01",
            "entry_price": 100.0, "current_price": 105.0,
            "unrealized_pnl_pct": 5.0, "unrealized_pnl_usd": 5000.0,
            "current_stop": 0.0, "initial_stop": 0.0,
        }],
        "closed_trades": [], "equity_curve": [], "last_run_report": {},
    }
    txt = format_report_text(fake_state)
    assert "TQQQ" in txt


def test_regime_leverage_state_machine_hysteresis_and_causality(monkeypatch):
    from strategies.regime_leverage import (
        STATE_CALM_BULL,
        STATE_DEFENSIVE,
        STATE_HIGH_VOL_BULL,
        TqqqQqqStayRelVolStrategy,
        _compute_regime_state,
    )

    closes, idx_calm, idx_hyst_up, idx_high_vol, idx_bear = _make_regime_closes()

    # Too few bars -> None
    assert _compute_regime_state(closes[:199])[0] is None

    st_calm, diag_calm = _compute_regime_state(closes[: idx_calm + 1])
    assert st_calm == STATE_CALM_BULL
    assert diag_calm["sma_fast"] > diag_calm["sma_slow"]
    assert diag_calm["vol_ann"] <= 0.28

    # Hysteresis band (0.24..0.32): stays calm_bull once already in calm_bull
    st_hyst, diag_hyst = _compute_regime_state(closes[: idx_hyst_up + 1])
    assert 0.24 < diag_hyst["vol_ann"] < 0.32
    assert st_hyst == STATE_CALM_BULL

    # Vol spike > 0.32 while SMA50 >= SMA200 steps down to high_vol_bull
    st_hv, diag_hv = _compute_regime_state(closes[: idx_high_vol + 1])
    assert diag_hv["vol_ann"] > 0.32
    assert diag_hv["sma_fast"] >= diag_hv["sma_slow"]
    assert st_hv == STATE_HIGH_VOL_BULL

    # Cool-down below 0.24 returns to calm_bull
    cool_tail = [closes[idx_high_vol]]
    for _ in range(25):
        cool_tail.append(cool_tail[-1] * 1.001)
    st_cool, diag_cool = _compute_regime_state(np.concatenate([closes[: idx_high_vol + 1], cool_tail[1:]]))
    assert diag_cool["vol_ann"] < 0.24
    assert st_cool == STATE_CALM_BULL

    # Death cross transitions cleanly to defensive
    st_bear, diag_bear = _compute_regime_state(closes[: idx_bear + 1])
    assert diag_bear["sma_fast"] < diag_bear["sma_slow"]
    assert st_bear == STATE_DEFENSIVE

    # Parity between evaluate_entry, evaluate_precomputed_entry, and zero lookahead
    strat = TqqqQqqStayRelVolStrategy()
    monkeypatch.setenv("RL_REL_VOL_WINDOW", "0")
    monkeypatch.setenv("RL_MA_TYPE", "sma")
    monkeypatch.setenv("RL_VOL_CAP", "0.28")
    monkeypatch.setenv("RL_VOL_HYST", "0.04")
    monkeypatch.setenv("RL_REQUIRE_NEG_RET", "0")
    cfg = strat.prepare_config()
    dates = pd.bdate_range("2023-01-02", periods=len(closes))
    qqq_df = _build_etf_df("QQQ", closes, dates=dates)
    tqqq_df = _build_etf_df("TQQQ", closes * 0.5, dates=dates)
    strat.set_qqq_data(qqq_df)

    as_of = dates[idx_calm]
    pre = strat.precompute_history(tqqq_df, dates[-1], cfg)
    assert pre is not None
    sig_live = strat.evaluate_entry(tqqq_df.iloc[: idx_calm + 1], as_of, cfg)
    sig_pre = strat.evaluate_precomputed_entry(pre, idx_calm, cfg)
    assert sig_live["date"] == as_of.strftime("%Y-%m-%d")
    assert sig_pre is not None and sig_pre["date"] == sig_live["date"]
    assert sig_live["regime_state"] == sig_pre["regime_state"] == STATE_CALM_BULL
    assert sig_live["target_weight"] == sig_pre["target_weight"] == pytest.approx(1.0)
    assert sig_live["initial_stop"] == 0.0

    # Zero lookahead: wildly mutating future QQQ bars cannot alter earlier state
    qqq_mut = qqq_df.copy()
    qqq_mut.loc[idx_calm + 1 :, "Close"] = 1.0
    strat.set_qqq_data(qqq_mut)
    strat._regime_cache.clear()
    st_mut, _ = strat.current_regime(as_of, cfg)
    assert st_mut == STATE_CALM_BULL

    # Env overrides configure SMA and vol parameters cleanly
    monkeypatch.setenv("RL_FAST_SMA", "40")
    monkeypatch.setenv("RL_SLOW_SMA", "180")
    monkeypatch.setenv("RL_VOL_WINDOW", "15")
    monkeypatch.setenv("RL_REL_VOL_WINDOW", "180")
    monkeypatch.setenv("RL_VOL_CAP", "0.25")
    monkeypatch.setenv("RL_VOL_HYST", "0.02")
    cfg_env = strat.prepare_config()
    assert cfg_env.fast_sma == 40
    assert cfg_env.slow_sma == 180
    assert cfg_env.vol_window == 15
    assert cfg_env.rel_vol_window == 180
    assert cfg_env.vol_cap == pytest.approx(0.25)
    assert cfg_env.vol_hyst == pytest.approx(0.02)


def test_regime_leverage_manage_position_exit_reasons(monkeypatch):
    from strategies.regime_leverage import TqqqQqqEmaRelVolStrategy

    closes, idx_calm, _, idx_high_vol, idx_bear = _make_regime_closes()
    dates = pd.bdate_range("2023-01-02", periods=len(closes))
    qqq_df = _build_etf_df("QQQ", closes, dates=dates)
    monkeypatch.setenv("RL_REL_VOL_WINDOW", "0")
    monkeypatch.setenv("RL_VOL_CAP", "0.28")
    monkeypatch.setenv("RL_VOL_HYST", "0.04")
    monkeypatch.setenv("RL_REQUIRE_NEG_RET", "0")
    monkeypatch.setenv("RL_MA_TYPE", "sma")
    strat = TqqqQqqEmaRelVolStrategy()
    cfg = strat.prepare_config()
    strat.set_qqq_data(qqq_df)

    # Holding TQQQ during calm bull -> HOLD
    assert strat.manage_position({"ticker": "TQQQ"}, pd.DataFrame(), dates[idx_calm], cfg) is None
    # Holding TQQQ during high-vol bull -> EXIT to QQQ
    ex_hv = strat.manage_position({"ticker": "TQQQ"}, pd.DataFrame(), dates[idx_high_vol], cfg)
    assert ex_hv == {"exit": True, "exit_reason": "REGIME_TO_QQQ"}
    # Holding QQQ during high-vol bull -> HOLD
    assert strat.manage_position({"ticker": "QQQ"}, pd.DataFrame(), dates[idx_high_vol], cfg) is None
    # Holding QQQ during death cross -> EXIT to defensive
    ex_def = strat.manage_position({"ticker": "QQQ"}, pd.DataFrame(), dates[idx_bear], cfg)
    assert ex_def == {"exit": True, "exit_reason": "REGIME_TO_DEFENSIVE"}
    # Holding GLD / SHY during defensive -> HOLD
    assert strat.manage_position({"ticker": "GLD"}, pd.DataFrame(), dates[idx_bear], cfg) is None
    assert strat.manage_position({"ticker": "SHY"}, pd.DataFrame(), dates[idx_bear], cfg) is None


def test_compact_v2_portfolio_state_round_trip(tmp_path):
    from portfolio_bot import create_empty_portfolio_state, load_portfolio_state, save_portfolio_state

    state = create_empty_portfolio_state("daily", strategy_name="tqqq_qqq_stay_relvol", account_id="tqqq_qqq_stay_relvol")
    state["equity_curve"] = [
        {
            "date": f"2025-01-{d:02d}",
            "equity": 100_000.0 + d * 123.4567,
            "equity_after_exit_tax": 100_000.0 + d * 95.1234,
            "cash": 50_000.0,
            "invested": 50_000.0 + d * 123.4567,
            "drawdown_pct": 0.0,
            "cumulative_tax_usd": 0.0,
            "benchmark_spy_norm": 100_000.0 + d * 50.0,
            "benchmark_spy_after_tax": 100_000.0 + d * 40.0,
            "benchmark_qqq_norm": None,
            "benchmark_qqq_after_tax": None,
            "benchmark_qld_norm": None,
            "benchmark_qld_after_tax": None,
            "benchmark_tqqq_norm": None,
            "benchmark_tqqq_after_tax": None,
        }
        for d in range(1, 21)
    ]
    state["closed_trades"] = [
        {
            "ticker": "ABC",
            "entry_price": 100.12345,
            "exit_price": 120.54321,
            "net_usd_gain": 200.123,
            "tax_delta_usd": 0.0,
            "loss_offset_applied_ils": 0.0,
            "is_cash_sweep": False,
            "stop_history": [{"ticker": "ABC", "date": "2025-01-05", "old_stop": 90.0, "new_stop": 100.25}],
        }
    ]
    compact_path = tmp_path / "compact.json"
    pretty_path = tmp_path / "pretty.json"
    save_portfolio_state(str(compact_path), state, compact=True)
    save_portfolio_state(str(pretty_path), state, compact=False)

    assert compact_path.stat().st_size < pretty_path.stat().st_size
    raw_disk = json.loads(compact_path.read_text(encoding="utf-8"))
    assert raw_disk["schema_version"] == "2.0"
    assert isinstance(raw_disk["equity_curve"], dict)
    assert "c" in raw_disk["equity_curve"] and "r" in raw_disk["equity_curve"]
    assert "tax_delta_usd" not in raw_disk["closed_trades"][0]
    assert "is_cash_sweep" not in raw_disk["closed_trades"][0]
    assert "ticker" not in raw_disk["closed_trades"][0]["stop_history"][0]
    # Original in-memory state must not be mutated
    assert isinstance(state["equity_curve"], list)

    loaded = load_portfolio_state(str(compact_path), "daily", strategy_name="tqqq_qqq_stay_relvol")
    assert isinstance(loaded["equity_curve"], list)
    assert len(loaded["equity_curve"]) == 20
    assert loaded["equity_curve"][0]["date"] == "2025-01-01"
    assert loaded["equity_curve"][0]["equity"] == pytest.approx(100_123.46)
    assert "benchmark_qqq_norm" not in loaded["equity_curve"][0]
    assert "benchmark_qld_norm" not in loaded["equity_curve"][0]
    assert "benchmark_tqqq_norm" not in loaded["equity_curve"][0]

    # Legacy 11-column compact file still loads cleanly without new QLD/TQQQ columns
    legacy_raw = json.loads(compact_path.read_text(encoding="utf-8"))
    legacy_raw["equity_curve"]["c"] = legacy_raw["equity_curve"]["c"][:11]
    legacy_raw["equity_curve"]["r"] = [row[:11] for row in legacy_raw["equity_curve"]["r"]]
    legacy_path = tmp_path / "legacy_11col.json"
    legacy_path.write_text(json.dumps(legacy_raw), encoding="utf-8")
    loaded_legacy = load_portfolio_state(str(legacy_path), "daily", strategy_name="tqqq_qqq_stay_relvol")
    assert len(loaded_legacy["equity_curve"]) == 20
    assert "benchmark_qld_norm" not in loaded_legacy["equity_curve"][0]


def test_regime_leverage_step_portfolio_session_rotations(monkeypatch):
    from strategies.regime_leverage import TqqqQqqEmaRelVolStrategy

    closes, idx_calm, _, idx_high_vol, idx_bear = _make_regime_closes()
    dates = pd.bdate_range("2023-01-02", periods=len(closes))
    fx = FxRateProvider(
        preload_history=False,
        static_rates={d.strftime("%Y-%m-%d"): 3.60 for d in dates},
    )
    monkeypatch.setenv("RL_REL_VOL_WINDOW", "0")
    monkeypatch.setenv("RL_VOL_CAP", "0.28")
    monkeypatch.setenv("RL_VOL_HYST", "0.04")
    monkeypatch.setenv("RL_REQUIRE_NEG_RET", "0")
    monkeypatch.setenv("RL_MA_TYPE", "sma")
    strat = TqqqQqqEmaRelVolStrategy()
    cfg = strat.prepare_config()
    tickers, sector_map = strat.custom_universe(cfg)

    def _market_slice(end_idx: int) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
        sub_dates = dates[: end_idx + 1]
        sub_c = closes[: end_idx + 1]
        mkt = {
            "QQQ": _build_etf_df("QQQ", sub_c, dates=sub_dates),
            "TQQQ": _build_etf_df("TQQQ", sub_c * 0.5, dates=sub_dates),
            "GLD": _build_etf_df("GLD", np.full(len(sub_c), 200.0), dates=sub_dates),
            "SHY": _build_etf_df("SHY", np.full(len(sub_c), 80.0), dates=sub_dates),
        }
        spy_df = mkt["QQQ"][["Date", "Close"]].copy()
        qqq_df = mkt["QQQ"][["Date", "Close"]].copy()
        return mkt, spy_df, qqq_df

    # 1) Calm bull -> allocates ~100% to TQQQ with initial_stop == 0.0
    state = create_empty_portfolio_state("daily", strategy_name=strat.name, account_id=strat.name)
    mkt_1, spy_1, qqq_1 = _market_slice(idx_calm)
    out_calm = step_portfolio_session(
        state=state,
        session_date=dates[idx_calm],
        raw_market_data=mkt_1,
        sector_map=sector_map,
        spy_bars=spy_1,
        sector_rs_map={},
        fx_provider=fx,
        cfg=cfg,
        is_backtest=True,
        allow_new_entries=True,
        log_verbose=False,
        strategy=strat,
        qqq_bars=qqq_1,
    )
    assert [p["ticker"] for p in out_calm["open_positions"]] == ["TQQQ"]
    assert out_calm["open_positions"][0]["initial_stop"] == 0.0

    # 2) High-vol bull -> exits TQQQ and rotates same session into QQQ (1x)
    mkt_2, spy_2, qqq_2 = _market_slice(idx_high_vol)
    out_hv = step_portfolio_session(
        state=out_calm,
        session_date=dates[idx_high_vol],
        raw_market_data=mkt_2,
        sector_map=sector_map,
        spy_bars=spy_2,
        sector_rs_map={},
        fx_provider=fx,
        cfg=cfg,
        is_backtest=True,
        allow_new_entries=True,
        log_verbose=False,
        strategy=strat,
        qqq_bars=qqq_2,
    )
    assert [p["ticker"] for p in out_hv["open_positions"]] == ["QQQ"]
    assert any(t["ticker"] == "TQQQ" and t["exit_reason"] == "REGIME_TO_QQQ" for t in out_hv["closed_trades"])

    # 3) Death cross -> exits QQQ and rotates same session into 50% GLD / 50% SHY
    mkt_3, spy_3, qqq_3 = _market_slice(idx_bear)
    out_def = step_portfolio_session(
        state=out_hv,
        session_date=dates[idx_bear],
        raw_market_data=mkt_3,
        sector_map=sector_map,
        spy_bars=spy_3,
        sector_rs_map={},
        fx_provider=fx,
        cfg=cfg,
        is_backtest=True,
        allow_new_entries=True,
        log_verbose=False,
        strategy=strat,
        qqq_bars=qqq_3,
    )
    assert set(p["ticker"] for p in out_def["open_positions"]) == {"GLD", "SHY"}
    assert any(t["ticker"] == "QQQ" and t["exit_reason"] == "REGIME_TO_DEFENSIVE" for t in out_def["closed_trades"])
    assert all(tk in tickers for tk in ["QQQ", "TQQQ", "GLD", "SHY"])


def test_tqqq_qqq_ema_and_sma_relvol_strategies(monkeypatch):
    from strategies.regime_leverage import (
        STATE_CALM_BULL,
        STATE_DEFENSIVE,
        STATE_HIGH_VOL_BULL,
        TqqqQqqEmaRelVolStrategy,
        TqqqQqqStayRelVolStrategy,
        _compute_regime_state,
    )

    ema_strat = TqqqQqqEmaRelVolStrategy()
    sma_strat = TqqqQqqStayRelVolStrategy()
    ema_cfg = ema_strat.prepare_config()
    sma_cfg = sma_strat.prepare_config()

    assert ema_strat.name == "tqqq_qqq_ema_relvol"
    assert ema_cfg.ma_type == "ema"
    assert ema_cfg.rel_vol_window == 252
    assert ema_cfg.vol_cap == pytest.approx(1.0)
    assert ema_cfg.vol_hyst == pytest.approx(0.30)
    assert ema_cfg.bull_ticker == "TQQQ"
    assert ema_cfg.mid_ticker == "QQQ"
    assert ema_strat.custom_universe(ema_cfg)[0] == ["QQQ", "TQQQ", "GLD", "SHY"]

    assert sma_strat.name == "tqqq_qqq_stay_relvol"
    assert sma_cfg.ma_type == "sma"
    assert sma_cfg.rel_vol_window == 252
    assert sma_cfg.vol_cap == pytest.approx(1.0)
    assert sma_cfg.vol_hyst == pytest.approx(0.30)
    assert sma_cfg.bull_ticker == "TQQQ"
    assert sma_strat.custom_universe(sma_cfg)[0] == ["QQQ", "TQQQ"]

    # Too short for trailing 252d vol baseline -> None
    short_closes = np.array([100.0 * (1.001 ** i) for i in range(252)], dtype=float)
    assert _compute_regime_state(short_closes, rel_vol_window=252)[0] is None

    # Build noisy baseline -> calm 20 bars -> high-vol 20 bars -> sharp drop
    closes = [100.0]
    for i in range(250):
        r = 0.012 if i % 2 == 0 else -0.010
        closes.append(closes[-1] * math.exp(r))
    for i in range(20):
        r = 0.007 if i % 2 == 0 else -0.005
        closes.append(closes[-1] * math.exp(r))
    arr_calm = np.asarray(closes, dtype=float)
    st_ec, d_ec = _compute_regime_state(arr_calm, rel_vol_window=252, vol_cap=1.0, vol_hyst=0.30, ma_type="ema")
    assert st_ec == STATE_CALM_BULL
    assert d_ec["vol_ratio"] < 0.70

    # Verify exact recursive EMA definition matches ewm(span=50, adjust=False)
    expected_ef = float(arr_calm[0])
    kf = 2.0 / 51.0
    for px in arr_calm[1:]:
        expected_ef = kf * float(px) + (1.0 - kf) * expected_ef
    assert d_ec["ma_fast"] == pytest.approx(expected_ef, rel=1e-9)

    for i in range(20):
        r = 0.025 if i % 2 == 0 else -0.024
        closes.append(closes[-1] * math.exp(r))
    st_ehv, d_ehv = _compute_regime_state(
        np.asarray(closes, dtype=float), rel_vol_window=252, vol_cap=1.0, vol_hyst=0.30, ma_type="ema"
    )
    assert st_ehv == STATE_HIGH_VOL_BULL
    assert d_ehv["vol_ratio"] > 1.30

    for _ in range(110):
        closes.append(closes[-1] * 0.992)
    st_ed, _ = _compute_regime_state(
        np.asarray(closes, dtype=float), rel_vol_window=252, vol_cap=1.0, vol_hyst=0.30, ma_type="ema"
    )
    assert st_ed == STATE_DEFENSIVE

    with pytest.raises(ValueError, match="Invalid ma_type"):
        _compute_regime_state(arr_calm, ma_type="wma")

    monkeypatch.setenv("RL_MA_TYPE", "ema")
    assert sma_strat.prepare_config().ma_type == "ema"
    monkeypatch.setenv("RL_MA_TYPE", "sma")
    assert ema_strat.prepare_config().ma_type == "sma"


def test_tqqq_stay_relvol_holds_qqq_across_death_cross():
    from strategies.regime_leverage import TqqqQqqStayRelVolStrategy

    for cls, expected_name, expected_ma, expected_hyst in [
        (TqqqQqqStayRelVolStrategy, "tqqq_qqq_stay_relvol", "sma", 0.30),
    ]:
        strat = cls()
        cfg = strat.prepare_config("daily")
        assert strat.name == expected_name
        assert cfg.ma_type == expected_ma
        assert cfg.rel_vol_window == 252
        assert cfg.vol_hyst == pytest.approx(expected_hyst)
        assert cfg.bull_ticker == "TQQQ"
        assert cfg.mid_ticker == "QQQ"
        assert cfg.defensive_weights == (("QQQ", 1.0),)
        assert cfg.max_open_positions == 1
        assert strat.custom_universe(cfg)[0] == ["QQQ", "TQQQ"]
        assert cfg.target_weights_for_state(STATE_CALM_BULL) == {"TQQQ": 1.0}
        assert cfg.target_weights_for_state(STATE_HIGH_VOL_BULL) == {"QQQ": 1.0}
        assert cfg.target_weights_for_state(STATE_DEFENSIVE) == {"QQQ": 1.0}

        # Build downward trend into death cross -> manage_position must HOLD QQQ (no taxable exit)
        closes = [100.0]
        for _ in range(250):
            closes.append(closes[-1] * 1.001)
        for _ in range(120):
            closes.append(closes[-1] * 0.992)
        dates = pd.date_range("2020-01-01", periods=len(closes), freq="B")
        qqq_df = pd.DataFrame({"Date": dates, "Close": closes})
        strat.set_qqq_data(qqq_df)
        st, _ = strat.current_regime(dates[-1], cfg)
        assert st == STATE_DEFENSIVE
        assert strat.manage_position({"ticker": "QQQ"}, qqq_df, dates[-1], cfg) is None
        assert strat.manage_position({"ticker": "TQQQ"}, qqq_df, dates[-1], cfg)["exit"] is True


def test_directional_volatility_guard_skips_meltup_exits(monkeypatch):
    from strategies.regime_leverage import (
        STATE_CALM_BULL,
        STATE_HIGH_VOL_BULL,
        TqqqQqqStayRelVolStrategy,
        _compute_regime_state,
    )

    # 255 calm upward bars (so state enters calm_bull after 252-bar warmup),
    # then 20 high-vol bars whose net 20d return is strongly positive
    closes = [100.0]
    for _ in range(255):
        closes.append(closes[-1] * 1.001)
    for i in range(20):
        r = 0.032 if i % 2 == 0 else -0.020  # high realized vol, positive net drift
        closes.append(closes[-1] * math.exp(r))
    arr_up = np.asarray(closes, dtype=float)
    assert arr_up[-1] > arr_up[-21]

    # Symmetric exit steps down despite positive 20d return
    st_sym, d_sym = _compute_regime_state(
        arr_up, rel_vol_window=252, vol_cap=1.0, vol_hyst=0.30, ma_type="ema", require_neg_ret_for_vol_exit=False
    )
    assert d_sym["vol_ratio"] > 1.30
    assert st_sym == STATE_HIGH_VOL_BULL

    # Directional guard holds calm_bull while 20d return remains positive
    st_dir, _ = _compute_regime_state(
        arr_up, rel_vol_window=252, vol_cap=1.0, vol_hyst=0.30, ma_type="ema", require_neg_ret_for_vol_exit=True
    )
    assert st_dir == STATE_CALM_BULL

    # Once net 20d return flips negative with high vol, directional guard exits immediately
    arr_dn = np.append(arr_up, arr_up[-1] * 0.80)
    assert arr_dn[-1] < arr_dn[-21]
    st_dn, d_dn = _compute_regime_state(
        arr_dn, rel_vol_window=252, vol_cap=1.0, vol_hyst=0.30, ma_type="ema", require_neg_ret_for_vol_exit=True
    )
    assert d_dn["vol_ratio"] > 1.30
    assert st_dn == STATE_HIGH_VOL_BULL

    # Env override toggles the guard cleanly
    strat = TqqqQqqStayRelVolStrategy()
    assert strat.prepare_config().require_neg_ret_for_vol_exit is True
    monkeypatch.setenv("RL_REQUIRE_NEG_RET", "0")
    assert strat.prepare_config().require_neg_ret_for_vol_exit is False


def test_regime_engine_no_trend_filter_ignores_death_cross(monkeypatch):
    from strategies.regime_leverage import (
        STATE_CALM_BULL,
        STATE_DEFENSIVE,
        TqqqQqqStayRelVolStrategy,
        _compute_regime_state,
    )

    # Steady rise then calm, low-vol downtrend into death cross
    closes = [100.0]
    for _ in range(250):
        closes.append(closes[-1] * 1.001)
    for _ in range(120):
        closes.append(closes[-1] * 0.9985)
    arr = np.asarray(closes, dtype=float)

    st_trend, _ = _compute_regime_state(arr, rel_vol_window=252, vol_cap=1.0, vol_hyst=0.30, use_trend_filter=True)
    assert st_trend == STATE_DEFENSIVE

    st_no_ma, diag_no_ma = _compute_regime_state(arr, rel_vol_window=252, vol_cap=1.0, vol_hyst=0.30, use_trend_filter=False)
    assert diag_no_ma["ma_fast"] == 0.0
    assert diag_no_ma["ma_slow"] == 0.0
    assert st_no_ma == STATE_CALM_BULL

    strat = TqqqQqqStayRelVolStrategy()
    assert strat.prepare_config("daily").use_trend_filter is True
    monkeypatch.setenv("RL_USE_TREND_FILTER", "0")
    assert strat.prepare_config("daily").use_trend_filter is False


def test_regime_engine_pos_ret_entry_guard(monkeypatch):
    from strategies.regime_leverage import (
        STATE_CALM_BULL,
        STATE_HIGH_VOL_BULL,
        TqqqQqqStayRelVolStrategy,
        _compute_regime_state,
    )

    closes = [100.0]
    for i in range(140):
        r = 0.008 if i % 2 == 0 else -0.006
        closes.append(closes[-1] * math.exp(r))
    for i in range(20):
        r = 0.015 if i % 2 == 0 else -0.025
        closes.append(closes[-1] * math.exp(r))
    idx_spike = len(closes)
    for _ in range(25):
        closes.append(closes[-1] * math.exp(-0.001))
    idx_calm_neg = len(closes)
    for _ in range(25):
        closes.append(closes[-1] * math.exp(0.001))

    arr = np.asarray(closes, dtype=float)
    kwargs = dict(
        fast_sma=5,
        slow_sma=20,
        vol_window=20,
        rel_vol_window=100,
        vol_cap=1.0,
        vol_hyst=0.30,
        require_neg_ret_for_vol_exit=True,
        use_trend_filter=False,
    )

    st_spike, diag_spike = _compute_regime_state(arr[:idx_spike], require_pos_ret_for_vol_entry=True, **kwargs)
    assert diag_spike["vol_ratio"] > 1.30
    assert st_spike == STATE_HIGH_VOL_BULL

    st_off, diag_neg = _compute_regime_state(arr[:idx_calm_neg], require_pos_ret_for_vol_entry=False, **kwargs)
    st_on, _ = _compute_regime_state(arr[:idx_calm_neg], require_pos_ret_for_vol_entry=True, **kwargs)
    assert diag_neg["vol_ratio"] < 0.70
    assert st_off == STATE_CALM_BULL
    assert st_on == STATE_HIGH_VOL_BULL

    st_pos, diag_pos = _compute_regime_state(arr, require_pos_ret_for_vol_entry=True, **kwargs)
    assert diag_pos["vol_ratio"] < 0.70
    assert st_pos == STATE_CALM_BULL

    strat = TqqqQqqStayRelVolStrategy()
    assert strat.prepare_config("daily").require_pos_ret_for_vol_entry is False
    monkeypatch.setenv("RL_REQUIRE_POS_RET", "1")
    assert strat.prepare_config("daily").require_pos_ret_for_vol_entry is True


def test_split_regime_leverage_weights_and_transitions(monkeypatch):
    from strategies.regime_leverage import (
        STATE_CALM_BULL,
        STATE_DEFENSIVE,
        STATE_HIGH_VOL_BULL,
        TqqqQqqSplitGrowthRelVolStrategy,
        TqqqQqqSplitHedgedRelVolStrategy,
    )

    hedged = TqqqQqqSplitHedgedRelVolStrategy()
    hcfg = hedged.prepare_config("daily")
    assert hcfg.max_open_positions == 4
    assert hcfg.universe_tickers() == ["QQQ", "TQQQ", "GLD", "SHY"]

    growth = TqqqQqqSplitGrowthRelVolStrategy()
    gcfg = growth.prepare_config("daily")
    assert gcfg.max_open_positions == 2
    assert gcfg.universe_tickers() == ["QQQ", "TQQQ"]

    # Provide a valid QQQ close series so current_regime_and_weights can iterate sleeves
    dates = pd.date_range("2024-01-02", periods=5, freq="B")
    hedged.set_qqq_data(pd.DataFrame({"Date": dates, "Close": [100.0] * len(dates)}))
    as_of = dates[-1]

    # Sleeve outputs: SMA=defensive (0.5 QQQ), EMA=defensive (0.25 GLD + 0.25 SHY)
    seq = iter([(STATE_DEFENSIVE, {"vol_ann": 0.25}), (STATE_DEFENSIVE, {"vol_ann": 0.25})])
    monkeypatch.setattr(hedged, "_sleeve_state", lambda *_a, **_kw: next(seq))
    st, weights, _ = hedged.current_regime_and_weights(as_of, hcfg)
    assert st == f"{STATE_DEFENSIVE}|{STATE_DEFENSIVE}"
    assert weights == pytest.approx({"QQQ": 0.5, "GLD": 0.25, "SHY": 0.25})

    # Unchanged target_weight ignores market drift (zero drift-rebalance tax)
    seq = iter([(STATE_DEFENSIVE, {}), (STATE_DEFENSIVE, {})])
    assert hedged.manage_position(
        {"ticker": "QQQ", "shares": 700, "current_price": 100.0, "target_weight": 0.5},
        pd.DataFrame(),
        as_of,
        hcfg,
        portfolio_equity=100_000.0,
    ) is None

    # Exits completely when target drops to 0.0
    seq = iter([(STATE_DEFENSIVE, {}), (STATE_DEFENSIVE, {})])
    res_exit = hedged.manage_position(
        {"ticker": "TQQQ", "shares": 100, "current_price": 50.0, "target_weight": 0.5},
        pd.DataFrame(),
        as_of,
        hcfg,
        portfolio_equity=100_000.0,
    )
    assert res_exit == {"exit": True, "exit_reason": "SPLIT_EXIT_TQQQ"}

    # Trims when sleeve target drops 1.0 -> 0.5 (calm|calm -> calm|high_vol)
    seq = iter([(STATE_CALM_BULL, {}), (STATE_HIGH_VOL_BULL, {})])
    res_trim = hedged.manage_position(
        {"ticker": "TQQQ", "shares": 1000, "current_price": 100.0, "target_weight": 1.0},
        pd.DataFrame(),
        as_of,
        hcfg,
        portfolio_equity=100_000.0,
    )
    assert res_trim is not None
    assert res_trim["trim_reason"] == "SPLIT_TRIM"
    assert res_trim["trim_pct"] == pytest.approx(0.5)
    assert res_trim["update_fields"]["target_weight"] == pytest.approx(0.5)

    # Adds when sleeve target rises 0.5 -> 1.0 (calm|high_vol -> calm|calm)
    seq = iter([(STATE_CALM_BULL, {}), (STATE_CALM_BULL, {})])
    res_add = hedged.manage_position(
        {"ticker": "TQQQ", "shares": 500, "current_price": 100.0, "target_weight": 0.5},
        pd.DataFrame(),
        as_of,
        hcfg,
        portfolio_equity=100_000.0,
    )
    assert res_add is not None
    assert res_add["add_reason"] == "SPLIT_ADD"
    assert res_add["add_pct"] == pytest.approx(0.5)
    assert res_add["add_update_fields"]["target_weight"] == pytest.approx(1.0)


def test_ultimate_relvol_strategy():
    from strategies.regime_leverage import UltimateRelVolStrategy, Xasset3xSplitRelVolStrategy
    from synthetic_etfs import SYNTHETIC_LEVERAGED_ETFS

    for tk, expected_u, expected_l in (
        ("TQQQ", "QQQ", 3.0),
        ("UPRO", "SPY", 3.0),
        ("UGL", "GLD", 2.0),
        ("TMF", "TLT", 3.0),
    ):
        assert tk in SYNTHETIC_LEVERAGED_ETFS
        assert SYNTHETIC_LEVERAGED_ETFS[tk].underlying == expected_u
        assert SYNTHETIC_LEVERAGED_ETFS[tk].leverage == expected_l

    ult = UltimateRelVolStrategy()
    cfg = ult.prepare_config("daily")
    assert ult.name == "ultimate_relvol"
    assert set(ult.extra_reference_tickers(cfg)) == {"QQQ", "SPY", "GLD"}
    u_tks, _ = ult.custom_universe(cfg)
    assert set(u_tks) == {"QQQ", "SPY", "GLD", "TQQQ", "SHY", "UPRO", "UGL"}

    dates = pd.date_range("1999-01-04", periods=320, freq="B")
    up_closes = np.array([100.0 * (1.002 ** i) for i in range(320)], dtype=float)
    dn_closes = np.concatenate([up_closes[:200], up_closes[199] * (0.992 ** np.arange(1, 121))])

    def _mk(cl: np.ndarray, tk: str) -> pd.DataFrame:
        df = pd.DataFrame({
            "Date": dates,
            "Open": cl,
            "High": cl * 1.01,
            "Low": cl * 0.99,
            "Close": cl,
            "Volume": np.full(len(cl), 5_000_000.0, dtype=float),
        })
        df.attrs["ticker"] = tk
        return df

    qqq_up = _mk(up_closes, "QQQ")
    spy_up = _mk(up_closes, "SPY")
    gld_up = _mk(up_closes, "GLD")
    qqq_dn = _mk(dn_closes, "QQQ")
    spy_dn = _mk(dn_closes, "SPY")
    gld_dn = _mk(dn_closes, "GLD")

    # Pre-GLD (1999-2004): 3 active sleeves scale cleanly to 1/3 each -> 2/3 TQQQ + 1/3 UPRO
    ult.set_reference_data({"QQQ": qqq_up, "SPY": spy_up}, cfg=cfg)
    st_pre, w_pre, _ = ult.current_regime_and_weights(dates[-1], cfg)
    assert st_pre == "calm_bull|calm_bull|calm_bull|na"
    assert w_pre == pytest.approx({"TQQQ": 2.0 / 3.0, "UPRO": 1.0 / 3.0})

    # Full calm bull (post-GLD): 50% TQQQ + 25% UPRO + 25% UGL
    ult.set_reference_data({"QQQ": qqq_up, "SPY": spy_up, "GLD": gld_up}, cfg=cfg)
    st_bull, w_bull, _ = ult.current_regime_and_weights(dates[-1], cfg)
    assert st_bull == "calm_bull|calm_bull|calm_bull|calm_bull"
    assert w_bull == pytest.approx({"TQQQ": 0.50, "UPRO": 0.25, "UGL": 0.25})

    # All-bear death cross: 25% QQQ stay + 12.5% GLD + 62.5% SHY
    ult.set_reference_data({"QQQ": qqq_dn, "SPY": spy_dn, "GLD": gld_dn}, cfg=cfg)
    st_bear, w_bear, _ = ult.current_regime_and_weights(dates[-1], cfg)
    assert st_bear == "defensive|defensive|defensive|defensive"
    assert w_bear == pytest.approx({"QQQ": 0.25, "GLD": 0.125, "SHY": 0.625})

    # Ensure standalone SPY/GLD sleeves match ultimate_relvol parameters 1:1
    from strategies.regime_leverage import UglGldEmaRelVolStrategy, UproSpyEmaRelVolStrategy

    spy_s = UproSpyEmaRelVolStrategy()
    spy_cfg = spy_s.prepare_config("daily")
    assert spy_s.extra_reference_tickers(spy_cfg) == ["SPY"]
    assert spy_cfg.target_weights_for_state("calm_bull") == {"UPRO": 1.0}
    assert spy_cfg.target_weights_for_state("high_vol_bull") == {"SPY": 1.0}
    assert spy_cfg.target_weights_for_state("defensive") == {"SHY": 1.0}

    gld_s = UglGldEmaRelVolStrategy()
    gld_cfg = gld_s.prepare_config("daily")
    assert gld_s.extra_reference_tickers(gld_cfg) == ["GLD"]
    assert gld_cfg.target_weights_for_state("calm_bull") == {"UGL": 1.0}
    assert gld_cfg.target_weights_for_state("high_vol_bull") == {"GLD": 1.0}
    assert gld_cfg.target_weights_for_state("defensive") == {"SHY": 1.0}

    # Ensure Xasset3xSplitRelVolStrategy partial-sleeve scaling stays intact
    split_s = Xasset3xSplitRelVolStrategy()
    split_cfg = split_s.prepare_config("daily")
    split_s.set_reference_data({"SPY": spy_up}, cfg=split_cfg)
    _, w_xa, _ = split_s.current_regime_and_weights(dates[-1], split_cfg)
    assert w_xa == pytest.approx({"UPRO": 1.0})


def test_synthetic_leveraged_etf_backfill_and_splice():
    from synthetic_etfs import (
        SYNTHETIC_LEVERAGED_ETFS,
        backfill_leveraged_etfs,
        extra_calendar_days_for_span,
        synthesize_leveraged_etf_bars,
        validate_synthetic_match,
    )

    # Lookback helper keeps standard post-2008 cache window intact and expands cleanly for 1999
    assert extra_calendar_days_for_span(3000, 3000) == 400
    assert extra_calendar_days_for_span(10604, 3000) > 2400

    dates = pd.date_range("2000-01-03", periods=80, freq="B")
    rng = np.random.default_rng(7)
    u_rets = rng.normal(0.0005, 0.015, size=len(dates))
    u_close = np.empty(len(dates), dtype=float)
    u_close[0] = 100.0
    for i in range(1, len(dates)):
        u_close[i] = u_close[i - 1] * (1.0 + u_rets[i])
    u_df = pd.DataFrame({
        "Date": dates,
        "Open": u_close * 0.998,
        "High": u_close * 1.008,
        "Low": u_close * 0.992,
        "Close": u_close,
        "Volume": np.full(len(dates), 50_000_000.0),
        "Dividends": np.zeros(len(dates)),
        "Stock Splits": np.zeros(len(dates)),
    })
    rf_df = pd.DataFrame({"Date": dates, "Close": np.full(len(dates), 4.50)})  # 4.50% T-Bill

    # Construct exact "real" TQQQ starting at bar 40 using the same daily-reset model
    spec = SYNTHETIC_LEVERAGED_ETFS["TQQQ"]
    full_syn, full_meta = synthesize_leveraged_etf_bars(spec, u_df, real_df=None, rf_df=rf_df, anchor_price=10.0)
    assert full_meta["n_synthetic_bars"] == len(dates)
    assert full_meta["n_real_bars"] == 0

    real_tqqq = full_syn.iloc[40:].reset_index(drop=True).copy()
    real_tqqq["Stock Splits"] = 0.0
    real_tqqq["Dividends"] = 0.0
    real_tqqq.loc[real_tqqq.index[10], "Stock Splits"] = 2.0  # preserve real column & split events

    spliced, meta = synthesize_leveraged_etf_bars(spec, u_df, real_df=real_tqqq, rf_df=rf_df)
    assert len(spliced) == len(dates)
    assert meta["n_synthetic_bars"] == 40
    assert meta["n_real_bars"] == len(real_tqqq)
    assert meta["first_real_date"] == real_tqqq["Date"].iloc[0].strftime("%Y-%m-%d")
    assert meta["rf_source"] == "^IRX"

    # Pre-inception synthetic bars match exact backward-chained prices & OHLC invariants
    assert np.allclose(spliced["Close"].iloc[:40].to_numpy(), full_syn["Close"].iloc[:40].to_numpy(), rtol=1e-9)
    assert np.all(spliced["High"] >= np.maximum(spliced["Open"], spliced["Close"]))
    assert np.all(spliced["Low"] <= np.minimum(spliced["Open"], spliced["Close"]))
    assert np.all(spliced["Low"] > 0.0)
    # Post-inception bars switch verbatim to real ETF data
    assert np.allclose(spliced["Close"].iloc[40:].to_numpy(), real_tqqq["Close"].to_numpy(), rtol=0.0, atol=0.0)
    assert float(spliced["Stock Splits"].iloc[50]) == 2.0
    assert np.all(spliced["Stock Splits"].iloc[:40] == 0.0)

    # Dollar volume matches underlying on synthetic rows
    u_dv = (u_df["Close"].iloc[:40] * u_df["Volume"].iloc[:40]).to_numpy()
    s_dv = (spliced["Close"].iloc[:40] * spliced["Volume"].iloc[:40]).to_numpy()
    assert np.allclose(s_dv, u_dv, rtol=1e-6)

    # Overlap validation detects near-exact replication
    ov = validate_synthetic_match(spec, real_tqqq, u_df, rf_df=rf_df)
    assert ov is not None
    assert ov["corr"] > 0.999999
    assert ov["rmse_bps"] < 0.01
    assert abs(ov["ann_bias_bps"]) < 1.0
    assert ov["real_beta"] == pytest.approx(3.0, abs=0.01)

    # Orchestrator backfills only when real start > sim start
    etf_raw = {"QQQ": u_df, "TQQQ": real_tqqq}
    raw_data = {"QQQ": u_df, "TQQQ": real_tqqq}
    meta_map = backfill_leveraged_etfs(
        etf_raw=etf_raw,
        spy_raw=None,
        start_ts=dates[0],
        end_ts=dates[-1],
        cfg=type("Cfg", (), {"use_adjusted_data": False})(),
        raw_data=raw_data,
        required_tickers=("QQQ", "TQQQ"),
        universe_tickers=("QQQ", "TQQQ"),
        fetch_rf_fn=lambda: rf_df,
    )
    assert "TQQQ" in meta_map
    assert len(etf_raw["TQQQ"]) == len(dates)
    assert len(raw_data["TQQQ"]) == len(dates)

    # Window starting on/after inception skips synthetic backfill completely
    meta_skip = backfill_leveraged_etfs(
        etf_raw={"QQQ": u_df, "TQQQ": real_tqqq},
        spy_raw=None,
        start_ts=dates[40],
        end_ts=dates[-1],
        cfg=type("Cfg", (), {"use_adjusted_data": False})(),
        required_tickers=("QQQ", "TQQQ"),
    )
    assert meta_skip == {}


def test_yfinance_sqlite_lock_retry_and_single_inflight_dedup(monkeypatch):
    import sqlite3
    import threading
    import time
    from scanner import _history_daily, _is_transient_yf_message, fetch_single_symbol_daily

    assert _is_transient_yf_message("OperationalError: database is locked") is True

    sample = pd.DataFrame(
        {"Open": [100.0], "High": [101.0], "Low": [99.0], "Close": [100.5], "Volume": [1_000_000.0]},
        index=pd.DatetimeIndex(["2026-12-24"], name="Date"),
    )
    calls = {"n": 0}

    class _FakeTicker:
        def __init__(self, symbol: str):
            self.symbol = symbol

        def history(self, **kwargs):
            calls["n"] += 1
            if calls["n"] < 3:
                raise sqlite3.OperationalError("database is locked")
            return sample.copy()

    monkeypatch.setattr("scanner.yf.Ticker", _FakeTicker)
    monkeypatch.setattr("scanner.time.sleep", lambda _s: None)
    out = _history_daily("SPY", "2020-01-01", "2026-12-25", auto_adjust=False)
    assert not out.empty
    assert calls["n"] == 3

    # Concurrent fetch_single_symbol_daily calls share one in-flight download
    inflight_calls = {"n": 0}
    lock = threading.Lock()
    results = []

    def fake_hist(symbol, start, end, auto_adjust):
        with lock:
            inflight_calls["n"] += 1
        time.sleep(0.05)
        return sample.copy()

    monkeypatch.setattr("scanner._history_daily", fake_hist)

    def _worker():
        results.append(fetch_single_symbol_daily("SPY", pd.Timestamp("2026-12-24"), lookback_days=100, auto_adjust=False))

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == 4
    assert inflight_calls["n"] == 1



def test_github_get_json_retries_transient_503_and_fails_fast_on_404():
    import requests
    from scanner import _github_get_json

    class _FakeResp:
        def __init__(self, status_code: int, payload=None, headers=None, text: str = ""):
            self.status_code = status_code
            self._payload = payload if payload is not None else []
            self.headers = headers or {}
            self.text = text

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                err = requests.HTTPError(f"{self.status_code} Server Error")
                err.response = self
                raise err

        def json(self):
            return self._payload

    calls = []
    sleeps = []

    def fake_503_then_ok(url, params=None, headers=None, timeout=30):
        calls.append(url)
        if len(calls) <= 4:
            hdrs = {"Retry-After": "2"} if len(calls) == 2 else {}
            return _FakeResp(503, headers=hdrs, text="Backend.max_conn reached")
        return _FakeResp(200, payload=[{"symbol": "AAPL"}])

    raw_url = "https://raw.githubusercontent.com/rreichel3/US-Stock-Symbols/deadbeef/amex/amex_full_tickers.json"
    with patch("scanner.requests.get", side_effect=fake_503_then_ok):
        with patch("scanner.time.sleep", side_effect=lambda s: sleeps.append(s)):
            data = _github_get_json(raw_url, timeout=30)

    assert data == [{"symbol": "AAPL"}]
    assert len(calls) == 5
    assert sleeps[1] == pytest.approx(2.0)

    # Non-transient 404 must fail immediately without retrying
    calls_404 = []
    def fake_404(url, params=None, headers=None, timeout=30):
        calls_404.append(url)
        return _FakeResp(404, text="Not Found")

    with patch("scanner.requests.get", side_effect=fake_404):
        with patch("scanner.time.sleep", side_effect=lambda s: sleeps.append(s)):
            with pytest.raises(requests.HTTPError):
                _github_get_json(raw_url, timeout=30)
    assert len(calls_404) == 1


def test_yfinance_throttled_empty_frame_is_retried_and_strict_batch_fails_loudly(monkeypatch):
    import logging
    from scanner import _download_one_daily_raw, _enter_yf_quiet, _exit_yf_quiet, fetch_daily_raw_batch

    cfg = ScannerConfig(timeframe="daily", yf_retries=2, yf_backoff_seconds=1.0, yf_max_workers=2, request_sleep=0.0)
    calls = {"n": 0}
    sample_df = pd.DataFrame(
        {
            "Open": [100.0],
            "High": [101.0],
            "Low": [99.0],
            "Close": [100.5],
            "Volume": [1_000_000.0],
        },
        index=pd.to_datetime(["2024-01-02"]),
    )
    sample_df.index.name = "Date"

    def fake_history(symbol, start, end, auto_adjust):
        calls["n"] += 1
        if calls["n"] == 1:
            logging.getLogger("yfinance").error("Failed download: ['AAPL']: YFRateLimitError('Too Many Requests')")
            return pd.DataFrame()
        return sample_df.copy()

    monkeypatch.setattr("scanner._history_daily", fake_history)
    monkeypatch.setattr("scanner.time.sleep", lambda _s: None)
    _enter_yf_quiet()
    try:
        tk, df, err = _download_one_daily_raw("AAPL", "2024-01-01", "2024-01-05", cfg)
    finally:
        _exit_yf_quiet()
    assert tk == "AAPL"
    assert err is None
    assert df is not None and len(df) == 1
    assert calls["n"] == 2

    # Delisted tickers whose symbols contain "SSL" (OFSSL, SSLJ, SSLT, SSLY) must NOT be treated as SSL errors
    ssl_calls = {"n": 0}

    def fake_delisted_ssl_ticker(symbol, start, end, auto_adjust):
        ssl_calls["n"] += 1
        logging.getLogger("yfinance").error(f"${symbol}: possibly delisted; no timezone found")
        return pd.DataFrame()

    monkeypatch.setattr("scanner._history_daily", fake_delisted_ssl_ticker)
    _enter_yf_quiet()
    try:
        for sym in ("OFSSL", "SSLJ", "SSLT", "SSLY"):
            tk_d, df_d, err_d = _download_one_daily_raw(sym, "2024-01-01", "2024-01-05", cfg)
            assert tk_d == sym and df_d is None and err_d is None
    finally:
        _exit_yf_quiet()
    assert ssl_calls["n"] == 4

    from scanner import _is_transient_yf_message
    assert _is_transient_yf_message("SSLError: EOF occurred in violation of protocol") is True
    assert _is_transient_yf_message("$SSLY: possibly delisted; no timezone found") is False
    assert _is_transient_yf_message("Failed download: ['OFSSL']: possibly delisted; no timezone found") is False

    # Unresolved failure in backtest (use_cache=True) must fail loudly rather than silently dropping a ticker
    def fake_dl_one(tk, start, end, c):
        if tk == "BAD":
            return tk, None, "ConnectionError: timeout"
        sub = sample_df.reset_index()
        return tk, sub, None

    monkeypatch.setattr("scanner._download_one_daily_raw", fake_dl_one)
    monkeypatch.setenv("BOT_DISABLE_CACHE", "1")
    monkeypatch.setenv("BOT_STRICT_DOWNLOADS", "1")
    with pytest.raises(RuntimeError, match="prevent non-deterministic results"):
        fetch_daily_raw_batch(["ZZZ", "BAD", "AAA"], pd.Timestamp("2024-01-05"), cfg, use_cache=True)

    # Sorted deterministic output keys when all symbols succeed
    monkeypatch.setattr(
        "scanner._download_one_daily_raw",
        lambda tk, start, end, c: (tk, sample_df.reset_index(), None),
    )
    res = fetch_daily_raw_batch(["ZZZ", "AAA", "MMM"], pd.Timestamp("2024-01-05"), cfg, use_cache=True)
    assert list(res.keys()) == ["AAA", "MMM", "ZZZ"]


def test_finra_dual_trf_and_github_rate_limit_fail_loudly(monkeypatch):
    import requests
    from scanner import (
        _fetch_finra_regsho_stocks,
        _fetch_github_window_commits,
        get_historical_window_snapshots_with_sectors,
    )

    class _Resp:
        def __init__(self, status_code: int, text: str = ""):
            self.status_code = status_code
            self.text = text

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise requests.HTTPError(f"HTTP {self.status_code}")

    fnsq_ok = "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n20160615|AAPL|100|0|1000|Q\n"

    def fake_finra_partial(url, headers=None, timeout=25):
        if "FNSQshvol20160615" in url:
            return _Resp(200, fnsq_ok)
        if "FNYXshvol20160615" in url:
            return _Resp(503, "Service Unavailable")
        return _Resp(404, "Not Found")

    monkeypatch.setattr("scanner.time.sleep", lambda _s: None)
    monkeypatch.setattr("scanner.requests.get", fake_finra_partial)
    with pytest.raises(RuntimeError, match="Transient FINRA error"):
        _fetch_finra_regsho_stocks(pd.Timestamp("2016-06-15"))

    # Partial GitHub commit pagination must fail loudly when git fallback also fails
    def fake_gh_limit(url, params=None, timeout=25):
        p = int((params or {}).get("page", "1"))
        if p == 1:
            return [{"sha": "aaa", "commit": {"committer": {"date": "2024-06-01T12:00:00Z"}}}] * 100
        raise RuntimeError("403 rate limit exceeded")

    monkeypatch.setattr("scanner._github_get_json", fake_gh_limit)
    monkeypatch.setattr(
        "scanner._fetch_github_commits_via_git",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("git failed")),
    )
    with pytest.raises(RuntimeError, match="zero-quota git metadata fallback failed"):
        _fetch_github_window_commits(pd.Timestamp("2021-01-30"), pd.Timestamp("2024-06-30"))

    # Silent GitHub->FINRA swap post-2021 must be disabled by default
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "")
    monkeypatch.delenv("ALLOW_FINRA_FALLBACK", raising=False)
    monkeypatch.setattr("scanner.get_historical_us_universe", lambda _d: (["AAPL"], {"AAPL": "Technology"}))
    monkeypatch.setattr(
        "scanner.load_historical_sp500_table",
        lambda: pd.DataFrame({"date": pd.to_datetime(["2021-01-01"]), "tickers": ["AAPL"]}),
    )
    monkeypatch.setattr(
        "scanner._fetch_github_window_commits",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("403 rate limit exceeded")),
    )
    with pytest.raises(RuntimeError, match="403 rate limit exceeded"):
        get_historical_window_snapshots_with_sectors(pd.Timestamp("2022-01-03"), pd.Timestamp("2022-06-01"))


def test_fx_sdmx_failure_raises_without_silent_yahoo_substitution(monkeypatch):
    monkeypatch.delenv("ALLOW_FX_YF_FALLBACK", raising=False)
    monkeypatch.setattr(
        "israeli_tax.requests.get",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("BOI down")),
    )
    monkeypatch.setattr("israeli_tax.time.sleep", lambda _s: None)
    fx = FxRateProvider(preload_history=False)
    with pytest.raises(RuntimeError, match="Bank of Israel SDMX returned 0"):
        fx.load_rates(start_date="2024-01-01", end_date="2024-01-10")


def test_github_exchange_snapshot_falls_back_to_exact_git_blob_on_503(monkeypatch):
    import requests
    from scanner import _fetch_github_exchange_snapshot

    class _FakeErrResp:
        def __init__(self, status_code: int):
            self.status_code = status_code

    def fake_503(url, timeout=30):
        err = requests.HTTPError(f"{503} Server Error: Backend.max_conn reached for url: {url}")
        err.response = _FakeErrResp(503)
        raise err

    git_calls = []

    def fake_git_show(sha, rel_path):
        git_calls.append((sha, rel_path))
        if "nasdaq" in rel_path:
            return [{"symbol": "AAPL", "name": "Apple Inc.", "ipoyear": "1980", "sector": "Technology"}]
        if "nyse" in rel_path:
            return [{"symbol": "IBM", "name": "IBM Corp.", "ipoyear": "1911", "sector": "Technology"}]
        return []

    monkeypatch.setattr("scanner._github_get_json", fake_503)
    monkeypatch.setattr("scanner._read_github_file_via_git", fake_git_show)
    sha = "89569ab3289ad61e098143bfecf73b6aa2f8b240"
    stocks, sectors = _fetch_github_exchange_snapshot(sha, pd.Timestamp("2024-06-01"))
    assert stocks == ["AAPL", "IBM"]
    assert sectors == {"AAPL": "Technology", "IBM": "Technology"}
    assert len(git_calls) == 3

    # Non-transient 404 must NOT fall back to git
    def fake_404(url, timeout=30):
        err = requests.HTTPError(f"404 Client Error: Not Found for url: {url}")
        err.response = _FakeErrResp(404)
        raise err

    git_calls.clear()
    monkeypatch.setattr("scanner._github_get_json", fake_404)
    with pytest.raises(requests.HTTPError, match="404"):
        _fetch_github_exchange_snapshot(sha, pd.Timestamp("2024-06-01"))
    assert git_calls == []


def test_canonical_sector_key_merges_aliases():
    from portfolio_bot import _canonical_sector_key

    assert _canonical_sector_key("Consumer Services") == "XLY"
    assert _canonical_sector_key("Consumer Discretionary") == "XLY"
    assert _canonical_sector_key("Consumer Durables") == "XLY"
    assert _canonical_sector_key("Consumer Cyclical") == "XLY"
    assert _canonical_sector_key("Public Utilities") == "XLU"
    assert _canonical_sector_key("Utilities") == "XLU"
    assert _canonical_sector_key("Capital Goods") == "XLI"
    assert _canonical_sector_key("Transportation") == "XLI"
    assert _canonical_sector_key("Industrials") == "XLI"
    assert _canonical_sector_key("  Health Care  ") == "XLV"
    assert _canonical_sector_key("Healthcare") == "XLV"
    assert _canonical_sector_key("Basic Industries") == "XLB"
    assert _canonical_sector_key("Custom Unmapped") == "custom unmapped"
    assert _canonical_sector_key("Unknown") == ""
    assert _canonical_sector_key("") == ""
    assert _canonical_sector_key(None) == ""


def test_canonical_issuer_key_dedups_dual_class_shares():
    from portfolio_bot import _canonical_issuer_key

    assert _canonical_issuer_key("HEI") == _canonical_issuer_key("HEI-A")
    assert _canonical_issuer_key("HEI.A") == _canonical_issuer_key("HEI-A")
    assert _canonical_issuer_key("BRK.B") == _canonical_issuer_key("BRK-B")
    assert _canonical_issuer_key("GOOGL") == _canonical_issuer_key("GOOG")
    assert _canonical_issuer_key("FOXA") == _canonical_issuer_key("FOX")
    assert _canonical_issuer_key("NWSA") == _canonical_issuer_key("NWS")
    assert _canonical_issuer_key("GE") != _canonical_issuer_key("G")
    assert _canonical_issuer_key("NVDA") != _canonical_issuer_key("AMD")


def test_qqq_orb_15m_strategy_signals_and_simulation():
    from portfolio_bot import (
        calc_commission,
        compute_portfolio_summary,
        create_empty_portfolio_state,
    )
    from strategies.qqq_orb_15m import (
        QqqOrb15mConfig,
        QqqOrb15mStrategy,
        compute_day_orb_signal,
        filter_rth_bars,
        simulate_orb_sessions,
    )

    def _make_day(date_str: str, bars: list[tuple[str, float, float, float, float]]) -> pd.DataFrame:
        idx = pd.DatetimeIndex([pd.Timestamp(f"{date_str} {hm}:00", tz="America/New_York") for hm, *_ in bars])
        rows = [{"Open": o, "High": h, "Low": l, "Close": c, "Volume": 1_000_000.0} for _, o, h, l, c in bars]
        return pd.DataFrame(rows, index=idx)

    # 1. Pre-market & post-market bars are filtered out strictly to [09:30, 16:00) ET
    mixed = _make_day("2025-05-01", [
        ("09:25", 499.0, 505.0, 495.0, 500.0),
        ("09:30", 500.0, 501.0, 499.5, 500.5),
        ("09:35", 500.5, 502.0, 499.0, 501.0),
        ("09:40", 501.0, 501.5, 500.0, 500.8),
        ("15:55", 500.8, 501.2, 500.1, 500.9),
        ("16:00", 500.9, 510.0, 490.0, 509.0),
    ])
    rth = filter_rth_bars(mixed)
    assert [t.strftime("%H:%M") for t in rth.index.time] == ["09:30", "09:35", "09:40", "15:55"]

    # 2. Wick-only pierce above OR high does NOT trigger; close strictly above triggers TQQQ
    qqq_long = _make_day("2025-05-01", [
        ("09:30", 500.0, 501.0, 499.0, 500.5),
        ("09:35", 500.5, 502.0, 499.5, 501.0),
        ("09:40", 501.0, 501.5, 498.5, 500.5),  # OR High=502.0, OR Low=498.5
        ("09:45", 500.5, 503.0, 500.0, 502.0),  # Wick above 502.0, close == 502.0 -> NO trigger
        ("09:50", 501.9, 503.5, 501.5, 502.4),  # Close > 502.0 -> LONG TQQQ
        ("15:55", 506.0, 506.5, 505.5, 506.0),
    ])
    sig_long = compute_day_orb_signal(qqq_long, or_minutes=15, interval_minutes=5)
    assert sig_long is not None
    assert sig_long["direction"] == "LONG"
    assert sig_long["trade_ticker"] == "TQQQ"
    assert sig_long["or_high"] == 502.0
    assert sig_long["or_low"] == 498.5
    assert sig_long["breakout_time"] == "09:50"

    # 3. Wick-only pierce below OR low does NOT trigger; close strictly below triggers SQQQ
    qqq_short = _make_day("2025-05-02", [
        ("09:30", 500.0, 501.0, 499.0, 500.0),
        ("09:35", 500.0, 501.5, 498.0, 499.5),
        ("09:40", 499.5, 500.5, 498.5, 499.0),  # OR High=501.5, OR Low=498.0
        ("09:45", 499.0, 499.5, 497.0, 498.0),  # Wick below 498.0, close == 498.0 -> NO trigger
        ("09:50", 498.0, 498.2, 496.5, 497.5),  # Close < 498.0 -> SHORT SQQQ
        ("15:55", 494.0, 494.5, 493.5, 494.0),
    ])
    sig_short = compute_day_orb_signal(qqq_short, or_minutes=15, interval_minutes=5)
    assert sig_short is not None
    assert sig_short["direction"] == "SHORT"
    assert sig_short["trade_ticker"] == "SQQQ"
    assert sig_short["breakout_time"] == "09:50"

    # 4. Breakout on the final bar of the day is skipped (cannot hold until EOD)
    qqq_late = _make_day("2025-05-05", [
        ("09:30", 500.0, 501.0, 499.0, 500.0),
        ("09:35", 500.0, 501.0, 499.0, 500.0),
        ("09:40", 500.0, 501.0, 499.0, 500.0),
        ("15:55", 500.0, 505.0, 500.0, 504.0),  # Final bar only
    ])
    assert compute_day_orb_signal(qqq_late, or_minutes=15, interval_minutes=5) is None

    # 5. Full simulation replay: commissions, slippage, Israeli tax, EOD flat, idempotent re-run
    class _StaticFx:
        def get_rate(self, on_date):
            return 3.70

    tqqq_rth = pd.concat([
        _make_day("2025-05-01", [
            ("09:30", 60.0, 60.5, 59.5, 60.0),
            ("09:35", 60.0, 60.8, 59.8, 60.2),
            ("09:40", 60.2, 60.5, 59.9, 60.1),
            ("09:45", 60.1, 61.0, 60.0, 60.5),
            ("09:50", 60.5, 61.2, 60.4, 61.0),
            ("15:55", 63.0, 63.5, 62.8, 63.0),
        ]),
        _make_day("2025-05-02", [
            ("09:30", 63.0, 63.2, 62.0, 62.5),
            ("09:50", 61.5, 61.7, 61.0, 61.2),
            ("15:55", 60.0, 60.2, 59.8, 60.0),
        ]),
    ])
    sqqq_rth = pd.concat([
        _make_day("2025-05-01", [
            ("09:30", 30.0, 30.2, 29.8, 30.0),
            ("15:55", 28.5, 28.7, 28.4, 28.5),
        ]),
        _make_day("2025-05-02", [
            ("09:30", 28.5, 29.0, 28.4, 28.8),
            ("09:50", 29.5, 30.2, 29.4, 30.0),
            ("15:55", 31.0, 31.5, 30.9, 31.0),
        ]),
    ])
    qqq_all = pd.concat([qqq_long, qqq_short, qqq_late])

    state = create_empty_portfolio_state("daily", mode="sim", max_positions=1, strategy_name="qqq_orb_15m", account_id="qqq_orb_15m")
    cfg = QqqOrb15mConfig()
    state = simulate_orb_sessions(
        state=state,
        qqq_rth=qqq_all,
        long_rth=tqqq_rth,
        short_rth=sqqq_rth,
        fx_provider=_StaticFx(),
        cfg=cfg,
        slippage_bps=5.0,
        calc_commission_fn=calc_commission,
        compute_summary_fn=compute_portfolio_summary,
        skip_already_processed=True,
    )
    assert state["open_positions"] == []
    assert len(state["closed_trades"]) == 2
    assert [t["ticker"] for t in state["closed_trades"]] == ["TQQQ", "SQQQ"]
    assert all(t["duration_days"] == 0 for t in state["closed_trades"])
    assert state["summary"]["paid_tax_usd"] > 0
    assert state["summary"]["total_equity"] > 100_000.0
    assert len(state["equity_curve"]) == 3  # Includes no-trade 2025-05-05

    # Re-running same data with skip_already_processed=True must be idempotent
    eq_before = state["summary"]["total_equity"]
    state2 = simulate_orb_sessions(
        state=state,
        qqq_rth=qqq_all,
        long_rth=tqqq_rth,
        short_rth=sqqq_rth,
        fx_provider=_StaticFx(),
        cfg=cfg,
        slippage_bps=5.0,
        calc_commission_fn=calc_commission,
        compute_summary_fn=compute_portfolio_summary,
        skip_already_processed=True,
    )
    assert len(state2["closed_trades"]) == 2
    assert len(state2["equity_curve"]) == 3
    assert state2["summary"]["total_equity"] == eq_before
    assert QqqOrb15mStrategy().is_intraday is True


def test_qqq_orb_alpaca_fetcher_pagination_fallback_and_cache(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from strategies.qqq_orb_15m import _alpaca_end_iso, _fetch_alpaca_intraday_bars

    # 1. Free-plan SIP 15-minute delay clamp
    now_utc = datetime(2026, 5, 1, 18, 0, 0, tzinfo=timezone.utc)
    clamped = _alpaca_end_iso("2026-05-01", now_utc=now_utc)
    assert clamped == "2026-05-01T17:44:00Z"
    past = _alpaca_end_iso("2024-06-03", now_utc=now_utc)
    assert past.startswith("2024-06-04T03:59:59Z")

    # 2. Pagination + 403 sip->iex fallback + raw adjustment + disk cache reuse
    calls = []

    class _Resp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
            self.headers = {}

        def json(self):
            return self._payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    def _fake_get(url, headers=None, params=None, timeout=30):
        calls.append(dict(params))
        assert headers["APCA-API-KEY-ID"] == "k"
        assert headers["APCA-API-SECRET-KEY"] == "s"
        assert params["adjustment"] == "raw"
        if params["feed"] == "sip":
            return _Resp(403, {})
        if "page_token" not in params:
            return _Resp(200, {
                "bars": [
                    {"t": "2024-06-03T13:30:00Z", "o": 450.0, "h": 451.0, "l": 449.5, "c": 450.5, "v": 1000},
                    {"t": "2024-06-03T13:35:00Z", "o": 450.5, "h": 451.2, "l": 450.0, "c": 451.0, "v": 1100},
                ],
                "next_page_token": "tok2",
            })
        return _Resp(200, {
            "bars": [
                {"t": "2024-06-03T13:40:00Z", "o": 451.0, "h": 452.0, "l": 450.8, "c": 451.8, "v": 1200},
                {"t": "2024-06-03T20:00:00Z", "o": 452.0, "h": 452.5, "l": 451.5, "c": 452.0, "v": 500},  # 16:00 ET filtered out
            ],
            "next_page_token": None,
        })

    import strategies.qqq_orb_15m as orb_mod
    monkeypatch.setattr(orb_mod.requests, "get", _fake_get)
    rth, src = _fetch_alpaca_intraday_bars(
        "QQQ",
        interval="5m",
        start="2024-06-03",
        end="2024-06-03",
        api_key="k",
        api_secret="s",
        feed="sip",
        cache_dir=str(tmp_path),
        now_utc=now_utc,
    )
    assert src == "alpaca:iex:5m"
    assert len(rth) == 3  # 09:30, 09:35, 09:40 ET
    assert len(calls) == 3  # 1 rejected sip + 2 paginated iex pages

    # Second call with active_feed="iex" hits disk cache with 0 HTTP requests
    calls.clear()
    rth_cached, src_cached = _fetch_alpaca_intraday_bars(
        "QQQ",
        interval="5m",
        start="2024-06-03",
        end="2024-06-03",
        api_key="k",
        api_secret="s",
        feed="iex",
        cache_dir=str(tmp_path),
        now_utc=now_utc,
    )
    assert src_cached == "alpaca:iex:cache:5m"
    assert len(rth_cached) == 3
    assert calls == []


def test_qqq_orb_hf_resample_and_splice():
    from strategies.qqq_orb_15m import (
        _splice_by_session_date,
        filter_rth_bars,
        resample_intraday_bars,
    )

    # 1. Raw UTC `ts` column (exact syncster-data/historical-market-data schema)
    raw = pd.DataFrame([
        {"ts": "2024-06-03T13:29:00Z", "symbol": "QQQ", "open": 449.0, "high": 455.0, "low": 448.0, "close": 450.0, "volume": 999.0},  # 09:29 ET (dropped)
        {"ts": "2024-06-03T13:30:00Z", "symbol": "QQQ", "open": 450.0, "high": 450.5, "low": 449.5, "close": 450.2, "volume": 100.0},  # 09:30 ET
        {"ts": "2024-06-03T13:31:00Z", "symbol": "QQQ", "open": 450.2, "high": 451.8, "low": 450.0, "close": 451.0, "volume": 200.0},  # 09:31 ET
        {"ts": "2024-06-03T13:34:00Z", "symbol": "QQQ", "open": 451.0, "high": 451.2, "low": 449.2, "close": 450.8, "volume": 300.0},  # 09:34 ET
        {"ts": "2024-06-03T13:35:00Z", "symbol": "QQQ", "open": 450.8, "high": 452.0, "low": 450.5, "close": 451.5, "volume": 400.0},  # 09:35 ET
        {"ts": "2024-06-03T20:00:00Z", "symbol": "QQQ", "open": 455.0, "high": 456.0, "low": 454.0, "close": 455.5, "volume": 500.0},  # 16:00 ET (dropped)
    ])
    rth_1m = filter_rth_bars(raw, utc_source=True)
    assert len(rth_1m) == 4
    bars_5m = resample_intraday_bars(rth_1m, "5m")
    assert [t.strftime("%H:%M") for t in bars_5m.index.time] == ["09:30", "09:35"]
    b0 = bars_5m.iloc[0]
    assert b0["Open"] == 450.0
    assert b0["High"] == 451.8
    assert b0["Low"] == 449.2
    assert b0["Close"] == 450.8
    assert b0["Volume"] == 600.0

    # 2. 60m resampling aligns cleanly to 09:30 ET open
    bars_60m = resample_intraday_bars(rth_1m, "60m")
    assert [t.strftime("%H:%M") for t in bars_60m.index.time] == ["09:30"]
    assert bars_60m.iloc[0]["High"] == 452.0
    assert bars_60m.iloc[0]["Volume"] == 1000.0

    # 3. Date-boundary splice never mixes providers inside the same trading date
    tail = filter_rth_bars(pd.DataFrame([
        {"ts": "2024-06-03T14:00:00Z", "open": 999.0, "high": 999.0, "low": 999.0, "close": 999.0, "volume": 1.0},  # Same day -> IGNORED
        {"ts": "2024-06-04T13:30:00Z", "open": 452.0, "high": 453.0, "low": 451.5, "close": 452.5, "volume": 250.0},  # Next day -> APPENDED
    ]), utc_source=True)
    spliced = _splice_by_session_date(bars_5m, tail)
    assert len(spliced) == 3
    assert spliced.index[-1].strftime("%Y-%m-%d %H:%M") == "2024-06-04 09:30"
    assert (spliced["Close"] == 999.0).sum() == 0


def test_qqq_orb_split_factor_detection_and_diagnostics():
    from portfolio_bot import calc_commission
    from strategies.qqq_orb_15m import (
        _build_split_factor_for_session,
        _cum_splits_after_date,
        _detect_price_scale_info,
    )

    daily_tqqq = pd.DataFrame([
        {"Date": pd.Timestamp("2016-01-04"), "Close": 2.0, "Stock Splits": 0.0},
        {"Date": pd.Timestamp("2017-01-12"), "Close": 2.5, "Stock Splits": 2.0},
        {"Date": pd.Timestamp("2018-05-24"), "Close": 4.0, "Stock Splits": 3.0},
        {"Date": pd.Timestamp("2021-01-21"), "Close": 20.0, "Stock Splits": 2.0},
        {"Date": pd.Timestamp("2022-01-13"), "Close": 40.0, "Stock Splits": 2.0},
    ])
    assert _cum_splits_after_date(daily_tqqq, "2016-01-04") == 24.0
    assert _cum_splits_after_date(daily_tqqq, "2022-01-13") == 1.0

    # Split-adjusted intraday ($2.00 matches yf $2.00) -> split_factor = 24.0
    idx = pd.DatetimeIndex([pd.Timestamp("2016-01-04 15:55:00", tz="America/New_York")])
    intra_adj = pd.DataFrame([{"Open": 2.0, "High": 2.0, "Low": 2.0, "Close": 2.0, "Volume": 1000.0}], index=idx)
    info_adj = _detect_price_scale_info(intra_adj, daily_tqqq)
    assert info_adj["scale"] == "split_adjusted"
    sf_adj = _build_split_factor_for_session(daily_tqqq, info_adj, "2016-01-04")
    assert sf_adj == 24.0
    # 50,000 split-adjusted shares at $2.00 = $100k -> real 2,083 shares -> ~$20.83 commission (NOT $500!)
    assert calc_commission(50_000, split_factor=sf_adj, notional=100_000.0) == round(50_000 / 24.0 * 0.01, 2)

    # Raw unadjusted intraday ($48.00 = 24x yf $2.00) -> split_factor = 1.0
    intra_raw = pd.DataFrame([{"Open": 48.0, "High": 48.0, "Low": 48.0, "Close": 48.0, "Volume": 1000.0}], index=idx)
    info_raw = _detect_price_scale_info(intra_raw, daily_tqqq)
    assert info_raw["scale"] == "raw"
    assert _build_split_factor_for_session(daily_tqqq, info_raw, "2016-01-04") == 1.0




