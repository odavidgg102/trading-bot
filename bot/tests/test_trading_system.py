"""
Unit tests verifying:
1. Israeli Capital Gains Tax Engine (Mozes FX neutralization + Section 92 carryforward).
2. Real-market order sizing, commissions, slippage, halt skips, and gap-down stops.
3. Strict fail-loudly live Finviz handling & keyless point-in-time historical universes.
4. Fundamental Compounding Flagship Strategy (1D):
   - `qqq_alpha`: QQQ-Core Compounding Strategy (>=50% preserved in QQQ via
     max 5 picks and 50% exposure cap; accounting/durability sign checks > 0;
     durable ROIC and Higgins owner return > causal QQQ CAGR above SMA(252);
     unified owner-return (%/yr) ranking; owner-return edge sizing;
     tax-deferred Fundamental Hold on 1x; real 2x ETFs de-leveraged below SMA(252)).
"""

from __future__ import annotations

import json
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
    assert DEFAULT_STRATEGY == "qqq_alpha"
    assert list_strategies() == ["qqq_alpha"]
    assert [s.name for s in get_all_strategies("daily")] == ["qqq_alpha"]
    assert get_all_strategies("weekly") == []

    # Returns default strategy cleanly
    strat = get_strategy()
    assert strat.name == "qqq_alpha"
    assert get_strategy("qqq_alpha").name == "qqq_alpha"

    # Incompatible timeframe requests must strictly raise
    with pytest.raises(ValueError, match="locked to timeframe 'daily'"):
        get_strategy("qqq_alpha").prepare_config("weekly")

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


def test_tz_aware_references_for_qqq_alpha():
    n = 260
    dates_tz = pd.bdate_range(end="2025-10-20", periods=n, tz="America/New_York")
    dates_naive = dates_tz.tz_localize(None)

    t = np.arange(n, dtype=float)
    c = np.linspace(100.0, 145.0, n) * (1.0 + 0.015 * np.sin(t / 3.0))
    q_c = np.linspace(400.0, 440.0, n) * (1.0 + 0.010 * np.sin(t / 3.0))
    df_stk = pd.DataFrame({
        "Date": dates_naive,
        "Open": c * 0.995,
        "High": c * 1.01,
        "Low": c * 0.99,
        "Close": c,
        "Volume": np.full(n, 2_000_000.0),
    })
    df_stk.attrs["ticker"] = "QUAL"
    df_qqq = pd.DataFrame({
        "Date": dates_naive,
        "Open": q_c * 0.995,
        "High": q_c * 1.005,
        "Low": q_c * 0.995,
        "Close": q_c,
        "Volume": np.full(n, 10_000_000.0),
    })

    rec = {
        "filed": "2025-02-01",
        "ttm_revenue": 10_000_000_000.0,
        "rev_growth": 0.18,
        "ttm_op_income": 3_200_000_000.0,
        "op_income_growth": 0.22,
        "ttm_fcf": 2_800_000_000.0,
        "prev_ttm_fcf": 2_300_000_000.0,
        "total_cash": 5_000_000_000.0,
        "total_debt": 1_000_000_000.0,
        "roic": 0.30,
        "avg_5y_fcf_roic": 0.28,
        "diluted_shares": 400_000_000.0,
        "share_dilution_yoy": -0.01,
    }

    strat = get_strategy("qqq_alpha")
    cfg = strat.prepare_config()
    strat.set_qqq_data(df_qqq)
    strat.set_fundamental_data({"QUAL": [rec]})
    cand = strat.evaluate_entry(df_stk, dates_naive[-1], cfg, sector="Technology", is_backtest=True)
    assert cand.get("date") == "2025-10-20"
    assert cand["initial_stop"] == 0.0
    assert cand["fcf_yield"] > 0.0
    assert cand["shareholder_yield"] > 0.0
    assert cand["above_sma"] is True
    assert cand["durable_roic"] == pytest.approx(0.28)
    assert cand["sustainable_growth"] > 0.0
    assert cand["owner_return"] > cand["qqq_bench"]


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
    strat = get_strategy("qqq_alpha")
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
    assert st["equity_curve"][1]["benchmark_qqq_norm"] > 100_000.0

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


def test_qqq_alpha_core_sign_gates_and_qqq_hurdle():
    from strategies.qqq_alpha import score_qqq_alpha

    strat = get_strategy("qqq_alpha")
    cfg = strat.prepare_config()
    assert strat.universe_scope == "all"
    assert strat.max_positions(cfg) == 5
    assert strat.max_total_exposure(cfg) == pytest.approx(0.50)
    assert strat.max_position_weight(cfg) == pytest.approx(0.10)
    assert strat.cash_sweep_ticker(cfg) == "QQQ"
    assert strat.min_cash_sweep_usd(cfg) == 0.0
    assert strat.initial_stop_price({"initial_stop": 0.0}) == 0.0

    good_rec = {
        "filed": "2024-02-01",
        "ttm_revenue": 10e9,
        "rev_growth": 0.18,
        "ttm_op_income": 3.0e9,
        "op_income_growth": 0.22,
        "ttm_fcf": 2.4e9,
        "prev_ttm_fcf": 2.0e9,
        "total_cash": 4e9,
        "total_debt": 1e9,
        "roic": 0.32,
        "avg_5y_fcf_roic": 0.28,
        "consec_pos_fcf_years": 8.0,
        "diluted_shares": 400_000_000.0,  # Mkt cap $48B at $120 -> EV $45B -> FCF/EV ~5.33%
        "share_dilution_yoy": -0.01,
    }
    res_ok = score_qqq_alpha(
        good_rec,
        price=120.0,
        sector="Technology",
        cfg=cfg,
        above_sma=True,
        qqq_bench=0.16,
    )
    assert res_ok["qualified"] is True
    assert res_ok["hold_ok"] is True
    assert res_ok["durable_roic"] == pytest.approx(0.28)
    assert res_ok["median_growth"] == pytest.approx(0.20)
    assert res_ok["sustainable_growth"] == pytest.approx(0.20)
    assert res_ok["owner_return"] == pytest.approx(res_ok["shareholder_yield"] + 0.20)
    assert res_ok["edge_ratio"] == pytest.approx((res_ok["owner_return"] - 0.16) / res_ok["owner_return"])

    # Excluded sectors
    for bad_sec in ("Utilities", "Financials", "Real Estate"):
        r = score_qqq_alpha(good_rec, 120.0, bad_sec, cfg)
        assert r["qualified"] is False
        assert r["exit_reason"] == "QQQ_ALPHA_EXCLUDED_SECTOR"

    # Cyclical 1-year spike (huge op/rev growth, weak multi-year ROIC < QQQ CAGR) is rejected
    cyclical = dict(good_rec, roic=0.22, avg_5y_fcf_roic=0.10, rev_growth=0.35, op_income_growth=1.20)
    res_cyc = score_qqq_alpha(cyclical, 120.0, "Energy", cfg, above_sma=True, qqq_bench=0.16)
    assert res_cyc["qualified"] is False
    assert res_cyc["durable_roic"] == pytest.approx(0.10)
    assert res_cyc["sustainable_growth"] == pytest.approx(0.10)

    # Below SMA(252) or owner_return <= QQQ CAGR rejected on entry
    assert score_qqq_alpha(good_rec, 120.0, "Technology", cfg, above_sma=False, qqq_bench=0.16)["qualified"] is False
    assert score_qqq_alpha(good_rec, 120.0, "Technology", cfg, above_sma=True, qqq_bench=0.30)["qualified"] is False

    # Prior negative FCF or zero consecutive positive FCF years rejected on entry
    assert score_qqq_alpha(dict(good_rec, prev_ttm_fcf=-1e8), 120.0, "Technology", cfg, above_sma=True, qqq_bench=0.16)["qualified"] is False
    assert score_qqq_alpha(dict(good_rec, consec_pos_fcf_years=0.0), 120.0, "Technology", cfg, above_sma=True, qqq_bench=0.16)["qualified"] is False

    # Exact accounting sign exits (zero arbitrary thresholds)
    assert score_qqq_alpha(dict(good_rec, ttm_fcf=-1e8), 120.0, "Technology", cfg)["exit_reason"] == "QQQ_ALPHA_NON_POSITIVE_CASH_OR_EBIT"
    assert score_qqq_alpha(dict(good_rec, ttm_op_income=0.0), 120.0, "Technology", cfg)["exit_reason"] == "QQQ_ALPHA_NON_POSITIVE_CASH_OR_EBIT"
    assert score_qqq_alpha(dict(good_rec, roic=-0.02), 120.0, "Technology", cfg)["exit_reason"] == "QQQ_ALPHA_NON_POSITIVE_ROIC"
    # Modest SBC dilution exceeding cash yield alone stays qualified when total owner_return > QQQ CAGR
    assert score_qqq_alpha(dict(good_rec, share_dilution_yoy=0.06), 120.0, "Technology", cfg, above_sma=True, qqq_bench=0.16)["qualified"] is True
    # Extreme dilution wiping out total owner_return (5.33% + 20% - 26% < 0) triggers exit
    assert score_qqq_alpha(dict(good_rec, share_dilution_yoy=0.26), 120.0, "Technology", cfg)["exit_reason"] == "QQQ_ALPHA_NON_POSITIVE_OWNER_RETURN"
    # Simultaneous revenue and operating-income contraction triggers exit
    assert score_qqq_alpha(dict(good_rec, rev_growth=-0.05, op_income_growth=-0.10), 120.0, "Technology", cfg)["exit_reason"] == "QQQ_ALPHA_FUNDAMENTAL_CONTRACTION"


def test_sec_sector_flag_reit_financial_utility_exclusion():
    from strategies._sec_fundamentals import FundamentalTimeline, _extract_raw_fact_series
    from strategies.qqq_alpha import score_qqq_alpha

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

    strat = get_strategy("qqq_alpha")
    cfg = strat.prepare_config()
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

        # qqq_alpha excludes Financials (1), Real Estate (2), and Utilities (3) even when sector metadata is missing
        res = score_qqq_alpha(snap, 60.0, "", cfg)
        assert res["qualified"] is False
        assert res["exit_reason"] == "QQQ_ALPHA_EXCLUDED_SECTOR"


def test_qqq_alpha_split_adjusted_market_cap_and_ev():
    strat = get_strategy("qqq_alpha")
    cfg = strat.prepare_config()

    # Simulate a compounder with two splits strictly between filing (2019-02-15) and eval_idx (2020-02-03):
    # 4:1 on 2019-06-15 and 10:1 on 2019-10-15 -> 40x factor.
    # Adjusted close is $0.50 ($20.00 pre-split equivalent), filed shares = 500M unsplit -> $10B market cap, $9B EV.
    dates = pd.bdate_range("2019-01-02", "2020-03-02")
    eval_idx = int(np.searchsorted(dates, pd.Timestamp("2020-02-03")))
    closes = np.linspace(0.49, 0.50, len(dates))
    closes[eval_idx] = 0.50
    splits = np.zeros(len(dates))
    split1_idx = int(np.searchsorted(dates, pd.Timestamp("2019-06-15")))
    split2_idx = int(np.searchsorted(dates, pd.Timestamp("2019-10-15")))
    splits[split1_idx] = 4.0
    splits[split2_idx] = 10.0

    # Keep dollar volume strong ($0.50 * 80M = $40M >= $3M)
    df = pd.DataFrame({
        "Date": dates,
        "Open": closes * 0.99,
        "High": closes * 1.01,
        "Low": closes * 0.98,
        "Close": closes,
        "Volume": np.full(len(dates), 80_000_000.0),
        "Stock Splits": splits,
    })
    df.attrs["ticker"] = "SPLT"

    strat.set_fundamental_data({
        "SPLT": [{
            "filed": "2019-02-15",
            "ttm_revenue": 4.0e9,
            "ttm_op_income": 1.0e9,
            "ttm_fcf": 500_000_000.0,
            "total_cash": 1.5e9,
            "total_debt": 500_000_000.0,
            "roic": 0.30,
            "diluted_shares": 500_000_000.0,
            "share_dilution_yoy": 0.0,
        }]
    })
    strat.set_qqq_data(None)

    precomp = strat.precompute_history(df, dates[-1], cfg)
    assert precomp is not None and len(precomp["breakouts"]) > 0
    cand_pre = strat.evaluate_precomputed_entry(precomp, eval_idx, cfg, sector="Technology", is_backtest=True)
    assert cand_pre is not None and cand_pre["date"] == dates[eval_idx].strftime("%Y-%m-%d")
    assert cand_pre["fcf_yield"] == pytest.approx(500_000_000.0 / 9_000_000_000.0, rel=1e-3)
    assert cand_pre["ebit_yield"] == pytest.approx(1_000_000_000.0 / 9_000_000_000.0, rel=1e-3)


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

    state = create_empty_portfolio_state("daily", mode="backtest", max_positions=3, strategy_name="qqq_alpha")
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
    from strategies.qqq_alpha import score_qqq_alpha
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

    a_cfg = get_strategy("qqq_alpha").prepare_config()
    assert score_qqq_alpha(snap, 50.0, "Technology", a_cfg)["exit_reason"] == "QQQ_ALPHA_MISSING_CAPEX"


def test_strategy_guardrails_dilution_and_concentration_trim():
    from strategies.qqq_alpha import score_qqq_alpha

    strat = get_strategy("qqq_alpha")
    cfg = strat.prepare_config()
    dates = pd.bdate_range("2024-07-01", "2024-09-20")
    df = pd.DataFrame({
        "Date": dates,
        "Open": 80.0,
        "High": 81.0,
        "Low": 79.0,
        "Close": 80.0,
        "Volume": 2_000_000.0,
    })

    base_rec = {
        "filed": "2024-02-01",
        "ttm_revenue": 10e9,
        "ttm_op_income": 2.8e9,
        "ttm_fcf": 1.6e9,
        "total_cash": 2e9,
        "total_debt": 500e6,
        "roic": 0.28,
        "diluted_shares": 400_000_000.0,  # At $80 -> EV $30.5B -> FCF/EV ~5.25%
        "share_dilution_yoy": 0.0,
    }
    assert score_qqq_alpha(base_rec, 80.0, "Technology", cfg)["qualified"] is True
    # Extreme dilution wiping out total owner_return fails owner-return sign check
    assert score_qqq_alpha(dict(base_rec, share_dilution_yoy=0.35), 80.0, "Technology", cfg)["qualified"] is False

    # Weight > half of active sleeve (25% of total equity) trims back to slot_budget (10%)
    strat.set_fundamental_data({"MEGA": [base_rec]})
    strat.set_qqq_data(None)
    pos_mega = {
        "ticker": "MEGA",
        "sector": "Technology",
        "entry_price": 40.0,
        "current_price": 80.0,
        "shares": 400,  # $32,000 / $100,000 = 32% (> 25% trigger)
        "bars_held": 100,
        "last_checked_filed_d": -1,
    }
    trim_res = strat.manage_position(pos_mega, df, dates[-1], cfg, portfolio_equity=100_000.0)
    assert trim_res is not None and not trim_res.get("exit")
    assert trim_res["trim_pct"] == pytest.approx(0.22, abs=1e-4)
    assert "QQQ_ALPHA_CONCENTRATION_TRIM" in trim_res["trim_reason"]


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
    assert summary["cagr_pct"] > 0.0

    state = create_empty_portfolio_state("daily", mode="backtest", max_positions=3, strategy_name="qqq_alpha", account_id="qqq_alpha")
    state["metadata"]["last_processed_date"] = "2025-01-02"
    state["open_positions"] = open_pos
    state["equity_curve"] = curve
    state["summary"] = summary
    txt = format_report_text(state)
    assert "Entered 2020-04-06 @ $100.00" in txt
    assert "SPY Benchmark ($100k): After-Tax $115,000.00" in txt
    assert "QQQ Benchmark ($100k): After-Tax $130,000.00" in txt
    assert "After-Exit-Tax Equity:" in txt
    assert "(no-stop; 10% notional basis)" in txt
    assert "CAGR:" in txt and "Calmar:" in txt


def test_split_adjusted_yield_and_remaining_slot_sizing():
    from strategies.base import BaseStrategy, BaseStrategyConfig
    from strategies.qqq_alpha import score_qqq_alpha

    # 1) Split-adjusted close ($100) with unsplit pre-10:1 SEC diluted shares (100M):
    #    Without share_split_mult=10.0, EV looks like $10B -> 10% FCF yield.
    #    With share_split_mult=10.0, EV is $100B -> 1.0% FCF yield.
    cfg = get_strategy("qqq_alpha").prepare_config()
    snap = {
        "ttm_revenue": 10e9,
        "ttm_op_income": 2.5e9,
        "ttm_fcf": 1.0e9,
        "roic": 0.30,
        "diluted_shares": 100_000_000.0,
        "total_debt": 0.0,
        "total_cash": 0.0,
        "share_dilution_yoy": 0.0,
    }
    unadjusted = score_qqq_alpha(snap, 100.0, "Technology", cfg, share_split_mult=1.0)
    assert unadjusted["qualified"] is True
    assert unadjusted["fcf_yield"] == pytest.approx(0.10, abs=1e-4)

    adjusted = score_qqq_alpha(snap, 100.0, "Technology", cfg, share_split_mult=10.0)
    assert adjusted["qualified"] is True
    assert adjusted["fcf_yield"] == pytest.approx(0.01, abs=1e-4)

    # 2) Replacement entry respects exact strategy notional_pct (no timing-luck cash dump into 1 slot)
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

    # qqq_alpha ranks directly by unified owner_return (%/yr) so a high-growth
    # compounder beats a mature buyback stock without ordinal distortion!
    strat = get_strategy("qqq_alpha")
    compounder = {"ticker": "NVDA", "durable_roic": 0.40, "shareholder_yield": 0.02, "sustainable_growth": 0.35, "owner_return": 0.37}
    buyback = {"ticker": "DPZ", "durable_roic": 0.45, "shareholder_yield": 0.07, "sustainable_growth": 0.11, "owner_return": 0.18}
    mid = {"ticker": "MSFT", "durable_roic": 0.28, "shareholder_yield": 0.025, "sustainable_growth": 0.20, "owner_return": 0.225}
    ranked = strat.rank_candidates([buyback, mid, compounder])
    assert [c["ticker"] for c in ranked] == ["NVDA", "MSFT", "DPZ"]

    # Ties break by durable_roic, then shareholder_yield
    tie_lo = {"ticker": "T1", "durable_roic": 0.25, "shareholder_yield": 0.03, "owner_return": 0.25}
    tie_hi = {"ticker": "T2", "durable_roic": 0.35, "shareholder_yield": 0.02, "owner_return": 0.25}
    assert sorted([tie_lo, tie_hi], key=strat.rank_key)[0]["ticker"] == "T2"

    # Env overrides cleanly toggle QQQ cash sweep, max_positions, and max_exposure
    monkeypatch.setenv("CASH_SWEEP_TICKER", "off")
    monkeypatch.setenv("QQQ_ALPHA_MAX_POSITIONS", "4")
    monkeypatch.setenv("QQQ_ALPHA_MAX_EXPOSURE", "0.40")
    cfg_ovr = strat.prepare_config()
    assert strat.cash_sweep_ticker(cfg_ovr) is None
    assert strat.max_positions(cfg_ovr) == 4
    assert strat.max_total_exposure(cfg_ovr) == pytest.approx(0.40)
    assert strat.max_position_weight(cfg_ovr) == pytest.approx(0.10)

    for truthy in ("on", "ON", "true", "yes", "1"):
        monkeypatch.setenv("CASH_SWEEP_TICKER", truthy)
        assert strat.cash_sweep_ticker(strat.prepare_config()) == "QQQ"


def test_qqq_cash_sweep_and_auto_redemption_for_stock_entry():
    from portfolio_bot import create_empty_portfolio_state, step_portfolio_session
    from telegram_report import format_report_text

    strat = get_strategy("qqq_alpha")
    cfg = strat.prepare_config()
    assert strat.cash_sweep_ticker(cfg) == "QQQ"

    dates = pd.bdate_range("2024-01-02", periods=260)
    t = np.arange(len(dates), dtype=float)

    def _mk_bars(c0: float, c1: float, tk: str, amp: float = 0.01) -> pd.DataFrame:
        cl = np.linspace(c0, c1, len(dates)) * (1.0 + amp * np.sin(t / 3.0))
        df = pd.DataFrame({
            "Date": dates,
            "Open": cl * 0.999,
            "High": cl * 1.005,
            "Low": cl * 0.995,
            "Close": cl,
            "Volume": np.full(len(dates), 5_000_000.0),
        })
        df.attrs["ticker"] = tk
        return df

    spy_df = _mk_bars(450.0, 490.0, "SPY", amp=0.01)
    qqq_df = _mk_bars(400.0, 440.0, "QQQ", amp=0.012)
    cmpd_df = _mk_bars(80.0, 120.0, "CMPD", amp=0.015)

    # SEC filing only appears on dates[-1], so dates[-10] has idle cash swept into QQQ first
    strat.set_fundamental_data({
        "CMPD": [{
            "filed": dates[-1].strftime("%Y-%m-%d"),
            "ttm_revenue": 10e9,
            "ttm_op_income": 3.0e9,
            "ttm_fcf": 2.4e9,
            "total_cash": 4e9,
            "total_debt": 1e9,
            "roic": 0.32,
            "diluted_shares": 400_000_000.0,
            "share_dilution_yoy": -0.01,
        }]
    })

    fx = FxRateProvider(
        preload_history=False,
        static_rates={
            dates[-10].strftime("%Y-%m-%d"): 3.65,
            dates[-1].strftime("%Y-%m-%d"): 3.65,
        },
    )
    st = create_empty_portfolio_state(
        "daily",
        mode="backtest",
        max_positions=strat.max_positions(cfg),
        strategy_name=strat.name,
        account_id=strat.account_id,
    )

    # Day 1: no qualifying stock -> sweeps 100% idle cash into QQQ
    st = step_portfolio_session(
        state=st,
        session_date=dates[-10],
        raw_market_data={"CMPD": cmpd_df},
        sector_map={"CMPD": "Technology"},
        spy_bars=spy_df,
        qqq_bars=qqq_df,
        sector_rs_map={},
        fx_provider=fx,
        cfg=cfg,
        is_backtest=True,
        bars_pre_finalized=True,
        log_verbose=False,
        strategy=strat,
        reference_data_ready=True,
    )
    assert st["summary"]["stock_positions_count"] == 0
    assert st["summary"]["cash_sweep_value"] > 99_000.0
    assert st["cash"] >= 0.0
    assert any(p.get("is_cash_sweep") and p["ticker"] == "QQQ" for p in st["open_positions"])

    # Day 2: CMPD qualifies -> auto-redeems just enough QQQ (with tax/fees) to buy CMPD
    st = step_portfolio_session(
        state=st,
        session_date=dates[-1],
        raw_market_data={"CMPD": cmpd_df},
        sector_map={"CMPD": "Technology"},
        spy_bars=spy_df,
        qqq_bars=qqq_df,
        sector_rs_map={},
        fx_provider=fx,
        cfg=cfg,
        is_backtest=True,
        bars_pre_finalized=True,
        log_verbose=False,
        strategy=strat,
        reference_data_ready=True,
    )
    assert st["cash"] >= 0.0
    assert st["summary"]["stock_positions_count"] == 1
    assert st["summary"]["cash_sweep_value"] > 85_000.0
    assert any(p["ticker"] == "CMPD" and not p.get("is_cash_sweep") for p in st["open_positions"])
    assert any(p["ticker"] == "QQQ" and p.get("is_cash_sweep") for p in st["open_positions"])
    assert any(t["ticker"] == "QQQ" and t["exit_reason"] == "CASH_SWEEP_FUND_ENTRY" for t in st["closed_trades"])

    txt = format_report_text(st, report_kind="daily")
    assert "Open Positions (1/5 + 1 sweep):" in txt
    assert "QQQ [CASH SWEEP]" in txt


def test_qqq_alpha_adaptive_sizing_exits_2x_etfs_and_stats_exclusion():
    from israeli_tax import IsraeliTaxLedger
    from portfolio_bot import compute_portfolio_summary
    from strategies.qqq_alpha import compute_adaptive_allocation_pct

    # Expected-return edge sizing inside slot_budget=0.10 (zero vol penalty on compounders):
    # 0 when owner_return <= qqq_bench
    assert compute_adaptive_allocation_pct(0.10, 0.14, 0.16) == 0.0
    # owner_return 32% vs QQQ 16% -> edge_ratio=0.50 -> 5.0%
    assert compute_adaptive_allocation_pct(0.10, 0.32, 0.16) == pytest.approx(0.05)
    # owner_return 48% vs QQQ 16% -> edge_ratio=2/3 -> 6.67%
    assert compute_adaptive_allocation_pct(0.10, 0.48, 0.16) == pytest.approx(0.0667)
    # Bear benchmark (qqq_bench <= 0), positive owner_return -> full slot_budget 10%
    assert compute_adaptive_allocation_pct(0.10, 0.25, -0.10) == pytest.approx(0.10)

    strat = get_strategy("qqq_alpha")
    cfg = strat.prepare_config()
    assert strat.cash_sweep_ticker(cfg) == "QQQ"
    assert strat.min_cash_sweep_usd(cfg) == 0.0
    assert strat.max_positions(cfg) == 5
    assert strat.max_total_exposure(cfg) == pytest.approx(0.50)
    assert strat.max_position_weight(cfg) == pytest.approx(0.10)
    assert cfg.use_leveraged_etfs is True
    assert strat.accept_candidate({"above_sma": False, "durable_roic": 0.30, "owner_return": 0.30, "qqq_bench": 0.16}, cfg)[0] is False
    assert strat.accept_candidate({"above_sma": True, "durable_roic": 0.12, "owner_return": 0.30, "qqq_bench": 0.16}, cfg)[0] is False
    assert strat.accept_candidate({"above_sma": True, "durable_roic": 0.30, "owner_return": 0.15, "qqq_bench": 0.16}, cfg)[0] is False
    assert strat.accept_candidate({"above_sma": True, "durable_roic": 0.30, "owner_return": 0.30, "qqq_bench": 0.16}, cfg)[0] is True
    assert strat.leveraged_etf_for_candidate({"ticker": "NVDA", "above_sma": True}, cfg) == "NVDL"
    assert strat.leveraged_etf_for_candidate({"ticker": "NVDA", "above_sma": False}, cfg) is None

    dates = pd.bdate_range("2023-01-02", periods=260)
    t = np.arange(len(dates), dtype=float)
    qqq_up_cl = np.linspace(300.0, 400.0, len(dates)) * (1.0 + 0.01 * np.sin(t / 3.0))
    qqq_df = pd.DataFrame({
        "Date": dates,
        "Open": qqq_up_cl,
        "High": qqq_up_cl * 1.01,
        "Low": qqq_up_cl * 0.99,
        "Close": qqq_up_cl,
        "Volume": np.full(len(dates), 10_000_000.0),
    })
    falling_cl = np.concatenate([np.full(130, 120.0), np.linspace(120.0, 80.0, 130)])
    falling_df = pd.DataFrame({
        "Date": dates,
        "Open": falling_cl,
        "High": falling_cl * 1.01,
        "Low": falling_cl * 0.99,
        "Close": falling_cl,
        "Volume": np.full(len(dates), 3_000_000.0),
    })
    strong_sec = {
        "filed": dates[0].strftime("%Y-%m-%d"),
        "ttm_revenue": 10e9,
        "rev_growth": 0.18,
        "ttm_op_income": 3.5e9,
        "op_income_growth": 0.22,
        "ttm_fcf": 3.0e9,
        "prev_ttm_fcf": 2.4e9,
        "total_cash": 4e9,
        "total_debt": 1e9,
        "roic": 0.32,
        "avg_5y_fcf_roic": 0.30,
        "diluted_shares": 400_000_000.0,
        "share_dilution_yoy": -0.02,
    }
    shrinking_sec = dict(strong_sec, rev_growth=-0.04, op_income_growth=-0.09)
    strat.set_qqq_data(qqq_df)
    strat.set_fundamental_data({"NVDA": [strong_sec], "ADBE": [strong_sec], "SHRK": [shrinking_sec]})

    # 1) Immediate 2x ETF de-leverage when underlying breaks below SMA(252)
    lev_exit = strat.manage_position(
        {
            "ticker": "NVDL",
            "underlying_ticker": "NVDA",
            "is_leveraged_etf": True,
            "sector": "Technology",
            "entry_price": 50.0,
            "current_price": 40.0,
            "bars_held": 15,
            "last_checked_filed_d": -1,
        },
        falling_df,
        dates[-1],
        cfg,
    )
    assert lev_exit is not None and lev_exit.get("exit") is True
    assert lev_exit["exit_reason"] == "LEV_ETF_TREND_EXIT (below_SMA252)"

    # 2) Tax-deferred Fundamental Hold: 1x compounder with intact fundamentals stays held below SMA(252)
    hold_1x = strat.manage_position(
        {
            "ticker": "ADBE",
            "sector": "Technology",
            "entry_price": 120.0,
            "current_price": 80.0,
            "bars_held": 180,
            "last_checked_filed_d": -1,
        },
        falling_df,
        dates[-1],
        cfg,
    )
    assert hold_1x is not None and not hold_1x.get("exit")

    # 3) Fundamental contraction (revenue AND operating income both shrinking) exits 1x
    fund_exit = strat.manage_position(
        {
            "ticker": "SHRK",
            "sector": "Technology",
            "entry_price": 120.0,
            "current_price": 80.0,
            "bars_held": 180,
            "last_checked_filed_d": -1,
        },
        falling_df,
        dates[-1],
        cfg,
    )
    assert fund_exit is not None and fund_exit.get("exit") is True
    assert fund_exit["exit_reason"] == "QQQ_ALPHA_FUNDAMENTAL_CONTRACTION"

    # 4) Stock-level trade metrics exclude QQQ cash-sweep sleeves while equity keeps them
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
                "exit_reason": "QQQ_ALPHA_FUNDAMENTAL_CONTRACTION",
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


