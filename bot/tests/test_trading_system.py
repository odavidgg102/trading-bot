"""
Unit tests verifying:
1. Israeli Capital Gains Tax Engine (Mozes FX neutralization + Section 92 carryforward).
2. Real-market order sizing, commissions, slippage, halt skips, and gap-down stops.
3. Strict fail-loudly live Finviz handling & keyless point-in-time historical universes.
4. SEC EDGAR point-in-time causality, Piotroski F-Score, and reversal breakout strategy.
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
    assert DEFAULT_STRATEGY == "reversal_breakout"
    assert list_strategies() == ["fundamental_turnaround", "reversal_breakout"]
    assert [s.name for s in get_all_strategies("daily")] == ["fundamental_turnaround", "reversal_breakout"]
    assert get_all_strategies("weekly") == []

    strat = get_strategy()
    assert strat.name == "reversal_breakout"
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

    state = create_empty_portfolio_state("daily", mode="backtest", max_positions=3, strategy_name="test_strategy", account_id="test_strategy")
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


def _build_reversal_squeeze_df(
    ticker: str = "REV",
    *,
    prior_peak: float = 130.0,
    trough: float = 80.0,
    base_level: float = 108.0,
    breakout_close: float = 112.0,
    tight_base: bool = True,
    choppy_range_only: bool = False,
    n_bars: int = 440,
) -> pd.DataFrame:
    """
    Synthetic Daily OHLCV fixture for testing `reversal_breakout`:
    - Bar 0..119: rally up to `prior_peak` (establishes pre-trough 1Y high)
    - Bar 120..269: sustained decline down to `trough` (creates death cross >= 40 bars)
    - Bar 270..418: recovery & consolidation base above `trough` (trough_age >= 30)
    - Bar 419..438: 20-day tight (or wide) base around `base_level`
    - Bar 439: breakout close at `breakout_close`
    """
    dates = pd.bdate_range("2023-01-02", periods=n_bars)
    close = np.empty(n_bars, dtype=float)
    high = np.empty(n_bars, dtype=float)
    low = np.empty(n_bars, dtype=float)
    vol = np.full(n_bars, 1_500_000.0, dtype=float)

    if choppy_range_only:
        # AIG-style sideways chop: peak-to-trough < 20% even with a flat death cross
        rng = np.linspace(100.0, 99.0, n_bars) + np.sin(np.arange(n_bars) * 0.25) * 6.0
        rng[-21:-1] = 100.0 + np.sin(np.arange(20) * 0.7) * 0.6
        rng[-1] = 101.8
        close[:] = rng
        high[:] = close + 0.5
        low[:] = close - 0.5
    else:
        close[:120] = np.linspace(105.0, prior_peak, 120)
        close[120:270] = np.linspace(prior_peak, trough, 150) + np.sin(np.arange(150) * 0.4) * 2.5
        close[270:419] = np.linspace(trough, base_level, 149) + np.sin(np.arange(149) * 0.35) * 2.0
        if tight_base:
            close[419:439] = base_level + np.sin(np.arange(20) * 0.8) * 0.6
        else:
            close[419:439] = base_level + np.sin(np.arange(20) * 1.1) * 8.0
        close[439] = breakout_close

        spread = np.full(n_bars, 3.2, dtype=float)
        spread[400:440] = 0.8 if tight_base else 9.0
        high[:] = close + spread
        low[:] = np.maximum(1.0, close - spread)
        # Ensure clean breakout strictly above prior 20-bar high
        if tight_base:
            high[419:439] = np.minimum(high[419:439], base_level + 1.4)
            low[419:439] = np.maximum(low[419:439], base_level - 1.4)
            close[438] = base_level + 0.2
            high[439] = breakout_close + 0.6
            low[439] = base_level + 0.5
            # Positive up-day accumulation inside base
            for k in range(419, 440):
                vol[k] = 2_200_000.0 if close[k] >= close[k - 1] else 900_000.0

    df = pd.DataFrame({
        "Date": dates,
        "Open": close * 0.998,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": vol,
    })
    df.attrs["ticker"] = ticker
    return df


def test_reversal_breakout_squeeze_base_and_report_init_stop():
    from strategies._common import NON_EQUITY_EXCLUSIONS
    from strategies.reversal_breakout import ReversalBreakoutStrategy
    from telegram_report import format_report_text

    df_rev = _build_reversal_squeeze_df("REV")
    strat = ReversalBreakoutStrategy()
    cfg = strat.prepare_config()
    assert strat.max_positions(cfg) == 10
    assert strat.max_position_weight(cfg) == pytest.approx(0.15)
    assert strat.max_entries_per_session(cfg) == 1
    assert strat.max_positions_per_sector(cfg) == 2
    assert strat.stopout_cooldown_bars(cfg) == 40
    assert strat.cash_sweep_ticker(cfg) == "QQQ"
    assert strat.min_cash_sweep_usd(cfg) == pytest.approx(10_000.0)
    assert strat.min_cash_sweep_pct(cfg) == pytest.approx(0.05)
    assert cfg.rank_mode == "lead"
    assert cfg.min_down_bars == 40
    assert cfg.min_drawdown_pct == pytest.approx(0.20)
    assert cfg.min_trough_age == 30
    assert cfg.require_positive_mom is True
    assert cfg.require_excess_rs_positive is True
    assert cfg.require_sma50_reclaim is True
    assert cfg.min_cum_split_factor == pytest.approx(0.05)
    assert cfg.require_breakout_quality is True
    assert cfg.min_breakout_vol_ratio == pytest.approx(1.1)
    assert cfg.min_stop_atr_mult == pytest.approx(1.5)
    assert cfg.base_window == 20
    assert cfg.bbw_median_window == 126
    assert cfg.trail_atr_mult == pytest.approx(4.0)
    assert cfg.chandelier_atr_mult == pytest.approx(0.0)
    assert cfg.be_lock_r == pytest.approx(2.5)
    assert cfg.be_lock_buffer_pct == pytest.approx(0.0025)
    assert cfg.be_risk_atr_cap == pytest.approx(2.5)
    assert cfg.structure_stop_mode is False
    assert cfg.structure_stop_confirm_bars == 2
    assert cfg.dead_money_bars == 90
    assert cfg.use_excess_rs is True
    assert cfg.spy_regime_mode == "sma50_200"
    assert cfg.max_entries_per_day == 1
    assert cfg.max_per_sector == 2
    assert cfg.stopout_cooldown == 40
    assert cfg.min_cash_sweep_usd == pytest.approx(10_000.0)
    assert cfg.min_cash_sweep_pct == pytest.approx(0.05)

    # Asset-class purity: leaked ETFs, inverse/leveraged funds, FX/bond funds, preferreds, and CEFs excluded
    for non_eq in (
        "SCO", "DUG", "YANG", "BIS", "EUO", "EDC", "INDL", "BRZU", "CURE",
        "ZROZ", "PHK", "CAF", "FXE", "EIDO", "THD", "EWQ", "HDV",
        "BBN", "DGP", "EZA", "FDL", "FXN", "FXP", "GGN", "GXC",
        "IDX", "ITM", "PEY", "SCHH", "SGOL", "SLMBP", "TBF", "URE",
    ):
        assert non_eq in NON_EQUITY_EXCLUSIONS
    for real_stock in ("MSTR", "NVDA", "ECPG"):
        assert real_stock not in NON_EQUITY_EXCLUSIONS

    cand = strat.evaluate_entry(df_rev, df_rev["Date"].iloc[-1], cfg)
    assert cand["date"] is not None
    assert cand["pattern_type"] == "REVERSAL_SQUEEZE_BASE"
    assert cand["is_recovery_base"] is True
    assert cand["down_bars_1y"] >= 40
    assert cand["prior_drawdown_pct"] >= 20.0
    assert cand["trough_age"] >= 30
    assert cand["ret_126_pct"] > 0.0
    assert cand["turnaround_lead_score"] > 0.0
    assert cand["atr14"] < cand["atr252"]
    assert cand["bbw_prev"] <= cand["bbw_median"]
    assert cand["close"] > cand["sma200"]
    assert cand["close"] > cand["consol_high"]
    assert cand["initial_stop"] == pytest.approx(cand["consol_low"])
    assert cand["initial_stop"] < cand["close"]
    assert (cand["close"] - cand["initial_stop"]) >= 1.5 * cand["atr14"] - 0.02
    assert strat.accept_candidate(cand, cfg)[0] is True
    assert strat.entry_notional_pct(cand, cfg) is None
    assert strat.entry_risk_pct(cand, cfg) == pytest.approx(0.015)

    # Native 1.5% risk / 20-day base floor stop sizing capped at 15% weight
    shares, fill, _ = compute_shares_for_entry(
        equity=100_000.0,
        cash=100_000.0,
        raw_entry_price=cand["close"],
        initial_stop=cand["initial_stop"],
        avg_dollar_volume=cand["dollar_volume"],
        slippage_bps=0.0,
        risk_pct=strat.entry_risk_pct(cand, cfg),
        max_position_weight=strat.max_position_weight(cfg),
    )
    assert shares > 0
    assert shares * (fill - cand["initial_stop"]) <= 100_000.0 * 0.015 + 1e-6
    assert shares * fill <= 100_000.0 * 0.15 + 1e-6

    # Optional RB_RANK_MODE=sharpe ranks by rs_126_sharpe * near_52w_high via rank_score
    cfg_sharpe = type(cfg)(**{**cfg.__dict__, "rank_mode": "sharpe"})
    cand_sharpe = strat.evaluate_entry(df_rev, df_rev["Date"].iloc[-1], cfg_sharpe)
    assert cand_sharpe["rank_mode"] == "sharpe"
    assert cand_sharpe["rank_score"] == pytest.approx(
        round(cand_sharpe["rs_126_sharpe"] * cand_sharpe["near_52w_high"], 6)
    )

    # Ranking by excess_ret_126 * near_52w avoids rewarding collapsed buyout pins
    c_leader = {
        "ticker": "LEAD", "turnaround_lead_score": 0.42, "accum_ratio": 1.60, "contraction_ratio": 0.85,
    }
    c_pin = {
        "ticker": "PIN_", "turnaround_lead_score": 0.18, "accum_ratio": 4.00, "contraction_ratio": 0.11,
    }
    c_mid = {
        "ticker": "MID_", "turnaround_lead_score": 0.30, "accum_ratio": 1.20, "contraction_ratio": 0.70,
    }
    ranked = strat.rank_candidates([c_pin, c_mid, c_leader])
    assert ranked[0]["ticker"] == "LEAD"
    assert ranked[-1]["ticker"] == "PIN_"

    # Open Positions report retains both current stop and initial stop %
    fake_state = {
        "metadata": {"strategy": "reversal_breakout", "account_id": "reversal_breakout", "timeframe": "daily", "mode": "backtest", "max_positions": 20, "last_processed_date": "2026-12-11"},
        "summary": {
            "total_equity": 100_000.0, "cash": 90_000.0, "invested_value": 10_000.0,
            "total_profit_usd": 0.0, "total_return_pct": 0.0, "win_rate_pct": 0.0,
            "wins": 0, "losses": 0, "total_trades": 1, "profit_factor": 0.0,
            "payoff_ratio": 0.0, "avg_r_multiple": 0.0, "avg_win_usd": 0.0, "avg_loss_usd": 0.0,
            "avg_duration_days": 0.0, "avg_duration_bars": 0.0, "sharpe_ratio": 0.0,
            "current_drawdown_pct": 0.0, "current_drawdown_usd": 0.0,
            "max_drawdown_pct": 0.0, "max_drawdown_usd": 0.0,
            "paid_tax_usd": 0.0, "paid_tax_ils": 0.0, "active_loss_carryforward_ils": 0.0,
        },
        "open_positions": [{
            "ticker": "REV", "shares": 100, "entry_date": "2026-12-01",
            "entry_price": 100.0, "current_price": 110.0,
            "unrealized_pnl_pct": 10.0, "unrealized_pnl_usd": 1000.0,
            "current_stop": 102.50, "initial_stop": 90.0,
        }],
        "closed_trades": [], "equity_curve": [], "last_run_report": {},
    }
    txt = format_report_text(fake_state)
    assert "Stop $102.50 | Init $90.00 (-10.0%)" in txt


def test_reversal_breakout_rejects_sideways_chop_wide_base_and_below_sma200():
    from strategies.reversal_breakout import ReversalBreakoutConfig, ReversalBreakoutStrategy

    strat = ReversalBreakoutStrategy()
    cfg = strat.prepare_config()

    # 1. AIG-style sideways range-bound stock (peak-to-trough < 20%) rejected
    df_chop = _build_reversal_squeeze_df("AIG_CHOP", choppy_range_only=True)
    assert strat.evaluate_entry(df_chop, df_chop["Date"].iloc[-1], cfg)["date"] is None

    # 2. Loose/expanding volatility base (no BBW squeeze / ATR cool-down) rejected
    df_wide = _build_reversal_squeeze_df("WIDE", tight_base=False)
    assert strat.evaluate_entry(df_wide, df_wide["Date"].iloc[-1], cfg)["date"] is None

    # 3. Downtrend still below SMA200 rejected
    dates = pd.bdate_range("2023-01-02", periods=440)
    down = np.linspace(150.0, 60.0, 440)
    df_down = pd.DataFrame({
        "Date": dates, "Open": down, "High": down * 1.01, "Low": down * 0.99,
        "Close": down, "Volume": np.full(440, 1_500_000.0),
    })
    df_down.attrs["ticker"] = "DOWN"
    assert strat.evaluate_entry(df_down, dates[-1], cfg)["date"] is None

    # 4. accept_candidate rejects invalid stop bounds
    assert strat.accept_candidate({"close": 100.0, "initial_stop": 100.5}, cfg)[0] is False
    assert strat.accept_candidate({"close": 100.0, "initial_stop": 99.5}, cfg)[0] is False
    assert strat.accept_candidate({"close": 100.0, "initial_stop": 40.0}, cfg)[0] is False

    # 5. Negative 6-month recovery drift rejected by require_positive_mom
    df_neg_mom = _build_reversal_squeeze_df("NEG6M")
    df_neg_mom.loc[df_neg_mom.index[-127], "Close"] = df_neg_mom["Close"].iloc[-1] + 5.0
    assert strat.evaluate_entry(df_neg_mom, df_neg_mom["Date"].iloc[-1], cfg)["date"] is None
    cfg_allow_neg = ReversalBreakoutConfig(**{**cfg.__dict__, "require_positive_mom": False})
    assert strat.evaluate_entry(df_neg_mom, df_neg_mom["Date"].iloc[-1], cfg_allow_neg)["date"] is not None

    # 6. Breakout bar quality: weak upper-wick rejection (lower-half close) rejected
    df_wick = _build_reversal_squeeze_df("WICK")
    df_wick.loc[df_wick.index[-1], "High"] = df_wick["Close"].iloc[-1] + 8.0
    assert strat.evaluate_entry(df_wick, df_wick["Date"].iloc[-1], cfg)["date"] is None

    # 7. Breakout bar quality: low volume expansion (< 1.1x avg20) rejected
    df_lowvol = _build_reversal_squeeze_df("LVOL")
    df_lowvol.loc[df_lowvol.index[-1], "Volume"] = 600_000.0
    assert strat.evaluate_entry(df_lowvol, df_lowvol["Date"].iloc[-1], cfg)["date"] is None

    # 8. ATR-floor stop protection widens a hyper-tight base box stop to >= min_stop_atr_mult * ATR14
    df_tight = _build_reversal_squeeze_df("ATRFLR")
    cfg_wide_floor = ReversalBreakoutConfig(**{**cfg.__dict__, "min_stop_atr_mult": 4.0})
    cand_def = strat.evaluate_entry(df_tight, df_tight["Date"].iloc[-1], cfg)
    cand_flr = strat.evaluate_entry(df_tight, df_tight["Date"].iloc[-1], cfg_wide_floor)
    assert cand_def["date"] is not None and cand_flr["date"] is not None
    assert cand_flr["initial_stop"] < cand_def["initial_stop"]


def test_reversal_breakout_causality_spy_regime_and_zigzag_trail():
    from strategies.reversal_breakout import ReversalBreakoutConfig, ReversalBreakoutStrategy

    df_full = _build_reversal_squeeze_df("CAUS")
    dates = df_full["Date"]
    strat = ReversalBreakoutStrategy()
    cfg = strat.prepare_config()
    pre_full = strat.precompute_history(df_full, dates.iloc[-1], cfg)
    assert pre_full is not None and pre_full["breakouts"]

    b_idx = len(df_full) - 1
    assert b_idx in pre_full["breakouts"]
    sig_cut = strat.evaluate_entry(df_full, dates.iloc[b_idx], cfg)
    sig_pre = strat.evaluate_precomputed_entry(pre_full, b_idx, cfg)
    assert sig_cut["date"] is not None and sig_pre is not None
    assert sig_cut["turnaround_score"] == pytest.approx(sig_pre["turnaround_score"])
    assert sig_cut["accum_ratio"] == pytest.approx(sig_pre["accum_ratio"])
    assert sig_cut["contraction_ratio"] == pytest.approx(sig_pre["contraction_ratio"])
    assert sig_cut["initial_stop"] == pytest.approx(sig_pre["initial_stop"])

    # Default SPY > SMA50 & SMA200 dual regime vs optional sma50/sma200/off modes
    spy_bear = pd.Series([400.0] * b_idx + [300.0], index=dates)
    assert strat.evaluate_precomputed_entry(pre_full, b_idx, cfg, bench_close=spy_bear) is None
    cfg_off = ReversalBreakoutConfig(**{**cfg.__dict__, "spy_regime_mode": "off"})
    assert strat.evaluate_precomputed_entry(pre_full, b_idx, cfg_off, bench_close=spy_bear) is not None

    # Early bear-bottom thrust (SPY < SMA200, SPY > SMA50): blocked in default sma50_200 & sma200 modes, allowed in sma50 mode
    spy_vals = np.concatenate([
        np.full(len(dates) - 60, 500.0),
        np.linspace(350.0, 410.0, 60),
    ])
    spy_thrust = pd.Series(spy_vals, index=dates)
    assert strat.evaluate_precomputed_entry(pre_full, b_idx, cfg, bench_close=spy_thrust) is None
    cfg_sma50 = ReversalBreakoutConfig(**{**cfg.__dict__, "spy_regime_mode": "sma50"})
    cand_rs = strat.evaluate_precomputed_entry(pre_full, b_idx, cfg_sma50, bench_close=spy_thrust)
    assert cand_rs is not None
    assert "spy_ret_126_pct" in cand_rs and "excess_ret_126_pct" in cand_rs
    expected_excess = (cand_rs["ret_126_pct"] - cand_rs["spy_ret_126_pct"]) / 100.0
    assert cand_rs["excess_ret_126_pct"] == pytest.approx(expected_excess * 100.0, abs=0.05)
    assert cand_rs["turnaround_lead_score"] == pytest.approx(expected_excess * cand_rs["near_52w_high"], abs=1e-4)

    cfg_spy200 = ReversalBreakoutConfig(**{**cfg.__dict__, "spy_regime_mode": "sma200"})
    assert strat.evaluate_precomputed_entry(pre_full, b_idx, cfg_spy200, bench_close=spy_thrust) is None

    # Benchmark laggard (excess_ret_126 <= 0) rejected by default
    spy_hot = pd.Series(np.linspace(200.0, 400.0, len(dates)), index=dates)
    assert strat.evaluate_precomputed_entry(pre_full, b_idx, cfg, bench_close=spy_hot) is None
    cfg_allow_lag = ReversalBreakoutConfig(**{**cfg.__dict__, "require_excess_rs_positive": False})
    assert strat.evaluate_precomputed_entry(pre_full, b_idx, cfg_allow_lag, bench_close=spy_hot) is not None

    # Causal reverse-split zombie filter (>= 20:1 cumulative reverse split)
    df_rsplit = df_full.copy()
    splits_col = np.zeros(len(df_rsplit), dtype=float)
    splits_col[150] = 0.04  # 1-for-25 reverse split
    df_rsplit["Stock Splits"] = splits_col
    assert strat.evaluate_entry(df_rsplit, dates.iloc[-1], cfg)["date"] is None
    cfg_no_split_guard = ReversalBreakoutConfig(**{**cfg.__dict__, "min_cum_split_factor": 0.0})
    assert strat.evaluate_entry(df_rsplit, dates.iloc[-1], cfg_no_split_guard)["date"] is not None

    # Rising SMA50 reclaim filter rejects setups with close <= SMA50 or non-rising SMA50
    df_below_sma50 = df_full.copy()
    df_below_sma50.loc[df_below_sma50.index[-40:-21], "Close"] = df_below_sma50["Close"].iloc[-40:-21] + 25.0
    assert strat.evaluate_entry(df_below_sma50, dates.iloc[-1], cfg)["date"] is None

    # Causal 4.0x ATR14 ZigZag trailing stop: gated on net breakeven when entry_price > 0
    t_dates = pd.bdate_range("2025-01-02", periods=90)
    seg = np.concatenate([
        np.linspace(100.0, 120.0, 25),
        np.linspace(120.0, 110.0, 15),
        np.linspace(110.0, 132.0, 25),
        np.linspace(132.0, 121.0, 10),
        np.linspace(121.0, 145.0, 15),
    ])
    df_trail = pd.DataFrame({
        "Date": t_dates, "Open": seg, "High": seg + 0.8, "Low": seg - 0.8,
        "Close": seg, "Volume": np.full(90, 1_000_000.0),
    })
    # Pre-BE position must NOT lock in a negative-R loss from swing lows
    pos_pre_be = {
        "entry_date": t_dates[0].strftime("%Y-%m-%d"),
        "entry_price": 130.0,
        "initial_stop": 95.0,
        "current_stop": 95.0,
    }
    res_pre_be = strat.update_trailing_stop(pos_pre_be, df_trail, t_dates[-1], cfg)
    assert res_pre_be is None or "new_stop" not in res_pre_be

    # Post-BE position ratchets upward on confirmed higher swing low >= net BE floor
    pos = {
        "entry_date": t_dates[0].strftime("%Y-%m-%d"),
        "entry_price": 100.0,
        "initial_stop": 95.0,
        "current_stop": 100.25,
    }
    res = strat.update_trailing_stop(pos, df_trail, t_dates[-1], cfg)
    assert res is not None
    assert res["new_stop"] > 100.25
    assert res["new_stop"] < float(df_trail["Close"].iloc[-1])
    assert "Higher swing low @" in res["reason"]

    # Optional legacy Stage 1: Failed-breakout exit (off by default, tested when enabled)
    cfg_legacy_exit = ReversalBreakoutConfig(
        **{
            **cfg.__dict__,
            "structure_stop_mode": True,
            "chandelier_atr_mult": 3.5,
            "be_lock_r": 2.0,
            "dead_money_bars": 60,
        }
    )
    lin_dates = pd.bdate_range("2025-01-02", periods=45)
    lin_close = np.linspace(100.0, 130.0, 45)
    df_lin = pd.DataFrame({
        "Date": lin_dates, "Open": lin_close, "High": lin_close + 0.5, "Low": lin_close - 0.5,
        "Close": lin_close, "Volume": np.full(45, 1_000_000.0),
    })
    pos_fail_low = {
        "entry_date": lin_dates[0].strftime("%Y-%m-%d"),
        "entry_price": 140.0,
        "initial_stop": 120.0,
        "current_stop": 120.0,
        "consol_high": 138.0,
        "consol_low": 132.0,
    }
    # Default config keeps stop at initial_stop (no premature mid-base shakeout)
    res_no_fail = strat.update_trailing_stop(pos_fail_low, df_lin, lin_dates[-1], cfg)
    assert res_no_fail is None or not res_no_fail.get("exit")

    res_fail_low = strat.update_trailing_stop(pos_fail_low, df_lin, lin_dates[-1], cfg_legacy_exit)
    assert res_fail_low is not None and res_fail_low["exit"] is True
    assert res_fail_low["exit_reason"] == "FAILED_BREAKOUT_EXIT"

    pos_fail_mid_1 = {
        "entry_date": lin_dates[0].strftime("%Y-%m-%d"),
        "entry_price": 140.0,
        "initial_stop": 120.0,
        "current_stop": 120.0,
        "consol_high": 138.0,
        "consol_low": 125.0,  # base_mid = 131.5; close=130 is below base_mid but above consol_low
        "below_base_mid_streak": 0,
    }
    res_mid_1 = strat.update_trailing_stop(pos_fail_mid_1, df_lin, lin_dates[-1], cfg_legacy_exit)
    assert res_mid_1 is not None and not res_mid_1.get("exit")
    assert res_mid_1["update_fields"]["below_base_mid_streak"] == 1
    pos_fail_mid_2 = {**pos_fail_mid_1, "below_base_mid_streak": 1}
    res_mid_2 = strat.update_trailing_stop(pos_fail_mid_2, df_lin, lin_dates[-1], cfg_legacy_exit)
    assert res_mid_2 is not None and res_mid_2["exit"] is True
    assert res_mid_2["exit_reason"] == "FAILED_BREAKOUT_EXIT"

    # Stage 4: Default dead-money time stop exits flat/underwater positions held >= 90 bars
    pos_dead = {
        "entry_date": t_dates[0].strftime("%Y-%m-%d"),
        "entry_price": 150.0,
        "initial_stop": 95.0,
        "current_stop": 95.0,
        "bars_held": 90,
    }
    res_dead = strat.update_trailing_stop(pos_dead, df_trail, t_dates[-1], cfg)
    assert res_dead is not None and res_dead["exit"] is True
    assert res_dead["exit_reason"] == "DEAD_MONEY_90B"

    # Profitable positions held >= 90 bars stay open and continue trailing
    pos_win = {**pos_dead, "entry_price": 100.0}
    res_win = strat.update_trailing_stop(pos_win, df_trail, t_dates[-1], cfg)
    assert res_win is not None and not res_win.get("exit")
    assert res_win["new_stop"] > 95.0

    # Stage 2: Net breakeven profit-lock @ +2.5R default (or +2.0R when configured)
    # +1.5R (entry=100, init=80 -> 1R=20 -> +2R=140; close=130 is +1.5R): must NOT trigger BE lock
    pos_below_be = {
        "entry_date": lin_dates[0].strftime("%Y-%m-%d"),
        "entry_price": 100.0,
        "initial_stop": 80.0,
        "current_stop": 80.0,
        "peak_close": 130.0,
        "bars_held": 44,
    }
    assert strat.update_trailing_stop(pos_below_be, df_lin, lin_dates[-1], cfg) is None

    # +2.0R (entry=100, init=85 -> 1R=15 -> close=130 is +2.0R): below default +2.5R BE lock, triggers at legacy 2.0R
    pos_at_be = {
        "entry_date": lin_dates[0].strftime("%Y-%m-%d"),
        "entry_price": 100.0,
        "initial_stop": 85.0,
        "current_stop": 85.0,
        "peak_close": 130.0,
        "bars_held": 44,
    }
    assert strat.update_trailing_stop(pos_at_be, df_lin, lin_dates[-1], cfg) is None
    cfg_be_only = ReversalBreakoutConfig(**{**cfg_legacy_exit.__dict__, "chandelier_atr_mult": 0.0})
    res_be = strat.update_trailing_stop(pos_at_be, df_lin, lin_dates[-1], cfg_be_only)
    assert res_be is not None and res_be["new_stop"] == pytest.approx(100.25)
    assert "Net breakeven lock @ $100.25" in res_be["reason"]

    # Optional Stage 3a: Hybrid Chandelier trail kicks in when explicitly enabled
    res_chan = strat.update_trailing_stop(pos_at_be, df_lin, lin_dates[-1], cfg_legacy_exit)
    assert res_chan is not None and res_chan["new_stop"] > 100.25
    assert "Chandelier" in res_chan["reason"]

    # Stage 3b: Higher ZigZag swing low beats BE lock once trade is well past +2.5R
    pos_be_vs_zz = {
        "entry_date": t_dates[0].strftime("%Y-%m-%d"),
        "entry_price": 100.0,
        "initial_stop": 85.0,
        "current_stop": 85.0,
        "bars_held": 89,
    }
    res_zz_wins = strat.update_trailing_stop(pos_be_vs_zz, df_trail, t_dates[-1], cfg)
    assert res_zz_wins is not None and res_zz_wins["new_stop"] > 100.25
    assert "Higher swing low @" in res_zz_wins["reason"]


def test_compact_v2_portfolio_state_round_trip(tmp_path):
    from portfolio_bot import create_empty_portfolio_state, load_portfolio_state, save_portfolio_state

    state = create_empty_portfolio_state("daily", strategy_name="reversal_breakout", account_id="reversal_breakout")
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

    loaded = load_portfolio_state(str(compact_path), "daily", strategy_name="reversal_breakout")
    assert isinstance(loaded["equity_curve"], list)
    assert len(loaded["equity_curve"]) == 20
    assert loaded["equity_curve"][0]["date"] == "2025-01-01"
    assert loaded["equity_curve"][0]["equity"] == pytest.approx(100_123.46)
    assert "benchmark_qqq_norm" not in loaded["equity_curve"][0]


def test_reversal_breakout_retest_entry_toggle(monkeypatch):
    from strategies.reversal_breakout import ReversalBreakoutStrategy

    strat = ReversalBreakoutStrategy()
    monkeypatch.setenv("RB_ENTRY_MODE", "")
    monkeypatch.setenv("RB_RETEST_WINDOW", "")
    cfg_def = strat.prepare_config()
    assert cfg_def.entry_mode == "breakout"
    assert cfg_def.retest_window == 15

    monkeypatch.setenv("RB_ENTRY_MODE", "bogus")
    with pytest.raises(ValueError, match="RB_ENTRY_MODE"):
        strat.prepare_config()

    monkeypatch.setenv("RB_ENTRY_MODE", "retest")
    monkeypatch.setenv("RB_RETEST_WINDOW", "10")
    cfg_ret = strat.prepare_config()
    assert cfg_ret.entry_mode == "retest"
    assert cfg_ret.retest_window == 10

    df_base = _build_reversal_squeeze_df("RET")
    b_idx = len(df_base) - 1
    bh = float(df_base["High"].iloc[b_idx - 20 : b_idx].max())
    bl = float(df_base["Low"].iloc[b_idx - 20 : b_idx].min())

    # Breakout bar itself must NOT trigger in retest mode
    assert strat.evaluate_entry(df_base, df_base["Date"].iloc[b_idx], cfg_ret)["date"] is None

    def _extend(df, rows):
        last_dt = df["Date"].iloc[-1]
        extra = pd.DataFrame({
            "Date": pd.bdate_range(last_dt + pd.Timedelta(days=1), periods=len(rows)),
            "Open": [r[0] for r in rows],
            "High": [r[1] for r in rows],
            "Low": [r[2] for r in rows],
            "Close": [r[3] for r in rows],
            "Volume": [r[4] for r in rows],
        })
        out = pd.concat([df, extra], ignore_index=True)
        out.attrs = dict(df.attrs)
        return out

    # Case 1: intraday bullish test & hold (upper-half close) triggers once
    df_hold = _extend(df_base, [
        (bh + 3.0, bh + 4.0, bh + 1.5, bh + 3.2, 1_800_000.0),
        (bh + 2.5, bh + 3.5, bh - 0.1, bh + 2.0, 1_600_000.0),
        (bh + 2.0, bh + 3.0, bh - 0.1, bh + 2.2, 1_600_000.0),
    ])
    pre_hold = strat.precompute_history(df_hold, df_hold["Date"].iloc[-1], cfg_ret)
    assert pre_hold is not None
    assert (b_idx + 2) in pre_hold["breakouts"]
    assert (b_idx + 3) not in pre_hold["breakouts"]  # one-shot per breakout
    sig_live = strat.evaluate_entry(df_hold, df_hold["Date"].iloc[b_idx + 2], cfg_ret)
    sig_pre = strat.evaluate_precomputed_entry(pre_hold, b_idx + 2, cfg_ret)
    assert sig_live["date"] is not None and sig_pre is not None
    assert sig_live["pattern_type"] == "REVERSAL_SQUEEZE_RETEST"
    assert sig_live["retest_bars"] == 2
    assert sig_live["initial_stop"] == pytest.approx(round(bl, 2))
    assert sig_live["turnaround_lead_score"] == pytest.approx(sig_pre["turnaround_lead_score"])

    # Case 2: falling-knife red touch (lower-half close) is rejected, then bullish follow-through fires
    df_knife = _extend(df_base, [
        (bh + 3.0, bh + 3.5, bh - 0.1, bh + 0.3, 1_800_000.0),  # bottom ~11% of bar -> skip
        (bh + 0.5, bh + 2.2, bh + 0.4, bh + 2.0, 1_700_000.0),  # higher close, upper half -> fire
        (bh + 2.0, bh + 3.0, bh - 0.1, bh + 2.2, 1_600_000.0),
    ])
    pre_knife = strat.precompute_history(df_knife, df_knife["Date"].iloc[-1], cfg_ret)
    assert pre_knife is not None
    assert (b_idx + 1) not in pre_knife["breakouts"]
    assert (b_idx + 2) in pre_knife["breakouts"]
    assert (b_idx + 3) not in pre_knife["breakouts"]

    # Case 3: multi-day dip below base_high (holding >= base_mid) then bullish reclaim fires once
    df_reclaim = _extend(df_base, [
        (bh + 1.0, bh + 1.2, bh - 0.5, bh - 0.3, 1_500_000.0),
        (bh - 0.2, bh + 2.5, bh + 0.1, bh + 2.0, 1_700_000.0),
        (bh + 2.0, bh + 3.0, bh - 0.1, bh + 2.2, 1_600_000.0),
    ])
    pre_rec = strat.precompute_history(df_reclaim, df_reclaim["Date"].iloc[-1], cfg_ret)
    assert pre_rec is not None
    assert (b_idx + 1) not in pre_rec["breakouts"]
    assert (b_idx + 2) in pre_rec["breakouts"]
    assert (b_idx + 3) not in pre_rec["breakouts"]

    # Case 4: close below base_mid (even while still above base_low) invalidates the pending retest
    b_mid = 0.5 * (bh + bl)
    df_mid_fail = _extend(df_base, [
        (bh + 0.5, bh + 0.8, bl + 0.3, b_mid - 0.2, 1_800_000.0),
        (b_mid, bh + 2.2, b_mid, bh + 1.8, 1_800_000.0),
    ])
    pre_mid = strat.precompute_history(df_mid_fail, df_mid_fail["Date"].iloc[-1], cfg_ret)
    assert pre_mid is not None and (b_idx + 2) not in pre_mid["breakouts"]

    # Case 5: near-retest inside base_high + 0.25 * b_atr (pulling back below b_close) fires
    df_near = _extend(df_base, [
        (bh + 2.8, bh + 3.5, bh + 0.15, bh + 2.5, 1_700_000.0),
    ])
    pre_near = strat.precompute_history(df_near, df_near["Date"].iloc[-1], cfg_ret)
    assert pre_near is not None and (b_idx + 1) in pre_near["breakouts"]

    # Case 6: pullback after retest_window expires does not trigger
    df_exp = _extend(
        df_base,
        [(bh + 3.0, bh + 4.0, bh + 1.5, bh + 3.0, 1_800_000.0)] * 11
        + [(bh + 2.0, bh + 3.0, bh - 0.1, bh + 2.0, 1_600_000.0)],
    )
    pre_exp = strat.precompute_history(df_exp, df_exp["Date"].iloc[-1], cfg_ret)
    assert pre_exp is not None and (b_idx + 12) not in pre_exp["breakouts"]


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


def test_fundamental_turnaround_gates_and_ranking():
    from strategies.fundamental_turnaround import (
        FundamentalTurnaroundConfig,
        FundamentalTurnaroundStrategy,
        evaluate_fundamental_snapshot,
    )
    from strategies._sec_fundamentals import FundamentalTimeline
    from time_utils import to_day_i64

    cfg_boost = FundamentalTurnaroundConfig.from_env()
    assert cfg_boost.fundamental_mode == "boost"
    assert cfg_boost.max_share_dilution_yoy == pytest.approx(0.20)
    cfg_strict = FundamentalTurnaroundConfig(
        **{**cfg_boost.__dict__, "fundamental_mode": "strict", "max_share_dilution_yoy": 0.15}
    )
    sig_d = to_day_i64("2024-06-15")

    tl = FundamentalTimeline.from_synthetic_records([
        {
            "filed": "2024-05-01",
            "piotroski_score": 7,
            "piotroski_available": 9,
            "rev_growth": 0.12,
            "ttm_ocf": 50_000_000.0,
            "ttm_op_income": 30_000_000.0,
            "ttm_fcf": 25_000_000.0,
            "prev_ttm_fcf": 10_000_000.0,
            "share_dilution_yoy": 0.01,
        },
        # Future filing must NEVER leak into 2024-06-15
        {
            "filed": "2024-08-15",
            "piotroski_score": 2,
            "piotroski_available": 9,
            "rev_growth": -0.25,
            "ttm_ocf": -20_000_000.0,
            "ttm_op_income": -15_000_000.0,
            "ttm_fcf": -30_000_000.0,
            "prev_ttm_fcf": 10_000_000.0,
            "share_dilution_yoy": 0.40,
        },
    ])
    snap_causal = tl.as_of(sig_d)
    ok, reason, fields = evaluate_fundamental_snapshot(snap_causal, sig_d, cfg_strict)
    assert ok is True, reason
    assert fields["f_score"] == 7
    assert fields["fund_filed_date"] == "2024-05-01"

    # Deteriorating value trap rejected by BOTH strict and boost modes
    snap_bad = tl.as_of(to_day_i64("2024-09-01"))
    ok_bad_s, _, _ = evaluate_fundamental_snapshot(snap_bad, to_day_i64("2024-09-01"), cfg_strict)
    assert ok_bad_s is False
    ok_bad_b, _, _ = evaluate_fundamental_snapshot(snap_bad, to_day_i64("2024-09-01"), cfg_boost)
    assert ok_bad_b is False

    # Stale filing rejected in strict (>450d), treated as neutral in boost
    ok_stale, reason_stale, _ = evaluate_fundamental_snapshot(snap_causal, to_day_i64("2026-01-01"), cfg_strict)
    assert ok_stale is False
    assert "stale" in reason_stale
    ok_stale_b, _, fields_stale_b = evaluate_fundamental_snapshot(snap_causal, to_day_i64("2026-01-01"), cfg_boost)
    assert ok_stale_b is True
    assert fields_stale_b["fund_present"] is False
    assert fields_stale_b["f_score_norm"] == pytest.approx(0.5)

    # Early turnaround with negative OCF/OpInc allowed IF FCF is inflecting upward + F>=5 + rev>=0
    tl_turn = FundamentalTimeline.from_synthetic_records([
        {
            "filed": "2024-05-01",
            "piotroski_score": 5,
            "piotroski_available": 9,
            "rev_growth": 0.02,
            "ttm_ocf": -5_000_000.0,
            "ttm_op_income": -2_000_000.0,
            "ttm_fcf": -10_000_000.0,
            "prev_ttm_fcf": -40_000_000.0,
            "share_dilution_yoy": 0.04,
        },
    ])
    ok_turn, reason_turn, _ = evaluate_fundamental_snapshot(tl_turn.as_of(sig_d), sig_d, cfg_strict)
    assert ok_turn is True, reason_turn

    # Boost mode admits early turnaround with lagging negative TTM revenue when NOT distressed
    tl_early_rev = FundamentalTimeline.from_synthetic_records([
        {
            "filed": "2024-05-01",
            "piotroski_score": 5,
            "piotroski_available": 9,
            "rev_growth": -0.06,
            "ttm_ocf": 12_000_000.0,
            "share_dilution_yoy": 0.03,
        },
    ])
    ok_er_s, _, _ = evaluate_fundamental_snapshot(tl_early_rev.as_of(sig_d), sig_d, cfg_strict)
    assert ok_er_s is False
    ok_er_b, reason_er_b, _ = evaluate_fundamental_snapshot(tl_early_rev.as_of(sig_d), sig_d, cfg_boost)
    assert ok_er_b is True, reason_er_b

    # Serial diluter rejected in strict (>15%) and boost (>20%)
    tl_dil = FundamentalTimeline.from_synthetic_records([
        {
            "filed": "2024-05-01",
            "piotroski_score": 6,
            "piotroski_available": 9,
            "rev_growth": 0.05,
            "ttm_ocf": 10_000_000.0,
            "share_dilution_yoy": 0.25,
        },
    ])
    ok_dil, reason_dil, _ = evaluate_fundamental_snapshot(tl_dil.as_of(sig_d), sig_d, cfg_strict)
    assert ok_dil is False
    assert "dilution" in reason_dil
    ok_dil_b, reason_dil_b, _ = evaluate_fundamental_snapshot(tl_dil.as_of(sig_d), sig_d, cfg_boost)
    assert ok_dil_b is False
    assert "dilution" in reason_dil_b

    # Distressed composite (F=2/9 + shrinking rev + negative OCF/OpInc/FCF) rejected even in boost
    tl_distressed = FundamentalTimeline.from_synthetic_records([
        {
            "filed": "2024-05-01",
            "piotroski_score": 2,
            "piotroski_available": 9,
            "rev_growth": -0.15,
            "ttm_ocf": -5_000_000.0,
            "ttm_op_income": -8_000_000.0,
            "ttm_fcf": -12_000_000.0,
            "prev_ttm_fcf": -10_000_000.0,
            "share_dilution_yoy": 0.02,
        },
    ])
    ok_dist, reason_dist, _ = evaluate_fundamental_snapshot(tl_distressed.as_of(sig_d), sig_d, cfg_boost)
    assert ok_dist is False
    assert "distressed" in reason_dist

    # Missing filing rejected in strict, neutral pass-through in boost (foreign issuers / ADRs)
    ok_miss, reason_miss, _ = evaluate_fundamental_snapshot(None, sig_d, cfg_strict)
    assert ok_miss is False
    assert "missing" in reason_miss
    ok_miss_b, reason_miss_b, fields_miss_b = evaluate_fundamental_snapshot(None, sig_d, cfg_boost)
    assert ok_miss_b is True, reason_miss_b
    assert fields_miss_b["fund_present"] is False
    assert fields_miss_b["f_score_norm"] == pytest.approx(0.5)

    # Boost ranking: strong F-Score > neutral missing filing > weak F-Score at equal lead score
    strat = FundamentalTurnaroundStrategy()
    ranked = strat.rank_candidates([
        {"ticker": "LOWF", "turnaround_lead_score": 0.20, "f_score_norm": 4.0 / 9.0, "accum_ratio": 1.0, "fundamental_mode": "boost"},
        {"ticker": "NEUT", "turnaround_lead_score": 0.20, "f_score_norm": 0.5, "accum_ratio": 1.0, "fundamental_mode": "boost"},
        {"ticker": "HIGHF", "turnaround_lead_score": 0.20, "f_score_norm": 8.0 / 9.0, "accum_ratio": 1.0, "fundamental_mode": "boost"},
    ])
    assert [c["ticker"] for c in ranked] == ["HIGHF", "NEUT", "LOWF"]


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
