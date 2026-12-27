#!/usr/bin/env python3
"""
Quantitative Strategy Research & Stress-Testing Suite
=====================================================
Implements the full robustness audit framework on `tqqq_qqq_ema_stay_relvol` (and any
other registered `BaseStrategy`), supporting both instant offline JSON
auditing and full-replay OHLCV stress testing:

1. Baseline, Calendar-Year Stability & Sub-Period Regime Breakdown
2. Tail Concentration & Win/Loss Asymmetry (Top 5/10/5%/10%, ex-top expectancy)
3. Probabilistic & Deflated Sharpe Ratio (PSR / DSR, Bailey & Lopez de Prado 2014)
4. Statistical Luck & Monte Carlo Controls
   - Offline: R-mult t-stat, 5,000-run R-sum bootstrap, 2,000-run 20-day block bootstrap
   - Full replay: Random-entry placebo control (same SPY regime, sizing, exits, calendar)
5. Overfitting / Parameter Plateau Grid (live replay across parameter neighborhoods,
   computing % profitable, % beat SPY & QQQ after tax, worst/median/best, and true grid DSR)
6. Execution Cost & Slippage Stress Test
   - Offline: post-hoc turnover drag (+10 / +20 / +40 / +60 bps per fill)
   - Full replay: compounded replay at 1x / 2x / 4x / 8x SLIPPAGE_BPS
7. Alternative Market / Universe Cross-Testing
   - Offline: sector, entry price tier, initial stop width, holding duration
   - Full replay: `all` vs `sp500` (large-cap) vs `ex_sp500` (mid/small-cap) vs `ex_tech`

Usage:
  # Instant offline audit (zero external deps, pure Python stdlib):
  python3 bot/research_suite.py --audit-json \\
      <backtest_state.json> \\
      --out data/research/offline_audit.md

  # Full market-replay stress test (uses repo venv + market cache):
  python bot/research_suite.py --full-replay --strategy tqqq_qqq_ema_stay_relvol \\
      --sim-start 2014-01-01 --sim-end 2026-12-12 \\
      --luck-runs 20 --out-dir data/research
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import json
import math
import os
import random
import statistics
import sys
import time
from typing import Any


# ---------------------------------------------------------------------------
# Pure-stdlib statistics (PSR, DSR, bootstrap, correlation, drawdown)
# ---------------------------------------------------------------------------

def _decode_equity_curve(ec: Any) -> list[dict[str, Any]]:
    if isinstance(ec, dict) and "c" in ec and "r" in ec:
        cols = ec["c"]
        return [dict(zip(cols, row)) for row in ec["r"]]
    return list(ec or [])


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _normal_ppf(p: float) -> float:
    """Acklam inverse standard normal CDF."""
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    a = (
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e00, 3.754408661907416e00,
    )
    pl, ph = 0.02425, 1.0 - 0.02425
    if p < pl:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= ph:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _moments(xs: list[float]) -> tuple[float, float, float, float]:
    """Return `(mean, sample_std, skewness, pearson_kurtosis)`."""
    n = len(xs)
    if n < 2:
        return (xs[0] if xs else 0.0), 1e-12, 0.0, 3.0
    m = sum(xs) / n
    diffs = [x - m for x in xs]
    var = sum(d * d for d in diffs) / (n - 1)
    sd = math.sqrt(var) if var > 0 else 1e-12
    skew = (sum(d ** 3 for d in diffs) / n) / (sd ** 3)
    kurt = (sum(d ** 4 for d in diffs) / n) / (sd ** 4)
    return m, sd, skew, kurt


def probabilistic_sharpe(sr_daily: float, sr_bench_daily: float, n: int, skew: float, kurt: float) -> tuple[float, float]:
    """Bailey & Lopez de Prado (2014) Probabilistic Sharpe Ratio -> `(prob, z)`."""
    if n < 3:
        return 0.5, 0.0
    denom_sq = 1.0 - skew * sr_daily + ((kurt - 1.0) / 4.0) * (sr_daily ** 2)
    denom = math.sqrt(max(1e-12, denom_sq))
    z = (sr_daily - sr_bench_daily) * math.sqrt(n - 1) / denom
    return _normal_cdf(z), z


def expected_max_sharpe_daily(n_trials: int, var_sr_daily: float) -> float:
    """Expected maximum daily Sharpe ratio under the null across `n_trials`."""
    if n_trials <= 1 or var_sr_daily <= 0.0:
        return 0.0
    euler = 0.5772156649015329
    sd = math.sqrt(var_sr_daily)
    return sd * (
        (1.0 - euler) * _normal_ppf(1.0 - 1.0 / n_trials)
        + euler * _normal_ppf(1.0 - 1.0 / (n_trials * math.e))
    )


def _daily_rets(ec: list[dict[str, Any]], key: str = "equity") -> tuple[list[str], list[float]]:
    vals = [(str(r["date"]), float(r[key])) for r in ec if r.get(key) is not None]
    dates: list[str] = []
    rets: list[float] = []
    for i in range(1, len(vals)):
        p0, p1 = vals[i - 1][1], vals[i][1]
        if p0 > 0:
            dates.append(vals[i][0])
            rets.append(p1 / p0 - 1.0)
    return dates, rets


def _max_dd_pct(rets: list[float]) -> float:
    eq = pk = 1.0
    mdd = 0.0
    for r in rets:
        eq *= (1.0 + r)
        if eq > pk:
            pk = eq
        dd = (pk - eq) / pk
        if dd > mdd:
            mdd = dd
    return mdd * 100.0


def _corr(xs: list[float], ys: list[float]) -> float:
    n = min(len(xs), len(ys))
    if n < 2:
        return 0.0
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    dx = math.sqrt(sum((xs[i] - mx) ** 2 for i in range(n)))
    dy = math.sqrt(sum((ys[i] - my) ** 2 for i in range(n)))
    return num / (dx * dy) if (dx > 0 and dy > 0) else 0.0


def _year_returns(ec: list[dict[str, Any]], key: str = "equity") -> dict[str, float]:
    by_y: dict[str, list[float]] = defaultdict(list)
    for r in ec:
        if r.get(key) is not None:
            by_y[str(r["date"])[:4]].append(float(r[key]))
    out: dict[str, float] = {}
    prev: float | None = None
    for y in sorted(by_y):
        start = prev if prev is not None else by_y[y][0]
        end = by_y[y][-1]
        if start > 0:
            out[y] = (end / start - 1.0) * 100.0
        prev = end
    return out


def _bucket_stats(trades: list[dict[str, Any]]) -> dict[str, Any]:
    if not trades:
        return {"n": 0, "pnl": 0.0, "avg_r": 0.0, "win_rate_pct": 0.0}
    pnl = sum(float(t.get("net_usd_gain", 0.0)) for t in trades)
    avg_r = sum(float(t.get("r_multiple", 0.0)) for t in trades) / len(trades)
    wr = sum(1 for t in trades if float(t.get("net_usd_gain", 0.0)) > 0) / len(trades) * 100.0
    return {"n": len(trades), "pnl": round(pnl, 2), "avg_r": round(avg_r, 3), "win_rate_pct": round(wr, 1)}


# ---------------------------------------------------------------------------
# Offline JSON Research Audit
# ---------------------------------------------------------------------------

def audit_portfolio_state(
    state: dict[str, Any],
    label: str,
    *,
    trial_sr_daily: list[float] | None = None,
    seed: int = 42,
    block_boot_runs: int = 2000,
    r_boot_runs: int = 5000,
) -> dict[str, Any]:
    rng = random.Random(seed)
    ec = _decode_equity_curve(state.get("equity_curve", []))
    dates, rets = _daily_rets(ec, "equity")
    if len(rets) < 10:
        return {"label": label, "error": f"Insufficient equity curve points ({len(rets)})"}

    m, sd, skew, kurt = _moments(rets)
    sr_daily = m / sd
    sr_ann = sr_daily * math.sqrt(252.0)
    p0, z0 = probabilistic_sharpe(sr_daily, 0.0, len(rets), skew, kurt)

    bench_tests: dict[str, Any] = {}
    for bk in (
        "benchmark_spy_norm",
        "benchmark_spy_after_tax",
        "benchmark_qqq_norm",
        "benchmark_qqq_after_tax",
        "benchmark_qld_norm",
        "benchmark_qld_after_tax",
        "benchmark_tqqq_norm",
        "benchmark_tqqq_after_tax",
    ):
        if ec and bk in ec[0]:
            _, br = _daily_rets(ec, bk)
            if len(br) >= 10:
                bm, bsd, _, _ = _moments(br)
                bsr_d = bm / bsd
                pb, zb = probabilistic_sharpe(sr_daily, bsr_d, len(rets), skew, kurt)
                bench_tests[bk] = {
                    "bench_sharpe": round(bsr_d * math.sqrt(252.0), 3),
                    "psr_beat_pct": round(pb * 100.0, 2),
                    "z": round(zb, 3),
                }

    sr_list = list(trial_sr_daily or [])
    var_sr_d = statistics.variance(sr_list) if len(sr_list) > 1 else 0.0
    dsr_grid: dict[str, Any] = {}
    if var_sr_d > 0:
        for n_tr in (max(2, len(sr_list)), 20, 50, 100):
            sr_star = expected_max_sharpe_daily(n_tr, var_sr_d)
            pd_prob, zd = probabilistic_sharpe(sr_daily, sr_star, len(rets), skew, kurt)
            dsr_grid[f"N={n_tr}"] = {
                "dsr_pct": round(pd_prob * 100.0, 2),
                "sr_star_ann": round(sr_star * math.sqrt(252.0), 3),
                "z": round(zd, 3),
            }

    closed = state.get("closed_trades", []) or []
    stocks = [t for t in closed if not t.get("is_cash_sweep")]
    sweeps = [t for t in closed if t.get("is_cash_sweep")]
    rs = sorted(float(t.get("r_multiple", 0.0)) for t in stocks)
    pnls = sorted(float(t.get("net_usd_gain", 0.0)) for t in stocks)
    n_st = len(stocks)
    tot_pnl = sum(pnls)
    tot_r = sum(rs)
    tails: dict[str, Any] = {}
    if n_st:
        for kl, k in (
            ("top_5", min(5, n_st)),
            ("top_10", min(10, n_st)),
            ("top_5pct", max(1, round(n_st * 0.05))),
            ("top_10pct", max(1, round(n_st * 0.10))),
        ):
            top_p = sum(pnls[-k:])
            top_r = sum(rs[-k:])
            tails[kl] = {
                "k": k,
                "pnl_share_pct": round((top_p / tot_pnl * 100.0) if tot_pnl else 0.0, 1),
                "ex_top_pnl": round(tot_pnl - top_p, 2),
                "ex_top_r": round(tot_r - top_r, 2),
            }

    r_stats: dict[str, Any] = {}
    if n_st >= 2:
        rm, rsd, _, _ = _moments(rs)
        t_stat = (rm / rsd) * math.sqrt(n_st)
        p_one = 1.0 - _normal_cdf(t_stat)
        rb = sorted(sum(rng.choices(rs, k=n_st)) for _ in range(r_boot_runs))
        r_stats = {
            "t_stat": round(t_stat, 3),
            "p_one_sided": round(p_one, 6),
            "boot_p5_r": round(rb[int(0.05 * len(rb))], 2),
            "boot_p50_r": round(rb[int(0.50 * len(rb))], 2),
            "boot_p95_r": round(rb[int(0.95 * len(rb))], 2),
            "boot_prob_le_0_pct": round(sum(1 for x in rb if x <= 0) / len(rb) * 100.0, 2),
        }

    # 20-day block bootstrap preserves volatility clustering
    bl = min(20, max(5, len(rets) // 10))
    nb = max(1, len(rets) // bl)
    bs_eq, bs_sr, bs_dd = [], [], []
    for _ in range(block_boot_runs):
        samp: list[float] = []
        for _ in range(nb):
            i = rng.randint(0, len(rets) - bl)
            samp.extend(rets[i : i + bl])
        eq = 100_000.0
        for r in samp:
            eq *= (1.0 + r)
        sm, ssd, _, _ = _moments(samp)
        bs_eq.append(eq)
        bs_sr.append(sm / ssd * math.sqrt(252.0))
        bs_dd.append(_max_dd_pct(samp))
    bs_eq.sort()
    bs_sr.sort()
    bs_dd.sort()
    spy_end = float(ec[-1]["benchmark_spy_norm"]) if ec and "benchmark_spy_norm" in ec[-1] else None

    yr_s = _year_returns(ec, "equity")
    yr_spy = _year_returns(ec, "benchmark_spy_norm") if ec and "benchmark_spy_norm" in ec[0] else {}
    subperiods: dict[str, Any] = {}
    for name, lo, hi in (("2014-2019", 2014, 2019), ("2020-2022", 2020, 2022), ("2023-2026", 2023, 2026)):
        sub = [r for dt, r in zip(dates, rets) if lo <= int(dt[:4]) <= hi]
        if len(sub) < 10:
            continue
        eq = 1.0
        for r in sub:
            eq *= (1.0 + r)
        sm, ssd, _, _ = _moments(sub)
        subperiods[name] = {
            "total_return_pct": round((eq - 1.0) * 100.0, 2),
            "cagr_pct": round((eq ** (252.0 / len(sub)) - 1.0) * 100.0, 2),
            "sharpe": round(sm / ssd * math.sqrt(252.0), 3),
            "max_dd_pct": round(_max_dd_pct(sub), 2),
        }

    # Post-hoc cost stress
    summary = state.get("summary", {}) or {}
    net_profit = float(summary.get("total_profit_usd", 0.0))
    tot_turn = sum(float(t.get("entry_cost_usd", 0.0)) + float(t.get("exit_proceeds_usd", 0.0)) for t in closed)
    stock_turn = sum(float(t.get("entry_cost_usd", 0.0)) + float(t.get("exit_proceeds_usd", 0.0)) for t in stocks)
    cost_stress = {
        f"+{b}bp_per_fill": {
            "extra_drag_usd": round(tot_turn * b / 1e4, 2),
            "remaining_net_usd": round(net_profit - tot_turn * b / 1e4, 2),
            "remaining_stock_pnl_usd": round(tot_pnl - stock_turn * b / 1e4, 2),
        }
        for b in (10, 20, 40, 60)
    }

    # Cross-section breakdowns
    by_sector: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_price: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_stop: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dur: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in stocks:
        by_sector[str(t.get("sector") or "Unknown")].append(t)
        ep = float(t.get("entry_price", 0.0))
        by_price["<$20" if ep < 20 else ("$20-$50" if ep < 50 else ("$50-$100" if ep < 100 else "$100+"))].append(t)
        ist = t.get("initial_stop")
        if ist and ep > 0:
            w = (ep - float(ist)) / ep * 100.0
            sb = "<8%" if w < 8 else ("8-12%" if w < 12 else ("12-18%" if w < 18 else ("18-25%" if w < 25 else "25%+")))
            by_stop[sb].append(t)
        days = int(t.get("duration_days", 0))
        by_dur["<=30d" if days <= 30 else ("31-90d" if days <= 90 else ("91-180d" if days <= 180 else "180d+"))].append(t)

    return {
        "label": label,
        "window": f"{ec[0]['date']} -> {ec[-1]['date']}",
        "bars": len(rets),
        "headline": {
            "equity": float(summary.get("total_equity", ec[-1]["equity"])),
            "after_exit_tax_equity": float(summary.get("equity_after_exit_tax", ec[-1].get("equity_after_exit_tax", 0.0))),
            "cagr_pct": float(summary.get("cagr_pct", 0.0)),
            "max_drawdown_pct": float(summary.get("max_drawdown_pct", _max_dd_pct(rets))),
            "sharpe_ann": round(sr_ann, 3),
            "skew": round(skew, 3),
            "pearson_kurtosis": round(kurt, 2),
        },
        "psr_vs_zero": {"prob_pct": round(p0 * 100.0, 2), "z": round(z0, 3)},
        "psr_vs_benchmarks": bench_tests,
        "dsr": dsr_grid,
        "trades": {
            "stock_closed": n_st,
            "stock_pnl_usd": round(tot_pnl, 2),
            "stock_total_r": round(tot_r, 2),
            "stock_avg_r": round(tot_r / n_st, 3) if n_st else 0.0,
            "stock_median_r": round(statistics.median(rs), 3) if rs else 0.0,
            "stock_median_usd": round(statistics.median(pnls), 2) if pnls else 0.0,
            "sweep_sells": len(sweeps),
            "sweep_pnl_usd": round(sum(float(t.get("net_usd_gain", 0.0)) for t in sweeps), 2),
            "sweep_le_14d": sum(1 for t in sweeps if int(t.get("duration_days", 0)) <= 14),
            "tails": tails,
            "r_significance": r_stats,
        },
        "block_bootstrap_20d": {
            "runs": block_boot_runs,
            "eq_p5": round(bs_eq[int(0.05 * len(bs_eq))], 2),
            "eq_p50": round(bs_eq[int(0.50 * len(bs_eq))], 2),
            "eq_p95": round(bs_eq[int(0.95 * len(bs_eq))], 2),
            "sr_p5": round(bs_sr[int(0.05 * len(bs_sr))], 3),
            "sr_p50": round(bs_sr[int(0.50 * len(bs_sr))], 3),
            "sr_p95": round(bs_sr[int(0.95 * len(bs_sr))], 3),
            "dd_p50_pct": round(bs_dd[int(0.50 * len(bs_dd))], 2),
            "dd_p95_pct": round(bs_dd[int(0.95 * len(bs_dd))], 2),
            "prob_profit_pct": round(sum(1 for e in bs_eq if e > 100_000.0) / len(bs_eq) * 100.0, 2),
            "prob_beat_spy_pre_tax_pct": (
                round(sum(1 for e in bs_eq if e > spy_end) / len(bs_eq) * 100.0, 2) if spy_end else None
            ),
        },
        "calendar_years": {y: round(v, 2) for y, v in yr_s.items()},
        "positive_years": f"{sum(1 for v in yr_s.values() if v > 0)}/{len(yr_s)}",
        "years_beating_spy": (
            f"{sum(1 for y, v in yr_s.items() if v > yr_spy.get(y, 1e9))}/{len(yr_s)}" if yr_spy else None
        ),
        "subperiods": subperiods,
        "cost_stress": cost_stress,
        "cross_section": {
            "sector": {k: _bucket_stats(v) for k, v in sorted(by_sector.items(), key=lambda kv: -_bucket_stats(kv[1])["pnl"])},
            "entry_price": {k: _bucket_stats(by_price[k]) for k in ("<$20", "$20-$50", "$50-$100", "$100+") if by_price[k]},
            "stop_width": {k: _bucket_stats(by_stop[k]) for k in ("<8%", "8-12%", "12-18%", "18-25%", "25%+") if by_stop[k]},
            "duration": {k: _bucket_stats(by_dur[k]) for k in ("<=30d", "31-90d", "91-180d", "180d+") if by_dur[k]},
        },
        "_daily_sr": sr_daily,
        "_dates": dates,
        "_rets": rets,
    }


def _render_markdown(audits: list[dict[str, Any]], extra_sections: list[str] | None = None) -> str:
    lines = ["# Strategy Quantitative Research Report", ""]
    for a in audits:
        if "error" in a:
            lines.append(f"## {a['label']}\nError: {a['error']}\n")
            continue
        h = a["headline"]
        t = a["trades"]
        bb = a["block_bootstrap_20d"]
        lines.append(f"## {a['label']} ({a['window']})")
        lines.append(
            f"- **Equity:** ${h['equity']:,.2f} | **After-Exit-Tax:** ${h['after_exit_tax_equity']:,.2f} | "
            f"**CAGR:** {h['cagr_pct']:.2f}% | **Max DD:** {h['max_drawdown_pct']:.2f}% | "
            f"**Sharpe:** {h['sharpe_ann']:.3f} (skew {h['skew']:+.3f}, kurt {h['pearson_kurtosis']:.2f})"
        )
        lines.append(f"- **PSR vs SR=0:** {a['psr_vs_zero']['prob_pct']:.2f}% (z={a['psr_vs_zero']['z']:+.2f})")
        if a["psr_vs_benchmarks"]:
            bm_txt = " | ".join(
                f"{k}: {v['psr_beat_pct']:.1f}% (bm SR {v['bench_sharpe']:.3f})"
                for k, v in a["psr_vs_benchmarks"].items()
            )
            lines.append(f"- **PSR vs Benchmarks:** {bm_txt}")
        if a["dsr"]:
            dsr_txt = " | ".join(
                f"{k}: {v['dsr_pct']:.1f}% (SR* {v['sr_star_ann']:.2f})"
                for k, v in a["dsr"].items()
            )
            lines.append(f"- **Deflated Sharpe (DSR):** {dsr_txt}")
        t5 = t["tails"].get("top_5pct", {})
        lines.append(
            f"- **Tail Concentration:** Top 5% ({t5.get('k', 0)} trades) = {t5.get('pnl_share_pct', 0):.1f}% of stock P&L "
            f"(Ex-top-5%: ${t5.get('ex_top_pnl', 0):+,.0f} / {t5.get('ex_top_r', 0):+.1f}R) | "
            f"Median trade: {t['stock_median_r']:+.3f}R (${t['stock_median_usd']:+,.0f})"
        )
        rs = t["r_significance"]
        if rs:
            lines.append(
                f"- **Stock R-Mult Test:** t={rs['t_stat']:+.2f} (1-sided p={rs['p_one_sided']:.5f}) | "
                f"5k R-Sum Boot P5/P50/P95: {rs['boot_p5_r']:+.1f}R / {rs['boot_p50_r']:+.1f}R / {rs['boot_p95_r']:+.1f}R "
                f"(P<=0: {rs['boot_prob_le_0_pct']:.2f}%)"
            )
        lines.append(
            f"- **20d Block Bootstrap ({bb['runs']} runs):** Equity P5/P50/P95 = "
            f"${bb['eq_p5']:,.0f} / ${bb['eq_p50']:,.0f} / ${bb['eq_p95']:,.0f} | "
            f"Max DD P50/P95 = {bb['dd_p50_pct']:.1f}% / {bb['dd_p95_pct']:.1f}% | "
            f"P(Profit>0)={bb['prob_profit_pct']:.1f}%"
            + (f", P(Beat SPY)={bb['prob_beat_spy_pre_tax_pct']:.1f}%" if bb["prob_beat_spy_pre_tax_pct"] is not None else "")
        )
        lines.append(
            f"- **Consistency:** {a['positive_years']} positive years"
            + (f" | Beat SPY in {a['years_beating_spy']} years" if a["years_beating_spy"] else "")
        )
        lines.append("- **Cost Stress (turnover drag):** " + " | ".join(
            f"{k}: ${v['remaining_net_usd']:+,.0f}" for k, v in a["cost_stress"].items()
        ))
        lines.append("")
        lines.append("| Sub-period | Return | CAGR | Sharpe | Max DD |")
        lines.append("|---|---:|---:|---:|---:|")
        for sp, sv in a["subperiods"].items():
            lines.append(f"| {sp} | {sv['total_return_pct']:+.1f}% | {sv['cagr_pct']:+.1f}% | {sv['sharpe']:+.2f} | {sv['max_dd_pct']:.1f}% |")
        lines.append("")
    valid_audits = [a for a in audits if "error" not in a and "_rets" in a]
    if len(valid_audits) >= 2:
        lines.append("### Pairwise Daily Return Correlation")
        hdr = "| Strategy | " + " | ".join(a["label"].split(" (")[0] for a in valid_audits) + " |"
        sep = "|---|" + "|".join("---:" for _ in valid_audits) + "|"
        lines.extend([hdr, sep])
        for a in valid_audits:
            row = [f"{_corr(a['_rets'], b['_rets']):.3f}" for b in valid_audits]
            lines.append(f"| `{a['label'].split(' (')[0]}` | " + " | ".join(row) + " |")
        lines.append("")
    if extra_sections:
        lines.extend(extra_sections)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Full Market-Replay Attacks (imports portfolio_bot lazily)
# ---------------------------------------------------------------------------

def _replay_once(
    pb: Any,
    strategy: Any,
    cfg: Any,
    sessions: list[Any],
    pit_elig_snapshots: list[tuple[int, set[str]]],
    spy_bars: Any,
    spy_dates_d: Any,
    spy_close_arr: Any,
    finalized_data: dict[str, Any],
    finalized_etfs: dict[str, Any],
    finalized_ref_bars: dict[str, Any],
    precomputed_universe: dict[str, Any],
    breakouts_by_day: dict[int, list[tuple[str, int]]],
    breakout_tickers: list[str],
    sector_map: dict[str, str],
    fx: Any,
    slippage_bps: float | None = None,
    allowed_tickers: set[str] | None = None,
    excluded_sectors: set[str] | None = None,
    random_entry_seed: int | None = None,
    target_entry_prob: float = 0.0,
) -> dict[str, Any]:
    """Run one fast in-memory replay over already-precomputed OHLCV & signals."""
    old_slip = pb.SLIPPAGE_BPS
    if slippage_bps is not None:
        pb.SLIPPAGE_BPS = float(slippage_bps)
    try:
        resolved_tf = strategy.enforce_timeframe()
        state = pb.create_empty_portfolio_state(
            resolved_tf,
            mode="backtest",
            max_positions=strategy.max_positions(cfg),
            strategy_name=strategy.name,
            account_id=strategy.account_id,
        )
        qqq_bars_sim = finalized_ref_bars.get("QQQ")
        qqq_dates_d, qqq_close_arr = finalized_etfs.get("QQQ", (None, None))
        qld_bars_sim = finalized_ref_bars.get("QLD")
        qld_dates_d, qld_close_arr = finalized_etfs.get("QLD", (None, None))
        tqqq_bars_sim = finalized_ref_bars.get("TQQQ")
        tqqq_dates_d, tqqq_close_arr = finalized_etfs.get("TQQQ", (None, None))
        has_unindexed = False
        b_by_day = breakouts_by_day
        b_tickers = breakout_tickers
        use_precomp = precomputed_universe

        if allowed_tickers is not None or excluded_sectors:
            def _ok_tk(tk: str) -> bool:
                if allowed_tickers is not None and tk not in allowed_tickers:
                    return False
                if excluded_sectors and str(sector_map.get(tk, "") or "").strip() in excluded_sectors:
                    return False
                return True
            b_by_day = {
                d_i64: [(tk, bi) for tk, bi in items if _ok_tk(tk)]
                for d_i64, items in breakouts_by_day.items()
            }
            b_by_day = {k: v for k, v in b_by_day.items() if v}
            b_tickers = [tk for tk in breakout_tickers if _ok_tk(tk)]

        # Optional random-entry placebo wrapper (same SPY regime, sizing, exits & calendar)
        active_strat = strategy
        if random_entry_seed is not None:
            rng = random.Random(random_entry_seed)
            import numpy as np
            is_monthly_tm = hasattr(cfg, "mom_lookback")
            from strategies._common import spy_sma_regime_ok as _placebo_spy_ok

            class _RandomEntryPlacebo:
                def __getattr__(self, name: str) -> Any:
                    return getattr(strategy, name)

                def evaluate_precomputed_entry(self, precomp: dict[str, Any], bar_idx: int, c: Any, **kwargs: Any) -> dict[str, Any] | None:
                    if not is_monthly_tm and rng.random() > target_entry_prob:
                        return None
                    arr = precomp["arrays"]
                    close_px = float(arr["close"][bar_idx])
                    if not (math.isfinite(close_px) and close_px >= strategy.min_price(c)):
                        return None
                    dt_i64 = int(precomp["dates_d"][bar_idx])
                    if is_monthly_tm:
                        cat_pct = float(getattr(c, "catastrophe_stop_pct", 0.25))
                        stop_dist = close_px * cat_pct
                        init_stop = round(max(0.01, close_px - stop_dist), 2)
                        bench_close = kwargs.get("bench_close")
                        regime_ok = True
                        if bench_close is not None and len(bench_close) > 0 and str(getattr(c, "regime_mode", "spy_sma200")).lower() != "off":
                            sma_w = max(50, int(getattr(c, "sma_window", 200)))
                            b_dates = pb.series_to_day_i64(bench_close.index)
                            b_vals = bench_close.to_numpy(dtype=float)
                            regime_ok = _placebo_spy_ok(b_dates, b_vals, dt_i64, sma_windows=(sma_w,))
                        atr14 = close_px * 0.03
                    else:
                        atr_vals = precomp.get("atr_vals")
                        atr14 = float(atr_vals[bar_idx]) if (atr_vals is not None and bar_idx < len(atr_vals) and math.isfinite(float(atr_vals[bar_idx]))) else close_px * 0.03
                        if atr14 <= 0:
                            return None
                        # Match typical base stop distance (~2.5x ATR14, capped 4%-25%)
                        stop_dist = min(close_px * 0.25, max(close_px * 0.04, 2.5 * atr14))
                        init_stop = round(close_px - stop_dist, 2)
                        regime_ok = True
                    dt_s = pb.day_i64_to_str(dt_i64)
                    return {
                        "date": pb.pd.Timestamp(dt_s),
                        "ticker": precomp.get("ticker", ""),
                        "close": close_px,
                        "volume": float(arr["volume"][bar_idx]),
                        "initial_stop": init_stop,
                        "consol_low": init_stop,
                        "consol_high": close_px,
                        "signal_high": float(arr["high"][bar_idx]),
                        "dollar_volume": float(close_px * arr["volume"][bar_idx]),
                        "conviction": rng.random() * 100.0,
                        "potential": 0.0,
                        "headroom_r": 0.0,
                        "sector": kwargs.get("sector") or "Unknown",
                        "sector_rs_pct": kwargs.get("sector_rs_pct"),
                        "is_recovery_base": False,
                        "cleanliness_score": 0.5,
                        "pattern_type": "RANDOM_PLACEBO",
                        "atr14": atr14,
                        "stop_distance_pct": round(stop_dist / close_px * 100.0, 2),
                        "rank_score": rng.random(),
                        "turnaround_lead_score": rng.random(),
                        "accum_ratio": rng.random(),
                        "regime_ok": bool(regime_ok),
                    }

                def rank_candidates(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
                    return sorted(candidates, key=lambda c: float(c.get("rank_score", 0.0)), reverse=True)

            active_strat = _RandomEntryPlacebo()
            has_unindexed = False
            if not is_monthly_tm:
                # Index every symbol on every session day lazily via random sampling
                b_by_day = {}
                all_pool = sorted(use_precomp.keys())
                if allowed_tickers is not None:
                    all_pool = [tk for tk in all_pool if tk in allowed_tickers]
                if excluded_sectors:
                    all_pool = [tk for tk in all_pool if str(sector_map.get(tk, "") or "").strip() not in excluded_sectors]
                b_tickers = all_pool
                sample_k = min(len(all_pool), 12)
                for s_ts in sessions[:-1]:
                    sd_i64 = pb.to_day_i64(pb.to_naive_market_ts(s_ts))
                    if not all_pool:
                        continue
                    chosen = rng.sample(all_pool, k=sample_k)
                    items = []
                    for tk in chosen:
                        dd = use_precomp[tk]["dates_d"]
                        bi = int(np.searchsorted(dd, sd_i64, side="right")) - 1
                        if bi >= 254 and int(dd[bi]) == sd_i64:
                            items.append((tk, bi))
                    if items:
                        b_by_day[sd_i64] = items

        snap_idx = 0
        num_snaps = len(pit_elig_snapshots)
        total_sessions = len(sessions)
        for idx, sess in enumerate(sessions):
            sess_ts = pb.to_naive_market_ts(sess)
            sess_d = pb.to_day_i64(sess_ts)
            while snap_idx + 1 < num_snaps and pit_elig_snapshots[snap_idx + 1][0] <= sess_d:
                snap_idx += 1
            eligible_today = pit_elig_snapshots[snap_idx][1]
            if allowed_tickers is not None:
                eligible_today = eligible_today & allowed_tickers

            spy_end = int(pb.np.searchsorted(spy_dates_d, sess_d, side="right"))
            spy_ser = pb.pd.Series(spy_close_arr[:spy_end], index=pb.pd.DatetimeIndex(spy_bars["Date"].iloc[:spy_end]))
            sec_rs = pb._compute_sector_rs_map(
                sess_ts, cfg, spy_ser, pre_finalized_etfs=finalized_etfs, as_of_day_i64=sess_d, strategy=active_strat
            )
            state = pb.step_portfolio_session(
                state=state,
                session_date=sess_ts,
                raw_market_data=finalized_data,
                sector_map=sector_map,
                spy_bars=spy_bars,
                sector_rs_map=sec_rs,
                fx_provider=fx,
                cfg=cfg,
                is_backtest=True,
                eligible_scan_tickers=eligible_today,
                bars_pre_finalized=True,
                allow_new_entries=(idx < total_sessions - 1) and total_sessions > 1,
                log_verbose=False,
                precomputed_universe=use_precomp,
                breakouts_by_day=b_by_day,
                breakout_tickers=b_tickers,
                spy_dates_d=spy_dates_d,
                spy_close_arr=spy_close_arr,
                strategy=active_strat,
                has_unindexed_breakouts=has_unindexed,
                reference_data_ready=bool(finalized_ref_bars),
                qqq_bars=qqq_bars_sim,
                qqq_dates_d=qqq_dates_d,
                qqq_close_arr=qqq_close_arr,
                qld_bars=qld_bars_sim,
                qld_dates_d=qld_dates_d,
                qld_close_arr=qld_close_arr,
                tqqq_bars=tqqq_bars_sim,
                tqqq_dates_d=tqqq_dates_d,
                tqqq_close_arr=tqqq_close_arr,
            )
        return state
    finally:
        pb.SLIPPAGE_BPS = old_slip


def run_full_replay_research(
    strategy_name: str,
    sim_start: str,
    sim_end: str,
    out_dir: str,
    luck_runs: int = 20,
    run_grid: bool = True,
    run_costs: bool = True,
    run_universes: bool = True,
    max_tickers: int | None = None,
) -> int:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import numpy as np
    import pandas as pd
    import portfolio_bot as pb
    from strategies import get_strategy
    from time_utils import series_to_day_i64, to_day_i64, to_naive_market_series, to_naive_market_ts

    os.makedirs(out_dir, exist_ok=True)
    strategy = get_strategy(strategy_name)
    resolved_tf = strategy.enforce_timeframe()
    base_cfg = strategy.prepare_config(resolved_tf, max_tickers=max_tickers)
    start_ts = to_naive_market_ts(sim_start)
    end_ts = to_naive_market_ts(sim_end)
    t0 = time.monotonic()

    print(f"[research] Loading universe & OHLCV once for {strategy.name} ({sim_start} -> {sim_end})...", flush=True)
    custom_u = strategy.custom_universe(base_cfg)
    is_custom_scope = custom_u is not None
    if is_custom_scope:
        universe, sector_map = custom_u
        pit_snapshots = [(start_ts, set(universe))]
        sp500_u, sp500_pit_snaps = list(universe), list(pit_snapshots)
        universe_set = set(universe)
        sp500_set = set(universe)
    else:
        universe, pit_snapshots, sector_map = pb.get_historical_window_snapshots_with_sectors(start_ts, end_ts)
        if base_cfg.max_tickers:
            universe = universe[: base_cfg.max_tickers]
        universe_set = set(universe)
        sp500_u, sp500_pit_snaps, _ = pb.get_historical_sp500_window_snapshots(start_ts, end_ts)
        sp500_set = set(sp500_u) & universe_set
    strategy.prepare_universe_metadata(universe, end_ts, cfg=base_cfg, sector_map=sector_map)

    ref_etf_tickers = sorted(set(pb.SECTOR_TO_ETF.values()) | set(strategy.extra_reference_tickers(base_cfg)) | set(pb._BENCHMARK_TICKERS))
    sim_span_days = max(3000, int((end_ts - start_ts).days) + 450)
    spy_raw = pb.fetch_single_symbol_daily("SPY", end_ts, lookback_days=sim_span_days, auto_adjust=base_cfg.use_adjusted_data)
    etf_raw = pb.fetch_daily_raw_batch(ref_etf_tickers, end_ts, base_cfg, extra_calendar_days=400, label="sector/reference ETFs", use_cache=True)
    raw_data = {tk: etf_raw[tk] for tk in universe if tk in etf_raw and etf_raw[tk] is not None}
    missing = [tk for tk in universe if tk not in raw_data]
    if missing:
        raw_data.update(pb.fetch_daily_raw_batch(missing, end_ts, base_cfg, extra_calendar_days=400, label="tradable universe", use_cache=True))

    finalized_etfs: dict[str, tuple[Any, Any]] = {}
    finalized_ref_bars: dict[str, Any] = {}
    for etf, df_e in etf_raw.items():
        if df_e is None or df_e.empty:
            continue
        fe = pb.finalize_bars(df_e, base_cfg, is_backtest=True)
        fe["Date"] = to_naive_market_series(fe["Date"])
        fe = fe.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
        finalized_etfs[etf] = (series_to_day_i64(fe["Date"]), fe["Close"].to_numpy(dtype=float))
        finalized_ref_bars[etf] = fe

    precomputed_universe: dict[str, Any] = {}
    finalized_data: dict[str, Any] = {}
    breakouts_by_day: dict[int, list[tuple[str, int]]] = {}
    breakout_tickers: list[str] = []
    for tk, df_raw in raw_data.items():
        if df_raw is None or df_raw.empty:
            continue
        fb = pb.finalize_bars(df_raw, base_cfg, is_backtest=True)
        if fb is None or fb.empty:
            continue
        fb.attrs["ticker"] = tk
        finalized_data[tk] = fb
        pre = strategy.precompute_history(fb, end_ts, base_cfg)
        if pre is not None:
            pre["ticker"] = tk
            precomputed_universe[tk] = pre
            bmap = pre.get("breakouts") or {}
            if bmap:
                breakout_tickers.append(tk)
                dd = pre["dates_d"]
                for bi in bmap:
                    d_i64 = int(dd[bi])
                    breakouts_by_day.setdefault(d_i64, []).append((tk, int(bi)))
    breakout_tickers.sort()
    raw_data.clear()

    start_d_i64, end_d_i64 = to_day_i64(start_ts), to_day_i64(end_ts)
    prefetch_tickers = sorted({tk for d, items in breakouts_by_day.items() if start_d_i64 <= d <= end_d_i64 for tk, _ in items})
    if prefetch_tickers:
        strategy.prefetch_backtest_data(prefetch_tickers, start_ts, end_ts, base_cfg)

    fx = pb.FxRateProvider(preload_history=False)
    fx.load_rates(start_date=(start_ts - pd.Timedelta(days=30)).strftime("%Y-%m-%d"), end_date=end_ts.strftime("%Y-%m-%d"))

    spy_bars = pb.finalize_bars(spy_raw, base_cfg, is_backtest=True)
    spy_bars["Date"] = to_naive_market_series(spy_bars["Date"])
    spy_bars = spy_bars.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    spy_dates_d = series_to_day_i64(spy_bars["Date"])
    spy_close_arr = spy_bars["Close"].to_numpy(dtype=float)
    sessions = spy_bars[(spy_bars["Date"] >= start_ts) & (spy_bars["Date"] <= end_ts)]["Date"].tolist()
    pit_elig_snapshots = [(to_day_i64(snap_dt), members & universe_set) for snap_dt, members in pit_snapshots]
    sp500_pit_elig = [(to_day_i64(snap_dt), members & universe_set) for snap_dt, members in sp500_pit_snaps]
    is_sp500_scope = getattr(strategy, "universe_scope", "all") == "sp500"
    default_pit_snaps = sp500_pit_elig if is_sp500_scope else pit_elig_snapshots
    default_allowed = sp500_set if is_sp500_scope else None

    def _run(label: str, cfg: Any = base_cfg, **kw: Any) -> dict[str, Any]:
        use_snaps = kw.pop("pit_snaps_override", default_pit_snaps)
        if "allowed_tickers" not in kw:
            kw["allowed_tickers"] = default_allowed
        st = _replay_once(
            pb, strategy, cfg, sessions, use_snaps, spy_bars, spy_dates_d, spy_close_arr,
            finalized_data, finalized_etfs, finalized_ref_bars, precomputed_universe,
            breakouts_by_day, breakout_tickers, sector_map, fx, **kw,
        )
        sm = st["summary"]
        print(
            f"  [{label}] eq=${sm['total_equity']:,.2f} | after_tax=${sm.get('equity_after_exit_tax', 0):,.2f} "
            f"| CAGR={sm.get('cagr_pct', 0):.2f}% | SR={sm.get('sharpe_ratio', 0):.3f} | DD={sm.get('max_drawdown_pct', 0):.1f}%",
            flush=True,
        )
        return st

    print(f"[research] Baseline replay ({'custom' if is_custom_scope else ('sp500' if is_sp500_scope else 'all')}, {time.monotonic() - t0:.1f}s setup)...", flush=True)
    base_state = _run("BASELINE")
    base_sr = float(base_state["summary"].get("sharpe_ratio", 0.0))
    base_eq = float(base_state["summary"]["total_equity"])
    spy_at = float(base_state["summary"].get("spy_after_tax_equity", 0.0))
    qqq_at = float(base_state["summary"].get("qqq_after_tax_equity", 0.0))
    qld_at = float(base_state["summary"].get("qld_after_tax_equity", 0.0))
    tqqq_at = float(base_state["summary"].get("tqqq_after_tax_equity", 0.0))

    sections: list[str] = []
    report_data: dict[str, Any] = {"strategy": strategy.name, "window": f"{sim_start} -> {sim_end}"}

    # Attack 1: Random-Entry Luck Control (applicable to stock-selection strategies)
    if luck_runs > 0 and not is_custom_scope:
        print(f"[research] Attack 1: Random-entry placebo ({luck_runs} runs)...", flush=True)
        n_stock_entries = max(10, sum(1 for t in base_state.get("closed_trades", []) if not t.get("is_cash_sweep")))
        target_p = min(1.0, max(0.05, n_stock_entries / max(1.0, len(sessions) * 1.5)))
        luck_eqs, luck_srs = [], []
        for s_i in range(luck_runs):
            st_r = _run(f"LUCK_{s_i + 1}", random_entry_seed=1000 + s_i, target_entry_prob=target_p)
            luck_eqs.append(float(st_r["summary"]["total_equity"]))
            luck_srs.append(float(st_r["summary"].get("sharpe_ratio", 0.0)))
        luck_eqs.sort()
        luck_srs.sort()
        beat_pct = sum(1 for e in luck_eqs if base_eq > e) / len(luck_eqs) * 100.0
        report_data["attack_1_luck"] = {
            "runs": luck_runs,
            "baseline_equity": base_eq,
            "placebo_p50_equity": round(statistics.median(luck_eqs), 2),
            "placebo_max_equity": round(luck_eqs[-1], 2),
            "placebo_p50_sharpe": round(statistics.median(luck_srs), 3),
            "pct_placebo_beaten": round(beat_pct, 1),
        }
        sections.extend([
            "### Attack 1 — Random-Entry Luck Control",
            f"- Real strategy: **${base_eq:,.0f}** (Sharpe {base_sr:.2f}) vs. {luck_runs} random-entry runs: "
            f"median **${statistics.median(luck_eqs):,.0f}** (SR {statistics.median(luck_srs):.2f}), "
            f"best **${luck_eqs[-1]:,.0f}** — beats **{beat_pct:.1f}%** of random runs.",
            "",
        ])

    # Attack 2: Parameter Plateau Grid
    grid_sr_daily: list[float] = []
    if run_grid:
        print("[research] Attack 2: Parameter plateau grid...", flush=True)
        grid_rows = []
        combos = []
        if hasattr(base_cfg, "slow_sma") and hasattr(base_cfg, "vol_cap"):
            if int(getattr(base_cfg, "rel_vol_window", 0) or 0) > 0:
                # 5x5 = 25-point plateau grid across slow MA & scale-free relative vol ratio cap
                for sw in (150, 175, 200, 225, 250):
                    for vc in (0.85, 0.925, 1.0, 1.075, 1.15):
                        combos.append({"slow_sma": sw, "vol_cap": vc})
                # Fast-MA & hysteresis ablations
                combos.extend([
                    {"fast_sma": 40},
                    {"fast_sma": 60},
                    {"vol_hyst": 0.20},
                    {"vol_hyst": 0.40},
                    {"require_neg_ret_for_vol_exit": False},
                ])
            else:
                # 5x5 = 25-point plateau grid across Golden Cross slow SMA & realized vol cap
                for sw in (150, 175, 200, 225, 250):
                    for vc in (0.20, 0.24, 0.28, 0.32, 0.36):
                        combos.append({"slow_sma": sw, "vol_cap": vc})
                # Fast-SMA & hysteresis ablations
                combos.extend([
                    {"fast_sma": 40},
                    {"fast_sma": 60},
                    {"vol_hyst": 0.02},
                    {"vol_hyst": 0.06},
                ])
        elif hasattr(base_cfg, "mom_lookback"):
            # 3x3x3 = 27-point plateau grid across the core momentum parameters
            for mom_lb in (189, 252, 315):
                for skip_b in (0, 21, 42):
                    for hold_mult in (3.0, 5.0, 7.0):
                        combos.append({"mom_lookback": mom_lb, "skip_bars": skip_b, "rank_hold_mult": hold_mult})
            # Single-axis ablations & concentration sensitivity
            combos.extend([
                {"rank_mode": "vol_adj"},
                {"rank_mode": "raw"},
                {"regime_mode": "off"},
                {"risk_off_action": "exit"},
                {"max_vol_ann": 0.0},
                {"vol_window": 252},
                {"max_open_positions": 8, "target_weight_pct": 0.125, "max_pos_weight": 0.15},
                {"max_open_positions": 12, "target_weight_pct": round(1.0 / 12.0, 4), "max_pos_weight": 0.10},
                {"max_open_positions": 15, "target_weight_pct": round(1.0 / 15.0, 4), "max_pos_weight": 0.08},
            ])
        else:
            for tr_mult in (3.0, 4.0, 5.0):
                for be_r in (2.0, 2.5, 3.5):
                    for r_pct, cap in ((0.015, 0.15), (0.02, 0.10), (0.0125, 0.125)):
                        combos.append({"trail_atr_mult": tr_mult, "be_lock_r": be_r, "risk_per_trade": r_pct, "max_pos_weight": cap})
            if hasattr(base_cfg, "fundamental_mode"):
                for fm in ("boost", "strict"):
                    combos.append({"fundamental_mode": fm, "max_share_dilution_yoy": 0.20 if fm == "boost" else 0.15})
            combos.append({"rank_mode": "sharpe"})
        for i, overrides in enumerate(combos):
            label = f"GRID_{i + 1} " + ",".join(f"{k}={v}" for k, v in overrides.items())
            c_i = replace(base_cfg, **overrides)
            st_g = _run(label, cfg=c_i)
            sm_g = st_g["summary"]
            ec_g = _decode_equity_curve(st_g.get("equity_curve", []))
            _, rs_g = _daily_rets(ec_g, "equity")
            mg, sdg, _, _ = _moments(rs_g)
            grid_sr_daily.append(mg / sdg)
            grid_rows.append({
                "params": overrides,
                "equity": float(sm_g["total_equity"]),
                "after_exit_tax": float(sm_g.get("equity_after_exit_tax", 0.0)),
                "sharpe": float(sm_g.get("sharpe_ratio", 0.0)),
                "max_dd_pct": float(sm_g.get("max_drawdown_pct", 0.0)),
            })
        n_prof = sum(1 for r in grid_rows if r["equity"] > 100_000.0)
        n_beat_spy = sum(1 for r in grid_rows if r["after_exit_tax"] > spy_at)
        n_beat_qqq = sum(1 for r in grid_rows if qqq_at > 0.0 and r["after_exit_tax"] > qqq_at)
        n_beat_qld = sum(1 for r in grid_rows if qld_at > 0.0 and r["after_exit_tax"] > qld_at)
        n_beat_tqqq = sum(1 for r in grid_rows if tqqq_at > 0.0 and r["after_exit_tax"] > tqqq_at)
        grid_eqs = sorted(r["equity"] for r in grid_rows)
        report_data["attack_2_grid"] = {
            "combos": len(grid_rows),
            "pct_profitable": round(n_prof / len(grid_rows) * 100.0, 1),
            "pct_beat_spy_after_tax": round(n_beat_spy / len(grid_rows) * 100.0, 1),
            "pct_beat_qqq_after_tax": round(n_beat_qqq / len(grid_rows) * 100.0, 1) if qqq_at > 0.0 else None,
            "pct_beat_qld_after_tax": round(n_beat_qld / len(grid_rows) * 100.0, 1) if qld_at > 0.0 else None,
            "pct_beat_tqqq_after_tax": round(n_beat_tqqq / len(grid_rows) * 100.0, 1) if tqqq_at > 0.0 else None,
            "spy_after_tax_equity": round(spy_at, 2),
            "qqq_after_tax_equity": round(qqq_at, 2) if qqq_at > 0.0 else None,
            "qld_after_tax_equity": round(qld_at, 2) if qld_at > 0.0 else None,
            "tqqq_after_tax_equity": round(tqqq_at, 2) if tqqq_at > 0.0 else None,
            "worst_equity": round(grid_eqs[0], 2),
            "median_equity": round(statistics.median(grid_eqs), 2),
            "best_equity": round(grid_eqs[-1], 2),
            "rows": grid_rows,
        }
        qqq_note = (
            f"**{n_beat_qqq}/{len(grid_rows)}** beat after-tax QQQ (${qqq_at:,.0f}) | "
            if qqq_at > 0.0
            else ""
        )
        qld_note = (
            f"**{n_beat_qld}/{len(grid_rows)}** beat after-tax QLD (${qld_at:,.0f}) | "
            if qld_at > 0.0
            else ""
        )
        tqqq_note = (
            f"**{n_beat_tqqq}/{len(grid_rows)}** beat after-tax TQQQ (${tqqq_at:,.0f}) | "
            if tqqq_at > 0.0
            else ""
        )
        sections.extend([
            "### Attack 2 — Parameter Plateau Grid",
            f"- **{n_prof}/{len(grid_rows)}** profitable ({n_prof / len(grid_rows) * 100:.1f}%) | "
            f"**{n_beat_spy}/{len(grid_rows)}** beat after-tax SPY (${spy_at:,.0f}) | "
            f"{qqq_note}{qld_note}{tqqq_note}"
            f"Worst **${grid_eqs[0]:,.0f}** / Median **${statistics.median(grid_eqs):,.0f}** / Best **${grid_eqs[-1]:,.0f}**.",
            "",
        ])

    # Attack 3: Execution Cost Stress Replay
    if run_costs:
        print("[research] Attack 3: Live slippage stress replay...", flush=True)
        cost_rows = []
        base_slip = float(pb.SLIPPAGE_BPS)
        for mult in (1, 2, 4, 8):
            bps = base_slip * mult
            st_c = _run(f"COST_{mult}x_{bps:.0f}bps", slippage_bps=bps)
            sm_c = st_c["summary"]
            cost_rows.append({
                "mult": f"{mult}x",
                "slippage_bps": bps,
                "equity": float(sm_c["total_equity"]),
                "after_exit_tax": float(sm_c.get("equity_after_exit_tax", 0.0)),
                "sharpe": float(sm_c.get("sharpe_ratio", 0.0)),
            })
        report_data["attack_3_costs"] = cost_rows
        sections.append("### Attack 3 — Live Slippage Stress Replay")
        sections.append("| Mult | Slippage/fill | Equity | After-Exit-Tax | Sharpe |")
        sections.append("|---|---:|---:|---:|---:|")
        for r in cost_rows:
            sections.append(f"| {r['mult']} | {r['slippage_bps']:.0f} bps | ${r['equity']:,.0f} | ${r['after_exit_tax']:,.0f} | {r['sharpe']:.2f} |")
        sections.append("")

    # Attack 4: Alternative Market / Universe Cross-Testing (stock-selection strategies)
    if run_universes and not is_custom_scope:
        print("[research] Attack 4: Universe cross-testing...", flush=True)
        univ_tests = [
            ("sp500_only", sp500_set, None, sp500_pit_elig),
            ("sp500_ex_tech", sp500_set, {"Technology", "Information Technology"}, sp500_pit_elig),
            ("all_us_stocks", None, None, pit_elig_snapshots),
            ("ex_sp500_mid_small", universe_set - sp500_set, None, pit_elig_snapshots),
        ]
        u_rows = []
        for u_name, allowed, ex_sec, u_snaps in univ_tests:
            st_u = _run(
                f"UNIV_{u_name}",
                allowed_tickers=allowed,
                excluded_sectors=ex_sec,
                pit_snaps_override=u_snaps,
            )
            sm_u = st_u["summary"]
            u_rows.append({
                "universe": u_name,
                "equity": float(sm_u["total_equity"]),
                "after_exit_tax": float(sm_u.get("equity_after_exit_tax", 0.0)),
                "cagr_pct": float(sm_u.get("cagr_pct", 0.0)),
                "sharpe": float(sm_u.get("sharpe_ratio", 0.0)),
                "max_dd_pct": float(sm_u.get("max_drawdown_pct", 0.0)),
            })
        report_data["attack_4_universes"] = u_rows
        sections.append("### Attack 4 — Alternative Market Cross-Test")
        if qqq_at > 0.0:
            extra_bm = "".join([
                f" | QLD **${qld_at:,.0f}**" if qld_at > 0.0 else "",
                f" | TQQQ **${tqqq_at:,.0f}**" if tqqq_at > 0.0 else "",
            ])
            sections.append(f"- Benchmarks (after-exit-tax): SPY **${spy_at:,.0f}** | QQQ **${qqq_at:,.0f}**{extra_bm}.")
        sections.append("| Universe | Equity | After-Exit-Tax | CAGR | Sharpe | Max DD |")
        sections.append("|---|---:|---:|---:|---:|---:|")
        for r in u_rows:
            sections.append(f"| {r['universe']} | ${r['equity']:,.0f} | ${r['after_exit_tax']:,.0f} | {r['cagr_pct']:.2f}% | {r['sharpe']:.2f} | {r['max_dd_pct']:.1f}% |")
        sections.append("")

    base_audit = audit_portfolio_state(base_state, f"{strategy.name} (baseline)", trial_sr_daily=grid_sr_daily or None)
    clean_audit = {k: v for k, v in base_audit.items() if not k.startswith("_")}
    report_data["baseline_audit"] = clean_audit

    md = _render_markdown([base_audit], extra_sections=sections)
    stem = os.path.join(out_dir, f"research_{strategy.name}_{sim_start}_to_{sim_end}")
    with open(stem + ".json", "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    with open(stem + ".md", "w", encoding="utf-8") as f:
        f.write(md)
    print(f"[research] Saved {stem}.json and {stem}.md in {time.monotonic() - t0:.1f}s", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Quantitative robustness research suite for Breakout Ledger strategies.")
    parser.add_argument("--audit-json", nargs="+", help="Run instant pure-stdlib research audit on one or more backtest JSONs.")
    parser.add_argument("--trial-json", nargs="*", default=[], help="Optional extra backtest JSONs to estimate DSR trial Sharpe variance.")
    parser.add_argument("--out", default="", help="Optional path to save Markdown report (offline audit mode).")
    parser.add_argument("--json-out", default="", help="Optional path to save JSON report (offline audit mode).")
    parser.add_argument("--full-replay", action="store_true", help="Run full OHLCV replay attacks (luck, grid, costs, universes).")
    parser.add_argument("--strategy", default="tqqq_qqq_no_ma_stay_relvol", help="Strategy name for --full-replay.")
    parser.add_argument("--sim-start", default="2014-01-01")
    parser.add_argument("--sim-end", default="2026-12-12")
    parser.add_argument("--luck-runs", type=int, default=20)
    parser.add_argument("--skip-grid", action="store_true")
    parser.add_argument("--skip-costs", action="store_true")
    parser.add_argument("--skip-universes", action="store_true")
    parser.add_argument("--max-tickers", type=int, default=None)
    parser.add_argument("--out-dir", default="accounts/research")
    args = parser.parse_args()

    if args.full_replay:
        return run_full_replay_research(
            strategy_name=args.strategy,
            sim_start=args.sim_start,
            sim_end=args.sim_end,
            out_dir=args.out_dir,
            luck_runs=args.luck_runs,
            run_grid=not args.skip_grid,
            run_costs=not args.skip_costs,
            run_universes=not args.skip_universes,
            max_tickers=args.max_tickers,
        )

    if not args.audit_json:
        parser.error("Provide --audit-json <files...> or --full-replay.")

    all_trial_srs: list[float] = []
    for p in list(args.audit_json) + list(args.trial_json):
        try:
            st = json.load(open(p, encoding="utf-8"))
            ec = _decode_equity_curve(st.get("equity_curve", []))
            _, rs = _daily_rets(ec, "equity")
            if len(rs) >= 10:
                m, sd, _, _ = _moments(rs)
                all_trial_srs.append(m / sd)
        except Exception as exc:
            print(f"[warn] Skipping malformed trial file {p}: {exc}", file=sys.stderr)

    audits = []
    for p in args.audit_json:
        st = json.load(open(p, encoding="utf-8"))
        strat_lbl = str((st.get("metadata") or {}).get("strategy") or os.path.basename(p))
        audits.append(audit_portfolio_state(st, f"{strat_lbl} ({os.path.basename(p)})", trial_sr_daily=all_trial_srs))

    md = _render_markdown(audits)
    print(md)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(md)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        clean = [{k: v for k, v in a.items() if not k.startswith("_")} for a in audits]
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(clean, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
