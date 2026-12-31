"""
Telegram Reporting & Equity Curve Chart Renderer
================================================
Sends formatted Daily, Weekly, and Failure-Alert reports to Telegram, plus a
high-resolution matplotlib PNG of the portfolio equity curve & drawdown.
"""

from __future__ import annotations

import io
import threading
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib.dates as mdates
import pandas as pd
import requests

from time_utils import _log

_TELEGRAM_SEND_LOCK = threading.Lock()
_CHART_RENDER_LOCK = threading.Lock()


def _post_with_retry(url: str, *, retries: int = 3, **kwargs: Any) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(url, **kwargs)
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < retries:
                time.sleep(1.5 * attempt)
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt >= retries:
                raise
            time.sleep(1.5 * attempt)
    assert last_exc is not None
    raise last_exc


def _sparkline(values: list[float], width: int = 16) -> str:
    if not values:
        return "—"
    ticks = "▁▂▃▄▅▆▇█"
    if len(values) > width:
        step = len(values) / width
        sampled = [values[int(i * step)] for i in range(width)]
    else:
        sampled = list(values)
    lo, hi = min(sampled), max(sampled)
    if hi <= lo:
        return ticks[3] * len(sampled)
    return "".join(ticks[min(len(ticks) - 1, int((v - lo) / (hi - lo) * (len(ticks) - 1)))] for v in sampled)


def format_report_text(state: dict[str, Any], report_kind: str = "daily") -> str:
    """
    Build Telegram report text containing every required portfolio metric:
    win rate, total profit, open positions, portfolio balance, paid tax,
    drawdown metrics, risk-reward metrics, average trade duration, Sharpe ratio,
    and equity curve sparkline.
    """
    meta = state["metadata"]
    summary = state["summary"]
    open_pos = state.get("open_positions", [])
    closed = state.get("closed_trades", [])
    curve = state.get("equity_curve", [])
    last_run = state.get("last_run_report", {})

    tf_label = "Weekly (1W)" if meta["timeframe"] == "weekly" else "Daily (1D)"
    acct_id = meta.get("account_id") or meta.get("strategy")
    acct_label = f"{acct_id} ({tf_label})" if acct_id else tf_label
    kind_label = "Weekly Summary" if report_kind == "weekly" else "Daily Report"
    mode_tag = f"[{meta.get('mode', 'live').upper()}]"

    equity_vals = [float(p["equity"]) for p in curve]
    spark = _sparkline(equity_vals)

    stock_open = [p for p in open_pos if not p.get("is_cash_sweep")]
    sweep_open = [p for p in open_pos if p.get("is_cash_sweep")]
    stock_closed = [
        t for t in closed
        if not t.get("is_cash_sweep") and t.get("exit_reason") != "CASH_SWEEP_FUND_ENTRY"
    ]

    closed_cnt = int(summary.get("closed_trades_count", len(stock_closed)))
    open_cnt = int(summary.get("open_positions_count", len(stock_open)))
    if open_cnt > 0:
        trades_breakdown = f"of {summary['total_trades']} trades: {closed_cnt} closed, {open_cnt} open"
    else:
        trades_breakdown = f"of {closed_cnt} closed"

    has_no_stop = any(float(p.get("initial_stop", 0.0) or 0.0) <= 0 for p in stock_open) or any(
        float(t.get("initial_stop", 0.0) or 0.0) <= 0 for t in stock_closed
    )
    r_mult_note = " (no-stop; 10% notional basis)" if has_no_stop else ""

    avg_closed_days = (
        sum(float(t.get("duration_days", 0.0)) for t in stock_closed) / len(stock_closed)
        if stock_closed
        else 0.0
    )
    ref_dt_str = meta.get("last_processed_date")
    if stock_open and ref_dt_str:
        ref_ts = pd.Timestamp(str(ref_dt_str))
        open_durations = [
            float(max(0, (ref_ts - pd.Timestamp(str(p["entry_date"]))).days))
            for p in stock_open
            if p.get("entry_date")
        ]
        avg_open_days = sum(open_durations) / len(open_durations) if open_durations else 0.0
    else:
        avg_open_days = 0.0
    dur_split = (
        f" [closed {avg_closed_days:.0f}d | open {avg_open_days:.0f}d]"
        if (stock_closed or stock_open)
        else ""
    )

    lines = [
        f"Breakout Bot — {acct_label} | {kind_label} {mode_tag}",
        f"Session Date: {meta.get('last_processed_date') or 'N/A'} | TZ: Asia/Jerusalem",
        "",
        "Portfolio Balance & Profit:",
        f"• Equity: ${summary['total_equity']:,.2f} (Cash ${summary['cash']:,.2f} | Invested ${summary['invested_value']:,.2f})",
        f"• Total Net Profit: ${summary['total_profit_usd']:+,.2f} ({summary['total_return_pct']:+.2f}%)",
        f"• Equity Curve ({len(curve)} pts): {spark}",
        "",
        "Performance & Risk-Reward:",
        f"• Win Rate: {summary['win_rate_pct']:.1f}% ({summary['wins']}W / {summary['losses']}L {trades_breakdown})",
        f"• Profit Factor: {summary['profit_factor']:.2f} | Avg R:R: {summary['payoff_ratio']:.2f}x | Avg R-Mult: {summary['avg_r_multiple']:+.2f}R{r_mult_note}",
        f"• Avg Win: ${summary['avg_win_usd']:+,.2f} | Avg Loss: ${summary['avg_loss_usd']:+,.2f}",
        f"• Avg Trade Duration: {summary['avg_duration_days']:.1f} days ({summary['avg_duration_bars']:.1f} bars){dur_split}",
        f"• Sharpe Ratio (ann.): {summary['sharpe_ratio']:.2f}",
    ]
    if summary.get("cagr_pct") is not None or summary.get("calmar_ratio") is not None:
        cagr_val = float(summary.get("cagr_pct") or 0.0)
        calmar_val = float(summary.get("calmar_ratio") or 0.0)
        lines.append(f"• CAGR: {cagr_val:.2f}% | Calmar: {calmar_val:.2f}")

    lines.extend([
        "",
        "Drawdown & Israeli Tax (25% Real / Sec. 92):",
        f"• Drawdown: Current {summary['current_drawdown_pct']:.2f}% (${summary['current_drawdown_usd']:,.2f}) | Max {summary['max_drawdown_pct']:.2f}% (${summary['max_drawdown_usd']:,.2f})",
        f"• Paid Tax: ${summary['paid_tax_usd']:,.2f} (₪{summary['paid_tax_ils']:,.2f})",
        f"• Active Loss Carryforward: ₪{summary['active_loss_carryforward_ils']:,.2f}",
    ])
    if summary.get("after_exit_tax_equity") is not None:
        lines.append(
            f"• After-Exit-Tax Equity: ${float(summary['after_exit_tax_equity']):,.2f} "
            f"({float(summary.get('after_exit_tax_return_pct') or 0.0):+.2f}%) | "
            f"Est. Open Exit Tax: ${float(summary.get('estimated_exit_tax_usd') or 0.0):,.2f}"
        )
    if summary.get("spy_after_tax_equity") is not None:
        lines.append(
            f"• SPY Benchmark ($100k): After-Tax ${float(summary['spy_after_tax_equity']):,.2f} "
            f"({float(summary.get('spy_after_tax_return_pct') or 0.0):+.2f}%) | "
            f"Pre-Tax ${float(summary.get('spy_pre_tax_equity') or 0.0):,.2f}"
        )
    if summary.get("qqq_after_tax_equity") is not None:
        lines.append(
            f"• QQQ Benchmark ($100k): After-Tax ${float(summary['qqq_after_tax_equity']):,.2f} "
            f"({float(summary.get('qqq_after_tax_return_pct') or 0.0):+.2f}%) | "
            f"Pre-Tax ${float(summary.get('qqq_pre_tax_equity') or 0.0):,.2f}"
        )
    if summary.get("qld_after_tax_equity") is not None:
        lines.append(
            f"• QLD Benchmark ($100k): After-Tax ${float(summary['qld_after_tax_equity']):,.2f} "
            f"({float(summary.get('qld_after_tax_return_pct') or 0.0):+.2f}%) | "
            f"Pre-Tax ${float(summary.get('qld_pre_tax_equity') or 0.0):,.2f}"
        )
    if summary.get("tqqq_after_tax_equity") is not None:
        lines.append(
            f"• TQQQ Benchmark ($100k): After-Tax ${float(summary['tqqq_after_tax_equity']):,.2f} "
            f"({float(summary.get('tqqq_after_tax_return_pct') or 0.0):+.2f}%) | "
            f"Pre-Tax ${float(summary.get('tqqq_pre_tax_equity') or 0.0):,.2f}"
        )

    entries = last_run.get("new_entries", [])
    exits = last_run.get("new_exits", [])
    ratchets = last_run.get("stop_ratchets", [])

    unarmed_label = "Fundamental Hold"
    if entries or exits or ratchets:
        lines.extend(["", "Session Activity:"])
        for e in entries:
            action = str(e.get("action") or "BUY").upper()
            stop_val = float(e.get("initial_stop", 0.0) or 0.0)
            stop_label = f"Stop ${stop_val:.2f}" if stop_val > 0 else unarmed_label
            if action == "SWEEP":
                lines.append(
                    f"• SWEEP {e['ticker']} +{e['shares']}sh @ ${e['entry_price']:.2f} "
                    f"(Idle Cash Sweep | Comm ${e['commission']:.2f})"
                )
            elif action == "ADD":
                detail = str(e.get("reason") or "Scale-in")
                lines.append(
                    f"• ADD {e['ticker']} +{e['shares']}sh @ ${e['entry_price']:.2f} "
                    f"({detail} | {stop_label} | Comm ${e['commission']:.2f})"
                )
            else:
                lev_tag = f" [2X {e['underlying_ticker']}]" if e.get("is_leveraged_etf") and e.get("underlying_ticker") else ""
                lines.append(
                    f"• BUY {e['ticker']}{lev_tag} {e['shares']}sh @ ${e['entry_price']:.2f} "
                    f"({stop_label} | Comm ${e['commission']:.2f} | Conv {e.get('conviction', 0):.0f})"
                )
        for r in ratchets:
            detail = (
                r["reason"]
                if r.get("reason")
                else f"Base {r.get('range_start', '')}..{r.get('range_end', '')}"
            )
            lines.append(
                f"• TRAIL {r['ticker']}: ${r['old_stop']:.2f} -> ${r['new_stop']:.2f} ({detail})"
            )
        for x in exits:
            if x.get("is_cash_sweep") or x.get("exit_reason") == "CASH_SWEEP_FUND_ENTRY":
                lines.append(
                    f"• SWEEP REDEEM {x['ticker']} @ ${x['exit_price']:.2f} | "
                    f"Net ${x['net_usd_gain']:+,.2f} | Tax ${x['tax_delta_usd']:+,.2f}"
                )
            else:
                lines.append(
                    f"• EXIT {x['ticker']} ({x['exit_reason']}) @ ${x['exit_price']:.2f} | "
                    f"Net ${x['net_usd_gain']:+,.2f} ({x['r_multiple']:+.2f}R) | Tax ${x['tax_delta_usd']:+,.2f}"
                )

    sweep_suffix = f" + {len(sweep_open)} sweep" if sweep_open else ""
    lines.extend(["", f"Open Positions ({len(stock_open)}/{meta.get('max_positions', 5)}{sweep_suffix}):"])
    if not open_pos:
        lines.append("• (No open positions)")
    else:
        for p in open_pos:
            entry_dt = p.get("entry_date") or "N/A"
            if p.get("is_cash_sweep"):
                tag = f"{p['ticker']} [CASH SWEEP]"
                role_str = "Idle Cash Sweep"
            else:
                tag = f"{p['ticker']} [2X {p['underlying_ticker']}]" if p.get("is_leveraged_etf") and p.get("underlying_ticker") else p["ticker"]
                cur_stop = float(p.get("current_stop", 0.0) or 0.0)
                init_stop = float(p.get("initial_stop", 0.0) or 0.0)
                if cur_stop > 0 and init_stop > 0:
                    entry_px = float(p.get("entry_price", 0.0) or 0.0)
                    init_pct = f" ({(init_stop - entry_px) / entry_px * 100:.1f}%)" if entry_px > 0 else ""
                    role_str = f"Stop ${cur_stop:.2f} | Init ${init_stop:.2f}{init_pct}"
                elif cur_stop > 0:
                    role_str = f"Stop ${cur_stop:.2f}"
                elif init_stop > 0:
                    role_str = f"Init ${init_stop:.2f}"
                else:
                    role_str = unarmed_label
            lines.append(
                f"• {tag}: {p['shares']}sh | Entered {entry_dt} @ ${p['entry_price']:.2f} -> Now ${p['current_price']:.2f} "
                f"({p['unrealized_pnl_pct']:+.1f}%, ${p['unrealized_pnl_usd']:+,.0f}) | {role_str}"
            )

    if report_kind == "weekly" and stock_closed:
        recent = stock_closed[-5:]
        lines.extend(["", f"Recent Closed Trades (last {len(recent)}):"])
        for t in recent:
            lines.append(
                f"• {t['ticker']} {t['entry_date']}->{t['exit_date']}: ${t['net_usd_gain']:+,.2f} "
                f"({t['r_multiple']:+.2f}R, {t['exit_reason']})"
            )

    orb_diag = last_run.get("orb_diagnostics") or meta.get("orb_diagnostics")
    if isinstance(orb_diag, dict) and orb_diag:
        long_s = orb_diag.get("long_stats") or {}
        short_s = orb_diag.get("short_stats") or {}
        long_sc = orb_diag.get("long_price_scale") or {}
        short_sc = orb_diag.get("short_price_scale") or {}
        long_tk = str(orb_diag.get("long_ticker") or "TQQQ")
        short_tk = str(orb_diag.get("short_ticker") or "SQQQ")
        sig_tk = str(orb_diag.get("signal_ticker") or "QQQ")
        slip_bps = float(orb_diag.get("slippage_bps", 0.0) or 0.0)
        lines.extend([
            "",
            "ORB Diagnostics:",
            f"• Gross (0 costs): ${float(orb_diag.get('gross_no_cost_compounded_equity', 0.0)):,.2f} eq | WR {float(orb_diag.get('gross_win_rate_pct', 0.0)):.1f}% | avg {float(orb_diag.get('gross_avg_ret_pct', 0.0)):+.3f}%/trade",
            f"• Friction: Comm ${float(orb_diag.get('total_commissions_usd', 0.0)):,.2f} | Slippage ${float(orb_diag.get('total_slippage_usd', 0.0)):,.2f} ({slip_bps:.1f} bps/side)",
            f"• LONG ({long_tk}): {int(long_s.get('count', 0))} trades | net WR {float(long_s.get('net_win_rate_pct', 0.0)):.1f}% | gross WR {float(long_s.get('gross_win_rate_pct', 0.0)):.1f}% | avg gross {float(long_s.get('avg_gross_pct', 0.0)):+.3f}% | net ${float(long_s.get('net_usd', 0.0)):,.2f}",
            f"• SHORT ({short_tk}): {int(short_s.get('count', 0))} trades | net WR {float(short_s.get('net_win_rate_pct', 0.0)):.1f}% | gross WR {float(short_s.get('gross_win_rate_pct', 0.0)):.1f}% | avg gross {float(short_s.get('avg_gross_pct', 0.0)):+.3f}% | net ${float(short_s.get('net_usd', 0.0)):,.2f}",
            f"• Trades span: {orb_diag.get('first_trade_date') or 'n/a'} .. {orb_diag.get('last_trade_date') or 'n/a'} | skipped: {int(orb_diag.get('skipped_no_breakout', 0))} no-break, {int(orb_diag.get('skipped_no_etf_bars', 0))} no-bar, {int(orb_diag.get('skipped_no_cash', 0))} no-cash",
            f"• Data scale: {long_tk}={long_sc.get('scale', 'unknown')} ({long_sc.get('first_close')}->{long_sc.get('last_close')}), {short_tk}={short_sc.get('scale', 'unknown')} ({short_sc.get('first_close')}->{short_sc.get('last_close')})",
        ])
        div_cnt = int(orb_diag.get("suspect_divergence_count", 0) or 0)
        if div_cnt > 0:
            examples = "; ".join(str(x) for x in (orb_diag.get("suspect_examples") or []))
            lines.append(f"• WARNING: {div_cnt} trade(s) diverged >10% from 3x {sig_tk}: {examples}")

    return "\n".join(lines)


def render_equity_chart_png(state: dict[str, Any]) -> bytes | None:
    curve = state.get("equity_curve", [])
    if len(curve) < 2:
        return None

    dates = pd.to_datetime([p["date"] for p in curve])
    has_after_tax = any(
        p.get("benchmark_spy_after_tax") is not None or p.get("equity_after_exit_tax") is not None
        for p in curve
    )
    def _extract_bench(key: str) -> tuple[bool, list[float]]:
        norm_k = f"benchmark_{key}_norm"
        tax_k = f"benchmark_{key}_after_tax"
        if has_after_tax:
            present = any(p.get(tax_k) is not None or p.get(norm_k) is not None for p in curve)
            vals = [
                float(p[tax_k])
                if p.get(tax_k) is not None
                else (float(p[norm_k]) if p.get(norm_k) is not None else float("nan"))
                for p in curve
            ]
        else:
            present = any(p.get(norm_k) is not None for p in curve)
            vals = [
                float(p[norm_k]) if p.get(norm_k) is not None else float("nan")
                for p in curve
            ]
        return present, vals

    has_qqq, qqq_vals = _extract_bench("qqq")
    has_qld, qld_vals = _extract_bench("qld")
    has_tqqq, tqqq_vals = _extract_bench("tqqq")
    if has_after_tax:
        equities = [float(p.get("equity_after_exit_tax", p["equity"])) for p in curve]
        spy_vals = [float(p.get("benchmark_spy_after_tax", p.get("benchmark_spy_norm", equities[0]))) for p in curve]
        eq_label = "Portfolio (After-Exit-Tax)"
        spy_label = "SPY After-Tax ($100k)"
        qqq_label = "QQQ After-Tax ($100k)"
        qld_label = "QLD After-Tax ($100k)"
        tqqq_label = "TQQQ After-Tax ($100k)"
    else:
        equities = [float(p["equity"]) for p in curve]
        spy_vals = [float(p.get("benchmark_spy_norm", equities[0])) for p in curve]
        eq_label = "Portfolio Equity (After Tax)"
        spy_label = "SPY Benchmark ($100k)"
        qqq_label = "QQQ Benchmark ($100k)"
        qld_label = "QLD Benchmark ($100k)"
        tqqq_label = "TQQQ Benchmark ($100k)"
    drawdowns = [-abs(float(p["drawdown_pct"])) for p in curve]

    with _CHART_RENDER_LOCK:
        fig = Figure(figsize=(10, 5.8), dpi=150)
        FigureCanvasAgg(fig)
        fig.patch.set_facecolor("#FFFFFF")
        gs = fig.add_gridspec(2, 1, height_ratios=[3, 1.2], hspace=0.14)
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1], sharex=ax1)

        ax1.plot(dates, equities, color="#0F172A", linewidth=2.0, label=eq_label)
        ax1.plot(dates, spy_vals, color="#94A3B8", linewidth=1.2, linestyle="--", label=spy_label)
        if has_qqq:
            ax1.plot(dates, qqq_vals, color="#0284C7", linewidth=1.2, linestyle=":", label=qqq_label)
        if has_qld:
            ax1.plot(dates, qld_vals, color="#EA580C", linewidth=1.2, linestyle="-.", label=qld_label)
        if has_tqqq:
            ax1.plot(dates, tqqq_vals, color="#C026D3", linewidth=1.1, linestyle=":", label=tqqq_label)
        ax1.fill_between(dates, equities, min(equities), color="#2563EB", alpha=0.07)
        meta = state["metadata"]
        tf_title = "Weekly (1W)" if meta["timeframe"] == "weekly" else "Daily (1D)"
        acct_id = meta.get("account_id") or meta.get("strategy")
        title_label = f"{acct_id} ({tf_title})" if acct_id else tf_title
        suffix = " (After-Tax Comparison)" if has_after_tax else ""
        ax1.set_title(f"Breakout Bot — {title_label} Equity & Drawdown{suffix}", fontsize=12, fontweight="bold", color="#0F172A", pad=10)
        ax1.set_ylabel("Equity ($ USD)", fontsize=9, color="#475569")
        ax1.grid(True, linestyle=":", alpha=0.5, color="#CBD5E1")
        ax1.legend(loc="upper left", frameon=False, fontsize=8.5)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.tick_params(axis="x", labelbottom=False)

        ax2.fill_between(dates, drawdowns, 0, color="#DC2626", alpha=0.25)
        ax2.plot(dates, drawdowns, color="#DC2626", linewidth=1.2)
        ax2.set_ylabel("Drawdown %", fontsize=9, color="#475569")
        ax2.grid(True, linestyle=":", alpha=0.5, color="#CBD5E1")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        for lbl in ax2.get_xticklabels():
            lbl.set_rotation(25)
            lbl.set_horizontalalignment("right")

        fig.subplots_adjust(left=0.09, right=0.97, top=0.91, bottom=0.14)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        buf.seek(0)
        return buf.read()


def _pack_messages(text: str, max_len: int = 3800) -> list[str]:
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for line in text.splitlines():
        if cur and cur_len + len(line) + 1 > max_len:
            chunks.append("\n".join(cur))
            cur, cur_len = [], 0
        cur.append(line)
        cur_len += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    if len(chunks) > 1:
        total = len(chunks)
        return [f"[Part {i}/{total}]\n{c}" for i, c in enumerate(chunks, start=1)]
    return chunks


def send_telegram_report(
    token: str,
    chat_id: str,
    state: dict[str, Any],
    report_kind: str = "daily",
) -> str:
    text = format_report_text(state, report_kind=report_kind)
    if not token or not chat_id:
        _log("telegram", "Token/Chat ID missing; printing report only.")
        print(text, flush=True)
        return text

    chunks = _pack_messages(text)
    chart_png = render_equity_chart_png(state)
    with _TELEGRAM_SEND_LOCK:
        _log("telegram", f"Sending {report_kind} text report ({len(chunks)} message part(s))...")
        for idx, msg in enumerate(chunks, start=1):
            _post_with_retry(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data={"chat_id": chat_id, "text": msg, "disable_web_page_preview": True},
                timeout=20,
            )
            _log("telegram", f"Sent text part {idx}/{len(chunks)}.")
            time.sleep(0.35)

        if chart_png:
            meta = state["metadata"]
            tf_label = "Weekly (1W)" if meta["timeframe"] == "weekly" else "Daily (1D)"
            acct_id = meta.get("account_id") or meta.get("strategy")
            cap_label = f"{acct_id} ({tf_label})" if acct_id else tf_label
            _log("telegram", f"Sending equity curve PNG ({len(chart_png):,} bytes)...")
            _post_with_retry(
                f"https://api.telegram.org/bot{token}/sendPhoto",
                data={
                    "chat_id": chat_id,
                    "caption": f"{cap_label} Equity Curve & Drawdown ({meta.get('last_processed_date')})",
                },
                files={"photo": ("equity_curve.png", chart_png, "image/png")},
                timeout=25,
            )
            _log("telegram", "Equity curve PNG delivered.")
        else:
            _log("telegram", "Skipped equity curve PNG (< 2 equity curve points).")

    return text


def send_failure_alert(token: str, chat_id: str, timeframe: str, error_text: str) -> None:
    if not token or not chat_id:
        return
    msg = (
        f"ALERT: Breakout Bot ({timeframe.upper()}) FAILED\n"
        f"The workflow stopped with an error and did NOT fall back.\n\n"
        f"Details:\n{error_text[:3000]}"
    )
    try:
        with _TELEGRAM_SEND_LOCK:
            _log("telegram", f"Sending failure alert for {timeframe.upper()}...")
            _post_with_retry(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data={"chat_id": chat_id, "text": msg, "disable_web_page_preview": True},
                timeout=15,
            )
    except Exception as exc:
        _log("telegram", f"Failed to deliver failure alert: {exc}")
