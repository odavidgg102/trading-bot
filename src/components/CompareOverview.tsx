import { useMemo } from 'react';
import {
  formatAccountLabel,
  getAccountKey,
  type ClosedTrade,
  type PortfolioState,
} from '../types/portfolio';
import { EquityChart } from './EquityChart';

interface CompareOverviewProps {
  accounts: PortfolioState[];
}

function fmtUsd(val: number, signed = false, decimals = 2): string {
  const abs = Math.abs(val).toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
  if (!signed) return `$${abs}`;
  return val >= 0 ? `+$${abs}` : `-$${abs}`;
}

function fmtIls(val: number, decimals = 2): string {
  return `₪${Math.abs(val).toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })}`;
}

function fmtSignedPct(val: number, decimals = 2): string {
  return `${val >= 0 ? '+' : ''}${val.toFixed(decimals)}%`;
}

function isSweepTrade(t: ClosedTrade): boolean {
  return Boolean(t.is_cash_sweep) || t.exit_reason === 'CASH_SWEEP_FUND_ENTRY';
}

interface AccountAttribution {
  key: string;
  label: string;
  stockClosedCount: number;
  stockClosedPnl: number;
  sweepClosedCount: number;
  sweepClosedPnl: number;
  sweepOpenPnl: number;
  sweepSharePct: number;
  stockOpenCount: number;
  sweepOpenCount: number;
  stockOpenPnl: number;
  exitReasons: Map<string, { count: number; wins: number; netPnl: number }>;
  afterTaxEquity: number;
  afterTaxRet: number;
}

function computeAttribution(state: PortfolioState): AccountAttribution {
  const stockClosed = state.closed_trades.filter((t) => !isSweepTrade(t));
  const sweepClosed = state.closed_trades.filter((t) => isSweepTrade(t));
  const stockOpen = state.open_positions.filter((p) => !p.is_cash_sweep);
  const sweepOpen = state.open_positions.filter((p) => p.is_cash_sweep);

  const stockClosedPnl = stockClosed.reduce((acc, t) => acc + t.net_usd_gain, 0);
  const sweepClosedPnl = sweepClosed.reduce((acc, t) => acc + t.net_usd_gain, 0);
  const stockOpenPnl = stockOpen.reduce((acc, p) => acc + p.unrealized_pnl_usd, 0);
  const sweepOpenPnl = sweepOpen.reduce((acc, p) => acc + p.unrealized_pnl_usd, 0);
  const totalClosedPnl = stockClosedPnl + sweepClosedPnl;
  const sweepSharePct = totalClosedPnl > 0 ? (sweepClosedPnl / totalClosedPnl) * 100 : 0;

  const exitReasons = new Map<string, { count: number; wins: number; netPnl: number }>();
  for (const t of stockClosed) {
    const reason = t.exit_reason || 'UNKNOWN';
    const cur = exitReasons.get(reason) ?? { count: 0, wins: 0, netPnl: 0 };
    cur.count += 1;
    if (t.net_usd_gain > 0) cur.wins += 1;
    cur.netPnl += t.net_usd_gain;
    exitReasons.set(reason, cur);
  }

  const initial = state.summary.initial_capital || 100000;
  const afterTaxEquity = state.summary.after_exit_tax_equity ?? state.summary.total_equity;
  const afterTaxRet =
    state.summary.after_exit_tax_return_pct ?? ((afterTaxEquity - initial) / Math.max(1, initial)) * 100;

  return {
    key: getAccountKey(state),
    label: formatAccountLabel(state),
    stockClosedCount: stockClosed.length,
    stockClosedPnl,
    sweepClosedCount: sweepClosed.length,
    sweepClosedPnl,
    sweepOpenPnl,
    sweepSharePct,
    stockOpenCount: stockOpen.length,
    sweepOpenCount: sweepOpen.length,
    stockOpenPnl,
    exitReasons,
    afterTaxEquity,
    afterTaxRet,
  };
}

function fmtDelta(a: number, b: number, formatter: (v: number) => string): string {
  const diff = a - b;
  if (Math.abs(diff) < 1e-9) return '0';
  return formatter(diff);
}

export function CompareOverview({ accounts }: CompareOverviewProps) {
  const attrs = useMemo(() => accounts.map(computeAttribution), [accounts]);
  const hasPair = accounts.length === 2;

  const rankedByAfterTax = useMemo(
    () =>
      accounts
        .map((state, idx) => ({ state, attr: attrs[idx] }))
        .sort((a, b) => b.attr.afterTaxEquity - a.attr.afterTaxEquity),
    [accounts, attrs]
  );

  const leader = rankedByAfterTax[0];
  const runnerUp = rankedByAfterTax[1];
  const spyAfterTax = leader.state.summary.spy_after_tax_equity;
  const qqqAfterTax = leader.state.summary.qqq_after_tax_equity;
  const qldAfterTax = leader.state.summary.qld_after_tax_equity;
  const tqqqAfterTax = leader.state.summary.tqqq_after_tax_equity;
  const hasSpy = typeof spyAfterTax === 'number' && Number.isFinite(spyAfterTax);
  const hasQqq = typeof qqqAfterTax === 'number' && Number.isFinite(qqqAfterTax);
  const hasQld = typeof qldAfterTax === 'number' && Number.isFinite(qldAfterTax);
  const hasTqqq = typeof tqqqAfterTax === 'number' && Number.isFinite(tqqqAfterTax);

  const yearlyComparison = useMemo(() => {
    const allYears = new Set<number>();
    const perAccountYear = accounts.map((acct) => {
      const lastByYear = new Map<
        number,
        { eq: number; spy: number; qqq: number | null; qld: number | null; tqqq: number | null }
      >();
      let hasQqqCurve = false;
      let hasQldCurve = false;
      let hasTqqqCurve = false;
      for (const pt of acct.equity_curve) {
        const yr = Number(pt.date.slice(0, 4));
        if (!Number.isFinite(yr) || yr < 1990) continue;
        allYears.add(yr);
        const qVal = typeof pt.benchmark_qqq_norm === 'number' ? pt.benchmark_qqq_norm : null;
        const qldVal = typeof pt.benchmark_qld_norm === 'number' ? pt.benchmark_qld_norm : null;
        const tqqqVal = typeof pt.benchmark_tqqq_norm === 'number' ? pt.benchmark_tqqq_norm : null;
        if (qVal !== null && qVal > 0) hasQqqCurve = true;
        if (qldVal !== null && qldVal > 0) hasQldCurve = true;
        if (tqqqVal !== null && tqqqVal > 0) hasTqqqCurve = true;
        lastByYear.set(yr, { eq: pt.equity, spy: pt.benchmark_spy_norm, qqq: qVal, qld: qldVal, tqqq: tqqqVal });
      }
      return {
        lastByYear,
        hasQqqCurve,
        hasQldCurve,
        hasTqqqCurve,
        initial: acct.summary.initial_capital || 100000,
      };
    });

    const years = Array.from(allYears).sort((a, b) => a - b);
    const prevEq = perAccountYear.map((p) => p.initial);
    const initBench = perAccountYear[0]?.initial ?? 100000;
    let prevSpy = initBench;
    let prevQqq: number | null = perAccountYear.some((p) => p.hasQqqCurve) ? initBench : null;
    let prevQld: number | null = perAccountYear.some((p) => p.hasQldCurve) ? initBench : null;
    let prevTqqq: number | null = perAccountYear.some((p) => p.hasTqqqCurve) ? initBench : null;

    return {
      hasQqq: perAccountYear.some((p) => p.hasQqqCurve),
      hasQld: perAccountYear.some((p) => p.hasQldCurve),
      hasTqqq: perAccountYear.some((p) => p.hasTqqqCurve),
      rows: years.map((year) => {
        const stratReturns = perAccountYear.map((p, idx) => {
          const entry = p.lastByYear.get(year);
          if (!entry) return null;
          const ret = prevEq[idx] > 0 ? ((entry.eq - prevEq[idx]) / prevEq[idx]) * 100 : 0;
          prevEq[idx] = entry.eq;
          return ret;
        });

        let spyVal: number | null = null;
        let qqqVal: number | null = null;
        let qldVal: number | null = null;
        let tqqqVal: number | null = null;
        for (const p of perAccountYear) {
          const entry = p.lastByYear.get(year);
          if (!entry) continue;
          if (spyVal === null && Number.isFinite(entry.spy)) spyVal = entry.spy;
          if (qqqVal === null && entry.qqq !== null) qqqVal = entry.qqq;
          if (qldVal === null && entry.qld !== null) qldVal = entry.qld;
          if (tqqqVal === null && entry.tqqq !== null) tqqqVal = entry.tqqq;
        }
        const spyPct = spyVal !== null && prevSpy > 0 ? ((spyVal - prevSpy) / prevSpy) * 100 : null;
        if (spyVal !== null) prevSpy = spyVal;
        const qqqPct =
          qqqVal !== null && prevQqq !== null && prevQqq > 0
            ? ((qqqVal - prevQqq) / prevQqq) * 100
            : null;
        if (qqqVal !== null) prevQqq = qqqVal;
        const qldPct =
          qldVal !== null && prevQld !== null && prevQld > 0
            ? ((qldVal - prevQld) / prevQld) * 100
            : null;
        if (qldVal !== null) prevQld = qldVal;
        const tqqqPct =
          tqqqVal !== null && prevTqqq !== null && prevTqqq > 0
            ? ((tqqqVal - prevTqqq) / prevTqqq) * 100
            : null;
        if (tqqqVal !== null) prevTqqq = tqqqVal;

        return { year, stratReturns, spyPct, qqqPct, qldPct, tqqqPct };
      }),
    };
  }, [accounts]);

  const exitReasonList = useMemo(() => {
    const totals = new Map<string, number>();
    for (const attr of attrs) {
      for (const [reason, info] of attr.exitReasons.entries()) {
        totals.set(reason, (totals.get(reason) ?? 0) + info.count);
      }
    }
    return Array.from(totals.entries())
      .sort((a, b) => b[1] - a[1])
      .map(([reason]) => reason);
  }, [attrs]);

  const comparisonRows: Array<{
    section?: string;
    label: string;
    render: (st: PortfolioState, attr: AccountAttribution) => string;
    delta?: (a: PortfolioState, aa: AccountAttribution, b: PortfolioState, bb: AccountAttribution) => string;
    deltaClass?: (a: PortfolioState, aa: AccountAttribution, b: PortfolioState, bb: AccountAttribution) => string;
  }> = [
    {
      label: 'Fixed Timeframe',
      render: (st) => `${st.metadata.timeframe === 'weekly' ? 'Weekly' : 'Daily'} (${st.metadata.tf_code})`,
    },
    {
      label: 'After-Exit-Tax Equity',
      render: (_st, attr) => `${fmtUsd(attr.afterTaxEquity)} (${fmtSignedPct(attr.afterTaxRet)})`,
      delta: (_a, aa, _b, bb) => fmtDelta(aa.afterTaxEquity, bb.afterTaxEquity, (v) => fmtUsd(v, true, 0)),
      deltaClass: (_a, aa, _b, bb) => (aa.afterTaxEquity >= bb.afterTaxEquity ? 'text-emerald-700' : 'text-red-700'),
    },
    {
      label: 'Portfolio Equity (Pre-Exit Tax)',
      render: (st) => fmtUsd(st.summary.total_equity),
      delta: (a, _aa, b) => fmtDelta(a.summary.total_equity, b.summary.total_equity, (v) => fmtUsd(v, true, 0)),
      deltaClass: (a, _aa, b) => (a.summary.total_equity >= b.summary.total_equity ? 'text-emerald-700' : 'text-red-700'),
    },
    {
      label: 'Total Net Profit ($ / %)',
      render: (st) => `${fmtUsd(st.summary.total_profit_usd, true)} (${fmtSignedPct(st.summary.total_return_pct)})`,
      delta: (a, _aa, b) => fmtDelta(a.summary.total_return_pct, b.summary.total_return_pct, (v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}pp`),
      deltaClass: (a, _aa, b) => (a.summary.total_return_pct >= b.summary.total_return_pct ? 'text-emerald-700' : 'text-red-700'),
    },
    {
      label: 'CAGR / Calmar',
      render: (st) => {
        const cagr = st.summary.cagr_pct !== undefined ? `${st.summary.cagr_pct.toFixed(2)}%` : '—';
        const calmar = st.summary.calmar_ratio !== undefined ? st.summary.calmar_ratio.toFixed(2) : '—';
        return `${cagr} / ${calmar}`;
      },
      delta: (a, _aa, b) =>
        a.summary.cagr_pct !== undefined && b.summary.cagr_pct !== undefined
          ? fmtDelta(a.summary.cagr_pct, b.summary.cagr_pct, (v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}pp`)
          : '—',
      deltaClass: (a, _aa, b) =>
        (a.summary.cagr_pct ?? 0) >= (b.summary.cagr_pct ?? 0) ? 'text-emerald-700' : 'text-red-700',
    },
    {
      label: 'Closed Stock P&L (ex-sweep)',
      render: (_st, attr) => `${fmtUsd(attr.stockClosedPnl, true, 0)} (${attr.stockClosedCount})`,
      delta: (_a, aa, _b, bb) => fmtDelta(aa.stockClosedPnl, bb.stockClosedPnl, (v) => fmtUsd(v, true, 0)),
      deltaClass: (_a, aa, _b, bb) => (aa.stockClosedPnl >= bb.stockClosedPnl ? 'text-emerald-700' : 'text-red-700'),
    },
    {
      label: 'Cash Sweep P&L (Closed + Open)',
      render: (_st, attr) =>
        `${fmtUsd(attr.sweepClosedPnl + attr.sweepOpenPnl, true, 0)} (${attr.sweepSharePct.toFixed(1)}% closed)`,
      delta: (_a, aa, _b, bb) =>
        fmtDelta(aa.sweepClosedPnl + aa.sweepOpenPnl, bb.sweepClosedPnl + bb.sweepOpenPnl, (v) => fmtUsd(v, true, 0)),
    },
    {
      label: 'Open Stock Unrealized P&L',
      render: (_st, attr) => `${fmtUsd(attr.stockOpenPnl, true, 0)} (${attr.stockOpenCount})`,
      delta: (_a, aa, _b, bb) => fmtDelta(aa.stockOpenPnl, bb.stockOpenPnl, (v) => fmtUsd(v, true, 0)),
    },
    {
      label: 'Win Rate',
      render: (st) => `${st.summary.win_rate_pct.toFixed(1)}% (${st.summary.wins}W / ${st.summary.losses}L)`,
      delta: (a, _aa, b) => fmtDelta(a.summary.win_rate_pct, b.summary.win_rate_pct, (v) => `${v >= 0 ? '+' : ''}${v.toFixed(1)}pp`),
      deltaClass: (a, _aa, b) => (a.summary.win_rate_pct >= b.summary.win_rate_pct ? 'text-emerald-700' : 'text-red-700'),
    },
    {
      label: 'Profit Factor / Avg R:R',
      render: (st) => {
        const pf = st.summary.profit_factor.toFixed(2);
        const rr = st.summary.payoff_ratio > 0 ? `${st.summary.payoff_ratio.toFixed(2)}x` : '—';
        return `${pf} / ${rr}`;
      },
      delta: (a, _aa, b) => fmtDelta(a.summary.profit_factor, b.summary.profit_factor, (v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)} PF`),
      deltaClass: (a, _aa, b) => (a.summary.profit_factor >= b.summary.profit_factor ? 'text-emerald-700' : 'text-red-700'),
    },
    {
      label: 'Avg Win / Avg Loss',
      render: (st) => `${fmtUsd(st.summary.avg_win_usd, true, 0)} / ${fmtUsd(st.summary.avg_loss_usd, true, 0)}`,
    },
    {
      label: 'Avg R-Multiple',
      render: (st) => `${st.summary.avg_r_multiple >= 0 ? '+' : ''}${st.summary.avg_r_multiple.toFixed(2)}R`,
      delta: (a, _aa, b) => fmtDelta(a.summary.avg_r_multiple, b.summary.avg_r_multiple, (v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}R`),
      deltaClass: (a, _aa, b) => (a.summary.avg_r_multiple >= b.summary.avg_r_multiple ? 'text-emerald-700' : 'text-red-700'),
    },
    {
      label: 'Avg Trade Duration',
      render: (st) => `${st.summary.avg_duration_days.toFixed(1)}d (${st.summary.avg_duration_bars.toFixed(1)} bars)`,
      delta: (a, _aa, b) => fmtDelta(a.summary.avg_duration_days, b.summary.avg_duration_days, (v) => `${v >= 0 ? '+' : ''}${v.toFixed(1)}d`),
    },
    {
      label: 'Sharpe Ratio (Annualized)',
      render: (st) => st.summary.sharpe_ratio.toFixed(2),
      delta: (a, _aa, b) => fmtDelta(a.summary.sharpe_ratio, b.summary.sharpe_ratio, (v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}`),
      deltaClass: (a, _aa, b) => (a.summary.sharpe_ratio >= b.summary.sharpe_ratio ? 'text-emerald-700' : 'text-red-700'),
    },
    {
      label: 'Current Drawdown',
      render: (st) =>
        st.summary.current_drawdown_pct > 0
          ? `-${st.summary.current_drawdown_pct.toFixed(2)}% (-${fmtUsd(st.summary.current_drawdown_usd, false, 0)})`
          : `0.00% ($0)`,
      delta: (a, _aa, b) => fmtDelta(b.summary.current_drawdown_pct, a.summary.current_drawdown_pct, (v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}pp milder`),
    },
    {
      label: 'Max Drawdown',
      render: (st) =>
        st.summary.max_drawdown_pct > 0
          ? `-${st.summary.max_drawdown_pct.toFixed(2)}% (-${fmtUsd(st.summary.max_drawdown_usd, false, 0)})`
          : `0.00% ($0)`,
      delta: (a, _aa, b) =>
        fmtDelta(a.summary.max_drawdown_pct, b.summary.max_drawdown_pct, (v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}pp`),
      deltaClass: (a, _aa, b) => (a.summary.max_drawdown_pct <= b.summary.max_drawdown_pct ? 'text-emerald-700' : 'text-red-700'),
    },
    {
      label: 'Paid Israeli Tax / Est. Exit Tax',
      render: (st) =>
        `${fmtUsd(st.summary.paid_tax_usd, false, 0)} (${fmtIls(st.summary.paid_tax_ils, 0)})${
          st.summary.estimated_exit_tax_usd !== undefined
            ? ` · Exit ${fmtUsd(st.summary.estimated_exit_tax_usd, false, 0)}`
            : ''
        }`,
      delta: (a, _aa, b) => fmtDelta(a.summary.paid_tax_usd, b.summary.paid_tax_usd, (v) => fmtUsd(v, true, 0)),
    },
    {
      label: 'Total Commissions / Loss CF',
      render: (st) =>
        `${fmtUsd(st.summary.total_commissions_usd, false, 0)} · CF ${fmtIls(st.summary.active_loss_carryforward_ils, 0)}`,
      delta: (a, _aa, b) => fmtDelta(a.summary.total_commissions_usd, b.summary.total_commissions_usd, (v) => fmtUsd(v, true, 0)),
    },
    {
      label: 'SPY Benchmark (After-Tax)',
      render: (st) =>
        typeof st.summary.spy_after_tax_equity === 'number'
          ? `${fmtUsd(st.summary.spy_after_tax_equity)} (${fmtSignedPct(st.summary.spy_after_tax_return_pct ?? 0)})`
          : '—',
    },
    {
      label: 'QQQ Benchmark (After-Tax)',
      render: (st) =>
        typeof st.summary.qqq_after_tax_equity === 'number'
          ? `${fmtUsd(st.summary.qqq_after_tax_equity)} (${fmtSignedPct(st.summary.qqq_after_tax_return_pct ?? 0)})`
          : '—',
    },
    {
      label: 'QLD Benchmark (After-Tax)',
      render: (st) =>
        typeof st.summary.qld_after_tax_equity === 'number'
          ? `${fmtUsd(st.summary.qld_after_tax_equity)} (${fmtSignedPct(st.summary.qld_after_tax_return_pct ?? 0)})`
          : '—',
    },
    {
      label: 'TQQQ Benchmark (After-Tax)',
      render: (st) =>
        typeof st.summary.tqqq_after_tax_equity === 'number'
          ? `${fmtUsd(st.summary.tqqq_after_tax_equity)} (${fmtSignedPct(st.summary.tqqq_after_tax_return_pct ?? 0)})`
          : '—',
    },
    {
      label: 'Active Open Positions',
      render: (st, attr) =>
        attr.sweepOpenCount > 0
          ? `${attr.stockOpenCount} / ${st.metadata.max_positions} (+${attr.sweepOpenCount} sweep)`
          : `${attr.stockOpenCount} / ${st.metadata.max_positions}`,
    },
  ];

  return (
    <div className="space-y-6">
      {/* 4-column Head-to-Head Summary Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Top After-Tax Equity</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
            {fmtUsd(leader.attr.afterTaxEquity)}
          </p>
          <p className="mt-1.5 text-xs font-medium text-slate-700">
            {leader.attr.label} · {fmtSignedPct(leader.attr.afterTaxRet)}
          </p>
          {runnerUp && (
            <p className="mt-2 text-xs font-mono tabular-nums text-emerald-700">
              {fmtUsd(leader.attr.afterTaxEquity - runnerUp.attr.afterTaxEquity, true, 0)} ahead of {runnerUp.state.metadata.strategy ?? runnerUp.attr.key}
            </p>
          )}
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Spread vs Benchmarks (After-Tax)</p>
          <p
            className={`mt-2 font-mono text-2xl font-semibold tabular-nums ${
              hasSpy && leader.attr.afterTaxEquity >= spyAfterTax ? 'text-emerald-700' : 'text-red-700'
            }`}
          >
            {hasSpy ? fmtUsd(leader.attr.afterTaxEquity - spyAfterTax, true, 0) : '—'}
          </p>
          <p className="mt-1.5 text-xs text-slate-700 font-mono tabular-nums">
            vs SPY ({hasSpy ? fmtUsd(spyAfterTax, false, 0) : '—'})
          </p>
          <p className="mt-2 text-xs font-mono tabular-nums text-slate-500">
            vs QQQ: {hasQqq ? fmtUsd(leader.attr.afterTaxEquity - qqqAfterTax, true, 0) : '—'}
            {hasQld ? ` · vs QLD: ${fmtUsd(leader.attr.afterTaxEquity - qldAfterTax, true, 0)}` : ''}
            {hasTqqq ? ` · vs TQQQ: ${fmtUsd(leader.attr.afterTaxEquity - tqqqAfterTax, true, 0)}` : ''}
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Closed Stock P&amp;L (ex-Sweep)</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
            {fmtUsd(leader.attr.stockClosedPnl, true, 0)}
          </p>
          <p className="mt-1.5 text-xs font-mono tabular-nums text-slate-700">
            {leader.state.metadata.strategy ?? leader.attr.key}: {leader.attr.sweepSharePct.toFixed(1)}% sweep share
          </p>
          {runnerUp && (
            <p className="mt-2 text-xs font-mono tabular-nums text-slate-500">
              {runnerUp.state.metadata.strategy ?? runnerUp.attr.key}: {fmtUsd(runnerUp.attr.stockClosedPnl, true, 0)} ({runnerUp.attr.sweepSharePct.toFixed(1)}% sweep)
            </p>
          )}
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Risk &amp; Israeli Tax Comparison</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-red-700 tabular-nums">
            -{leader.state.summary.max_drawdown_pct.toFixed(2)}%
          </p>
          <p className="mt-1.5 text-xs font-mono tabular-nums text-slate-700">
            Max DD · Paid {fmtUsd(leader.state.summary.paid_tax_usd, false, 0)} tax
          </p>
          {runnerUp && (
            <p className="mt-2 text-xs font-mono tabular-nums text-slate-500">
              {runnerUp.state.metadata.strategy ?? runnerUp.attr.key}: -{runnerUp.state.summary.max_drawdown_pct.toFixed(2)}% · {fmtUsd(runnerUp.state.summary.paid_tax_usd, false, 0)} tax
            </p>
          )}
        </div>
      </div>

      {/* Interactive Combined Equity Curve & Drawdown */}
      <EquityChart
        series={accounts.map((acct) => ({
          id: getAccountKey(acct),
          label: formatAccountLabel(acct),
          curve: acct.equity_curve,
        }))}
      />

      {/* Side-by-Side Comparison Matrix */}
      <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-100">
          <h2 className="font-display text-base font-semibold text-slate-900">
            Simultaneous Strategy Account Comparison
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Isolated $100,000 USD accounts running each strategy on its own fixed timeframe
            {hasPair ? ` · Spread column shows ${attrs[0].label} minus ${attrs[1].label}` : ''}
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs sm:text-sm">
            <thead>
              <tr className="bg-slate-50/70 border-b border-slate-200 text-xs text-slate-500">
                <th className="text-left font-medium py-3 px-5">Metric</th>
                {attrs.map((attr) => (
                  <th key={attr.key} className="text-right font-medium py-3 px-5 whitespace-nowrap">
                    {attr.label}
                  </th>
                ))}
                {hasPair && (
                  <th className="text-right font-medium py-3 px-5 whitespace-nowrap">
                    Spread (Δ)
                  </th>
                )}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {comparisonRows.map((row) => (
                <tr key={row.label} className="hover:bg-slate-50/70">
                  <td className="py-2.5 px-5 font-medium text-slate-700 whitespace-nowrap">{row.label}</td>
                  {accounts.map((acct, idx) => (
                    <td
                      key={attrs[idx].key}
                      className="py-2.5 px-5 text-right font-mono tabular-nums text-slate-900 whitespace-nowrap"
                    >
                      {row.render(acct, attrs[idx])}
                    </td>
                  ))}
                  {hasPair && (
                    <td
                      className={`py-2.5 px-5 text-right font-mono tabular-nums whitespace-nowrap font-medium ${
                        row.delta && row.deltaClass
                          ? row.deltaClass(accounts[0], attrs[0], accounts[1], attrs[1])
                          : 'text-slate-500'
                      }`}
                    >
                      {row.delta ? row.delta(accounts[0], attrs[0], accounts[1], attrs[1]) : '—'}
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Calendar Year Returns Comparison */}
      {yearlyComparison.rows.length > 0 && (
        <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-100">
            <h3 className="font-display text-sm font-semibold text-slate-900">
              Calendar Year Returns Comparison
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Pre-exit-tax annual equity returns across every loaded strategy vs SPY
              {[
                yearlyComparison.hasQqq ? 'QQQ' : '',
                yearlyComparison.hasQld ? 'QLD' : '',
                yearlyComparison.hasTqqq ? 'TQQQ' : '',
              ]
                .filter(Boolean)
                .map((tk) => ` / ${tk}`)
                .join('')}
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="bg-slate-50/70 border-b border-slate-200 text-slate-500">
                  <th className="text-left font-medium py-2.5 px-5">Year</th>
                  {attrs.map((attr) => (
                    <th key={attr.key} className="text-right font-medium py-2.5 px-4 whitespace-nowrap">
                      {attr.label}
                    </th>
                  ))}
                  <th className="text-right font-medium py-2.5 px-4">SPY</th>
                  {yearlyComparison.hasQqq && (
                    <th className="text-right font-medium py-2.5 px-4">QQQ</th>
                  )}
                  {yearlyComparison.hasQld && (
                    <th className="text-right font-medium py-2.5 px-4">QLD</th>
                  )}
                  {yearlyComparison.hasTqqq && (
                    <th className="text-right font-medium py-2.5 px-4">TQQQ</th>
                  )}
                  {hasPair && (
                    <th className="text-right font-medium py-2.5 px-5 whitespace-nowrap">Δ Strategies</th>
                  )}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {yearlyComparison.rows.map((row) => {
                  const r0 = row.stratReturns[0];
                  const r1 = row.stratReturns[1];
                  const pairDiff = hasPair && r0 !== null && r1 !== null ? r0 - r1 : null;
                  return (
                    <tr key={row.year} className="hover:bg-slate-50/60">
                      <td className="py-2.5 px-5 font-semibold text-slate-900">{row.year}</td>
                      {row.stratReturns.map((val, idx) => (
                        <td
                          key={attrs[idx].key}
                          className={`py-2.5 px-4 text-right font-semibold ${
                            val === null
                              ? 'text-slate-400'
                              : val >= 0
                                ? 'text-emerald-700'
                                : 'text-red-700'
                          }`}
                        >
                          {val !== null ? fmtSignedPct(val, 1) : '—'}
                        </td>
                      ))}
                      <td className="py-2.5 px-4 text-right text-slate-600">
                        {row.spyPct !== null ? fmtSignedPct(row.spyPct, 1) : '—'}
                      </td>
                      {yearlyComparison.hasQqq && (
                        <td className="py-2.5 px-4 text-right text-slate-600">
                          {row.qqqPct !== null ? fmtSignedPct(row.qqqPct, 1) : '—'}
                        </td>
                      )}
                      {yearlyComparison.hasQld && (
                        <td className="py-2.5 px-4 text-right text-slate-600">
                          {row.qldPct !== null ? fmtSignedPct(row.qldPct, 1) : '—'}
                        </td>
                      )}
                      {yearlyComparison.hasTqqq && (
                        <td className="py-2.5 px-4 text-right text-slate-600">
                          {row.tqqqPct !== null ? fmtSignedPct(row.tqqqPct, 1) : '—'}
                        </td>
                      )}
                      {hasPair && (
                        <td
                          className={`py-2.5 px-5 text-right font-medium ${
                            pairDiff === null
                              ? 'text-slate-400'
                              : pairDiff >= 0
                                ? 'text-emerald-700'
                                : 'text-red-700'
                          }`}
                        >
                          {pairDiff !== null ? `${pairDiff >= 0 ? '+' : ''}${pairDiff.toFixed(1)}pp` : '—'}
                        </td>
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Side-by-Side Exit Reason Attribution */}
      {exitReasonList.length > 0 && (
        <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-100">
            <h3 className="font-display text-sm font-semibold text-slate-900">
              Exit Reason Attribution (Stock Trades)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Compares closed stock trade counts, win rates, and net P&amp;L by exit trigger across strategies
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="bg-slate-50/70 border-b border-slate-200 text-slate-500">
                  <th className="text-left font-medium py-2.5 px-5">Exit Reason</th>
                  {attrs.map((attr) => (
                    <th key={attr.key} className="text-right font-medium py-2.5 px-5 whitespace-nowrap">
                      {attr.label} (n / WR / Net P&amp;L)
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {exitReasonList.map((reason) => (
                  <tr key={reason} className="hover:bg-slate-50/60">
                    <td className="py-2.5 px-5 font-medium text-slate-900 whitespace-nowrap">
                      {reason}
                    </td>
                    {attrs.map((attr) => {
                      const info = attr.exitReasons.get(reason);
                      if (!info) {
                        return (
                          <td key={attr.key} className="py-2.5 px-5 text-right text-slate-400">
                            —
                          </td>
                        );
                      }
                      const wr = info.count > 0 ? (info.wins / info.count) * 100 : 0;
                      return (
                        <td key={attr.key} className="py-2.5 px-5 text-right whitespace-nowrap">
                          <span className="text-slate-600">
                            {info.count} · {wr.toFixed(0)}% ·{' '}
                          </span>
                          <span className={info.netPnl >= 0 ? 'text-emerald-700 font-semibold' : 'text-red-700 font-semibold'}>
                            {fmtUsd(info.netPnl, true, 0)}
                          </span>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
