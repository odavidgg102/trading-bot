import { formatAccountLabel, getAccountKey, type PortfolioState } from '../types/portfolio';
import { DiagnosticsPanel } from './DiagnosticsPanel';
import { EquityChart } from './EquityChart';

interface OverviewTabProps {
  accounts: PortfolioState[];
  activeState: PortfolioState;
  isCompare: boolean;
}

function fmtUsd(val: number, signed = false): string {
  const abs = Math.abs(val).toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  if (!signed) return `$${abs}`;
  return val >= 0 ? `+$${abs}` : `-$${abs}`;
}

function fmtIls(val: number): string {
  return `₪${Math.abs(val).toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

function fmtSignedPct(val: number): string {
  return `${val >= 0 ? '+' : ''}${val.toFixed(2)}%`;
}

function getPositionCounts(state: PortfolioState) {
  const sweepCount = state.open_positions.filter((p) => p.is_cash_sweep).length;
  const stockCount = state.summary.stock_positions_count ?? state.open_positions.length - sweepCount;
  return { stockCount, sweepCount };
}

function AccountComparisonTable({ accounts }: { accounts: PortfolioState[] }) {
  const metrics: Array<{ label: string; render: (st: PortfolioState) => string }> = [
    {
      label: 'Fixed Timeframe',
      render: (st) => `${st.metadata.timeframe === 'weekly' ? 'Weekly' : 'Daily'} (${st.metadata.tf_code})`,
    },
    {
      label: 'Portfolio Equity (Pre-Exit Tax)',
      render: (st) => fmtUsd(st.summary.total_equity),
    },
    {
      label: 'After-Exit-Tax Equity',
      render: (st) =>
        st.summary.after_exit_tax_equity !== undefined
          ? `${fmtUsd(st.summary.after_exit_tax_equity)} (${fmtSignedPct(st.summary.after_exit_tax_return_pct ?? 0)})`
          : '—',
    },
    {
      label: 'Total Net Profit ($ / %)',
      render: (st) => `${fmtUsd(st.summary.total_profit_usd, true)} (${fmtSignedPct(st.summary.total_return_pct)})`,
    },
    {
      label: 'CAGR / Calmar',
      render: (st) => {
        const cagr = st.summary.cagr_pct !== undefined ? `${st.summary.cagr_pct.toFixed(2)}%` : '—';
        const calmar = st.summary.calmar_ratio !== undefined ? st.summary.calmar_ratio.toFixed(2) : '—';
        return `${cagr} / ${calmar}`;
      },
    },
    {
      label: 'Win Rate',
      render: (st) => `${st.summary.win_rate_pct.toFixed(1)}% (${st.summary.wins}W / ${st.summary.losses}L)`,
    },
    {
      label: 'Profit Factor / Avg R:R',
      render: (st) => {
        const pf = st.summary.profit_factor.toFixed(2);
        const rr = st.summary.payoff_ratio > 0 ? `${st.summary.payoff_ratio.toFixed(2)}x` : '—';
        return `${pf} / ${rr}`;
      },
    },
    {
      label: 'Avg R-Multiple',
      render: (st) => `${st.summary.avg_r_multiple >= 0 ? '+' : ''}${st.summary.avg_r_multiple.toFixed(2)}R`,
    },
    {
      label: 'Avg Trade Duration',
      render: (st) => `${st.summary.avg_duration_days.toFixed(1)}d (${st.summary.avg_duration_bars.toFixed(1)} bars)`,
    },
    {
      label: 'Sharpe Ratio (Annualized)',
      render: (st) => st.summary.sharpe_ratio.toFixed(2),
    },
    {
      label: 'Max Drawdown',
      render: (st) =>
        st.summary.max_drawdown_pct > 0
          ? `-${st.summary.max_drawdown_pct.toFixed(2)}% (-${fmtUsd(st.summary.max_drawdown_usd)})`
          : `0.00% (${fmtUsd(0)})`,
    },
    {
      label: 'Paid Israeli Tax',
      render: (st) => `${fmtUsd(st.summary.paid_tax_usd)} (${fmtIls(st.summary.paid_tax_ils)})`,
    },
    {
      label: 'Active Open Positions',
      render: (st) => {
        const { stockCount, sweepCount } = getPositionCounts(st);
        return sweepCount > 0
          ? `${stockCount} / ${st.metadata.max_positions} (+${sweepCount} sweep)`
          : `${stockCount} / ${st.metadata.max_positions}`;
      },
    },
  ];

  return (
    <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
      <div className="px-5 py-4 border-b border-slate-100">
        <h2 className="font-display text-base font-semibold text-slate-900">
          Simultaneous Strategy Account Comparison
        </h2>
        <p className="text-xs text-slate-500 mt-0.5">
          Isolated $100,000 USD accounts running each strategy on its own fixed timeframe
        </p>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="bg-slate-50/70 border-b border-slate-200 text-xs text-slate-500">
              <th className="text-left font-medium py-3 px-5">Metric</th>
              {accounts.map((acct) => (
                <th key={getAccountKey(acct)} className="text-right font-medium py-3 px-5 whitespace-nowrap">
                  {formatAccountLabel(acct)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {metrics.map((m) => (
              <tr key={m.label} className="hover:bg-slate-50/70">
                <td className="py-3 px-5 font-medium text-slate-700">{m.label}</td>
                {accounts.map((acct) => (
                  <td
                    key={getAccountKey(acct)}
                    className="py-3 px-5 text-right font-mono tabular-nums text-slate-900 whitespace-nowrap"
                  >
                    {m.render(acct)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function BenchmarkComparisonCard({ state }: { state: PortfolioState }) {
  const s = state.summary;
  const initial = s.initial_capital || 100000;
  const stratAfterTax = s.after_exit_tax_equity ?? s.total_equity;
  const stratAfterTaxRet =
    s.after_exit_tax_return_pct ?? ((stratAfterTax - initial) / Math.max(1, initial)) * 100;

  const hasSpy = s.spy_pre_tax_equity !== undefined || s.spy_after_tax_equity !== undefined;
  const hasQqq = s.qqq_pre_tax_equity !== undefined || s.qqq_after_tax_equity !== undefined;
  if (!hasSpy && !hasQqq) return null;

  const rows: Array<{
    name: string;
    role: string;
    preTax: number | null;
    afterTax: number | null;
    afterTaxRet: number | null;
    deltaVsStrat: number | null;
  }> = [
    {
      name: formatAccountLabel(state),
      role: 'Active Strategy',
      preTax: s.total_equity,
      afterTax: stratAfterTax,
      afterTaxRet: stratAfterTaxRet,
      deltaVsStrat: 0,
    },
  ];

  if (hasSpy) {
    const spyAfter = typeof s.spy_after_tax_equity === 'number' ? s.spy_after_tax_equity : null;
    const spyPre = typeof s.spy_pre_tax_equity === 'number' ? s.spy_pre_tax_equity : null;
    const spyRet =
      typeof s.spy_after_tax_return_pct === 'number'
        ? s.spy_after_tax_return_pct
        : spyAfter !== null
          ? ((spyAfter - initial) / Math.max(1, initial)) * 100
          : null;
    rows.push({
      name: 'SPY Benchmark',
      role: 'S&P 500 ETF',
      preTax: spyPre,
      afterTax: spyAfter,
      afterTaxRet: spyRet,
      deltaVsStrat: spyAfter !== null ? stratAfterTax - spyAfter : null,
    });
  }

  if (hasQqq) {
    const qqqAfter = typeof s.qqq_after_tax_equity === 'number' ? s.qqq_after_tax_equity : null;
    const qqqPre = typeof s.qqq_pre_tax_equity === 'number' ? s.qqq_pre_tax_equity : null;
    const qqqRet =
      typeof s.qqq_after_tax_return_pct === 'number'
        ? s.qqq_after_tax_return_pct
        : qqqAfter !== null
          ? ((qqqAfter - initial) / Math.max(1, initial)) * 100
          : null;
    rows.push({
      name: 'QQQ Benchmark',
      role: 'Nasdaq-100 ETF',
      preTax: qqqPre,
      afterTax: qqqAfter,
      afterTaxRet: qqqRet,
      deltaVsStrat: qqqAfter !== null ? stratAfterTax - qqqAfter : null,
    });
  }

  return (
    <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
      <div className="px-5 py-4 border-b border-slate-100 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="font-display text-sm font-semibold text-slate-900">
            Benchmark Comparison ({fmtUsd(initial)} Base)
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            After-exit-tax Israeli statutory 25% comparison against passive buy-and-hold indices
          </p>
        </div>
        {s.estimated_exit_tax_usd !== undefined && (
          <p className="text-xs font-mono tabular-nums text-slate-600">
            Est. Open Exit Tax {fmtUsd(s.estimated_exit_tax_usd)}
          </p>
        )}
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="bg-slate-50/70 border-b border-slate-200 text-slate-500">
              <th className="text-left font-medium py-2.5 px-5">Portfolio / Index</th>
              <th className="text-right font-medium py-2.5 px-5">After-Tax Equity</th>
              <th className="text-right font-medium py-2.5 px-5">After-Tax Return</th>
              <th className="text-right font-medium py-2.5 px-5">Pre-Tax Equity</th>
              <th className="text-right font-medium py-2.5 px-5">Strategy Spread ($)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
            {rows.map((r, idx) => (
              <tr key={r.name} className={idx === 0 ? 'bg-slate-50/40' : 'hover:bg-slate-50/60'}>
                <td className="py-3 px-5 font-sans">
                  <span className="font-semibold text-slate-900">{r.name}</span>
                  <span className="ml-2 text-slate-500">{r.role}</span>
                </td>
                <td className="py-3 px-5 text-right font-semibold text-slate-900">
                  {r.afterTax !== null ? fmtUsd(r.afterTax) : '—'}
                </td>
                <td
                  className={`py-3 px-5 text-right font-medium ${
                    r.afterTaxRet === null
                      ? 'text-slate-400'
                      : r.afterTaxRet >= 0
                        ? 'text-emerald-600'
                        : 'text-red-600'
                  }`}
                >
                  {r.afterTaxRet !== null ? fmtSignedPct(r.afterTaxRet) : '—'}
                </td>
                <td className="py-3 px-5 text-right text-slate-600">
                  {r.preTax !== null ? fmtUsd(r.preTax) : '—'}
                </td>
                <td
                  className={`py-3 px-5 text-right font-medium ${
                    idx === 0 || r.deltaVsStrat === null
                      ? 'text-slate-400'
                      : r.deltaVsStrat >= 0
                        ? 'text-emerald-600'
                        : 'text-red-600'
                  }`}
                >
                  {idx === 0 ? 'Baseline' : r.deltaVsStrat !== null ? fmtUsd(r.deltaVsStrat, true) : '—'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function OverviewTab({ accounts, activeState, isCompare }: OverviewTabProps) {
  if (isCompare && accounts.length >= 2) {
    return (
      <div className="space-y-6">
        <EquityChart
          series={accounts.map((acct) => ({
            id: getAccountKey(acct),
            label: formatAccountLabel(acct),
            curve: acct.equity_curve,
          }))}
        />
        <AccountComparisonTable accounts={accounts} />
      </div>
    );
  }

  const s = activeState.summary;
  const profitPositive = s.total_profit_usd >= 0;
  const { stockCount, sweepCount } = getPositionCounts(activeState);
  const closedCount = s.closed_trades_count ?? s.total_trades;
  const openCount = s.open_positions_count ?? stockCount;
  const totalTradesDisplay =
    s.realized_wins !== undefined || s.open_positions_count !== undefined
      ? `${closedCount} closed, ${openCount} open`
      : `${closedCount} closed`;

  return (
    <div className="space-y-6">
      {/* 4-column KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Portfolio Balance</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
            {fmtUsd(s.total_equity)}
          </p>
          <p className={`mt-1.5 text-xs font-mono tabular-nums ${profitPositive ? 'text-emerald-600' : 'text-red-600'}`}>
            {fmtUsd(s.total_profit_usd, true)} ({fmtSignedPct(s.total_return_pct)} net)
          </p>
          <p className="mt-2 text-xs text-slate-500 font-mono tabular-nums">
            Cash {fmtUsd(s.cash)} · Invested {fmtUsd(s.invested_value)}
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Win Rate &amp; Risk-Reward</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
            {s.win_rate_pct.toFixed(1)}%
          </p>
          <p className="mt-1.5 text-xs font-mono tabular-nums text-slate-700">
            {s.wins}W / {s.losses}L ({totalTradesDisplay}) · PF {s.profit_factor.toFixed(2)}
          </p>
          <p className="mt-2 text-xs text-slate-500 font-mono tabular-nums">
            R:R {s.payoff_ratio > 0 ? `${s.payoff_ratio.toFixed(2)}x` : '—'} · Avg {s.avg_r_multiple >= 0 ? '+' : ''}{s.avg_r_multiple.toFixed(2)}R
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Risk-Adjusted &amp; Drawdown</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
            {s.sharpe_ratio.toFixed(2)} <span className="text-xs font-normal text-slate-500">Sharpe</span>
          </p>
          <p className="mt-1.5 text-xs font-mono tabular-nums text-red-600">
            Max DD {s.max_drawdown_pct > 0 ? `-${s.max_drawdown_pct.toFixed(2)}% (-${fmtUsd(s.max_drawdown_usd)})` : '0.00% ($0.00)'}
          </p>
          <p className="mt-2 text-xs text-slate-500 font-mono tabular-nums">
            {s.cagr_pct !== undefined ? `CAGR ${s.cagr_pct.toFixed(2)}%` : `Avg Hold ${s.avg_duration_days.toFixed(1)}d`}
            {s.calmar_ratio !== undefined ? ` · Calmar ${s.calmar_ratio.toFixed(2)}` : ` (${s.avg_duration_bars.toFixed(1)} bars)`}
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">After-Exit-Tax &amp; Israeli Tax</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
            {s.after_exit_tax_equity !== undefined ? fmtUsd(s.after_exit_tax_equity) : fmtUsd(s.paid_tax_usd)}
          </p>
          <p className="mt-1.5 text-xs font-mono tabular-nums text-slate-700">
            Paid {fmtUsd(s.paid_tax_usd)} ({fmtIls(s.paid_tax_ils)})
          </p>
          <p className="mt-2 text-xs text-amber-700 font-mono tabular-nums">
            Loss Carryforward {fmtIls(s.active_loss_carryforward_ils)}
          </p>
        </div>
      </div>

      {/* Equity Curve & Drawdown Chart */}
      <EquityChart
        series={[
          {
            id: getAccountKey(activeState),
            label: formatAccountLabel(activeState),
            curve: activeState.equity_curve,
          },
        ]}
      />

      {/* SPY & QQQ Benchmark Comparison Table */}
      <BenchmarkComparisonCard state={activeState} />

      {/* Detailed Execution & Risk Breakdown Matrix */}
      <div className="bg-white border border-slate-200 rounded-xl p-5">
        <h3 className="font-display text-sm font-semibold text-slate-900">
          Execution &amp; Risk-Reward Breakdown
        </h3>
        <div className="mt-4 grid grid-cols-2 sm:grid-cols-4 gap-y-4 gap-x-6 pt-3 border-t border-slate-100">
          <div>
            <p className="text-xs text-slate-500">Average Win</p>
            <p className="mt-1 font-mono text-sm font-semibold text-emerald-600 tabular-nums">
              {fmtUsd(s.avg_win_usd, true)}
            </p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Average Loss</p>
            <p className="mt-1 font-mono text-sm font-semibold text-red-600 tabular-nums">
              {fmtUsd(s.avg_loss_usd, true)}
            </p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Current Drawdown</p>
            <p className="mt-1 font-mono text-sm font-semibold text-slate-900 tabular-nums">
              {s.current_drawdown_pct > 0 ? `-${s.current_drawdown_pct.toFixed(2)}%` : '0.00%'} ({fmtUsd(s.current_drawdown_usd)})
            </p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Avg Trade Duration</p>
            <p className="mt-1 font-mono text-sm font-semibold text-slate-900 tabular-nums">
              {s.avg_duration_days.toFixed(1)}d ({s.avg_duration_bars.toFixed(1)} bars)
            </p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Realized P&amp;L</p>
            <p className={`mt-1 font-mono text-sm font-semibold tabular-nums ${(s.realized_pnl_usd ?? 0) >= 0 ? 'text-emerald-600' : 'text-red-600'}`}>
              {s.realized_pnl_usd !== undefined ? fmtUsd(s.realized_pnl_usd, true) : '—'}
            </p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Unrealized P&amp;L</p>
            <p className={`mt-1 font-mono text-sm font-semibold tabular-nums ${(s.unrealized_pnl_usd ?? 0) >= 0 ? 'text-emerald-600' : 'text-red-600'}`}>
              {s.unrealized_pnl_usd !== undefined ? fmtUsd(s.unrealized_pnl_usd, true) : '—'}
            </p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Open Slots / Commissions</p>
            <p className="mt-1 font-mono text-sm font-semibold text-slate-900 tabular-nums">
              {stockCount}/{activeState.metadata.max_positions}
              {sweepCount > 0 ? ` +${sweepCount}s` : ''} · {fmtUsd(s.total_commissions_usd)}
            </p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Slippage / Sizing Rule</p>
            <p className="mt-1 font-mono text-sm font-semibold text-slate-900 tabular-nums">
              {activeState.metadata.slippage_bps} bps ·{' '}
              {activeState.metadata.sizing_rule ?? `${activeState.metadata.risk_pct_per_trade}% Risk`}
            </p>
          </div>
        </div>
      </div>

      {/* Strategy Attribution & Diagnostics */}
      <DiagnosticsPanel state={activeState} />
    </div>
  );
}
