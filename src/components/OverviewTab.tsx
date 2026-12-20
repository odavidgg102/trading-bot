import { formatAccountLabel, getAccountKey, type PortfolioState } from '../types/portfolio';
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

function AccountComparisonTable({ accounts }: { accounts: PortfolioState[] }) {
  const metrics: Array<{ label: string; render: (st: PortfolioState) => string }> = [
    {
      label: 'Fixed Timeframe',
      render: (st) => `${st.metadata.timeframe === 'weekly' ? 'Weekly' : 'Daily'} (${st.metadata.tf_code})`,
    },
    {
      label: 'Portfolio Equity',
      render: (st) => fmtUsd(st.summary.total_equity),
    },
    {
      label: 'Total Net Profit ($ / %)',
      render: (st) =>
        `${fmtUsd(st.summary.total_profit_usd, true)} (${st.summary.total_return_pct >= 0 ? '+' : ''}${st.summary.total_return_pct.toFixed(2)}%)`,
    },
    {
      label: 'Win Rate',
      render: (st) =>
        `${st.summary.win_rate_pct.toFixed(1)}% (${st.summary.wins}W / ${st.summary.losses}L)`,
    },
    {
      label: 'Profit Factor / Avg R:R',
      render: (st) => {
        const pf = st.summary.profit_factor.toFixed(2);
        const rr =
          st.summary.payoff_ratio > 0 ? `${st.summary.payoff_ratio.toFixed(2)}x` : '—';
        return `${pf} / ${rr}`;
      },
    },
    {
      label: 'Avg R-Multiple',
      render: (st) =>
        `${st.summary.avg_r_multiple >= 0 ? '+' : ''}${st.summary.avg_r_multiple.toFixed(2)}R`,
    },
    {
      label: 'Avg Trade Duration',
      render: (st) =>
        `${st.summary.avg_duration_days.toFixed(1)}d (${st.summary.avg_duration_bars.toFixed(1)} bars)`,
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
      render: (st) =>
        `${fmtUsd(st.summary.paid_tax_usd)} (${fmtIls(st.summary.paid_tax_ils)})`,
    },
    {
      label: 'Active Open Positions',
      render: (st) => `${st.open_positions.length} / ${st.metadata.max_positions}`,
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
            {fmtUsd(s.total_profit_usd, true)} ({s.total_return_pct >= 0 ? '+' : ''}{s.total_return_pct.toFixed(2)}% net)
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
            {s.wins}W / {s.losses}L (
            {(s.open_positions_count ?? activeState.open_positions.length) > 0
              ? `${s.closed_trades_count ?? s.total_trades} closed, ${s.open_positions_count ?? activeState.open_positions.length} open`
              : `${s.closed_trades_count ?? s.total_trades} closed`}
            ) · PF {s.profit_factor.toFixed(2)}
          </p>
          <p className="mt-2 text-xs text-slate-500 font-mono tabular-nums">
            Payoff {s.payoff_ratio > 0 ? `${s.payoff_ratio.toFixed(2)}x` : '—'} · Avg {s.avg_r_multiple >= 0 ? '+' : ''}{s.avg_r_multiple.toFixed(2)}R
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Sharpe &amp; Max Drawdown</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
            {s.sharpe_ratio.toFixed(2)} <span className="text-xs font-normal text-slate-500">Sharpe</span>
          </p>
          <p className="mt-1.5 text-xs font-mono tabular-nums text-red-600">
            Max DD {s.max_drawdown_pct > 0 ? `-${s.max_drawdown_pct.toFixed(2)}% (-${fmtUsd(s.max_drawdown_usd)})` : '0.00% ($0.00)'}
          </p>
          <p className="mt-2 text-xs text-slate-500 font-mono tabular-nums">
            Avg Hold {s.avg_duration_days.toFixed(1)}d ({s.avg_duration_bars.toFixed(1)} bars)
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Israeli Capital Gains Tax (25%)</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
            {fmtUsd(s.paid_tax_usd)}
          </p>
          <p className="mt-1.5 text-xs font-mono tabular-nums text-slate-700">
            {fmtIls(s.paid_tax_ils)} cumulative paid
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

      {/* Detailed Execution & Risk Breakdown Matrix */}
      <div className="bg-white border border-slate-200 rounded-xl p-5">
        <h3 className="font-display text-sm font-semibold text-slate-900">
          Execution &amp; Risk-Reward Breakdown
        </h3>
        <div className="mt-4 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-y-4 gap-x-6 pt-3 border-t border-slate-100">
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
            <p className="text-xs text-slate-500">Open Positions</p>
            <p className="mt-1 font-mono text-sm font-semibold text-slate-900 tabular-nums">
              {activeState.open_positions.length} / {activeState.metadata.max_positions}
            </p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Commissions Paid</p>
            <p className="mt-1 font-mono text-sm font-semibold text-slate-900 tabular-nums">
              {fmtUsd(s.total_commissions_usd)}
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
    </div>
  );
}
