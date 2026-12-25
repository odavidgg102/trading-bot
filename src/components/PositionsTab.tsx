import { Fragment, useMemo, useState } from 'react';
import { ChevronDown, ChevronLeft, ChevronRight, Search } from 'lucide-react';
import type { ClosedTrade, OpenPosition, PortfolioState } from '../types/portfolio';

interface PositionsTabProps {
  state: PortfolioState;
}

type TradeFilter = 'all' | 'winners' | 'losses' | 'gap_stops' | 'dead_money' | 'sweeps';

const PAGE_SIZE = 50;

function fmtUsd(val: number, signed = false): string {
  const abs = Math.abs(val).toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  if (!signed) return `$${abs}`;
  return val >= 0 ? `+$${abs}` : `-$${abs}`;
}

export function PositionsTab({ state }: PositionsTabProps) {
  const [expandedOpen, setExpandedOpen] = useState<string | null>(null);
  const [expandedClosed, setExpandedClosed] = useState<string | null>(null);
  const [search, setSearch] = useState('');
  const [filter, setFilter] = useState<TradeFilter>('all');
  const [sortBy, setSortBy] = useState<'exit_date' | 'net_usd_gain' | 'r_multiple'>('exit_date');
  const [page, setPage] = useState(1);

  const sweepOpenCount = useMemo(
    () => state.open_positions.filter((p) => p.is_cash_sweep).length,
    [state.open_positions]
  );
  const stockOpenCount = state.open_positions.length - sweepOpenCount;

  const stockClosedCount = useMemo(
    () => state.closed_trades.filter((t) => !t.is_cash_sweep).length,
    [state.closed_trades]
  );
  const sweepClosedCount = state.closed_trades.length - stockClosedCount;

  const filteredClosed = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = state.closed_trades.filter((t) => {
      if (filter === 'sweeps') {
        if (!t.is_cash_sweep) return false;
      } else {
        // Keep cash sweep funding liquidations out of regular stock trade filters
        if (t.is_cash_sweep) return false;
        if (filter === 'winners' && t.net_usd_gain <= 0) return false;
        if (filter === 'losses' && t.net_usd_gain > 0) return false;
        if (filter === 'gap_stops' && !t.exit_reason.includes('GAP')) return false;
        if (filter === 'dead_money' && !t.exit_reason.includes('DEAD_MONEY')) return false;
      }
      if (q && !t.ticker.toLowerCase().includes(q) && !t.sector.toLowerCase().includes(q) && !t.exit_reason.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
    return [...list].sort((a, b) => {
      if (sortBy === 'net_usd_gain') return b.net_usd_gain - a.net_usd_gain;
      if (sortBy === 'r_multiple') return b.r_multiple - a.r_multiple;
      return b.exit_date.localeCompare(a.exit_date);
    });
  }, [state.closed_trades, search, filter, sortBy]);

  const totalPages = Math.max(1, Math.ceil(filteredClosed.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const pagedClosed = useMemo(
    () => filteredClosed.slice((safePage - 1) * PAGE_SIZE, safePage * PAGE_SIZE),
    [filteredClosed, safePage]
  );

  return (
    <div className="space-y-8">
      {/* Open Positions */}
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-100 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-base font-semibold text-slate-900">
              Current Open Positions ({stockOpenCount}/{state.metadata.max_positions}
              {sweepOpenCount > 0 ? ` + ${sweepOpenCount} sweep` : ''})
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Click any holding to inspect entry FX, setup context, and trailing stop history
            </p>
          </div>
          <p className="text-xs font-mono tabular-nums text-slate-600">
            Invested {fmtUsd(state.summary.invested_value)}
            {state.summary.cash_sweep_value ? ` (incl. ${fmtUsd(state.summary.cash_sweep_value)} sweep)` : ''}
            {' · '}Free Cash {fmtUsd(state.summary.cash)}
          </p>
        </div>

        {state.open_positions.length === 0 ? (
          <div className="p-8 text-center">
            <p className="text-sm font-medium text-slate-900">No open positions</p>
            <p className="mt-1 text-xs text-slate-500">
              100% in cash ({fmtUsd(state.summary.cash)}). New positions open when strategy entry criteria trigger at market close.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="bg-slate-50/70 border-b border-slate-200 text-xs text-slate-500">
                  <th className="text-left font-medium py-3 px-4">Ticker</th>
                  <th className="text-left font-medium py-3 px-4">Entry</th>
                  <th className="text-right font-medium py-3 px-4">Shares</th>
                  <th className="text-right font-medium py-3 px-4">Entry Price</th>
                  <th className="text-right font-medium py-3 px-4">Current</th>
                  <th className="text-right font-medium py-3 px-4">Initial Stop</th>
                  <th className="text-right font-medium py-3 px-4">Current Stop</th>
                  <th className="text-right font-medium py-3 px-4">Unrealized P&amp;L</th>
                  <th className="text-right font-medium py-3 px-4">Hold</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {state.open_positions.map((pos: OpenPosition) => {
                  const isSweep = Boolean(pos.is_cash_sweep);
                  const rowId = `${pos.ticker}-${isSweep ? 'sweep' : 'stock'}`;
                  const isExpanded = expandedOpen === rowId;
                  const trailed = !isSweep && pos.current_stop > pos.initial_stop;
                  const gainPos = pos.unrealized_pnl_usd >= 0;
                  const initRiskPct =
                    !isSweep && pos.initial_stop > 0 && pos.entry_price > 0
                      ? ((pos.initial_stop - pos.entry_price) / pos.entry_price) * 100
                      : null;
                  return (
                    <Fragment key={rowId}>
                      <tr
                        onClick={() => setExpandedOpen(isExpanded ? null : rowId)}
                        className={`hover:bg-slate-50/80 cursor-pointer transition-colors ${isSweep ? 'bg-slate-50/40' : ''}`}
                      >
                        <td className="py-3 px-4">
                          <div className="flex items-center gap-2">
                            {isExpanded ? (
                              <ChevronDown className="w-4 h-4 text-slate-400 shrink-0" />
                            ) : (
                              <ChevronRight className="w-4 h-4 text-slate-400 shrink-0" />
                            )}
                            <div>
                              <span className="font-mono font-semibold text-slate-900">
                                {pos.ticker}
                                {isSweep && (
                                  <span className="ml-2 text-[11px] font-medium text-sky-700">CASH SWEEP</span>
                                )}
                              </span>
                              <p className="text-xs text-slate-500">
                                {isSweep
                                  ? 'Idle Cash Sweep'
                                  : `${pos.sector}${pos.allocated_weight_pct !== undefined ? ` · ${pos.allocated_weight_pct.toFixed(1)}% wt` : ` · Conv ${pos.conviction.toFixed(0)}`}${pos.is_recovery_base ? ' · Recovery Base' : ''}`}
                              </p>
                            </div>
                          </div>
                        </td>
                        <td className="py-3 px-4 font-mono tabular-nums text-xs text-slate-600">{pos.entry_date}</td>
                        <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-900">{pos.shares}</td>
                        <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-900">${pos.entry_price.toFixed(2)}</td>
                        <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-900">${pos.current_price.toFixed(2)}</td>
                        <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-500">
                          {isSweep ? (
                            '—'
                          ) : pos.initial_stop > 0 ? (
                            <>
                              ${pos.initial_stop.toFixed(2)}
                              {initRiskPct !== null && (
                                <span className="block text-[11px] text-slate-400">{initRiskPct.toFixed(1)}%</span>
                              )}
                            </>
                          ) : (
                            'Pending'
                          )}
                        </td>
                        <td className="py-3 px-4 text-right font-mono tabular-nums">
                          {isSweep ? (
                            <span className="text-slate-400">—</span>
                          ) : (
                            <>
                              <span className={trailed ? 'text-amber-700 font-semibold' : pos.current_stop > 0 ? 'text-slate-900' : 'text-slate-500'}>
                                {pos.current_stop > 0 ? `$${pos.current_stop.toFixed(2)}` : 'Pending'}
                              </span>
                              {trailed && (
                                <span className="block text-[11px] text-slate-500">
                                  +{(pos.stop_history ?? []).length} trail{(pos.stop_history ?? []).length > 1 ? 's' : ''}
                                </span>
                              )}
                            </>
                          )}
                        </td>
                        <td className={`py-3 px-4 text-right font-mono tabular-nums font-medium ${gainPos ? 'text-emerald-600' : 'text-red-600'}`}>
                          {fmtUsd(pos.unrealized_pnl_usd, true)}
                          <span className="block text-[11px]">
                            ({pos.unrealized_pnl_pct >= 0 ? '+' : ''}{pos.unrealized_pnl_pct.toFixed(2)}%)
                          </span>
                        </td>
                        <td className="py-3 px-4 text-right font-mono tabular-nums text-xs text-slate-600">
                          {pos.bars_held} bars
                        </td>
                      </tr>

                      {isExpanded && (
                        <tr className="bg-slate-50/60">
                          <td colSpan={9} className="px-6 py-4 border-t border-slate-100">
                            <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-xs text-slate-600 mb-3">
                              <span>Entry FX: <strong className="font-mono text-slate-900">{pos.entry_fx.toFixed(4)} ILS/USD</strong></span>
                              <span>Entry Comm: <strong className="font-mono text-slate-900">${pos.entry_commission.toFixed(2)}</strong></span>
                              {!isSweep && (
                                <>
                                  <span>Base High: <strong className="font-mono text-slate-900">${pos.consol_high.toFixed(2)}</strong></span>
                                  {pos.prior_drawdown_pct !== undefined && (
                                    <span>Prior DD: <strong className="font-mono text-slate-900">-{pos.prior_drawdown_pct.toFixed(1)}%</strong></span>
                                  )}
                                  {pos.near_52w_high !== undefined && (
                                    <span>52W Ratio: <strong className="font-mono text-slate-900">{(pos.near_52w_high * 100).toFixed(1)}%</strong></span>
                                  )}
                                  {pos.rs_126_sharpe !== undefined && (
                                    <span>RS 126d Sharpe: <strong className="font-mono text-slate-900">{pos.rs_126_sharpe.toFixed(2)}</strong></span>
                                  )}
                                  {pos.excess_ret_126_pct !== undefined && (
                                    <span>Excess 126d: <strong className="font-mono text-slate-900">{pos.excess_ret_126_pct >= 0 ? '+' : ''}{pos.excess_ret_126_pct.toFixed(1)}%</strong></span>
                                  )}
                                  {pos.accum_ratio !== undefined && (
                                    <span>Accum Ratio: <strong className="font-mono text-slate-900">{pos.accum_ratio.toFixed(2)}x</strong></span>
                                  )}
                                  {pos.trough_age !== undefined && (
                                    <span>Trough Age: <strong className="font-mono text-slate-900">{pos.trough_age}b</strong></span>
                                  )}
                                  {pos.pattern_type && (
                                    <span>Pattern: <strong className="font-mono text-slate-900">{pos.pattern_type}</strong></span>
                                  )}
                                </>
                              )}
                            </div>
                            {!isSweep && (pos.f_score !== undefined || pos.rev_growth_pct !== undefined || pos.share_dilution_pct !== undefined || pos.fund_filed_date) && (
                              <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-xs text-slate-600 mb-3 pt-2.5 border-t border-slate-200/70">
                                <span className="font-semibold text-slate-800">SEC Fundamentals</span>
                                {pos.f_score !== undefined && (
                                  <span>
                                    Piotroski F-Score: <strong className="font-mono text-slate-900">{pos.f_score}{pos.f_available !== undefined ? `/${pos.f_available}` : ''}</strong>
                                  </span>
                                )}
                                {pos.rev_growth_pct !== undefined && (
                                  <span>
                                    Rev Growth: <strong className={`font-mono ${pos.rev_growth_pct >= 0 ? 'text-emerald-700' : 'text-red-700'}`}>{pos.rev_growth_pct >= 0 ? '+' : ''}{pos.rev_growth_pct.toFixed(1)}%</strong>
                                  </span>
                                )}
                                {pos.gross_profitability !== undefined && (
                                  <span>
                                    Gross Prof: <strong className="font-mono text-slate-900">{(pos.gross_profitability * 100).toFixed(1)}%</strong>
                                  </span>
                                )}
                                {pos.share_dilution_pct !== undefined && (
                                  <span>
                                    Share Dilution: <strong className={`font-mono ${pos.share_dilution_pct <= 0 ? 'text-emerald-700' : 'text-amber-700'}`}>{pos.share_dilution_pct >= 0 ? '+' : ''}{pos.share_dilution_pct.toFixed(1)}%</strong>
                                  </span>
                                )}
                                {pos.fund_filed_date && (
                                  <span>
                                    Filed: <strong className="font-mono text-slate-900">{pos.fund_filed_date}</strong>
                                  </span>
                                )}
                              </div>
                            )}
                            <p className="text-xs font-semibold text-slate-800 mb-2">
                              Trailing Stop History
                            </p>
                            {isSweep ? (
                              <p className="text-xs text-slate-500">
                                Idle cash sweep holding in QQQ; liquidated automatically when a new stock breakout entry needs funding.
                              </p>
                            ) : (pos.stop_history ?? []).length === 0 ? (
                              <p className="text-xs text-slate-500">
                                {pos.initial_stop > 0
                                  ? `Protected by initial protective stop ($${pos.initial_stop.toFixed(2)}). No trailing adjustment logged since ${pos.last_range_end_date}.`
                                  : 'No trailing stop armed yet (strategy exit rules active).'}
                              </p>
                            ) : (
                              <div className="space-y-2">
                                {(pos.stop_history ?? []).map((s, idx) => (
                                  <div
                                    key={idx}
                                    className="bg-white border border-slate-200 rounded-lg px-4 py-2.5 flex flex-wrap items-center justify-between gap-4 text-xs"
                                  >
                                    <span className="font-mono text-slate-900">
                                      {s.date} · Stop moved <span className="text-slate-500">${s.old_stop.toFixed(2)}</span> →{' '}
                                      <strong className="text-amber-700">${s.new_stop.toFixed(2)}</strong>
                                    </span>
                                    <span className="font-mono text-slate-500">
                                      {s.range_start && s.range_end && s.range_bottom !== undefined && s.range_top !== undefined
                                        ? `Base ${s.range_start}..${s.range_end} · Box $${s.range_bottom.toFixed(2)}–$${s.range_top.toFixed(2)} · Drift ${s.drift?.toFixed(2) ?? '—'} · Contain ${s.containment !== null && s.containment !== undefined ? `${(s.containment * 100).toFixed(0)}%` : '—'}`
                                        : (s.reason ?? 'Trailing stop updated')}
                                    </span>
                                  </div>
                                ))}
                              </div>
                            )}
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Closed Trades */}
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-100 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-base font-semibold text-slate-900">
              {filter === 'sweeps'
                ? `Cash Sweep Liquidations (${filteredClosed.length} of ${sweepClosedCount})`
                : `Closed Trades Ledger (${filteredClosed.length} of ${stockClosedCount})`}
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Includes commissions, slippage, gap-down stop fills, dead-money exits, and Israeli tax impact
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setPage(1);
                }}
                placeholder="Filter ticker, sector, trigger"
                aria-label="Filter closed trades"
                className="pl-8 pr-3 py-1.5 text-xs border border-slate-200 rounded-lg bg-white text-slate-900 placeholder:text-slate-400 focus:outline-none focus:border-slate-400"
              />
            </div>

            <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg">
              {(
                [
                  ['all', 'All'],
                  ['winners', 'Winners'],
                  ['losses', 'Losses'],
                  ['gap_stops', 'Gap Stops'],
                  ['dead_money', 'Dead Money'],
                  ...(sweepClosedCount > 0 ? [['sweeps', `Sweeps (${sweepClosedCount})`] as const] : []),
                ] as Array<readonly [TradeFilter, string]>
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => {
                    setFilter(id);
                    setPage(1);
                  }}
                  className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                    filter === id ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            <select
              value={sortBy}
              onChange={(e) => {
                setSortBy(e.target.value as 'exit_date' | 'net_usd_gain' | 'r_multiple');
                setPage(1);
              }}
              aria-label="Sort closed trades"
              className="px-2.5 py-1.5 text-xs border border-slate-200 rounded-lg bg-white text-slate-700"
            >
              <option value="exit_date">Sort: Exit Date</option>
              <option value="net_usd_gain">Sort: Net Profit $</option>
              <option value="r_multiple">Sort: R-Multiple</option>
            </select>
          </div>
        </div>

        {pagedClosed.length === 0 ? (
          <div className="p-8 text-center">
            <p className="text-sm font-medium text-slate-900">No closed trades match this filter</p>
            <p className="mt-1 text-xs text-slate-500">Adjust the search query or outcome filter above.</p>
          </div>
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="bg-slate-50/70 border-b border-slate-200 text-xs text-slate-500">
                    <th className="text-left font-medium py-3 px-4">Ticker</th>
                    <th className="text-left font-medium py-3 px-4">Entry → Exit</th>
                    <th className="text-right font-medium py-3 px-4">Shares</th>
                    <th className="text-right font-medium py-3 px-4">Entry / Exit</th>
                    <th className="text-left font-medium py-3 px-4">Exit Trigger</th>
                    <th className="text-right font-medium py-3 px-4">Net P&amp;L</th>
                    <th className="text-right font-medium py-3 px-4">R-Mult</th>
                    <th className="text-right font-medium py-3 px-4">Tax ($ / ₪)</th>
                    <th className="text-right font-medium py-3 px-4">Hold</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {pagedClosed.map((t: ClosedTrade, idx: number) => {
                    const rowKey = `${t.ticker}-${t.entry_date}-${t.exit_date}-${idx}`;
                    const isExp = expandedClosed === rowKey;
                    const win = t.net_usd_gain > 0;
                    const isGap = t.exit_reason.includes('GAP');
                    const isDeadMoney = t.exit_reason.includes('DEAD_MONEY');
                    const isPeriodClose = t.exit_reason === 'TEST_PERIOD_CLOSE';
                    return (
                      <Fragment key={rowKey}>
                        <tr
                          onClick={() => setExpandedClosed(isExp ? null : rowKey)}
                          className="hover:bg-slate-50/80 cursor-pointer transition-colors"
                        >
                          <td className="py-3 px-4">
                            <div className="flex items-center gap-2">
                              {isExp ? (
                                <ChevronDown className="w-4 h-4 text-slate-400 shrink-0" />
                              ) : (
                                <ChevronRight className="w-4 h-4 text-slate-400 shrink-0" />
                              )}
                              <div>
                                <span className="font-mono font-semibold text-slate-900">{t.ticker}</span>
                                <span className="block text-xs text-slate-500">{t.sector}</span>
                              </div>
                            </div>
                          </td>
                          <td className="py-3 px-4 font-mono tabular-nums text-xs text-slate-600">
                            {t.entry_date} → {t.exit_date}
                          </td>
                          <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-900">{t.shares}</td>
                          <td className="py-3 px-4 text-right font-mono tabular-nums text-xs text-slate-900">
                            ${t.entry_price.toFixed(2)} → ${t.exit_price.toFixed(2)}
                          </td>
                          <td className="py-3 px-4 text-xs font-mono">
                            <span
                              className={
                                isGap
                                  ? 'text-red-600 font-medium'
                                  : isDeadMoney
                                    ? 'text-amber-700 font-medium'
                                    : isPeriodClose
                                      ? 'text-indigo-600 font-medium'
                                      : 'text-slate-700'
                              }
                            >
                              {t.exit_reason}
                            </span>
                          </td>
                          <td className={`py-3 px-4 text-right font-mono tabular-nums font-medium ${win ? 'text-emerald-600' : 'text-red-600'}`}>
                            {fmtUsd(t.net_usd_gain, true)}
                          </td>
                          <td className={`py-3 px-4 text-right font-mono tabular-nums ${t.r_multiple >= 0 ? 'text-emerald-600' : 'text-red-600'}`}>
                            {t.is_cash_sweep ? '—' : `${t.r_multiple >= 0 ? '+' : ''}${t.r_multiple.toFixed(2)}R`}
                          </td>
                          <td className="py-3 px-4 text-right font-mono tabular-nums text-xs text-slate-700">
                            {t.tax_delta_usd >= 0 ? `$${t.tax_delta_usd.toFixed(2)}` : `-$${Math.abs(t.tax_delta_usd).toFixed(2)}`}
                            <span className="block text-slate-500">₪{t.tax_delta_ils.toFixed(2)}</span>
                          </td>
                          <td className="py-3 px-4 text-right font-mono tabular-nums text-xs text-slate-600">
                            {t.duration_days}d ({t.duration_bars}b)
                          </td>
                        </tr>

                        {isExp && (
                          <tr className="bg-slate-50/60">
                            <td colSpan={9} className="px-6 py-4 border-t border-slate-100 text-xs text-slate-600">
                              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                                <div>
                                  <p className="font-semibold text-slate-800 mb-1">Order &amp; Stop Mechanics</p>
                                  <p className="font-mono">
                                    Initial Stop: {t.initial_stop > 0 ? `$${t.initial_stop.toFixed(2)}` : '—'} · Final Stop: {t.final_stop > 0 ? `$${t.final_stop.toFixed(2)}` : '—'}
                                  </p>
                                  <p className="font-mono mt-0.5">
                                    Commissions: ${t.entry_commission.toFixed(2)} buy + ${t.exit_commission.toFixed(2)} sell
                                  </p>
                                </div>
                                <div>
                                  <p className="font-semibold text-slate-800 mb-1">BOI FX &amp; Mozes Tax Breakdown</p>
                                  <p className="font-mono">
                                    FX: {t.entry_fx.toFixed(4)} → {t.exit_fx.toFixed(4)} ILS/USD
                                  </p>
                                  <p className="font-mono mt-0.5">
                                    Nominal ILS: ₪{t.nominal_ils_gain.toLocaleString('en-US', { minimumFractionDigits: 2 })} · Real Taxable: ₪{t.real_gain_ils.toLocaleString('en-US', { minimumFractionDigits: 2 })}
                                  </p>
                                </div>
                                <div>
                                  <p className="font-semibold text-slate-800 mb-1">Stop Ratchets ({(t.stop_history ?? []).length})</p>
                                  {(t.stop_history ?? []).length === 0 ? (
                                    <p className="text-slate-500">Exited without any trailing stop ratchets.</p>
                                  ) : (
                                    (t.stop_history ?? []).map((r, rIdx) => (
                                      <p key={rIdx} className="font-mono">
                                        {r.date}: ${r.old_stop.toFixed(2)} → ${r.new_stop.toFixed(2)}{' '}
                                        {r.range_start && r.range_end
                                          ? `(${r.range_start}..${r.range_end})`
                                          : r.reason
                                            ? `(${r.reason})`
                                            : ''}
                                      </p>
                                    ))
                                  )}
                                </div>
                              </div>
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {totalPages > 1 && (
              <div className="px-5 py-3 border-t border-slate-100 flex items-center justify-between gap-4 text-xs text-slate-600">
                <span className="font-mono tabular-nums">
                  Showing {(safePage - 1) * PAGE_SIZE + 1}–{Math.min(safePage * PAGE_SIZE, filteredClosed.length)} of {filteredClosed.length}
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={safePage <= 1}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                    className="px-2.5 py-1 border border-slate-200 rounded-md hover:bg-slate-50 disabled:opacity-40 disabled:cursor-not-allowed inline-flex items-center gap-1 cursor-pointer"
                  >
                    <ChevronLeft className="w-3.5 h-3.5" />
                    Prev
                  </button>
                  <span className="font-mono tabular-nums px-1">
                    {safePage} / {totalPages}
                  </span>
                  <button
                    type="button"
                    disabled={safePage >= totalPages}
                    onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                    className="px-2.5 py-1 border border-slate-200 rounded-md hover:bg-slate-50 disabled:opacity-40 disabled:cursor-not-allowed inline-flex items-center gap-1 cursor-pointer"
                  >
                    Next
                    <ChevronRight className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            )}
          </>
        )}
      </section>
    </div>
  );
}
