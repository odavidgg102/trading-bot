import { useMemo, useState } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import type { ClosedTrade, PortfolioState } from '../types/portfolio';

interface TaxLedgerTabProps {
  state: PortfolioState;
}

const PAGE_SIZE = 50;

function fmtIls(val: number, signed = false): string {
  const abs = Math.abs(val).toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  if (!signed) return `₪${abs}`;
  return val >= 0 ? `+₪${abs}` : `-₪${abs}`;
}

export function TaxLedgerTab({ state }: TaxLedgerTabProps) {
  const tl = state.tax_ledger;
  const [selectedYear, setSelectedYear] = useState<string>('all');
  const [includeSweeps, setIncludeSweeps] = useState(true);
  const [page, setPage] = useState(1);

  const availableYears = useMemo(() => {
    const yrs = new Set<number>();
    for (const t of state.closed_trades) {
      if (t.tax_year > 0) yrs.add(t.tax_year);
    }
    return Array.from(yrs).sort((a, b) => b - a);
  }, [state.closed_trades]);

  const filteredTrades = useMemo(() => {
    return [...state.closed_trades]
      .filter((t) => {
        if (!includeSweeps && t.is_cash_sweep) return false;
        if (selectedYear !== 'all' && String(t.tax_year) !== selectedYear) return false;
        return true;
      })
      .sort((a, b) => b.exit_date.localeCompare(a.exit_date));
  }, [state.closed_trades, includeSweeps, selectedYear]);

  const totalPages = Math.max(1, Math.ceil(filteredTrades.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const pagedTrades = useMemo(
    () => filteredTrades.slice((safePage - 1) * PAGE_SIZE, safePage * PAGE_SIZE),
    [filteredTrades, safePage]
  );

  const yearlyRows = useMemo(() => {
    const hist = [...(tl.yearly_history ?? [])].sort((a, b) => b.year - a.year);
    return hist;
  }, [tl.yearly_history]);

  const yearlyTotals = useMemo(() => {
    return yearlyRows.reduce(
      (acc, r) => ({
        real_gains_ils: acc.real_gains_ils + r.real_gains_ils,
        deductible_losses_ils: acc.deductible_losses_ils + r.deductible_losses_ils,
        prior_carryforward_used_ils: acc.prior_carryforward_used_ils + r.prior_carryforward_used_ils,
        tax_paid_ils: acc.tax_paid_ils + r.tax_paid_ils,
      }),
      {
        real_gains_ils: 0,
        deductible_losses_ils: 0,
        prior_carryforward_used_ils: 0,
        tax_paid_ils: 0,
      }
    );
  }, [yearlyRows]);

  const sweepCount = useMemo(
    () => state.closed_trades.filter((t) => t.is_cash_sweep).length,
    [state.closed_trades]
  );

  return (
    <div className="space-y-6">
      {/* 4-column Israeli Tax Summary */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Cumulative Paid Tax</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
            {fmtIls(tl.cumulative_tax_paid_ils)}
          </p>
          <p className="mt-1.5 text-xs font-mono text-slate-600 tabular-nums">
            ${tl.cumulative_tax_paid_usd.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })} USD deducted
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">YTD Real Gains ({tl.current_tax_year ?? '—'})</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-emerald-600 tabular-nums">
            {fmtIls(tl.ytd_real_gains_ils)}
          </p>
          <p className="mt-1.5 text-xs text-slate-500">
            Mozes-adjusted real ILS appreciation
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">YTD Deductible Losses</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-red-600 tabular-nums">
            {fmtIls(tl.ytd_deductible_losses_ils)}
          </p>
          <p className="mt-1.5 text-xs text-slate-500">
            Section 92 intra-year offset eligible
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Active Loss Carryforward</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-amber-700 tabular-nums">
            {fmtIls(tl.active_loss_carryforward_ils)}
          </p>
          <p className="mt-1.5 text-xs text-slate-500">
            Carries forward indefinitely (no carryback)
          </p>
        </div>
      </div>

      {/* Annual Tax History (Section 92) */}
      {yearlyRows.length > 0 && (
        <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-100 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-display text-base font-semibold text-slate-900">
                Annual Tax History (Section 92 Netting)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Closed calendar tax years finalized at {(tl.tax_rate * 100).toFixed(0)}% statutory real capital gains rate
              </p>
            </div>
            <p className="text-xs font-mono tabular-nums text-slate-500">
              {yearlyRows[yearlyRows.length - 1].year}–{yearlyRows[0].year} ({yearlyRows.length} years)
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="bg-slate-50/70 border-b border-slate-200 text-slate-500">
                  <th className="text-left font-medium py-3 px-4">Tax Year</th>
                  <th className="text-right font-medium py-3 px-4">Real Gains (₪)</th>
                  <th className="text-right font-medium py-3 px-4">Deductible Losses (₪)</th>
                  <th className="text-right font-medium py-3 px-4">Prior CF Used (₪)</th>
                  <th className="text-right font-medium py-3 px-4">Tax Paid (₪)</th>
                  <th className="text-right font-medium py-3 px-4">Ending CF (₪)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {yearlyRows.map((row) => (
                  <tr key={row.year} className="hover:bg-slate-50/70">
                    <td className="py-2.5 px-4 font-semibold text-slate-900">{row.year}</td>
                    <td className="py-2.5 px-4 text-right text-emerald-600">{fmtIls(row.real_gains_ils)}</td>
                    <td className="py-2.5 px-4 text-right text-red-600">{fmtIls(row.deductible_losses_ils)}</td>
                    <td className="py-2.5 px-4 text-right text-amber-700">
                      {row.prior_carryforward_used_ils > 0 ? fmtIls(row.prior_carryforward_used_ils) : '—'}
                    </td>
                    <td className="py-2.5 px-4 text-right font-semibold text-slate-900">
                      {row.tax_paid_ils > 0 ? fmtIls(row.tax_paid_ils) : '—'}
                    </td>
                    <td className="py-2.5 px-4 text-right text-slate-600">
                      {row.ending_carryforward_ils > 0 ? fmtIls(row.ending_carryforward_ils) : '—'}
                    </td>
                  </tr>
                ))}
                <tr className="bg-slate-50/80 font-semibold border-t border-slate-200">
                  <td className="py-2.5 px-4 font-sans text-slate-700">Finalized Total</td>
                  <td className="py-2.5 px-4 text-right text-emerald-700">{fmtIls(yearlyTotals.real_gains_ils)}</td>
                  <td className="py-2.5 px-4 text-right text-red-700">{fmtIls(yearlyTotals.deductible_losses_ils)}</td>
                  <td className="py-2.5 px-4 text-right text-amber-800">{fmtIls(yearlyTotals.prior_carryforward_used_ils)}</td>
                  <td className="py-2.5 px-4 text-right text-slate-900">{fmtIls(yearlyTotals.tax_paid_ils)}</td>
                  <td className="py-2.5 px-4 text-right text-slate-500">—</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Methodology Summary */}
      <div className="bg-white border border-slate-200 rounded-xl p-5">
        <h2 className="font-display text-sm font-semibold text-slate-900">
          Israeli Capital Gains Tax Methodology (Sections 91–92 &amp; Mozes Precedent)
        </h2>
        <div className="mt-3 grid grid-cols-1 md:grid-cols-3 gap-5 text-xs text-slate-600 leading-relaxed pt-3 border-t border-slate-100">
          <div>
            <p className="font-semibold text-slate-800">1. Bank of Israel USD/ILS FX &amp; Commissions</p>
            <p className="mt-1">
              Every buy and sell converts cost basis and net proceeds to Israeli Shekels using official Bank of Israel representative rates on the execution date, deducting both buy and sell brokerage commissions.
            </p>
          </div>
          <div>
            <p className="font-semibold text-slate-800">2. Mozes Real-Gain Separation</p>
            <p className="mt-1">
              Pure currency swings are neutralized: artificial ILS losses when a stock gained in USD cannot be claimed as tax shields, and artificial ILS gains when a stock lost in USD are not taxed. Real gain is capped at <code className="font-mono text-slate-800">min(nominal ILS, USD gain × exit FX)</code>.
            </p>
          </div>
          <div>
            <p className="font-semibold text-slate-800">3. Section 92 Netting &amp; 25% Rate</p>
            <p className="mt-1">
              Realized losses offset realized gains within the same calendar tax year (adjusting YTD tax accrued at foreign brokers) and roll forward indefinitely to offset future capital gains at the statutory 25% rate.
            </p>
          </div>
        </div>
      </div>

      {/* Per-Trade Tax Audit Table */}
      <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-100 flex flex-wrap items-center justify-between gap-4">
          <h2 className="font-display text-base font-semibold text-slate-900">
            Per-Trade Tax Audit Ledger ({filteredTrades.length} Realizations)
          </h2>

          <div className="flex flex-wrap items-center gap-3">
            {sweepCount > 0 && (
              <label className="inline-flex items-center gap-2 text-xs text-slate-600 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={includeSweeps}
                  onChange={(e) => {
                    setIncludeSweeps(e.target.checked);
                    setPage(1);
                  }}
                  className="rounded border-slate-300 text-slate-900 focus:ring-slate-900"
                />
                Include cash sweeps ({sweepCount})
              </label>
            )}

            <select
              value={selectedYear}
              onChange={(e) => {
                setSelectedYear(e.target.value);
                setPage(1);
              }}
              aria-label="Filter tax ledger by year"
              className="px-2.5 py-1.5 text-xs border border-slate-200 rounded-lg bg-white text-slate-700 font-mono"
            >
              <option value="all">All Tax Years</option>
              {availableYears.map((yr) => (
                <option key={yr} value={String(yr)}>
                  {yr}
                </option>
              ))}
            </select>
          </div>
        </div>

        {pagedTrades.length === 0 ? (
          <div className="p-8 text-center">
            <p className="text-sm font-medium text-slate-900">No realized trades match this filter</p>
            <p className="mt-1 text-xs text-slate-500">
              Select another tax year or toggle cash sweep realizations above.
            </p>
          </div>
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="bg-slate-50/70 border-b border-slate-200 text-slate-500">
                    <th className="text-left font-medium py-3 px-4">Ticker / Exit</th>
                    <th className="text-right font-medium py-3 px-4">Net USD Gain</th>
                    <th className="text-right font-medium py-3 px-4">Entry → Exit FX</th>
                    <th className="text-right font-medium py-3 px-4">Nominal ILS</th>
                    <th className="text-right font-medium py-3 px-4">FX Component</th>
                    <th className="text-right font-medium py-3 px-4">Real Gain / Loss</th>
                    <th className="text-right font-medium py-3 px-4">Loss Offset</th>
                    <th className="text-right font-medium py-3 px-4">Tax Delta (₪)</th>
                    <th className="text-right font-medium py-3 px-4">Tax Delta ($)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {pagedTrades.map((t: ClosedTrade, i: number) => {
                    const hasGain = t.real_gain_ils > 0;
                    const hasLoss = t.deductible_loss_ils > 0;
                    return (
                      <tr key={`${t.ticker}-${t.exit_date}-${i}`} className="hover:bg-slate-50/70">
                        <td className="py-3 px-4 font-sans">
                          <span className="font-mono font-semibold text-slate-900">
                            {t.ticker}
                            {t.is_cash_sweep && (
                              <span className="ml-1.5 text-[10px] font-medium text-sky-700">SWEEP</span>
                            )}
                          </span>
                          <span className="block text-[11px] font-mono text-slate-500">{t.exit_date}</span>
                        </td>
                        <td className={`py-3 px-4 text-right ${t.net_usd_gain >= 0 ? 'text-emerald-600' : 'text-red-600'}`}>
                          {t.net_usd_gain >= 0 ? `+$${t.net_usd_gain.toFixed(2)}` : `-$${Math.abs(t.net_usd_gain).toFixed(2)}`}
                        </td>
                        <td className="py-3 px-4 text-right text-slate-700">
                          {t.entry_fx.toFixed(3)} → {t.exit_fx.toFixed(3)}
                        </td>
                        <td className="py-3 px-4 text-right text-slate-900">
                          {fmtIls(t.nominal_ils_gain, true)}
                        </td>
                        <td className="py-3 px-4 text-right text-slate-500">
                          {fmtIls(t.fx_component_ils, true)}
                        </td>
                        <td className={`py-3 px-4 text-right font-medium ${hasGain ? 'text-emerald-600' : hasLoss ? 'text-red-600' : 'text-slate-500'}`}>
                          {hasGain
                            ? fmtIls(t.real_gain_ils, true)
                            : hasLoss
                              ? fmtIls(-t.deductible_loss_ils, true)
                              : '₪0.00'}
                        </td>
                        <td className="py-3 px-4 text-right text-amber-700">
                          {t.loss_offset_applied_ils > 0 ? fmtIls(t.loss_offset_applied_ils) : '—'}
                        </td>
                        <td className={`py-3 px-4 text-right font-semibold ${t.tax_delta_ils > 0 ? 'text-red-600' : t.tax_delta_ils < 0 ? 'text-emerald-600' : 'text-slate-500'}`}>
                          {fmtIls(t.tax_delta_ils, true)}
                        </td>
                        <td className="py-3 px-4 text-right text-slate-700">
                          {t.tax_delta_usd >= 0 ? `$${t.tax_delta_usd.toFixed(2)}` : `-$${Math.abs(t.tax_delta_usd).toFixed(2)}`}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {totalPages > 1 && (
              <div className="px-5 py-3 border-t border-slate-100 flex items-center justify-between gap-4 text-xs text-slate-600">
                <span className="font-mono tabular-nums">
                  Showing {(safePage - 1) * PAGE_SIZE + 1}–{Math.min(safePage * PAGE_SIZE, filteredTrades.length)} of {filteredTrades.length}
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
      </div>
    </div>
  );
}
