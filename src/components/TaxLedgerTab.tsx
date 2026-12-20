import type { ClosedTrade, PortfolioState } from '../types/portfolio';

interface TaxLedgerTabProps {
  state: PortfolioState;
}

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
        <div className="px-5 py-4 border-b border-slate-100">
          <h2 className="font-display text-base font-semibold text-slate-900">
            Per-Trade Tax Audit Ledger ({state.closed_trades.length} Realizations)
          </h2>
        </div>

        {state.closed_trades.length === 0 ? (
          <div className="p-8 text-center">
            <p className="text-sm font-medium text-slate-900">No realized trades yet</p>
            <p className="mt-1 text-xs text-slate-500">
              Tax realizations are logged whenever an open position hits its initial or trailing stop.
            </p>
          </div>
        ) : (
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
                {state.closed_trades.map((t: ClosedTrade, i: number) => {
                  const hasGain = t.real_gain_ils > 0;
                  const hasLoss = t.deductible_loss_ils > 0;
                  return (
                    <tr key={`${t.ticker}-${t.exit_date}-${i}`} className="hover:bg-slate-50/70">
                      <td className="py-3 px-4 font-sans">
                        <span className="font-mono font-semibold text-slate-900">{t.ticker}</span>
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
        )}
      </div>
    </div>
  );
}
