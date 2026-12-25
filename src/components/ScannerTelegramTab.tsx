import { useState } from 'react';
import { Check, Copy } from 'lucide-react';
import type { PortfolioState } from '../types/portfolio';

interface ScannerTelegramTabProps {
  state: PortfolioState;
}

const AUDIT_ITEMS = [
  {
    title: '01. Per-Strategy Single Timeframe Isolation',
    detail:
      'Every registered BaseStrategy subclass declares a single fixed timeframe ("daily" or "weekly") and raises an error if invoked on an incompatible timeframe.',
  },
  {
    title: '02. Simultaneous Separate-Account Execution',
    detail:
      'All registered strategies run concurrently via --all inside isolated $100,000 USD accounts under data/accounts/<strategy>/portfolio_state.json with independent cash, stops, and Israeli tax ledgers.',
  },
  {
    title: '03. Strict Live Universe & Keyless Point-in-Time History',
    detail:
      'Live runs enforce strict Finviz + NASDAQ/NYSE validation (zero silent fallback). Historical tests load keyless point-in-time US equity listings via GitHub & FINRA Reg SHO.',
  },
  {
    title: '04. Holiday, Duplicate-Session & Real-Market Execution Guards',
    detail:
      'Each account checks US market completion against SPY, blocks duplicate processing via last_processed_date, and enforces slippage, commissions, halts, and overnight gap-down fills.',
  },
];

export function ScannerTelegramTab({ state }: ScannerTelegramTabProps) {
  const [copiedCmd, setCopiedCmd] = useState<string | null>(null);
  const [copiedTelegram, setCopiedTelegram] = useState(false);

  const candidates = state.last_run_report?.top_candidates ?? [];
  const stopRatchets = state.last_run_report?.stop_ratchets ?? [];
  const telegramText =
    state.last_run_report?.telegram_text ||
    'No Telegram report recorded in this state snapshot yet. Run the bot or load the sample simulation.';

  const cliCommands = [
    {
      label: 'Run All Registered Strategies Simultaneously (Live / Scheduled)',
      cmd: 'python bot/portfolio_bot.py --all --enforce-israel-schedule',
    },
    {
      label: 'Single Historical Date Across All Strategies (Dry Run -> data/accounts/<strategy>/test_*.json)',
      cmd: 'python bot/portfolio_bot.py --all --as-of-date 2026-11-20 --dry-run',
    },
    {
      label: 'Multi-Month Replay Across All Strategies (Dry Run -> data/accounts/<strategy>/test_sim_*.json)',
      cmd: 'python bot/portfolio_bot.py --all --sim-start 2026-08-01 --sim-end 2026-12-11 --dry-run',
    },
  ];

  const copyText = (key: string, text: string) => {
    void navigator.clipboard.writeText(text);
    setCopiedCmd(key);
    setTimeout(() => setCopiedCmd(null), 1500);
  };

  return (
    <div className="space-y-6">
      {/* Architecture & Execution Audit */}
      <section className="bg-white border border-slate-200 rounded-xl p-5">
        <h2 className="font-display text-base font-semibold text-slate-900">
          Multi-Strategy Engine &amp; Execution Audit
        </h2>
        <p className="text-xs text-slate-500 mt-0.5">
          Independent per-strategy $100,000 paper-trading accounts executing concurrently on their own fixed timeframes
        </p>

        <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-4 pt-4 border-t border-slate-100">
          {AUDIT_ITEMS.map((item) => (
            <div key={item.title} className="border border-slate-200 rounded-lg p-4 bg-slate-50/40">
              <h3 className="font-display text-sm font-semibold text-slate-900">{item.title}</h3>
              <p className="mt-1.5 text-xs text-slate-600 leading-relaxed">{item.detail}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Latest Session Activity (Stop Ratchets) */}
      {stopRatchets.length > 0 && (
        <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-100">
            <h2 className="font-display text-base font-semibold text-slate-900">
              Latest Session Stop Activity ({stopRatchets.length})
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Session {state.last_run_report?.session_date ?? 'N/A'} · Trailing stop adjustments logged at close
            </p>
          </div>
          <div className="divide-y divide-slate-100">
            {stopRatchets.map((r, idx) => (
              <div
                key={`${r.ticker ?? 'pos'}-${r.date}-${idx}`}
                className="px-5 py-3 flex flex-wrap items-center justify-between gap-4 text-xs hover:bg-slate-50/70"
              >
                <span className="font-mono tabular-nums text-slate-900">
                  <strong className="font-semibold">{r.ticker ?? 'POSITION'}</strong>
                  {' · '}
                  <span className="text-slate-500">${r.old_stop.toFixed(2)}</span>
                  {' → '}
                  <strong className="text-amber-700">${r.new_stop.toFixed(2)}</strong>
                </span>
                <span className="font-mono text-slate-500">
                  {r.date} · {r.reason ?? 'Trailing stop updated'}
                </span>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Top Ranked Signal Candidates from Latest Session */}
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-100 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-base font-semibold text-slate-900">
              Latest Session Ranked Candidates
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Session {state.last_run_report?.session_date ?? 'N/A'} · Account {state.metadata.account_id || state.metadata.strategy || state.metadata.timeframe} ({state.metadata.tf_code})
            </p>
          </div>
        </div>

        {candidates.length === 0 ? (
          <div className="p-6 text-center text-xs text-slate-500">
            No ranked candidates stored in the latest session snapshot.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="bg-slate-50/70 border-b border-slate-200 text-slate-500">
                  <th className="text-left font-medium py-3 px-4">Ticker</th>
                  <th className="text-left font-medium py-3 px-4">Sector</th>
                  <th className="text-right font-medium py-3 px-4">Conviction</th>
                  <th className="text-right font-medium py-3 px-4">Potential</th>
                  <th className="text-right font-medium py-3 px-4">Headroom R:R</th>
                  <th className="text-right font-medium py-3 px-4">Sector RS</th>
                  <th className="text-right font-medium py-3 px-4">Cleanliness</th>
                  <th className="text-left font-medium py-3 px-4">Setup Type</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {candidates.map((c, idx) => {
                  const hasSectorRs = c.sector_rs_pct !== null && c.sector_rs_pct !== undefined;
                  const sectorRs = hasSectorRs ? Number(c.sector_rs_pct) : 0;
                  const conv = Number(c.conviction ?? 0);
                  const pot = Number(c.potential ?? 0);
                  const headroomR = Number(c.headroom_r ?? 0);
                  const clean = Number(c.cleanliness_score ?? 0);
                  return (
                    <tr key={`${c.ticker}-${idx}`} className="hover:bg-slate-50/70">
                      <td className="py-3 px-4 font-semibold text-slate-900">{c.ticker}</td>
                      <td className="py-3 px-4 font-sans text-slate-600">{c.sector || 'Unknown'}</td>
                      <td className="py-3 px-4 text-right font-semibold text-slate-900">{conv.toFixed(1)}</td>
                      <td className="py-3 px-4 text-right text-slate-700">{pot.toFixed(1)}</td>
                      <td className={`py-3 px-4 text-right ${headroomR >= 2.0 ? 'text-emerald-600' : headroomR < 1.25 ? 'text-red-600' : 'text-slate-700'}`}>
                        {headroomR.toFixed(1)}R
                      </td>
                      <td className={`py-3 px-4 text-right ${sectorRs >= 0 ? 'text-emerald-600' : 'text-red-600'}`}>
                        {hasSectorRs ? `${sectorRs >= 0 ? '+' : ''}${sectorRs.toFixed(1)}%` : '—'}
                      </td>
                      <td className="py-3 px-4 text-right text-slate-700">{clean.toFixed(0)}/100</td>
                      <td className="py-3 px-4 font-sans text-slate-700">
                        {c.is_recovery_base ? 'Recovery Stabilization' : 'Primary Setup'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Telegram Preview & CLI Commands */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="bg-white border border-slate-200 rounded-xl p-5 flex flex-col">
          <div className="flex items-center justify-between gap-4 pb-3 border-b border-slate-100">
            <div>
              <h2 className="font-display text-base font-semibold text-slate-900">
                Telegram Report Preview
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Sent per strategy account with rendered equity-curve PNG after close (23:30 Asia/Jerusalem)
              </p>
            </div>
            <button
              type="button"
              onClick={() => {
                void navigator.clipboard.writeText(telegramText);
                setCopiedTelegram(true);
                setTimeout(() => setCopiedTelegram(false), 1500);
              }}
              className="px-3 py-1.5 text-xs font-medium text-slate-700 border border-slate-200 rounded-lg hover:bg-slate-50 inline-flex items-center gap-1.5 cursor-pointer"
            >
              {copiedTelegram ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
              <span>{copiedTelegram ? 'Copied' : 'Copy Text'}</span>
            </button>
          </div>
          <pre className="mt-4 p-4 rounded-lg bg-slate-950 text-slate-100 text-xs font-mono leading-relaxed overflow-x-auto whitespace-pre-wrap flex-1">
            {telegramText}
          </pre>
        </section>

        <section className="bg-white border border-slate-200 rounded-xl p-5">
          <h2 className="font-display text-base font-semibold text-slate-900">
            GitHub Actions &amp; Multi-Strategy CLI Commands
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Run all registered strategies simultaneously in separate accounts or trigger via Run Strategies workflow
          </p>

          <div className="mt-4 space-y-3">
            {cliCommands.map((item) => (
              <div key={item.label} className="border border-slate-200 rounded-lg p-3">
                <div className="flex items-center justify-between gap-2 mb-1.5">
                  <span className="text-xs font-medium text-slate-700">{item.label}</span>
                  <button
                    type="button"
                    onClick={() => copyText(item.label, item.cmd)}
                    className="text-xs text-slate-500 hover:text-slate-900 inline-flex items-center gap-1 cursor-pointer"
                  >
                    {copiedCmd === item.label ? <Check className="w-3 h-3 text-emerald-600" /> : <Copy className="w-3 h-3" />}
                    <span>{copiedCmd === item.label ? 'Copied' : 'Copy'}</span>
                  </button>
                </div>
                <code className="block text-[11px] font-mono text-slate-800 bg-slate-50 p-2 rounded border border-slate-100 overflow-x-auto">
                  {item.cmd}
                </code>
              </div>
            ))}
          </div>

          <div className="mt-4 pt-3 border-t border-slate-100 text-xs text-slate-600 space-y-1">
            <p>
              <strong className="text-slate-800">GitHub Secrets (Single Telegram Chat):</strong>{' '}
              <code className="font-mono text-slate-800">TELEGRAM_BOT_TOKEN</code> and{' '}
              <code className="font-mono text-slate-800">TELEGRAM_CHAT_ID</code> (all strategy accounts post labeled reports to this single chat).
            </p>
            <p>
              <strong className="text-slate-800">Test Suite:</strong> Run{' '}
              <code className="font-mono text-slate-800">pytest bot/tests/test_trading_system.py -v</code> to verify per-timeframe enforcement, simultaneous accounts, Israeli tax math, gap stops, and sizing.
            </p>
          </div>
        </section>
      </div>
    </div>
  );
}
