import { useMemo } from 'react';
import type { ClosedTrade, PortfolioState } from '../types/portfolio';

interface DiagnosticsPanelProps {
  state: PortfolioState;
}

const KNOWN_NON_EQUITY_TICKERS = new Set([
  'BIL', 'SHY', 'SGOV', 'SHV', 'VGSH', 'IEI', 'IEF', 'TLT', 'TLH', 'EDV', 'ZROZ',
  'TMF', 'TMV', 'TBT', 'TYD', 'TYO', 'UST', 'TBIL', 'USFR', 'TFLO', 'GOVT',
  'AGG', 'BND', 'BNDX', 'LQD', 'HYG', 'JNK', 'SJNK', 'USHY', 'SHYG', 'EMB',
  'TIP', 'SCHP', 'MINT', 'JPST', 'NEAR', 'MUB', 'SUB', 'VTEB', 'TFI', 'HYD',
  'FLOT', 'VCIT', 'VCSH', 'BSV', 'BIV', 'BLV', 'VGLT', 'VGIT', 'SRLN', 'BKLN',
  'SCHO', 'SCHR', 'SCHZ', 'SPAB', 'SPTI', 'SPTL', 'SPTS', 'IGSB', 'IGIB', 'IGLB',
  'BWX', 'VWOB', 'PCY', 'CWB', 'PFF', 'PFFD', 'PGX', 'PZA',
  'SPY', 'IVV', 'VOO', 'SPLG', 'QQQ', 'QQQM', 'ONEQ', 'DIA', 'IWM', 'VTWO',
  'IWB', 'IWF', 'IWD', 'IJH', 'MDY', 'IJR', 'VTI', 'VXUS', 'VEA', 'VWO',
  'EFA', 'EEM', 'IEFA', 'IEMG', 'FXI', 'KWEB', 'EWJ', 'EWZ', 'EWG', 'EWU',
  'EIDO', 'THD', 'EWQ', 'EWW', 'EWP', 'EWI', 'EWC', 'EWA', 'EWH', 'EWT', 'EWY',
  'INDA', 'MCHI', 'ASHR', 'RSX', 'GREK', 'ARGT', 'ECH', 'TUR', 'EPHE', 'VNM',
  'ILF', 'FEZ', 'EZU', 'VGK', 'SCZ', 'ACWI', 'VT',
  'HDV', 'SCHD', 'VYM', 'DVY', 'SDY', 'NOBL', 'USMV', 'MTUM', 'QUAL', 'VLUE',
  'SPLV', 'RSP', 'SPYD', 'SPHD', 'DGRO', 'VIG', 'JEPI', 'JEPQ', 'QYLD', 'XYLD', 'RYLD',
  'XLE', 'XLF', 'XLK', 'XLV', 'XLI', 'XLP', 'XLY', 'XLU', 'XLB', 'XLRE', 'XLC', 'VNQ',
  'SMH', 'SOXX', 'XBI', 'IBB', 'XOP', 'OIH', 'XHB', 'ITB', 'XRT', 'KRE', 'KBE',
  'ARKK', 'ARKW', 'ARKG', 'ARKF', 'ARKQ',
  'TQQQ', 'SQQQ', 'QLD', 'QID', 'PSQ', 'UPRO', 'SPXL', 'SPXU', 'SPXS',
  'SSO', 'SDS', 'SH', 'UDOW', 'SDOW', 'DOG', 'DXD', 'TNA', 'TZA', 'UWM',
  'TWM', 'RWM', 'SOXL', 'SOXS', 'LABU', 'LABD', 'FAS', 'FAZ', 'ERX', 'ERY',
  'NUGT', 'DUST', 'JNUG', 'JDST', 'UVXY', 'SVXY', 'VXX', 'VIXY', 'VIXM', 'SVIX', 'UVIX',
  'SCO', 'UCO', 'DUG', 'DIG', 'YANG', 'YINN', 'BIS', 'BIB', 'EUO', 'ULE',
  'EDC', 'EDZ', 'INDL', 'BRZU', 'BZQ', 'CURE', 'DRV', 'TECL', 'TECS', 'DPST',
  'DRN', 'NAIL', 'GUSH', 'DRIP', 'GASL', 'GASX', 'YCS', 'ZSL', 'AGQ', 'UGL', 'KMLM',
  'GLD', 'IAU', 'SLV', 'GDX', 'GDXJ', 'USO', 'UNG', 'BOIL', 'KOLD', 'DBA',
  'DBC', 'PDBC', 'BNO', 'CORN', 'WEAT', 'SOYB', 'CPER',
  'UUP', 'UDN', 'FXE', 'FXY', 'FXB', 'FXC', 'FXA', 'FXF',
  'GBTC', 'ETHE', 'IBIT', 'FBTC', 'BITO',
  'PHK', 'CAF', 'NVG', 'NEA', 'NAD', 'PDI', 'PTY', 'GOF', 'UTG', 'UTF', 'DNP',
  'BST', 'EOS', 'EOI', 'ETO', 'ETV', 'ETG', 'ETJ', 'EXG', 'ETW', 'RQI', 'RNP',
  'EVT', 'THQ', 'THW', 'HQH', 'HQL', 'CRF', 'CLM', 'OXLC', 'ECC',
]);

function fmtUsd(val: number, signed = false): string {
  const abs = Math.abs(val).toLocaleString('en-US', {
    minimumFractionDigits: 0,
    maximumFractionDigits: 0,
  });
  if (!signed) return `$${abs}`;
  return val >= 0 ? `+$${abs}` : `-$${abs}`;
}

function fmtSignedPct(val: number, digits = 1): string {
  return `${val >= 0 ? '+' : ''}${val.toFixed(digits)}%`;
}

function fmtR(val: number): string {
  return `${val >= 0 ? '+' : ''}${val.toFixed(2)}R`;
}

function fmtIls(val: number): string {
  return `₪${Math.abs(val).toLocaleString('en-US', {
    minimumFractionDigits: 0,
    maximumFractionDigits: 0,
  })}`;
}

function isSweepTrade(t: ClosedTrade): boolean {
  return Boolean(t.is_cash_sweep) || t.exit_reason === 'CASH_SWEEP_FUND_ENTRY';
}

function mean(nums: number[]): number {
  return nums.length > 0 ? nums.reduce((a, b) => a + b, 0) / nums.length : 0;
}

function isLossReason(reason: string): boolean {
  return (
    reason === 'INITIAL_STOP' ||
    reason === 'GAP_DOWN_STOP' ||
    reason === 'FAILED_BREAKOUT_EXIT' ||
    reason.startsWith('DEAD_MONEY')
  );
}

export function DiagnosticsPanel({ state }: DiagnosticsPanelProps) {
  const stats = useMemo(() => {
    const stockClosed = state.closed_trades.filter((t) => !isSweepTrade(t));
    const sweepClosed = state.closed_trades.filter((t) => isSweepTrade(t));
    const stockOpen = state.open_positions.filter((p) => !p.is_cash_sweep);
    const sweepOpen = state.open_positions.filter((p) => p.is_cash_sweep);

    const stockClosedPnl = stockClosed.reduce((acc, t) => acc + t.net_usd_gain, 0);
    const stockClosedComm = stockClosed.reduce(
      (acc, t) => acc + t.entry_commission + t.exit_commission,
      0,
    );
    const stockOpenPnl = stockOpen.reduce((acc, p) => acc + p.unrealized_pnl_usd, 0);
    const sweepClosedPnl = sweepClosed.reduce((acc, t) => acc + t.net_usd_gain, 0);
    const sweepOpenPnl = sweepOpen.reduce((acc, p) => acc + p.unrealized_pnl_usd, 0);
    const sweepAvgHold = mean(sweepClosed.map((t) => t.duration_days));
    const sweepTax = sweepClosed.reduce((acc, t) => acc + t.tax_delta_usd, 0);
    const totalClosedPnl = stockClosedPnl + sweepClosedPnl;
    const sweepShareOfClosed =
      totalClosedPnl > 0 ? (sweepClosedPnl / totalClosedPnl) * 100 : 0;

    // Exit reason attribution
    const reasonMap = new Map<string, ClosedTrade[]>();
    for (const t of stockClosed) {
      const key = t.exit_reason || 'UNKNOWN';
      const arr = reasonMap.get(key) ?? [];
      arr.push(t);
      reasonMap.set(key, arr);
    }
    const exitReasons = Array.from(reasonMap.entries())
      .map(([reason, trades]) => {
        const wins = trades.filter((t) => t.net_usd_gain > 0).length;
        const netPnl = trades.reduce((acc, t) => acc + t.net_usd_gain, 0);
        return {
          reason,
          count: trades.length,
          sharePct: stockClosed.length > 0 ? (trades.length / stockClosed.length) * 100 : 0,
          winRate: trades.length > 0 ? (wins / trades.length) * 100 : 0,
          netPnl,
          avgR: mean(trades.map((t) => t.r_multiple)),
          avgDays: mean(trades.map((t) => t.duration_days)),
        };
      })
      .sort((a, b) => b.count - a.count);

    // Calendar year returns vs SPY / QQQ / QLD / TQQQ + cohort entry performance
    const yearLastPoint = new Map<
      number,
      { eq: number; spy: number; qqq: number | null; qld: number | null; tqqq: number | null }
    >();
    const hasQqqCurve = state.equity_curve.some(
      (pt) => typeof pt.benchmark_qqq_norm === 'number' && pt.benchmark_qqq_norm > 0,
    );
    const hasQldCurve = state.equity_curve.some(
      (pt) => typeof pt.benchmark_qld_norm === 'number' && pt.benchmark_qld_norm > 0,
    );
    const hasTqqqCurve = state.equity_curve.some(
      (pt) => typeof pt.benchmark_tqqq_norm === 'number' && pt.benchmark_tqqq_norm > 0,
    );
    for (const pt of state.equity_curve) {
      const yr = Number(pt.date.slice(0, 4));
      if (!Number.isFinite(yr) || yr < 1990) continue;
      yearLastPoint.set(yr, {
        eq: pt.equity,
        spy: pt.benchmark_spy_norm,
        qqq: typeof pt.benchmark_qqq_norm === 'number' ? pt.benchmark_qqq_norm : null,
        qld: typeof pt.benchmark_qld_norm === 'number' ? pt.benchmark_qld_norm : null,
        tqqq: typeof pt.benchmark_tqqq_norm === 'number' ? pt.benchmark_tqqq_norm : null,
      });
    }
    const entryByYear = new Map<number, ClosedTrade[]>();
    for (const t of stockClosed) {
      const yr = Number(t.entry_date.slice(0, 4));
      if (!Number.isFinite(yr)) continue;
      const arr = entryByYear.get(yr) ?? [];
      arr.push(t);
      entryByYear.set(yr, arr);
    }

    const years = Array.from(yearLastPoint.keys()).sort((a, b) => a - b);
    const initialCap = state.summary.initial_capital || 100000;
    let prevEq = initialCap;
    let prevSpy = initialCap;
    let prevQqq: number | null = hasQqqCurve ? initialCap : null;
    let prevQld: number | null = hasQldCurve ? initialCap : null;
    let prevTqqq: number | null = hasTqqqCurve ? initialCap : null;
    const yearlyRows = years.map((year) => {
      const pt = yearLastPoint.get(year)!;
      const stratPct = prevEq > 0 ? ((pt.eq - prevEq) / prevEq) * 100 : 0;
      const spyPct = prevSpy > 0 ? ((pt.spy - prevSpy) / prevSpy) * 100 : 0;
      const qqqPct =
        prevQqq !== null && prevQqq > 0 && pt.qqq !== null
          ? ((pt.qqq - prevQqq) / prevQqq) * 100
          : null;
      const qldPct =
        prevQld !== null && prevQld > 0 && pt.qld !== null
          ? ((pt.qld - prevQld) / prevQld) * 100
          : null;
      const tqqqPct =
        prevTqqq !== null && prevTqqq > 0 && pt.tqqq !== null
          ? ((pt.tqqq - prevTqqq) / prevTqqq) * 100
          : null;
      prevEq = pt.eq;
      prevSpy = pt.spy;
      if (pt.qqq !== null) prevQqq = pt.qqq;
      if (pt.qld !== null) prevQld = pt.qld;
      if (pt.tqqq !== null) prevTqqq = pt.tqqq;

      const cohort = entryByYear.get(year) ?? [];
      const cohortWins = cohort.filter((t) => t.net_usd_gain > 0).length;
      return {
        year,
        stratPct,
        spyPct,
        alphaSpy: stratPct - spyPct,
        qqqPct,
        qldPct,
        tqqqPct,
        entries: cohort.length,
        winRate: cohort.length > 0 ? (cohortWins / cohort.length) * 100 : null,
        avgR: cohort.length > 0 ? mean(cohort.map((t) => t.r_multiple)) : null,
      };
    });

    // Stop-distance sizing buckets (exposes 10% weight cap distortion)
    const bucketDefs = [
      { label: '< 10% stop (capped)', min: 0, max: 10 },
      { label: '10% – 20% stop', min: 10, max: 20 },
      { label: '> 20% stop (full risk)', min: 20, max: Infinity },
    ];
    const stopBuckets = bucketDefs.map((b) => {
      const trades = stockClosed.filter((t) => {
        if (t.entry_price <= 0 || t.initial_stop <= 0 || t.initial_stop >= t.entry_price) {
          return false;
        }
        const pct = ((t.entry_price - t.initial_stop) / t.entry_price) * 100;
        return pct >= b.min && pct < b.max;
      });
      const wins = trades.filter((t) => t.net_usd_gain > 0).length;
      const worst = trades.reduce(
        (minPnl, t) => Math.min(minPnl, t.net_usd_gain),
        0,
      );
      return {
        label: b.label,
        count: trades.length,
        winRate: trades.length > 0 ? (wins / trades.length) * 100 : 0,
        netPnl: trades.reduce((acc, t) => acc + t.net_usd_gain, 0),
        avgR: mean(trades.map((t) => t.r_multiple)),
        worstLoss: worst,
      };
    });

    // Sector P&L attribution
    const secMap = new Map<string, ClosedTrade[]>();
    for (const t of stockClosed) {
      const sec = t.sector && t.sector.trim() ? t.sector.trim() : 'Unknown';
      const arr = secMap.get(sec) ?? [];
      arr.push(t);
      secMap.set(sec, arr);
    }
    const sectors = Array.from(secMap.entries())
      .map(([sector, trades]) => {
        const wins = trades.filter((t) => t.net_usd_gain > 0).length;
        return {
          sector,
          count: trades.length,
          winRate: trades.length > 0 ? (wins / trades.length) * 100 : 0,
          netPnl: trades.reduce((acc, t) => acc + t.net_usd_gain, 0),
          avgR: mean(trades.map((t) => t.r_multiple)),
        };
      })
      .sort((a, b) => b.netPnl - a.netPnl);

    // Universe purity check: detect known ETFs/CEFs/inverse/leveraged funds
    const nonEqTrades = stockClosed.filter((t) =>
      KNOWN_NON_EQUITY_TICKERS.has(t.ticker.toUpperCase().trim()),
    );
    const nonEqOpen = stockOpen.filter((p) =>
      KNOWN_NON_EQUITY_TICKERS.has(p.ticker.toUpperCase().trim()),
    );
    const nonEqTickers = Array.from(
      new Set([
        ...nonEqTrades.map((t) => t.ticker.toUpperCase().trim()),
        ...nonEqOpen.map((p) => p.ticker.toUpperCase().trim()),
      ]),
    ).sort();
    const nonEqPnl = nonEqTrades.reduce((acc, t) => acc + t.net_usd_gain, 0);

    return {
      stockClosedCount: stockClosed.length,
      stockClosedPnl,
      stockClosedComm,
      stockOpenCount: stockOpen.length,
      stockOpenPnl,
      sweepClosedCount: sweepClosed.length,
      sweepClosedPnl,
      sweepOpenPnl,
      sweepAvgHold,
      sweepTax,
      sweepShareOfClosed,
      exitReasons,
      hasQqqCurve,
      hasQldCurve,
      hasTqqqCurve,
      yearlyRows,
      stopBuckets,
      sectors,
      nonEqTickers,
      nonEqTradeCount: nonEqTrades.length,
      nonEqPnl,
    };
  }, [state]);

  if (stats.stockClosedCount === 0 && stats.yearlyRows.length === 0) {
    return null;
  }

  return (
    <div className="space-y-6">
      {/* Return Attribution Strip */}
      <div className="bg-white border border-slate-200 rounded-xl p-5">
        <div className="flex flex-wrap items-baseline justify-between gap-2 pb-3 border-b border-slate-100">
          <div>
            <h3 className="font-display text-sm font-semibold text-slate-900">
              Return Attribution &amp; Diagnostics
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Separates core equity trades from idle-cash sweep exposure, exit mechanics, and market-year alpha
            </p>
          </div>
          {stats.sweepClosedCount > 0 && (
            <p className="text-xs font-mono tabular-nums text-slate-600">
              Sweep share of closed P&amp;L: {stats.sweepShareOfClosed.toFixed(1)}%
            </p>
          )}
        </div>
        <div className="mt-4 grid grid-cols-2 lg:grid-cols-4 gap-y-4 gap-x-6">
          <div>
            <p className="text-xs text-slate-500">Closed Stock P&amp;L ({stats.stockClosedCount})</p>
            <p
              className={`mt-1 font-mono text-lg font-semibold tabular-nums ${
                stats.stockClosedPnl >= 0 ? 'text-emerald-600' : 'text-red-600'
              }`}
            >
              {fmtUsd(stats.stockClosedPnl, true)}
            </p>
            <p className="mt-0.5 text-xs font-mono tabular-nums text-slate-500">
              Commissions {fmtUsd(stats.stockClosedComm)}
            </p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Open Stock Unrealized ({stats.stockOpenCount})</p>
            <p
              className={`mt-1 font-mono text-lg font-semibold tabular-nums ${
                stats.stockOpenPnl >= 0 ? 'text-emerald-600' : 'text-red-600'
              }`}
            >
              {fmtUsd(stats.stockOpenPnl, true)}
            </p>
            <p className="mt-0.5 text-xs font-mono tabular-nums text-slate-500">
              Active mark-to-market
            </p>
          </div>
          <div>
            <p className="text-xs text-slate-500">
              Cash Sweep ({stats.sweepClosedCount} sells)
            </p>
            <p
              className={`mt-1 font-mono text-lg font-semibold tabular-nums ${
                stats.sweepClosedPnl + stats.sweepOpenPnl >= 0
                  ? 'text-emerald-600'
                  : 'text-red-600'
              }`}
            >
              {fmtUsd(stats.sweepClosedPnl + stats.sweepOpenPnl, true)}
            </p>
            <p className="mt-0.5 text-xs font-mono tabular-nums text-slate-500">
              Avg {stats.sweepAvgHold.toFixed(1)}d · Tax {fmtUsd(stats.sweepTax)}
            </p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Paid Israeli Tax (25% Real)</p>
            <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-red-600">
              -{fmtUsd(state.summary.paid_tax_usd)}
            </p>
            <p className="mt-0.5 text-xs font-mono tabular-nums text-slate-500">
              {fmtIls(state.summary.paid_tax_ils)} · CF {fmtIls(state.summary.active_loss_carryforward_ils)}
            </p>
          </div>
        </div>

        {stats.nonEqTickers.length > 0 && (
          <div className="mt-4 pt-3 border-t border-amber-200 bg-amber-50/60 -mx-5 -mb-5 px-5 py-3 rounded-b-xl">
            <p className="text-xs font-medium text-amber-900">
              Universe purity warning: {stats.nonEqTickers.length} non-equity ETFs/CEFs/inverse funds detected ({stats.nonEqTradeCount} closed trades, net {fmtUsd(stats.nonEqPnl, true)})
            </p>
            <p className="mt-1 text-xs font-mono text-amber-800">
              {stats.nonEqTickers.join(', ')}
            </p>
          </div>
        )}
      </div>

      {/* Exit Reason Attribution */}
      {stats.exitReasons.length > 0 && (
        <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-100">
            <h3 className="font-display text-sm font-semibold text-slate-900">
              Exit Reason Breakdown (Stock Trades)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Distribution of closed stock exits by stop mechanism, win rate, and expectancy
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="bg-slate-50/70 border-b border-slate-200 text-slate-500">
                  <th className="text-left font-medium py-2.5 px-5">Exit Reason</th>
                  <th className="text-right font-medium py-2.5 px-4">Trades</th>
                  <th className="text-right font-medium py-2.5 px-4">Share</th>
                  <th className="text-right font-medium py-2.5 px-4">Win Rate</th>
                  <th className="text-right font-medium py-2.5 px-4">Net P&amp;L</th>
                  <th className="text-right font-medium py-2.5 px-4">Avg R</th>
                  <th className="text-right font-medium py-2.5 px-5">Avg Hold</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {stats.exitReasons.map((row) => (
                  <tr key={row.reason} className="hover:bg-slate-50/60">
                    <td
                      className={`py-2.5 px-5 font-medium whitespace-nowrap ${
                        isLossReason(row.reason) ? 'text-red-700' : 'text-slate-900'
                      }`}
                    >
                      {row.reason}
                    </td>
                    <td className="py-2.5 px-4 text-right text-slate-700">{row.count}</td>
                    <td className="py-2.5 px-4 text-right text-slate-500">
                      {row.sharePct.toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-4 text-right text-slate-700">
                      {row.winRate.toFixed(1)}%
                    </td>
                    <td
                      className={`py-2.5 px-4 text-right font-semibold ${
                        row.netPnl >= 0 ? 'text-emerald-600' : 'text-red-600'
                      }`}
                    >
                      {fmtUsd(row.netPnl, true)}
                    </td>
                    <td
                      className={`py-2.5 px-4 text-right ${
                        row.avgR >= 0 ? 'text-emerald-600' : 'text-red-600'
                      }`}
                    >
                      {fmtR(row.avgR)}
                    </td>
                    <td className="py-2.5 px-5 text-right text-slate-600">
                      {row.avgDays.toFixed(1)}d
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Calendar Year Returns vs SPY & QQQ */}
      {stats.yearlyRows.length > 0 && (
        <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-100">
            <h3 className="font-display text-sm font-semibold text-slate-900">
              Calendar Year Returns vs Benchmarks
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Year-end equity return compared to SPY
              {[
                stats.hasQqqCurve ? 'QQQ' : '',
                stats.hasQldCurve ? 'QLD' : '',
                stats.hasTqqqCurve ? 'TQQQ' : '',
              ]
                .filter(Boolean)
                .map((tk) => ` / ${tk}`)
                .join('')}, alongside closed stock entry-cohort expectancy
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="bg-slate-50/70 border-b border-slate-200 text-slate-500">
                  <th className="text-left font-medium py-2.5 px-5">Year</th>
                  <th className="text-right font-medium py-2.5 px-4">Strategy</th>
                  <th className="text-right font-medium py-2.5 px-4">SPY</th>
                  <th className="text-right font-medium py-2.5 px-4">Δ vs SPY</th>
                  {stats.hasQqqCurve && (
                    <th className="text-right font-medium py-2.5 px-4">QQQ</th>
                  )}
                  {stats.hasQldCurve && (
                    <th className="text-right font-medium py-2.5 px-4">QLD</th>
                  )}
                  {stats.hasTqqqCurve && (
                    <th className="text-right font-medium py-2.5 px-4">TQQQ</th>
                  )}
                  <th className="text-right font-medium py-2.5 px-4">Entries</th>
                  <th className="text-right font-medium py-2.5 px-4">Win Rate</th>
                  <th className="text-right font-medium py-2.5 px-5">Avg R</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {stats.yearlyRows.map((row) => (
                  <tr key={row.year} className="hover:bg-slate-50/60">
                    <td className="py-2.5 px-5 font-semibold text-slate-900">{row.year}</td>
                    <td
                      className={`py-2.5 px-4 text-right font-semibold ${
                        row.stratPct >= 0 ? 'text-emerald-600' : 'text-red-600'
                      }`}
                    >
                      {fmtSignedPct(row.stratPct)}
                    </td>
                    <td className="py-2.5 px-4 text-right text-slate-600">
                      {fmtSignedPct(row.spyPct)}
                    </td>
                    <td
                      className={`py-2.5 px-4 text-right font-medium ${
                        row.alphaSpy >= 0 ? 'text-emerald-600' : 'text-red-600'
                      }`}
                    >
                      {fmtSignedPct(row.alphaSpy)}
                    </td>
                    {stats.hasQqqCurve && (
                      <td className="py-2.5 px-4 text-right text-slate-600">
                        {row.qqqPct !== null ? fmtSignedPct(row.qqqPct) : '—'}
                      </td>
                    )}
                    {stats.hasQldCurve && (
                      <td className="py-2.5 px-4 text-right text-slate-600">
                        {row.qldPct !== null ? fmtSignedPct(row.qldPct) : '—'}
                      </td>
                    )}
                    {stats.hasTqqqCurve && (
                      <td className="py-2.5 px-4 text-right text-slate-600">
                        {row.tqqqPct !== null ? fmtSignedPct(row.tqqqPct) : '—'}
                      </td>
                    )}
                    <td className="py-2.5 px-4 text-right text-slate-700">{row.entries}</td>
                    <td className="py-2.5 px-4 text-right text-slate-700">
                      {row.winRate !== null ? `${row.winRate.toFixed(1)}%` : '—'}
                    </td>
                    <td
                      className={`py-2.5 px-5 text-right ${
                        row.avgR === null
                          ? 'text-slate-400'
                          : row.avgR >= 0
                            ? 'text-emerald-600'
                            : 'text-red-600'
                      }`}
                    >
                      {row.avgR !== null ? fmtR(row.avgR) : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Two-column grid: Stop-Distance Sizing & Sector Attribution */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-100">
            <h3 className="font-display text-sm font-semibold text-slate-900">
              Stop-Distance Sizing Distribution
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Highlights how the slot weight cap compresses risk on tight stops versus wide stops
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="bg-slate-50/70 border-b border-slate-200 text-slate-500">
                  <th className="text-left font-medium py-2.5 px-5">Initial Stop Width</th>
                  <th className="text-right font-medium py-2.5 px-3">n</th>
                  <th className="text-right font-medium py-2.5 px-3">WR</th>
                  <th className="text-right font-medium py-2.5 px-3">Net P&amp;L</th>
                  <th className="text-right font-medium py-2.5 px-3">Avg R</th>
                  <th className="text-right font-medium py-2.5 px-5">Worst</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {stats.stopBuckets.map((b) => (
                  <tr key={b.label} className="hover:bg-slate-50/60">
                    <td className="py-2.5 px-5 font-sans font-medium text-slate-800 whitespace-nowrap">
                      {b.label}
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-700">{b.count}</td>
                    <td className="py-2.5 px-3 text-right text-slate-700">
                      {b.winRate.toFixed(1)}%
                    </td>
                    <td
                      className={`py-2.5 px-3 text-right font-semibold ${
                        b.netPnl >= 0 ? 'text-emerald-600' : 'text-red-600'
                      }`}
                    >
                      {fmtUsd(b.netPnl, true)}
                    </td>
                    <td
                      className={`py-2.5 px-3 text-right ${
                        b.avgR >= 0 ? 'text-emerald-600' : 'text-red-600'
                      }`}
                    >
                      {fmtR(b.avgR)}
                    </td>
                    <td className="py-2.5 px-5 text-right text-red-600">
                      {b.worstLoss < 0 ? fmtUsd(b.worstLoss, true) : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-100">
            <h3 className="font-display text-sm font-semibold text-slate-900">
              Sector P&amp;L Attribution
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Realized stock performance grouped by sector
            </p>
          </div>
          <div className="overflow-x-auto max-h-80 overflow-y-auto">
            <table className="w-full text-xs">
              <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-slate-500">
                <tr>
                  <th className="text-left font-medium py-2.5 px-5">Sector</th>
                  <th className="text-right font-medium py-2.5 px-3">n</th>
                  <th className="text-right font-medium py-2.5 px-3">WR</th>
                  <th className="text-right font-medium py-2.5 px-3">Net P&amp;L</th>
                  <th className="text-right font-medium py-2.5 px-5">Avg R</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {stats.sectors.map((sec) => (
                  <tr key={sec.sector} className="hover:bg-slate-50/60">
                    <td className="py-2.5 px-5 font-sans font-medium text-slate-800 whitespace-nowrap">
                      {sec.sector}
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-700">{sec.count}</td>
                    <td className="py-2.5 px-3 text-right text-slate-700">
                      {sec.winRate.toFixed(1)}%
                    </td>
                    <td
                      className={`py-2.5 px-3 text-right font-semibold ${
                        sec.netPnl >= 0 ? 'text-emerald-600' : 'text-red-600'
                      }`}
                    >
                      {fmtUsd(sec.netPnl, true)}
                    </td>
                    <td
                      className={`py-2.5 px-5 text-right ${
                        sec.avgR >= 0 ? 'text-emerald-600' : 'text-red-600'
                      }`}
                    >
                      {fmtR(sec.avgR)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
