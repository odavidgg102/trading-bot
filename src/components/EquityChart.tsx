import { useMemo, useState, type MouseEvent } from 'react';
import type { EquityPoint } from '../types/portfolio';

export interface EquitySeries {
  id: string;
  label: string;
  curve: EquityPoint[];
}

interface EquityChartProps {
  series: EquitySeries[];
}

const SERIES_COLORS = [
  '#0F172A',
  '#059669',
  '#D97706',
  '#7C3AED',
  '#2563EB',
  '#0891B2',
];

export function EquityChart({ series }: EquityChartProps) {
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);
  const [showSpy, setShowSpy] = useState(true);
  const [showQqq, setShowQqq] = useState(true);
  const [showQld, setShowQld] = useState(true);
  const [showTqqq, setShowTqqq] = useState(true);
  const [taxBasis, setTaxBasis] = useState<'after' | 'pre'>('after');
  const [selectedDdId, setSelectedDdId] = useState<string>('');

  const width = 920;
  const eqHeight = 250;
  const ddHeight = 86;
  const padL = 68;
  const padR = 20;
  const padT = 16;
  const padB = 22;

  const nonEmptySeries = useMemo(
    () => series.filter((s) => s.curve.length > 0),
    [series]
  );

  const hasAfterTaxData = useMemo(
    () =>
      nonEmptySeries.some((s) =>
        s.curve.some(
          (pt) =>
            (typeof pt.benchmark_spy_after_tax === 'number' && Number.isFinite(pt.benchmark_spy_after_tax)) ||
            (typeof pt.benchmark_qqq_after_tax === 'number' && Number.isFinite(pt.benchmark_qqq_after_tax)) ||
            (typeof pt.benchmark_qld_after_tax === 'number' && Number.isFinite(pt.benchmark_qld_after_tax)) ||
            (typeof pt.benchmark_tqqq_after_tax === 'number' && Number.isFinite(pt.benchmark_tqqq_after_tax)) ||
            (typeof pt.equity_after_exit_tax === 'number' && Number.isFinite(pt.equity_after_exit_tax))
        )
      ),
    [nonEmptySeries]
  );

  const useAfterTax = hasAfterTaxData && taxBasis === 'after';

  const hasQqqData = useMemo(
    () =>
      nonEmptySeries.some((s) =>
        s.curve.some((pt) => {
          const val = useAfterTax ? pt.benchmark_qqq_after_tax ?? pt.benchmark_qqq_norm : pt.benchmark_qqq_norm;
          return typeof val === 'number' && Number.isFinite(val);
        })
      ),
    [nonEmptySeries, useAfterTax]
  );

  const hasQldData = useMemo(
    () =>
      nonEmptySeries.some((s) =>
        s.curve.some((pt) => {
          const val = useAfterTax ? pt.benchmark_qld_after_tax ?? pt.benchmark_qld_norm : pt.benchmark_qld_norm;
          return typeof val === 'number' && Number.isFinite(val);
        })
      ),
    [nonEmptySeries, useAfterTax]
  );

  const hasTqqqData = useMemo(
    () =>
      nonEmptySeries.some((s) =>
        s.curve.some((pt) => {
          const val = useAfterTax ? pt.benchmark_tqqq_after_tax ?? pt.benchmark_tqqq_norm : pt.benchmark_tqqq_norm;
          return typeof val === 'number' && Number.isFinite(val);
        })
      ),
    [nonEmptySeries, useAfterTax]
  );

  const defaultDdId = useMemo(() => {
    if (!nonEmptySeries.length) return '';
    return [...nonEmptySeries].sort((a, b) => b.curve.length - a.curve.length)[0].id;
  }, [nonEmptySeries]);

  const effectiveDdId =
    nonEmptySeries.some((s) => s.id === selectedDdId) ? selectedDdId : defaultDdId;

  const chartStats = useMemo(() => {
    if (!nonEmptySeries.length) return null;

    const dateSet = new Set<string>();
    const rawMaps = nonEmptySeries.map((s) => {
      const sortedPts = [...s.curve].sort((a, b) => a.date.localeCompare(b.date));
      const exactByDate = new Map<string, EquityPoint>();
      for (const pt of sortedPts) {
        dateSet.add(pt.date);
        exactByDate.set(pt.date, pt);
      }
      return { series: s, sortedPts, exactByDate };
    });

    const timeline = Array.from(dateSet).sort();
    if (!timeline.length) return null;

    const alignedSeries = rawMaps.map(({ series: s, sortedPts }, idx) => {
      let ptr = -1;
      const points: Array<EquityPoint | null> = timeline.map((d) => {
        while (ptr + 1 < sortedPts.length && sortedPts[ptr + 1].date <= d) {
          ptr += 1;
        }
        return ptr >= 0 ? sortedPts[ptr] : null;
      });
      return {
        id: s.id,
        label: s.label,
        color: SERIES_COLORS[idx % SERIES_COLORS.length],
        points,
      };
    });

    const pickPortfolioEq = (pt: EquityPoint): number =>
      useAfterTax && typeof pt.equity_after_exit_tax === 'number' && Number.isFinite(pt.equity_after_exit_tax)
        ? pt.equity_after_exit_tax
        : pt.equity;
    const pickSpyVal = (pt: EquityPoint): number | null => {
      const val = useAfterTax ? pt.benchmark_spy_after_tax ?? pt.benchmark_spy_norm : pt.benchmark_spy_norm;
      return typeof val === 'number' && Number.isFinite(val) ? val : null;
    };
    const pickQqqVal = (pt: EquityPoint): number | null => {
      const val = useAfterTax ? pt.benchmark_qqq_after_tax ?? pt.benchmark_qqq_norm : pt.benchmark_qqq_norm;
      return typeof val === 'number' && Number.isFinite(val) ? val : null;
    };
    const pickQldVal = (pt: EquityPoint): number | null => {
      const val = useAfterTax ? pt.benchmark_qld_after_tax ?? pt.benchmark_qld_norm : pt.benchmark_qld_norm;
      return typeof val === 'number' && Number.isFinite(val) ? val : null;
    };
    const pickTqqqVal = (pt: EquityPoint): number | null => {
      const val = useAfterTax ? pt.benchmark_tqqq_after_tax ?? pt.benchmark_tqqq_norm : pt.benchmark_tqqq_norm;
      return typeof val === 'number' && Number.isFinite(val) ? val : null;
    };

    const resolveBenchmarkTimeline = (picker: (pt: EquityPoint) => number | null): Array<number | null> => {
      let lastVal: number | null = null;
      const out: Array<number | null> = [];
      for (let i = 0; i < timeline.length; i += 1) {
        const d = timeline[i];
        let exactVal: number | null = null;
        for (const item of rawMaps) {
          const pt = item.exactByDate.get(d);
          if (!pt) continue;
          if (exactVal === null) exactVal = picker(pt);
        }
        if (exactVal === null) {
          for (const s of alignedSeries) {
            const pt = s.points[i];
            if (pt) {
              const v = picker(pt);
              if (v !== null) {
                exactVal = v;
                break;
              }
            }
          }
        }
        if (exactVal !== null) lastVal = exactVal;
        out.push(exactVal ?? lastVal);
      }
      return out;
    };

    // Resolve SPY, QQQ, QLD & TQQQ benchmarks across ALL series on exact date matches first,
    // avoiding stale forward-fill gaps when Compare mode mixes daily & weekly curves.
    const spyValues = resolveBenchmarkTimeline(pickSpyVal);
    const qqqValues = resolveBenchmarkTimeline(pickQqqVal);
    const qldValues = resolveBenchmarkTimeline(pickQldVal);
    const tqqqValues = resolveBenchmarkTimeline(pickTqqqVal);

    const eqValues: number[] = [];
    const ddValues: number[] = [];
    for (const s of alignedSeries) {
      for (const pt of s.points) {
        if (pt) {
          eqValues.push(pickPortfolioEq(pt));
          ddValues.push(pt.drawdown_pct);
        }
      }
    }

    if (showSpy) {
      for (const v of spyValues) {
        if (v !== null) eqValues.push(v);
      }
    }
    if (showQqq && hasQqqData) {
      for (const v of qqqValues) {
        if (v !== null) eqValues.push(v);
      }
    }
    if (showQld && hasQldData) {
      for (const v of qldValues) {
        if (v !== null) eqValues.push(v);
      }
    }
    if (showTqqq && hasTqqqData) {
      for (const v of tqqqValues) {
        if (v !== null) eqValues.push(v);
      }
    }

    const minEq = eqValues.length ? Math.min(...eqValues) : 99_000;
    const maxEq = eqValues.length ? Math.max(...eqValues) : 101_000;
    const eqPad = Math.max((maxEq - minEq) * 0.12, 500);
    const yMin = minEq - eqPad;
    const yMax = maxEq + eqPad;

    const ddSeriesObj =
      alignedSeries.find((s) => s.id === effectiveDdId) ?? alignedSeries[0];
    const ddSeriesPts = ddSeriesObj.points;
    const maxDdForSelected = ddSeriesPts.reduce(
      (acc, pt) => (pt ? Math.max(acc, pt.drawdown_pct) : acc),
      0
    );
    const maxDd = Math.max(2, maxDdForSelected) * 1.15;

    const plotW = width - padL - padR;
    const plotEqH = eqHeight - padT - padB;
    const len = timeline.length;
    const xAt = (idx: number) => (len <= 1 ? padL + plotW / 2 : padL + (idx / (len - 1)) * plotW);
    const yEqAt = (val: number) => padT + ((yMax - val) / Math.max(1, yMax - yMin)) * plotEqH;
    const yDdAt = (ddPct: number) => 8 + (ddPct / Math.max(1, maxDd)) * (ddHeight - 24);

    const buildSeriesPath = (vals: Array<number | null>) => {
      const parts: string[] = [];
      let started = false;
      vals.forEach((v, idx) => {
        if (v === null || !Number.isFinite(v)) return;
        parts.push(`${started ? 'L' : 'M'} ${xAt(idx).toFixed(1)} ${yEqAt(v).toFixed(1)}`);
        started = true;
      });
      return parts.join(' ');
    };

    const ddLineParts: string[] = [];
    let firstDdIdx = -1;
    let lastDdIdx = -1;
    ddSeriesPts.forEach((pt, idx) => {
      if (!pt) return;
      if (firstDdIdx < 0) firstDdIdx = idx;
      lastDdIdx = idx;
      ddLineParts.push(`${ddLineParts.length === 0 ? 'M' : 'L'} ${xAt(idx).toFixed(1)} ${yDdAt(pt.drawdown_pct).toFixed(1)}`);
    });
    const ddLinePath = ddLineParts.join(' ');
    const ddAreaPath =
      firstDdIdx >= 0 && lastDdIdx >= 0
        ? `${ddLinePath} L ${xAt(lastDdIdx).toFixed(1)} 8 L ${xAt(firstDdIdx).toFixed(1)} 8 Z`
        : '';

    const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => {
      const val = yMin + t * (yMax - yMin);
      return { val, y: yEqAt(val) };
    });

    return {
      timeline,
      alignedSeries: alignedSeries.map((s) => {
        const values = s.points.map((p) => (p ? pickPortfolioEq(p) : null));
        return {
          ...s,
          values,
          path: buildSeriesPath(values),
        };
      }),
      spyValues,
      qqqValues,
      qldValues,
      tqqqValues,
      spyPath: buildSeriesPath(spyValues),
      qqqPath: hasQqqData ? buildSeriesPath(qqqValues) : '',
      qldPath: hasQldData ? buildSeriesPath(qldValues) : '',
      tqqqPath: hasTqqqData ? buildSeriesPath(tqqqValues) : '',
      ddSeriesObj,
      ddAreaPath,
      ddLinePath,
      yTicks,
      maxDd,
      xAt,
      yEqAt,
    };
  }, [nonEmptySeries, showSpy, showQqq, showQld, showTqqq, hasQqqData, hasQldData, hasTqqqData, effectiveDdId, useAfterTax]);

  if (!chartStats || chartStats.timeline.length === 0) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-8 text-center">
        <p className="text-sm font-medium text-slate-900">No equity history recorded yet</p>
        <p className="mt-1 text-xs text-slate-500">
          Run the trading bot or import a populated portfolio JSON file to plot the equity curve and drawdown.
        </p>
      </div>
    );
  }

  const activeIdx =
    hoverIndex !== null ? Math.min(hoverIndex, chartStats.timeline.length - 1) : chartStats.timeline.length - 1;
  const activeDate = chartStats.timeline[activeIdx];
  const ddActive = chartStats.ddSeriesObj.points[activeIdx];
  const activeSpy = chartStats.spyValues[activeIdx];
  const activeQqq = chartStats.qqqValues[activeIdx];
  const activeQld = chartStats.qldValues[activeIdx];
  const activeTqqq = chartStats.tqqqValues[activeIdx];

  const handleSvgMouseMove = (e: MouseEvent<SVGSVGElement>) => {
    const len = chartStats.timeline.length;
    if (len <= 1) {
      setHoverIndex(0);
      return;
    }
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const svgX = ((e.clientX - rect.left) / rect.width) * width;
    const plotW = width - padL - padR;
    const ratio = Math.max(0, Math.min(1, (svgX - padL) / Math.max(1, plotW)));
    setHoverIndex(Math.round(ratio * (len - 1)));
  };

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-5">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-100">
        <div>
          <h2 className="font-display text-base font-semibold text-slate-900">
            Portfolio Equity Curve &amp; Drawdown
          </h2>
          <p className="text-xs text-slate-500 mt-0.5 font-mono tabular-nums">
            {activeDate}
            {chartStats.alignedSeries.map((s) => {
              const val = s.values[activeIdx];
              if (val === null || val === undefined) return null;
              return (
                <span key={s.id}>
                  {' · '}
                  {s.label}: ${val.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                </span>
              );
            })}
            {showSpy && activeSpy !== null ? (
              <span>
                {' · '}
                {useAfterTax ? 'SPY (After-Tax)' : 'SPY'}: ${activeSpy.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
              </span>
            ) : null}
            {showQqq && hasQqqData && activeQqq !== null ? (
              <span>
                {' · '}
                {useAfterTax ? 'QQQ (After-Tax)' : 'QQQ'}: ${activeQqq.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
              </span>
            ) : null}
            {showQld && hasQldData && activeQld !== null ? (
              <span>
                {' · '}
                {useAfterTax ? 'QLD (After-Tax)' : 'QLD'}: ${activeQld.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
              </span>
            ) : null}
            {showTqqq && hasTqqqData && activeTqqq !== null ? (
              <span>
                {' · '}
                {useAfterTax ? 'TQQQ (After-Tax)' : 'TQQQ'}: ${activeTqqq.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
              </span>
            ) : null}
            {ddActive ? (
              <>
                {' · '}
                {chartStats.alignedSeries.length > 1
                  ? `${chartStats.ddSeriesObj.label} DD: ${ddActive.drawdown_pct > 0 ? `-${ddActive.drawdown_pct.toFixed(2)}%` : '0.00%'} · Paid Tax: $${ddActive.cumulative_tax_usd.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
                  : `Drawdown: ${ddActive.drawdown_pct > 0 ? `-${ddActive.drawdown_pct.toFixed(2)}%` : '0.00%'} · Paid Tax: $${ddActive.cumulative_tax_usd.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`}
              </>
            ) : null}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {chartStats.alignedSeries.length > 1 && (
            <select
              value={effectiveDdId}
              onChange={(e) => setSelectedDdId(e.target.value)}
              aria-label="Drawdown account"
              className="px-2.5 py-1.5 text-xs font-medium rounded-md border border-slate-200 bg-white text-slate-700"
            >
              {chartStats.alignedSeries.map((s) => (
                <option key={s.id} value={s.id}>
                  DD: {s.label}
                </option>
              ))}
            </select>
          )}
          {hasAfterTaxData && (
            <div className="inline-flex rounded-md border border-slate-200 overflow-hidden">
              <button
                type="button"
                onClick={() => setTaxBasis('after')}
                className={`px-2.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                  taxBasis === 'after'
                    ? 'bg-emerald-700 text-white'
                    : 'bg-white text-slate-600 hover:text-slate-900'
                }`}
              >
                After-Tax
              </button>
              <button
                type="button"
                onClick={() => setTaxBasis('pre')}
                className={`px-2.5 py-1.5 text-xs font-medium border-l border-slate-200 transition-colors whitespace-nowrap cursor-pointer ${
                  taxBasis === 'pre'
                    ? 'bg-slate-900 text-white'
                    : 'bg-white text-slate-600 hover:text-slate-900'
                }`}
              >
                Pre-Tax
              </button>
            </div>
          )}
          <button
            type="button"
            onClick={() => setShowSpy((s) => !s)}
            className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              showSpy
                ? 'bg-slate-900 text-white border-slate-900'
                : 'bg-white text-slate-600 border-slate-200 hover:text-slate-900'
            }`}
          >
            {showSpy ? 'SPY On' : 'SPY Off'}
          </button>
          <button
            type="button"
            disabled={!hasQqqData}
            onClick={() => setShowQqq((q) => !q)}
            title={hasQqqData ? undefined : 'No QQQ benchmark points in this snapshot'}
            className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed ${
              hasQqqData && showQqq
                ? 'bg-sky-700 text-white border-sky-700'
                : 'bg-white text-slate-600 border-slate-200 hover:text-slate-900'
            }`}
          >
            {hasQqqData ? (showQqq ? 'QQQ On' : 'QQQ Off') : 'QQQ N/A'}
          </button>
          <button
            type="button"
            disabled={!hasQldData}
            onClick={() => setShowQld((q) => !q)}
            title={hasQldData ? undefined : 'No QLD benchmark points in this snapshot'}
            className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed ${
              hasQldData && showQld
                ? 'bg-orange-600 text-white border-orange-600'
                : 'bg-white text-slate-600 border-slate-200 hover:text-slate-900'
            }`}
          >
            {hasQldData ? (showQld ? 'QLD On' : 'QLD Off') : 'QLD N/A'}
          </button>
          <button
            type="button"
            disabled={!hasTqqqData}
            onClick={() => setShowTqqq((q) => !q)}
            title={hasTqqqData ? undefined : 'No TQQQ benchmark points in this snapshot'}
            className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed ${
              hasTqqqData && showTqqq
                ? 'bg-fuchsia-700 text-white border-fuchsia-700'
                : 'bg-white text-slate-600 border-slate-200 hover:text-slate-900'
            }`}
          >
            {hasTqqqData ? (showTqqq ? 'TQQQ On' : 'TQQQ Off') : 'TQQQ N/A'}
          </button>
        </div>
      </div>

      <div className="mt-4 overflow-x-auto">
        <div className="min-w-[640px]">
          <svg
            viewBox={`0 0 ${width} ${eqHeight}`}
            className="w-full h-auto block cursor-crosshair"
            onMouseMove={handleSvgMouseMove}
            onMouseLeave={() => setHoverIndex(null)}
          >
            {chartStats.yTicks.map((tick, idx) => (
              <g key={idx}>
                <line
                  x1={padL}
                  x2={width - padR}
                  y1={tick.y}
                  y2={tick.y}
                  stroke="#F1F5F9"
                  strokeWidth="1"
                />
                <text
                  x={padL - 8}
                  y={tick.y + 4}
                  textAnchor="end"
                  className="fill-slate-400 text-[10px] font-mono tabular-nums"
                >
                  ${Math.round(tick.val).toLocaleString('en-US')}
                </text>
              </g>
            ))}

            {showSpy && chartStats.spyPath && (
              <path
                d={chartStats.spyPath}
                fill="none"
                stroke="#94A3B8"
                strokeWidth="1.5"
                strokeDasharray="4 4"
              />
            )}

            {showQqq && hasQqqData && chartStats.qqqPath && (
              <path
                d={chartStats.qqqPath}
                fill="none"
                stroke="#0284C7"
                strokeWidth="1.5"
                strokeDasharray="2 3"
              />
            )}

            {showQld && hasQldData && chartStats.qldPath && (
              <path
                d={chartStats.qldPath}
                fill="none"
                stroke="#EA580C"
                strokeWidth="1.5"
                strokeDasharray="6 3 2 3"
              />
            )}

            {showTqqq && hasTqqqData && chartStats.tqqqPath && (
              <path
                d={chartStats.tqqqPath}
                fill="none"
                stroke="#C026D3"
                strokeWidth="1.4"
                strokeDasharray="3 2"
              />
            )}

            {chartStats.alignedSeries.map((s, idx) =>
              s.path ? (
                <path
                  key={s.id}
                  d={s.path}
                  fill="none"
                  stroke={s.color}
                  strokeWidth={idx === 0 ? '2.25' : '2'}
                />
              ) : null
            )}

            {/* Crosshair */}
            <line
              x1={chartStats.xAt(activeIdx)}
              x2={chartStats.xAt(activeIdx)}
              y1={padT}
              y2={eqHeight - padB}
              stroke="#CBD5E1"
              strokeWidth="1"
              strokeDasharray="3 3"
            />
            {showSpy && activeSpy !== null && (
              <circle
                cx={chartStats.xAt(activeIdx)}
                cy={chartStats.yEqAt(activeSpy)}
                r="3.2"
                fill="#94A3B8"
                stroke="#FFFFFF"
                strokeWidth="1.2"
              />
            )}
            {showQqq && hasQqqData && activeQqq !== null && (
              <circle
                cx={chartStats.xAt(activeIdx)}
                cy={chartStats.yEqAt(activeQqq)}
                r="3.2"
                fill="#0284C7"
                stroke="#FFFFFF"
                strokeWidth="1.2"
              />
            )}
            {showQld && hasQldData && activeQld !== null && (
              <circle
                cx={chartStats.xAt(activeIdx)}
                cy={chartStats.yEqAt(activeQld)}
                r="3.2"
                fill="#EA580C"
                stroke="#FFFFFF"
                strokeWidth="1.2"
              />
            )}
            {showTqqq && hasTqqqData && activeTqqq !== null && (
              <circle
                cx={chartStats.xAt(activeIdx)}
                cy={chartStats.yEqAt(activeTqqq)}
                r="3.2"
                fill="#C026D3"
                stroke="#FFFFFF"
                strokeWidth="1.2"
              />
            )}
            {chartStats.alignedSeries.map((s) => {
              const val = s.values[activeIdx];
              if (val === null || val === undefined) return null;
              return (
                <circle
                  key={s.id}
                  cx={chartStats.xAt(activeIdx)}
                  cy={chartStats.yEqAt(val)}
                  r="4"
                  fill={s.color}
                  stroke="#FFFFFF"
                  strokeWidth="1.5"
                />
              );
            })}
          </svg>

          {/* Underwater Drawdown Chart */}
          <svg
            viewBox={`0 0 ${width} ${ddHeight}`}
            className="w-full h-auto block mt-1 cursor-crosshair"
            onMouseMove={handleSvgMouseMove}
            onMouseLeave={() => setHoverIndex(null)}
          >
            <line x1={padL} x2={width - padR} y1={8} y2={8} stroke="#E2E8F0" strokeWidth="1" />
            <text x={padL - 8} y={12} textAnchor="end" className="fill-slate-400 text-[10px] font-mono tabular-nums">
              0.0%
            </text>
            <text
              x={padL - 8}
              y={ddHeight - 14}
              textAnchor="end"
              className="fill-red-600 text-[10px] font-mono tabular-nums"
            >
              -{chartStats.maxDd.toFixed(1)}%
            </text>
            {chartStats.ddAreaPath && (
              <path d={chartStats.ddAreaPath} fill="#DC2626" fillOpacity="0.14" />
            )}
            {chartStats.ddLinePath && (
              <path d={chartStats.ddLinePath} fill="none" stroke="#DC2626" strokeWidth="1.5" />
            )}

            {/* X-Axis date labels */}
            {(() => {
              const len = chartStats.timeline.length;
              const targetTicks = Math.min(len, len > 500 ? 7 : len > 60 ? 5 : 3);
              const tickIndices = new Set<number>();
              if (len <= 1) {
                tickIndices.add(0);
              } else {
                for (let t = 0; t < targetTicks; t += 1) {
                  tickIndices.add(Math.round((t / (targetTicks - 1)) * (len - 1)));
                }
              }
              return Array.from(tickIndices).map((idx) => {
                const d = chartStats.timeline[idx];
                const label = len > 500 ? d.slice(0, 4) : d;
                const anchor = idx === 0 ? 'start' : idx === len - 1 ? 'end' : 'middle';
                return (
                  <text
                    key={`${d}-${idx}`}
                    x={chartStats.xAt(idx)}
                    y={ddHeight - 2}
                    textAnchor={anchor}
                    className="fill-slate-400 text-[10px] font-mono tabular-nums"
                  >
                    {label}
                  </text>
                );
              });
            })()}
          </svg>
        </div>
      </div>

      <div className="mt-3 pt-3 border-t border-slate-100 flex flex-wrap items-center gap-6 text-xs text-slate-600">
        {chartStats.alignedSeries.map((s) => (
          <span key={s.id} className="inline-flex items-center gap-2">
            <span className="w-3 h-0.5 inline-block" style={{ backgroundColor: s.color }} />
            <span>{s.label} {useAfterTax ? '(After-Exit-Tax)' : '(Realized Tax Only)'}</span>
          </span>
        ))}
        {showSpy && (
          <span className="inline-flex items-center gap-2">
            <span className="w-3 h-0.5 border-t border-dashed border-slate-400 inline-block" />
            <span>{useAfterTax ? 'SPY After-Tax ($100k Normalized)' : 'SPY Benchmark ($100k Normalized)'}</span>
          </span>
        )}
        {showQqq && hasQqqData && (
          <span className="inline-flex items-center gap-2">
            <span className="w-3 h-0.5 border-t border-dotted border-sky-600 inline-block" />
            <span>{useAfterTax ? 'QQQ After-Tax ($100k Normalized)' : 'QQQ Benchmark ($100k Normalized)'}</span>
          </span>
        )}
        {showQld && hasQldData && (
          <span className="inline-flex items-center gap-2">
            <span className="w-3 h-0.5 border-t border-dashed border-orange-600 inline-block" />
            <span>{useAfterTax ? 'QLD After-Tax ($100k Normalized)' : 'QLD Benchmark ($100k Normalized)'}</span>
          </span>
        )}
        {showTqqq && hasTqqqData && (
          <span className="inline-flex items-center gap-2">
            <span className="w-3 h-0.5 border-t border-dotted border-fuchsia-600 inline-block" />
            <span>{useAfterTax ? 'TQQQ After-Tax ($100k Normalized)' : 'TQQQ Benchmark ($100k Normalized)'}</span>
          </span>
        )}
        <span className="inline-flex items-center gap-2">
          <span className="w-3 h-0.5 bg-red-600 inline-block" />
          <span>Underwater Drawdown % ({chartStats.ddSeriesObj.label})</span>
        </span>
      </div>
    </div>
  );
}
