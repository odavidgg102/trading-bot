export interface StopRatchetEvent {
  ticker?: string;
  date: string;
  old_stop: number;
  new_stop: number;
  reason?: string;
  range_start?: string;
  range_end?: string;
  range_top?: number;
  range_bottom?: number;
  scan_length?: number;
  compression_rank?: number | null;
  drift?: number | null;
  containment?: number | null;
  top_touches?: number;
  bottom_touches?: number;
}

export interface OpenPosition {
  ticker: string;
  sector: string;
  shares: number;
  entry_date: string;
  entry_price: number;
  current_price: number;
  entry_commission: number;
  entry_fx: number;
  initial_stop: number;
  current_stop: number;
  consol_high: number;
  last_range_end_date: string;
  bars_held: number;
  unrealized_pnl_usd: number;
  unrealized_pnl_pct: number;
  potential: number;
  conviction: number;
  headroom_r: number;
  is_recovery_base: boolean;
  is_cash_sweep?: boolean;
  pattern_type?: string;
  near_52w_high?: number;
  prior_drawdown_pct?: number;
  trough_age?: number;
  stop_distance_pct?: number;
  allocated_weight_pct?: number;
  sma200?: number;
  atr14?: number;
  turnaround_score?: number;
  turnaround_lead_score?: number;
  rs_126_sharpe?: number;
  accum_ratio?: number;
  contraction_ratio?: number;
  spy_ret_126_pct?: number;
  excess_ret_126_pct?: number;
  down_bars_1y?: number;
  consol_low?: number;
  peak_close?: number;
  f_score?: number;
  f_available?: number;
  f_score_norm?: number;
  fund_filed_date?: string;
  fund_lead_score?: number;
  gross_profitability?: number;
  rev_growth_pct?: number;
  share_dilution_pct?: number;
  stop_history: StopRatchetEvent[];
}

export interface ClosedTrade {
  ticker: string;
  sector: string;
  shares: number;
  entry_date: string;
  exit_date: string;
  entry_price: number;
  exit_price: number;
  initial_stop: number;
  final_stop: number;
  entry_commission: number;
  exit_commission: number;
  entry_fx: number;
  exit_fx: number;
  gross_usd_gain: number;
  net_usd_gain: number;
  r_multiple: number;
  exit_reason:
    | 'INITIAL_STOP'
    | 'TRAILING_CONSOL_STOP'
    | 'GAP_DOWN_STOP'
    | 'TRAILING_GAP_STOP'
    | 'TEST_PERIOD_CLOSE'
    | string;
  duration_days: number;
  duration_bars: number;
  stop_history: StopRatchetEvent[];
  entry_cost_usd: number;
  exit_proceeds_usd: number;
  entry_cost_ils: number;
  exit_proceeds_ils: number;
  nominal_ils_gain: number;
  usd_gain_in_exit_ils: number;
  real_gain_ils: number;
  deductible_loss_ils: number;
  fx_component_ils: number;
  tax_year: number;
  carryforward_before_ils: number;
  carryforward_after_ils: number;
  loss_offset_applied_ils: number;
  tax_delta_ils: number;
  tax_delta_usd: number;
  is_cash_sweep?: boolean;
}

export interface EquityPoint {
  date: string;
  equity: number;
  equity_after_exit_tax?: number;
  cash: number;
  invested: number;
  drawdown_pct: number;
  cumulative_tax_usd: number;
  benchmark_spy_norm: number;
  benchmark_spy_after_tax?: number;
  benchmark_qqq_norm?: number;
  benchmark_qqq_after_tax?: number;
  benchmark_qld_norm?: number;
  benchmark_qld_after_tax?: number;
  benchmark_tqqq_norm?: number;
  benchmark_tqqq_after_tax?: number;
}

export interface TaxLedgerSnapshot {
  tax_rate: number;
  current_tax_year: number | null;
  prior_year_loss_carryforward_ils: number;
  ytd_real_gains_ils: number;
  ytd_deductible_losses_ils: number;
  ytd_tax_paid_ils: number;
  active_loss_carryforward_ils: number;
  cumulative_tax_paid_ils: number;
  cumulative_tax_paid_usd: number;
  yearly_history: Array<{
    year: number;
    real_gains_ils: number;
    deductible_losses_ils: number;
    prior_carryforward_used_ils: number;
    tax_paid_ils: number;
    ending_carryforward_ils: number;
  }>;
}

export interface PortfolioSummary {
  initial_capital: number;
  cash: number;
  invested_value: number;
  total_equity: number;
  total_profit_usd: number;
  total_return_pct: number;
  cagr_pct?: number;
  calmar_ratio?: number;
  estimated_exit_tax_usd?: number;
  after_exit_tax_equity?: number;
  after_exit_tax_return_pct?: number;
  spy_pre_tax_equity?: number;
  spy_after_tax_equity?: number | null;
  spy_after_tax_return_pct?: number | null;
  qqq_pre_tax_equity?: number | null;
  qqq_after_tax_equity?: number | null;
  qqq_after_tax_return_pct?: number | null;
  qld_pre_tax_equity?: number | null;
  qld_after_tax_equity?: number | null;
  qld_after_tax_return_pct?: number | null;
  tqqq_pre_tax_equity?: number | null;
  tqqq_after_tax_equity?: number | null;
  tqqq_after_tax_return_pct?: number | null;
  total_trades: number;
  closed_trades_count?: number;
  open_positions_count?: number;
  stock_positions_count?: number;
  cash_sweep_value?: number;
  wins: number;
  losses: number;
  realized_wins?: number;
  realized_losses?: number;
  open_wins?: number;
  open_losses?: number;
  realized_pnl_usd?: number;
  unrealized_pnl_usd?: number;
  win_rate_pct: number;
  profit_factor: number;
  avg_win_usd: number;
  avg_loss_usd: number;
  payoff_ratio: number;
  avg_r_multiple: number;
  avg_duration_days: number;
  avg_duration_bars: number;
  current_drawdown_usd: number;
  current_drawdown_pct: number;
  max_drawdown_usd: number;
  max_drawdown_pct: number;
  sharpe_ratio: number;
  paid_tax_usd: number;
  paid_tax_ils: number;
  active_loss_carryforward_ils: number;
  total_commissions_usd: number;
}

export interface PortfolioMetadata {
  timeframe: 'daily' | 'weekly';
  tf_code: '1D' | '1W';
  strategy?: string;
  account_id?: string;
  initial_capital: number;
  max_positions: number;
  risk_pct_per_trade: number;
  sizing_rule?: string;
  slippage_bps: number;
  commission_rule: string;
  execution_timezone: string;
  entry_fill_mode: string;
  last_processed_date: string | null;
  mode: string;
}

export interface CandidateDiagnostic {
  ticker: string;
  conviction: number;
  potential: number;
  headroom_r: number;
  sector: string;
  sector_rs_pct: number | null;
  is_recovery_base: boolean;
  cleanliness_score: number;
}

export interface PortfolioState {
  schema_version: string;
  metadata: PortfolioMetadata;
  cash: number;
  open_positions: OpenPosition[];
  closed_trades: ClosedTrade[];
  tax_ledger: TaxLedgerSnapshot;
  equity_curve: EquityPoint[];
  summary: PortfolioSummary;
  last_run_report: {
    session_date?: string;
    signals_detected?: number;
    top_candidates?: CandidateDiagnostic[];
    new_entries?: Array<Record<string, unknown>>;
    new_exits?: ClosedTrade[];
    stop_ratchets?: StopRatchetEvent[];
    telegram_text?: string;
  };
}

export type DashboardTab = 'overview' | 'positions' | 'tax' | 'scanner';

export function getAccountKey(state: PortfolioState): string {
  return (
    state.metadata.account_id?.trim() ||
    state.metadata.strategy?.trim() ||
    state.metadata.timeframe
  );
}

export function formatAccountLabel(state: PortfolioState): string {
  const id = state.metadata.account_id?.trim() || state.metadata.strategy?.trim();
  const tfCode = state.metadata.tf_code || (state.metadata.timeframe === 'weekly' ? '1W' : '1D');
  return id ? `${id} (${tfCode})` : `${state.metadata.timeframe === 'weekly' ? 'Weekly' : 'Daily'} (${tfCode})`;
}

function finiteNum(val: unknown, fallback = 0): number {
  return typeof val === 'number' && Number.isFinite(val) ? val : fallback;
}

function optionalFiniteNum(val: unknown): number | undefined {
  return typeof val === 'number' && Number.isFinite(val) ? val : undefined;
}

export function normalizePortfolioState(raw: unknown): PortfolioState {
  if (!raw || typeof raw !== 'object') {
    throw new Error('File must contain a valid JSON object.');
  }
  const obj = raw as Record<string, unknown>;
  if (!obj.metadata || typeof obj.metadata !== 'object') {
    throw new Error('Missing "metadata" block in JSON.');
  }
  const metaRaw = obj.metadata as Record<string, unknown>;
  if (metaRaw.timeframe !== 'daily' && metaRaw.timeframe !== 'weekly') {
    throw new Error('metadata.timeframe must be either "daily" or "weekly".');
  }
  if (!obj.summary || typeof obj.summary !== 'object') {
    throw new Error('Missing "summary" metrics block.');
  }
  if (!obj.tax_ledger || typeof obj.tax_ledger !== 'object') {
    throw new Error('Missing "tax_ledger" block in JSON.');
  }
  let rawEquityCurve: unknown[];
  if (Array.isArray(obj.equity_curve)) {
    rawEquityCurve = obj.equity_curve;
  } else if (
    obj.equity_curve &&
    typeof obj.equity_curve === 'object' &&
    Array.isArray((obj.equity_curve as Record<string, unknown>).c) &&
    Array.isArray((obj.equity_curve as Record<string, unknown>).r)
  ) {
    const colObj = obj.equity_curve as { c: unknown[]; r: unknown[] };
    const cols = colObj.c.map((k) => String(k));
    rawEquityCurve = colObj.r.map((row) => {
      if (!Array.isArray(row)) return {};
      const rec: Record<string, unknown> = {};
      for (let i = 0; i < cols.length && i < row.length; i++) {
        if (row[i] !== null && row[i] !== undefined) {
          rec[cols[i]] = row[i];
        }
      }
      return rec;
    });
  } else {
    throw new Error('JSON must include open_positions, closed_trades, and equity_curve arrays.');
  }
  if (!Array.isArray(obj.open_positions) || !Array.isArray(obj.closed_trades)) {
    throw new Error('JSON must include open_positions, closed_trades, and equity_curve arrays.');
  }

  const sumRaw = obj.summary as Record<string, unknown>;
  const tlRaw = obj.tax_ledger as Record<string, unknown>;
  const repRaw = obj.last_run_report && typeof obj.last_run_report === 'object'
    ? (obj.last_run_report as Record<string, unknown>)
    : {};

  const timeframe = metaRaw.timeframe;
  const tfCode = metaRaw.tf_code === '1W' || metaRaw.tf_code === '1D'
    ? metaRaw.tf_code
    : timeframe === 'weekly'
    ? '1W'
    : '1D';

  return {
    schema_version: typeof obj.schema_version === 'string' ? obj.schema_version : '1.0',
    metadata: {
      timeframe,
      tf_code: tfCode,
      strategy: typeof metaRaw.strategy === 'string' ? metaRaw.strategy : undefined,
      account_id: typeof metaRaw.account_id === 'string' ? metaRaw.account_id : undefined,
      initial_capital: finiteNum(metaRaw.initial_capital, 100000),
      max_positions: finiteNum(metaRaw.max_positions, 1),
      risk_pct_per_trade: finiteNum(metaRaw.risk_pct_per_trade, 1),
      sizing_rule: typeof metaRaw.sizing_rule === 'string' ? metaRaw.sizing_rule : undefined,
      slippage_bps: finiteNum(metaRaw.slippage_bps, 5),
      commission_rule: typeof metaRaw.commission_rule === 'string' ? metaRaw.commission_rule : 'max($5.00, $0.01/share) per side',
      execution_timezone: typeof metaRaw.execution_timezone === 'string' ? metaRaw.execution_timezone : 'Asia/Jerusalem (23:30)',
      entry_fill_mode: typeof metaRaw.entry_fill_mode === 'string' ? metaRaw.entry_fill_mode : 'close',
      last_processed_date: typeof metaRaw.last_processed_date === 'string' ? metaRaw.last_processed_date : null,
      mode: typeof metaRaw.mode === 'string' ? metaRaw.mode : 'backtest',
    },
    cash: finiteNum(obj.cash, 0),
    open_positions: obj.open_positions.map((item) => {
      const p = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>;
      return {
        ticker: String(p.ticker ?? ''),
        sector: String(p.sector ?? ''),
        shares: finiteNum(p.shares, 0),
        entry_date: String(p.entry_date ?? ''),
        entry_price: finiteNum(p.entry_price, 0),
        current_price: finiteNum(p.current_price, finiteNum(p.entry_price, 0)),
        entry_commission: finiteNum(p.entry_commission, 0),
        entry_fx: finiteNum(p.entry_fx, 0),
        initial_stop: finiteNum(p.initial_stop, 0),
        current_stop: finiteNum(p.current_stop, 0),
        consol_high: finiteNum(p.consol_high, 0),
        last_range_end_date: String(p.last_range_end_date ?? ''),
        bars_held: finiteNum(p.bars_held, 0),
        unrealized_pnl_usd: finiteNum(p.unrealized_pnl_usd, 0),
        unrealized_pnl_pct: finiteNum(p.unrealized_pnl_pct, 0),
        potential: finiteNum(p.potential, 0),
        conviction: finiteNum(p.conviction, 0),
        headroom_r: finiteNum(p.headroom_r, 0),
        is_recovery_base: Boolean(p.is_recovery_base),
        is_cash_sweep: Boolean(p.is_cash_sweep),
        ...(typeof p.pattern_type === 'string' ? { pattern_type: p.pattern_type } : {}),
        ...(optionalFiniteNum(p.near_52w_high) !== undefined ? { near_52w_high: optionalFiniteNum(p.near_52w_high) } : {}),
        ...(optionalFiniteNum(p.prior_drawdown_pct) !== undefined ? { prior_drawdown_pct: optionalFiniteNum(p.prior_drawdown_pct) } : {}),
        ...(optionalFiniteNum(p.trough_age) !== undefined ? { trough_age: optionalFiniteNum(p.trough_age) } : {}),
        ...(optionalFiniteNum(p.stop_distance_pct) !== undefined ? { stop_distance_pct: optionalFiniteNum(p.stop_distance_pct) } : {}),
        ...(optionalFiniteNum(p.allocated_weight_pct) !== undefined ? { allocated_weight_pct: optionalFiniteNum(p.allocated_weight_pct) } : {}),
        ...(optionalFiniteNum(p.sma200) !== undefined ? { sma200: optionalFiniteNum(p.sma200) } : {}),
        ...(optionalFiniteNum(p.atr14) !== undefined ? { atr14: optionalFiniteNum(p.atr14) } : {}),
        ...(optionalFiniteNum(p.turnaround_score) !== undefined ? { turnaround_score: optionalFiniteNum(p.turnaround_score) } : {}),
        ...(optionalFiniteNum(p.turnaround_lead_score) !== undefined ? { turnaround_lead_score: optionalFiniteNum(p.turnaround_lead_score) } : {}),
        ...(optionalFiniteNum(p.rs_126_sharpe) !== undefined ? { rs_126_sharpe: optionalFiniteNum(p.rs_126_sharpe) } : {}),
        ...(optionalFiniteNum(p.accum_ratio) !== undefined ? { accum_ratio: optionalFiniteNum(p.accum_ratio) } : {}),
        ...(optionalFiniteNum(p.contraction_ratio) !== undefined ? { contraction_ratio: optionalFiniteNum(p.contraction_ratio) } : {}),
        ...(optionalFiniteNum(p.spy_ret_126_pct) !== undefined ? { spy_ret_126_pct: optionalFiniteNum(p.spy_ret_126_pct) } : {}),
        ...(optionalFiniteNum(p.excess_ret_126_pct) !== undefined ? { excess_ret_126_pct: optionalFiniteNum(p.excess_ret_126_pct) } : {}),
        ...(optionalFiniteNum(p.down_bars_1y) !== undefined ? { down_bars_1y: optionalFiniteNum(p.down_bars_1y) } : {}),
        ...(optionalFiniteNum(p.consol_low) !== undefined ? { consol_low: optionalFiniteNum(p.consol_low) } : {}),
        ...(optionalFiniteNum(p.peak_close) !== undefined ? { peak_close: optionalFiniteNum(p.peak_close) } : {}),
        ...(optionalFiniteNum(p.f_score) !== undefined ? { f_score: optionalFiniteNum(p.f_score) } : {}),
        ...(optionalFiniteNum(p.f_available) !== undefined ? { f_available: optionalFiniteNum(p.f_available) } : {}),
        ...(optionalFiniteNum(p.f_score_norm) !== undefined ? { f_score_norm: optionalFiniteNum(p.f_score_norm) } : {}),
        ...(typeof p.fund_filed_date === 'string' ? { fund_filed_date: p.fund_filed_date } : {}),
        ...(optionalFiniteNum(p.fund_lead_score) !== undefined ? { fund_lead_score: optionalFiniteNum(p.fund_lead_score) } : {}),
        ...(optionalFiniteNum(p.gross_profitability) !== undefined ? { gross_profitability: optionalFiniteNum(p.gross_profitability) } : {}),
        ...(optionalFiniteNum(p.rev_growth_pct) !== undefined ? { rev_growth_pct: optionalFiniteNum(p.rev_growth_pct) } : {}),
        ...(optionalFiniteNum(p.share_dilution_pct) !== undefined ? { share_dilution_pct: optionalFiniteNum(p.share_dilution_pct) } : {}),
        stop_history: Array.isArray(p.stop_history) ? (p.stop_history as StopRatchetEvent[]) : [],
      };
    }),
    closed_trades: obj.closed_trades.map((item) => {
      const t = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>;
      return {
        ticker: String(t.ticker ?? ''),
        sector: String(t.sector ?? ''),
        shares: finiteNum(t.shares, 0),
        entry_date: String(t.entry_date ?? ''),
        exit_date: String(t.exit_date ?? ''),
        entry_price: finiteNum(t.entry_price, 0),
        exit_price: finiteNum(t.exit_price, 0),
        initial_stop: finiteNum(t.initial_stop, 0),
        final_stop: finiteNum(t.final_stop, 0),
        entry_commission: finiteNum(t.entry_commission, 0),
        exit_commission: finiteNum(t.exit_commission, 0),
        entry_fx: finiteNum(t.entry_fx, 0),
        exit_fx: finiteNum(t.exit_fx, 0),
        gross_usd_gain: finiteNum(t.gross_usd_gain, 0),
        net_usd_gain: finiteNum(t.net_usd_gain, 0),
        r_multiple: finiteNum(t.r_multiple, 0),
        exit_reason: String(t.exit_reason ?? ''),
        duration_days: finiteNum(t.duration_days, 0),
        duration_bars: finiteNum(t.duration_bars, 0),
        stop_history: Array.isArray(t.stop_history) ? (t.stop_history as StopRatchetEvent[]) : [],
        entry_cost_usd: finiteNum(t.entry_cost_usd, 0),
        exit_proceeds_usd: finiteNum(t.exit_proceeds_usd, 0),
        entry_cost_ils: finiteNum(t.entry_cost_ils, 0),
        exit_proceeds_ils: finiteNum(t.exit_proceeds_ils, 0),
        nominal_ils_gain: finiteNum(t.nominal_ils_gain, 0),
        usd_gain_in_exit_ils: finiteNum(t.usd_gain_in_exit_ils, 0),
        real_gain_ils: finiteNum(t.real_gain_ils, 0),
        deductible_loss_ils: finiteNum(t.deductible_loss_ils, 0),
        fx_component_ils: finiteNum(t.fx_component_ils, 0),
        tax_year: finiteNum(t.tax_year, 0),
        carryforward_before_ils: finiteNum(t.carryforward_before_ils, 0),
        carryforward_after_ils: finiteNum(t.carryforward_after_ils, 0),
        loss_offset_applied_ils: finiteNum(t.loss_offset_applied_ils, 0),
        tax_delta_ils: finiteNum(t.tax_delta_ils, 0),
        tax_delta_usd: finiteNum(t.tax_delta_usd, 0),
        is_cash_sweep: Boolean(t.is_cash_sweep) || t.exit_reason === 'CASH_SWEEP_FUND_ENTRY',
      };
    }),
    tax_ledger: {
      tax_rate: finiteNum(tlRaw.tax_rate, 0.25),
      current_tax_year: typeof tlRaw.current_tax_year === 'number' && Number.isFinite(tlRaw.current_tax_year) ? tlRaw.current_tax_year : null,
      prior_year_loss_carryforward_ils: finiteNum(tlRaw.prior_year_loss_carryforward_ils, 0),
      ytd_real_gains_ils: finiteNum(tlRaw.ytd_real_gains_ils, 0),
      ytd_deductible_losses_ils: finiteNum(tlRaw.ytd_deductible_losses_ils, 0),
      ytd_tax_paid_ils: finiteNum(tlRaw.ytd_tax_paid_ils, 0),
      active_loss_carryforward_ils: finiteNum(tlRaw.active_loss_carryforward_ils, 0),
      cumulative_tax_paid_ils: finiteNum(tlRaw.cumulative_tax_paid_ils, 0),
      cumulative_tax_paid_usd: finiteNum(tlRaw.cumulative_tax_paid_usd, 0),
      yearly_history: Array.isArray(tlRaw.yearly_history)
        ? (tlRaw.yearly_history as TaxLedgerSnapshot['yearly_history'])
        : [],
    },
    equity_curve: rawEquityCurve.map((item) => {
      const pt = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>;
      const eqAfterTax = optionalFiniteNum(pt.equity_after_exit_tax);
      const spyAfterTax = optionalFiniteNum(pt.benchmark_spy_after_tax);
      const qqqVal = optionalFiniteNum(pt.benchmark_qqq_norm);
      const qqqAfterTax = optionalFiniteNum(pt.benchmark_qqq_after_tax);
      const qldVal = optionalFiniteNum(pt.benchmark_qld_norm);
      const qldAfterTax = optionalFiniteNum(pt.benchmark_qld_after_tax);
      const tqqqVal = optionalFiniteNum(pt.benchmark_tqqq_norm);
      const tqqqAfterTax = optionalFiniteNum(pt.benchmark_tqqq_after_tax);
      return {
        date: String(pt.date ?? ''),
        equity: finiteNum(pt.equity, 0),
        ...(eqAfterTax !== undefined ? { equity_after_exit_tax: eqAfterTax } : {}),
        cash: finiteNum(pt.cash, 0),
        invested: finiteNum(pt.invested, 0),
        drawdown_pct: finiteNum(pt.drawdown_pct, 0),
        cumulative_tax_usd: finiteNum(pt.cumulative_tax_usd, 0),
        benchmark_spy_norm: finiteNum(pt.benchmark_spy_norm, 100000),
        ...(spyAfterTax !== undefined ? { benchmark_spy_after_tax: spyAfterTax } : {}),
        ...(qqqVal !== undefined ? { benchmark_qqq_norm: qqqVal } : {}),
        ...(qqqAfterTax !== undefined ? { benchmark_qqq_after_tax: qqqAfterTax } : {}),
        ...(qldVal !== undefined ? { benchmark_qld_norm: qldVal } : {}),
        ...(qldAfterTax !== undefined ? { benchmark_qld_after_tax: qldAfterTax } : {}),
        ...(tqqqVal !== undefined ? { benchmark_tqqq_norm: tqqqVal } : {}),
        ...(tqqqAfterTax !== undefined ? { benchmark_tqqq_after_tax: tqqqAfterTax } : {}),
      };
    }),
    summary: {
      initial_capital: finiteNum(sumRaw.initial_capital, 100000),
      cash: finiteNum(sumRaw.cash, 0),
      invested_value: finiteNum(sumRaw.invested_value, 0),
      total_equity: finiteNum(sumRaw.total_equity, 0),
      total_profit_usd: finiteNum(sumRaw.total_profit_usd, 0),
      total_return_pct: finiteNum(sumRaw.total_return_pct, 0),
      ...(optionalFiniteNum(sumRaw.cagr_pct) !== undefined ? { cagr_pct: optionalFiniteNum(sumRaw.cagr_pct) } : {}),
      ...(optionalFiniteNum(sumRaw.calmar_ratio) !== undefined ? { calmar_ratio: optionalFiniteNum(sumRaw.calmar_ratio) } : {}),
      ...(optionalFiniteNum(sumRaw.estimated_exit_tax_usd) !== undefined ? { estimated_exit_tax_usd: optionalFiniteNum(sumRaw.estimated_exit_tax_usd) } : {}),
      ...(optionalFiniteNum(sumRaw.after_exit_tax_equity) !== undefined ? { after_exit_tax_equity: optionalFiniteNum(sumRaw.after_exit_tax_equity) } : {}),
      ...(optionalFiniteNum(sumRaw.after_exit_tax_return_pct) !== undefined ? { after_exit_tax_return_pct: optionalFiniteNum(sumRaw.after_exit_tax_return_pct) } : {}),
      ...(optionalFiniteNum(sumRaw.spy_pre_tax_equity) !== undefined ? { spy_pre_tax_equity: optionalFiniteNum(sumRaw.spy_pre_tax_equity) } : {}),
      ...(sumRaw.spy_after_tax_equity !== undefined ? { spy_after_tax_equity: optionalFiniteNum(sumRaw.spy_after_tax_equity) ?? null } : {}),
      ...(sumRaw.spy_after_tax_return_pct !== undefined ? { spy_after_tax_return_pct: optionalFiniteNum(sumRaw.spy_after_tax_return_pct) ?? null } : {}),
      ...(sumRaw.qqq_pre_tax_equity !== undefined ? { qqq_pre_tax_equity: optionalFiniteNum(sumRaw.qqq_pre_tax_equity) ?? null } : {}),
      ...(sumRaw.qqq_after_tax_equity !== undefined ? { qqq_after_tax_equity: optionalFiniteNum(sumRaw.qqq_after_tax_equity) ?? null } : {}),
      ...(sumRaw.qqq_after_tax_return_pct !== undefined ? { qqq_after_tax_return_pct: optionalFiniteNum(sumRaw.qqq_after_tax_return_pct) ?? null } : {}),
      ...(sumRaw.qld_pre_tax_equity !== undefined ? { qld_pre_tax_equity: optionalFiniteNum(sumRaw.qld_pre_tax_equity) ?? null } : {}),
      ...(sumRaw.qld_after_tax_equity !== undefined ? { qld_after_tax_equity: optionalFiniteNum(sumRaw.qld_after_tax_equity) ?? null } : {}),
      ...(sumRaw.qld_after_tax_return_pct !== undefined ? { qld_after_tax_return_pct: optionalFiniteNum(sumRaw.qld_after_tax_return_pct) ?? null } : {}),
      ...(sumRaw.tqqq_pre_tax_equity !== undefined ? { tqqq_pre_tax_equity: optionalFiniteNum(sumRaw.tqqq_pre_tax_equity) ?? null } : {}),
      ...(sumRaw.tqqq_after_tax_equity !== undefined ? { tqqq_after_tax_equity: optionalFiniteNum(sumRaw.tqqq_after_tax_equity) ?? null } : {}),
      ...(sumRaw.tqqq_after_tax_return_pct !== undefined ? { tqqq_after_tax_return_pct: optionalFiniteNum(sumRaw.tqqq_after_tax_return_pct) ?? null } : {}),
      total_trades: finiteNum(sumRaw.total_trades, 0),
      closed_trades_count: finiteNum(sumRaw.closed_trades_count, finiteNum(sumRaw.total_trades, 0)),
      open_positions_count: finiteNum(sumRaw.open_positions_count, obj.open_positions.length),
      ...(optionalFiniteNum(sumRaw.stock_positions_count) !== undefined ? { stock_positions_count: optionalFiniteNum(sumRaw.stock_positions_count) } : {}),
      ...(optionalFiniteNum(sumRaw.cash_sweep_value) !== undefined ? { cash_sweep_value: optionalFiniteNum(sumRaw.cash_sweep_value) } : {}),
      wins: finiteNum(sumRaw.wins, 0),
      losses: finiteNum(sumRaw.losses, 0),
      ...(optionalFiniteNum(sumRaw.realized_wins) !== undefined ? { realized_wins: optionalFiniteNum(sumRaw.realized_wins) } : {}),
      ...(optionalFiniteNum(sumRaw.realized_losses) !== undefined ? { realized_losses: optionalFiniteNum(sumRaw.realized_losses) } : {}),
      ...(optionalFiniteNum(sumRaw.open_wins) !== undefined ? { open_wins: optionalFiniteNum(sumRaw.open_wins) } : {}),
      ...(optionalFiniteNum(sumRaw.open_losses) !== undefined ? { open_losses: optionalFiniteNum(sumRaw.open_losses) } : {}),
      ...(optionalFiniteNum(sumRaw.realized_pnl_usd) !== undefined ? { realized_pnl_usd: optionalFiniteNum(sumRaw.realized_pnl_usd) } : {}),
      ...(optionalFiniteNum(sumRaw.unrealized_pnl_usd) !== undefined ? { unrealized_pnl_usd: optionalFiniteNum(sumRaw.unrealized_pnl_usd) } : {}),
      win_rate_pct: finiteNum(sumRaw.win_rate_pct, 0),
      profit_factor: finiteNum(sumRaw.profit_factor, 0),
      avg_win_usd: finiteNum(sumRaw.avg_win_usd, 0),
      avg_loss_usd: finiteNum(sumRaw.avg_loss_usd, 0),
      payoff_ratio: finiteNum(sumRaw.payoff_ratio, 0),
      avg_r_multiple: finiteNum(sumRaw.avg_r_multiple, 0),
      avg_duration_days: finiteNum(sumRaw.avg_duration_days, 0),
      avg_duration_bars: finiteNum(sumRaw.avg_duration_bars, 0),
      current_drawdown_usd: finiteNum(sumRaw.current_drawdown_usd, 0),
      current_drawdown_pct: finiteNum(sumRaw.current_drawdown_pct, 0),
      max_drawdown_usd: finiteNum(sumRaw.max_drawdown_usd, 0),
      max_drawdown_pct: finiteNum(sumRaw.max_drawdown_pct, 0),
      sharpe_ratio: finiteNum(sumRaw.sharpe_ratio, 0),
      paid_tax_usd: finiteNum(sumRaw.paid_tax_usd, 0),
      paid_tax_ils: finiteNum(sumRaw.paid_tax_ils, 0),
      active_loss_carryforward_ils: finiteNum(sumRaw.active_loss_carryforward_ils, 0),
      total_commissions_usd: finiteNum(sumRaw.total_commissions_usd, 0),
    },
    last_run_report: {
      session_date: typeof repRaw.session_date === 'string' ? repRaw.session_date : undefined,
      signals_detected: typeof repRaw.signals_detected === 'number' ? repRaw.signals_detected : 0,
      top_candidates: Array.isArray(repRaw.top_candidates) ? (repRaw.top_candidates as CandidateDiagnostic[]) : [],
      new_entries: Array.isArray(repRaw.new_entries) ? (repRaw.new_entries as Array<Record<string, unknown>>) : [],
      new_exits: Array.isArray(repRaw.new_exits) ? (repRaw.new_exits as ClosedTrade[]) : [],
      stop_ratchets: Array.isArray(repRaw.stop_ratchets) ? (repRaw.stop_ratchets as StopRatchetEvent[]) : [],
      telegram_text: typeof repRaw.telegram_text === 'string' ? repRaw.telegram_text : undefined,
    },
  };
}
