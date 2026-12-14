export interface AccountSnapshot {
  cash_available: number;
  cash_frozen: number;
  gold_total_g: number;
  gold_available_g: number;
  gold_frozen_g: number;
  cost_basis_per_g: number | null;
  realized_pnl: number;
  unrealized_pnl: number;
  interest_pending_g: number;
  interest_credited_g: number;
  as_of: string | null;
}

export interface ReconciliationDiscrepancy {
  field_name: string;
  local_value: number | string;
  bank_value: number | string;
  difference: number;
  tolerance: number;
  is_breached: boolean;
}

export interface ReconciliationReport {
  report_id: string;
  as_of: string;
  matched: boolean;
  discrepancies: ReconciliationDiscrepancy[];
  unmatched_local_orders: string[];
  unmatched_bank_orders: string[];
  summary: string;
}

export interface LiveStatusResponse {
  risk_state: "NORMAL" | "NO_NEW_RISK" | "REDUCE_ONLY" | "HALT_RECONCILE" | string;
  kill_switch_active: boolean;
  live_reference_assist_enabled?: boolean;
  basis_reference_product?: string;
  default_initial_cash?: number;
  sell_fee_rate?: number;
  is_trading_session: boolean;
  total_alerts: number;
  pending_alerts: number;
  jd_logged_in: boolean;
  jd_token_expired?: boolean;
  jd_usable_seconds?: number | null;
  jd_token_expires_at?: number | null;
  last_reconciliation: ReconciliationReport | null;
  snapshot: AccountSnapshot;
}

export interface FifoLotItem {
  client_order_id: string;
  bank_order_id?: string | null;
  direction: "BUY" | "SELL";
  lot_status: "HOLDING" | "PARTIAL" | "CLOSED" | "SELL" | "UNFILLED" | string;
  requested_grams: number;
  filled_grams?: number | null;
  remaining_grams: number;
  execution_price?: number | null;
  fee?: number | null;
  lot_pnl?: number | null;
  timestamp?: string | null;
}

export interface FifoSummaryResponse {
  open_position_cost: number;
  open_grams: number;
  open_lot_count: number;
  total_orders: number;
  items: FifoLotItem[];
}

export interface ReferenceProduct {
  code: string;
  name: string;
  unit: "CNY/g" | "CNY/kg" | "USD/oz";
  category: "bank" | "index" | "international" | "sge";
  price_side: "reference" | "buy";
}

export interface ReferenceQuote {
  quote_id: string;
  source_id: string;
  product_code: string;
  unit: "CNY/g" | "CNY/kg" | "USD/oz";
  price_side: "reference" | "buy";
  price: number;
  quote_at: string | null;
  received_at: string;
  available_at: string | null;
  is_tradable: boolean;
  quality_state: "NORMAL" | "STALE" | "GAP" | "ANOMALY" | string;
}

export interface LiveQuoteStatus {
  product_code: string;
  enabled: boolean;
  running: boolean;
  interval_seconds: number;
  records_saved: number;
  failures: number;
  last_attempt_at: string | null;
  last_success_at: string | null;
  last_error: string | null;
  latest: ReferenceQuote | null;
  cny_per_g?: number | null;
  fx_rate_usd_cny?: number | null;
}

export interface AlertPayload {
  alert_id: string;
  decision_id: string;
  created_at: string;
  expires_at: string;
  action: "BUY" | "SELL" | "HOLD" | "ABSTAIN" | string;
  suggested_grams: number;
  current_bid_price: number;
  current_ask_price: number;
  spread: number;
  break_even_price: number;
  net_exit_loss_cny: number;
  horizon_primary: string;
  reason_codes: string[];
  risk_flags: string[];
  state: string;
  disclaimer: string;
  is_reference_estimated?: boolean;
  category?: "LIVE_EXECUTABLE" | "RESEARCH_ONLY" | string;
  user_confirmed_at: string | null;
  user_executed_at: string | null;
}

export interface LiveStrategyPrediction {
  horizon: string;
  expected_net_return: number;
  net_return_lcb: number;
  win_probability: number;
  uncertainty: number;
}

export interface LiveStrategyDecision {
  decision_id: string;
  action: "BUY" | "SELL" | "HOLD" | "ABSTAIN" | string;
  delta_g: number;
  horizon_primary: string;
  expected_net_return: number | null;
  net_return_lcb: number | null;
  risk_flags: string[];
  reason_codes: string[];
}

export interface LiveStrategyResult {
  strategy_id: string;
  strategy_label: string;
  session_mode: "asia" | "europe" | "us" | "fused" | null;
  model_id: string | null;
  is_primary: boolean;
  holdout_verified: boolean;
  verification_note: string;
  prediction: LiveStrategyPrediction | null;
  raw_decision: LiveStrategyDecision | null;
  approved_decision: LiveStrategyDecision | null;
  risk_violations: string[];
  alert: AlertPayload | null;
  message: string;
}

export interface LiveStepResult {
  as_of: string;
  product_code: string;
  quote_id: string | null;
  risk_state: string;
  kill_switch_active: boolean;
  risk_violations: string[];
  alert: AlertPayload | null;
  strategy_results?: LiveStrategyResult[];
  reference_quote: ReferenceQuote | null;
  is_reference_estimated?: boolean;
  snapshot: AccountSnapshot;
  message: string;
}

export type Evaluation = { at: string; result: LiveStepResult } | { at: string; error: string };

export interface RiskFlagDetail {
  flag: string;
  kind: "news" | "macro" | "system";
  event_id?: string | null;
  event_type?: string | null;
  title: string;
  summary?: string | null;
  severity?: number | null;
  published_at?: string | null;
}

export interface JDSimQuantSummary {
  conclusion: string;
  raw_action: string | null;
  approved_action: string | null;
  delta_g: number;
  horizon: string | null;
  expected_net_return: number | null;
  net_return_lcb: number | null;
  win_probability: number | null;
  expected_cost: number | null;
  uncertainty: number | null;
  reason_codes: string[];
  risk_flags: string[];
  risk_flag_details?: RiskFlagDetail[];
  risk_violations: string[];
  quote_id: string | null;
}

export interface JDSimAutoTradeStatus {
  enabled: boolean;
  running: boolean;
  interval_seconds: number;
  product_code: string;
  trade_grams: number;
  bank: string;
  run_count: number;
  trade_count: number;
  last_run_at: string | null;
  last_status: string;
  last_message: string | null;
  last_error: string | null;
  last_quant_summary?: JDSimQuantSummary | null;
}

export interface JDSimTradeRecord {
  trade_id: string;
  direction: "BUY" | "SELL";
  bank_code: string | null;
  bank_name: string;
  executed_at: string;
  grams: number;
  price: number | null;
  source_label: string;
}

export interface JDSimDailyTradesResponse {
  trade_date: string;
  trades: JDSimTradeRecord[];
  is_complete: boolean;
  incomplete_reasons: string[];
  pages_fetched: number;
  skipped_unrecognized: number;
}

export interface JDSimPaperStatusResponse {
  engine: "jd";
  kill_switch_active: boolean;
  account: unknown;
  overview: unknown;
  records: unknown;
  auto_trader?: JDSimAutoTradeStatus;
}

export interface PaperStepResult {
  as_of: string;
  product_code: string;
  quote_id: string | null;
  risk_violations: string[];
  snapshot: AccountSnapshot;
  message: string;
}

export type PredictorBackend = "auto" | "fusion" | "lightgbm" | "qlib" | "timesfm" | "kronos" | "heuristic";
export type ModelFamily = "timesfm" | "kronos" | "hmm" | "fusion_lgb" | "qlib" | "lightgbm" | "gold_unified";
export type ModelStage = "candidate" | "challenger" | "champion" | "archived" | "rollback";

export interface GoldUnifiedVersionVerification {
  family: ModelFamily;
  instrument_id: string;
  target_model_id: string | null;
  active_model_id: string | null;
  serving_family?: ModelFamily | null;
  serving_model_id?: string | null;
  status?: "unconfigured" | "active" | "mismatch";
  matched: boolean;
}

export interface GoldUnifiedShadowRecord {
  as_of: string;
  horizon: string;
  primary_expected_net_return: number;
  challenger_expected_net_return: number;
  expected_return_diff: number;
  primary_model_version: string;
  challenger_model_version: string;
}

export interface GoldUnifiedTrainingJob {
  job_id: string;
  job_type: string;
  status: "queued" | "running" | "succeeded" | "failed";
  progress: number;
  pid: number | null;
  request_json: string;
  artifact_dir: string | null;
  result_json: string | null;
  error: string | null;
  created_at: string;
  updated_at: string;
}

export interface GoldUnifiedTrainRequest {
  snapshot_id: string;
  backbone_family: "timesfm" | "kronos";
  horizons: HoldingPeriod[];
  backbone_checkpoint_sha256?: string;
  feature_version?: string;
  label_version?: string;
  train_ratio?: number;
  cal_ratio?: number;
  num_boost_round?: number;
  min_cal_samples?: number;
  seed?: number;
}

export interface GoldUnifiedStatusResponse {
  version_verification: GoldUnifiedVersionVerification;
  active_model_info: Record<string, unknown> | null;
  shadow_challenger_info: Record<string, unknown> | null;
  shadow_records: GoldUnifiedShadowRecord[];
  jobs: GoldUnifiedTrainingJob[];
}

export interface ModelRegistryEntry {
  model_id: string;
  family: ModelFamily;
  instrument_id: string;
  artifact_dir: string;
  checksum_sha256: string;
  parent_model_ids: string[];
  data_cutoff_at: string | null;
  calibrated_until: string | null;
  metrics: Record<string, number | string | boolean | null>;
  stage: ModelStage;
  created_at: string;
  updated_at: string;
}

export interface ModelPromoteRequest {
  model_id: string;
}

export interface ModelRollbackRequest {
  family: ModelFamily;
  instrument_id: string;
}

export interface ModelSwapResult {
  model_id: string;
  family: ModelFamily;
  instrument_id?: string;
  parent_model_ids?: string[];
  swap_mode: "lightweight" | "backbone_reload";
  stage: ModelStage;
}

export interface ExperimentRunEntry {
  run_id: string;
  experiment_code: string;
  backend: string;
  instrument_id: string;
  metrics: Record<string, number | string | boolean | null>;
  notes: string;
  created_at: string;
}

export type TrainingJobEntry = GoldUnifiedTrainingJob;

export type BaseFactorGroup = "tabular_only" | "timesfm_only" | "kronos_only" | "both_bases";

export type SessionMode = "asia" | "europe" | "us" | "fused";

export type SessionFactorAblation =
  | "baseline"
  | "session_tags"
  | "asia_factors"
  | "europe_factors"
  | "us_factors"
  | "session_stats"
  | "cross_session_factors"
  | "drop_asia"
  | "drop_europe"
  | "drop_us";

export type IntradayExecutionMode = "proxy_v0" | "bank_quote_v1";

export interface SessionDiagnosticsRow {
  bucket: string;
  sample_count: number;
  decision_count: number;
  tradable_bar_count: number;
  tradable_coverage: number;
  bank_quote_bar_count: number;
  bank_quote_coverage: number;
  execution_verified: boolean;
  avg_spread_pct: number;
  avg_slippage_bps: number;
  overnight_gap_count: number;
  avg_abs_overnight_gap_pct: number;
  max_abs_overnight_gap_pct: number;
  observed_bid_ask_bar_count: number;
  observed_bid_ask_coverage: number;
  observed_bid_ask_spread_pct?: number | null;
}

export interface SessionModeDiagnostics {
  session_mode: SessionMode;
  session_ablation: SessionFactorAblation;
  total_bars: number;
  unique_decision_timestamps: number;
  duplicate_overlap_timestamps_removed: number;
  allowed_entry_timestamps: number;
  execution_verified: boolean;
  unverified_sessions: string[];
  by_session: SessionDiagnosticsRow[];
  observed_bid_ask_spread_pct?: number | null;
  observed_bid_ask_coverage: number;
}

export interface FullPipelineExperimentRequest {
  evaluation_mode?: "registered" | "research";
  instrument_id: string;
  kline_product?: string | null;
  kline_interval: "day" | "m60" | "m15";
  kline_source?: string | null;
  as_of?: string | null;
  horizons: HoldingPeriod[];
  spread_pct?: number;
  enable_hmm?: boolean;
  hmm_n_states?: number;
  enable_base_models?: boolean;
  base_factor_group?: BaseFactorGroup;
  frozen_timesfm_model_id?: string | null;
  frozen_kronos_model_id?: string | null;
  require_interval_training_evidence?: boolean;
  replay_fold_index?: number | null;
  frozen_fit_end?: number | null;
  frozen_test_start?: number | null;
  frozen_test_end?: number | null;
  kronos_sample_count?: number;
  base_factor_stride?: number;
  group_dropout_rate?: number;
  num_boost_round?: number;
  learning_rate?: number;
  training_lookback_bars?: number | null;
  training_half_life_samples?: number | null;
  calibration_recent_samples?: number | null;
  training_cutoff_at?: string | null;
  lambda_downside?: number;
  lambda_uncertainty?: number;
  entry_threshold?: number;
  exit_threshold?: number;
  hmm_switch_prob_threshold?: number;
  hmm_entry_penalty?: number;
  vol_adaptive_threshold_scale?: number;
  trailing_stop_vol_mult?: number;
  take_profit_vol_mult?: number;
  trailing_stop_vol_scale?: "bar" | "daily_atr";
  regime_drawdown_gate_pct?: number;
  regime_drawdown_force_exit?: boolean;
  regime_drawdown_reentry_ratio?: number;
  trend_ma_gate_days?: number;
  max_gold_exposure_pct?: number;
  proposed_position_pct?: number;
  other_instruments_exposure_cny?: number;
  cooldown_seconds?: number;
  max_holding_days?: number | null;
  allow_horizon_rollover?: boolean;
  intraday_mode?: boolean;
  session_mode?: SessionMode | null;
  session_ablation?: SessionFactorAblation | null;
  include_basis_factors?: boolean;
  execution_mode?: IntradayExecutionMode;
  execution_delay_seconds?: number;
  no_new_entry_before_close_minutes?: number;
  force_exit_before_close_minutes?: number;
  max_holding_minutes?: number | null;
  quote_product_code?: string | null;
  quote_source_id?: string | null;
  max_quote_age_seconds?: number;
  is_programmatic_execution?: boolean;
  seed?: number;
  preset_run_id?: string | null;
  auto_promote?: boolean;
}

export interface PipelineStageSummary {
  stage: string;
  title: string;
  status: "ok" | "skipped";
  detail: string;
}

export interface AblationMetricRow {
  experiment_code: string;
  name: string;
  backend: string;
  total_net_return_pct: number;
  sharpe_ratio: number;
  max_drawdown_pct: number;
  win_rate: number;
  trade_count: number;
  fee_drag_pct: number;
  blocked_by_state_or_risk: number;
  realized_net_pnl_cny?: number | null;
  fee_cost_cny?: number | null;
  slippage_cost_cny?: number | null;
  turnover_ratio?: number | null;
  rejected_orders?: number;
  exit_failures?: number;
  open_positions_at_boundary?: number;
  active_trade_days?: number;
  daily_sharpe_ratio?: number | null;
  execution_accepted?: boolean;
}

export interface FullPipelineExperimentReport {
  run_id: string;
  evaluation_mode?: "registered" | "research";
  instrument_id: string;
  kline_product: string;
  kline_interval: string;
  kline_source?: string | null;
  as_of?: string | null;
  data_hash?: string | null;
  product_config_version?: string | null;
  buy_fee_rate?: number | null;
  sell_fee_rate?: number | null;
  preset_run_id?: string | null;
  preset_verification_status?: "matched" | "invalidated" | "not_applicable";
  preset_invalidation_reasons?: string[];
  total_bars: number;
  train_bars: number;
  test_bars: number;
  oof_factors_written: number;
  registered_model_ids: string[];
  degradation_check_passed: boolean;
  e11_beats_baseline: boolean;
  promoted: boolean;
  factor_coverage?: Record<string, number>;
  effective_request?: FullPipelineExperimentRequest | null;
  session_mode?: SessionMode | null;
  session_ablation?: SessionFactorAblation | null;
  session_diagnostics?: SessionModeDiagnostics | null;
  stages: PipelineStageSummary[];
  ablations: AblationMetricRow[];
  executed_at: string;
}

export interface FullPipelinePresetSummary {
  run_id: string;
  schema_version: string;
  kline_source: string;
  as_of: string;
  data_hash: string;
  total_bars: number;
  validation_start_time?: string | null;
  validation_end_time?: string | null;
  holdout_start_time?: string | null;
  holdout_end_time?: string | null;
  holdout_e11_return_pct?: number | null;
  holdout_e11_max_drawdown_pct?: number | null;
  holdout_e11_sharpe_ratio?: number | null;
  holdout_e11_trade_count?: number | null;
  holdout_baseline_e11_return_pct?: number | null;
  holdout_e00_return_pct?: number | null;
  holdout_e01_return_pct?: number | null;
  factor_coverage?: Record<string, number>;
  executed_at: string;
}

export interface FullPipelineDefaultsResponse {
  instrument_id: string;
  kline_product: string;
  kline_interval: "day" | "m60" | "m15";
  source: "preset_report" | "builtin_default";
  reason?: string | null;
  defaults: FullPipelineExperimentRequest;
  preset_report?: FullPipelinePresetSummary | null;
}

export interface ModelStatusResponse {
  predictor: {
    model_version?: string;
    backend?: PredictorBackend | string;
    instrument_id?: string;
    parent_model_ids?: string[];
    is_calibrated?: boolean;
    [key: string]: unknown;
  };
  timesfm: {
    enabled?: boolean;
    loaded?: boolean;
    [key: string]: unknown;
  };
  kronos?: {
    enabled?: boolean;
    available?: boolean;
    [key: string]: unknown;
  };
  news_llm: {
    enabled: boolean;
    model: string;
    framework: string;
  };
  news_sync?: {
    enabled: boolean;
    running: boolean;
    interval_seconds: number;
    page_size: number;
    news_agent_ready: boolean;
    last_report: NewsSyncReport | null;
    errors?: Record<string, string>;
  };
  qlib?: QlibStatusResponse;
  timesfm_pipeline?: TimesFMStatusResponse;
  kronos_pipeline?: KronosStatusResponse;
}

export interface NewsSyncReport {
  fetched_count: number;
  ingested_count: number;
  skipped_count: number;
  failed_count: number;
  triggered_risk_flags: string[];
  synced_at: string;
}

export interface NewsEvent {
  event_id: string;
  source: string;
  title: string;
  content: string;
  published_at: string;
  available_at: string | null;
  event_type: string;
  severity: number;
  confidence: number;
  summary: string | null;
  risk_flags: string[];
}

export interface MacroCalendarEvent {
  event_id: string;
  event_name: string;
  scheduled_at: string;
  lock_window_hours_before: number;
  lock_window_hours_after: number;
}

export interface NewsOverviewResponse {
  event_locked: boolean;
  lock_reason: string | null;
  active_risk_flags: string[];
  news_events: NewsEvent[];
  jd_articles: {
    article_id: string;
    channel: "flash" | "news" | "morning";
    source: string;
    title: string;
    content: string;
    published_at: string;
  }[];
  macro_events: MacroCalendarEvent[];
}

export interface SnapshotReconcileResponse {
  report: ReconciliationReport;
  recommended_risk_state: string;
}

export interface BaselineMetric {
  strategy_name: string;
  final_equity: number;
  total_return_pct: number;
  annualized_return_pct: number;
  max_drawdown_pct: number;
  sharpe_ratio: number | null;
  total_trades: number;
  total_fee_cny: number;
}

export interface BacktestTradeRecord {
  timestamp: string;
  action: "BUY" | "SELL";
  price: number;
  grams: number;
  fee: number;
  realized_pnl?: number | null;
}

export interface BacktestKLineBar {
  bar_time: string;
  open_price: number;
  high_price: number;
  low_price: number;
  close_price: number;
}

export interface BacktestSummary {
  product_code: string;
  quote_count: number;
  kline_interval?: string | null;
  kline_bars?: BacktestKLineBar[];
  shadow_report: {
    initial_cash: number;
    final_equity: number;
    total_return_pct: number;
    annualized_return_pct: number;
    max_drawdown_pct: number;
    sharpe_ratio: number | null;
    total_trades: number;
    win_rate: number;
    total_fees_cny: number;
    summary: string;
    trades?: BacktestTradeRecord[];
  };
  baseline_report: {
    metrics: BaselineMetric[];
    best_strategy: string;
    summary: string;
  };
  excess_return_vs_buy_and_hold: number | null;
  excess_return_vs_dca: number | null;
}

export interface OrderEvent {
  client_order_id: string;
  bank_order_id: string | null;
  order_type: string;
  direction: "BUY" | "SELL" | string;
  requested_grams: number;
  limit_price?: number | null;
  filled_grams: number | null;
  execution_price: number | null;
  fee: number | null;
  state: string;
  bank_event_at?: string | null;
  received_at: string | null;
}

export interface RFQFillResult {
  fill_id: string;
  request_id: string;
  is_filled: boolean;
  filled_price: number | null;
  filled_grams: number;
  fee_cny: number;
  slippage_cny: number;
  filled_at: string | null;
  rejection_reason: string | null;
}

export interface LocalPaperOrderResponse {
  order: OrderEvent;
  fill: RFQFillResult;
}

export interface JDHoldingItem {
  bankCode: string;
  bankName: string;
  totalGram: number;
  avgCostPrice: number;
  totalIncome: number | null;
}

export interface JDHoldingsResponse {
  totalGramAll: number;
  avgCostPrice: number;
  holdingList: JDHoldingItem[];
}

export interface JDHoldingsSnapshot {
  data: JDHoldingsResponse | null;
  collected_at: string | null;
  last_success_at: string | null;
  status: "pending" | "fresh" | "stale" | "auth_required";
}

export interface JDAuthStatusResponse {
  logged_in: boolean;
  usable_seconds: number | null;
  expires_at: string | null;
  reauth_recommended: boolean;
  reauth_lead_seconds?: number;
  refresh_supported: boolean;
  pending_login: boolean;
  pending_login_expires_at: string | null;
  authorize_url: string | null;
  auto_renew_enabled?: boolean;
  auto_renew_in_progress?: boolean;
  last_auto_renew_at?: string | null;
  last_auto_renew_status?: "idle" | "running" | "succeeded" | "failed";
  last_auto_renew_error?: string | null;
}

export interface JDAuthLoginResponse {
  authorize_url: string;
  expires_at: string | null;
  message: string;
}

export interface JDAuthActionResponse {
  ok: boolean;
  message: string;
  status: JDAuthStatusResponse;
}

export interface WalkForwardFoldReport {
  fold_index: number;
  train_count: number;
  test_count: number;
  test_start_at: string;
  test_end_at: string;
  mae: number;
  directional_accuracy: number;
  brier_score: number;
  mean_predicted_return: number;
  mean_actual_return: number;
  lcb_coverage: number;
}

export interface LightGBMSamplesRequest {
  product_code?: string;
  reference_product_code?: string;
  spread_pct?: number;
  horizons?: HoldingPeriod[];
  export_samples_path?: string;
  exclude_synthetic?: boolean;
}

export interface LightGBMSamplesReport {
  product_code: string;
  source_mode: "quotes" | "reference";
  horizons: HoldingPeriod[];
  sample_counts: Record<string, number>;
  samples_output_path: string;
}

export interface LightGBMValidateRequest {
  samples_path?: string;
  product_code?: string;
  reference_product_code?: string;
  spread_pct?: number;
  horizons?: HoldingPeriod[];
  n_splits?: number;
  num_boost_round?: number;
  learning_rate?: number;
  max_depth?: number;
  num_leaves?: number;
  min_data_in_leaf?: number;
  reg_alpha?: number;
  reg_lambda?: number;
  feature_fraction?: number;
  bagging_fraction?: number;
  confidence_level?: number;
  exclude_synthetic?: boolean;
}

export interface LightGBMValidateReport {
  product_code: string;
  source_mode: "quotes" | "reference" | "jsonl";
  horizons: HoldingPeriod[];
  sample_counts: Record<string, number>;
  samples_path: string | null;
  walk_forward_folds: Record<string, WalkForwardFoldReport[]>;
  oos_summary: Record<string, Record<string, number>>;
}

export interface LightGBMTrainRequest {
  samples_path?: string;
  product_code?: string;
  reference_product_code?: string;
  spread_pct?: number;
  horizons?: HoldingPeriod[];
  num_boost_round?: number;
  learning_rate?: number;
  max_depth?: number;
  num_leaves?: number;
  min_data_in_leaf?: number;
  reg_alpha?: number;
  reg_lambda?: number;
  feature_fraction?: number;
  bagging_fraction?: number;
  confidence_level?: number;
  output_model_dir?: string;
  exclude_synthetic?: boolean;
}

export interface LightGBMTrainReport {
  product_code: string;
  source_mode: "quotes" | "reference" | "jsonl";
  horizons: HoldingPeriod[];
  sample_counts: Record<string, number>;
  samples_path: string | null;
  model_output_dir: string;
  trained_model_info: Record<string, unknown>;
}

export interface LightGBMBacktestRequest {
  product_code?: string;
  start_time?: string;
  end_time?: string;
  quotes_file?: string;
  allow_cross_source?: boolean;
  initial_cash?: number;
  trade_grams?: number;
  dca_step_interval?: number;
  model_dir?: string;
  edge_threshold?: number | null;
  use_lcb_gate?: boolean | null;
  apply_news_risk?: boolean;
}

export type KLineInterval = "m1" | "m5" | "m15" | "m30" | "m60" | "day" | "week" | "month" | "year";

export interface KLineBar {
  bar_time: string;
  open_price: number;
  high_price: number;
  low_price: number;
  close_price: number;
  pre_close?: number | null;
  volume?: number | null;
  turnover?: number | null;
  trade_date?: string;
  source?: string;
}

export type TimeSharingGranularity = "m1" | "m5";

export interface TimeSharingPoint {
  product_code: string;
  granularity: TimeSharingGranularity | string;
  source: string;
  trade_time: string;
  show_time: string;
  last_price: number;
  pre_close?: number | null;
  change_percent?: number | null;
  trade_volume?: number | null;
  total_volume?: number | null;
  turnover?: number | null;
  collected_at: string;
}

// ============================================================================
// TimesFM 3.0 多因子研究与训练工作流契约
// ============================================================================

export type HoldingPeriod = "1h" | "4h" | "1d" | "3d" | "1w" | "2w" | "1m";
export type TimesFMSourceMode = "quotes" | "reference" | "kline";
export type TimesFMFreq = "1h" | "day";
export type TimesFMFactorPreset = "gold_multifactor" | "gold_ohlcv_multifactor";
export type TimesFMTrainMode = "multifactor_head" | "backbone_finetune";
export type TimesFMHeadModelType = "lgb" | "ridge";

export interface TimesFMDatasetManifest {
  dataset_id: string;
  dataset_dir: string;
  source_mode: TimesFMSourceMode;
  product_code: string;
  freq: TimesFMFreq;
  factor_preset: TimesFMFactorPreset;
  context_length: number;
  stride: number;
  horizons: HoldingPeriod[];
  horizon_steps: Record<string, number>;
  total_bars: number;
  sample_counts: Record<string, number>;
  past_only_factors: string[];
  past_future_factors: string[];
  tabular_factors: string[];
  start_time: string | null;
  end_time: string | null;
  spread_pct: number | null;
  buy_fee_rate: number;
  sell_fee_rate: number;
  created_at: string;
}

export interface TimesFMFinetuneSummary {
  enabled: boolean;
  use_lora?: boolean;
  lora_rank?: number | null;
  lora_alpha?: number | null;
  lora_adapted_layers?: number;
  epochs: number;
  learning_rate: number;
  unfreeze_last_layers: number;
  trainable_params: number;
  total_params: number;
  sample_count: number;
  initial_loss: number | null;
  final_loss: number | null;
  checkpoint_saved: boolean;
}

export interface TimesFMHorizonBacktestMetrics {
  horizon: HoldingPeriod;
  sample_count: number;
  mae: number;
  directional_accuracy: number;
  brier_score: number;
  lcb_coverage: number;
  ic: number | null;
  rank_ic: number | null;
  mean_predicted_return: number;
  mean_actual_return: number;
}

export interface TimesFMExperimentRecord {
  experiment_name: string;
  run_id: string;
  dataset_id: string;
  dataset_dir: string;
  product_code: string;
  freq: TimesFMFreq;
  train_mode: TimesFMTrainMode;
  head_model_type: TimesFMHeadModelType;
  factor_preset: TimesFMFactorPreset;
  use_covariates: boolean;
  context_length: number;
  horizons: HoldingPeriod[];
  holdout_ratio: number;
  holdout_start_at: string | null;
  holdout_end_at: string | null;
  oos_summary: Record<string, Record<string, number>>;
  finetune_summary: TimesFMFinetuneSummary;
  staging_dir: string;
  exported_model_dir: string | null;
  created_at: string;
}

export interface TimesFMStatusResponse {
  timesfm_enabled: boolean;
  predictor_backend: string;
  active_model_dir: string | null;
  dataset_dir: string;
  experiment_dir: string;
  experiment_count: number;
  latest_dataset: TimesFMDatasetManifest | null;
}

export interface TimesFMPrepareRequest {
  source_mode?: TimesFMSourceMode;
  product_code?: string;
  freq?: TimesFMFreq;
  kline_interval?: string;
  factor_preset?: TimesFMFactorPreset;
  context_length?: number;
  stride?: number;
  horizons?: HoldingPeriod[];
  spread_pct?: number;
  exclude_synthetic?: boolean;
  output_dir?: string;
}

export interface TimesFMPrepareReport {
  manifest: TimesFMDatasetManifest;
  written_files: number;
}

export interface TimesFMTrainRequest {
  dataset_dir?: string;
  experiment_name?: string;
  train_mode?: TimesFMTrainMode;
  head_model_type?: TimesFMHeadModelType;
  horizons?: HoldingPeriod[];
  n_splits?: number;
  holdout_ratio?: number;
  num_boost_round?: number;
  lgb_learning_rate?: number;
  lgb_max_depth?: number;
  lgb_num_leaves?: number;
  lgb_min_data_in_leaf?: number;
  lgb_reg_alpha?: number;
  lgb_reg_lambda?: number;
  lgb_feature_fraction?: number;
  lgb_bagging_fraction?: number;
  ridge_alpha?: number;
  confidence_level?: number;
  batch_size?: number;
  max_samples?: number;
  use_covariates?: boolean;
  finetune_epochs?: number;
  finetune_lr?: number;
  finetune_batch_size?: number;
  unfreeze_last_layers?: number;
  finetune_weight_decay?: number;
  use_lora?: boolean;
  lora_rank?: number;
  lora_alpha?: number;
  lora_dropout?: number;
  lora_target_modules?: string[];
  output_model_dir?: string;
}

export interface TimesFMTrainReport {
  experiment: TimesFMExperimentRecord;
  sample_counts: Record<string, number>;
  walk_forward_folds: Record<string, WalkForwardFoldReport[]>;
  trained_model_info: Record<string, unknown> | null;
}

export interface TimesFMBacktestRequest {
  run_id?: string;
  model_dir?: string;
  dataset_dir?: string;
  initial_cash?: number;
  trade_grams_per_order?: number;
  dca_step_interval?: number;
  batch_size?: number;
  edge_threshold?: number;
  use_lcb_gate?: boolean;
  apply_news_risk?: boolean;
}

export interface TimesFMBacktestReport {
  run_id: string | null;
  model_info: Record<string, unknown>;
  holdout_start_at: string;
  holdout_end_at: string;
  horizon_metrics: Record<string, TimesFMHorizonBacktestMetrics>;
  mapped_horizons: Record<string, string>;
  backtest_summary: BacktestSummary | null;
}

export interface TimesFMExportRequest {
  run_id?: string;
  output_model_dir?: string;
}

export interface TimesFMExportReport {
  run_id: string;
  output_model_dir: string;
  checksum_path: string;
  files: Record<string, string>;
  model_info: Record<string, unknown>;
  verified: boolean;
}

export interface TimesFMExperimentListResponse {
  total: number;
  experiments: TimesFMExperimentRecord[];
}

// ============================================================================
// Qlib 量化研究、因子评估与训练工作流契约
// ============================================================================

export type QlibExportFrequency = "1min" | "5min" | "15min" | "30min" | "1h" | "day";
export type QlibModelFrequency = "1min" | "5min" | "15min" | "30min" | "1h" | "day";
export type QlibFactorPreset = "gold_core" | "alpha158_lite" | "au9999_timing" | "custom";
export type QlibWindowMode = "expanding" | "rolling";
export type QlibLabelMode = "net" | "gross";

export interface QlibDatasetManifest {
  source_type: "local_sqlite" | "external_qlib";
  source_mode: "quotes" | "reference" | "kline" | "external";
  provider_uri: string;
  freq: string;
  instruments: string[];
  fields: string[];
  calendar_count: number;
  start_time: string | null;
  end_time: string | null;
  spread_pct: number | null;
  buy_fee_rate: number | null;
  sell_fee_rate: number | null;
  exported_at: string;
}

export interface QlibFactorMetric {
  factor_name: string;
  description?: string;
  expression: string;
  sample_count: number;
  coverage_ratio: number;
  ic: number | null;
  rank_ic: number | null;
  icir: number | null;
}

export interface QlibExperimentRecord {
  experiment_name: string;
  run_id: string;
  source_type: "local_sqlite" | "external_qlib";
  provider_uri: string;
  model_type: "lgb" | "linear";
  factor_preset: QlibFactorPreset;
  instruments: string[];
  freq: string;
  horizons: HoldingPeriod[];
  serving_compatible: boolean;
  oos_summary: Record<string, Record<string, number>>;
  model_output_dir: string | null;
  qlib_recorder_id: string | null;
  created_at: string;
}

export interface QlibBacktestTrade {
  timestamp: string;
  action: "BUY" | "SELL";
  price: number;
  grams: number;
  fee: number;
  score: number;
  net_return_lcb: number | null;
  cash_after: number;
  position_grams_after: number;
  equity_after: number;
}

export interface QlibBacktestEquityPoint {
  timestamp: string;
  close_price: number;
  score: number;
  position_grams: number;
  strategy_equity: number;
  benchmark_equity: number;
}

export interface QlibBacktestSummary {
  initial_cash: number;
  final_equity: number;
  total_return: number;
  annual_return: number;
  sharpe_ratio: number;
  max_drawdown: number;
  calmar_ratio: number;
  benchmark_return: number;
  excess_return: number;
  trade_count: number;
  round_trip_count: number;
  win_rate: number;
  total_fees: number;
  bars_evaluated: number;
}

export interface QlibSignalRecord {
  signal_id: string;
  instrument: string;
  as_of: string;
  horizon: HoldingPeriod;
  predicted_return: number;
  net_return_lcb: number;
  win_probability: number;
  action: string;
  buy_thresh: number;
  sell_thresh: number;
  latest_close: number;
  model_dir: string;
  alert_id: string | null;
  feature_snapshot: Record<string, number | null>;
  created_at: string;
}

export interface QlibStatusResponse {
  pyqlib_installed: boolean;
  pyqlib_version: string | null;
  qlib_enabled: boolean;
  predictor_backend: string;
  provider_uri: string;
  external_provider_uri: string | null;
  active_model_dir: string | null;
  local_dataset: QlibDatasetManifest | null;
  external_dataset: QlibDatasetManifest | null;
  experiment_count: number;
}

export interface QlibExportRequest {
  source_mode?: "quotes" | "reference" | "kline";
  instruments?: string[];
  freq?: QlibExportFrequency;
  kline_interval?: string;
  spread_pct?: number;
  exclude_synthetic?: boolean;
  include_macro_features?: boolean;
  output_dir?: string;
}

export interface QlibExportReport {
  manifest: QlibDatasetManifest;
  written_files: number;
  skipped_instruments: string[];
}

export interface QlibFactorEvaluateRequest {
  source_type?: "local_sqlite" | "external_qlib";
  provider_uri?: string;
  instruments?: string[];
  freq?: QlibModelFrequency;
  horizon?: HoldingPeriod;
  factor_preset?: QlibFactorPreset;
  label_mode?: QlibLabelMode;
  custom_expressions?: Record<string, string>;
}

export interface QlibFactorEvaluateReport {
  source_type: "local_sqlite" | "external_qlib";
  provider_uri: string;
  freq: string;
  horizon: HoldingPeriod;
  factor_preset: string;
  instruments: string[];
  metrics: QlibFactorMetric[];
}

export interface QlibTrainRequest {
  experiment_name?: string;
  source_type?: "local_sqlite" | "external_qlib";
  provider_uri?: string;
  instruments?: string[];
  freq?: QlibModelFrequency;
  model_type?: "lgb" | "linear";
  factor_preset?: QlibFactorPreset;
  label_mode?: QlibLabelMode;
  custom_expressions?: Record<string, string>;
  horizons?: HoldingPeriod[];
  window_mode?: QlibWindowMode;
  train_window_bars?: number;
  step_bars?: number;
  use_robust_zscore?: boolean;
  n_splits?: number;
  num_boost_round?: number;
  lgb_learning_rate?: number;
  lgb_max_depth?: number;
  lgb_num_leaves?: number;
  lgb_min_data_in_leaf?: number;
  lgb_reg_alpha?: number;
  lgb_reg_lambda?: number;
  lgb_feature_fraction?: number;
  lgb_bagging_fraction?: number;
  ridge_alpha?: number;
  confidence_level?: number;
  spread_pct?: number;
  output_model_dir?: string;
}

export interface QlibTrainReport {
  experiment: QlibExperimentRecord;
  sample_counts: Record<string, number>;
  walk_forward_folds: Record<string, WalkForwardFoldReport[]>;
  trained_model_info: Record<string, unknown> | null;
}

export interface QlibExperimentListResponse {
  total: number;
  experiments: QlibExperimentRecord[];
}

export interface QlibBacktestRequest {
  source_type?: "local_sqlite" | "external_qlib";
  provider_uri?: string;
  instrument?: string;
  freq?: QlibModelFrequency;
  model_type?: "lgb" | "linear";
  factor_preset?: QlibFactorPreset;
  label_mode?: QlibLabelMode;
  horizon?: HoldingPeriod;
  window_mode?: QlibWindowMode;
  train_window_bars?: number;
  step_bars?: number;
  use_robust_zscore?: boolean;
  n_splits?: number;
  num_boost_round?: number;
  lgb_learning_rate?: number;
  lgb_max_depth?: number;
  lgb_num_leaves?: number;
  lgb_min_data_in_leaf?: number;
  lgb_reg_alpha?: number;
  lgb_reg_lambda?: number;
  lgb_feature_fraction?: number;
  lgb_bagging_fraction?: number;
  ridge_alpha?: number;
  confidence_level?: number;
  buy_thresh?: number;
  sell_thresh?: number;
  use_lcb_gate?: boolean;
  initial_cash?: number;
  cash_utilization?: number;
  trade_unit_grams?: number;
  open_cost?: number;
  close_cost?: number;
  spread_pct?: number;
}

export interface QlibBacktestReport {
  instrument: string;
  provider_uri: string;
  freq: string;
  horizon: HoldingPeriod;
  factor_preset: QlibFactorPreset;
  window_mode: QlibWindowMode;
  currency?: "CNY" | "USD";
  quantity_unit?: "g" | "oz";
  summary: QlibBacktestSummary;
  walk_forward_folds: WalkForwardFoldReport[];
  trades: QlibBacktestTrade[];
  equity_curve: QlibBacktestEquityPoint[];
  kline_bars?: BacktestKLineBar[];
}

export interface QlibSignalRequest {
  source_type?: "local_sqlite" | "external_qlib";
  provider_uri?: string;
  model_dir?: string;
  instrument?: string;
  freq?: QlibModelFrequency;
  horizon?: HoldingPeriod;
  buy_thresh?: number;
  sell_thresh?: number;
  use_lcb_gate?: boolean;
  publish_alert?: boolean;
  trade_grams?: number;
}

export interface QlibSignalResponse {
  signal: QlibSignalRecord;
}


// ============================================================================
// Kronos 多周期 K 线研究、回测与预测工作流契约
// ============================================================================

export type KronosFreq = "m5" | "m15" | "m30" | "m60" | "4h" | "day" | "week";
export type KronosTrainMode = "calibration_only" | "backbone_finetune";
export type KLineSource =
  | "jd_public_kline"
  | "jd_sim_kline"
  | "sge_daily"
  | "dukascopy_bid"
  | "dukascopy_ask"
  | "histdata_bid"
  | "macro_daily"
  | "xauusd_merged";

export interface KronosPredictedBar {
  bar_time: string;
  open_price: number;
  high_price: number;
  low_price: number;
  close_price: number;
  volume: number;
}

export interface KronosDatasetManifest {
  dataset_id: string;
  dataset_dir: string;
  product_code: string;
  freq: KronosFreq;
  kline_source: KLineSource | null;
  context_length: number;
  stride: number;
  horizons: HoldingPeriod[];
  horizon_steps: Record<string, number>;
  total_bars: number;
  sample_counts: Record<string, number>;
  start_time: string | null;
  end_time: string | null;
  spread_pct: number;
  buy_fee_rate: number;
  sell_fee_rate: number;
  created_at: string;
}

export interface KronosFinetuneSummary {
  enabled: boolean;
  finetune_horizon?: HoldingPeriod | null;
  use_lora?: boolean;
  lora_rank?: number | null;
  lora_alpha?: number | null;
  lora_adapted_layers?: number;
  trainable_params?: number;
  total_params?: number;
  epochs: number;
  learning_rate: number;
  sample_count: number;
  best_val_loss: number | null;
  checkpoint_saved: boolean;
}

export interface KronosHorizonBacktestMetrics {
  horizon: HoldingPeriod;
  sample_count: number;
  mae: number;
  directional_accuracy: number;
  gross_directional_accuracy?: number | null;
  positive_pred_rate?: number | null;
  positive_actual_rate?: number | null;
  brier_score: number;
  lcb_coverage: number;
  ic: number | null;
  rank_ic: number | null;
  mean_predicted_return: number;
  mean_actual_return: number;
}

export interface KronosExperimentRecord {
  experiment_name: string;
  run_id: string;
  dataset_id: string;
  dataset_dir: string;
  product_code: string;
  freq: KronosFreq;
  train_mode: KronosTrainMode;
  context_length: number;
  horizons: HoldingPeriod[];
  holdout_ratio: number;
  holdout_start_at: string | null;
  holdout_end_at: string | null;
  oos_summary: Record<string, Record<string, number>>;
  finetune_summary: KronosFinetuneSummary;
  staging_dir: string;
  exported_model_dir: string | null;
  created_at: string;
}

export interface KronosStatusResponse {
  kronos_enabled: boolean;
  predictor_backend: string;
  active_model_dir: string | null;
  assets_ready: boolean;
  dataset_dir: string;
  experiment_dir: string;
  experiment_count: number;
  latest_dataset: KronosDatasetManifest | null;
}

export interface KronosPrepareRequest {
  product_code?: string;
  freq?: KronosFreq;
  kline_source?: KLineSource | null;
  context_length?: number;
  stride?: number;
  horizons?: HoldingPeriod[];
  spread_pct?: number;
  start_time?: string | null;
  end_time?: string | null;
  output_dir?: string;
}

export interface KronosPrepareReport {
  manifest: KronosDatasetManifest;
  written_files: number;
}

export interface KronosTrainRequest {
  dataset_dir?: string;
  experiment_name?: string;
  train_mode?: KronosTrainMode;
  horizons?: HoldingPeriod[];
  n_splits?: number;
  holdout_ratio?: number;
  confidence_level?: number;
  max_samples?: number;
  seed?: number;
  sample_count?: number;
  finetune_epochs?: number;
  finetune_horizon?: HoldingPeriod | null;
  finetune_lr?: number;
  finetune_batch_size?: number;
  finetune_weight_decay?: number;
  finetune_grad_clip?: number;
  use_lora?: boolean;
  lora_rank?: number;
  lora_alpha?: number;
  lora_dropout?: number;
  lora_target_modules?: string[];
  output_model_dir?: string;
}

export interface KronosTrainReport {
  experiment: KronosExperimentRecord;
  sample_counts: Record<string, number>;
  walk_forward_folds: Record<string, WalkForwardFoldReport[]>;
  trained_model_info: Record<string, unknown> | null;
}

export interface KronosBacktestRequest {
  run_id?: string;
  model_dir?: string;
  dataset_dir?: string;
  initial_cash?: number;
  trade_grams_per_order?: number;
  dca_step_interval?: number;
  edge_threshold?: number;
  exit_threshold?: number;
  use_lcb_gate?: boolean;
  apply_news_risk?: boolean;
  start_time?: string | null;
  end_time?: string | null;
}

export interface KronosBacktestReport {
  run_id: string | null;
  model_info: Record<string, unknown>;
  holdout_start_at: string;
  holdout_end_at: string;
  horizon_metrics: Record<string, KronosHorizonBacktestMetrics>;
  mapped_horizons: Record<string, string>;
  backtest_summary: BacktestSummary | null;
}

export interface KronosExportRequest {
  run_id?: string;
  output_model_dir?: string;
}

export interface KronosExportReport {
  run_id: string;
  output_model_dir: string;
  checksum_path: string;
  files: Record<string, string>;
  model_info: Record<string, unknown>;
  verified: boolean;
}

export interface KronosExperimentListResponse {
  total: number;
  experiments: KronosExperimentRecord[];
}

export interface KronosForecastRequest {
  product_code?: string;
  freq?: KronosFreq;
  kline_source?: KLineSource | null;
  lookback?: number;
  pred_len?: number;
  as_of?: string | null;
  model_dir?: string;
  seed?: number;
  sample_count?: number;
}

export interface KronosForecastResponse {
  product_code: string;
  freq: KronosFreq;
  as_of: string;
  history_bar_count: number;
  last_close: number;
  predicted_bars: KronosPredictedBar[];
  predicted_return: number;
  model_info: Record<string, unknown>;
}
