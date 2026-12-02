import type {
  BacktestSummary,
  HoldingPeriod,
  KronosBacktestReport,
  KronosBacktestRequest,
  KronosExportReport,
  KronosExportRequest,
  KronosPrepareReport,
  KronosPrepareRequest,
  KronosTrainReport,
  KronosTrainRequest,
  LightGBMBacktestRequest,
  LightGBMSamplesReport,
  LightGBMSamplesRequest,
  LightGBMTrainReport,
  LightGBMTrainRequest,
  LightGBMValidateReport,
  LightGBMValidateRequest,
  QlibBacktestReport,
  QlibBacktestRequest,
  QlibExportReport,
  QlibExportRequest,
  QlibFactorEvaluateReport,
  QlibFactorEvaluateRequest,
  QlibModelFrequency,
  QlibSignalRequest,
  QlibSignalResponse,
  QlibTrainReport,
  QlibTrainRequest,
  TimesFMBacktestReport,
  TimesFMBacktestRequest,
  TimesFMExportReport,
  TimesFMExportRequest,
  TimesFMPrepareReport,
  TimesFMPrepareRequest,
  TimesFMTrainReport,
  TimesFMTrainRequest,
} from "../../api/types";

export type WorkflowPipelineId = "timesfm" | "qlib" | "lightgbm" | "kronos";
export type WorkflowNodeStatus = "idle" | "running" | "success" | "error" | "skipped";

export type TimesFMNodeId = "prepare" | "train" | "backtest" | "export";
export type QlibNodeId = "export" | "factors" | "train" | "backtest" | "signal";
export type LightGBMNodeId = "samples" | "validate" | "train" | "backtest";
export type KronosNodeId = "prepare" | "train" | "backtest" | "export";
export type WorkflowNodeId = TimesFMNodeId | QlibNodeId | LightGBMNodeId | KronosNodeId;

export type WorkflowNodeIconKey =
  | "database"
  | "cpu"
  | "activity"
  | "package"
  | "sparkles"
  | "radio";

export interface WorkflowNodeDefinition {
  id: string;
  pipeline: WorkflowPipelineId;
  title: string;
  subtitle: string;
  endpoint: string;
  icon: WorkflowNodeIconKey;
  position: { x: number; y: number };
  hasInput: boolean;
  hasOutput: boolean;
  upstreamIds: string[];
}

export interface WorkflowEdgeDefinition {
  id: string;
  source: string;
  target: string;
  label?: string;
}

export interface WorkflowNodeRuntime<TOutput = unknown> {
  enabled: boolean;
  status: WorkflowNodeStatus;
  output: TOutput | null;
  error: string | null;
  durationMs: number | null;
  updatedAt: string | null;
}

export interface TimesFMNodeParamsMap {
  prepare: TimesFMPrepareRequest;
  train: TimesFMTrainRequest;
  backtest: TimesFMBacktestRequest;
  export: TimesFMExportRequest;
}

export interface QlibNodeParamsMap {
  export: QlibExportRequest;
  factors: QlibFactorEvaluateRequest;
  train: QlibTrainRequest;
  backtest: QlibBacktestRequest;
  signal: QlibSignalRequest;
}

export interface LightGBMNodeParamsMap {
  samples: LightGBMSamplesRequest & { source_mode: "reference" | "quotes" };
  validate: LightGBMValidateRequest;
  train: LightGBMTrainRequest;
  backtest: LightGBMBacktestRequest;
}

export interface KronosNodeParamsMap {
  prepare: KronosPrepareRequest;
  train: KronosTrainRequest;
  backtest: KronosBacktestRequest;
  export: KronosExportRequest;
}

export interface SummaryChip {
  label: string;
  tone?: "default" | "gold" | "emerald" | "cyan" | "rose";
}

export const ALL_HOLDING_PERIODS: HoldingPeriod[] = ["1h", "4h", "1d", "1w"];
export const KRONOS_HOLDING_PERIODS: HoldingPeriod[] = ["1h", "4h", "1d", "3d", "1w", "2w", "1m"];
export const QLIB_MODEL_FREQS: readonly QlibModelFrequency[] = ["1min", "5min", "15min", "30min", "1h", "day"];

export const TIMESFM_NODE_DEFS: WorkflowNodeDefinition[] = [
  {
    id: "prepare",
    pipeline: "timesfm",
    title: "数据准备",
    subtitle: "PIT 多因子数据集",
    endpoint: "POST /timesfm/prepare",
    icon: "database",
    position: { x: 20, y: 120 },
    hasInput: false,
    hasOutput: true,
    upstreamIds: [],
  },
  {
    id: "train",
    pipeline: "timesfm",
    title: "模型训练",
    subtitle: "融合头 / 主干微调",
    endpoint: "POST /timesfm/train",
    icon: "cpu",
    position: { x: 320, y: 120 },
    hasInput: true,
    hasOutput: true,
    upstreamIds: ["prepare"],
  },
  {
    id: "backtest",
    pipeline: "timesfm",
    title: "样本外回测",
    subtitle: "严格 PIT 留出评估",
    endpoint: "POST /timesfm/backtest",
    icon: "activity",
    position: { x: 620, y: 120 },
    hasInput: true,
    hasOutput: true,
    upstreamIds: ["train"],
  },
  {
    id: "export",
    pipeline: "timesfm",
    title: "模型导出",
    subtitle: "不可变包 + SHA-256",
    endpoint: "POST /timesfm/export",
    icon: "package",
    position: { x: 920, y: 120 },
    hasInput: true,
    hasOutput: false,
    upstreamIds: ["train"],
  },
];

export const TIMESFM_EDGE_DEFS: WorkflowEdgeDefinition[] = [
  { id: "tfm-e1", source: "prepare", target: "train", label: "dataset_dir" },
  { id: "tfm-e2", source: "train", target: "backtest", label: "run_id" },
  { id: "tfm-e3", source: "backtest", target: "export", label: "run_id" },
];

export const QLIB_NODE_DEFS: WorkflowNodeDefinition[] = [
  {
    id: "export",
    pipeline: "qlib",
    title: "数据导出",
    subtitle: "SQLite → Qlib 二进制",
    endpoint: "POST /qlib/export",
    icon: "database",
    position: { x: 20, y: 165 },
    hasInput: false,
    hasOutput: true,
    upstreamIds: [],
  },
  {
    id: "factors",
    pipeline: "qlib",
    title: "因子评估",
    subtitle: "表达式 IC / RankIC",
    endpoint: "POST /qlib/factors/evaluate",
    icon: "sparkles",
    position: { x: 340, y: 20 },
    hasInput: true,
    hasOutput: false,
    upstreamIds: ["export"],
  },
  {
    id: "train",
    pipeline: "qlib",
    title: "模型训练",
    subtitle: "Purged Walk-Forward",
    endpoint: "POST /qlib/train",
    icon: "cpu",
    position: { x: 340, y: 165 },
    hasInput: true,
    hasOutput: true,
    upstreamIds: ["export"],
  },
  {
    id: "backtest",
    pipeline: "qlib",
    title: "择时回测",
    subtitle: "滚动样本外阈值仿真",
    endpoint: "POST /qlib/backtest",
    icon: "activity",
    position: { x: 340, y: 310 },
    hasInput: true,
    hasOutput: false,
    upstreamIds: ["export"],
  },
  {
    id: "signal",
    pipeline: "qlib",
    title: "盘前信号",
    subtitle: "择时动作与人工复核",
    endpoint: "POST /qlib/signal",
    icon: "radio",
    position: { x: 670, y: 165 },
    hasInput: true,
    hasOutput: false,
    upstreamIds: ["train"],
  },
];

export const QLIB_EDGE_DEFS: WorkflowEdgeDefinition[] = [
  { id: "qlib-e1", source: "export", target: "factors", label: "provider_uri" },
  { id: "qlib-e2", source: "export", target: "train", label: "provider_uri" },
  { id: "qlib-e3", source: "export", target: "backtest", label: "provider_uri" },
  { id: "qlib-e4", source: "train", target: "signal", label: "model_dir" },
];

export const LIGHTGBM_NODE_DEFS: WorkflowNodeDefinition[] = [
  {
    id: "samples",
    pipeline: "lightgbm",
    title: "PIT 样本构建",
    subtitle: "SQLite 行情 → JSONL",
    endpoint: "POST /models/lightgbm/samples",
    icon: "database",
    position: { x: 20, y: 120 },
    hasInput: false,
    hasOutput: true,
    upstreamIds: [],
  },
  {
    id: "validate",
    pipeline: "lightgbm",
    title: "滚动验证",
    subtitle: "Walk-Forward 样本外",
    endpoint: "POST /models/lightgbm/validate",
    icon: "sparkles",
    position: { x: 320, y: 120 },
    hasInput: true,
    hasOutput: true,
    upstreamIds: ["samples"],
  },
  {
    id: "train",
    pipeline: "lightgbm",
    title: "模型训练与导出",
    subtitle: "回归+分类+Platt 校准",
    endpoint: "POST /models/lightgbm/train",
    icon: "cpu",
    position: { x: 620, y: 120 },
    hasInput: true,
    hasOutput: true,
    upstreamIds: ["samples"],
  },
  {
    id: "backtest",
    pipeline: "lightgbm",
    title: "历史回测",
    subtitle: "策略净值与基准对比",
    endpoint: "POST /backtest/run",
    icon: "activity",
    position: { x: 920, y: 120 },
    hasInput: true,
    hasOutput: false,
    upstreamIds: ["train"],
  },
];

export const LIGHTGBM_EDGE_DEFS: WorkflowEdgeDefinition[] = [
  { id: "lgb-e1", source: "samples", target: "validate", label: "samples_path" },
  { id: "lgb-e2", source: "validate", target: "train", label: "samples_path" },
  { id: "lgb-e3", source: "train", target: "backtest", label: "model_dir" },
];

export const KRONOS_NODE_DEFS: WorkflowNodeDefinition[] = [
  {
    id: "prepare",
    pipeline: "kronos",
    title: "数据准备",
    subtitle: "多周期 K 线 PIT 数据",
    endpoint: "POST /kronos/prepare",
    icon: "database",
    position: { x: 20, y: 120 },
    hasInput: false,
    hasOutput: true,
    upstreamIds: [],
  },
  {
    id: "train",
    pipeline: "kronos",
    title: "模型训练",
    subtitle: "收益校准 / 主干微调",
    endpoint: "POST /kronos/train",
    icon: "cpu",
    position: { x: 320, y: 120 },
    hasInput: true,
    hasOutput: true,
    upstreamIds: ["prepare"],
  },
  {
    id: "backtest",
    pipeline: "kronos",
    title: "样本外回测",
    subtitle: "主流程样本外回测",
    endpoint: "POST /kronos/backtest",
    icon: "activity",
    position: { x: 620, y: 120 },
    hasInput: true,
    hasOutput: true,
    upstreamIds: ["train"],
  },
  {
    id: "export",
    pipeline: "kronos",
    title: "模型导出",
    subtitle: "不可变包 + SHA-256",
    endpoint: "POST /kronos/export",
    icon: "package",
    position: { x: 920, y: 120 },
    hasInput: true,
    hasOutput: false,
    upstreamIds: ["train"],
  },
];

export const KRONOS_EDGE_DEFS: WorkflowEdgeDefinition[] = [
  { id: "kronos-e1", source: "prepare", target: "train", label: "dataset_dir" },
  { id: "kronos-e2", source: "train", target: "backtest", label: "run_id" },
  { id: "kronos-e3", source: "backtest", target: "export", label: "run_id" },
];

export const DEFAULT_TRAINING_TARGET = "SGE-Au99.99";
export const DEFAULT_LIGHTGBM_TARGET = "CMBC-JCJ";

export const TRAINING_TARGET_OPTIONS = [
  { value: "SGE-Au99.99", label: "Au99.99 (SGE-Au99.99)" },
  { value: "WG-XAUUSD", label: "国际黄金 (WG-XAUUSD)" },
] as const;

export const LIGHTGBM_TARGET_OPTIONS = [
  { value: "CMBC-JCJ", label: "民生积存金 (CMBC-JCJ)" },
  ...TRAINING_TARGET_OPTIONS,
] as const;

export function generateVersionedModelDir(pipeline: WorkflowPipelineId): string {
  const now = new Date();
  const pad = (n: number) => String(n).padStart(2, "0");
  const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}_${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
  const suffix = Math.random().toString(36).slice(2, 6);
  return `models/${pipeline}/v${stamp}_${suffix}`;
}

export function createInitialTimesFMParams(): TimesFMNodeParamsMap {
  return {
    prepare: {
      source_mode: "kline",
      product_code: DEFAULT_TRAINING_TARGET,
      freq: "day",
      kline_interval: "day",
      factor_preset: "gold_multifactor",
      context_length: 64,
      stride: 1,
      horizons: ["1d", "1w"],
      spread_pct: 0.002,
      exclude_synthetic: true,
    },
    train: {
      experiment_name: "gold_timesfm_multifactor",
      train_mode: "multifactor_head",
      head_model_type: "lgb",
      n_splits: 3,
      holdout_ratio: 0.2,
      num_boost_round: 40,
      lgb_learning_rate: 0.05,
      lgb_max_depth: 5,
      lgb_num_leaves: 15,
      lgb_min_data_in_leaf: 5,
      lgb_reg_alpha: 0,
      lgb_reg_lambda: 0,
      lgb_feature_fraction: 1,
      lgb_bagging_fraction: 1,
      ridge_alpha: 100,
      confidence_level: 0.9,
      batch_size: 16,
      use_covariates: true,
      finetune_epochs: 3,
      finetune_lr: 0.0001,
      finetune_batch_size: 4,
      unfreeze_last_layers: 0,
      finetune_weight_decay: 0.01,
      use_lora: false,
      lora_rank: 16,
      lora_alpha: 32,
      lora_dropout: 0.05,
    },
    backtest: {
      initial_cash: 100000,
      trade_grams_per_order: 2,
      dca_step_interval: 5,
      batch_size: 16,
      edge_threshold: 0.001,
      use_lcb_gate: false,
      apply_news_risk: false,
    },
    export: {
      output_model_dir: generateVersionedModelDir("timesfm"),
    },
  };
}

type XauusdQlibPreset = Required<Pick<
  QlibBacktestRequest,
  "horizon" | "model_type" | "num_boost_round" | "train_window_bars" | "step_bars" |
  "buy_thresh" | "sell_thresh" | "use_lcb_gate"
>>;

// 每个周期采用基准成本下选参期收益最高的组合。
const XAUUSD_QLIB_PRESETS: Partial<Record<QlibModelFrequency, XauusdQlibPreset>> = {
  "1min": {
    horizon: "1d",
    model_type: "lgb",
    num_boost_round: 30,
    train_window_bars: 5000,
    step_bars: 480,
    buy_thresh: 0.01,
    sell_thresh: -0.01,
    use_lcb_gate: false,
  },
  "5min": {
    horizon: "4h",
    model_type: "linear",
    num_boost_round: 80,
    train_window_bars: 480,
    step_bars: 96,
    buy_thresh: 0.005,
    sell_thresh: -0.01,
    use_lcb_gate: false,
  },
  "15min": {
    horizon: "1h",
    model_type: "lgb",
    num_boost_round: 80,
    train_window_bars: 480,
    step_bars: 32,
    buy_thresh: 0,
    sell_thresh: -0.005,
    use_lcb_gate: false,
  },
  "30min": {
    horizon: "1d",
    model_type: "lgb",
    num_boost_round: 30,
    train_window_bars: 240,
    step_bars: 16,
    buy_thresh: 0,
    sell_thresh: -0.01,
    use_lcb_gate: false,
  },
  "1h": {
    horizon: "1d",
    model_type: "linear",
    num_boost_round: 80,
    train_window_bars: 240,
    step_bars: 10,
    buy_thresh: 0,
    sell_thresh: -0.01,
    use_lcb_gate: true,
  },
};

export function applyQlibResearchPreset(
  params: QlibNodeParamsMap,
  freq: QlibModelFrequency,
  instrument: string | undefined
): QlibNodeParamsMap {
  const preset = instrument === "WG-XAUUSD" ? XAUUSD_QLIB_PRESETS[freq] : undefined;
  const horizon = preset?.horizon ?? "1d";
  const model = {
    freq,
    factor_preset: preset ? "alpha158_lite" : "au9999_timing",
    window_mode: "rolling",
    model_type: preset?.model_type ?? "lgb",
    num_boost_round: preset?.num_boost_round ?? 80,
    train_window_bars: preset?.train_window_bars ?? 240,
    step_bars: preset?.step_bars ?? 20,
    use_robust_zscore: true,
  } as const;
  return {
    ...params,
    factors: {
      ...params.factors,
      freq,
      horizon,
      factor_preset: model.factor_preset,
      label_mode: preset ? "gross" : "net",
    },
    train: {
      ...params.train,
      ...model,
      horizons: preset ? [horizon] : ["1d", "1w"],
      label_mode: preset ? "gross" : "net",
    },
    backtest: {
      ...params.backtest,
      ...model,
      instrument: instrument ?? params.backtest.instrument,
      horizon,
      label_mode: "gross",
      trade_unit_grams: preset ? 1 : 10,
      buy_thresh: preset?.buy_thresh ?? 0,
      sell_thresh: preset?.sell_thresh ?? -0.005,
      use_lcb_gate: preset?.use_lcb_gate ?? false,
      ...(preset
        ? {
            spread_pct: 0.002,
            open_cost: 0.0003,
            close_cost: 0.0003,
          }
        : {}),
    },
    signal: {
      ...params.signal,
      freq,
      horizon,
      instrument: instrument ?? params.signal.instrument,
    },
  };
}

export function createInitialQlibParams(): QlibNodeParamsMap {
  const params: QlibNodeParamsMap = {
    export: {
      source_mode: "kline",
      instruments: ["WG-XAUUSD"],
      freq: "1h",
      kline_interval: "m60",
      spread_pct: 0.002,
      exclude_synthetic: true,
      include_macro_features: false,
    },
    factors: {
      source_type: "local_sqlite",
      freq: "day",
      horizon: "1d",
      factor_preset: "au9999_timing",
      label_mode: "net",
      custom_expressions: {},
    },
    train: {
      experiment_name: "gold_qlib_research",
      source_type: "local_sqlite",
      freq: "day",
      model_type: "lgb",
      factor_preset: "au9999_timing",
      label_mode: "net",
      horizons: ["1d", "1w"],
      window_mode: "rolling",
      train_window_bars: 240,
      step_bars: 20,
      use_robust_zscore: true,
      n_splits: 3,
      num_boost_round: 40,
      lgb_learning_rate: 0.02,
      lgb_max_depth: 3,
      lgb_num_leaves: 7,
      lgb_min_data_in_leaf: 5,
      lgb_reg_alpha: 0,
      lgb_reg_lambda: 5,
      lgb_feature_fraction: 0.7,
      lgb_bagging_fraction: 1,
      ridge_alpha: 100,
      confidence_level: 0.9,
      spread_pct: 0.002,
      output_model_dir: generateVersionedModelDir("qlib"),
    },
    backtest: {
      source_type: "local_sqlite",
      instrument: "SGE-Au99.99",
      freq: "day",
      model_type: "lgb",
      factor_preset: "au9999_timing",
      label_mode: "gross",
      horizon: "1d",
      window_mode: "rolling",
      train_window_bars: 240,
      step_bars: 20,
      use_robust_zscore: true,
      n_splits: 3,
      num_boost_round: 40,
      lgb_learning_rate: 0.02,
      lgb_max_depth: 3,
      lgb_num_leaves: 7,
      lgb_min_data_in_leaf: 5,
      lgb_reg_alpha: 0,
      lgb_reg_lambda: 5,
      lgb_feature_fraction: 0.7,
      lgb_bagging_fraction: 1,
      ridge_alpha: 100,
      confidence_level: 0.9,
      buy_thresh: 0,
      sell_thresh: -0.005,
      use_lcb_gate: false,
      initial_cash: 100000,
      cash_utilization: 0.98,
      trade_unit_grams: 10,
      open_cost: 0.0003,
      close_cost: 0.0003,
      spread_pct: 0.002,
    },
    signal: {
      source_type: "local_sqlite",
      instrument: "SGE-Au99.99",
      freq: "day",
      horizon: "1d",
      use_lcb_gate: false,
      publish_alert: false,
      trade_grams: 10,
    },
  };
  return applyQlibResearchPreset(params, "1h", "WG-XAUUSD");
}

export function createInitialLightGBMParams(): LightGBMNodeParamsMap {
  return {
    samples: {
      source_mode: "reference",
      reference_product_code: DEFAULT_LIGHTGBM_TARGET,
      spread_pct: 0.002,
      horizons: ["1h", "4h"],
      exclude_synthetic: true,
    },
    validate: {
      horizons: ["1h", "4h"],
      n_splits: 3,
      num_boost_round: 40,
      learning_rate: 0.02,
      max_depth: 3,
      num_leaves: 7,
      min_data_in_leaf: 5,
      reg_alpha: 0.1,
      reg_lambda: 1,
      feature_fraction: 0.8,
      bagging_fraction: 1,
      confidence_level: 0.9,
      spread_pct: 0.002,
    },
    train: {
      horizons: ["1h", "4h"],
      num_boost_round: 40,
      learning_rate: 0.02,
      max_depth: 3,
      num_leaves: 7,
      min_data_in_leaf: 5,
      reg_alpha: 0.1,
      reg_lambda: 1,
      feature_fraction: 0.8,
      bagging_fraction: 1,
      confidence_level: 0.9,
      output_model_dir: generateVersionedModelDir("lightgbm"),
    },
    backtest: {
      initial_cash: 100000,
      trade_grams: 2,
      dca_step_interval: 5,
      edge_threshold: 0.001,
      use_lcb_gate: false,
      apply_news_risk: false,
    },
  };
}

export function createInitialKronosParams(): KronosNodeParamsMap {
  return {
    prepare: {
      product_code: DEFAULT_TRAINING_TARGET,
      freq: "day",
      context_length: 64,
    },
    train: {
      train_mode: "calibration_only",
      n_splits: 3,
      holdout_ratio: 0.2,
      confidence_level: 0.9,
      sample_count: 8,
      seed: 42,
      finetune_epochs: 5,
      finetune_lr: 0.0003,
      finetune_batch_size: 4,
      finetune_weight_decay: 0.01,
      finetune_grad_clip: 3,
      use_lora: false,
      lora_rank: 16,
      lora_alpha: 32,
      lora_dropout: 0.05,
    },
    backtest: {
      edge_threshold: 0.001,
      exit_threshold: -0.005,
      use_lcb_gate: false,
      apply_news_risk: false,
    },
    export: {},
  };
}

export function createInitialNodeRuntime(): WorkflowNodeRuntime {
  return {
    enabled: true,
    status: "idle",
    output: null,
    error: null,
    durationMs: null,
    updatedAt: null,
  };
}

export function extractNodeSummaryChips(
  pipeline: WorkflowPipelineId,
  nodeId: string,
  output: unknown
): SummaryChip[] {
  if (!output) return [];

  if (pipeline === "kronos") {
    if (nodeId === "prepare") {
      const report = output as KronosPrepareReport;
      return [
        { label: `${report.manifest.total_bars} K线`, tone: "cyan" },
        { label: report.manifest.freq, tone: "gold" },
      ];
    }
    if (nodeId === "train") {
      const report = output as KronosTrainReport;
      const total = Object.values(report.sample_counts).reduce((a, b) => a + b, 0);
      return [{ label: `${total} 样本`, tone: "gold" }];
    }
    if (nodeId === "backtest") {
      const report = output as KronosBacktestReport;
      const metricsMap = report.horizon_metrics ?? {};
      const primaryMetric =
        (report.backtest_summary && metricsMap["1w"]) || Object.values(metricsMap)[0];
      const chips: SummaryChip[] = [];
      if (primaryMetric) {
        const dirValue = primaryMetric.gross_directional_accuracy ?? primaryMetric.directional_accuracy;
        chips.push({ label: `MAE ${(primaryMetric.mae * 100).toFixed(2)}%`, tone: "gold" });
        chips.push({ label: `方向 ${(dirValue * 100).toFixed(1)}%`, tone: "emerald" });
      }
      if (report.backtest_summary) {
        const ret = report.backtest_summary.shadow_report.total_return_pct;
        const pct = (ret * 100).toFixed(2);
        chips.push({ label: `净收益 ${pct}%`, tone: ret < 0 ? "rose" : "cyan" });
      }
      return chips;
    }
    if (nodeId === "export") {
      const report = output as KronosExportReport;
      if (typeof report.verified === "boolean") {
        return [
          {
            label: report.verified ? "校验通过" : "校验未通过",
            tone: report.verified ? "emerald" : "rose",
          },
        ];
      }
      return [];
    }
  }

  if (pipeline === "timesfm") {
    if (nodeId === "prepare") {
      const report = output as TimesFMPrepareReport;
      const totalSamples = Object.values(report.manifest.sample_counts).reduce((a, b) => a + b, 0);
      return [
        { label: `${report.manifest.total_bars} K线`, tone: "cyan" },
        { label: `${totalSamples} 样本`, tone: "gold" },
        { label: `${report.written_files} 文件` },
      ];
    }
    if (nodeId === "train") {
      const report = output as TimesFMTrainReport;
      const firstHorizon = Object.keys(report.walk_forward_folds)[0];
      const folds = firstHorizon ? report.walk_forward_folds[firstHorizon] : [];
      const avgAcc =
        folds.length > 0
          ? folds.reduce((sum, item) => sum + item.directional_accuracy, 0) / folds.length
          : null;
      return [
        { label: report.experiment.run_id.slice(0, 12), tone: "cyan" },
        ...(avgAcc !== null ? [{ label: `胜率 ${(avgAcc * 100).toFixed(1)}%`, tone: "emerald" as const }] : []),
      ];
    }
    if (nodeId === "backtest") {
      const report = output as TimesFMBacktestReport;
      const firstMetric = Object.values(report.horizon_metrics)[0];
      const chips: SummaryChip[] = [];
      if (firstMetric) {
        chips.push({ label: `MAE ${(firstMetric.mae * 100).toFixed(2)}%`, tone: "gold" });
        chips.push({ label: `方向 ${(firstMetric.directional_accuracy * 100).toFixed(1)}%`, tone: "emerald" });
      }
      if (report.backtest_summary) {
        chips.push({
          label: `收益 ${(report.backtest_summary.shadow_report.total_return_pct * 100).toFixed(2)}%`,
          tone: report.backtest_summary.shadow_report.total_return_pct >= 0 ? "emerald" : "rose",
        });
      }
      return chips;
    }
    if (nodeId === "export") {
      const report = output as TimesFMExportReport;
      return [
        { label: report.verified ? "SHA-256 已校验" : "校验未通过", tone: report.verified ? "emerald" : "rose" },
        { label: `${Object.keys(report.files).length} 文件`, tone: "cyan" },
      ];
    }
  }

  if (pipeline === "qlib") {
    if (nodeId === "export") {
      const report = output as QlibExportReport;
      return [
        { label: `${report.manifest.calendar_count} 时点`, tone: "cyan" },
        { label: `${report.manifest.instruments.length} 标的`, tone: "gold" },
        { label: `${report.written_files} 文件` },
      ];
    }
    if (nodeId === "factors") {
      const report = output as QlibFactorEvaluateReport;
      const top = [...report.metrics]
        .filter((m) => m.rank_ic !== null)
        .sort((a, b) => Math.abs(b.rank_ic ?? 0) - Math.abs(a.rank_ic ?? 0))[0];
      return [
        { label: `${report.metrics.length} 因子`, tone: "cyan" },
        ...(top && top.rank_ic !== null
          ? [{ label: `Top RankIC ${top.rank_ic.toFixed(3)}`, tone: "emerald" as const }]
          : []),
      ];
    }
    if (nodeId === "train") {
      const report = output as QlibTrainReport;
      const totalSamples = Object.values(report.sample_counts).reduce((a, b) => a + b, 0);
      return [
        { label: `${totalSamples} 样本`, tone: "gold" },
        { label: report.experiment.model_type.toUpperCase(), tone: "cyan" },
        ...(report.experiment.model_output_dir ? [{ label: "产物就绪", tone: "emerald" as const }] : []),
      ];
    }
    if (nodeId === "backtest") {
      const report = output as QlibBacktestReport;
      return [
        {
          label: `收益 ${(report.summary.total_return * 100).toFixed(2)}%`,
          tone: report.summary.total_return >= 0 ? "emerald" : "rose",
        },
        { label: `夏普 ${report.summary.sharpe_ratio.toFixed(2)}`, tone: "gold" },
        { label: `${report.summary.trade_count} 笔`, tone: "cyan" },
      ];
    }
    if (nodeId === "signal") {
      const report = output as QlibSignalResponse;
      return [
        {
          label: report.signal.action,
          tone:
            report.signal.action === "BUY"
              ? "emerald"
              : report.signal.action === "SELL"
                ? "rose"
                : "gold",
        },
        { label: `胜率 ${(report.signal.win_probability * 100).toFixed(1)}%`, tone: "cyan" },
      ];
    }
  }

  if (pipeline === "lightgbm") {
    if (nodeId === "samples") {
      const report = output as LightGBMSamplesReport;
      const totalSamples = Object.values(report.sample_counts).reduce((a, b) => a + b, 0);
      return [
        { label: report.product_code, tone: "cyan" },
        { label: `${totalSamples} 样本`, tone: "gold" },
        { label: report.source_mode === "reference" ? "参考行情" : "双边报价" },
      ];
    }
    if (nodeId === "validate") {
      const report = output as LightGBMValidateReport;
      const firstHorizon = Object.keys(report.walk_forward_folds)[0];
      const folds = firstHorizon ? report.walk_forward_folds[firstHorizon] : [];
      const avgAcc =
        folds.length > 0
          ? folds.reduce((sum, item) => sum + item.directional_accuracy, 0) / folds.length
          : null;
      return [
        { label: `${folds.length} 折`, tone: "cyan" },
        ...(avgAcc !== null ? [{ label: `方向 ${(avgAcc * 100).toFixed(1)}%`, tone: "emerald" as const }] : []),
      ];
    }
    if (nodeId === "train") {
      const report = output as LightGBMTrainReport;
      const totalSamples = Object.values(report.sample_counts).reduce((a, b) => a + b, 0);
      return [
        { label: `${totalSamples} 样本`, tone: "gold" },
        { label: "已校准", tone: "emerald" },
        { label: "产物就绪", tone: "cyan" },
      ];
    }
    if (nodeId === "backtest") {
      const report = output as BacktestSummary;
      const ret = report.shadow_report.total_return_pct;
      return [
        {
          label: `收益 ${(ret * 100).toFixed(2)}%`,
          tone: ret >= 0 ? "emerald" : "rose",
        },
        { label: `${report.shadow_report.total_trades} 笔`, tone: "cyan" },
      ];
    }
  }

  return [];
}
