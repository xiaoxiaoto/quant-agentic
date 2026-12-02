import type { KLineInterval, QlibExportFrequency } from "../../api/types";
import type {
  KronosNodeId,
  KronosNodeParamsMap,
  LightGBMNodeParamsMap,
  QlibNodeParamsMap,
  TimesFMNodeParamsMap,
  WorkflowPipelineId,
} from "./types";

export const QLIB_FREQ_TO_KLINE_INTERVAL: Record<QlibExportFrequency, KLineInterval> = {
  day: "day",
  "1h": "m60",
  "30min": "m30",
  "15min": "m15",
  "5min": "m5",
  "1min": "m1",
};

export function parseFiniteNumber(raw: string): number | undefined {
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) ? parsed : undefined;
}

function isIntInRange(value: number | undefined, min: number, max?: number): boolean {
  if (value === undefined || !Number.isInteger(value) || value < min) return false;
  return max === undefined || value <= max;
}

function isFiniteInOpenRange(value: number | undefined, min: number, max: number): boolean {
  return value !== undefined && Number.isFinite(value) && value > min && value < max;
}

function isFiniteInClosedRange(value: number | undefined, min: number, max: number): boolean {
  return value !== undefined && Number.isFinite(value) && value >= min && value <= max;
}

function isPositiveFinite(value: number | undefined): boolean {
  return value !== undefined && Number.isFinite(value) && value > 0;
}

function hasInvalidJsonlPath(path: string | undefined): boolean {
  return Boolean(path && !path.trim().toLowerCase().endsWith(".jsonl"));
}

function validateTimesFMNode(nodeId: string, timesfmParams: TimesFMNodeParamsMap): string | null {
  if (nodeId === "prepare") {
    const p = timesfmParams.prepare;
    if (!isIntInRange(p.context_length, 32, 15360)) {
      return "历史回看窗口必须为 32 到 15360 之间的整数";
    }
    if (!isIntInRange(p.stride, 1, 1000)) {
      return "样本采样步长必须为 1 到 1000 之间的整数";
    }
    if (!isFiniteInOpenRange(p.spread_pct, 0, 0.05)) {
      return "买卖点差比例必须在 (0, 0.05) 范围内";
    }
    if (!p.horizons || p.horizons.length === 0) {
      return "请至少选择一个持仓周期";
    }
    return null;
  }
  if (nodeId === "train") {
    const p = timesfmParams.train;
    if (!p.experiment_name?.trim()) {
      return "实验名称不能为空";
    }
    if (p.experiment_name.trim().length > 120) {
      return "实验名称不能超过 120 个字符";
    }
    if (!isIntInRange(p.n_splits, 1, 10)) {
      return "滚动验证折数必须为 1 到 10 之间的整数";
    }
    if (!isFiniteInClosedRange(p.holdout_ratio, 0, 0.45)) {
      return "样本外留出比例必须在 0 到 0.45 之间";
    }
    if (!isIntInRange(p.num_boost_round, 10, 500)) {
      return "迭代轮数必须为 10 到 500 之间的整数";
    }
    if (!isIntInRange(p.batch_size, 1, 64)) {
      return "推理批大小必须为 1 到 64 之间的整数";
    }
    if (p.train_mode === "backbone_finetune") {
      if (!isIntInRange(p.finetune_epochs, 1, 20)) {
        return "微调轮数必须为 1 到 20 之间的整数";
      }
      if (!isPositiveFinite(p.finetune_lr)) {
        return "微调学习率必须为大于 0 的有限数值";
      }
      if (!isIntInRange(p.finetune_batch_size, 1, 32)) {
        return "微调批大小必须为 1 到 32 之间的整数";
      }
      if (!isIntInRange(p.unfreeze_last_layers, 0, 8)) {
        return "解冻末尾层数必须为 0 到 8 之间的整数";
      }
    }
    return null;
  }
  if (nodeId === "backtest") {
    const p = timesfmParams.backtest;
    if (!isPositiveFinite(p.initial_cash)) {
      return "初始资金必须大于 0";
    }
    if (!isPositiveFinite(p.trade_grams_per_order)) {
      return "单笔交易量必须大于 0";
    }
    if (!isIntInRange(p.dca_step_interval, 1)) {
      return "定投基准间隔必须为大于等于 1 的整数";
    }
    if (!isIntInRange(p.batch_size, 1, 64)) {
      return "推理批大小必须为 1 到 64 之间的整数";
    }
    if (!p.run_id?.trim() && (timesfmParams.train.holdout_ratio ?? 0) <= 0) {
      return "样本外留出比例为 0 时无留出区间可供回测，请将训练节点的样本外留出比例设为大于 0";
    }
    return null;
  }
  if (nodeId === "export") {
    if (!timesfmParams.export.output_model_dir?.trim()) {
      return "模型导出目录不能为空";
    }
    return null;
  }
  return null;
}

function validateQlibNode(nodeId: string, qlibParams: QlibNodeParamsMap): string | null {
  if (nodeId === "export") {
    const p = qlibParams.export;
    if (p.freq?.endsWith("min")) {
      const insts = p.instruments ?? [];
      if (p.source_mode !== "kline" || insts.length !== 1 || insts[0] !== "WG-XAUUSD") {
        return "分钟频导出仅支持 kline 数据源且标的仅限 WG-XAUUSD";
      }
    }
    if (!isFiniteInOpenRange(p.spread_pct, 0, 0.05)) {
      return "买卖点差比例必须在 (0, 0.05) 范围内";
    }
    return null;
  }
  if (nodeId === "factors") {
    const p = qlibParams.factors;
    if (p.factor_preset === "custom" && (!p.custom_expressions || Object.keys(p.custom_expressions).length === 0)) {
      return "自定义因子组合模式下请至少配置一条有效表达式";
    }
    return null;
  }
  if (nodeId === "train") {
    const p = qlibParams.train;
    if (!p.experiment_name?.trim()) {
      return "实验名称不能为空";
    }
    if (p.experiment_name.trim().length > 120) {
      return "实验名称不能超过 120 个字符";
    }
    if (p.window_mode === "rolling") {
      const autoWindow = p.freq?.endsWith("min") && p.train_window_bars === undefined;
      if (!autoWindow && !isIntInRange(p.train_window_bars, 80, 5000)) {
        return "滚动训练窗口必须为 80 到 5000 之间的整数";
      }
      if (!isIntInRange(p.step_bars, 10, 500)) {
        return "滚动推进步长必须为 10 到 500 之间的整数";
      }
    } else if (!isIntInRange(p.n_splits, 1, 20)) {
      return "滚动验证折数必须为 1 到 20 之间的整数";
    }
    if (!isIntInRange(p.num_boost_round, 10, 500)) {
      return "迭代轮数必须为 10 到 500 之间的整数";
    }
    if (!p.horizons || p.horizons.length === 0) {
      return "请至少选择一个持仓周期";
    }
    return null;
  }
  if (nodeId === "backtest") {
    const p = qlibParams.backtest;
    if (!p.instrument?.trim()) {
      return "标的代码不能为空";
    }
    if (p.window_mode === "rolling") {
      const autoWindow = p.freq?.endsWith("min") && p.train_window_bars === undefined;
      if (!autoWindow && !isIntInRange(p.train_window_bars, 80, 5000)) {
        return "滚动训练窗口必须为 80 到 5000 之间的整数";
      }
      if (!isIntInRange(p.step_bars, 10, 500)) {
        return "滚动推进步长必须为 10 到 500 之间的整数";
      }
    }
    if (p.model_type === "lgb" && p.num_boost_round !== undefined && !isIntInRange(p.num_boost_round, 10, 500)) {
      return "迭代轮数必须为 10 到 500 之间的整数";
    }
    if (p.spread_pct !== undefined && !isFiniteInOpenRange(p.spread_pct, 0, 0.05)) {
      return "回测买卖点差比例必须在 (0, 0.05) 范围内";
    }
    if ([p.open_cost, p.close_cost].some((fee) => fee !== undefined && (!Number.isFinite(fee) || fee < 0 || fee >= 0.1))) {
      return "开仓和平仓费率必须在 [0, 0.1) 范围内";
    }
    if (p.buy_thresh === undefined || !Number.isFinite(p.buy_thresh)) {
      return "开仓阈值必须为有效数值";
    }
    if (p.sell_thresh === undefined || !Number.isFinite(p.sell_thresh)) {
      return "平仓阈值必须为有效数值";
    }
    if (p.buy_thresh < p.sell_thresh) {
      return "开仓阈值不得低于平仓阈值";
    }
    if (!isPositiveFinite(p.initial_cash)) {
      return "初始资金必须大于 0";
    }
    if (!isPositiveFinite(p.trade_unit_grams)) {
      return "最小交易单位必须大于 0";
    }
    return null;
  }
  if (nodeId === "signal") {
    const p = qlibParams.signal;
    if (!p.instrument?.trim()) {
      return "标的代码不能为空";
    }
    if (p.trade_grams !== undefined && !isPositiveFinite(p.trade_grams)) {
      return "建议交易量必须大于 0";
    }
    return null;
  }
  return null;
}

function validateLightGBMNode(nodeId: string, lightgbmParams: LightGBMNodeParamsMap): string | null {
  if (nodeId === "samples") {
    const p = lightgbmParams.samples;
    if (p.source_mode === "reference" && !p.reference_product_code?.trim()) {
      return "参考行情模式下标的代码不能为空";
    }
    if (p.source_mode === "reference" && !isFiniteInOpenRange(p.spread_pct, 0, 0.05)) {
      return "买卖点差比例必须在 (0, 0.05) 范围内";
    }
    if (!p.horizons || p.horizons.length === 0) {
      return "请至少选择一个持仓周期";
    }
    if (hasInvalidJsonlPath(p.export_samples_path)) {
      return "样本导出路径必须以 .jsonl 结尾";
    }
    return null;
  }
  if (nodeId === "validate") {
    const p = lightgbmParams.validate;
    if (hasInvalidJsonlPath(p.samples_path)) {
      return "样本文件路径必须以 .jsonl 结尾";
    }
    if (!isIntInRange(p.n_splits, 1, 10)) {
      return "滚动验证折数必须为 1 到 10 之间的整数";
    }
    if (!isIntInRange(p.num_boost_round, 10, 500)) {
      return "迭代轮数必须为 10 到 500 之间的整数";
    }
    if (!isFiniteInOpenRange(p.confidence_level, 0.5, 1)) {
      return "收益下界置信度必须在 (0.5, 1) 范围内";
    }
    if (p.spread_pct !== undefined && !isFiniteInOpenRange(p.spread_pct, 0, 0.05)) {
      return "买卖点差比例必须在 (0, 0.05) 范围内";
    }
    if (!p.horizons || p.horizons.length === 0) {
      return "请至少选择一个持仓周期";
    }
    return null;
  }
  if (nodeId === "train") {
    const p = lightgbmParams.train;
    if (hasInvalidJsonlPath(p.samples_path)) {
      return "样本文件路径必须以 .jsonl 结尾";
    }
    if (!isIntInRange(p.num_boost_round, 10, 500)) {
      return "迭代轮数必须为 10 到 500 之间的整数";
    }
    if (!isFiniteInOpenRange(p.confidence_level, 0.5, 1)) {
      return "收益下界置信度必须在 (0.5, 1) 范围内";
    }
    if (p.spread_pct !== undefined && !isFiniteInOpenRange(p.spread_pct, 0, 0.05)) {
      return "买卖点差比例必须在 (0, 0.05) 范围内";
    }
    if (!p.output_model_dir?.trim()) {
      return "模型导出目录不能为空";
    }
    if (!p.horizons || p.horizons.length === 0) {
      return "请至少选择一个持仓周期";
    }
    return null;
  }
  if (nodeId === "backtest") {
    const p = lightgbmParams.backtest;
    if (!isPositiveFinite(p.initial_cash)) {
      return "初始资金必须大于 0";
    }
    if (!isPositiveFinite(p.trade_grams)) {
      return "单笔交易量必须大于 0";
    }
    if (!isIntInRange(p.dca_step_interval, 1)) {
      return "定投基准间隔必须为大于等于 1 的整数";
    }
    return null;
  }
  return null;
}

export function validateKronosNodeParams(
  nodeId: KronosNodeId,
  kronosParams: KronosNodeParamsMap
): string | null {
  if (nodeId === "prepare") {
    const p = kronosParams.prepare;
    if (!p.product_code?.trim()) {
      return "标的编码不能为空";
    }
    if (!isIntInRange(p.context_length, 16, 512)) {
      return "上下文窗口必须为 16 到 512 之间的整数";
    }
    return null;
  }
  if (nodeId === "train") {
    const p = kronosParams.train;
    if (p.experiment_name !== undefined && !p.experiment_name.trim()) {
      return "实验名称不能为空或纯空格";
    }
    if (p.experiment_name && p.experiment_name.trim().length > 120) {
      return "实验名称不能超过 120 个字符";
    }
    if (!isIntInRange(p.n_splits, 1, 10)) {
      return "滚动验证折数必须为 1 到 10 之间的整数";
    }
    if (
      p.holdout_ratio === undefined ||
      !Number.isFinite(p.holdout_ratio) ||
      p.holdout_ratio < 0 ||
      p.holdout_ratio >= 0.5
    ) {
      return "样本外留出比例必须在 [0, 0.5) 范围内";
    }
    return null;
  }
  if (nodeId === "backtest") {
    const p = kronosParams.backtest;
    if (p.edge_threshold === undefined || !Number.isFinite(p.edge_threshold)) {
      return "开仓净收益门槛必须为有效数值";
    }
    return null;
  }
  if (nodeId === "export") {
    const p = kronosParams.export;
    if (p.output_model_dir !== undefined && !p.output_model_dir.trim()) {
      return "模型导出目录不能为空或纯空格";
    }
    return null;
  }
  return null;
}

export function validateWorkflowNodeParams(
  pipeline: WorkflowPipelineId,
  nodeId: string,
  timesfmParams: TimesFMNodeParamsMap,
  qlibParams: QlibNodeParamsMap,
  lightgbmParams: LightGBMNodeParamsMap,
  kronosParams: KronosNodeParamsMap
): string | null {
  if (pipeline === "timesfm") {
    return validateTimesFMNode(nodeId, timesfmParams);
  }
  if (pipeline === "qlib") {
    return validateQlibNode(nodeId, qlibParams);
  }
  if (pipeline === "lightgbm") {
    return validateLightGBMNode(nodeId, lightgbmParams);
  }
  if (pipeline === "kronos") {
    return validateKronosNodeParams(nodeId as KronosNodeId, kronosParams);
  }
  return null;
}
