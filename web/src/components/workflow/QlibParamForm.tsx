import { useEffect, useRef, useState } from "react";
import type {
  HoldingPeriod,
  QlibBacktestRequest,
  QlibExportFrequency,
  QlibExportRequest,
  QlibFactorEvaluateRequest,
  QlibFactorPreset,
  QlibLabelMode,
  QlibModelFrequency,
  QlibSignalRequest,
  QlibTrainRequest,
  QlibWindowMode,
} from "../../api/types";
import { HorizonMultiSelect, LinkedBadge, NumericInputField, TargetSymbolSelect } from "./WorkflowFormFields";
import {
  ALL_HOLDING_PERIODS,
  TRAINING_TARGET_OPTIONS,
  generateVersionedModelDir,
  type QlibNodeParamsMap,
} from "./types";
import { QLIB_FREQ_TO_KLINE_INTERVAL } from "./validation";

interface QlibParamFormProps {
  nodeId: string;
  params: QlibNodeParamsMap;
  linkedHints: Record<string, string | null | undefined>;
  onUpdate: <K extends keyof QlibNodeParamsMap>(
    nodeId: K,
    patch: Partial<QlibNodeParamsMap[K]>
  ) => void;
}

const QLIB_EXPORT_TARGET_OPTIONS = [
  ...TRAINING_TARGET_OPTIONS,
  { value: "SGE-Au99.99,WG-XAUUSD", label: "Au99.99 + 国际黄金" },
] as const;

function serializeExportInstruments(instruments: string[] | undefined): string {
  const list = instruments ?? [];
  const hasAu = list.includes("SGE-Au99.99");
  const hasXau = list.includes("WG-XAUUSD");
  if (hasAu && hasXau) return "SGE-Au99.99,WG-XAUUSD";
  if (hasXau) return "WG-XAUUSD";
  return "SGE-Au99.99";
}

function parseCustomExpressions(text: string): Record<string, string> {
  const map: Record<string, string> = {};
  for (const line of text.split("\n")) {
    const idx = line.indexOf("=");
    if (idx > 0) {
      const k = line.slice(0, idx).trim();
      const v = line.slice(idx + 1).trim();
      if (k && v) map[k] = v;
    }
  }
  return map;
}

function formatCustomExpressions(exprs: Record<string, string> | undefined): string {
  if (!exprs) return "";
  return Object.entries(exprs)
    .map(([k, v]) => `${k}=${v}`)
    .join("\n");
}

export function QlibParamForm({ nodeId, params, linkedHints, onUpdate }: QlibParamFormProps) {
  const [customExprText, setCustomExprText] = useState(() =>
    formatCustomExpressions(params.factors.custom_expressions)
  );
  const lastSyncedExprRef = useRef(formatCustomExpressions(params.factors.custom_expressions));

  useEffect(() => {
    const formatted = formatCustomExpressions(params.factors.custom_expressions);
    if (formatted !== lastSyncedExprRef.current) {
      lastSyncedExprRef.current = formatted;
      setCustomExprText(formatted);
    }
  }, [params.factors.custom_expressions]);

  if (nodeId === "export") {
    const p: QlibExportRequest = params.export;
    return (
      <div className="grid grid-cols-2 gap-3 text-xs">
        <label className="col-span-2 block">
          <span className="text-slate-400">标的代码</span>
          <select
            value={serializeExportInstruments(p.instruments)}
            onChange={(e) => {
              const list = e.target.value
                .split(",")
                .map((s) => s.trim())
                .filter(Boolean);
              onUpdate("export", { instruments: list });
            }}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            {QLIB_EXPORT_TARGET_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </label>
        <label className="block">
          <span className="text-slate-400">行情数据源</span>
          <select
            value={p.source_mode ?? "kline"}
            onChange={(e) => {
              const source_mode = e.target.value as "quotes" | "reference" | "kline";
              onUpdate("export", {
                source_mode,
                ...(source_mode !== "kline" ? { include_macro_features: false } : {}),
              });
            }}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="kline">多周期 K 线 (kline)</option>
            <option value="reference">参考行情 (reference)</option>
            <option value="quotes">盘口双边报价 (quotes)</option>
          </select>
        </label>
        <label className="block">
          <span className="text-slate-400">K 线周期</span>
          <select
            value={p.freq ?? "day"}
            onChange={(e) => {
              const freq = e.target.value as QlibExportFrequency;
              const isMin = freq.endsWith("min");
              onUpdate("export", {
                freq,
                kline_interval: QLIB_FREQ_TO_KLINE_INTERVAL[freq],
                ...(isMin
                  ? { source_mode: "kline", instruments: ["WG-XAUUSD"], include_macro_features: false }
                  : freq !== "day"
                    ? { include_macro_features: false }
                    : {}),
              });
            }}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="day">日线 (day)</option>
            <option value="1h">60 分钟 (1h)</option>
            <option value="30min">30 分钟 (30min · 仅国际黄金)</option>
            <option value="15min">15 分钟 (15min · 仅国际黄金)</option>
            <option value="5min">5 分钟 (5min · 仅国际黄金)</option>
            <option value="1min">1 分钟 (1min · 仅国际黄金)</option>
          </select>
        </label>
        <NumericInputField
          label="买卖点差比例"
          step="0.0005"
          min={0.0001}
          max={0.049}
          value={p.spread_pct}
          onChange={(spread_pct) => onUpdate("export", { spread_pct })}
        />
        <label className="block">
          <span className="text-slate-400">数据输出目录（可选）</span>
          <input
            type="text"
            value={p.output_dir ?? ""}
            placeholder="留空用默认 QLIB_PROVIDER_URI"
            onChange={(e) => onUpdate("export", { output_dir: e.target.value.trim() || undefined })}
            className="field mt-1 w-full px-2.5 py-1.5"
          />
        </label>
        <label className="col-span-2 inline-flex items-center gap-2 text-slate-300">
          <input
            type="checkbox"
            disabled={(p.source_mode ?? "kline") !== "kline" || (p.freq ?? "day") !== "day"}
            checked={(p.source_mode ?? "kline") === "kline" && (p.freq ?? "day") === "day" && (p.include_macro_features ?? false)}
            onChange={(e) => onUpdate("export", { include_macro_features: e.target.checked })}
            className="accent-amber-400 disabled:opacity-40"
          />
          日线拼入宏观因子（仅 kline 日线生效）
        </label>
      </div>
    );
  }

  if (nodeId === "factors") {
    const p: QlibFactorEvaluateRequest = params.factors;
    return (
      <div className="grid grid-cols-2 gap-3 text-xs">
        <label className="col-span-2 block">
          <span className="text-slate-400">行情数据目录（留空继承上游）</span>
          <input
            type="text"
            value={p.provider_uri ?? ""}
            placeholder="自动使用上游导出目录"
            onChange={(e) => onUpdate("factors", { provider_uri: e.target.value.trim() || undefined })}
            className="field mt-1 w-full px-2.5 py-1.5"
          />
          <LinkedBadge value={linkedHints.provider_uri} label="上游行情目录" />
        </label>
        <label className="block">
          <span className="text-slate-400">因子组合</span>
          <select
            value={p.factor_preset ?? "au9999_timing"}
            onChange={(e) => onUpdate("factors", { factor_preset: e.target.value as QlibFactorPreset })}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="au9999_timing">au9999_timing</option>
            <option value="gold_core">gold_core</option>
            <option value="alpha158_lite">alpha158_lite</option>
            <option value="custom">custom（自定义表达式）</option>
          </select>
        </label>
        <label className="block">
          <span className="text-slate-400">K 线周期</span>
          <select
            value={p.freq ?? "day"}
            onChange={(e) => onUpdate("factors", { freq: e.target.value as QlibModelFrequency })}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="day">日线 (day)</option>
            <option value="1h">60 分钟 (1h)</option>
            <option value="30min">30 分钟 (30min)</option>
            <option value="15min">15 分钟 (15min)</option>
            <option value="5min">5 分钟 (5min)</option>
            <option value="1min">1 分钟 (1min)</option>
          </select>
        </label>
        <label className="block">
          <span className="text-slate-400">持仓周期</span>
          <select
            value={p.horizon ?? "1d"}
            onChange={(e) => onUpdate("factors", { horizon: e.target.value as HoldingPeriod })}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            {ALL_HOLDING_PERIODS.map((h) => (
              <option key={h} value={h}>
                {h}
              </option>
            ))}
          </select>
        </label>
        <label className="block">
          <span className="text-slate-400">收益标签口径</span>
          <select
            value={p.label_mode ?? "net"}
            onChange={(e) => onUpdate("factors", { label_mode: e.target.value as QlibLabelMode })}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="net">扣费净收益 (net)</option>
            <option value="gross">毛收益率 (gross)</option>
          </select>
        </label>
        {p.factor_preset === "custom" && (
          <label className="col-span-2 block">
            <span className="text-slate-400">自定义因子表达式（每行：因子名=表达式）</span>
            <textarea
              rows={3}
              value={customExprText}
              placeholder="mom_5=$close/Ref($close,5)-1"
              onChange={(e) => {
                const raw = e.target.value;
                setCustomExprText(raw);
                const parsed = parseCustomExpressions(raw);
                lastSyncedExprRef.current = formatCustomExpressions(parsed);
                onUpdate("factors", { custom_expressions: parsed });
              }}
              className="field mt-1 w-full px-2.5 py-1.5 font-mono text-[11px]"
            />
          </label>
        )}
      </div>
    );
  }

  if (nodeId === "train") {
    const p: QlibTrainRequest = params.train;
    return (
      <div className="grid grid-cols-2 gap-3 text-xs">
        <label className="col-span-2 block">
          <span className="text-slate-400">实验名称</span>
          <input
            type="text"
            value={p.experiment_name ?? ""}
            onChange={(e) => onUpdate("train", { experiment_name: e.target.value })}
            className="field mt-1 w-full px-2.5 py-1.5"
          />
        </label>
        <label className="col-span-2 block">
          <span className="text-slate-400">行情数据目录（留空继承上游）</span>
          <input
            type="text"
            value={p.provider_uri ?? ""}
            placeholder="自动使用上游导出目录"
            onChange={(e) => onUpdate("train", { provider_uri: e.target.value.trim() || undefined })}
            className="field mt-1 w-full px-2.5 py-1.5"
          />
          <LinkedBadge value={linkedHints.provider_uri} label="上游行情目录" />
        </label>
        <label className="block">
          <span className="text-slate-400">模型类型</span>
          <select
            value={p.model_type ?? "lgb"}
            onChange={(e) => onUpdate("train", { model_type: e.target.value as "lgb" | "linear" })}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="lgb">LightGBM (lgb)</option>
            <option value="linear">岭回归 (linear)</option>
          </select>
        </label>
        <label className="block">
          <span className="text-slate-400">因子组合</span>
          <select
            value={p.factor_preset ?? "au9999_timing"}
            onChange={(e) => onUpdate("train", { factor_preset: e.target.value as QlibFactorPreset })}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="au9999_timing">au9999_timing</option>
            <option value="gold_core">gold_core</option>
            <option value="alpha158_lite">alpha158_lite</option>
          </select>
        </label>
        <label className="block">
          <span className="text-slate-400">K 线周期</span>
          <select
            value={p.freq ?? "day"}
            onChange={(e) => onUpdate("train", { freq: e.target.value as QlibModelFrequency })}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="day">日线 (day)</option>
            <option value="1h">60 分钟 (1h)</option>
            <option value="30min">30 分钟 (30min)</option>
            <option value="15min">15 分钟 (15min)</option>
            <option value="5min">5 分钟 (5min)</option>
            <option value="1min">1 分钟 (1min)</option>
          </select>
        </label>
        <label className="block">
          <span className="text-slate-400">样本滚动方式</span>
          <select
            value={p.window_mode ?? "rolling"}
            onChange={(e) => onUpdate("train", { window_mode: e.target.value as QlibWindowMode })}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="rolling">固定滚动窗 (rolling)</option>
            <option value="expanding">扩张滚动窗 (expanding)</option>
          </select>
        </label>
        {p.window_mode === "rolling" ? (
          <>
            <NumericInputField
              label={p.freq?.endsWith("min") ? "滚动训练窗口（留空自动）" : "滚动训练窗口（K 线根数）"}
              min={80}
              max={5000}
              value={p.train_window_bars}
              onChange={(train_window_bars) => onUpdate("train", { train_window_bars })}
            />
            <NumericInputField
              label="滚动推进步长（K 线根数）"
              min={10}
              max={500}
              value={p.step_bars}
              onChange={(step_bars) => onUpdate("train", { step_bars })}
            />
          </>
        ) : (
          <NumericInputField
            label="滚动验证折数"
            min={1}
            max={20}
            value={p.n_splits}
            onChange={(n_splits) => onUpdate("train", { n_splits })}
          />
        )}
        <NumericInputField
          label="收益下界置信度"
          step="0.05"
          min={0.55}
          max={0.99}
          value={p.confidence_level}
          onChange={(confidence_level) => onUpdate("train", { confidence_level })}
        />
        {(p.model_type ?? "lgb") === "lgb" ? (
          <>
            <NumericInputField
              label="迭代轮数"
              min={10}
              max={500}
              value={p.num_boost_round}
              onChange={(num_boost_round) => onUpdate("train", { num_boost_round })}
            />
            <NumericInputField
              label="学习率"
              step="0.01"
              min={0.001}
              max={1}
              value={p.lgb_learning_rate}
              onChange={(lgb_learning_rate) => onUpdate("train", { lgb_learning_rate })}
            />
            <NumericInputField
              label="最大树深"
              min={2}
              max={8}
              value={p.lgb_max_depth}
              onChange={(lgb_max_depth) => onUpdate("train", { lgb_max_depth })}
            />
            <NumericInputField
              label="最大叶节点数"
              min={4}
              max={31}
              value={p.lgb_num_leaves}
              onChange={(lgb_num_leaves) => onUpdate("train", { lgb_num_leaves })}
            />
            <NumericInputField
              label="叶节点最小样本数"
              min={1}
              max={200}
              value={p.lgb_min_data_in_leaf}
              onChange={(lgb_min_data_in_leaf) => onUpdate("train", { lgb_min_data_in_leaf })}
            />
            <NumericInputField
              label="L1 正则系数"
              step="0.1"
              min={0}
              value={p.lgb_reg_alpha}
              onChange={(lgb_reg_alpha) => onUpdate("train", { lgb_reg_alpha })}
            />
            <NumericInputField
              label="L2 正则系数"
              step="0.1"
              min={0}
              value={p.lgb_reg_lambda}
              onChange={(lgb_reg_lambda) => onUpdate("train", { lgb_reg_lambda })}
            />
            <NumericInputField
              label="特征采样比例"
              step="0.1"
              min={0.1}
              max={1}
              value={p.lgb_feature_fraction}
              onChange={(lgb_feature_fraction) => onUpdate("train", { lgb_feature_fraction })}
            />
            <NumericInputField
              label="样本采样比例"
              step="0.1"
              min={0.1}
              max={1}
              value={p.lgb_bagging_fraction}
              onChange={(lgb_bagging_fraction) => onUpdate("train", { lgb_bagging_fraction })}
            />
          </>
        ) : (
          <NumericInputField
            label="岭回归 L2 正则系数"
            step="0.1"
            min={0.0001}
            value={p.ridge_alpha}
            onChange={(ridge_alpha) => onUpdate("train", { ridge_alpha })}
          />
        )}
        <div className="col-span-2">
          <span className="text-slate-400">持仓周期</span>
          <HorizonMultiSelect
            selected={p.horizons ?? ["1d", "1w"]}
            onChange={(horizons) => onUpdate("train", { horizons })}
          />
        </div>
        <label className="col-span-2 block">
          <span className="flex items-center justify-between text-slate-400">
            <span>模型导出目录</span>
            <button
              type="button"
              onClick={() => onUpdate("train", { output_model_dir: generateVersionedModelDir("qlib") })}
              className="text-[11px] text-amber-300 hover:text-amber-200"
            >
              生成新版本
            </button>
          </span>
          <input
            type="text"
            value={p.output_model_dir ?? ""}
            placeholder="留空自动生成带版本号目录"
            onChange={(e) => onUpdate("train", { output_model_dir: e.target.value.trim() || undefined })}
            className="field mt-1 w-full px-2.5 py-1.5"
          />
        </label>
        <label className="col-span-2 inline-flex items-center gap-2 text-slate-300">
          <input
            type="checkbox"
            checked={p.use_robust_zscore ?? true}
            onChange={(e) => onUpdate("train", { use_robust_zscore: e.target.checked })}
            className="accent-amber-400"
          />
          折内启用稳健标准化 (Robust Z-Score)
        </label>
      </div>
    );
  }

  if (nodeId === "backtest") {
    const p: QlibBacktestRequest = params.backtest;
    const internationalGold = p.instrument === "WG-XAUUSD";
    return (
      <div className="grid grid-cols-2 gap-3 text-xs">
        {internationalGold && p.freq !== "day" && (
          <p className="col-span-2 text-slate-400">短线模拟使用下一根分钟线收盘价成交，计入点差与手续费。</p>
        )}
        <label className="col-span-2 block">
          <span className="text-slate-400">行情数据目录（留空继承上游）</span>
          <input
            type="text"
            value={p.provider_uri ?? ""}
            placeholder="自动使用上游导出目录"
            onChange={(e) => onUpdate("backtest", { provider_uri: e.target.value.trim() || undefined })}
            className="field mt-1 w-full px-2.5 py-1.5"
          />
          <LinkedBadge value={linkedHints.provider_uri} label="上游行情目录" />
        </label>
        <TargetSymbolSelect
          label="标的代码"
          value={p.instrument}
          onChange={(instrument) => onUpdate("backtest", { instrument })}
        />
        <label className="block">
          <span className="text-slate-400">因子组合</span>
          <select
            value={p.factor_preset ?? "au9999_timing"}
            onChange={(e) => onUpdate("backtest", { factor_preset: e.target.value as QlibFactorPreset })}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="au9999_timing">au9999_timing</option>
            <option value="gold_core">gold_core</option>
            <option value="alpha158_lite">alpha158_lite</option>
          </select>
        </label>
        <label className="block">
          <span className="text-slate-400">K 线周期</span>
          <select
            value={p.freq ?? "day"}
            onChange={(e) => onUpdate("backtest", { freq: e.target.value as QlibModelFrequency })}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="day">日线 (day)</option>
            <option value="1h">60 分钟 (1h)</option>
            <option value="30min">30 分钟 (30min)</option>
            <option value="15min">15 分钟 (15min)</option>
            <option value="5min">5 分钟 (5min)</option>
            <option value="1min">1 分钟 (1min)</option>
          </select>
        </label>
        <label className="block">
          <span className="text-slate-400">持仓周期</span>
          <select
            value={p.horizon ?? "1d"}
            onChange={(e) => onUpdate("backtest", { horizon: e.target.value as HoldingPeriod })}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            {ALL_HOLDING_PERIODS.map((h) => (
              <option key={h} value={h}>
                {h}
              </option>
            ))}
          </select>
        </label>
        <label className="block">
          <span className="text-slate-400">模型类型</span>
          <select
            value={p.model_type ?? "lgb"}
            onChange={(e) => onUpdate("backtest", { model_type: e.target.value as "lgb" | "linear" })}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="lgb">LightGBM (lgb)</option>
            <option value="linear">岭回归 (linear)</option>
          </select>
        </label>
        <label className="block">
          <span className="text-slate-400">收益标签口径</span>
          <select
            value={p.label_mode ?? "gross"}
            onChange={(e) => onUpdate("backtest", { label_mode: e.target.value as QlibLabelMode })}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="gross">毛收益率 (gross · 回测推荐)</option>
            <option value="net">扣费净收益 (net)</option>
          </select>
        </label>
        <label className="block">
          <span className="text-slate-400">样本滚动方式</span>
          <select
            value={p.window_mode ?? "rolling"}
            onChange={(e) => onUpdate("backtest", { window_mode: e.target.value as QlibWindowMode })}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="rolling">固定滚动窗 (rolling)</option>
            <option value="expanding">扩张滚动窗 (expanding)</option>
          </select>
        </label>
        {p.window_mode === "rolling" && (
          <>
            <NumericInputField
              label={p.freq?.endsWith("min") ? "滚动训练窗口（留空自动）" : "滚动训练窗口（K 线根数）"}
              min={80}
              max={5000}
              value={p.train_window_bars}
              onChange={(train_window_bars) => onUpdate("backtest", { train_window_bars })}
            />
            <NumericInputField
              label="滚动推进步长（K 线根数）"
              min={10}
              max={500}
              value={p.step_bars}
              onChange={(step_bars) => onUpdate("backtest", { step_bars })}
            />
          </>
        )}
        <NumericInputField
          label="收益下界置信度"
          step="0.05"
          min={0.55}
          max={0.99}
          value={p.confidence_level}
          onChange={(confidence_level) => onUpdate("backtest", { confidence_level })}
        />
        {(p.model_type ?? "lgb") === "lgb" ? (
          <>
            <NumericInputField
              label="迭代轮数"
              min={10}
              max={500}
              value={p.num_boost_round}
              onChange={(num_boost_round) => onUpdate("backtest", { num_boost_round })}
            />
            <NumericInputField
              label="学习率"
              step="0.01"
              min={0.001}
              max={1}
              value={p.lgb_learning_rate}
              onChange={(lgb_learning_rate) => onUpdate("backtest", { lgb_learning_rate })}
            />
            <NumericInputField
              label="最大树深"
              min={2}
              max={8}
              value={p.lgb_max_depth}
              onChange={(lgb_max_depth) => onUpdate("backtest", { lgb_max_depth })}
            />
            <NumericInputField
              label="最大叶节点数"
              min={4}
              max={31}
              value={p.lgb_num_leaves}
              onChange={(lgb_num_leaves) => onUpdate("backtest", { lgb_num_leaves })}
            />
            <NumericInputField
              label="叶节点最小样本数"
              min={1}
              max={200}
              value={p.lgb_min_data_in_leaf}
              onChange={(lgb_min_data_in_leaf) => onUpdate("backtest", { lgb_min_data_in_leaf })}
            />
            <NumericInputField
              label="L1 正则系数"
              step="0.1"
              min={0}
              value={p.lgb_reg_alpha}
              onChange={(lgb_reg_alpha) => onUpdate("backtest", { lgb_reg_alpha })}
            />
            <NumericInputField
              label="L2 正则系数"
              step="0.1"
              min={0}
              value={p.lgb_reg_lambda}
              onChange={(lgb_reg_lambda) => onUpdate("backtest", { lgb_reg_lambda })}
            />
            <NumericInputField
              label="特征采样比例"
              step="0.1"
              min={0.1}
              max={1}
              value={p.lgb_feature_fraction}
              onChange={(lgb_feature_fraction) => onUpdate("backtest", { lgb_feature_fraction })}
            />
            <NumericInputField
              label="样本采样比例"
              step="0.1"
              min={0.1}
              max={1}
              value={p.lgb_bagging_fraction}
              onChange={(lgb_bagging_fraction) => onUpdate("backtest", { lgb_bagging_fraction })}
            />
          </>
        ) : (
          <NumericInputField
            label="岭回归 L2 正则系数"
            step="0.1"
            min={0.0001}
            value={p.ridge_alpha}
            onChange={(ridge_alpha) => onUpdate("backtest", { ridge_alpha })}
          />
        )}
        <NumericInputField
          label="回测买卖点差比例"
          min={0.0001}
          max={0.049}
          step={0.0001}
          value={p.spread_pct}
          onChange={(spread_pct) => onUpdate("backtest", { spread_pct })}
        />
        <NumericInputField
          label="开仓费率"
          min={0}
          max={0.099}
          step={0.0001}
          value={p.open_cost}
          onChange={(open_cost) => onUpdate("backtest", { open_cost })}
        />
        <NumericInputField
          label="平仓费率"
          min={0}
          max={0.099}
          step={0.0001}
          value={p.close_cost}
          onChange={(close_cost) => onUpdate("backtest", { close_cost })}
        />
        <NumericInputField
          label="开仓阈值"
          step="0.0005"
          value={p.buy_thresh}
          onChange={(buy_thresh) => onUpdate("backtest", { buy_thresh })}
        />
        <NumericInputField
          label="平仓阈值"
          step="0.0005"
          value={p.sell_thresh}
          onChange={(sell_thresh) => onUpdate("backtest", { sell_thresh })}
        />
        <NumericInputField
          label={internationalGold ? "初始资金（美元）" : "初始资金（元）"}
          min={1000}
          value={p.initial_cash}
          onChange={(initial_cash) => onUpdate("backtest", { initial_cash })}
        />
        <NumericInputField
          label={internationalGold ? "最小交易单位（盎司）" : "最小交易单位（克/手）"}
          min={1}
          value={p.trade_unit_grams}
          onChange={(trade_unit_grams) => onUpdate("backtest", { trade_unit_grams })}
        />
        <label className="col-span-2 inline-flex items-center gap-2 text-slate-300">
          <input
            type="checkbox"
            checked={p.use_lcb_gate ?? false}
            onChange={(e) => onUpdate("backtest", { use_lcb_gate: e.target.checked })}
            className="accent-amber-400"
          />
          开仓需满足收益下界 &gt; 0
        </label>
      </div>
    );
  }

  const p: QlibSignalRequest = params.signal;
  return (
    <div className="grid grid-cols-2 gap-3 text-xs">
      <label className="col-span-2 block">
        <span className="text-slate-400">模型产物目录（留空继承上游）</span>
        <input
          type="text"
          value={p.model_dir ?? ""}
          placeholder="自动使用上游 Qlib 训练产物目录"
          onChange={(e) => onUpdate("signal", { model_dir: e.target.value.trim() || undefined })}
          className="field mt-1 w-full px-2.5 py-1.5"
        />
        <LinkedBadge value={linkedHints.model_dir} label="上游模型目录" />
      </label>
      <TargetSymbolSelect
        label="标的代码"
        value={p.instrument}
        onChange={(instrument) => onUpdate("signal", { instrument })}
      />
      <label className="block">
        <span className="text-slate-400">持仓周期</span>
        <select
          value={p.horizon ?? "1d"}
          onChange={(e) => onUpdate("signal", { horizon: e.target.value as HoldingPeriod })}
          className="field mt-1 w-full px-2.5 py-1.5"
        >
          {ALL_HOLDING_PERIODS.map((h) => (
            <option key={h} value={h}>
              {h}
            </option>
          ))}
        </select>
      </label>
      <NumericInputField
        label="建议交易量（克）"
        min={1}
        value={p.trade_grams}
        onChange={(trade_grams) => onUpdate("signal", { trade_grams })}
      />
      <label className="block">
        <span className="text-slate-400">K 线周期</span>
        <select
          value={p.freq ?? "day"}
          onChange={(e) => onUpdate("signal", { freq: e.target.value as QlibModelFrequency })}
          className="field mt-1 w-full px-2.5 py-1.5"
        >
          <option value="day">日线 (day)</option>
          <option value="1h">60 分钟 (1h)</option>
          <option value="30min">30 分钟 (30min)</option>
          <option value="15min">15 分钟 (15min)</option>
          <option value="5min">5 分钟 (5min)</option>
          <option value="1min">1 分钟 (1min)</option>
        </select>
      </label>
      <label className="col-span-2 inline-flex items-center gap-2 text-slate-300">
        <input
          type="checkbox"
          checked={p.publish_alert ?? false}
          onChange={(e) => onUpdate("signal", { publish_alert: e.target.checked })}
          className="accent-amber-400"
        />
        推送买卖信号至人工复核队列
      </label>
    </div>
  );
}
