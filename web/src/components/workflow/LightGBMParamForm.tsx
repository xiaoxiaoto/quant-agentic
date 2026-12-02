import type {
  LightGBMBacktestRequest,
  LightGBMSamplesRequest,
  LightGBMTrainRequest,
  LightGBMValidateRequest,
} from "../../api/types";
import { HorizonMultiSelect, LinkedBadge, NumericInputField, TargetSymbolSelect } from "./WorkflowFormFields";
import {
  DEFAULT_LIGHTGBM_TARGET,
  LIGHTGBM_TARGET_OPTIONS,
  generateVersionedModelDir,
  type LightGBMNodeParamsMap,
} from "./types";

interface LightGBMParamFormProps {
  nodeId: string;
  params: LightGBMNodeParamsMap;
  linkedHints: Record<string, string | null | undefined>;
  onUpdate: <K extends keyof LightGBMNodeParamsMap>(
    nodeId: K,
    patch: Partial<LightGBMNodeParamsMap[K]>
  ) => void;
}

export function LightGBMParamForm({ nodeId, params, linkedHints, onUpdate }: LightGBMParamFormProps) {
  if (nodeId === "samples") {
    const p: LightGBMSamplesRequest & { source_mode: "reference" | "quotes" } = params.samples;
    return (
      <div className="grid grid-cols-2 gap-3 text-xs">
        {p.source_mode === "reference" ? (
          <TargetSymbolSelect
            label="标的代码"
            value={p.reference_product_code}
            options={LIGHTGBM_TARGET_OPTIONS}
            onChange={(reference_product_code) => onUpdate("samples", { reference_product_code })}
          />
        ) : (
          <TargetSymbolSelect
            label="标的代码（可选）"
            value={p.product_code}
            options={LIGHTGBM_TARGET_OPTIONS}
            allowEmpty
            emptyLabel="默认读取配置"
            onChange={(product_code) => onUpdate("samples", { product_code })}
          />
        )}

        <label className="block">
          <span className="text-slate-400">行情数据源</span>
          <select
            value={p.source_mode}
            onChange={(e) => {
              const mode = e.target.value as "reference" | "quotes";
              onUpdate("samples", {
                source_mode: mode,
                reference_product_code:
                  mode === "reference" ? p.reference_product_code || DEFAULT_LIGHTGBM_TARGET : undefined,
                product_code: mode === "quotes" ? p.product_code : undefined,
              });
            }}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="reference">参考行情 (reference)</option>
            <option value="quotes">盘口双边报价 (quotes)</option>
          </select>
        </label>

        {p.source_mode === "reference" && (
          <NumericInputField
            label="买卖点差比例"
            step="0.0005"
            min={0.0001}
            max={0.049}
            value={p.spread_pct}
            onChange={(spread_pct) => onUpdate("samples", { spread_pct })}
          />
        )}

        <label className={p.source_mode === "reference" ? "block" : "col-span-2 block"}>
          <span className="text-slate-400">样本导出路径（可选）</span>
          <input
            type="text"
            value={p.export_samples_path ?? ""}
            placeholder="留空自动生成 .jsonl"
            onChange={(e) => onUpdate("samples", { export_samples_path: e.target.value.trim() || undefined })}
            className="field mt-1 w-full px-2.5 py-1.5"
          />
        </label>

        <div className="col-span-2">
          <span className="text-slate-400">持仓周期</span>
          <HorizonMultiSelect
            selected={p.horizons ?? ["1h", "4h"]}
            onChange={(horizons) => onUpdate("samples", { horizons })}
          />
        </div>

        <label className="col-span-2 inline-flex cursor-pointer items-center gap-2 text-slate-300">
          <input
            type="checkbox"
            checked={p.exclude_synthetic ?? true}
            onChange={(e) => onUpdate("samples", { exclude_synthetic: e.target.checked })}
            className="accent-amber-400"
          />
          排除模拟合成报价
        </label>
      </div>
    );
  }

  if (nodeId === "validate") {
    const p: LightGBMValidateRequest = params.validate;
    return (
      <div className="grid grid-cols-2 gap-3 text-xs">
        <div className="col-span-2">
          <label className="block">
            <span className="text-slate-400">样本文件路径（留空继承上游）</span>
            <input
              type="text"
              value={p.samples_path ?? ""}
              placeholder={linkedHints.samples_path ?? "自动承接「PIT 样本构建」输出"}
              onChange={(e) => onUpdate("validate", { samples_path: e.target.value.trim() || undefined })}
              className="field mt-1 w-full px-2.5 py-1.5"
            />
          </label>
          <LinkedBadge value={linkedHints.samples_path} label="上游样本文件" />
        </div>

        <NumericInputField
          label="滚动验证折数"
          min={1}
          max={10}
          value={p.n_splits}
          onChange={(n_splits) => onUpdate("validate", { n_splits })}
        />
        <NumericInputField
          label="迭代轮数"
          min={10}
          max={500}
          value={p.num_boost_round}
          onChange={(num_boost_round) => onUpdate("validate", { num_boost_round })}
        />
        <NumericInputField
          label="学习率"
          step="0.01"
          min={0.001}
          max={1}
          value={p.learning_rate}
          onChange={(learning_rate) => onUpdate("validate", { learning_rate })}
        />
        <NumericInputField
          label="最大树深（-1 不限）"
          min={-1}
          max={16}
          value={p.max_depth}
          onChange={(max_depth) => onUpdate("validate", { max_depth })}
        />
        <NumericInputField
          label="最大叶节点数"
          min={2}
          max={63}
          value={p.num_leaves}
          onChange={(num_leaves) => onUpdate("validate", { num_leaves })}
        />
        <NumericInputField
          label="叶节点最小样本数"
          min={1}
          max={200}
          value={p.min_data_in_leaf}
          onChange={(min_data_in_leaf) => onUpdate("validate", { min_data_in_leaf })}
        />
        <NumericInputField
          label="L1 正则系数"
          step="0.1"
          min={0}
          value={p.reg_alpha}
          onChange={(reg_alpha) => onUpdate("validate", { reg_alpha })}
        />
        <NumericInputField
          label="L2 正则系数"
          step="0.1"
          min={0}
          value={p.reg_lambda}
          onChange={(reg_lambda) => onUpdate("validate", { reg_lambda })}
        />
        <NumericInputField
          label="特征采样比例"
          step="0.1"
          min={0.1}
          max={1}
          value={p.feature_fraction}
          onChange={(feature_fraction) => onUpdate("validate", { feature_fraction })}
        />
        <NumericInputField
          label="样本采样比例"
          step="0.1"
          min={0.1}
          max={1}
          value={p.bagging_fraction}
          onChange={(bagging_fraction) => onUpdate("validate", { bagging_fraction })}
        />
        <NumericInputField
          label="收益下界置信度"
          step="0.05"
          min={0.55}
          max={0.99}
          value={p.confidence_level}
          onChange={(confidence_level) => onUpdate("validate", { confidence_level })}
        />
        <NumericInputField
          label="买卖点差比例"
          step="0.0005"
          min={0.0001}
          max={0.049}
          value={p.spread_pct}
          onChange={(spread_pct) => onUpdate("validate", { spread_pct })}
        />

        <div className="col-span-2">
          <span className="text-slate-400">持仓周期</span>
          <HorizonMultiSelect
            selected={p.horizons ?? ["1h", "4h"]}
            onChange={(horizons) => onUpdate("validate", { horizons })}
          />
        </div>
      </div>
    );
  }

  if (nodeId === "train") {
    const p: LightGBMTrainRequest = params.train;
    return (
      <div className="grid grid-cols-2 gap-3 text-xs">
        <div className="col-span-2">
          <label className="block">
            <span className="text-slate-400">样本文件路径（留空继承上游）</span>
            <input
              type="text"
              value={p.samples_path ?? ""}
              placeholder={linkedHints.samples_path ?? "自动承接「PIT 样本构建」输出"}
              onChange={(e) => onUpdate("train", { samples_path: e.target.value.trim() || undefined })}
              className="field mt-1 w-full px-2.5 py-1.5"
            />
          </label>
          <LinkedBadge value={linkedHints.samples_path} label="上游样本文件" />
        </div>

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
          value={p.learning_rate}
          onChange={(learning_rate) => onUpdate("train", { learning_rate })}
        />
        <NumericInputField
          label="最大树深（-1 不限）"
          min={-1}
          max={16}
          value={p.max_depth}
          onChange={(max_depth) => onUpdate("train", { max_depth })}
        />
        <NumericInputField
          label="最大叶节点数"
          min={2}
          max={63}
          value={p.num_leaves}
          onChange={(num_leaves) => onUpdate("train", { num_leaves })}
        />
        <NumericInputField
          label="叶节点最小样本数"
          min={1}
          max={200}
          value={p.min_data_in_leaf}
          onChange={(min_data_in_leaf) => onUpdate("train", { min_data_in_leaf })}
        />
        <NumericInputField
          label="L1 正则系数"
          step="0.1"
          min={0}
          value={p.reg_alpha}
          onChange={(reg_alpha) => onUpdate("train", { reg_alpha })}
        />
        <NumericInputField
          label="L2 正则系数"
          step="0.1"
          min={0}
          value={p.reg_lambda}
          onChange={(reg_lambda) => onUpdate("train", { reg_lambda })}
        />
        <NumericInputField
          label="特征采样比例"
          step="0.1"
          min={0.1}
          max={1}
          value={p.feature_fraction}
          onChange={(feature_fraction) => onUpdate("train", { feature_fraction })}
        />
        <NumericInputField
          label="样本采样比例"
          step="0.1"
          min={0.1}
          max={1}
          value={p.bagging_fraction}
          onChange={(bagging_fraction) => onUpdate("train", { bagging_fraction })}
        />
        <NumericInputField
          label="收益下界置信度"
          step="0.05"
          min={0.55}
          max={0.99}
          value={p.confidence_level}
          onChange={(confidence_level) => onUpdate("train", { confidence_level })}
        />

        <label className="col-span-2 block">
          <span className="flex items-center justify-between text-slate-400">
            <span>模型导出目录</span>
            <button
              type="button"
              onClick={() => onUpdate("train", { output_model_dir: generateVersionedModelDir("lightgbm") })}
              className="text-[11px] text-amber-300 hover:text-amber-200"
            >
              生成新版本
            </button>
          </span>
          <input
            type="text"
            value={p.output_model_dir ?? ""}
            placeholder="models/lightgbm/v2026..."
            onChange={(e) => onUpdate("train", { output_model_dir: e.target.value })}
            className="field mt-1 w-full px-2.5 py-1.5"
          />
        </label>

        <div className="col-span-2">
          <span className="text-slate-400">持仓周期</span>
          <HorizonMultiSelect
            selected={p.horizons ?? ["1h", "4h"]}
            onChange={(horizons) => onUpdate("train", { horizons })}
          />
        </div>
      </div>
    );
  }

  const p: LightGBMBacktestRequest = params.backtest;
  return (
    <div className="grid grid-cols-2 gap-3 text-xs">
      <div className="col-span-2">
        <label className="block">
          <span className="text-slate-400">模型产物目录（留空继承上游）</span>
          <input
            type="text"
            value={p.model_dir ?? ""}
            placeholder={linkedHints.model_dir ?? "自动承接「模型训练与导出」输出"}
            onChange={(e) => onUpdate("backtest", { model_dir: e.target.value.trim() || undefined })}
            className="field mt-1 w-full px-2.5 py-1.5"
          />
        </label>
        <LinkedBadge value={linkedHints.model_dir} label="上游模型目录" />
      </div>
      <TargetSymbolSelect
        label="标的代码（可选）"
        value={p.product_code}
        options={LIGHTGBM_TARGET_OPTIONS}
        allowEmpty
        emptyLabel="继承训练标的"
        className="col-span-2 block"
        onChange={(product_code) => onUpdate("backtest", { product_code })}
      />
      <label className="col-span-2 flex items-center gap-2">
        <input
          type="checkbox"
          checked={p.allow_cross_source ?? false}
          onChange={(e) => onUpdate("backtest", { allow_cross_source: e.target.checked })}
        />
        允许跨标的回测
      </label>
      <NumericInputField
        label="初始资金（元）"
        min={1000}
        step={1000}
        value={p.initial_cash}
        onChange={(initial_cash) => onUpdate("backtest", { initial_cash })}
      />
      <NumericInputField
        label="单笔交易量（克）"
        min={0.5}
        step={0.5}
        value={p.trade_grams}
        onChange={(trade_grams) => onUpdate("backtest", { trade_grams })}
      />
      <NumericInputField
        label="定投基准间隔"
        min={1}
        value={p.dca_step_interval}
        onChange={(dca_step_interval) => onUpdate("backtest", { dca_step_interval })}
      />
      <NumericInputField
        label="开仓净收益门槛"
        step="0.0005"
        value={p.edge_threshold}
        onChange={(edge_threshold) => onUpdate("backtest", { edge_threshold })}
      />
      <label className="flex items-center gap-2 text-xs text-slate-300">
        <input
          type="checkbox"
          checked={p.use_lcb_gate ?? false}
          onChange={(e) => onUpdate("backtest", { use_lcb_gate: e.target.checked })}
          className="accent-amber-400"
        />
        严格使用收益置信下界（LCB）门禁
      </label>
      <label className="flex items-center gap-2 text-xs text-slate-300">
        <input
          type="checkbox"
          checked={p.apply_news_risk ?? false}
          onChange={(e) => onUpdate("backtest", { apply_news_risk: e.target.checked })}
          className="accent-amber-400"
        />
        启用实时新闻风控拦截
      </label>
    </div>
  );
}
