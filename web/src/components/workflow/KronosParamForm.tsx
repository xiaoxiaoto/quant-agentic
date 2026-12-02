import type {
  KronosBacktestRequest,
  KronosExportRequest,
  KronosFreq,
  KronosPrepareRequest,
  KronosTrainMode,
  KronosTrainRequest,
} from "../../api/types";
import { CommaListInputField, HorizonMultiSelect, LinkedBadge, NumericInputField } from "./WorkflowFormFields";
import { KRONOS_HOLDING_PERIODS, type KronosNodeParamsMap } from "./types";

interface KronosParamFormProps {
  nodeId: string;
  params: KronosNodeParamsMap;
  linkedHints: Record<string, string | null | undefined>;
  onUpdate: <K extends keyof KronosNodeParamsMap>(
    nodeId: K,
    patch: Partial<KronosNodeParamsMap[K]>
  ) => void;
}

export function KronosParamForm({ nodeId, params, linkedHints, onUpdate }: KronosParamFormProps) {
  if (nodeId === "prepare") {
    const p: KronosPrepareRequest = params.prepare;
    return (
      <div className="grid grid-cols-1 gap-3 text-xs">
        <label className="block">
          <span className="text-slate-400">标的编码</span>
          <select
            value={p.product_code ?? "SGE-Au99.99"}
            onChange={(e) => onUpdate("prepare", { product_code: e.target.value })}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="SGE-Au99.99">SGE-Au99.99（上金所 Au99.99）</option>
            <option value="WG-XAUUSD">WG-XAUUSD（国际现货黄金）</option>
          </select>
        </label>
        <label className="block">
          <span className="text-slate-400">K 线周期</span>
          <select
            value={p.freq ?? "day"}
            onChange={(e) => onUpdate("prepare", { freq: e.target.value as KronosFreq })}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="m5">5 分钟 (m5)</option>
            <option value="m15">15 分钟 (m15)</option>
            <option value="m30">30 分钟 (m30)</option>
            <option value="m60">1 小时 (m60)</option>
            <option value="4h">4 小时 (4h)</option>
            <option value="day">日线 (day)</option>
            <option value="week">周线 (week)</option>
          </select>
        </label>
        <NumericInputField
          label="上下文窗口（K 线根数）"
          min={16}
          max={512}
          value={p.context_length}
          onChange={(context_length) => onUpdate("prepare", { context_length })}
        />
        <div>
          <span className="text-slate-400">持仓周期</span>
          <HorizonMultiSelect
            selected={p.horizons ?? ["1d", "1w"]}
            options={KRONOS_HOLDING_PERIODS}
            onChange={(horizons) => onUpdate("prepare", { horizons })}
          />
        </div>
      </div>
    );
  }

  if (nodeId === "train") {
    const p: KronosTrainRequest = params.train;
    return (
      <div className="grid grid-cols-2 gap-3 text-xs">
        <label className="col-span-2 block">
          <span className="text-slate-400">实验名称</span>
          <input
            type="text"
            value={p.experiment_name ?? ""}
            onChange={(e) => onUpdate("train", { experiment_name: e.target.value || undefined })}
            className="field mt-1 w-full px-2.5 py-1.5"
          />
        </label>
        <label className="col-span-2 block">
          <span className="text-slate-400">训练模式</span>
          <select
            value={p.train_mode ?? "calibration_only"}
            onChange={(e) => onUpdate("train", { train_mode: e.target.value as KronosTrainMode })}
            className="field mt-1 w-full px-2.5 py-1.5"
          >
            <option value="calibration_only">冻结主干，训练收益校准</option>
            <option value="backbone_finetune">微调主干并训练收益校准</option>
          </select>
        </label>
        <NumericInputField
          label="滚动验证折数"
          min={1}
          max={10}
          value={p.n_splits}
          onChange={(n_splits) => onUpdate("train", { n_splits })}
        />
        <NumericInputField
          label="留出比例"
          min={0}
          max={0.45}
          step={0.05}
          value={p.holdout_ratio}
          onChange={(holdout_ratio) => onUpdate("train", { holdout_ratio })}
        />
        <NumericInputField
          label="收益下界置信度"
          step={0.05}
          min={0.55}
          max={0.99}
          value={p.confidence_level}
          onChange={(confidence_level) => onUpdate("train", { confidence_level })}
        />
        <NumericInputField
          label="推理采样条数"
          min={1}
          max={32}
          value={p.sample_count}
          onChange={(sample_count) => onUpdate("train", { sample_count })}
        />
        <NumericInputField
          label="随机种子"
          min={0}
          value={p.seed}
          onChange={(seed) => onUpdate("train", { seed })}
        />
        <NumericInputField
          label="最大训练样本数（可选）"
          min={30}
          placeholder="留空不限"
          value={p.max_samples}
          onChange={(max_samples) => onUpdate("train", { max_samples })}
        />
        {p.train_mode === "backbone_finetune" && (
          <>
            <label className="col-span-2 block">
              <span className="text-slate-400">微调目标周期</span>
              <select
                value={p.finetune_horizon ?? ""}
                onChange={(e) =>
                  onUpdate("train", {
                    finetune_horizon: (e.target.value || undefined) as KronosTrainRequest["finetune_horizon"],
                  })
                }
                className="field mt-1 w-full px-2.5 py-1.5"
              >
                <option value="">自动对齐主周期（优先 1w）</option>
                {KRONOS_HOLDING_PERIODS.map((h) => (
                  <option key={h} value={h}>
                    {h}
                  </option>
                ))}
              </select>
            </label>
            <NumericInputField
              label="微调轮数"
              min={1}
              max={20}
              value={p.finetune_epochs}
              onChange={(finetune_epochs) => onUpdate("train", { finetune_epochs })}
            />
            <NumericInputField
              label="微调学习率"
              min={0.000001}
              step={0.00005}
              value={p.finetune_lr}
              onChange={(finetune_lr) => onUpdate("train", { finetune_lr })}
            />
            <NumericInputField
              label="微调批大小"
              min={1}
              max={32}
              value={p.finetune_batch_size}
              onChange={(finetune_batch_size) => onUpdate("train", { finetune_batch_size })}
            />
            <NumericInputField
              label="微调权重衰减"
              min={0}
              max={1}
              step={0.005}
              value={p.finetune_weight_decay}
              onChange={(finetune_weight_decay) => onUpdate("train", { finetune_weight_decay })}
            />
            <NumericInputField
              label="梯度裁剪阈值"
              min={0.1}
              max={100}
              step={0.5}
              value={p.finetune_grad_clip}
              onChange={(finetune_grad_clip) => onUpdate("train", { finetune_grad_clip })}
            />
            <label className="col-span-2 inline-flex items-center gap-2 text-slate-300">
              <input
                type="checkbox"
                checked={p.use_lora ?? false}
                onChange={(e) => onUpdate("train", { use_lora: e.target.checked })}
                className="accent-amber-400"
              />
              启用 LoRA 低秩微调
            </label>
            {p.use_lora && (
              <>
                <NumericInputField
                  label="LoRA 秩 (r)"
                  min={1}
                  max={128}
                  value={p.lora_rank}
                  onChange={(lora_rank) => onUpdate("train", { lora_rank })}
                />
                <NumericInputField
                  label="LoRA 缩放系数 (alpha)"
                  step={1}
                  min={1}
                  max={512}
                  value={p.lora_alpha}
                  onChange={(lora_alpha) => onUpdate("train", { lora_alpha })}
                />
                <NumericInputField
                  label="LoRA Dropout"
                  step={0.05}
                  min={0}
                  max={0.95}
                  value={p.lora_dropout}
                  onChange={(lora_dropout) => onUpdate("train", { lora_dropout })}
                />
                <CommaListInputField
                  label="LoRA 目标层（可选，逗号分隔）"
                  value={p.lora_target_modules}
                  placeholder="留空默认 q_proj,k_proj,v_proj,out_proj"
                  onChange={(lora_target_modules) => onUpdate("train", { lora_target_modules })}
                  className="col-span-2 block"
                />
              </>
            )}
          </>
        )}
        <div className="col-span-2">
          <LinkedBadge label="继承数据集" value={p.dataset_dir ?? linkedHints.dataset_dir} />
        </div>
      </div>
    );
  }

  if (nodeId === "backtest") {
    const p: KronosBacktestRequest = params.backtest;
    return (
      <div className="grid grid-cols-1 gap-3 text-xs">
        <NumericInputField
          label="开仓净收益门槛"
          step={0.0005}
          value={p.edge_threshold}
          onChange={(edge_threshold) => onUpdate("backtest", { edge_threshold })}
        />
        <NumericInputField
          label="平仓退出阈值"
          step={0.001}
          max={0}
          value={p.exit_threshold}
          onChange={(exit_threshold) => onUpdate("backtest", { exit_threshold })}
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
        <LinkedBadge label="继承实验" value={p.run_id ?? linkedHints.run_id} />
      </div>
    );
  }

  const p: KronosExportRequest = params.export;
  return (
    <div className="grid grid-cols-1 gap-3 text-xs">
      <label className="block">
        <span className="text-slate-400">模型目录（留空自动生成）</span>
        <input
          type="text"
          value={p.output_model_dir ?? ""}
          onChange={(e) => onUpdate("export", { output_model_dir: e.target.value || undefined })}
          className="field mt-1 w-full px-2.5 py-1.5"
        />
      </label>
      <LinkedBadge label="继承实验" value={p.run_id ?? linkedHints.run_id} />
    </div>
  );
}
