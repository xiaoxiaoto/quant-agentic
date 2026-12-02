import type {
  KronosBacktestRequest,
  KronosExportRequest,
  KronosFreq,
  KronosPrepareRequest,
  KronosTrainMode,
  KronosTrainRequest,
} from "../../api/types";
import { LinkedBadge, NumericInputField } from "./WorkflowFormFields";
import type { KronosNodeParamsMap } from "./types";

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
