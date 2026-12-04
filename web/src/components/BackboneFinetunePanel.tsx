import { useState, type FormEvent } from "react";
import { api } from "../api/client";
import type { HoldingPeriod, KronosTrainReport, TimesFMTrainReport } from "../api/types";

interface NumericField {
  key: string;
  label: string;
  initial: number;
  min: number;
  max?: number;
  step?: number;
  exclusiveMin?: boolean;
  exclusiveMax?: boolean;
}

const LORA_FIELDS: readonly NumericField[] = [
  { key: "lora_rank", label: "LoRA 秩", initial: 16, min: 1, max: 128, step: 1 },
  { key: "lora_alpha", label: "LoRA 缩放系数", initial: 32, min: 0, max: 512, exclusiveMin: true },
  { key: "lora_dropout", label: "LoRA Dropout", initial: 0.05, min: 0, max: 1, exclusiveMax: true },
] as const;

const HORIZONS: readonly HoldingPeriod[] = ["1h", "4h", "1d", "3d", "1w", "2w", "1m"];

function numericFields(family: "timesfm" | "kronos"): NumericField[] {
  return [
    { key: "finetune_epochs", label: "微调轮数", initial: family === "timesfm" ? 3 : 5, min: 1, max: 20, step: 1 },
    { key: "finetune_lr", label: "微调学习率", initial: family === "timesfm" ? 0.0001 : 0.0003, min: 0, exclusiveMin: true },
    { key: "finetune_batch_size", label: "微调批大小", initial: 4, min: 1, max: 32, step: 1 },
    { key: "finetune_weight_decay", label: "权重衰减", initial: 0.01, min: 0, max: 1 },
    ...(family === "timesfm"
      ? [{ key: "unfreeze_last_layers", label: "末尾可训练层数", initial: 0, min: 0, max: 8, step: 1 }]
      : [{ key: "finetune_grad_clip", label: "梯度裁剪阈值", initial: 3, min: 0, max: 100, exclusiveMin: true }]),
    { key: "n_splits", label: "滚动验证折数", initial: 3, min: 1, max: 10, step: 1 },
    { key: "holdout_ratio", label: "样本外留出比例", initial: 0.2, min: 0, max: 0.5, exclusiveMax: true },
  ];
}

interface BackboneFinetunePanelProps {
  family: "timesfm" | "kronos";
  visible: boolean;
}

export function BackboneFinetunePanel({ family, visible }: BackboneFinetunePanelProps) {
  const [values, setValues] = useState<Record<string, string>>(() => Object.fromEntries(
    [...numericFields(family), ...LORA_FIELDS].map(({ key, initial }) => [key, String(initial)]),
  ));
  const [useLora, setUseLora] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [report, setReport] = useState<TimesFMTrainReport | KronosTrainReport | null>(null);
  const modelName = family === "timesfm" ? "TimesFM" : "Kronos";
  const backboneFields = numericFields(family);
  const fields = [...backboneFields, ...LORA_FIELDS];

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (running) return;
    const form = new FormData(event.currentTarget);
    const read = (key: string) => String(form.get(key) ?? "").trim();
    const numerics: Record<string, number> = {};
    for (const field of useLora ? fields : backboneFields) {
      const raw = values[field.key];
      const value = Number(raw);
      if (!raw || !Number.isFinite(value) || (field.exclusiveMin ? value <= field.min : value < field.min) ||
          (field.max !== undefined && (field.exclusiveMax ? value >= field.max : value > field.max)) ||
          (field.step === 1 && !Number.isInteger(value))) {
        setError(`请检查${field.label}的取值范围。`);
        return;
      }
      numerics[field.key] = value;
    }

    const modules = [...new Set(read("lora_target_modules").split(/[,，\n]/).map((entry) => entry.trim()).filter(Boolean))];
    const payload = {
      ...numerics,
      train_mode: "backbone_finetune" as const,
      dataset_dir: read("dataset_dir") || undefined,
      experiment_name: read("experiment_name") || undefined,
      output_model_dir: read("output_model_dir") || undefined,
      use_lora: useLora,
      lora_target_modules: useLora && modules.length > 0 ? modules : undefined,
    };
    const target = HORIZONS.find((horizon) => horizon === read("finetune_horizon"));
    setRunning(true);
    setError(null);
    try {
      setReport(await (family === "timesfm"
        ? api.trainTimesfm(payload)
        : api.trainKronos({ ...payload, finetune_horizon: target })));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "微调失败。");
    } finally {
      setRunning(false);
    }
  }

  return (
    <section className="surface p-5" hidden={!visible} aria-label={`${modelName} 主干微调`}>
      <form onSubmit={(event) => void submit(event)} className="space-y-4 text-xs">
        <div>
          <h3 className="section-heading">{modelName} 主干微调</h3>
          <p className="mt-1 text-slate-400">使用该模型流水线已准备的数据集。数据集目录留空时，使用最近准备的版本。</p>
        </div>
        <fieldset disabled={running} className="grid gap-2.5 sm:grid-cols-2">
          <legend className="mb-2">数据集与产物</legend>
          <label className="research-field">
            数据集目录
            <input className="field" name="dataset_dir" placeholder="留空使用该模型最近的数据集" />
          </label>
          <label className="research-field">
            实验名称
            <input className="field" name="experiment_name" maxLength={120} placeholder="留空使用实验默认名称" />
          </label>
          <label className="research-field">
            模型导出目录
            <input className="field" name="output_model_dir" placeholder="可选，留空保留暂存产物" />
          </label>
          {family === "kronos" && <label className="research-field">
            微调目标持有期
            <select className="field" name="finetune_horizon">
              <option value="">沿用数据集周期</option>
              {HORIZONS.map((horizon) => <option key={horizon}>{horizon}</option>)}
            </select>
          </label>}
        </fieldset>
        <fieldset disabled={running} className="grid gap-2.5 sm:grid-cols-2">
          <legend className="mb-2">训练与 LoRA 参数</legend>
          <label className="flex items-center gap-2 text-slate-200 sm:col-span-2">
            <input type="checkbox" checked={useLora} onChange={(event) => setUseLora(event.target.checked)} />
            启用 LoRA
          </label>
          {fields.map(({ key, label, min, max, step }) => (
            <label className="research-field" key={key}>
              {label}
              <input className="field" type="number" required disabled={!useLora && key.startsWith("lora_")} min={min} max={max} step={step ?? "any"}
                value={values[key]} onChange={(event) => setValues({ ...values, [key]: event.target.value })}
              />
            </label>
          ))}
          <label className="research-field sm:col-span-2">
            LoRA 目标层
            <input className="field" name="lora_target_modules" disabled={!useLora} placeholder="用逗号分隔，留空使用模型默认层" />
          </label>
        </fieldset>
        <button type="submit" className="primary-button" disabled={running}>
          {running ? "正在微调…" : "运行主干微调"}
        </button>
        {error && <p role="alert" className="text-rose-300">{error}</p>}
      </form>
      {report && (
        <div role="status" className="mt-4 space-y-1 rounded border border-white/15 p-3 text-xs text-slate-200">
          <p>实验 {report.experiment.run_id}</p>
          <p>微调样本 {report.experiment.finetune_summary.sample_count} 条</p>
          {report.experiment.finetune_summary.use_lora && (
            <p>LoRA 注入层数 {report.experiment.finetune_summary.lora_adapted_layers ?? 0}</p>
          )}
        </div>
      )}
    </section>
  );
}
