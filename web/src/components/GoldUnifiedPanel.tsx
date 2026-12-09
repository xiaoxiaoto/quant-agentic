import { CheckCircle2, Layers, Play, RefreshCw, ShieldAlert, Sparkles } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "../api/client";
import type { GoldUnifiedStatusResponse, GoldUnifiedTrainRequest, HoldingPeriod } from "../api/types";
import { formatBeijingTime } from "../quotes";

interface GoldUnifiedPanelProps {
  view?: "all" | "train" | "status" | "hidden";
  onNotify: (type: "ok" | "error", text: string) => void;
}

const JOB_STATUS_STYLE: Record<string, string> = {
  queued: "border-white/15 bg-white/5 text-slate-300",
  running: "border-sky-400/35 bg-sky-400/12 text-sky-200",
  succeeded: "border-emerald-400/35 bg-emerald-400/12 text-emerald-200",
  failed: "border-rose-400/35 bg-rose-400/12 text-rose-200",
};

const GOLD_HORIZONS: HoldingPeriod[] = ["1h", "4h", "1d", "3d", "1w", "2w", "1m"];

const TRAIN_TEXT_FIELDS = [
  ["snapshot_id", "冻结 PIT 快照 ID", "gold_snap_latest"],
  ["backbone_checkpoint_sha256", "主干检查点校验值", "base_default_sha256"],
  ["feature_version", "特征版本", "gold_feat_v1"],
  ["label_version", "标签版本", "gold_label_v1"],
] as const;

const TRAIN_NUMBER_FIELDS = [
  { key: "train_ratio", label: "训练比例", value: "0.65", step: "any" },
  { key: "cal_ratio", label: "校准比例", value: "0.15", step: "any" },
  { key: "num_boost_round", label: "融合头 Boosting 轮数", value: "40", min: 5, max: 500, step: 1 },
  { key: "min_cal_samples", label: "最低校准样本数", value: "12", min: 3, step: 1 },
  { key: "seed", label: "随机种子", value: "42", step: 1 },
] as const;

export function GoldUnifiedPanel({ onNotify, view = "all" }: GoldUnifiedPanelProps) {
  const [status, setStatus] = useState<GoldUnifiedStatusResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [limit, setLimit] = useState("20");
  const [backboneFamily, setBackboneFamily] = useState<GoldUnifiedTrainRequest["backbone_family"]>("timesfm");
  const [horizons, setHorizons] = useState<HoldingPeriod[]>(["1h", "1d", "1w"]);
  const [fields, setFields] = useState<Record<string, string>>(() => Object.fromEntries([
    ...TRAIN_TEXT_FIELDS.map(([key, , value]) => [key, value]),
    ...TRAIN_NUMBER_FIELDS.map(({ key, value }) => [key, value]),
  ]));
  const showTraining = view === "all" || view === "train";
  const showStatus = view === "all" || view === "status";

  const refresh = useCallback(async (queryLimit: number, signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.getGoldUnifiedStatus(queryLimit, signal);
      if (!signal?.aborted) setStatus(data);
    } catch (err) {
      if (signal?.aborted) return;
      setError(err instanceof Error ? err.message : "读取黄金联合模型状态失败");
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void refresh(20, controller.signal);
    return () => controller.abort();
  }, [refresh]);

  const handleSubmitJob = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (submitting) return;

    const request: GoldUnifiedTrainRequest = {
      snapshot_id: fields.snapshot_id.trim(),
      backbone_family: backboneFamily,
      backbone_checkpoint_sha256: fields.backbone_checkpoint_sha256.trim(),
      feature_version: fields.feature_version.trim(),
      label_version: fields.label_version.trim(),
      horizons,
      train_ratio: Number(fields.train_ratio),
      cal_ratio: Number(fields.cal_ratio),
      num_boost_round: Number(fields.num_boost_round),
      min_cal_samples: Number(fields.min_cal_samples),
      seed: Number(fields.seed),
    };
    if (!request.snapshot_id || !request.backbone_checkpoint_sha256 || !request.feature_version || !request.label_version) {
      onNotify("error", "请填写快照 ID、主干检查点校验值、特征版本和标签版本。");
      return;
    }
    const trainRatio = Number(fields.train_ratio);
    const calRatio = Number(fields.cal_ratio);
    if (trainRatio <= 0.2 || trainRatio >= 0.9 || calRatio <= 0.05 || calRatio >= 0.4 || trainRatio + calRatio >= 0.95) {
      onNotify("error", "训练比例须大于 0.2 且小于 0.9，校准比例须大于 0.05 且小于 0.4，两者之和须小于 0.95。");
      return;
    }
    if (horizons.length === 0) {
      onNotify("error", "请选择至少一个持有期。");
      return;
    }
    setSubmitting(true);
    try {
      const job = await api.submitGoldUnifiedJob(request);
      onNotify("ok", `已提交黄金联合训练任务 ${job.job_id}`);
      const queryLimit = Number(limit);
      await refresh(Number.isInteger(queryLimit) && queryLimit >= 1 && queryLimit <= 100 ? queryLimit : 20);
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "提交训练任务失败");
    } finally {
      setSubmitting(false);
    }
  };

  const ver = status?.version_verification;

  return (
    <div className="space-y-4" hidden={view === "hidden"}>
      {/* 顶部版本指针核对与运行时状态 */}
      <section className="glass-card p-5" hidden={!showStatus}>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Sparkles className="size-4 text-amber-300" />
            <div>
              <h2 className="text-base font-semibold text-slate-100">黄金联合预测模型（Path A · gold_unified）</h2>
              <p className="text-xs text-slate-400">
                五周期（1m / 5m / 15m / 60m / 1d）共享主干 + 独立 LoRA → 跨市场条件融合头 → 按标的×期限校准
              </p>
            </div>
          </div>
          <form
            className="flex flex-wrap items-end gap-2 text-xs"
            onSubmit={(event) => {
              event.preventDefault();
              if (!loading) void refresh(Number(limit));
            }}
          >
            <label className="research-field">
              查询条数
              <input className="field max-w-24" type="number" min={1} max={100} required value={limit} onChange={(event) => setLimit(event.target.value)} />
            </label>
            <button type="submit" disabled={loading} className="secondary-button">
              <RefreshCw className={`size-3.5 ${loading ? "animate-spin" : ""}`} />
              刷新状态
            </button>
          </form>
        </div>

        {error && (
          <div className="mt-3 rounded border border-rose-400/35 bg-rose-400/10 px-3 py-2 text-xs text-rose-200">
            {error}
          </div>
        )}

        <div className="mt-4 grid gap-3 sm:grid-cols-3">
          <div className="rounded border border-white/10 bg-slate-900/50 p-3">
            <div className="text-[11px] text-slate-400">持久化目标版本（SQLite Pointer）</div>
            <div className="mt-1 truncate font-mono text-xs text-slate-100">
              {ver?.target_model_id ?? "未晋升 Champion"}
            </div>
          </div>
          <div className="rounded border border-white/10 bg-slate-900/50 p-3">
            <div className="text-[11px] text-slate-400">运行期实际生效版本</div>
            <div className="mt-1 truncate font-mono text-xs text-slate-100">
              {ver?.active_model_id ?? "未加载 gold_unified"}
            </div>
          </div>
          <div className="rounded border border-white/10 bg-slate-900/50 p-3">
            <div className="text-[11px] text-slate-400">版本一致性核对</div>
            <div className="mt-1 flex items-center gap-1.5 text-xs">
              {ver?.status === "active" || (ver?.status === undefined && ver?.matched && ver?.target_model_id !== null) ? (
                <>
                  <CheckCircle2 className="size-3.5 text-emerald-300" />
                  <span className="text-emerald-200">目标与生效版本一致</span>
                </>
              ) : ver?.status === "unconfigured" || (ver?.target_model_id === null && ver?.active_model_id === null) ? (
                <>
                  <ShieldAlert className="size-3.5 text-slate-400" />
                  <span className="text-slate-300">尚未晋升生效版本</span>
                </>
              ) : (
                <>
                  <ShieldAlert className="size-3.5 text-amber-300" />
                  <span className="text-amber-200">目标与生效版本不一致</span>
                </>
              )}
            </div>
          </div>
        </div>
      </section>

      <section className="glass-card p-5" hidden={!showTraining}>
        <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
          <Layers className="size-4 text-sky-300" />
          联合训练参数
        </h3>
        <form className="mt-4 grid gap-4 text-xs" onSubmit={(event) => void handleSubmitJob(event)}>
          <fieldset className="grid gap-3 sm:grid-cols-2">
            <legend className="mb-2 text-slate-400">快照与模型版本</legend>
            {TRAIN_TEXT_FIELDS.map(([key, label]) => (
              <label className="research-field" key={key}>
                {label}
                <input className="field" required value={fields[key]} onChange={(event) => setFields({ ...fields, [key]: event.target.value })} />
              </label>
            ))}
            <label className="research-field">
              共享底座家族
              <select className="field" value={backboneFamily} onChange={(event) => setBackboneFamily(event.target.value as GoldUnifiedTrainRequest["backbone_family"])}>
                <option value="timesfm">TimesFM（分位输出 + 协变量）</option>
                <option value="kronos">Kronos（OHLCV + 时间戳）</option>
              </select>
            </label>
          </fieldset>
          <fieldset>
            <legend className="mb-2 text-slate-400">持有期</legend>
            <div className="flex flex-wrap gap-2">
              {GOLD_HORIZONS.map((horizon) => (
                <label key={horizon} className="inline-flex items-center gap-1.5 rounded border border-white/15 px-2 py-1 text-slate-200">
                  <input type="checkbox" checked={horizons.includes(horizon)} onChange={(event) => {
                    const checked = event.target.checked;
                    setHorizons((previous) => GOLD_HORIZONS.filter((option) => option === horizon ? checked : previous.includes(option)));
                  }} />
                  {horizon}
                </label>
              ))}
            </div>
          </fieldset>
          <fieldset className="grid gap-3 sm:grid-cols-2">
            <legend className="mb-2 text-slate-400">训练与校准</legend>
            {TRAIN_NUMBER_FIELDS.map(({ key, label, ...constraints }) => (
              <label className="research-field" key={key}>
                {label}
                <input
                  className="field"
                  type="number"
                  required
                  min={"min" in constraints ? constraints.min : undefined}
                  max={"max" in constraints ? constraints.max : undefined}
                  step={constraints.step}
                  value={fields[key]}
                  onChange={(event) => setFields({ ...fields, [key]: event.target.value })}
                />
              </label>
            ))}
          </fieldset>
          <button type="submit" disabled={submitting} className="primary-button justify-self-start">
            <Play className="size-3.5" />
            {submitting ? "提交中…" : "提交联合训练任务"}
          </button>
        </form>
      </section>

      <section className="glass-card p-5" hidden={!showStatus}>
        <div>
          <div className="text-xs font-medium text-slate-300">近期研究训练任务（全局单并发上限 = 1）</div>
          {!status?.jobs?.length ? (
            <p className="mt-2 text-xs text-slate-400">暂无训练任务记录。</p>
          ) : (
            <div className="mt-2 overflow-x-auto">
              <table className="w-full min-w-[640px] text-left text-xs">
                <thead>
                  <tr className="border-b border-white/10 text-slate-400">
                    <th className="py-2 pr-3 font-medium">任务 ID</th>
                    <th className="py-2 pr-3 font-medium">类型</th>
                    <th className="py-2 pr-3 font-medium">状态</th>
                    <th className="py-2 pr-3 font-medium">进度</th>
                    <th className="py-2 pr-3 font-medium">产物目录 / 错误</th>
                    <th className="py-2 text-right font-medium">更新时间</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/8">
                  {status.jobs.map((job) => (
                    <tr key={job.job_id}>
                      <td className="py-2 pr-3 font-mono text-slate-100">{job.job_id}</td>
                      <td className="py-2 pr-3 font-mono text-slate-300">{job.job_type}</td>
                      <td className="py-2 pr-3">
                        <span
                          className={`inline-flex rounded border px-2 py-0.5 text-[11px] ${JOB_STATUS_STYLE[job.status] ?? JOB_STATUS_STYLE.queued}`}
                        >
                          {job.status}
                        </span>
                      </td>
                      <td className="py-2 pr-3 tabular-nums text-slate-300">{Math.round(job.progress * 100)}%</td>
                      <td className="py-2 pr-3 font-mono text-[11px] text-slate-400">
                        {job.error ? <span className="text-rose-300">{job.error}</span> : (job.artifact_dir ?? "—")}
                      </td>
                      <td className="py-2 text-right tabular-nums text-slate-400">
                        {formatBeijingTime(job.updated_at)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </section>

      {/* Shadow Challenger 并行旁路对照记录 */}
      <section className="glass-card p-5" hidden={!showStatus}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-100">Shadow Challenger 影子盘并行对照记录</h3>
          <span className="font-mono text-[11px] text-slate-400">
            候选模型：{String(status?.shadow_challenger_info?.version_id ?? "未挂载")}
          </span>
        </div>
        {!status?.shadow_records?.length ? (
          <p className="mt-3 text-xs text-slate-400">暂无影子盘并行推理记录。挂载候选模型后将在同输入上自动记录对比。</p>
        ) : (
          <div className="mt-3 overflow-x-auto">
            <table className="w-full min-w-[640px] text-left text-xs">
              <thead>
                <tr className="border-b border-white/10 text-slate-400">
                  <th className="py-2 pr-3 font-medium">决策时刻</th>
                  <th className="py-2 pr-3 font-medium">期限</th>
                  <th className="py-2 pr-3 font-medium">主模型预测</th>
                  <th className="py-2 pr-3 font-medium">影子候选预测</th>
                  <th className="py-2 text-right font-medium">差值</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/8">
                {status.shadow_records.map((rec, idx) => (
                  <tr key={`${rec.as_of}-${rec.horizon}-${idx}`}>
                    <td className="py-2 pr-3 tabular-nums text-slate-300">{formatBeijingTime(rec.as_of)}</td>
                    <td className="py-2 pr-3 font-mono text-slate-200">{rec.horizon}</td>
                    <td className="py-2 pr-3 tabular-nums text-slate-200">
                      {(rec.primary_expected_net_return * 100).toFixed(3)}%
                    </td>
                    <td className="py-2 pr-3 tabular-nums text-sky-200">
                      {(rec.challenger_expected_net_return * 100).toFixed(3)}%
                    </td>
                    <td className="py-2 text-right tabular-nums text-amber-200">
                      {(rec.expected_return_diff * 100).toFixed(3)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
