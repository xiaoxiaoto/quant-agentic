import { Play, RefreshCw, RotateCcw } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../../api/client";
import type { KronosExperiment, KronosNode, KronosNodeReport } from "../../api/types";
import { RawJsonViewer } from "./NodeOutputPanel";
import { WorkflowCanvas } from "./WorkflowCanvas";
import { LinkedBadge, NumericInputField } from "./WorkflowFormFields";
import { TIMESFM_EDGE_DEFS, TIMESFM_NODE_DEFS, createInitialNodeRuntime } from "./types";
import type { WorkflowNodeDefinition, WorkflowNodeRuntime } from "./types";

const ORDER: KronosNode[] = ["prepare", "train", "backtest", "export"];
const SUBTITLES = ["Au99.99 日线快照", "收益校准 / 主干微调", "D1 样本外与交易回放", "不可变包 + SHA-256"];
const NODES: WorkflowNodeDefinition[] = TIMESFM_NODE_DEFS.map((node, index) => ({
  ...node, pipeline: "kronos", subtitle: SUBTITLES[index], endpoint: `POST /kronos/${node.id}`,
}));

function initialRuntimes(): Record<string, WorkflowNodeRuntime<KronosNodeReport>> {
  return Object.fromEntries(ORDER.map((id) => [id, { ...createInitialNodeRuntime(), output: null }]));
}

interface KronosWorkflowProps {
  onNotify: (kind: "ok" | "error", message: string) => void;
  onBusy: (busy: boolean) => void;
}

export function KronosWorkflow({ onNotify, onBusy }: KronosWorkflowProps) {
  const [selected, setSelected] = useState<KronosNode>("prepare");
  const [runtimes, setRuntimes] = useState(initialRuntimes);
  const [params, setParams] = useState<Record<KronosNode, Record<string, unknown>>>({
    prepare: {}, train: { train_mode: "calibration_only", lookback: 128, holdout_days: 126 },
    backtest: { execution: "proxy" }, export: {},
  });
  const [loaded, setLoaded] = useState<KronosExperiment | null>(null);
  const [experiments, setExperiments] = useState<KronosExperiment[]>([]);
  const [ready, setReady] = useState<boolean | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [runningAll, setRunningAll] = useState(false);
  const locked = useRef(false);
  const stop = useRef(false);

  const refresh = useCallback(async (signal?: AbortSignal) => {
    try {
      const [status, history] = await Promise.all([api.getKronosStatus(signal), api.listKronosExperiments(signal)]);
      setReady(status.assets_ready);
      setExperiments(history.experiments);
      setError(null);
    } catch (err) {
      if (signal?.aborted) return;
      setError(err instanceof Error ? err.message : "获取 Kronos 实验失败");
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void refresh(controller.signal);
    return () => controller.abort();
  }, [refresh]);

  async function run(nodes: KronosNode[]) {
    if (locked.current) return;
    locked.current = true;
    stop.current = false;
    setBusy(true);
    onBusy(true);
    setRunningAll(nodes.length > 1);
    const current = { ...runtimes };
    let selectedExperiment = loaded;
    try {
      for (const id of nodes) {
        if (stop.current) break;
        if (!current[id].enabled) continue;
        setRuntimes((prev) => ({ ...prev, [id]: { ...prev[id], status: "running", error: null } }));
        const started = performance.now();
        try {
          const dataset = current.prepare.output?.manifest?.dataset_dir;
          const experiment = current.train.output?.experiment ?? selectedExperiment;
          const payload = { ...params[id] };
          if (id === "train") {
            const datasetDir = dataset ?? selectedExperiment?.dataset_dir;
            if (!datasetDir) throw new Error("请先准备数据集或载入历史实验");
            payload.dataset_dir = datasetDir;
          }
          if (id === "backtest" || id === "export") {
            if (!experiment) throw new Error("请先训练模型或载入历史实验");
            payload.run_id = experiment.run_id;
            if (id === "backtest") payload.dataset_dir = experiment.dataset_dir;
          }
          const result = await api.runKronosNode(id, payload);
          if (id === "prepare" || id === "train") {
            const downstream = ORDER.slice(ORDER.indexOf(id) + 1);
            for (const dep of downstream) current[dep] = { ...initialRuntimes()[dep], enabled: current[dep].enabled };
            if (id === "prepare") {
              selectedExperiment = null;
              setLoaded(null);
            }
          }
          current[id] = {
            ...current[id], output: result, status: "success", error: null,
            durationMs: performance.now() - started, updatedAt: new Date().toISOString(),
          };
          setRuntimes({ ...current });
        } catch (err) {
          const message = err instanceof Error ? err.message : "节点执行失败";
          setRuntimes((prev) => ({ ...prev, [id]: { ...prev[id], error: message, status: "error", output: null } }));
          throw new Error(message);
        }
      }
      if (!stop.current) onNotify("ok", "Kronos 工作流执行完成");
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "Kronos 工作流执行失败");
    } finally {
      locked.current = false;
      setBusy(false);
      setRunningAll(false);
      onBusy(false);
      void refresh();
    }
  }

  const setValue = (name: string, value: unknown) =>
    setParams((prev) => ({ ...prev, [selected]: { ...prev[selected], [name]: value } }));
  const values = params[selected];
  const report = runtimes[selected].output;
  const activeExperiment = runtimes.train.output?.experiment ?? loaded;
  const activeDataset = runtimes.prepare.output?.manifest?.dataset_dir ?? loaded?.dataset_dir;
  const node = NODES[ORDER.indexOf(selected)];
  const text = (name: string, label: string, type = "text") => (
    <label className="block text-slate-400">
      {label}
      <input type={type} value={String(values[name] ?? "")} className="field mt-1 w-full px-2.5 py-1.5"
        onChange={(event) => setValue(name, event.target.value || undefined)} />
    </label>
  );

  return (
    <div className="space-y-4">
      <section className="surface flex flex-wrap items-center justify-between gap-3 p-4">
        <div className="text-xs text-slate-300">
          Au99.99 日线 · 民生积存金 · {ready === null ? "正在检查权重" : ready ? "权重已就绪" : "请先通过 CLI 准备权重"}
        </div>
        <div className="flex flex-wrap gap-2">
          {runningAll ? (
            <button type="button" onClick={() => { stop.current = true; }} className="secondary-button !min-h-9 px-3 text-xs">
              停止后续节点
            </button>
          ) : (
            <button type="button" disabled={busy} onClick={() => void run(ORDER)} className="primary-button !min-h-9 px-3 text-xs">
              <Play className="size-3.5" />执行全部流程
            </button>
          )}
          <button type="button" disabled={busy} onClick={() => { setRuntimes(initialRuntimes()); setLoaded(null); }}
            className="secondary-button !min-h-9 px-3 text-xs"><RotateCcw className="size-3.5" />重置</button>
          <button type="button" onClick={() => void refresh()} aria-label="刷新 Kronos 状态与实验记录"
            className="secondary-button !min-h-9 px-3"><RefreshCw className="size-3.5" /></button>
        </div>
      </section>
      {error && <p role="alert" className="text-sm text-rose-300">{error}</p>}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="lg:col-span-7 xl:col-span-8">
          <WorkflowCanvas pipeline="kronos" nodeDefs={NODES} edgeDefs={TIMESFM_EDGE_DEFS} runtimes={runtimes}
            selectedNodeId={selected} busy={busy} onSelectNode={(id) => setSelected(id as KronosNode)}
            onRunNode={(id) => void run([id as KronosNode])}
            onToggleEnabled={(id) => setRuntimes((prev) => ({
              ...prev, [id]: { ...prev[id], enabled: !prev[id].enabled },
            }))} />
        </div>
        <section className="surface space-y-3 p-4 lg:col-span-5 xl:col-span-4">
          <h3 className="text-sm font-semibold">{node.title}</h3>
          <fieldset disabled={busy} className="space-y-2 text-xs">
            {(selected === "prepare" || selected === "backtest") && (
              <div className="grid grid-cols-2 gap-2">
                {text("start_date", "开始交易日", "date")}
                {text("end_date", "结束交易日", "date")}
              </div>
            )}
            {selected === "train" && <>
              {text("experiment_name", "实验名称")}
              <label className="block text-slate-400">训练模式
                <select className="field mt-1 w-full px-2.5 py-1.5" value={String(values.train_mode)}
                  onChange={(event) => setValue("train_mode", event.target.value)}>
                  <option value="calibration_only">冻结主干，训练收益校准</option>
                  <option value="backbone_finetune">微调主干并训练收益校准</option>
                </select>
              </label>
              <div className="grid grid-cols-2 gap-2">
                <NumericInputField label="回看天数" min={16} max={510} value={values.lookback as number}
                  onChange={(value) => setValue("lookback", value)} />
                <NumericInputField label="最终留出交易日" min={10} value={values.holdout_days as number}
                  onChange={(value) => setValue("holdout_days", value)} />
              </div>
              <LinkedBadge label="继承数据集" value={activeDataset} />
            </>}
            {selected === "backtest" && (
              <label className="block text-slate-400">执行行情
                <select className="field mt-1 w-full px-2.5 py-1.5" value={String(values.execution)}
                  onChange={(event) => setValue("execution", event.target.value)}>
                  <option value="proxy">V0 代理研究</option>
                  <option value="bank">V1 银行双边报价</option>
                </select>
              </label>
            )}
            {selected === "export" && text("output_model_dir", "模型目录（留空自动生成）")}
            {(selected === "backtest" || selected === "export") && <LinkedBadge label="继承实验" value={activeExperiment?.run_id} />}
          </fieldset>
          <button type="button" disabled={busy || !runtimes[selected].enabled} onClick={() => void run([selected])}
            className="secondary-button !min-h-9 px-3 text-xs">执行节点</button>
          {runtimes[selected].error && <p role="alert" className="text-xs text-rose-300">{runtimes[selected].error}</p>}
          {report && (
            <div className="space-y-2 text-xs">
              {report.manifest && <p>{report.manifest.days.length} 交易日 · {report.manifest.coverage.observed ?? 0} 个当日可见</p>}
              {report.sample_count !== undefined && <p>{report.sample_count} 个样本</p>}
              {report.trading && <p>
                {report.validation_level} · 净收益 {(report.trading.net_return * 100).toFixed(2)}% ·
                窗口覆盖 {(report.trading.coverage * 100).toFixed(1)}% · {report.trading.round_trips} 笔往返
              </p>}
              {report.output_model_dir && <p className="break-all">{report.output_model_dir}</p>}
              <RawJsonViewer data={report} />
            </div>
          )}
        </section>
      </div>
      <details className="surface p-4">
        <summary className="cursor-pointer text-sm">历史实验记录（Kronos） · {experiments.length}</summary>
        <ul className="mt-3 space-y-2 text-xs">
          {experiments.length === 0 && <li className="text-slate-400">暂无已登记的实验记录</li>}
          {experiments.map((item) => (
            <li key={item.run_id} className="flex flex-wrap items-center justify-between gap-2">
              <div><span>{item.experiment_name}</span> <span className="text-slate-400">{item.run_id}</span></div>
              <button type="button" disabled={busy} className="secondary-button !min-h-8 px-2"
                onClick={() => { setLoaded(item); setRuntimes(initialRuntimes()); setSelected("backtest"); }}>载入实验</button>
            </li>
          ))}
        </ul>
      </details>
    </div>
  );
}
