import { AlertTriangle, BrainCircuit, Cpu, Layers, Play, RefreshCw, RotateCcw, Square } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../../api/client";
import type {
  KronosExperimentRecord,
  KronosPrepareReport,
  KronosStatusResponse,
  KronosTrainReport,
  LightGBMSamplesReport,
  LightGBMTrainReport,
  ModelStatusResponse,
  QlibExperimentRecord,
  QlibExportReport,
  QlibStatusResponse,
  QlibTrainReport,
  TimesFMExperimentRecord,
  TimesFMPrepareReport,
  TimesFMStatusResponse,
  TimesFMTrainReport,
} from "../../api/types";
import { ExperimentsDrawer } from "./ExperimentsDrawer";
import { executeWorkflowNode, type WorkflowNodeOverrides } from "./executors";
import { NodeInspectorPanel } from "./NodeInspectorPanel";
import { WorkflowCanvas } from "./WorkflowCanvas";
import {
  KRONOS_EDGE_DEFS,
  KRONOS_NODE_DEFS,
  LIGHTGBM_EDGE_DEFS,
  LIGHTGBM_NODE_DEFS,
  QLIB_EDGE_DEFS,
  QLIB_MODEL_FREQS,
  QLIB_NODE_DEFS,
  TIMESFM_EDGE_DEFS,
  TIMESFM_NODE_DEFS,
  applyQlibResearchPreset,
  createInitialKronosParams,
  createInitialLightGBMParams,
  createInitialNodeRuntime,
  createInitialQlibParams,
  createInitialTimesFMParams,
  generateVersionedModelDir,
  type KronosNodeParamsMap,
  type LightGBMNodeParamsMap,
  type QlibNodeParamsMap,
  type TimesFMNodeParamsMap,
  type WorkflowNodeRuntime,
  type WorkflowPipelineId,
} from "./types";
import { validateWorkflowNodeParams } from "./validation";

interface ModelWorkflowStudioProps {
  onNotify: (type: "ok" | "error", text: string) => void;
}

function buildInitialRuntimes(ids: string[]): Record<string, WorkflowNodeRuntime> {
  return Object.fromEntries(ids.map((id) => [id, createInitialNodeRuntime()]));
}

export function ModelWorkflowStudio({ onNotify }: ModelWorkflowStudioProps) {
  const [pipeline, setPipeline] = useState<WorkflowPipelineId>("timesfm");
  const [selectedByPipeline, setSelectedByPipeline] = useState<Record<WorkflowPipelineId, string>>({
    timesfm: "prepare",
    qlib: "export",
    lightgbm: "samples",
    kronos: "prepare",
  });

  const [timesfmStatus, setTimesfmStatus] = useState<TimesFMStatusResponse | null>(null);
  const [qlibStatus, setQlibStatus] = useState<QlibStatusResponse | null>(null);
  const [modelStatus, setModelStatus] = useState<ModelStatusResponse | null>(null);
  const [kronosStatus, setKronosStatus] = useState<KronosStatusResponse | null>(null);
  const [timesfmExperiments, setTimesfmExperiments] = useState<TimesFMExperimentRecord[]>([]);
  const [qlibExperiments, setQlibExperiments] = useState<QlibExperimentRecord[]>([]);
  const [kronosExperiments, setKronosExperiments] = useState<KronosExperimentRecord[]>([]);
  const [loadingStatus, setLoadingStatus] = useState(false);
  const [metadataErrors, setMetadataErrors] = useState<Record<WorkflowPipelineId, string | null>>({
    timesfm: null,
    qlib: null,
    lightgbm: null,
    kronos: null,
  });

  const [timesfmParams, setTimesfmParams] = useState<TimesFMNodeParamsMap>(createInitialTimesFMParams);
  const [qlibParams, setQlibParams] = useState<QlibNodeParamsMap>(createInitialQlibParams);
  const [lightgbmParams, setLightgbmParams] = useState<LightGBMNodeParamsMap>(createInitialLightGBMParams);
  const [kronosParams, setKronosParams] = useState<KronosNodeParamsMap>(createInitialKronosParams);

  const [timesfmRuntimes, setTimesfmRuntimes] = useState<Record<string, WorkflowNodeRuntime>>(() =>
    buildInitialRuntimes(TIMESFM_NODE_DEFS.map((n) => n.id))
  );
  const [qlibRuntimes, setQlibRuntimes] = useState<Record<string, WorkflowNodeRuntime>>(() =>
    buildInitialRuntimes(QLIB_NODE_DEFS.map((n) => n.id))
  );
  const [lightgbmRuntimes, setLightgbmRuntimes] = useState<Record<string, WorkflowNodeRuntime>>(() =>
    buildInitialRuntimes(LIGHTGBM_NODE_DEFS.map((n) => n.id))
  );
  const [kronosRuntimes, setKronosRuntimes] = useState<Record<string, WorkflowNodeRuntime>>(() =>
    buildInitialRuntimes(KRONOS_NODE_DEFS.map((n) => n.id))
  );

  const [runningPipeline, setRunningPipeline] = useState(false);
  const [stoppingPipeline, setStoppingPipeline] = useState(false);
  const [runningNodeId, setRunningNodeId] = useState<string | null>(null);
  const runningLockRef = useRef(false);
  const stopRequestedRef = useRef(false);
  const unmountedRef = useRef(false);
  const metadataAbortRef = useRef<AbortController | null>(null);
  const metadataSeqRef = useRef(0);
  const runtimesByPipelineRef = useRef({
    timesfm: timesfmRuntimes,
    qlib: qlibRuntimes,
    lightgbm: lightgbmRuntimes,
    kronos: kronosRuntimes,
  });
  runtimesByPipelineRef.current = {
    timesfm: timesfmRuntimes,
    qlib: qlibRuntimes,
    lightgbm: lightgbmRuntimes,
    kronos: kronosRuntimes,
  };
  const paramsByPipelineRef = useRef({
    timesfm: timesfmParams,
    qlib: qlibParams,
    lightgbm: lightgbmParams,
    kronos: kronosParams,
  });
  paramsByPipelineRef.current = {
    timesfm: timesfmParams,
    qlib: qlibParams,
    lightgbm: lightgbmParams,
    kronos: kronosParams,
  };

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      stopRequestedRef.current = true;
    };
  }, []);

  const refreshMetadata = useCallback(async (target: WorkflowPipelineId) => {
    metadataAbortRef.current?.abort();
    const controller = new AbortController();
    metadataAbortRef.current = controller;
    const seq = ++metadataSeqRef.current;

    setLoadingStatus(true);
    setMetadataErrors((prev) => ({ ...prev, [target]: null }));
    try {
      if (target === "timesfm") {
        const [status, expRes] = await Promise.all([
          api.getTimesfmStatus(controller.signal),
          api.listTimesfmExperiments(20, controller.signal),
        ]);
        if (controller.signal.aborted || seq !== metadataSeqRef.current) return;
        setTimesfmStatus(status);
        setTimesfmExperiments(expRes.experiments);
      } else if (target === "qlib") {
        const [status, expRes] = await Promise.all([
          api.getQlibStatus(controller.signal),
          api.listQlibExperiments(20, controller.signal),
        ]);
        if (controller.signal.aborted || seq !== metadataSeqRef.current) return;
        setQlibStatus(status);
        setQlibExperiments(expRes.experiments);
      } else if (target === "kronos") {
        const [status, expRes] = await Promise.all([
          api.getKronosStatus(controller.signal),
          api.listKronosExperiments(20, controller.signal),
        ]);
        if (controller.signal.aborted || seq !== metadataSeqRef.current) return;
        setKronosStatus(status);
        setKronosExperiments(expRes.experiments);
      } else {
        const status = await api.getModelStatus(controller.signal);
        if (controller.signal.aborted || seq !== metadataSeqRef.current) return;
        setModelStatus(status);
      }
    } catch (err) {
      if (controller.signal.aborted || (err instanceof DOMException && err.name === "AbortError")) {
        return;
      }
      if (seq === metadataSeqRef.current) {
        const message = err instanceof Error ? err.message : "元数据加载失败";
        setMetadataErrors((prev) => ({ ...prev, [target]: message }));
      }
    } finally {
      if (seq === metadataSeqRef.current) {
        setLoadingStatus(false);
      }
    }
  }, []);

  useEffect(() => {
    void refreshMetadata(pipeline);
    return () => {
      metadataAbortRef.current?.abort();
    };
  }, [pipeline, refreshMetadata]);

  const nodeDefs =
    pipeline === "timesfm"
      ? TIMESFM_NODE_DEFS
      : pipeline === "qlib"
        ? QLIB_NODE_DEFS
        : pipeline === "kronos"
          ? KRONOS_NODE_DEFS
          : LIGHTGBM_NODE_DEFS;
  const edgeDefs =
    pipeline === "timesfm"
      ? TIMESFM_EDGE_DEFS
      : pipeline === "qlib"
        ? QLIB_EDGE_DEFS
        : pipeline === "kronos"
          ? KRONOS_EDGE_DEFS
          : LIGHTGBM_EDGE_DEFS;
  const runtimes =
    pipeline === "timesfm"
      ? timesfmRuntimes
      : pipeline === "qlib"
        ? qlibRuntimes
        : pipeline === "kronos"
          ? kronosRuntimes
          : lightgbmRuntimes;
  const selectedNodeId = selectedByPipeline[pipeline];
  const selectedNodeDef = useMemo(
    () => nodeDefs.find((d) => d.id === selectedNodeId) ?? nodeDefs[0],
    [nodeDefs, selectedNodeId]
  );

  // 计算上游自动传递的上下文线索（用于 UI 展示与运行时自动回填）
  const linkedHints = useMemo(() => {
    if (pipeline === "timesfm") {
      const prepareOut = timesfmRuntimes.prepare?.output as TimesFMPrepareReport | null;
      const trainOut = timesfmRuntimes.train?.output as TimesFMTrainReport | null;
      return {
        dataset_dir: prepareOut?.manifest.dataset_dir ?? timesfmStatus?.latest_dataset?.dataset_dir ?? null,
        run_id: trainOut?.experiment.run_id ?? timesfmExperiments[0]?.run_id ?? null,
      };
    }
    if (pipeline === "qlib") {
      const exportOut = qlibRuntimes.export?.output as QlibExportReport | null;
      const trainOut = qlibRuntimes.train?.output as QlibTrainReport | null;
      return {
        provider_uri: exportOut?.manifest.provider_uri ?? qlibStatus?.local_dataset?.provider_uri ?? null,
        model_dir: trainOut?.experiment.model_output_dir ?? qlibStatus?.active_model_dir ?? null,
      };
    }
    if (pipeline === "kronos") {
      const prepareOut = kronosRuntimes.prepare?.output as KronosPrepareReport | null;
      const trainOut = kronosRuntimes.train?.output as KronosTrainReport | null;
      return {
        dataset_dir: prepareOut?.manifest.dataset_dir ?? kronosStatus?.latest_dataset?.dataset_dir ?? null,
        run_id: trainOut?.experiment.run_id ?? kronosExperiments[0]?.run_id ?? null,
      };
    }
    const samplesOut = lightgbmRuntimes.samples?.output as LightGBMSamplesReport | null;
    const trainOut = lightgbmRuntimes.train?.output as LightGBMTrainReport | null;
    return {
      samples_path: samplesOut?.samples_output_path ?? null,
      model_dir: trainOut?.model_output_dir ?? null,
    };
  }, [
    pipeline,
    timesfmRuntimes,
    qlibRuntimes,
    lightgbmRuntimes,
    kronosRuntimes,
    timesfmStatus,
    qlibStatus,
    kronosStatus,
    timesfmExperiments,
    kronosExperiments,
  ]);

  const setNodeRuntime = useCallback(
    (targetPipeline: WorkflowPipelineId, nodeId: string, patch: Partial<WorkflowNodeRuntime>) => {
      const setter =
        targetPipeline === "timesfm"
          ? setTimesfmRuntimes
          : targetPipeline === "qlib"
            ? setQlibRuntimes
            : targetPipeline === "kronos"
              ? setKronosRuntimes
              : setLightgbmRuntimes;
      setter((prev) => ({
        ...prev,
        [nodeId]: { ...(prev[nodeId] ?? createInitialNodeRuntime()), ...patch },
      }));
    },
    []
  );

  const executeNode = useCallback(
    async (
      targetPipeline: WorkflowPipelineId,
      nodeId: string,
      overrides?: WorkflowNodeOverrides
    ): Promise<unknown> => {
      const started = performance.now();
      setRunningNodeId(nodeId);
      setSelectedByPipeline((prev) => ({ ...prev, [targetPipeline]: nodeId }));
      setNodeRuntime(targetPipeline, nodeId, { status: "running", error: null });

      try {
        const result = await executeWorkflowNode({
          pipeline: targetPipeline,
          nodeId,
          params: paramsByPipelineRef.current,
          runtimes: runtimesByPipelineRef.current,
          overrides,
        });

        const durationMs = Math.round(performance.now() - started);
        if (!unmountedRef.current) {
          setNodeRuntime(targetPipeline, nodeId, {
            status: "success",
            output: result,
            error: null,
            durationMs,
            updatedAt: new Date().toISOString(),
          });
          // 导出/训练写入新模型目录成功后自动滚动下一版本号，避免重复运行报目录已存在
          if (targetPipeline === "timesfm" && nodeId === "export") {
            setTimesfmParams((prev) => ({
              ...prev,
              export: { ...prev.export, output_model_dir: generateVersionedModelDir("timesfm") },
            }));
          } else if (targetPipeline === "qlib" && nodeId === "train") {
            setQlibParams((prev) => ({
              ...prev,
              train: { ...prev.train, output_model_dir: generateVersionedModelDir("qlib") },
            }));
          } else if (targetPipeline === "lightgbm" && nodeId === "train") {
            setLightgbmParams((prev) => ({
              ...prev,
              train: { ...prev.train, output_model_dir: generateVersionedModelDir("lightgbm") },
            }));
          }
        }
        return result;
      } catch (err) {
        const message = err instanceof Error ? err.message : "节点执行失败";
        const durationMs = Math.round(performance.now() - started);
        if (!unmountedRef.current) {
          setNodeRuntime(targetPipeline, nodeId, {
            status: "error",
            error: message,
            durationMs,
            updatedAt: new Date().toISOString(),
          });
        }
        throw err;
      } finally {
        if (!unmountedRef.current) {
          setRunningNodeId(null);
        }
      }
    },
    [setNodeRuntime]
  );

  const handleRunSingleNode = useCallback(
    async (nodeId: string) => {
      if (runningLockRef.current) return;
      const latestParams = paramsByPipelineRef.current;
      const validationError = validateWorkflowNodeParams(
        pipeline,
        nodeId,
        latestParams.timesfm,
        latestParams.qlib,
        latestParams.lightgbm,
        latestParams.kronos
      );
      if (validationError) {
        setSelectedByPipeline((prev) => ({ ...prev, [pipeline]: nodeId }));
        onNotify("error", validationError);
        return;
      }
      const def = nodeDefs.find((n) => n.id === nodeId);
      runningLockRef.current = true;
      try {
        await executeNode(pipeline, nodeId);
        if (!unmountedRef.current) {
          onNotify("ok", `节点「${def?.title ?? nodeId}」执行完成`);
          void refreshMetadata(pipeline);
        }
      } catch (err) {
        if (!unmountedRef.current) {
          onNotify("error", err instanceof Error ? err.message : "节点执行失败");
        }
      } finally {
        runningLockRef.current = false;
      }
    },
    [pipeline, nodeDefs, executeNode, onNotify, refreshMetadata]
  );

  const handleRunAllNodes = useCallback(async () => {
    if (runningLockRef.current) return;

    const activeRuntimes = runtimesByPipelineRef.current[pipeline];
    const latestParams = paramsByPipelineRef.current;
    const exportEnabled = activeRuntimes.export?.enabled ?? true;
    const researchFrequency = exportEnabled ? latestParams.qlib.export.freq : latestParams.qlib.backtest.freq;
    const instruments = exportEnabled ? latestParams.qlib.export.instruments : [latestParams.qlib.backtest.instrument];
    const intradayExperiment = pipeline === "qlib" && (
      (researchFrequency ?? "").endsWith("min") ||
      (researchFrequency === "1h" && instruments?.length === 1 && instruments[0] === "WG-XAUUSD")
    );
    const orderedIds = nodeDefs.map((n) => n.id).filter((id) => !intradayExperiment || id !== "signal");
    for (const id of orderedIds) {
      if (!(activeRuntimes[id]?.enabled ?? true)) continue;
      const validationError = validateWorkflowNodeParams(
        pipeline,
        id,
        latestParams.timesfm,
        latestParams.qlib,
        latestParams.lightgbm,
        latestParams.kronos
      );
      if (validationError) {
        const def = nodeDefs.find((n) => n.id === id);
        setSelectedByPipeline((prev) => ({ ...prev, [pipeline]: id }));
        onNotify("error", `节点「${def?.title ?? id}」参数无效：${validationError}`);
        return;
      }
    }

    if (intradayExperiment) setNodeRuntime("qlib", "signal", { status: "skipped", error: null, output: null });

    runningLockRef.current = true;
    stopRequestedRef.current = false;
    setStoppingPipeline(false);
    setRunningPipeline(true);

    const context: WorkflowNodeOverrides = {};

    try {
      for (const id of orderedIds) {
        if (stopRequestedRef.current || unmountedRef.current) {
          if (!unmountedRef.current) {
            onNotify("ok", "已按请求停止后续节点执行");
          }
          break;
        }
        const latestRuntimes = runtimesByPipelineRef.current[pipeline];
        if (!(latestRuntimes[id]?.enabled ?? true)) {
          setNodeRuntime(pipeline, id, { status: "skipped", error: null });
          continue;
        }
        const out = await executeNode(pipeline, id, context);
        if (pipeline === "timesfm") {
          if (id === "prepare" && out) {
            context.dataset_dir = (out as TimesFMPrepareReport).manifest.dataset_dir;
          } else if (id === "train" && out) {
            context.run_id = (out as TimesFMTrainReport).experiment.run_id;
          }
        } else if (pipeline === "qlib") {
          if (id === "export" && out) {
            context.qlib_export = out as QlibExportReport;
            context.provider_uri = context.qlib_export.manifest.provider_uri;
          } else if (id === "train" && out) {
            const dir = (out as QlibTrainReport).experiment.model_output_dir;
            if (dir) context.model_dir = dir;
          }
        } else if (pipeline === "kronos") {
          if (id === "prepare" && out) {
            context.dataset_dir = (out as KronosPrepareReport).manifest.dataset_dir;
          } else if (id === "train" && out) {
            const exp = (out as KronosTrainReport).experiment;
            context.run_id = exp.run_id;
            context.dataset_dir = exp.dataset_dir;
          }
        } else {
          if (id === "samples" && out) {
            context.samples_path = (out as LightGBMSamplesReport).samples_output_path;
          } else if (id === "train" && out) {
            context.model_dir = (out as LightGBMTrainReport).model_output_dir;
          }
        }
      }
      if (!stopRequestedRef.current && !unmountedRef.current) {
        const label =
          pipeline === "timesfm"
            ? "TimesFM 3.0"
            : pipeline === "qlib"
              ? "Qlib"
              : pipeline === "kronos"
                ? "Kronos"
                : "LightGBM PIT";
        onNotify("ok", `${label} 工作流执行完成`);
      }
      if (!unmountedRef.current) {
        void refreshMetadata(pipeline);
      }
    } catch (err) {
      if (!unmountedRef.current) {
        onNotify("error", err instanceof Error ? err.message : "工作流执行中止");
      }
    } finally {
      runningLockRef.current = false;
      if (!unmountedRef.current) {
        setRunningPipeline(false);
        setStoppingPipeline(false);
      }
    }
  }, [nodeDefs, pipeline, setNodeRuntime, executeNode, onNotify, refreshMetadata]);

  const handleToggleEnabled = useCallback(
    (nodeId: string) => {
      if (runningPipeline || runningNodeId !== null) return;
      const setter =
        pipeline === "timesfm"
          ? setTimesfmRuntimes
          : pipeline === "qlib"
            ? setQlibRuntimes
            : pipeline === "kronos"
              ? setKronosRuntimes
              : setLightgbmRuntimes;
      setter((prev) => {
        const cur = prev[nodeId] ?? createInitialNodeRuntime();
        const nextEnabled = !cur.enabled;
        return {
          ...prev,
          [nodeId]: {
            ...cur,
            enabled: nextEnabled,
            status: nextEnabled ? (cur.status === "skipped" ? "idle" : cur.status) : "skipped",
          },
        };
      });
    },
    [pipeline, runningPipeline, runningNodeId]
  );

  const handleReset = useCallback(() => {
    if (runningPipeline || runningNodeId !== null) return;
    if (pipeline === "timesfm") {
      setTimesfmRuntimes(buildInitialRuntimes(TIMESFM_NODE_DEFS.map((n) => n.id)));
    } else if (pipeline === "qlib") {
      setQlibRuntimes(buildInitialRuntimes(QLIB_NODE_DEFS.map((n) => n.id)));
    } else if (pipeline === "kronos") {
      setKronosRuntimes(buildInitialRuntimes(KRONOS_NODE_DEFS.map((n) => n.id)));
    } else {
      setLightgbmRuntimes(buildInitialRuntimes(LIGHTGBM_NODE_DEFS.map((n) => n.id)));
    }
  }, [pipeline, runningPipeline, runningNodeId]);

  const handleLoadTimesFMExperiment = useCallback(
    (exp: TimesFMExperimentRecord) => {
      setTimesfmParams((prev) => ({
        ...prev,
        train: { ...prev.train, dataset_dir: exp.dataset_dir, horizons: undefined },
        backtest: { ...prev.backtest, run_id: exp.run_id, dataset_dir: undefined },
        export: { ...prev.export, run_id: exp.run_id },
      }));
      setSelectedByPipeline((prev) => ({ ...prev, timesfm: "backtest" }));
      onNotify("ok", `已将实验 ${exp.run_id} 载入回测与导出节点`);
    },
    [onNotify]
  );

  const handleLoadQlibExperiment = useCallback(
    (exp: QlibExperimentRecord) => {
      const nextFreq = QLIB_MODEL_FREQS.find((freq) => freq === exp.freq);
      const nextInst = exp.instruments[0];
      const nextHorizon = exp.horizons[0];
      const isCustomPreset = exp.factor_preset === "custom";
      setQlibParams((prev) => ({
        ...prev,
        factors: {
          ...prev.factors,
          provider_uri: exp.provider_uri,
          ...(nextFreq ? { freq: nextFreq } : {}),
          factor_preset: exp.factor_preset,
          ...(nextHorizon ? { horizon: nextHorizon } : {}),
        },
        backtest: {
          ...prev.backtest,
          provider_uri: exp.provider_uri,
          ...(nextInst ? { instrument: nextInst } : {}),
          ...(nextFreq ? { freq: nextFreq } : {}),
          ...(exp.model_type ? { model_type: exp.model_type } : {}),
          factor_preset: isCustomPreset
            ? prev.backtest.factor_preset === "custom" || !prev.backtest.factor_preset
              ? "au9999_timing"
              : prev.backtest.factor_preset
            : exp.factor_preset,
          ...(nextHorizon ? { horizon: nextHorizon } : {}),
        },
        signal: {
          ...prev.signal,
          provider_uri: exp.provider_uri,
          model_dir: exp.model_output_dir ?? undefined,
          ...(nextInst ? { instrument: nextInst } : {}),
          ...(nextFreq ? { freq: nextFreq } : {}),
          ...(nextHorizon ? { horizon: nextHorizon } : {}),
        },
      }));
      setSelectedByPipeline((prev) => ({ ...prev, qlib: "signal" }));
      const customNote = isCustomPreset ? "（回测节点不支持 custom 预设，已保留标准因子预设）" : "";
      onNotify(
        "ok",
        exp.model_output_dir
          ? `已将实验 ${exp.run_id} 载入下游研究与信号节点${customNote}`
          : `已将实验 ${exp.run_id} 载入下游节点（该实验尚未导出模型目录，已清除旧模型路径）${customNote}`
      );
    },
    [onNotify]
  );

  const handleLoadKronosExperiment = useCallback(
    (exp: KronosExperimentRecord) => {
      setKronosParams((prev) => ({
        ...prev,
        train: { ...prev.train, dataset_dir: exp.dataset_dir },
        backtest: { ...prev.backtest, run_id: exp.run_id, dataset_dir: exp.dataset_dir },
        export: { ...prev.export, run_id: exp.run_id },
      }));
      setSelectedByPipeline((prev) => ({ ...prev, kronos: "backtest" }));
      onNotify("ok", `已将实验 ${exp.run_id} 载入回测与导出节点`);
    },
    [onNotify]
  );

  const handleSelectNode = useCallback(
    (id: string) => {
      setSelectedByPipeline((prev) => ({ ...prev, [pipeline]: id }));
    },
    [pipeline]
  );

  const handleRunNodeCallback = useCallback(
    (id: string) => {
      void handleRunSingleNode(id);
    },
    [handleRunSingleNode]
  );

  const handleUpdateTimesFMParams = useCallback(
    <K extends keyof TimesFMNodeParamsMap>(nodeId: K, patch: Partial<TimesFMNodeParamsMap[K]>) => {
      setTimesfmParams((prev) => {
        const next = {
          ...prev,
          [nodeId]: { ...prev[nodeId], ...patch },
        };
        if (nodeId === "prepare" && "horizons" in patch) {
          next.train = { ...next.train, horizons: undefined };
        }
        return next;
      });
    },
    []
  );

  const handleUpdateQlibParams = useCallback(
    <K extends keyof QlibNodeParamsMap>(nodeId: K, patch: Partial<QlibNodeParamsMap[K]>) => {
      setQlibParams((prev) => {
        const next = {
          ...prev,
          [nodeId]: { ...prev[nodeId], ...patch },
        };
        if (nodeId === "export" && ("freq" in patch || "instruments" in patch)) {
          const instruments = next.export.instruments ?? [];
          const freq = next.export.freq ?? "day";
          return applyQlibResearchPreset(next, freq, instruments[0]);
        }
        if (nodeId === "backtest" && ("freq" in patch || "instrument" in patch)) {
          const { freq = "day", instrument } = next.backtest;
          return { ...next, backtest: applyQlibResearchPreset(next, freq, instrument).backtest };
        }
        return next;
      });
    },
    []
  );

  const handleUpdateLightGBMParams = useCallback(
    <K extends keyof LightGBMNodeParamsMap>(nodeId: K, patch: Partial<LightGBMNodeParamsMap[K]>) => {
      setLightgbmParams((prev) => {
        const next = {
          ...prev,
          [nodeId]: { ...prev[nodeId], ...patch },
        };
        if (nodeId === "samples" && "horizons" in patch) {
          const samplesPatch = patch as Partial<LightGBMNodeParamsMap["samples"]>;
          if (samplesPatch.horizons && samplesPatch.horizons.length > 0) {
            next.validate = { ...next.validate, horizons: [...samplesPatch.horizons] };
            next.train = { ...next.train, horizons: [...samplesPatch.horizons] };
          }
        }
        return next;
      });
    },
    []
  );

  const handleUpdateKronosParams = useCallback(
    <K extends keyof KronosNodeParamsMap>(nodeId: K, patch: Partial<KronosNodeParamsMap[K]>) => {
      setKronosParams((prev) => ({
        ...prev,
        [nodeId]: { ...prev[nodeId], ...patch },
      }));
    },
    []
  );

  const busy = runningPipeline || runningNodeId !== null;
  const activeMetadataError = metadataErrors[pipeline];

  return (
    <div className="space-y-4">
      {/* 顶部工作流控制台 */}
      <section className="surface flex flex-wrap items-center justify-between gap-3 p-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="segmented-control" role="tablist" aria-label="模型训练工作流切换">
            <button
              type="button"
              role="tab"
              disabled={busy}
              aria-selected={pipeline === "timesfm"}
              onClick={() => setPipeline("timesfm")}
              className="segment disabled:opacity-50"
            >
              <Cpu className="size-3.5" />
              TimesFM 3.0 多因子
            </button>
            <button
              type="button"
              role="tab"
              disabled={busy}
              aria-selected={pipeline === "qlib"}
              onClick={() => setPipeline("qlib")}
              className="segment disabled:opacity-50"
            >
              <Layers className="size-3.5" />
              Qlib 量化研究
            </button>
            <button
              type="button"
              role="tab"
              disabled={busy}
              aria-selected={pipeline === "lightgbm"}
              onClick={() => setPipeline("lightgbm")}
              className="segment disabled:opacity-50"
            >
              <BrainCircuit className="size-3.5" />
              LightGBM PIT
            </button>
            <button
              type="button"
              role="tab"
              disabled={busy}
              aria-selected={pipeline === "kronos"}
              onClick={() => setPipeline("kronos")}
              className="segment disabled:opacity-50"
            >
              <Cpu className="size-3.5" />
              Kronos 多周期 K 线
            </button>
          </div>

          {/* 引擎状态徽章 */}
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {pipeline === "timesfm" ? (
              <>
                <span className="rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-slate-300">
                  TimesFM：
                  {activeMetadataError
                    ? "状态获取失败"
                    : timesfmStatus
                      ? timesfmStatus.timesfm_enabled
                        ? "已启用"
                        : "未启用"
                      : "待检查"}
                </span>
                <span className="rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-slate-400">
                  实验 {timesfmStatus?.experiment_count ?? timesfmExperiments.length}
                </span>
              </>
            ) : pipeline === "qlib" ? (
              <>
                <span
                  className={`rounded-md border px-2 py-1 ${
                    activeMetadataError
                      ? "border-rose-400/30 bg-rose-500/10 text-rose-200"
                      : qlibStatus?.pyqlib_installed
                        ? "border-emerald-400/30 bg-emerald-500/10 text-emerald-200"
                        : "border-amber-400/30 bg-amber-500/10 text-amber-200"
                  }`}
                >
                  pyqlib：
                  {activeMetadataError
                    ? "状态获取失败"
                    : qlibStatus
                      ? qlibStatus.pyqlib_installed
                        ? `v${qlibStatus.pyqlib_version ?? "ready"}`
                        : "未安装"
                      : "检测中"}
                </span>
                <span className="rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-slate-400">
                  实验 {qlibStatus?.experiment_count ?? qlibExperiments.length}
                </span>
              </>
            ) : pipeline === "kronos" ? (
              <>
                <span
                  className={`rounded-md border px-2 py-1 ${
                    activeMetadataError
                      ? "border-rose-400/30 bg-rose-500/10 text-rose-200"
                      : kronosStatus?.assets_ready
                        ? "border-emerald-400/30 bg-emerald-500/10 text-emerald-200"
                        : "border-amber-400/30 bg-amber-500/10 text-amber-200"
                  }`}
                >
                  Kronos：
                  {activeMetadataError
                    ? "状态获取失败"
                    : kronosStatus
                      ? kronosStatus.assets_ready
                        ? "权重已就绪"
                        : "请先通过 CLI 准备权重"
                      : "正在检查权重"}
                </span>
                <span className="rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-slate-400">
                  实验 {kronosStatus?.experiment_count ?? kronosExperiments.length}
                </span>
              </>
            ) : (
              <>
                <span
                  className={`rounded-md border px-2 py-1 ${
                    activeMetadataError
                      ? "border-rose-400/30 bg-rose-500/10 text-rose-200"
                      : modelStatus?.predictor.is_calibrated
                        ? "border-emerald-400/30 bg-emerald-500/10 text-emerald-200"
                        : "border-white/10 bg-white/[0.04] text-slate-300"
                  }`}
                >
                  当前预测器：
                  {activeMetadataError
                    ? "状态获取失败"
                    : modelStatus
                      ? (modelStatus.predictor.model_version ?? "未知")
                      : "检测中"}
                </span>
                {!activeMetadataError && modelStatus && (
                  <span className="rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-slate-400">
                    {modelStatus.predictor.is_calibrated ? "已校准" : "启发式 / 未校准"}
                  </span>
                )}
              </>
            )}
          </div>
        </div>

        {/* 右侧运行控制条 */}
        <div className="flex flex-wrap items-center gap-2">
          {runningPipeline ? (
            <button
              type="button"
              disabled={stoppingPipeline}
              onClick={() => {
                stopRequestedRef.current = true;
                setStoppingPipeline(true);
              }}
              className="secondary-button !min-h-9 border-rose-400/40 bg-rose-500/15 px-3 text-xs text-rose-200 disabled:opacity-60"
            >
              <Square className="size-3.5 fill-current" />
              {stoppingPipeline ? "等待当前节点结束..." : "停止后续节点"}
            </button>
          ) : (
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleRunAllNodes()}
              className="primary-button !min-h-9 px-3.5 text-xs"
            >
              <Play className="size-3.5 fill-current" />
              执行全部流程
            </button>
          )}
          <button
            type="button"
            disabled={busy}
            onClick={handleReset}
            title="清空当前画布运行结果"
            className="secondary-button !min-h-9 px-2.5 text-xs"
          >
            <RotateCcw className="size-3.5" />
            重置
          </button>
          <button
            type="button"
            disabled={loadingStatus}
            onClick={() => void refreshMetadata(pipeline)}
            title="刷新运行时状态与实验记录"
            aria-label="刷新运行时状态与实验记录"
            className="secondary-button !min-h-9 px-2.5 text-xs"
          >
            <RefreshCw className={`size-3.5 ${loadingStatus ? "animate-spin" : ""}`} />
          </button>
        </div>
      </section>

      {activeMetadataError && (
        <div
          role="alert"
          className="flex items-center gap-2 rounded-xl border border-rose-400/30 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-100"
        >
          <AlertTriangle className="size-4 shrink-0 text-rose-300" />
          <span>运行时状态刷新失败：{activeMetadataError}</span>
        </div>
      )}

      {pipeline === "qlib" && qlibStatus && !qlibStatus.pyqlib_installed && (
        <div className="flex items-center gap-2 rounded-xl border border-amber-400/30 bg-amber-400/10 px-3.5 py-2.5 text-xs text-amber-100">
          <AlertTriangle className="size-4 shrink-0 text-amber-300" />
          <span>
            当前后端环境未检测到 pyqlib：「数据导出」节点仍可直接运行，因子评估 / 训练 / 回测 / 信号节点需要安装 pyqlib 后执行。
          </span>
        </div>
      )}

      {/* 主工作区：左侧 n8n 节点画布 + 右侧参数与输出检查器 */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="lg:col-span-7 xl:col-span-8">
          <WorkflowCanvas
            key={pipeline}
            pipeline={pipeline}
            nodeDefs={nodeDefs}
            edgeDefs={edgeDefs}
            runtimes={runtimes}
            selectedNodeId={selectedNodeDef.id}
            busy={busy}
            onSelectNode={handleSelectNode}
            onRunNode={handleRunNodeCallback}
            onToggleEnabled={handleToggleEnabled}
          />
        </div>

        <div className="lg:col-span-5 xl:col-span-4">
          <NodeInspectorPanel
            pipeline={pipeline}
            nodeDef={selectedNodeDef}
            runtime={runtimes[selectedNodeDef.id] ?? createInitialNodeRuntime()}
            busy={busy}
            timesfmParams={timesfmParams}
            qlibParams={qlibParams}
            lightgbmParams={lightgbmParams}
            kronosParams={kronosParams}
            linkedHints={linkedHints}
            onUpdateTimesFMParams={handleUpdateTimesFMParams}
            onUpdateQlibParams={handleUpdateQlibParams}
            onUpdateLightGBMParams={handleUpdateLightGBMParams}
            onUpdateKronosParams={handleUpdateKronosParams}
            onRunNode={handleRunNodeCallback}
          />
        </div>
      </div>

      {/* 底部可折叠历史实验记录（TimesFM / Qlib / Kronos） */}
      {pipeline !== "lightgbm" && (
        <ExperimentsDrawer
          pipeline={pipeline}
          timesfmExperiments={timesfmExperiments}
          qlibExperiments={qlibExperiments}
          kronosExperiments={kronosExperiments}
          onLoadTimesFMExperiment={handleLoadTimesFMExperiment}
          onLoadQlibExperiment={handleLoadQlibExperiment}
          onLoadKronosExperiment={handleLoadKronosExperiment}
        />
      )}
    </div>
  );
}
