import { api } from "../../api/client";
import type {
  KronosBacktestRequest,
  KronosExportRequest,
  KronosPrepareReport,
  KronosTrainReport,
  KronosTrainRequest,
  LightGBMSamplesReport,
  LightGBMTrainReport,
  QlibExportReport,
  QlibModelFrequency,
  QlibTrainReport,
  TimesFMPrepareReport,
  TimesFMTrainReport,
} from "../../api/types";
import {
  QLIB_MODEL_FREQS,
  type KronosNodeParamsMap,
  type LightGBMNodeParamsMap,
  type QlibNodeParamsMap,
  type TimesFMNodeParamsMap,
  type WorkflowNodeRuntime,
  type WorkflowPipelineId,
} from "./types";

export interface WorkflowNodeOverrides {
  dataset_dir?: string;
  run_id?: string;
  provider_uri?: string;
  qlib_export?: QlibExportReport;
  model_dir?: string;
  samples_path?: string;
}

export interface WorkflowParamsByPipeline {
  timesfm: TimesFMNodeParamsMap;
  qlib: QlibNodeParamsMap;
  lightgbm: LightGBMNodeParamsMap;
  kronos: KronosNodeParamsMap;
}

export interface WorkflowRuntimesByPipeline {
  timesfm: Record<string, WorkflowNodeRuntime>;
  qlib: Record<string, WorkflowNodeRuntime>;
  lightgbm: Record<string, WorkflowNodeRuntime>;
  kronos: Record<string, WorkflowNodeRuntime>;
}

async function executeTimesFMNode(
  nodeId: string,
  tfmParams: TimesFMNodeParamsMap,
  tfmRuntimes: Record<string, WorkflowNodeRuntime>,
  overrides?: WorkflowNodeOverrides
): Promise<unknown> {
  if (nodeId === "prepare") {
    return api.prepareTimesfm(tfmParams.prepare);
  }
  if (nodeId === "train") {
    const prepareOut = tfmRuntimes.prepare?.output as TimesFMPrepareReport | null;
    const datasetDir =
      overrides?.dataset_dir ?? tfmParams.train.dataset_dir ?? prepareOut?.manifest.dataset_dir;
    return api.trainTimesfm({
      ...tfmParams.train,
      dataset_dir: datasetDir,
    });
  }
  if (nodeId === "backtest") {
    const trainOut = tfmRuntimes.train?.output as TimesFMTrainReport | null;
    const runId = overrides?.run_id ?? tfmParams.backtest.run_id ?? trainOut?.experiment.run_id;
    return api.backtestTimesfm({
      ...tfmParams.backtest,
      run_id: runId,
    });
  }
  if (nodeId === "export") {
    const trainOut = tfmRuntimes.train?.output as TimesFMTrainReport | null;
    const runId = overrides?.run_id ?? tfmParams.export.run_id ?? trainOut?.experiment.run_id;
    return api.exportTimesfm({
      ...tfmParams.export,
      run_id: runId,
    });
  }
  return undefined;
}

/**
 * 当数据目录继承自上游导出节点时，按导出清单校正单标的节点的标的与周期，
 * 避免默认参数（如 SGE-Au99.99 / day）与实际导出数据（如 WG-XAUUSD / 1h）不一致导致取数为空。
 */
function alignWithExportManifest<T extends { instrument?: string; freq?: QlibModelFrequency }>(
  params: T,
  providerUri: string | undefined,
  exportOut: QlibExportReport | null | undefined
): T {
  const manifest = exportOut?.manifest;
  if (!manifest || !providerUri || providerUri !== manifest.provider_uri) return params;
  const next = { ...params };
  if (manifest.instruments.length > 0 && (!next.instrument || !manifest.instruments.includes(next.instrument))) {
    next.instrument = manifest.instruments[0];
  }
  if (QLIB_MODEL_FREQS.includes(manifest.freq as QlibModelFrequency)) {
    next.freq = manifest.freq as QlibModelFrequency;
  }
  return next;
}

async function executeQlibNode(
  nodeId: string,
  qParams: QlibNodeParamsMap,
  qRuntimes: Record<string, WorkflowNodeRuntime>,
  overrides?: WorkflowNodeOverrides
): Promise<unknown> {
  if (nodeId === "export") {
    return api.exportQlib(qParams.export);
  }
  const exportOut = overrides?.qlib_export ?? (qRuntimes.export?.output as QlibExportReport | null);
  if (nodeId === "factors") {
    const providerUri =
      overrides?.provider_uri ?? qParams.factors.provider_uri ?? exportOut?.manifest.provider_uri;
    return api.evaluateQlibFactors({
      ...qParams.factors,
      provider_uri: providerUri,
    });
  }
  if (nodeId === "train") {
    const providerUri =
      overrides?.provider_uri ?? qParams.train.provider_uri ?? exportOut?.manifest.provider_uri;
    return api.trainQlib({
      ...qParams.train,
      provider_uri: providerUri,
    });
  }
  if (nodeId === "backtest") {
    const providerUri =
      overrides?.provider_uri ?? qParams.backtest.provider_uri ?? exportOut?.manifest.provider_uri;
    return api.backtestQlib({
      ...alignWithExportManifest(qParams.backtest, providerUri, exportOut),
      provider_uri: providerUri,
    });
  }
  if (nodeId === "signal") {
    const trainOut = qRuntimes.train?.output as QlibTrainReport | null;
    const providerUri =
      overrides?.provider_uri ?? qParams.signal.provider_uri ?? exportOut?.manifest.provider_uri;
    const modelDir =
      overrides?.model_dir ?? qParams.signal.model_dir ?? trainOut?.experiment.model_output_dir ?? undefined;
    return api.generateQlibSignal({
      ...alignWithExportManifest(qParams.signal, providerUri, exportOut),
      provider_uri: providerUri,
      model_dir: modelDir,
    });
  }
  return undefined;
}

async function executeLightGBMNode(
  nodeId: string,
  lgbParams: LightGBMNodeParamsMap,
  lgbRuntimes: Record<string, WorkflowNodeRuntime>,
  overrides?: WorkflowNodeOverrides
): Promise<unknown> {
  const sampleSource = lgbParams.samples;
  const fallbackSource =
    sampleSource.source_mode === "reference"
      ? {
          reference_product_code: sampleSource.reference_product_code,
          spread_pct: sampleSource.spread_pct,
          exclude_synthetic: sampleSource.exclude_synthetic,
        }
      : {
          product_code: sampleSource.product_code,
          exclude_synthetic: sampleSource.exclude_synthetic,
        };
  const fallbackSpreadPct =
    sampleSource.source_mode === "reference" ? sampleSource.spread_pct : undefined;
  if (nodeId === "samples") {
    return api.buildLightgbmSamples({
      ...fallbackSource,
      horizons: sampleSource.horizons,
      export_samples_path: sampleSource.export_samples_path,
    });
  }
  if (nodeId === "validate") {
    const samplesOut = lgbRuntimes.samples?.output as LightGBMSamplesReport | null;
    const samplesPath =
      overrides?.samples_path ?? lgbParams.validate.samples_path ?? samplesOut?.samples_output_path;
    return api.validateLightgbm({
      ...(samplesPath ? {} : fallbackSource),
      ...lgbParams.validate,
      spread_pct:
        lgbParams.validate.spread_pct ?? (samplesPath ? undefined : fallbackSpreadPct),
      samples_path: samplesPath,
    });
  }
  if (nodeId === "train") {
    const samplesOut = lgbRuntimes.samples?.output as LightGBMSamplesReport | null;
    const samplesPath =
      overrides?.samples_path ?? lgbParams.train.samples_path ?? samplesOut?.samples_output_path;
    return api.trainLightgbm({
      ...(samplesPath ? {} : fallbackSource),
      ...lgbParams.train,
      spread_pct: lgbParams.train.spread_pct ?? (samplesPath ? undefined : fallbackSpreadPct),
      samples_path: samplesPath,
    });
  }
  if (nodeId === "backtest") {
    const trainOut = lgbRuntimes.train?.output as LightGBMTrainReport | null;
    const modelDir = overrides?.model_dir ?? lgbParams.backtest.model_dir ?? trainOut?.model_output_dir;
    return api.runBacktest({
      ...lgbParams.backtest,
      model_dir: modelDir,
    });
  }
  return undefined;
}

async function executeKronosNode(
  nodeId: string,
  kParams: KronosNodeParamsMap,
  kRuntimes: Record<string, WorkflowNodeRuntime>,
  overrides?: WorkflowNodeOverrides
): Promise<unknown> {
  if (nodeId === "prepare") {
    return api.prepareKronos({ ...kParams.prepare });
  }
  if (nodeId === "train") {
    const prepareOut = kRuntimes.prepare?.output as KronosPrepareReport | null;
    const datasetDir =
      overrides?.dataset_dir ?? kParams.train.dataset_dir ?? prepareOut?.manifest.dataset_dir;
    if (!datasetDir) {
      throw new Error("请先准备数据集或载入历史实验");
    }
    const experimentName = kParams.train.experiment_name?.trim();
    const payload: KronosTrainRequest = {
      ...kParams.train,
      dataset_dir: datasetDir,
    };
    if (experimentName) {
      payload.experiment_name = experimentName;
    } else {
      delete payload.experiment_name;
    }
    return api.trainKronos(payload);
  }
  if (nodeId === "backtest") {
    const trainOut = kRuntimes.train?.output as KronosTrainReport | null;
    const runId = overrides?.run_id ?? kParams.backtest.run_id ?? trainOut?.experiment.run_id;
    const datasetDir =
      overrides?.dataset_dir ?? kParams.backtest.dataset_dir ?? trainOut?.experiment.dataset_dir;
    if (!runId) {
      throw new Error("请先训练模型或载入历史实验");
    }
    const payload: KronosBacktestRequest = {
      ...kParams.backtest,
      run_id: runId,
      ...(datasetDir ? { dataset_dir: datasetDir } : {}),
    };
    return api.backtestKronos(payload);
  }
  if (nodeId === "export") {
    const trainOut = kRuntimes.train?.output as KronosTrainReport | null;
    const runId = overrides?.run_id ?? kParams.export.run_id ?? trainOut?.experiment.run_id;
    if (!runId) {
      throw new Error("请先训练模型或载入历史实验");
    }
    const outputModelDir = kParams.export.output_model_dir?.trim();
    const payload: KronosExportRequest = {
      ...kParams.export,
      run_id: runId,
    };
    if (outputModelDir) {
      payload.output_model_dir = outputModelDir;
    } else {
      delete payload.output_model_dir;
    }
    return api.exportKronos(payload);
  }
  return undefined;
}

export async function executeWorkflowNode(args: {
  pipeline: WorkflowPipelineId;
  nodeId: string;
  params: WorkflowParamsByPipeline;
  runtimes: WorkflowRuntimesByPipeline;
  overrides?: WorkflowNodeOverrides;
}): Promise<unknown> {
  const { pipeline, nodeId, params, runtimes, overrides } = args;
  if (pipeline === "timesfm") {
    return executeTimesFMNode(nodeId, params.timesfm, runtimes.timesfm, overrides);
  }
  if (pipeline === "qlib") {
    return executeQlibNode(nodeId, params.qlib, runtimes.qlib, overrides);
  }
  if (pipeline === "kronos") {
    return executeKronosNode(nodeId, params.kronos, runtimes.kronos, overrides);
  }
  return executeLightGBMNode(nodeId, params.lightgbm, runtimes.lightgbm, overrides);
}
