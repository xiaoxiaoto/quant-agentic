import type {
  AccountSnapshot,
  AlertPayload,
  BacktestSummary,
  ExperimentRunEntry,
  FifoSummaryResponse,
  FullPipelineDefaultsResponse,
  FullPipelineExperimentReport,
  FullPipelineExperimentRequest,
  GoldUnifiedStatusResponse,
  GoldUnifiedTrainingJob,
  GoldUnifiedTrainRequest,
  JDAuthActionResponse,
  JDAuthLoginResponse,
  JDAuthStatusResponse,
  JDHoldingsSnapshot,
  JDSimAutoTradeStatus,
  JDSimDailyTradesResponse,
  JDSimPaperStatusResponse,
  KLineBar,
  KLineInterval,
  KronosBacktestReport,
  KronosBacktestRequest,
  KronosExperimentListResponse,
  KronosExportReport,
  KronosExportRequest,
  KronosForecastRequest,
  KronosForecastResponse,
  KronosPrepareReport,
  KronosPrepareRequest,
  KronosStatusResponse,
  KronosTrainReport,
  KronosTrainRequest,
  LightGBMBacktestRequest,
  LightGBMSamplesReport,
  LightGBMSamplesRequest,
  LightGBMTrainReport,
  LightGBMTrainRequest,
  LightGBMValidateReport,
  LightGBMValidateRequest,
  LiveQuoteStatus,
  LiveStatusResponse,
  LiveStepResult,
  LocalPaperOrderResponse,
  MacroCalendarEvent,
  ModelFamily,
  ModelPromoteRequest,
  ModelRegistryEntry,
  ModelRollbackRequest,
  ModelStatusResponse,
  ModelSwapResult,
  NewsOverviewResponse,
  OrderEvent,
  PaperStepResult,
  QlibBacktestReport,
  QlibBacktestRequest,
  QlibExperimentListResponse,
  QlibExportReport,
  QlibExportRequest,
  QlibFactorEvaluateReport,
  QlibFactorEvaluateRequest,
  QlibSignalRequest,
  QlibSignalResponse,
  QlibStatusResponse,
  QlibTrainReport,
  QlibTrainRequest,
  ReconciliationReport,
  ReferenceProduct,
  SnapshotReconcileResponse,
  TimesFMBacktestReport,
  TimesFMBacktestRequest,
  TimesFMExperimentListResponse,
  TimesFMExportReport,
  TimesFMExportRequest,
  TimesFMPrepareReport,
  TimesFMPrepareRequest,
  TimesFMStatusResponse,
  TimesFMTrainReport,
  TimesFMTrainRequest,
  TimeSharingGranularity,
  TimeSharingPoint,
  TrainingJobEntry,
} from "./types";

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const body = (await resp.json()) as { detail?: unknown };
      if (typeof body.detail === "string") {
        detail = body.detail;
      } else if (body.detail) {
        detail = JSON.stringify(body.detail);
      }
    } catch {
      // 忽略非 JSON 错误体
    }
    throw new ApiError(resp.status, detail);
  }
  return (await resp.json()) as T;
}

export const api = {
  getLiveStatus: (signal?: AbortSignal) => request<LiveStatusResponse>("/api/v1/live/status", { signal }),
  runLiveStep: (payload?: { product_code?: string; trade_grams?: number; reference_product_code?: string }) =>
    request<LiveStepResult>("/api/v1/live/step", {
      method: "POST",
      body: JSON.stringify(payload ?? {}),
    }),
  haltLive: (reason = "WEB_DASHBOARD_EMERGENCY_HALT") =>
    request<{ kill_switch_active: boolean; message: string }>("/api/v1/live/halt", {
      method: "POST",
      body: JSON.stringify({ reason }),
    }),
  resumeLive: () =>
    request<{ kill_switch_active: boolean; message: string }>("/api/v1/live/resume", {
      method: "POST",
    }),

  listAlerts: (limit = 30, signal?: AbortSignal) => request<AlertPayload[]>(`/api/v1/alerts?limit=${limit}`, { signal }),
  confirmAlert: (alertId: string) =>
    request<AlertPayload>(`/api/v1/alerts/${encodeURIComponent(alertId)}/confirm`, { method: "POST" }),
  declineAlert: (alertId: string) =>
    request<AlertPayload>(`/api/v1/alerts/${encodeURIComponent(alertId)}/decline`, { method: "POST" }),
  executeAlert: (
    alertId: string,
    payload: { filled_grams: number; filled_price: number; fee?: number; bank_order_id?: string }
  ) =>
    request<AlertPayload>(`/api/v1/alerts/${encodeURIComponent(alertId)}/execute`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getReferenceProducts: (signal?: AbortSignal) => request<ReferenceProduct[]>("/api/v1/quotes/live/products", { signal }),
  getAllQuoteStatuses: (signal?: AbortSignal) => request<LiveQuoteStatus[]>("/api/v1/quotes/live/status/all", { signal }),
  getKLines: (
    productCode: string,
    interval: KLineInterval,
    signal: AbortSignal,
    limit = 240,
    source?: string | null
  ) => {
    const query = new URLSearchParams({ product_code: productCode, interval, limit: String(limit) });
    if (typeof source === "string") {
      query.set("source", source);
    } else if (source === undefined) {
      // 伦敦金的合并序列最高支持日线。
      if (productCode !== "WG-XAUUSD" || ["week", "month", "year"].includes(interval)) {
        query.set("source", "jd_public_kline");
      }
    }
    return request<KLineBar[]>(`/api/v1/quotes/bars/kline?${query}`, { signal });
  },
  getQuoteHistory: (productCode: string, signal: AbortSignal) =>
    request<[string, number][]>(`/api/v1/quotes/live/history?product_code=${encodeURIComponent(productCode)}`, { signal }),
  getTimeSharing: (
    productCode: string,
    granularity: TimeSharingGranularity = "m1",
    signal?: AbortSignal,
    options?: { start_time?: string; end_time?: string; limit?: number }
  ) => {
    const query = new URLSearchParams({
      product_code: productCode,
      granularity,
    });
    if (options?.start_time) query.set("start_time", options.start_time);
    if (options?.end_time) query.set("end_time", options.end_time);
    if (options?.limit !== undefined) query.set("limit", String(options.limit));
    return request<TimeSharingPoint[]>(`/api/v1/quotes/bars/timesharing?${query.toString()}`, { signal });
  },

  getModelStatus: (signal?: AbortSignal) => request<ModelStatusResponse>("/api/v1/models/status", { signal }),
  getNewsOverview: (limit = 50, signal?: AbortSignal) => request<NewsOverviewResponse>(`/api/v1/models/news/overview?limit=${limit}`, { signal }),
  registerMacroEvent: (payload: {
    event_name: string;
    scheduled_at: string;
    lock_window_hours_before?: number;
    lock_window_hours_after?: number;
  }) =>
    request<MacroCalendarEvent>("/api/v1/models/news/macro-events", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  reconcileJdHoldings: (bankCash?: number) => {
    const query = bankCash !== undefined ? `?bank_cash=${encodeURIComponent(bankCash)}` : "";
    return request<SnapshotReconcileResponse>(`/api/v1/reconciliation/jd-holdings${query}`, {
      method: "POST",
    });
  },
  getJdHoldings: (signal?: AbortSignal) => request<JDHoldingsSnapshot>("/api/v1/jd/holdings/snapshot", { signal }),
  getJdAuthStatus: (signal?: AbortSignal) => request<JDAuthStatusResponse>("/api/v1/jd/auth/status", { signal }),
  startJdLogin: () => request<JDAuthLoginResponse>("/api/v1/jd/auth/login", { method: "POST" }),
  completeJdLogin: () => request<JDAuthActionResponse>("/api/v1/jd/auth/complete", { method: "POST" }),
  renewJdAuth: () => request<JDAuthActionResponse>("/api/v1/jd/auth/renew", { method: "POST" }),
  verifyJdAuth: () => request<JDAuthActionResponse>("/api/v1/jd/auth/verify", { method: "POST" }),
  logoutJdAuth: () => request<JDAuthActionResponse>("/api/v1/jd/auth/logout", { method: "POST" }),
  listReconciliationReports: (limit = 20, signal?: AbortSignal) =>
    request<ReconciliationReport[]>(`/api/v1/reconciliation/reports?limit=${limit}`, { signal }),
  listOrders: (signal?: AbortSignal, limit?: number) =>
    request<OrderEvent[]>(`/api/v1/ledger/orders${limit !== undefined ? `?limit=${limit}` : ""}`, { signal }),
  getLedgerFifoSummary: (
    params?: { only_open?: boolean; reference_price?: number; offset?: number; limit?: number },
    signal?: AbortSignal
  ) => {
    const q = new URLSearchParams();
    if (params?.only_open !== undefined) q.set("only_open", String(params.only_open));
    if (params?.reference_price !== undefined) q.set("reference_price", String(params.reference_price));
    if (params?.offset !== undefined) q.set("offset", String(params.offset));
    if (params?.limit !== undefined) q.set("limit", String(params.limit));
    const suffix = q.toString() ? `?${q.toString()}` : "";
    return request<FifoSummaryResponse>(`/api/v1/ledger/fifo-summary${suffix}`, { signal });
  },
  initLedgerFromJd: (initialCash?: number) =>
    request<AccountSnapshot>(
      initialCash !== undefined ? `/api/v1/ledger/init-from-jd?initial_cash=${initialCash}` : "/api/v1/ledger/init-from-jd",
      { method: "POST" }
    ),

  getJdSimAutoStatus: (signal?: AbortSignal) =>
    request<JDSimAutoTradeStatus>("/api/v1/paper/jd/auto/status", { signal }),
  getJdPaperStatus: (signal?: AbortSignal) =>
    request<JDSimPaperStatusResponse>("/api/v1/paper/status?engine=jd", { signal }),
  getJdPaperTrades: (date: string, signal?: AbortSignal) =>
    request<JDSimDailyTradesResponse>(`/api/v1/paper/jd/trades?date=${encodeURIComponent(date)}`, { signal }),
  stepPaper: (payload?: { product_code?: string; trade_grams?: number }) =>
    request<PaperStepResult>("/api/v1/paper/step", {
      method: "POST",
      body: JSON.stringify(payload ?? {}),
    }),
  submitLocalPaperOrder: (payload: {
    direction: "BUY" | "SELL";
    grams: number;
    limit_price?: number;
    product_code?: string;
  }) =>
    request<LocalPaperOrderResponse>("/api/v1/paper/orders", {
      method: "POST",
      body: JSON.stringify({ engine: "local", ...payload }),
    }),
  submitJdPaperOrder: (payload: {
    direction: "BUY" | "SELL";
    bank: string;
    grams?: number;
    amount?: number;
    ratio?: number;
    confirm: boolean;
  }) =>
    request<unknown>("/api/v1/paper/orders", {
      method: "POST",
      body: JSON.stringify({ engine: "jd", ...payload }),
    }),

  runBacktest: (payload: LightGBMBacktestRequest) =>
    request<BacktestSummary>("/api/v1/backtest/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  // LightGBM PIT 分阶段训练工作流
  buildLightgbmSamples: (payload: LightGBMSamplesRequest) =>
    request<LightGBMSamplesReport>("/api/v1/models/lightgbm/samples", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  validateLightgbm: (payload: LightGBMValidateRequest) =>
    request<LightGBMValidateReport>("/api/v1/models/lightgbm/validate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  trainLightgbm: (payload: LightGBMTrainRequest) =>
    request<LightGBMTrainReport>("/api/v1/models/lightgbm/train", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  // TimesFM 3.0 多因子训练工作流
  getTimesfmStatus: (signal?: AbortSignal) => request<TimesFMStatusResponse>("/api/v1/timesfm/status", { signal }),
  prepareTimesfm: (payload: TimesFMPrepareRequest) =>
    request<TimesFMPrepareReport>("/api/v1/timesfm/prepare", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  trainTimesfm: (payload: TimesFMTrainRequest) =>
    request<TimesFMTrainReport>("/api/v1/timesfm/train", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  backtestTimesfm: (payload: TimesFMBacktestRequest) =>
    request<TimesFMBacktestReport>("/api/v1/timesfm/backtest", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  exportTimesfm: (payload: TimesFMExportRequest) =>
    request<TimesFMExportReport>("/api/v1/timesfm/export", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listTimesfmExperiments: (limit = 20, signal?: AbortSignal) =>
    request<TimesFMExperimentListResponse>(`/api/v1/timesfm/experiments?limit=${limit}`, { signal }),

  // Qlib 量化研究与训练工作流
  getQlibStatus: (signal?: AbortSignal) => request<QlibStatusResponse>("/api/v1/qlib/status", { signal }),
  exportQlib: (payload: QlibExportRequest) =>
    request<QlibExportReport>("/api/v1/qlib/export", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  evaluateQlibFactors: (payload: QlibFactorEvaluateRequest) =>
    request<QlibFactorEvaluateReport>("/api/v1/qlib/factors/evaluate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  trainQlib: (payload: QlibTrainRequest) =>
    request<QlibTrainReport>("/api/v1/qlib/train", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  backtestQlib: (payload: QlibBacktestRequest) =>
    request<QlibBacktestReport>("/api/v1/qlib/backtest", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  generateQlibSignal: (payload: QlibSignalRequest) =>
    request<QlibSignalResponse>("/api/v1/qlib/signal", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listQlibExperiments: (limit = 20, signal?: AbortSignal) =>
    request<QlibExperimentListResponse>(`/api/v1/qlib/experiments?limit=${limit}`, { signal }),

  // Kronos 多周期 K 线研究与训练工作流
  getKronosStatus: (signal?: AbortSignal) => request<KronosStatusResponse>("/api/v1/kronos/status", { signal }),
  prepareKronos: (payload: KronosPrepareRequest) =>
    request<KronosPrepareReport>("/api/v1/kronos/prepare", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  trainKronos: (payload: KronosTrainRequest) =>
    request<KronosTrainReport>("/api/v1/kronos/train", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  backtestKronos: (payload: KronosBacktestRequest) =>
    request<KronosBacktestReport>("/api/v1/kronos/backtest", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  exportKronos: (payload: KronosExportRequest) =>
    request<KronosExportReport>("/api/v1/kronos/export", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  forecastKronosKlines: (payload: KronosForecastRequest, signal?: AbortSignal) =>
    request<KronosForecastResponse>("/api/v1/kronos/forecast", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),
  listKronosExperiments: (limit = 20, signal?: AbortSignal) =>
    request<KronosExperimentListResponse>(`/api/v1/kronos/experiments?limit=${limit}`, { signal }),

  // SQLite 统一模型注册表、热切换与消融实验
  listModelRegistry: (
    params: { family?: ModelFamily; instrument_id?: string; limit?: number } = {},
    signal?: AbortSignal,
  ) => {
    const query = new URLSearchParams();
    if (params.family) query.set("family", params.family);
    if (params.instrument_id) query.set("instrument_id", params.instrument_id);
    if (params.limit !== undefined) query.set("limit", String(params.limit));
    const qs = query.toString();
    return request<ModelRegistryEntry[]>(`/api/v1/models/registry${qs ? `?${qs}` : ""}`, { signal });
  },
  promoteModel: (payload: ModelPromoteRequest) =>
    request<ModelSwapResult>("/api/v1/models/promote", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  rollbackModel: (payload: ModelRollbackRequest) =>
    request<ModelSwapResult>("/api/v1/models/rollback", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listModelExperiments: (
    params: { instrument_id?: string; experiment_code?: string; limit?: number } = {},
    signal?: AbortSignal,
  ) => {
    const query = new URLSearchParams();
    if (params.instrument_id) query.set("instrument_id", params.instrument_id);
    if (params.experiment_code) query.set("experiment_code", params.experiment_code);
    if (params.limit !== undefined) query.set("limit", String(params.limit));
    const qs = query.toString();
    return request<ExperimentRunEntry[]>(`/api/v1/models/experiments${qs ? `?${qs}` : ""}`, { signal });
  },
  getFullPipelineDefaults: (
    params: {
      instrument_id: string;
      kline_interval: "day" | "m60" | "m15";
      kline_product?: string;
      session_mode?: "asia" | "europe" | "us" | "fused" | null;
    },
    signal?: AbortSignal,
  ) => {
    const query = new URLSearchParams({
      instrument_id: params.instrument_id,
      kline_interval: params.kline_interval,
    });
    if (params.kline_product) query.set("kline_product", params.kline_product);
    if (params.session_mode) query.set("session_mode", params.session_mode);
    return request<FullPipelineDefaultsResponse>(`/api/v1/models/fusion/pipeline/defaults?${query.toString()}`, {
      signal,
    });
  },
  runFullPipelineExperiment: (payload: FullPipelineExperimentRequest) =>
    request<FullPipelineExperimentReport>("/api/v1/models/fusion/pipeline", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  // 黄金联合预测模型（gold_unified）状态、版本核对、影子盘与单并发任务
  getGoldUnifiedStatus: (limit = 20, signal?: AbortSignal) =>
    request<GoldUnifiedStatusResponse>(`/api/v1/models/gold-unified/status?limit=${limit}`, { signal }),
  submitGoldUnifiedJob: (payload: GoldUnifiedTrainRequest) =>
    request<GoldUnifiedTrainingJob>("/api/v1/models/gold-unified/jobs", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getGoldUnifiedJob: (jobId: string, signal?: AbortSignal) =>
    request<GoldUnifiedTrainingJob>(`/api/v1/models/gold-unified/jobs/${encodeURIComponent(jobId)}`, { signal }),

  // 统一持久化训练任务状态（覆盖 LightGBM、TimesFM、融合实验与黄金联合）
  listTrainingJobs: (limit = 50, signal?: AbortSignal) =>
    request<TrainingJobEntry[]>(`/api/v1/models/training-jobs?limit=${limit}`, { signal }),
  getTrainingJob: (jobId: string, signal?: AbortSignal) =>
    request<TrainingJobEntry>(`/api/v1/models/training-jobs/${encodeURIComponent(jobId)}`, { signal }),
};
