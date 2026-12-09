import { ArrowUpCircle, Database, FlaskConical, Play, RefreshCw, RotateCcw, ShieldCheck } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type {
  BaseFactorGroup,
  ExperimentRunEntry,
  FullPipelineDefaultsResponse,
  FullPipelineExperimentReport,
  FullPipelineExperimentRequest,
  HoldingPeriod,
  IntradayExecutionMode,
  ModelFamily,
  ModelRegistryEntry,
  ModelStage,
  ModelStatusResponse,
  SessionFactorAblation,
  SessionMode,
  TrainingJobEntry,
} from "../api/types";
import { formatBeijingTime } from "../quotes";
import { parseZonedTimestamp, ZONED_TIMESTAMP_EXAMPLE } from "./researchParameters";

const DEFAULT_PRODUCT_BY_INSTRUMENT: Record<string, string> = {
  CZBANK_GOLD: "CMBC-JCJ",
  SGE_AU9999: "SGE-Au99.99",
  XAUUSD: "WG-XAUUSD",
};

const KLINE_PRODUCT_OPTIONS: { value: string; label: string }[] = [
  { value: "CMBC-JCJ", label: "CMBC-JCJ（民生积存金）" },
  { value: "SGE-Au99.99", label: "SGE-Au99.99（上金所 Au99.99）" },
  { value: "WG-JDAU", label: "WG-JDAU（京东黄金指数）" },
  { value: "WG-XAUUSD", label: "WG-XAUUSD（国际现货黄金）" },
];

const HORIZON_OPTIONS_BY_INTERVAL: Record<"day" | "m60" | "m15", HoldingPeriod[]> = {
  day: ["1d", "3d", "1w", "2w", "1m"],
  m60: ["1h", "4h", "1d", "3d", "1w"],
  m15: ["1h", "4h", "1d", "3d", "1w"],
};

const BASE_FACTOR_GROUP_OPTIONS: { value: BaseFactorGroup; label: string }[] = [
  { value: "both_bases", label: "双底座融合（TimesFM + Kronos）" },
  { value: "timesfm_only", label: "仅 TimesFM 底座" },
  { value: "kronos_only", label: "仅 Kronos 底座" },
  { value: "tabular_only", label: "纯表格基线（关闭底座）" },
];

const SESSION_MODE_OPTIONS: { value: "" | SessionMode; label: string }[] = [
  { value: "", label: "留空（历史兼容口径）" },
  { value: "asia", label: "亚盘 (asia)" },
  { value: "europe", label: "欧盘 (europe)" },
  { value: "us", label: "美盘 (us)" },
  { value: "fused", label: "三盘融合 (fused)" },
];

const SESSION_ABLATION_OPTIONS: { value: "" | SessionFactorAblation; label: string }[] = [
  { value: "", label: "按盘型自动匹配" },
  { value: "baseline", label: "原基线（不含盘段因子）" },
  { value: "session_tags", label: "仅含盘段标记" },
  { value: "asia_factors", label: "含亚盘时段因子" },
  { value: "europe_factors", label: "含欧盘时段因子" },
  { value: "us_factors", label: "含美盘时段因子" },
  { value: "session_stats", label: "含全盘段统计因子" },
  { value: "cross_session_factors", label: "含跨盘与完整盘段因子" },
  { value: "drop_asia", label: "融合模式剔除亚盘因子" },
  { value: "drop_europe", label: "融合模式剔除欧盘因子" },
  { value: "drop_us", label: "融合模式剔除美盘因子" },
];

const EXECUTION_MODE_OPTIONS: { value: IntradayExecutionMode; label: string }[] = [
  { value: "proxy_v0", label: "proxy_v0（代理价研究回放）" },
  { value: "bank_quote_v1", label: "bank_quote_v1（银行双边报价复验）" },
];

const SESSION_BUCKET_LABELS: Record<string, string> = {
  asia: "亚盘",
  europe: "欧盘",
  us: "美盘",
  eu_us_overlap: "欧美重叠",
  off_session: "休市外",
};

const JOB_STATUS_STYLE: Record<string, string> = {
  queued: "border-white/15 bg-white/5 text-slate-300",
  running: "border-sky-400/35 bg-sky-400/12 text-sky-200",
  succeeded: "border-emerald-400/35 bg-emerald-400/12 text-emerald-200",
  failed: "border-rose-400/35 bg-rose-400/12 text-rose-200",
};

const EXPERIMENT_NUMBERS = [
  {
    view: "factors", title: "因子与样本",
    fields: [
      { key: "spread_pct", label: "模拟双边点差比例", min: 0, max: 0.05 },
      { key: "hmm_n_states", label: "HMM 状态数", min: 2, max: 5, step: 1, hmm: true },
    ],
  },
  {
    view: "model", title: "融合训练",
    fields: [
      { key: "num_boost_round", label: "融合迭代轮数", min: 10, max: 500, step: 1 },
      { key: "learning_rate", label: "融合学习率", min: 0, max: 0.5 },
      { key: "group_dropout_rate", label: "因子组置空比例", min: 0, max: 0.5 },
    ],
  },
  {
    view: "decision", title: "仲裁与交易规则",
    fields: [
      { key: "hmm_switch_prob_threshold", label: "HMM 切换概率阈值", min: 0, max: 1, hmm: true },
      { key: "hmm_entry_penalty", label: "HMM 开仓惩罚", min: 0, max: 0.1, hmm: true },
      { key: "lambda_downside", label: "下行惩罚系数", min: 0, max: 10 },
      { key: "lambda_uncertainty", label: "不确定性惩罚系数", min: 0, max: 10 },
      { key: "entry_threshold", label: "开仓阈值", min: -0.1, max: 0.2 },
      { key: "exit_threshold", label: "退出阈值", min: -0.2, max: 0.05 },
      { key: "vol_adaptive_threshold_scale", label: "波动率自适应阈值缩放", min: 0, max: 5 },
      { key: "trailing_stop_vol_mult", label: "动态追踪止损倍数", min: 0, max: 20 },
      { key: "take_profit_vol_mult", label: "动态止盈倍数", min: 0, max: 30 },
      { key: "regime_drawdown_gate_pct", label: "滚动回撤门控阈值", min: 0, max: 0.5 },
      { key: "regime_drawdown_reentry_ratio", label: "回撤回滞解除比例", min: 0, max: 1 },
      { key: "trend_ma_gate_days", label: "日均线趋势门控（交易日）", min: 0, max: 120, step: 1 },
      { key: "cooldown_seconds", label: "冷却时长（秒）", ariaLabel: "冷却时长", min: 0, max: 31536000 },
    ],
  },
  {
    view: "decision", title: "组合风控",
    fields: [
      { key: "proposed_position_pct", label: "建议仓位比例", min: 0, max: 1 },
      { key: "max_gold_exposure_pct", label: "组合敞口上限", min: 0, max: 1 },
      { key: "other_instruments_exposure_cny", label: "其他黄金敞口（元）", min: 0 },
    ],
  },
] as const;

const STAGE_PATTERNS = {
  market: /Snapshot/i,
  factors: /HMM|FactorStore|Strict Fold/i,
  model: /Fusion|Strict Fold/i,
  decision: /消融/,
};

const SESSION_MODE_DEFAULT_OVERRIDES: Record<SessionMode, Partial<FullPipelineExperimentRequest>> = {
  asia: {
    horizons: ["1w", "2w"],
    enable_hmm: true,
    hmm_n_states: 3,
    regime_drawdown_gate_pct: 0.03,
    regime_drawdown_force_exit: true,
    regime_drawdown_reentry_ratio: 0.33,
    allow_horizon_rollover: true,
    trend_ma_gate_days: 0,
    cooldown_seconds: 259200,
    proposed_position_pct: 0.8,
    max_gold_exposure_pct: 0.85,
    session_ablation: "asia_factors",
  },
  europe: {
    horizons: ["1w"],
    enable_hmm: true,
    hmm_n_states: 2,
    regime_drawdown_gate_pct: 0.03,
    regime_drawdown_force_exit: true,
    regime_drawdown_reentry_ratio: 0.33,
    allow_horizon_rollover: true,
    trend_ma_gate_days: 25,
    cooldown_seconds: 86400,
    proposed_position_pct: 0.8,
    max_gold_exposure_pct: 0.85,
    session_ablation: "session_tags",
  },
  us: {
    horizons: ["1w"],
    enable_hmm: true,
    hmm_n_states: 3,
    regime_drawdown_gate_pct: 0.03,
    regime_drawdown_force_exit: true,
    regime_drawdown_reentry_ratio: 0.33,
    allow_horizon_rollover: true,
    trend_ma_gate_days: 0,
    cooldown_seconds: 259200,
    proposed_position_pct: 0.8,
    max_gold_exposure_pct: 0.85,
    session_ablation: "us_factors",
  },
  fused: {
    horizons: ["1w"],
    enable_hmm: true,
    hmm_n_states: 3,
    regime_drawdown_gate_pct: 0.03,
    regime_drawdown_force_exit: true,
    regime_drawdown_reentry_ratio: 0.33,
    allow_horizon_rollover: true,
    trend_ma_gate_days: 0,
    cooldown_seconds: 259200,
    proposed_position_pct: 0.8,
    max_gold_exposure_pct: 0.85,
    session_ablation: "us_factors",
  },
};

function buildFallbackDefaults(
  instrumentId: string,
  klineProduct: string,
  interval: "day" | "m60" | "m15",
): FullPipelineExperimentRequest {
  return {
    evaluation_mode: "registered",
    instrument_id: instrumentId,
    kline_product: klineProduct,
    kline_interval: interval,
    kline_source: null,
    as_of: null,
    horizons: interval === "day" ? ["3d"] : ["4h", "1d"],
    spread_pct: 0.002,
    enable_hmm: true,
    hmm_n_states: 3,
    enable_base_models: true,
    base_factor_group: "both_bases",
    kronos_sample_count: 8,
    base_factor_stride: 1,
    group_dropout_rate: 0.15,
    num_boost_round: 80,
    learning_rate: 0.03,
    lambda_downside: 0.0,
    lambda_uncertainty: 0.0,
    entry_threshold: 0.0,
    exit_threshold: -0.004,
    hmm_switch_prob_threshold: 0.35,
    hmm_entry_penalty: 0.0,
    vol_adaptive_threshold_scale: 0.0,
    trailing_stop_vol_mult: 0.0,
    take_profit_vol_mult: 0.0,
    trailing_stop_vol_scale: "bar",
    regime_drawdown_gate_pct: 0.03,
    regime_drawdown_force_exit: true,
    regime_drawdown_reentry_ratio: 0.33,
    trend_ma_gate_days: 0,
    max_gold_exposure_pct: 0.6,
    proposed_position_pct: 0.5,
    other_instruments_exposure_cny: 0.0,
    cooldown_seconds: 86400,
    max_holding_days: null,
    allow_horizon_rollover: true,
    intraday_mode: false,
    session_mode: null,
    session_ablation: null,
    include_basis_factors: true,
    execution_mode: "proxy_v0",
    seed: 42,
    preset_run_id: null,
    auto_promote: false,
  };
}

interface ModelRegistryPanelProps {
  view?: "all" | "market" | "factors" | "model" | "decision" | "validation" | "registry" | "hidden";
  onNotify: (type: "ok" | "error", text: string) => void;
}

const STAGE_META: Record<ModelStage, { label: string; className: string }> = {
  champion: { label: "Champion · 生效中", className: "border-emerald-400/35 bg-emerald-400/12 text-emerald-200" },
  rollback: { label: "Rollback · 可回滚", className: "border-amber-300/35 bg-amber-300/12 text-amber-200" },
  challenger: { label: "Challenger · 挑战者", className: "border-sky-300/35 bg-sky-300/12 text-sky-200" },
  candidate: { label: "Candidate · 候选", className: "border-white/15 bg-white/5 text-slate-300" },
  archived: { label: "Archived · 已归档", className: "border-white/10 bg-white/3 text-slate-400" },
};

const FAMILY_LABELS: Record<ModelFamily, string> = {
  gold_unified: "黄金联合模型 (Path A)",
  fusion_lgb: "Fusion 融合头",
  hmm: "HMM 因果体制",
  timesfm: "TimesFM 3.0",
  kronos: "Kronos-base",
  qlib: "Qlib",
  lightgbm: "LightGBM",
};

const BACKEND_LABELS: Record<string, string> = {
  fusion: "多模型两级融合 (Fusion)",
  qlib: "Qlib 因子模型",
  lightgbm: "LightGBM 表格模型",
  timesfm: "TimesFM 多因子",
  kronos: "Kronos K线模型",
  heuristic: "启发式研究代理",
};

export function ModelRegistryPanel({ onNotify, view = "all" }: ModelRegistryPanelProps) {
  const [familyFilter, setFamilyFilter] = useState<ModelFamily | "">("");
  const [instrumentFilter, setInstrumentFilter] = useState<string>("");
  const [registryLimit, setRegistryLimit] = useState("100");
  const [experimentCode, setExperimentCode] = useState("");
  const [experimentLimit, setExperimentLimit] = useState("50");
  const [status, setStatus] = useState<ModelStatusResponse | null>(null);
  const [entries, setEntries] = useState<ModelRegistryEntry[]>([]);
  const [experiments, setExperiments] = useState<ExperimentRunEntry[]>([]);
  const [trainingJobs, setTrainingJobs] = useState<TrainingJobEntry[]>([]);
  const [loading, setLoading] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  // 全流程端到端实验表单状态（由后端 defaults 接口按标的/品种/周期三元组加载预填）
  const [expInstrument, setExpInstrument] = useState<string>("CZBANK_GOLD");
  const [expProduct, setExpProduct] = useState<string>(DEFAULT_PRODUCT_BY_INSTRUMENT.CZBANK_GOLD);
  const [expInterval, setExpInterval] = useState<"day" | "m60" | "m15">("day");
  const [expForm, setExpForm] = useState<FullPipelineExperimentRequest>(() =>
    buildFallbackDefaults("CZBANK_GOLD", DEFAULT_PRODUCT_BY_INSTRUMENT.CZBANK_GOLD, "day"),
  );
  const [defaultsInfo, setDefaultsInfo] = useState<FullPipelineDefaultsResponse | null>(null);
  const [defaultsLoading, setDefaultsLoading] = useState<boolean>(false);
  const [defaultsError, setDefaultsError] = useState<string | null>(null);
  const [pipelineReport, setPipelineReport] = useState<FullPipelineExperimentReport | null>(null);
  const defaultsSeqRef = useRef<number>(0);
  const showMarket = view === "all" || view === "market";
  const showFactors = view === "all" || view === "factors";
  const showModel = view === "all" || view === "model";
  const showReport = view === "all" || view === "validation";
  const showRegistry = view === "all" || view === "registry";
  const showExperiment = showMarket || showFactors || showModel || view === "decision" || showReport;
  const stagePattern = view in STAGE_PATTERNS ? STAGE_PATTERNS[view as keyof typeof STAGE_PATTERNS] : null;
  const stagePreview = stagePattern ? pipelineReport?.stages.filter((stage) => stagePattern.test(stage.stage)) : null;

  const loadAll = useCallback(async (signal?: AbortSignal) => {
    const modelLimit = Number(registryLimit);
    const runLimit = Number(experimentLimit);
    if (![modelLimit, runLimit].every((limit) => Number.isInteger(limit) && limit >= 1 && limit <= 200)) {
      setLoading(false);
      setLoadError("查询条数须为 1 至 200 的整数。");
      return;
    }
    setLoading(true);
    setLoadError(null);
    try {
      const [modelStatus, registryList, expList, jobsList] = await Promise.all([
        api.getModelStatus(signal),
        api.listModelRegistry(
          {
            family: familyFilter || undefined,
            instrument_id: instrumentFilter || undefined,
            limit: modelLimit,
          },
          signal,
        ),
        api.listModelExperiments(
          {
            instrument_id: instrumentFilter || undefined,
            experiment_code: experimentCode.trim() || undefined,
            limit: runLimit,
          },
          signal,
        ),
        api.listTrainingJobs(20, signal).catch(() => []),
      ]);
      if (signal?.aborted) return;
      setStatus(modelStatus);
      setEntries(registryList);
      setExperiments(expList);
      setTrainingJobs(Array.isArray(jobsList) ? jobsList : []);
    } catch (err) {
      if (signal?.aborted || (err instanceof DOMException && err.name === "AbortError")) return;
      setLoadError(err instanceof Error ? err.message : "读取 SQLite 模型注册表失败");
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, [familyFilter, instrumentFilter, registryLimit, experimentCode, experimentLimit]);

  useEffect(() => {
    const controller = new AbortController();
    void loadAll(controller.signal);
    return () => controller.abort();
  }, [loadAll]);

  useEffect(() => {
    const controller = new AbortController();
    const requestSeq = ++defaultsSeqRef.current;
    const requestedInstrument = expInstrument;
    const requestedProduct = expProduct;
    const requestedInterval = expInterval;
    setDefaultsLoading(true);
    setDefaultsError(null);
    setExpForm(buildFallbackDefaults(requestedInstrument, requestedProduct, requestedInterval));
    setDefaultsInfo(null);

    void api
      .getFullPipelineDefaults(
        {
          instrument_id: requestedInstrument,
          kline_product: requestedProduct,
          kline_interval: requestedInterval,
        },
        controller.signal,
      )
      .then((res) => {
        if (controller.signal.aborted || defaultsSeqRef.current !== requestSeq) return;
        if (
          res.instrument_id !== requestedInstrument ||
          res.kline_product !== requestedProduct ||
          res.kline_interval !== requestedInterval
        ) {
          return;
        }
        setDefaultsInfo(res);
        setExpForm({
          ...buildFallbackDefaults(requestedInstrument, requestedProduct, requestedInterval),
          ...res.defaults,
          instrument_id: requestedInstrument,
          kline_product: requestedProduct,
          kline_interval: requestedInterval,
        });
      })
      .catch((err) => {
        if (controller.signal.aborted || defaultsSeqRef.current !== requestSeq) return;
        if (err instanceof DOMException && err.name === "AbortError") return;
        setDefaultsError(err instanceof Error ? err.message : "读取研究默认参数失败，已回退内置默认值");
      })
      .finally(() => {
        if (defaultsSeqRef.current === requestSeq) {
          setDefaultsLoading(false);
        }
      });

    return () => controller.abort();
  }, [expInstrument, expProduct, expInterval]);

  const handlePromote = async (entry: ModelRegistryEntry) => {
    setBusyId(`promote:${entry.model_id}`);
    try {
      const res = await api.promoteModel({ model_id: entry.model_id });
      const modeText = res.swap_mode === "backbone_reload" ? "重底座重载切换" : "轻量原子热切换";
      onNotify("ok", `已晋升 ${entry.model_id} 为 Champion（${modeText}）`);
      await loadAll();
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "模型晋升失败");
    } finally {
      setBusyId(null);
    }
  };

  const handleRollback = async (family: ModelFamily, instrumentId: string) => {
    const key = `rollback:${family}:${instrumentId}`;
    setBusyId(key);
    try {
      const res = await api.rollbackModel({ family, instrument_id: instrumentId });
      onNotify("ok", `已回滚 ${instrumentId} 的 ${FAMILY_LABELS[family]} 至 ${res.model_id}`);
      await loadAll();
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "模型回滚失败");
    } finally {
      setBusyId(null);
    }
  };

  const handleRestoreRecommended = () => {
    if (!defaultsInfo) return;
    setExpForm({
      ...buildFallbackDefaults(expInstrument, expProduct, expInterval),
      ...defaultsInfo.defaults,
      instrument_id: expInstrument,
      kline_product: expProduct,
      kline_interval: expInterval,
    });
    onNotify("ok", "已恢复当前作用域的推荐研究参数");
  };

  const handleToggleHorizon = (horizon: HoldingPeriod) => {
    setExpForm((prev) => {
      const exists = prev.horizons.includes(horizon);
      if (exists) {
        if (prev.horizons.length <= 1) return prev;
        return { ...prev, horizons: prev.horizons.filter((h) => h !== horizon) };
      }
      const order = HORIZON_OPTIONS_BY_INTERVAL[expInterval];
      const next = [...prev.horizons, horizon].sort((a, b) => order.indexOf(a) - order.indexOf(b));
      return { ...prev, horizons: next };
    });
  };

  const handleRunFullPipeline = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (busyId !== null || defaultsLoading) return;

    const payload: FullPipelineExperimentRequest = {
      ...expForm,
      instrument_id: expInstrument,
      kline_product: expProduct,
      kline_interval: expInterval,
      kline_source: expForm.kline_source?.trim() || null,
      as_of: expForm.as_of?.trim() || null,
      preset_run_id: expForm.preset_run_id?.trim() || null,
      session_mode: expForm.session_mode || null,
      session_ablation: expForm.session_ablation || null,
      max_holding_days:
        expForm.max_holding_days === null || expForm.max_holding_days === undefined || Number.isNaN(expForm.max_holding_days)
          ? null
          : expForm.max_holding_days,
      auto_promote: expForm.evaluation_mode === "research" || expForm.intraday_mode ? false : Boolean(expForm.auto_promote),
    };
    if (payload.evaluation_mode === "research" && (!payload.kline_source || !payload.as_of)) {
      onNotify("error", "严格研究模式需要单一 K 线来源和带时区的快照截止时间。");
      return;
    }
    if (payload.intraday_mode) {
      if (payload.evaluation_mode !== "research") {
        onNotify("error", "日内研究模式仅支持严格研究复盘（research）。");
        return;
      }
      if (payload.kline_interval === "day") {
        onNotify("error", "日内研究模式仅支持分钟级周期（m15 或 m60）。");
        return;
      }
      if (payload.horizons.some((h) => h !== "1h" && h !== "4h")) {
        onNotify("error", "日内研究模式仅允许 1h / 4h 持有期。");
        return;
      }
    }
    if (
      payload.max_holding_days !== null &&
      payload.max_holding_days !== undefined &&
      (!Number.isInteger(payload.max_holding_days) || payload.max_holding_days < 1 || payload.max_holding_days > 365)
    ) {
      onNotify("error", "最长持仓自然日须为 1 至 365 的整数。");
      return;
    }
    if (payload.as_of && parseZonedTimestamp(payload.as_of) === null) {
      onNotify("error", `快照截止时间须包含时区，例如 ${ZONED_TIMESTAMP_EXAMPLE}。`);
      return;
    }
    if (payload.spread_pct !== undefined && payload.spread_pct >= 0.05) {
      onNotify("error", "模拟双边点差比例须小于 0.05。");
      return;
    }
    if (payload.learning_rate === 0 || payload.proposed_position_pct === 0 || payload.max_gold_exposure_pct === 0) {
      onNotify("error", "融合学习率、建议仓位比例和组合敞口上限须大于 0。");
      return;
    }
    for (const group of EXPERIMENT_NUMBERS) {
      for (const field of group.fields) {
        const value = payload[field.key];
        if (value === undefined || !Number.isFinite(value) || value < field.min ||
            ("max" in field && value > field.max) || ("step" in field && !Number.isInteger(value))) {
          onNotify("error", `请检查「${group.title}」中的${field.label}。`);
          return;
        }
      }
    }
    if (payload.exit_threshold !== undefined && payload.entry_threshold !== undefined && payload.exit_threshold > payload.entry_threshold) {
      onNotify("error", "退出阈值不得高于开仓阈值。");
      return;
    }

    setBusyId("full-pipeline");
    try {
      const report = await api.runFullPipelineExperiment(payload);
      setPipelineReport(report);
      onNotify(
        "ok",
        report.evaluation_mode === "research"
          ? `严格研究复盘完成（${report.run_id}）：留出样本 ${report.test_bars} 根 K 线`
          : `全流程实验完成（${report.run_id}）：样本外 ${report.test_bars} 根 K 线，已写入 ${report.oof_factors_written} 条 OOF 因子`,
      );
      await loadAll();
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "全流程融合实验运行失败");
    } finally {
      setBusyId(null);
    }
  };

  const activeBackend = String(status?.predictor?.backend ?? (status?.predictor?.model_version === "heuristic_v1" ? "heuristic" : "unknown"));
  const activeParents = Array.isArray(status?.predictor?.parent_model_ids) ? status.predictor.parent_model_ids : [];
  const rollbackTargets = new Set(
    entries
      .filter((item) => item.stage === "rollback")
      .map((item) => `${item.family}::${item.instrument_id}`),
  );

  return (
    <div className="space-y-4" hidden={view === "hidden"}>
      {/* 全流程端到端融合实验与 E00-E11 消融 */}
      <section className="surface p-5 sm:p-6" aria-labelledby="full-pipeline-exp-title" hidden={!showExperiment}>
        <form onSubmit={(event) => void handleRunFullPipeline(event)}>
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h3 id="full-pipeline-exp-title" className="section-heading">全流程融合实验</h3>
              {view !== "all" && (
                <p className="mt-1 text-xs text-slate-400">
                  各节点共用本次实验配置。{view !== "validation" && "运行后可在 LightGBM 节点的「回测与验收」中查看完整报告。"}
                </p>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {defaultsInfo?.source === "preset_report" && (
                <button
                  type="button"
                  disabled={busyId !== null}
                  onClick={handleRestoreRecommended}
                  className="secondary-button"
                >
                  <RotateCcw className="size-3.5" />
                  恢复推荐参数
                </button>
              )}
            </div>
          </div>

          {/* 默认参数来源与留出验收摘要 */}
          {showMarket && <div className="mt-4 rounded border border-white/10 bg-white/3 p-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`inline-flex rounded border px-2 py-0.5 text-[11px] ${
                    defaultsInfo?.source === "preset_report"
                      ? "border-emerald-400/35 bg-emerald-400/12 text-emerald-200"
                      : "border-amber-300/35 bg-amber-300/12 text-amber-200"
                  }`}
                >
                  {defaultsLoading
                    ? "加载默认参数中…"
                    : defaultsInfo?.source === "preset_report"
                      ? "已配置验收推荐参数（严格研究模式）"
                      : "内置默认研究参数"}
                </span>
                {defaultsInfo?.preset_report && (
                  <span className="font-mono text-[11px] text-slate-300">
                    报告 {defaultsInfo.preset_report.run_id} · 来源 {defaultsInfo.preset_report.kline_source} · 哈希{" "}
                    {defaultsInfo.preset_report.data_hash.slice(0, 12)}
                  </span>
                )}
              </div>
              <span className="font-mono text-[11px] text-slate-400">
                模式：{expForm.evaluation_mode === "research" ? "research（无落库副作用）" : "registered（训练登记）"}
              </span>
            </div>
            {defaultsInfo?.reason && <p className="mt-1.5 text-[11px] text-slate-400">{defaultsInfo.reason}</p>}
            {defaultsError && <p className="mt-1.5 text-[11px] text-amber-200">{defaultsError}</p>}
            {defaultsInfo?.preset_report && (
              <div className="mt-2 grid gap-2 border-t border-white/10 pt-2 text-[11px] text-slate-300 sm:grid-cols-3">
                <div>
                  <span className="text-slate-400">三折验证区间：</span>
                  <span className="font-mono">
                    {defaultsInfo.preset_report.validation_start_time
                      ? formatBeijingTime(defaultsInfo.preset_report.validation_start_time)
                      : "—"}{" "}
                    ~{" "}
                    {defaultsInfo.preset_report.validation_end_time
                      ? formatBeijingTime(defaultsInfo.preset_report.validation_end_time)
                      : "—"}
                  </span>
                </div>
                <div>
                  <span className="text-slate-400">独立留出区间：</span>
                  <span className="font-mono">
                    {defaultsInfo.preset_report.holdout_start_time
                      ? formatBeijingTime(defaultsInfo.preset_report.holdout_start_time)
                      : "—"}{" "}
                    ~{" "}
                    {defaultsInfo.preset_report.holdout_end_time
                      ? formatBeijingTime(defaultsInfo.preset_report.holdout_end_time)
                      : "—"}
                  </span>
                </div>
                <div>
                  <span className="text-slate-400">留出 E11：</span>
                  <span className="font-mono text-emerald-300">
                    {defaultsInfo.preset_report.holdout_e11_return_pct !== null &&
                    defaultsInfo.preset_report.holdout_e11_return_pct !== undefined
                      ? `${defaultsInfo.preset_report.holdout_e11_return_pct >= 0 ? "+" : ""}${defaultsInfo.preset_report.holdout_e11_return_pct.toFixed(2)}%`
                      : "—"}
                  </span>
                  <span className="ml-2 text-slate-400">
                    回撤{" "}
                    {defaultsInfo.preset_report.holdout_e11_max_drawdown_pct !== null &&
                    defaultsInfo.preset_report.holdout_e11_max_drawdown_pct !== undefined
                      ? `${defaultsInfo.preset_report.holdout_e11_max_drawdown_pct.toFixed(2)}%`
                      : "—"}
                    {" / "}
                    {defaultsInfo.preset_report.holdout_e11_trade_count ?? 0} 笔
                  </span>
                </div>
              </div>
            )}
          </div>}

          <div className="mt-4 space-y-4 border-t border-white/10 pt-4 text-xs">
            {showMarket && <fieldset className="grid gap-2.5 sm:grid-cols-2">
              <legend className="mb-2 text-slate-400">行情口径</legend>
              <label className="research-field">
                标的
                <select
                  aria-label="全流程实验标的"
                  value={expInstrument}
                  onChange={(e) => {
                    const nextInst = e.target.value;
                    setExpInstrument(nextInst);
                    setExpProduct(DEFAULT_PRODUCT_BY_INSTRUMENT[nextInst] ?? "CMBC-JCJ");
                  }}
                  className="field"
                >
                  <option value="CZBANK_GOLD">CZBANK_GOLD（浙商 0/40bp）</option>
                  <option value="SGE_AU9999">SGE_AU9999（上金所）</option>
                  <option value="XAUUSD">XAUUSD（国际黄金）</option>
                </select>
              </label>
              <label className="research-field">
                K 线品种
                <select
                  aria-label="全流程实验 K 线品种"
                  value={expProduct}
                  onChange={(e) => setExpProduct(e.target.value)}
                  className="field"
                >
                  {KLINE_PRODUCT_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </label>
              <label className="research-field">
                K 线周期
                <select
                  aria-label="全流程实验周期"
                  value={expInterval}
                  onChange={(e) => setExpInterval(e.target.value as "day" | "m60" | "m15")}
                  className="field"
                >
                  <option value="day">日线 (day)</option>
                  <option value="m60">60 分钟 (m60)</option>
                  <option value="m15">15 分钟 (m15)</option>
                </select>
              </label>
            </fieldset>}
            {showFactors && <fieldset className="space-y-3">
              <legend className="mb-2 text-slate-400">预测目标与体制因子</legend>
              <div className="flex flex-wrap items-center gap-1.5 text-slate-300">
                <span>持有期</span>
                {HORIZON_OPTIONS_BY_INTERVAL[expInterval].map((h) => (
                  <label key={h} className="inline-flex items-center gap-1 rounded border border-white/10 px-2 py-1">
                    <input
                      type="checkbox"
                      aria-label={`持有期 ${h}`}
                      checked={expForm.horizons.includes(h)}
                      onChange={() => handleToggleHorizon(h)}
                    />
                    <span className="font-mono">{h}</span>
                  </label>
                ))}
              </div>
              <label className="inline-flex items-center gap-1.5 text-slate-300">
                <input
                  type="checkbox"
                  checked={Boolean(expForm.enable_hmm)}
                  onChange={(e) => setExpForm((prev) => ({ ...prev, enable_hmm: e.target.checked }))}
                />
                启用因果 HMM 体制
              </label>
              <div className="grid gap-2.5 sm:grid-cols-2">
                <label className="inline-flex items-center gap-1.5 text-slate-300">
                  <input
                    type="checkbox"
                    checked={expForm.enable_base_models ?? true}
                    onChange={(e) => setExpForm((prev) => ({ ...prev, enable_base_models: e.target.checked }))}
                  />
                  启用通用底座因子（TimesFM / Kronos LoRA）
                </label>
                <label className="research-field">
                  底座因子消融组
                  <select
                    className="field"
                    disabled={expForm.enable_base_models === false}
                    value={expForm.base_factor_group ?? "both_bases"}
                    onChange={(e) =>
                      setExpForm((prev) => ({ ...prev, base_factor_group: e.target.value as BaseFactorGroup }))
                    }
                  >
                    {BASE_FACTOR_GROUP_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="research-field">
                  盘型模式
                  <select
                    className="field"
                    value={expForm.session_mode ?? ""}
                    onChange={(e) => {
                      const nextMode = (e.target.value || null) as SessionMode | null;
                      setExpForm((prev) => {
                        if (!nextMode || prev.intraday_mode) {
                          return { ...prev, session_mode: nextMode };
                        }
                        const modeDefaults = { ...SESSION_MODE_DEFAULT_OVERRIDES[nextMode] };
                        if (expInterval === "day") {
                          delete modeDefaults.horizons;
                        }
                        return { ...prev, ...modeDefaults, session_mode: nextMode };
                      });
                    }}
                  >
                    {SESSION_MODE_OPTIONS.map((opt) => (
                      <option key={opt.value || "default"} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="research-field">
                  盘段因子消融
                  <select
                    className="field"
                    value={expForm.session_ablation ?? ""}
                    onChange={(e) =>
                      setExpForm((prev) => ({
                        ...prev,
                        session_ablation: (e.target.value || null) as SessionFactorAblation | null,
                      }))
                    }
                  >
                    {SESSION_ABLATION_OPTIONS.map((opt) => (
                      <option key={opt.value || "auto"} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="inline-flex items-center gap-1.5 text-slate-300">
                  <input
                    type="checkbox"
                    checked={Boolean(expForm.regime_drawdown_force_exit)}
                    onChange={(e) =>
                      setExpForm((prev) => ({ ...prev, regime_drawdown_force_exit: e.target.checked }))
                    }
                  />
                  回撤门控破位主动退出
                </label>
                <label className="inline-flex items-center gap-1.5 text-slate-300">
                  <input
                    type="checkbox"
                    checked={Boolean(expForm.allow_horizon_rollover)}
                    onChange={(e) =>
                      setExpForm((prev) => ({ ...prev, allow_horizon_rollover: e.target.checked }))
                    }
                  />
                  持有期到期顺延（不强制换手）
                </label>
                <label className="inline-flex items-center gap-1.5 text-slate-300">
                  <input
                    type="checkbox"
                    disabled={!expForm.session_mode}
                    checked={expForm.include_basis_factors ?? true}
                    onChange={(e) => setExpForm((prev) => ({ ...prev, include_basis_factors: e.target.checked }))}
                  />
                  包含境内外基差因子
                </label>
                <label className="inline-flex items-center gap-1.5 text-slate-300">
                  <input
                    type="checkbox"
                    checked={Boolean(expForm.intraday_mode)}
                    onChange={(e) => {
                      const intraday = e.target.checked;
                      setExpForm((prev) => ({
                        ...prev,
                        intraday_mode: intraday,
                        evaluation_mode: intraday ? "research" : prev.evaluation_mode,
                        auto_promote: intraday ? false : prev.auto_promote,
                      }));
                    }}
                  />
                  启用日内同日平仓研究模式（仅 m15/m60 + 1h/4h）
                </label>
                {expForm.intraday_mode && (
                  <label className="research-field">
                    日内执行回放模式
                    <select
                      className="field"
                      value={expForm.execution_mode ?? "proxy_v0"}
                      onChange={(e) =>
                        setExpForm((prev) => ({
                          ...prev,
                          execution_mode: e.target.value as IntradayExecutionMode,
                        }))
                      }
                    >
                      {EXECUTION_MODE_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </label>
                )}
              </div>
            </fieldset>}
            {showReport && <fieldset>
              <legend className="mb-2 text-slate-400">运行与验收</legend>
              <label className="inline-flex items-center gap-1.5 text-slate-300">
                <input
                  type="checkbox"
                  disabled={expForm.evaluation_mode === "research"}
                  checked={expForm.evaluation_mode !== "research" && Boolean(expForm.auto_promote)}
                  onChange={(e) => setExpForm((prev) => ({ ...prev, auto_promote: e.target.checked }))}
                />
                达标自动晋升 Champion
              </label>
            </fieldset>}

            {showMarket && <fieldset className="grid gap-2.5 sm:grid-cols-2">
              <legend className="mb-2 text-slate-400">评估模式与行情快照</legend>
              <label className="research-field">
                评估模式
                <select
                  className="field"
                  value={expForm.evaluation_mode ?? "registered"}
                  onChange={(event) => {
                    const evaluationMode = event.target.value as "registered" | "research";
                    setExpForm((previous) => ({
                      ...previous,
                      evaluation_mode: evaluationMode,
                      auto_promote: evaluationMode === "research" ? false : previous.auto_promote,
                    }));
                  }}
                >
                  <option value="registered">训练并登记产物</option>
                  <option value="research">严格研究复盘</option>
                </select>
              </label>
              <label className="research-field">
                K 线来源
                <input className="field" maxLength={64} value={expForm.kline_source ?? ""} onChange={(e) => setExpForm((prev) => ({ ...prev, kline_source: e.target.value }))} />
              </label>
              <label className="research-field">
                快照截止时间（带时区）
                <input className="field" placeholder={ZONED_TIMESTAMP_EXAMPLE} value={expForm.as_of ?? ""} onChange={(e) => setExpForm((prev) => ({ ...prev, as_of: e.target.value }))} />
              </label>
              <label className="research-field">
                推荐报告 ID
                <input className="field" maxLength={128} value={expForm.preset_run_id ?? ""} onChange={(e) => setExpForm((prev) => ({ ...prev, preset_run_id: e.target.value }))} />
              </label>
            </fieldset>}

            {EXPERIMENT_NUMBERS.filter((group) => view === "all" || group.view === view).map(({ title, fields }) => (
              <fieldset key={title} className="grid gap-2.5 sm:grid-cols-2 xl:grid-cols-3">
                <legend className="mb-2 text-slate-400">{title}</legend>
                {fields.map((field) => {
                  const value = expForm[field.key];
                  return (
                    <label className="research-field" key={field.key}>
                      {field.label}
                      <input
                        className="field"
                        aria-label={"ariaLabel" in field ? field.ariaLabel : undefined}
                        type="number"
                        required
                        min={field.min}
                        max={"max" in field ? field.max : undefined}
                        step={"step" in field ? field.step : "any"}
                        disabled={"hmm" in field && !expForm.enable_hmm}
                        value={Number.isNaN(value) ? "" : (value ?? "")}
                        onChange={(event) => {
                          const number = event.target.valueAsNumber;
                          setExpForm((previous) => ({ ...previous, [field.key]: number }));
                        }}
                      />
                    </label>
                  );
                })}
              </fieldset>
            ))}
            {showModel && <label className="research-field max-w-40">
              固定随机种子
              <input className="field" type="number" value={42} readOnly />
            </label>}
            {(view === "all" || view === "decision") && (
              <fieldset className="grid gap-2.5 sm:grid-cols-2">
                <legend className="mb-2 text-slate-400">动态风控与持仓上限</legend>
                <label className="research-field">
                  止损止盈波动率尺度
                  <select
                    className="field"
                    value={expForm.trailing_stop_vol_scale ?? "bar"}
                    onChange={(e) =>
                      setExpForm((prev) => ({
                        ...prev,
                        trailing_stop_vol_scale: e.target.value as "bar" | "daily_atr",
                      }))
                    }
                  >
                    <option value="bar">bar（柱级波幅）</option>
                    <option value="daily_atr">daily_atr（因果日级 ATR）</option>
                  </select>
                </label>
                <label className="research-field">
                  最长持仓自然日（留空不限）
                  <input
                    className="field"
                    type="number"
                    min={1}
                    max={365}
                    step={1}
                    placeholder="留空不限"
                    value={expForm.max_holding_days ?? ""}
                    onChange={(event) => {
                      const raw = event.target.value.trim();
                      setExpForm((previous) => ({
                        ...previous,
                        max_holding_days: raw === "" ? null : Number(raw),
                      }));
                    }}
                  />
                </label>
              </fieldset>
            )}
          </div>
          <div className="mt-4">
              <button
                type="submit"
                disabled={busyId !== null || defaultsLoading}
                className="primary-button"
              >
                <Play className="size-3.5" />
                {busyId === "full-pipeline" ? "全流程运行中…" : "运行全流程实验"}
              </button>
          </div>
        </form>
        {stagePreview && stagePreview.length > 0 && (
          <section className="mt-5 space-y-2 border-t border-white/10 pt-4" aria-label="最近一次实验的阶段结果">
            <h4 className="text-sm font-semibold text-slate-100">最近一次实验的阶段结果</h4>
            {stagePreview.map((stage) => (
              <div key={stage.stage} className="rounded-md border border-white/10 bg-white/3 p-3 text-xs">
                <strong className="text-slate-200">{stage.title}</strong>
                <p className="mt-1 text-slate-400">{stage.detail}</p>
              </div>
            ))}
          </section>
        )}
      </section>

      <section className="surface p-5 sm:p-6" aria-label="全流程实验报告" hidden={!showReport || (view === "all" && !pipelineReport)}>
        {!pipelineReport && (
          <p role="status" className="text-sm text-slate-400">
            {busyId === "full-pipeline" ? "全流程实验运行中…" : "运行全流程实验后可在这里查看报告。"}
          </p>
        )}
        {pipelineReport && (
          <div className="mt-4 space-y-4 border-t border-white/10 pt-4">
            <div className="space-y-1.5 rounded border border-white/10 bg-white/3 p-3 font-mono text-[11px] text-slate-300">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  Run {pipelineReport.run_id} · 模式 {pipelineReport.evaluation_mode ?? "registered"} · 品种{" "}
                  {pipelineReport.kline_product} ({pipelineReport.kline_interval})
                  {pipelineReport.kline_source ? ` · 来源 ${pipelineReport.kline_source}` : ""}
                  {pipelineReport.as_of ? ` · 截止 ${pipelineReport.as_of}` : ""}
                  {pipelineReport.data_hash ? ` · 行情哈希 ${pipelineReport.data_hash.slice(0, 12)}` : ""}
                  {pipelineReport.session_mode ? ` · 盘型 ${pipelineReport.session_mode}` : ""}
                  {pipelineReport.session_ablation ? ` (${pipelineReport.session_ablation})` : ""}
                </div>
                {pipelineReport.preset_verification_status === "invalidated" && (
                  <span className="rounded border border-rose-400/35 bg-rose-400/12 px-2 py-0.5 text-[10px] text-rose-200">
                    原验收已失效 · 独立研究回放
                  </span>
                )}
                {pipelineReport.preset_verification_status === "matched" && (
                  <span className="rounded border border-emerald-400/35 bg-emerald-400/12 px-2 py-0.5 text-[10px] text-emerald-200">
                    与验收快照口径一致
                  </span>
                )}
              </div>
              {pipelineReport.preset_invalidation_reasons && pipelineReport.preset_invalidation_reasons.length > 0 && (
                <div className="text-rose-200">
                  失效原因：{pipelineReport.preset_invalidation_reasons.join("；")}
                </div>
              )}
              {pipelineReport.effective_request && (
                <div className="space-y-1 text-slate-400">
                  <div>
                    实际参数：horizons=[{pipelineReport.effective_request.horizons.join(", ")}], HMM=
                    {pipelineReport.effective_request.enable_hmm
                      ? `${pipelineReport.effective_request.hmm_n_states}态`
                      : "关闭"}
                    , rounds={pipelineReport.effective_request.num_boost_round}, lr=
                    {pipelineReport.effective_request.learning_rate}, λ₁=
                    {pipelineReport.effective_request.lambda_downside}, λ₂=
                    {pipelineReport.effective_request.lambda_uncertainty}, entry=
                    {pipelineReport.effective_request.entry_threshold}, exit=
                    {pipelineReport.effective_request.exit_threshold}
                  </div>
                  <div>
                    体制与风控：hmmSwitch={pipelineReport.effective_request.hmm_switch_prob_threshold}, hmmPenalty=
                    {pipelineReport.effective_request.hmm_entry_penalty}, cooldown=
                    {pipelineReport.effective_request.cooldown_seconds}s, pos=
                    {pipelineReport.effective_request.proposed_position_pct}, maxExp=
                    {pipelineReport.effective_request.max_gold_exposure_pct}, spread=
                    {pipelineReport.effective_request.spread_pct}, otherExp=
                    {pipelineReport.effective_request.other_instruments_exposure_cny}, seed=
                    {pipelineReport.effective_request.seed ?? 42}
                    {pipelineReport.buy_fee_rate !== undefined && pipelineReport.buy_fee_rate !== null
                      ? `, buyFee=${pipelineReport.buy_fee_rate}`
                      : ""}
                    {pipelineReport.sell_fee_rate !== undefined && pipelineReport.sell_fee_rate !== null
                      ? `, sellFee=${pipelineReport.sell_fee_rate}`
                      : ""}
                  </div>
                  <details className="pt-1">
                    <summary className="cursor-pointer text-sky-300">查看完整有效请求 JSON</summary>
                    <pre className="mt-1 overflow-x-auto rounded bg-slate-950/70 p-2 text-[10px] text-slate-300">
                      {JSON.stringify(pipelineReport.effective_request, null, 2)}
                    </pre>
                  </details>
                </div>
              )}
            </div>
            <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
              {pipelineReport.stages.map((st) => (
                <div key={st.stage} className="rounded border border-white/10 bg-white/3 p-3 text-xs">
                  <div className="font-mono text-[11px] text-sky-300">{st.stage}</div>
                  <div className="mt-0.5 font-medium text-slate-100">{st.title}</div>
                  <p className="mt-1 text-[11px] text-slate-400">{st.detail}</p>
                </div>
              ))}
            </div>

            <div className="overflow-x-auto">
              <table className="w-full min-w-[740px] text-left text-xs">
                <thead>
                  <tr className="border-b border-white/10 text-slate-400">
                    <th className="py-2 pr-3 font-medium">消融代号</th>
                    <th className="py-2 pr-3 font-medium">方案说明</th>
                    <th className="py-2 pr-3 text-right font-medium">样本外扣费收益</th>
                    <th className="py-2 pr-3 text-right font-medium">夏普</th>
                    <th className="py-2 pr-3 text-right font-medium">最大回撤</th>
                    <th className="py-2 pr-3 text-right font-medium">胜率 / 交易数</th>
                    <th className="py-2 text-right font-medium">费率侵蚀 / 拦截</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/8">
                  {pipelineReport.ablations.map((row) => (
                    <tr key={row.experiment_code} className={row.experiment_code === "E11" ? "bg-emerald-400/5" : ""}>
                      <td className="py-2 pr-3 font-mono font-semibold text-sky-200">{row.experiment_code}</td>
                      <td className="py-2 pr-3 text-slate-200">{row.name}</td>
                      <td
                        className={`py-2 pr-3 text-right font-mono tabular-nums ${
                          row.total_net_return_pct >= 0 ? "text-emerald-300" : "text-rose-300"
                        }`}
                      >
                        {row.total_net_return_pct >= 0 ? "+" : ""}
                        {row.total_net_return_pct.toFixed(2)}%
                      </td>
                      <td className="py-2 pr-3 text-right font-mono tabular-nums text-slate-200">
                        {row.sharpe_ratio.toFixed(2)}
                      </td>
                      <td className="py-2 pr-3 text-right font-mono tabular-nums text-amber-200">
                        {row.max_drawdown_pct.toFixed(2)}%
                      </td>
                      <td className="py-2 pr-3 text-right font-mono tabular-nums text-slate-300">
                        {(row.win_rate * 100).toFixed(0)}% / {row.trade_count}
                      </td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-400">
                        <div>
                          {row.fee_drag_pct.toFixed(2)}% / {row.blocked_by_state_or_risk}
                        </div>
                        {(row.realized_net_pnl_cny !== null && row.realized_net_pnl_cny !== undefined) ||
                        row.execution_accepted === false ? (
                          <div className="mt-0.5 text-[10px]">
                            {row.realized_net_pnl_cny !== null && row.realized_net_pnl_cny !== undefined
                              ? `净利 ¥${row.realized_net_pnl_cny.toFixed(2)}`
                              : ""}
                            {row.turnover_ratio !== null && row.turnover_ratio !== undefined
                              ? ` · 换手 ${row.turnover_ratio.toFixed(2)}x`
                              : ""}
                            {row.execution_accepted === false ? (
                              <span className="ml-1 text-rose-300">未过执行验收</span>
                            ) : null}
                          </div>
                        ) : null}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {pipelineReport.session_diagnostics && (
              <div className="space-y-2 rounded border border-white/10 bg-white/3 p-3 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="font-medium text-slate-100">
                    盘型与分盘执行诊断（{pipelineReport.session_diagnostics.session_mode} ·{" "}
                    {pipelineReport.session_diagnostics.session_ablation}）
                  </div>
                  <span
                    className={`inline-flex rounded border px-2 py-0.5 text-[11px] ${
                      pipelineReport.session_diagnostics.execution_verified
                        ? "border-emerald-400/35 bg-emerald-400/12 text-emerald-200"
                        : "border-amber-300/35 bg-amber-300/12 text-amber-200"
                    }`}
                  >
                    {pipelineReport.session_diagnostics.execution_verified ? "真实银行报价已验证" : "代理研究 / 执行未验证"}
                  </span>
                </div>
                <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] text-slate-400">
                  <span>唯一决策时点：{pipelineReport.session_diagnostics.unique_decision_timestamps}</span>
                  <span>重叠去重：{pipelineReport.session_diagnostics.duplicate_overlap_timestamps_removed}</span>
                  <span>允许入场时点：{pipelineReport.session_diagnostics.allowed_entry_timestamps}</span>
                  {pipelineReport.session_diagnostics.unverified_sessions.length > 0 && (
                    <span className="text-amber-200">
                      未验证盘段：{pipelineReport.session_diagnostics.unverified_sessions.join(", ")}
                    </span>
                  )}
                </div>
                {pipelineReport.session_diagnostics.by_session.length > 0 && (
                  <div className="overflow-x-auto">
                    <table className="w-full min-w-[640px] text-left text-[11px]">
                      <thead>
                        <tr className="border-b border-white/10 text-slate-400">
                          <th className="py-1.5 pr-3 font-medium">分桶</th>
                          <th className="py-1.5 pr-3 text-right font-medium">样本 / 决策</th>
                          <th className="py-1.5 pr-3 text-right font-medium">可交易覆盖</th>
                          <th className="py-1.5 pr-3 text-right font-medium">银行报价覆盖</th>
                          <th className="py-1.5 pr-3 text-right font-medium">平均点差</th>
                          <th className="py-1.5 text-right font-medium">验证状态</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/8">
                        {pipelineReport.session_diagnostics.by_session.map((bucket) => (
                          <tr key={bucket.bucket}>
                            <td className="py-1.5 pr-3 text-slate-200">
                              {SESSION_BUCKET_LABELS[bucket.bucket] ?? bucket.bucket}
                            </td>
                            <td className="py-1.5 pr-3 text-right font-mono tabular-nums text-slate-300">
                              {bucket.sample_count} / {bucket.decision_count}
                            </td>
                            <td className="py-1.5 pr-3 text-right font-mono tabular-nums text-slate-300">
                              {(bucket.tradable_coverage * 100).toFixed(1)}%
                            </td>
                            <td className="py-1.5 pr-3 text-right font-mono tabular-nums text-slate-300">
                              {(bucket.bank_quote_coverage * 100).toFixed(1)}%
                            </td>
                            <td className="py-1.5 pr-3 text-right font-mono tabular-nums text-slate-300">
                              {(bucket.avg_spread_pct * 100).toFixed(3)}%
                            </td>
                            <td className="py-1.5 text-right font-mono">
                              {bucket.execution_verified ? (
                                <span className="text-emerald-300">已验证</span>
                              ) : (
                                <span className="text-amber-200">未验证</span>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </section>

      {/* 当前线上生效预测后端摘要 */}
      <section className="surface p-5 sm:p-6" aria-labelledby="active-predictor-title" hidden={!showRegistry}>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 id="active-predictor-title" className="section-heading flex items-center gap-2">
              <ShieldCheck className="size-4 text-emerald-300" />
              当前线上预测后端与血缘
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              纯 SQLite 模型注册中心（WAL）支持 SHA256 完整性校验、底座血缘强绑定加载与无重启分级热切换。
            </p>
          </div>
          <button
            type="button"
            onClick={() => void loadAll()}
            disabled={loading}
            className="secondary-button"
          >
            <RefreshCw className={`size-3.5 ${loading ? "animate-spin" : ""}`} />
            {loading ? "刷新中…" : "刷新注册表"}
          </button>
        </div>

        <dl className="mt-4 grid gap-3 border-t border-white/10 pt-4 sm:grid-cols-3">
          <div>
            <dt className="text-xs text-slate-400">当前预测后端</dt>
            <dd className="mt-1 text-sm font-medium text-slate-100">
              {BACKEND_LABELS[activeBackend] ?? activeBackend}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-slate-400">生效模型版本</dt>
            <dd className="mt-1 font-mono text-xs text-slate-200 break-all">
              {status?.predictor?.model_version ?? "—"}
              {status?.predictor?.is_calibrated ? " · 已校准" : ""}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-slate-400">强绑定底座血缘</dt>
            <dd className="mt-1 font-mono text-xs text-slate-300 break-all">
              {activeParents.length > 0 ? activeParents.join(", ") : "无外置底座绑定"}
            </dd>
          </div>
        </dl>
        {loadError && (
          <p className="mt-3 rounded border border-rose-400/30 bg-rose-400/10 px-3 py-2 text-xs text-rose-200">
            {loadError}
          </p>
        )}
      </section>

      {/* SQLite 模型注册表与热切换 */}
      <section className="surface p-5 sm:p-6" aria-labelledby="model-registry-title" hidden={!showRegistry}>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 id="model-registry-title" className="section-heading flex items-center gap-2">
              <Database className="size-4 text-amber-200" />
              SQLite 模型注册表（Champion / Rollback）
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              晋升前自动执行 SHA256 校验与冒烟推理；若任一步失败，线上继续保留原 Champion 版本。
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <select
              aria-label="按模型家族筛选"
              disabled={busyId !== null}
              value={familyFilter}
              onChange={(e) => setFamilyFilter(e.target.value as ModelFamily | "")}
              className="rounded border border-white/15 bg-slate-900/70 px-2.5 py-1.5 text-slate-200"
            >
              <option value="">全部家族</option>
              <option value="gold_unified">黄金联合模型 (Path A)</option>
              <option value="fusion_lgb">Fusion 融合头</option>
              <option value="hmm">HMM 因果体制</option>
              <option value="timesfm">TimesFM 3.0</option>
              <option value="kronos">Kronos-base</option>
              <option value="qlib">Qlib</option>
              <option value="lightgbm">LightGBM</option>
            </select>
            <select
              aria-label="按标的筛选"
              disabled={busyId !== null}
              value={instrumentFilter}
              onChange={(e) => setInstrumentFilter(e.target.value)}
              className="rounded border border-white/15 bg-slate-900/70 px-2.5 py-1.5 text-slate-200"
            >
              <option value="">全部标的</option>
              <option value="CZBANK_GOLD">CZBANK_GOLD（浙商积存金）</option>
              <option value="SGE_AU9999">SGE_AU9999（上金所）</option>
              <option value="XAUUSD">XAUUSD（国际黄金）</option>
              <option value="ALL">ALL（共享底座）</option>
            </select>
            <label className="research-field">
              版本查询条数
              <input className="field max-w-24" type="number" min={1} max={200} disabled={busyId !== null} value={registryLimit} onChange={(event) => setRegistryLimit(event.target.value)} />
            </label>
          </div>
        </div>

        {entries.length === 0 ? (
          <p className="mt-4 border-t border-white/10 pt-4 text-sm text-slate-400">
            当前 SQLite 注册表暂无模型记录。可运行 <code className="text-slate-200">uv run python -m src.apps.clis.train_fusion</code> 完成两阶段训练并自动登记。
          </p>
        ) : (
          <div className="mt-4 overflow-x-auto border-t border-white/10 pt-3">
            <table className="w-full min-w-[760px] text-left text-xs">
              <thead>
                <tr className="border-b border-white/10 text-slate-400">
                  <th className="py-2 pr-3 font-medium">模型标识</th>
                  <th className="py-2 pr-3 font-medium">家族 / 标的</th>
                  <th className="py-2 pr-3 font-medium">阶段</th>
                  <th className="py-2 pr-3 font-medium">底座血缘 & 校验摘要</th>
                  <th className="py-2 pr-3 font-medium">更新时间</th>
                  <th className="py-2 text-right font-medium">操作</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/8">
                {entries.map((entry) => {
                  const stageStyle = STAGE_META[entry.stage] ?? STAGE_META.candidate;
                  const canPromote =
                    entry.stage !== "champion" &&
                    (entry.family === "gold_unified" || entry.family === "fusion_lgb" || entry.family === "hmm");
                  const hasRollback =
                    entry.stage === "champion" && rollbackTargets.has(`${entry.family}::${entry.instrument_id}`);
                  return (
                    <tr key={entry.model_id} className="align-top">
                      <td className="py-2.5 pr-3 font-mono text-slate-100">{entry.model_id}</td>
                      <td className="py-2.5 pr-3 text-slate-300">
                        <div>{FAMILY_LABELS[entry.family] ?? entry.family}</div>
                        <div className="mt-0.5 font-mono text-[11px] text-slate-400">{entry.instrument_id}</div>
                      </td>
                      <td className="py-2.5 pr-3">
                        <span className={`inline-flex rounded border px-2 py-0.5 text-[11px] ${stageStyle.className}`}>
                          {stageStyle.label}
                        </span>
                      </td>
                      <td className="py-2.5 pr-3 text-slate-300">
                        <div className="font-mono text-[11px]">
                          血缘：{entry.parent_model_ids.length > 0 ? entry.parent_model_ids.join(", ") : "独立"}
                        </div>
                        <div className="mt-0.5 font-mono text-[11px] text-slate-400">
                          SHA256：{entry.checksum_sha256.slice(0, 12)}…
                        </div>
                      </td>
                      <td className="py-2.5 pr-3 tabular-nums text-slate-400">
                        {formatBeijingTime(entry.updated_at)}
                      </td>
                      <td className="py-2.5 text-right">
                        <div className="inline-flex items-center gap-1.5">
                          {canPromote && (
                            <button
                              type="button"
                              disabled={busyId !== null || loading}
                              title={`模型 ID：${entry.model_id}`}
                              onClick={() => void handlePromote(entry)}
                              className="secondary-button min-h-7 px-2 py-1 text-[11px]"
                            >
                              <ArrowUpCircle className="size-3.5" />
                              {busyId === `promote:${entry.model_id}` ? "切换中…" : "晋升"}
                            </button>
                          )}
                          {hasRollback && (
                            <button
                              type="button"
                              disabled={busyId !== null || loading}
                              title={`模型家族：${entry.family} · 标的：${entry.instrument_id}`}
                              onClick={() => void handleRollback(entry.family, entry.instrument_id)}
                              className="quiet-button min-h-7 border border-amber-300/25 px-2 py-1 text-[11px] text-amber-200"
                            >
                              <RotateCcw className="size-3.5" />
                              {busyId === `rollback:${entry.family}:${entry.instrument_id}` ? "回滚中…" : "回滚"}
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* 全模型统一持久化训练任务（全局单并发） */}
      <section className="surface p-5 sm:p-6" aria-labelledby="unified-training-jobs-title" hidden={!showRegistry}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 id="unified-training-jobs-title" className="section-heading">
            全模型训练任务记录（全局单并发）
          </h2>
          <span className="font-mono text-[11px] text-slate-400">
            覆盖 LightGBM / TimesFM / 融合实验 / 黄金联合
          </span>
        </div>
        {trainingJobs.length === 0 ? (
          <p className="mt-3 border-t border-white/10 pt-3 text-sm text-slate-400">暂无持久化训练任务记录。</p>
        ) : (
          <div className="mt-3 overflow-x-auto border-t border-white/10 pt-3">
            <table className="w-full min-w-[680px] text-left text-xs">
              <thead>
                <tr className="border-b border-white/10 text-slate-400">
                  <th className="py-2 pr-3 font-medium">任务 ID</th>
                  <th className="py-2 pr-3 font-medium">任务类型</th>
                  <th className="py-2 pr-3 font-medium">状态</th>
                  <th className="py-2 pr-3 font-medium">进度</th>
                  <th className="py-2 pr-3 font-medium">产物目录 / 错误</th>
                  <th className="py-2 text-right font-medium">更新时间</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/8">
                {trainingJobs.map((job) => (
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
      </section>

      {/* E00-E11 消融实验表 */}
      <section className="surface p-5 sm:p-6" aria-labelledby="ablation-experiments-title" hidden={!showRegistry}>
        <h2 id="ablation-experiments-title" className="section-heading flex items-center gap-2">
          <FlaskConical className="size-4 text-sky-300" />
          消融实验与滚动验证记录（E00–E11）
        </h2>
        <div className="mt-3 flex flex-wrap gap-3 text-xs">
          <label className="research-field">
            实验代号
            <input className="field" placeholder="全部，例如 E11" disabled={busyId !== null} value={experimentCode} onChange={(event) => setExperimentCode(event.target.value)} />
          </label>
          <label className="research-field">
            实验查询条数
            <input className="field max-w-24" type="number" min={1} max={200} disabled={busyId !== null} value={experimentLimit} onChange={(event) => setExperimentLimit(event.target.value)} />
          </label>
        </div>
        {experiments.length === 0 ? (
          <p className="mt-3 border-t border-white/10 pt-3 text-sm text-slate-400">暂无消融实验记录。</p>
        ) : (
          <div className="mt-3 overflow-x-auto border-t border-white/10 pt-3">
            <table className="w-full min-w-[680px] text-left text-xs">
              <thead>
                <tr className="border-b border-white/10 text-slate-400">
                  <th className="py-2 pr-3 font-medium">实验代号</th>
                  <th className="py-2 pr-3 font-medium">Run ID</th>
                  <th className="py-2 pr-3 font-medium">后端 / 标的</th>
                  <th className="py-2 pr-3 font-medium">核心指标</th>
                  <th className="py-2 font-medium">记录时间</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/8">
                {experiments.map((exp) => (
                  <tr key={exp.run_id} className="align-top">
                    <td className="py-2 pr-3 font-mono font-semibold text-sky-200">{exp.experiment_code}</td>
                    <td className="py-2 pr-3 font-mono text-slate-200">{exp.run_id}</td>
                    <td className="py-2 pr-3 text-slate-300">
                      {exp.backend} · <span className="font-mono text-slate-400">{exp.instrument_id}</span>
                    </td>
                    <td className="py-2 pr-3 font-mono text-[11px] text-slate-300">
                      {Object.entries(exp.metrics)
                        .map(([k, v]) => `${k}=${String(v)}`)
                        .join(" · ") || "—"}
                    </td>
                    <td className="py-2 tabular-nums text-slate-400">{formatBeijingTime(exp.created_at)}</td>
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
