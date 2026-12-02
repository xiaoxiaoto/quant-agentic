import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useState, type ReactNode } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import type {
  BacktestSummary,
  KronosBacktestReport,
  KronosExperimentRecord,
  KronosExportReport,
  KronosPrepareReport,
  KronosStatusResponse,
  KronosTrainReport,
  LightGBMSamplesReport,
  LightGBMTrainReport,
  LightGBMValidateReport,
  ModelStatusResponse,
  QlibBacktestReport,
  QlibExperimentRecord,
  QlibExportReport,
  QlibFactorEvaluateReport,
  QlibSignalResponse,
  QlibStatusResponse,
  QlibTrainReport,
  TimesFMBacktestReport,
  TimesFMExportReport,
  TimesFMPrepareReport,
  TimesFMStatusResponse,
  TimesFMTrainReport,
} from "../api/types";
import { ResearchView } from "../components/ResearchView";
import { ModelWorkflowStudio } from "../components/workflow/ModelWorkflowStudio";
import { NodeOutputPanel } from "../components/workflow/NodeOutputPanel";
import { CommaListInputField, NumericInputField } from "../components/workflow/WorkflowFormFields";
import {
  applyQlibResearchPreset,
  createInitialKronosParams,
  createInitialLightGBMParams,
  createInitialQlibParams,
  createInitialTimesFMParams,
  extractNodeSummaryChips,
} from "../components/workflow/types";
import { validateKronosNodeParams, validateWorkflowNodeParams } from "../components/workflow/validation";

// jsdom 不计算布局尺寸，轻量代理 ReactFlow 容器并直接渲染真实的自定义 WorkflowNodeCard
vi.mock("@xyflow/react", () => ({
  Background: () => null,
  BackgroundVariant: { Dots: "dots" },
  Controls: () => null,
  Handle: () => null,
  MarkerType: { ArrowClosed: "arrowclosed" },
  Position: { Left: "left", Right: "right" },
  useReactFlow: () => ({ fitView: vi.fn() }),
  ReactFlow: ({
    nodes,
    nodeTypes,
    onNodeClick,
    children,
  }: {
    nodes: Array<{ id: string; type?: string; data: unknown; selected?: boolean }>;
    nodeTypes?: Record<string, React.ComponentType<Record<string, unknown>>>;
    onNodeClick?: (event: unknown, node: { id: string }) => void;
    children?: ReactNode;
  }) => (
    <div data-testid="mock-react-flow">
      {nodes.map((node) => {
        const Comp = node.type && nodeTypes ? nodeTypes[node.type] : null;
        return (
          <div key={node.id} onClick={(e) => onNodeClick?.(e, node)}>
            {Comp ? <Comp id={node.id} data={node.data} selected={node.selected} /> : node.id}
          </div>
        );
      })}
      {children}
    </div>
  ),
}));

const {
  chartCreateMock,
  chartFitContentMock,
  chartCreateSeriesMarkersMock,
} = vi.hoisted(() => ({
  chartCreateMock: vi.fn(),
  chartFitContentMock: vi.fn(),
  chartCreateSeriesMarkersMock: vi.fn(),
}));

vi.mock("lightweight-charts", () => ({
  CandlestickSeries: "candlestick",
  HistogramSeries: "histogram",
  ColorType: { Solid: "solid" },
  CrosshairMode: { Normal: 0 },
  createChart: (element: unknown, options: unknown) => {
    chartCreateMock(element, options);
    return {
      addSeries: () => ({
        setData: vi.fn(),
      }),
      timeScale: () => ({ fitContent: chartFitContentMock }),
      subscribeCrosshairMove: vi.fn(),
      remove: vi.fn(),
    };
  },
  createSeriesMarkers: (series: unknown, markers: unknown) => {
    chartCreateSeriesMarkersMock(series, markers);
    return { detach: vi.fn() };
  },
}));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  chartCreateMock.mockReset();
  chartFitContentMock.mockReset();
  chartCreateSeriesMarkersMock.mockReset();
});

const MOCK_TIMESFM_STATUS: TimesFMStatusResponse = {
  timesfm_enabled: true,
  predictor_backend: "timesfm_multifactor",
  active_model_dir: null,
  dataset_dir: "/tmp/data/timesfm/datasets",
  experiment_dir: "/tmp/data/timesfm/experiments",
  experiment_count: 1,
  latest_dataset: null,
};

const MOCK_QLIB_STATUS: QlibStatusResponse = {
  pyqlib_installed: true,
  pyqlib_version: "0.9.6",
  qlib_enabled: true,
  predictor_backend: "qlib",
  provider_uri: "/tmp/data/qlib_local",
  external_provider_uri: null,
  active_model_dir: null,
  local_dataset: null,
  external_dataset: null,
  experiment_count: 0,
};

const MOCK_PREPARE_REPORT: TimesFMPrepareReport = {
  manifest: {
    dataset_id: "ds_001",
    dataset_dir: "/tmp/data/timesfm/datasets/ds_001",
    source_mode: "kline",
    product_code: "SGE-Au99.99",
    freq: "1h",
    factor_preset: "gold_multifactor",
    context_length: 512,
    stride: 1,
    horizons: ["1d", "1w"],
    horizon_steps: { "1d": 24, "1w": 120 },
    total_bars: 1500,
    sample_counts: { "1d": 900, "1w": 820 },
    past_only_factors: ["ret_1"],
    past_future_factors: ["dow"],
    tabular_factors: ["vol_24"],
    start_time: "2026-01-01T00:00:00Z",
    end_time: "2026-10-01T00:00:00Z",
    spread_pct: 0.002,
    buy_fee_rate: 0.0003,
    sell_fee_rate: 0.0003,
    created_at: "2026-11-27T08:00:00Z",
  },
  written_files: 4,
};

const MOCK_TRAIN_REPORT: TimesFMTrainReport = {
  experiment: {
    experiment_name: "gold_timesfm_multifactor",
    run_id: "run_tfm_001",
    dataset_id: "ds_001",
    dataset_dir: "/tmp/data/timesfm/datasets/ds_001",
    product_code: "SGE-Au99.99",
    freq: "1h",
    train_mode: "multifactor_head",
    head_model_type: "lgb",
    factor_preset: "gold_multifactor",
    use_covariates: true,
    context_length: 512,
    horizons: ["1d", "1w"],
    holdout_ratio: 0.2,
    holdout_start_at: null,
    holdout_end_at: null,
    oos_summary: {},
    finetune_summary: {
      enabled: false,
      epochs: 0,
      learning_rate: 0,
      unfreeze_last_layers: 0,
      trainable_params: 0,
      total_params: 0,
      sample_count: 0,
      initial_loss: null,
      final_loss: null,
      checkpoint_saved: false,
    },
    staging_dir: "/tmp/data/timesfm/staging/run_tfm_001",
    exported_model_dir: null,
    created_at: "2026-11-27T08:05:00Z",
  },
  sample_counts: { "1d": 720, "1w": 656 },
  walk_forward_folds: {
    "1d": [
      {
        fold_index: 1,
        train_count: 400,
        test_count: 100,
        test_start_at: "2026-06-01T00:00:00Z",
        test_end_at: "2026-07-01T00:00:00Z",
        mae: 0.0042,
        directional_accuracy: 0.58,
        brier_score: 0.23,
        mean_predicted_return: 0.002,
        mean_actual_return: 0.0025,
        lcb_coverage: 0.91,
      },
    ],
  },
  trained_model_info: null,
};

const MOCK_BACKTEST_REPORT: TimesFMBacktestReport = {
  run_id: "run_tfm_001",
  model_info: {},
  holdout_start_at: "2026-08-01T00:00:00Z",
  holdout_end_at: "2026-10-01T00:00:00Z",
  horizon_metrics: {
    "1d": {
      horizon: "1d",
      sample_count: 180,
      mae: 0.0038,
      directional_accuracy: 0.61,
      brier_score: 0.21,
      lcb_coverage: 0.9,
      ic: 0.08,
      rank_ic: 0.09,
      mean_predicted_return: 0.0018,
      mean_actual_return: 0.002,
    },
  },
  mapped_horizons: {},
  backtest_summary: null,
};

const MOCK_EXPORT_REPORT: TimesFMExportReport = {
  run_id: "run_tfm_001",
  output_model_dir: "/tmp/data/models/timesfm/v1",
  checksum_path: "/tmp/data/models/timesfm/v1/SHA256SUMS",
  files: { "model.bin": "abc123", "meta.json": "def456" },
  model_info: {},
  verified: true,
};

describe("ModelWorkflowStudio", () => {
  it("默认加载 TimesFM 4 个节点，切换至 Qlib 展示 5 个分支节点与环境状态", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    vi.spyOn(api, "getQlibStatus").mockResolvedValue(MOCK_QLIB_STATUS);
    vi.spyOn(api, "listQlibExperiments").mockResolvedValue({ total: 0, experiments: [] });

    render(<ModelWorkflowStudio onNotify={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByText("TimesFM：已启用")).toBeTruthy();
    });
    expect(screen.getByRole("button", { name: "运行数据准备" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "运行模型训练" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "运行样本外回测" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "运行模型导出" })).toBeTruthy();

    fireEvent.click(screen.getByRole("tab", { name: /Qlib 量化研究/ }));

    await waitFor(() => {
      expect(screen.getByText("pyqlib：v0.9.6")).toBeTruthy();
    });
    expect(screen.getByRole("button", { name: "运行数据导出" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "运行因子评估" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "运行择时回测" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "运行盘前信号" })).toBeTruthy();
  });

  it("顺序执行 TimesFM 全部流程并自动传递上游 dataset_dir 与 run_id，且跳过已禁用节点", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    const prepareSpy = vi.spyOn(api, "prepareTimesfm").mockResolvedValue(MOCK_PREPARE_REPORT);
    const trainSpy = vi.spyOn(api, "trainTimesfm").mockResolvedValue(MOCK_TRAIN_REPORT);
    const backtestSpy = vi.spyOn(api, "backtestTimesfm").mockResolvedValue(MOCK_BACKTEST_REPORT);
    const exportSpy = vi.spyOn(api, "exportTimesfm").mockResolvedValue(MOCK_EXPORT_REPORT);
    const onNotify = vi.fn();

    render(<ModelWorkflowStudio onNotify={onNotify} />);
    await waitFor(() => expect(screen.getByText("TimesFM：已启用")).toBeTruthy());

    // 禁用「模型导出」节点，验证全流程自动跳过
    fireEvent.click(screen.getByRole("button", { name: "禁用模型导出" }));
    fireEvent.click(screen.getByRole("button", { name: /执行全部流程/ }));

    await waitFor(() => {
      expect(backtestSpy).toHaveBeenCalledTimes(1);
    });

    expect(prepareSpy).toHaveBeenCalledTimes(1);
    expect(trainSpy).toHaveBeenCalledWith(
      expect.objectContaining({ dataset_dir: "/tmp/data/timesfm/datasets/ds_001" })
    );
    expect(backtestSpy).toHaveBeenCalledWith(
      expect.objectContaining({ run_id: "run_tfm_001" })
    );
    expect(exportSpy).not.toHaveBeenCalled();
    expect(onNotify).toHaveBeenCalledWith("ok", "TimesFM 3.0 工作流执行完成");
  });

  it("Kronos 多周期工作流将本次数据集与实验传给后续节点", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    const kronosStatus: KronosStatusResponse = {
      kronos_enabled: true,
      predictor_backend: "kronos",
      active_model_dir: null,
      assets_ready: true,
      dataset_dir: "/data/kronos_datasets",
      experiment_dir: "/data/kronos_experiments",
      experiment_count: 1,
      latest_dataset: null,
    };
    vi.spyOn(api, "getKronosStatus").mockResolvedValue(kronosStatus);
    const listSpy = vi.spyOn(api, "listKronosExperiments").mockResolvedValue({ total: 0, experiments: [] });
    const dataset = "/data/kronos_datasets/current";
    const experiment: KronosExperimentRecord = {
      experiment_name: "多周期",
      run_id: "kr_latest",
      dataset_id: "kr_ds_001",
      dataset_dir: dataset,
      product_code: "SGE-Au99.99",
      freq: "day",
      train_mode: "calibration_only",
      context_length: 64,
      horizons: ["1d", "1w"],
      holdout_ratio: 0.2,
      holdout_start_at: "2026-09-01T00:00:00Z",
      holdout_end_at: "2026-11-01T00:00:00Z",
      oos_summary: {},
      finetune_summary: {
        enabled: false,
        epochs: 0,
        learning_rate: 0,
        sample_count: 0,
        best_val_loss: null,
        checkpoint_saved: false,
      },
      staging_dir: "/data/kronos_experiments/kr_latest",
      exported_model_dir: null,
      created_at: "2026-11-27T08:00:00Z",
    };
    const prepareReport: KronosPrepareReport = {
      manifest: {
        dataset_id: "kr_ds_001",
        dataset_dir: dataset,
        product_code: "SGE-Au99.99",
        freq: "day",
        kline_source: null,
        context_length: 64,
        stride: 1,
        horizons: ["1d", "1w"],
        horizon_steps: { "1d": 1, "1w": 5 },
        total_bars: 120,
        sample_counts: { "1d": 42, "1w": 38 },
        start_time: "2026-01-01T00:00:00Z",
        end_time: "2026-11-01T00:00:00Z",
        spread_pct: 0.002,
        buy_fee_rate: 0,
        sell_fee_rate: 0.004,
        created_at: "2026-11-27T08:00:00Z",
      },
      written_files: 3,
    };
    const trainReport: KronosTrainReport = {
      experiment,
      sample_counts: { "1d": 42 },
      walk_forward_folds: {},
      trained_model_info: null,
    };
    const backtestReport: KronosBacktestReport = {
      run_id: experiment.run_id,
      model_info: {},
      holdout_start_at: "2026-09-01T00:00:00Z",
      holdout_end_at: "2026-11-01T00:00:00Z",
      horizon_metrics: {},
      mapped_horizons: {},
      backtest_summary: null,
    };
    const exportReport: KronosExportReport = {
      run_id: experiment.run_id,
      output_model_dir: "/data/models/kronos/v1",
      checksum_path: "/data/models/kronos/v1/SHA256SUMS",
      files: {},
      model_info: {},
      verified: true,
    };
    const prepareSpy = vi.spyOn(api, "prepareKronos").mockResolvedValue(prepareReport);
    const trainSpy = vi.spyOn(api, "trainKronos").mockResolvedValue(trainReport);
    const backtestSpy = vi.spyOn(api, "backtestKronos").mockResolvedValue(backtestReport);
    const exportSpy = vi.spyOn(api, "exportKronos").mockResolvedValue(exportReport);

    render(<ModelWorkflowStudio onNotify={vi.fn()} />);
    fireEvent.click(screen.getByRole("tab", { name: "Kronos 多周期 K 线" }));
    await screen.findByText(/权重已就绪/);
    expect(listSpy).toHaveBeenCalledWith(20, expect.any(AbortSignal));
    fireEvent.click(screen.getByRole("button", { name: "执行全部流程" }));

    await waitFor(() => expect(exportSpy).toHaveBeenCalledTimes(1));
    expect(prepareSpy).toHaveBeenCalledWith({ product_code: "SGE-Au99.99", freq: "day", context_length: 64 });
    expect(trainSpy).toHaveBeenCalledWith(expect.objectContaining({ dataset_dir: dataset }));
    expect(backtestSpy).toHaveBeenCalledWith({
      edge_threshold: 0.001,
      exit_threshold: -0.005,
      use_lcb_gate: false,
      apply_news_risk: false,
      run_id: experiment.run_id,
      dataset_dir: dataset,
    });
    expect(exportSpy).toHaveBeenCalledWith({ run_id: experiment.run_id });
  });

  it("Kronos 节点参数非法或纯空格时在前端拦截执行并给出中文提示", async () => {
    expect(
      validateKronosNodeParams("prepare", {
        prepare: { product_code: "SGE-Au99.99", freq: "day", context_length: 12.5 },
        train: { train_mode: "calibration_only", n_splits: 3, holdout_ratio: 0.2 },
        backtest: { edge_threshold: 0.001, use_lcb_gate: true },
        export: {},
      })
    ).toBe("上下文窗口必须为 16 到 512 之间的整数");
    expect(
      validateKronosNodeParams("train", {
        prepare: { product_code: "SGE-Au99.99", freq: "day", context_length: 64 },
        train: { train_mode: "calibration_only", n_splits: 11, holdout_ratio: 0.2 },
        backtest: { edge_threshold: 0.001, use_lcb_gate: true },
        export: {},
      })
    ).toBe("滚动验证折数必须为 1 到 10 之间的整数");
    expect(
      validateKronosNodeParams("train", {
        prepare: { product_code: "SGE-Au99.99", freq: "day", context_length: 64 },
        train: { train_mode: "calibration_only", n_splits: 3, holdout_ratio: 0.5 },
        backtest: { edge_threshold: 0.001, use_lcb_gate: true },
        export: {},
      })
    ).toBe("样本外留出比例必须在 [0, 0.5) 范围内");
    expect(
      validateKronosNodeParams("backtest", {
        prepare: { product_code: "SGE-Au99.99", freq: "day", context_length: 64 },
        train: { train_mode: "calibration_only", n_splits: 3, holdout_ratio: 0.2 },
        backtest: { edge_threshold: undefined, use_lcb_gate: true },
        export: {},
      })
    ).toBe("开仓净收益门槛必须为有效数值");
    expect(
      validateKronosNodeParams("prepare", {
        prepare: { product_code: "SGE-Au99.99", freq: "day", context_length: 64, horizons: [] },
        train: { train_mode: "calibration_only", n_splits: 3, holdout_ratio: 0.2 },
        backtest: { edge_threshold: 0.001, use_lcb_gate: false },
        export: {},
      })
    ).toBe("请至少选择一个持仓周期");
    expect(
      validateKronosNodeParams("train", {
        prepare: { product_code: "SGE-Au99.99", freq: "day", context_length: 64 },
        train: { train_mode: "backbone_finetune", n_splits: 3, holdout_ratio: 0.2, finetune_epochs: 0 },
        backtest: { edge_threshold: 0.001, use_lcb_gate: false },
        export: {},
      })
    ).toBe("微调轮数必须为 1 到 20 之间的整数");
    expect(
      validateKronosNodeParams("train", {
        prepare: { product_code: "SGE-Au99.99", freq: "day", context_length: 64 },
        train: { train_mode: "backbone_finetune", n_splits: 3, holdout_ratio: 0.2, finetune_lr: 0 },
        backtest: { edge_threshold: 0.001, use_lcb_gate: false },
        export: {},
      })
    ).toBe("微调学习率必须为大于 0 的有效数值");
    expect(
      validateKronosNodeParams("export", {
        prepare: { product_code: "SGE-Au99.99", freq: "day", context_length: 64 },
        train: { train_mode: "calibration_only", n_splits: 3, holdout_ratio: 0.2 },
        backtest: { edge_threshold: 0.001, use_lcb_gate: true },
        export: { output_model_dir: "   " },
      })
    ).toBe("模型导出目录不能为空或纯空格");

    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    vi.spyOn(api, "getKronosStatus").mockResolvedValue({
      kronos_enabled: true,
      predictor_backend: "kronos",
      active_model_dir: null,
      assets_ready: true,
      dataset_dir: "/tmp/kronos/datasets",
      experiment_dir: "/tmp/kronos/experiments",
      experiment_count: 0,
      latest_dataset: null,
    });
    vi.spyOn(api, "listKronosExperiments").mockResolvedValue({ total: 0, experiments: [] });
    const prepareSpy = vi.spyOn(api, "prepareKronos");
    const trainSpy = vi.spyOn(api, "trainKronos");
    const onNotify = vi.fn();

    render(<ModelWorkflowStudio onNotify={onNotify} />);
    fireEvent.click(screen.getByRole("tab", { name: "Kronos 多周期 K 线" }));
    await screen.findByText(/权重已就绪/);

    const contextInput = screen.getByLabelText("上下文窗口（K 线根数）");
    fireEvent.change(contextInput, { target: { value: "8" } });
    expect((screen.getByRole("button", { name: /执行此节点/ }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "运行数据准备" }));
    expect(prepareSpy).not.toHaveBeenCalled();
    expect(onNotify).toHaveBeenCalledWith("error", "上下文窗口必须为 16 到 512 之间的整数");

    fireEvent.change(contextInput, { target: { value: "64" } });
    fireEvent.click(screen.getByText("模型训练"));
    const expNameInput = screen.getByLabelText("实验名称");
    fireEvent.change(expNameInput, { target: { value: "   " } });
    fireEvent.click(screen.getByRole("button", { name: "执行全部流程" }));
    expect(prepareSpy).not.toHaveBeenCalled();
    expect(trainSpy).not.toHaveBeenCalled();
    expect(onNotify).toHaveBeenCalledWith("error", "节点「模型训练」参数无效：实验名称不能为空或纯空格");
  });

  it("Kronos 切换标的/周期并修改数值参数后传递完整载荷，且正确渲染 backtest_summary 与芯片", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    vi.spyOn(api, "getKronosStatus").mockResolvedValue({
      kronos_enabled: true,
      predictor_backend: "kronos",
      active_model_dir: null,
      assets_ready: true,
      dataset_dir: "/data/kronos_datasets",
      experiment_dir: "/data/kronos_experiments",
      experiment_count: 0,
      latest_dataset: null,
    });
    vi.spyOn(api, "listKronosExperiments").mockResolvedValue({ total: 0, experiments: [] });

    const datasetDir = "/data/kronos_datasets/xau_m60";
    const backtestSummary: BacktestSummary = {
      product_code: "WG-XAUUSD",
      quote_count: 180,
      shadow_report: {
        initial_cash: 100000,
        final_equity: 104560,
        total_return_pct: 0.0456,
        annualized_return_pct: 0.18,
        max_drawdown_pct: 0.015,
        sharpe_ratio: 1.65,
        total_trades: 9,
        win_rate: 0.67,
        total_fees_cny: 18,
        summary: "ok",
      },
      baseline_report: {
        metrics: [],
        best_strategy: "DCA",
        summary: "ok",
      },
      excess_return_vs_buy_and_hold: 0.021,
      excess_return_vs_dca: 0.019,
    };
    const experiment: KronosExperimentRecord = {
      experiment_name: "gold_m60_exp",
      run_id: "kr_m60_001",
      dataset_id: "kr_ds_m60",
      dataset_dir: datasetDir,
      product_code: "WG-XAUUSD",
      freq: "m60",
      train_mode: "backbone_finetune",
      context_length: 128,
      horizons: ["1d", "1w"],
      holdout_ratio: 0.25,
      holdout_start_at: "2026-09-01T00:00:00Z",
      holdout_end_at: "2026-11-01T00:00:00Z",
      oos_summary: {},
      finetune_summary: {
        enabled: true,
        epochs: 2,
        learning_rate: 0.0001,
        sample_count: 60,
        best_val_loss: 0.012,
        checkpoint_saved: true,
      },
      staging_dir: "/data/kronos_experiments/kr_m60_001",
      exported_model_dir: null,
      created_at: "2026-11-27T08:00:00Z",
    };
    const prepareReport: KronosPrepareReport = {
      manifest: {
        dataset_id: "kr_ds_m60",
        dataset_dir: datasetDir,
        product_code: "WG-XAUUSD",
        freq: "m60",
        kline_source: null,
        context_length: 128,
        stride: 1,
        horizons: ["1d", "1w"],
        horizon_steps: { "1d": 24, "1w": 120 },
        total_bars: 240,
        sample_counts: { "1d": 60, "1w": 40 },
        start_time: "2026-01-01T00:00:00Z",
        end_time: "2026-11-01T00:00:00Z",
        spread_pct: 0.002,
        buy_fee_rate: 0,
        sell_fee_rate: 0.004,
        created_at: "2026-11-27T08:00:00Z",
      },
      written_files: 3,
    };
    const trainReport: KronosTrainReport = {
      experiment,
      sample_counts: { "1d": 60, "1w": 40 },
      walk_forward_folds: {},
      trained_model_info: null,
    };
    const backtestReport: KronosBacktestReport = {
      run_id: experiment.run_id,
      model_info: {},
      holdout_start_at: "2026-09-01T00:00:00Z",
      holdout_end_at: "2026-11-01T00:00:00Z",
      horizon_metrics: {},
      mapped_horizons: {},
      backtest_summary: backtestSummary,
    };
    const exportReport: KronosExportReport = {
      run_id: experiment.run_id,
      output_model_dir: "/data/models/kronos/custom",
      checksum_path: "/data/models/kronos/custom/SHA256SUMS",
      files: {},
      model_info: {},
      verified: true,
    };

    expect(extractNodeSummaryChips("kronos", "backtest", backtestReport)).toEqual([
      { label: "净收益 4.56%", tone: "cyan" },
    ]);
    expect(
      extractNodeSummaryChips("kronos", "backtest", { ...backtestReport, backtest_summary: null })
    ).toEqual([]);
    expect(
      extractNodeSummaryChips("kronos", "backtest", {
        ...backtestReport,
        backtest_summary: null,
        horizon_metrics: {
          "1d": {
            horizon: "1d",
            sample_count: 32,
            mae: 0.0085,
            directional_accuracy: 0.625,
            brier_score: 0.21,
            lcb_coverage: 0.88,
            ic: 0.123,
            rank_ic: 0.145,
            mean_predicted_return: 0.004,
            mean_actual_return: 0.003,
          },
        },
      })
    ).toEqual([
      { label: "MAE 0.85%", tone: "gold" },
      { label: "方向 62.5%", tone: "emerald" },
    ]);
    // 当存在主流程影子回测且包含 1w 指标时，优先对齐 1w、使用毛涨跌方向率并对负净收益标红
    expect(
      extractNodeSummaryChips("kronos", "backtest", {
        ...backtestReport,
        backtest_summary: {
          ...backtestSummary,
          shadow_report: { ...backtestSummary.shadow_report, total_return_pct: -0.0157 },
        },
        horizon_metrics: {
          "1d": {
            horizon: "1d",
            sample_count: 32,
            mae: 0.0102,
            directional_accuracy: 0.717,
            gross_directional_accuracy: 0.51,
            positive_pred_rate: 0.0,
            positive_actual_rate: 0.283,
            brier_score: 0.21,
            lcb_coverage: 0.88,
            ic: 0.01,
            rank_ic: 0.02,
            mean_predicted_return: -0.005,
            mean_actual_return: -0.0054,
          },
          "1w": {
            horizon: "1w",
            sample_count: 28,
            mae: 0.0215,
            directional_accuracy: 0.54,
            gross_directional_accuracy: 0.585,
            positive_pred_rate: 0.42,
            positive_actual_rate: 0.46,
            brier_score: 0.24,
            lcb_coverage: 0.9,
            ic: 0.08,
            rank_ic: 0.09,
            mean_predicted_return: -0.001,
            mean_actual_return: -0.003,
          },
        },
      })
    ).toEqual([
      { label: "MAE 2.15%", tone: "gold" },
      { label: "方向 58.5%", tone: "emerald" },
      { label: "净收益 -1.57%", tone: "rose" },
    ]);
    expect(extractNodeSummaryChips("kronos", "export", exportReport)).toEqual([
      { label: "校验通过", tone: "emerald" },
    ]);
    expect(
      extractNodeSummaryChips("kronos", "export", { ...exportReport, verified: false })
    ).toEqual([{ label: "校验未通过", tone: "rose" }]);

    const prepareSpy = vi.spyOn(api, "prepareKronos").mockResolvedValue(prepareReport);
    const trainSpy = vi.spyOn(api, "trainKronos").mockResolvedValue(trainReport);
    const backtestSpy = vi.spyOn(api, "backtestKronos").mockResolvedValue(backtestReport);
    const exportSpy = vi.spyOn(api, "exportKronos").mockResolvedValue(exportReport);
    const onNotify = vi.fn();

    render(<ModelWorkflowStudio onNotify={onNotify} />);
    fireEvent.click(screen.getByRole("tab", { name: "Kronos 多周期 K 线" }));
    await screen.findByText(/权重已就绪/);

    fireEvent.change(screen.getByLabelText("标的编码"), { target: { value: "WG-XAUUSD" } });
    fireEvent.change(screen.getByLabelText("K 线周期"), { target: { value: "m60" } });
    fireEvent.change(screen.getByLabelText("上下文窗口（K 线根数）"), { target: { value: "128" } });
    fireEvent.click(screen.getByRole("button", { name: "1m" }));

    fireEvent.click(screen.getByText("模型训练"));
    fireEvent.change(screen.getByLabelText("实验名称"), { target: { value: "  gold_m60_exp  " } });
    fireEvent.change(screen.getByLabelText("训练模式"), { target: { value: "backbone_finetune" } });
    fireEvent.change(screen.getByLabelText("滚动验证折数"), { target: { value: "4" } });
    fireEvent.change(screen.getByLabelText("留出比例"), { target: { value: "0.25" } });
    fireEvent.change(screen.getByLabelText("收益下界置信度"), { target: { value: "0.95" } });
    fireEvent.change(screen.getByLabelText("推理采样条数"), { target: { value: "12" } });
    fireEvent.change(screen.getByLabelText("随机种子"), { target: { value: "123" } });
    fireEvent.change(screen.getByLabelText("微调轮数"), { target: { value: "3" } });
    fireEvent.change(screen.getByLabelText("微调学习率"), { target: { value: "0.0002" } });
    fireEvent.change(screen.getByLabelText("微调批大小"), { target: { value: "8" } });
    fireEvent.change(screen.getByLabelText("微调权重衰减"), { target: { value: "0.02" } });
    fireEvent.change(screen.getByLabelText("梯度裁剪阈值"), { target: { value: "5" } });
    fireEvent.click(screen.getByLabelText("启用 LoRA 低秩微调"));
    fireEvent.change(screen.getByLabelText("LoRA 秩 (r)"), { target: { value: "16" } });
    fireEvent.change(screen.getByLabelText("LoRA 缩放系数 (alpha)"), { target: { value: "32" } });
    fireEvent.change(screen.getByLabelText("LoRA Dropout"), { target: { value: "0.1" } });

    fireEvent.click(screen.getByText("样本外回测"));
    fireEvent.change(screen.getByLabelText("开仓净收益门槛"), { target: { value: "0.0025" } });
    fireEvent.click(screen.getByLabelText("严格使用收益置信下界（LCB）门禁"));
    fireEvent.click(screen.getByLabelText("启用实时新闻风控拦截"));

    fireEvent.click(screen.getByText("模型导出"));
    fireEvent.change(screen.getByLabelText("模型目录（留空自动生成）"), {
      target: { value: "  /data/models/kronos/custom  " },
    });

    fireEvent.click(screen.getByRole("button", { name: "执行全部流程" }));
    await waitFor(() => expect(exportSpy).toHaveBeenCalledTimes(1));

    expect(prepareSpy).toHaveBeenCalledWith({
      product_code: "WG-XAUUSD",
      freq: "m60",
      context_length: 128,
      horizons: ["1d", "1w", "1m"],
    });
    expect(trainSpy).toHaveBeenCalledWith({
      dataset_dir: datasetDir,
      experiment_name: "gold_m60_exp",
      train_mode: "backbone_finetune",
      n_splits: 4,
      holdout_ratio: 0.25,
      confidence_level: 0.95,
      sample_count: 12,
      seed: 123,
      finetune_epochs: 3,
      finetune_lr: 0.0002,
      finetune_batch_size: 8,
      finetune_weight_decay: 0.02,
      finetune_grad_clip: 5,
      use_lora: true,
      lora_rank: 16,
      lora_alpha: 32,
      lora_dropout: 0.1,
    });
    expect(backtestSpy).toHaveBeenCalledWith({
      edge_threshold: 0.0025,
      exit_threshold: -0.005,
      use_lcb_gate: true,
      apply_news_risk: true,
      run_id: experiment.run_id,
      dataset_dir: datasetDir,
    });
    expect(exportSpy).toHaveBeenCalledWith({
      run_id: experiment.run_id,
      output_model_dir: "/data/models/kronos/custom",
    });
    expect(onNotify).toHaveBeenCalledWith("ok", "Kronos 工作流执行完成");

    expect(screen.getByText("240 K线")).toBeTruthy();
    expect(screen.getByText("m60")).toBeTruthy();
    expect(screen.getByText("100 样本")).toBeTruthy();
    expect(screen.getByText("净收益 4.56%")).toBeTruthy();
    expect(screen.getByText("校验通过")).toBeTruthy();

    fireEvent.click(screen.getByText("样本外回测"));
    expect(screen.getByText(/主流程影子净收益 4\.56% · 成交 9 笔/)).toBeTruthy();
  });

  it("Kronos 缺少前置依赖或上游节点失败时中止后续执行并展示错误提示", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    vi.spyOn(api, "getKronosStatus").mockResolvedValue({
      kronos_enabled: true,
      predictor_backend: "kronos",
      active_model_dir: null,
      assets_ready: true,
      dataset_dir: "/data/kronos_datasets",
      experiment_dir: "/data/kronos_experiments",
      experiment_count: 0,
      latest_dataset: null,
    });
    vi.spyOn(api, "listKronosExperiments").mockResolvedValue({ total: 0, experiments: [] });

    const prepareSpy = vi.spyOn(api, "prepareKronos").mockResolvedValue({
      manifest: {
        dataset_id: "kr_ds_err",
        dataset_dir: "/data/kronos_datasets/err",
        product_code: "SGE-Au99.99",
        freq: "day",
        kline_source: null,
        context_length: 64,
        stride: 1,
        horizons: ["1d"],
        horizon_steps: { "1d": 1 },
        total_bars: 100,
        sample_counts: { "1d": 30 },
        start_time: "2026-01-01T00:00:00Z",
        end_time: "2026-11-01T00:00:00Z",
        spread_pct: 0.002,
        buy_fee_rate: 0,
        sell_fee_rate: 0.004,
        created_at: "2026-11-27T08:00:00Z",
      },
      written_files: 2,
    });
    const trainSpy = vi.spyOn(api, "trainKronos").mockRejectedValue(new Error("Kronos 训练任务冲突"));
    const backtestSpy = vi.spyOn(api, "backtestKronos");
    const exportSpy = vi.spyOn(api, "exportKronos");
    const onNotify = vi.fn();

    render(<ModelWorkflowStudio onNotify={onNotify} />);
    fireEvent.click(screen.getByRole("tab", { name: "Kronos 多周期 K 线" }));
    await screen.findByText(/权重已就绪/);

    fireEvent.click(screen.getByText("模型训练"));
    fireEvent.click(screen.getByRole("button", { name: /执行此节点/ }));
    await waitFor(() => {
      expect(onNotify).toHaveBeenCalledWith("error", "请先准备数据集或载入历史实验");
    });
    expect((await screen.findByRole("alert")).textContent).toContain("请先准备数据集或载入历史实验");
    expect(trainSpy).not.toHaveBeenCalled();

    fireEvent.click(screen.getByText("样本外回测"));
    fireEvent.click(screen.getByRole("button", { name: /执行此节点/ }));
    await waitFor(() => {
      expect(onNotify).toHaveBeenCalledWith("error", "请先训练模型或载入历史实验");
    });
    expect(backtestSpy).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "执行全部流程" }));
    await waitFor(() => {
      expect(onNotify).toHaveBeenCalledWith("error", "Kronos 训练任务冲突");
    });
    expect(prepareSpy).toHaveBeenCalledTimes(1);
    expect(trainSpy).toHaveBeenCalledTimes(1);
    expect(backtestSpy).not.toHaveBeenCalled();
    expect(exportSpy).not.toHaveBeenCalled();

    expect((await screen.findByRole("alert")).textContent).toContain("Kronos 训练任务冲突");
  });

  it("Kronos 载入历史实验后自动切换回测节点并带入 run_id 与 dataset_dir 执行下游", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    vi.spyOn(api, "getKronosStatus").mockResolvedValue({
      kronos_enabled: true,
      predictor_backend: "kronos",
      active_model_dir: null,
      assets_ready: true,
      dataset_dir: "/data/kronos_datasets",
      experiment_dir: "/data/kronos_experiments",
      experiment_count: 1,
      latest_dataset: null,
    });
    const historyExp: KronosExperimentRecord = {
      experiment_name: "hist_daily_exp",
      run_id: "kr_hist_001",
      dataset_id: "kr_ds_hist",
      dataset_dir: "/data/kronos_datasets/hist_001",
      product_code: "SGE-Au99.99",
      freq: "day",
      train_mode: "calibration_only",
      context_length: 64,
      horizons: ["1d"],
      holdout_ratio: 0.2,
      holdout_start_at: "2026-09-01T00:00:00Z",
      holdout_end_at: "2026-11-01T00:00:00Z",
      oos_summary: {},
      finetune_summary: {
        enabled: false,
        epochs: 0,
        learning_rate: 0,
        sample_count: 0,
        best_val_loss: null,
        checkpoint_saved: false,
      },
      staging_dir: "/data/kronos_experiments/kr_hist_001",
      exported_model_dir: null,
      created_at: "2026-11-26T08:00:00Z",
    };
    vi.spyOn(api, "listKronosExperiments").mockResolvedValue({
      total: 1,
      experiments: [historyExp],
    });
    const backtestSpy = vi.spyOn(api, "backtestKronos").mockResolvedValue({
      run_id: historyExp.run_id,
      model_info: {},
      holdout_start_at: "2026-09-01T00:00:00Z",
      holdout_end_at: "2026-11-01T00:00:00Z",
      horizon_metrics: {},
      mapped_horizons: {},
      backtest_summary: {
        product_code: "SGE-Au99.99",
        quote_count: 120,
        shadow_report: {
          initial_cash: 100000,
          final_equity: 98750,
          total_return_pct: -0.0125,
          annualized_return_pct: -0.05,
          max_drawdown_pct: 0.025,
          sharpe_ratio: -0.4,
          total_trades: 4,
          win_rate: 0.25,
          total_fees_cny: 12,
          summary: "ok",
        },
        baseline_report: {
          metrics: [],
          best_strategy: "DCA",
          summary: "ok",
        },
        excess_return_vs_buy_and_hold: -0.01,
        excess_return_vs_dca: -0.008,
      },
    });
    const exportSpy = vi.spyOn(api, "exportKronos").mockResolvedValue({
      run_id: historyExp.run_id,
      output_model_dir: "/data/models/kronos/hist_v1",
      checksum_path: "/data/models/kronos/hist_v1/SHA256SUMS",
      files: {},
      model_info: {},
      verified: true,
    });

    render(<ModelWorkflowStudio onNotify={vi.fn()} />);
    fireEvent.click(screen.getByRole("tab", { name: "Kronos 多周期 K 线" }));
    await screen.findByText("实验 1");

    fireEvent.click(screen.getByRole("button", { name: /历史实验记录（Kronos）/ }));
    fireEvent.click(screen.getByRole("button", { name: /载入下游/ }));
    expect(screen.getByText(/继承实验/)).toBeTruthy();
    expect(screen.getByLabelText("开仓净收益门槛")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /执行此节点/ }));
    await waitFor(() => expect(backtestSpy).toHaveBeenCalledTimes(1));
    expect(backtestSpy).toHaveBeenCalledWith({
      edge_threshold: 0.001,
      exit_threshold: -0.005,
      use_lcb_gate: false,
      apply_news_risk: false,
      run_id: "kr_hist_001",
      dataset_dir: "/data/kronos_datasets/hist_001",
    });
    expect(await screen.findByText("净收益 -1.25%")).toBeTruthy();
    expect(await screen.findByText(/主流程影子净收益 -1\.25% · 成交 4 笔/)).toBeTruthy();

    fireEvent.click(screen.getByText("模型导出"));
    fireEvent.click(screen.getByRole("button", { name: /执行此节点/ }));
    await waitFor(() => expect(exportSpy).toHaveBeenCalledTimes(1));
    expect(exportSpy).toHaveBeenCalledWith({ run_id: "kr_hist_001" });
  });

  it("上游节点报错时立即中止后续节点执行并展示错误提示", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    vi.spyOn(api, "prepareTimesfm").mockRejectedValue(new Error("当前已有 TimesFM 任务正在运行"));
    const trainSpy = vi.spyOn(api, "trainTimesfm");
    const onNotify = vi.fn();

    render(<ModelWorkflowStudio onNotify={onNotify} />);
    await waitFor(() => expect(screen.getByText("TimesFM：已启用")).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: /执行全部流程/ }));

    await waitFor(() => {
      expect(onNotify).toHaveBeenCalledWith("error", "当前已有 TimesFM 任务正在运行");
    });
    expect(trainSpy).not.toHaveBeenCalled();
  });

  it("历史实验记录点击载入下游后正确回填 run_id", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({
      total: 1,
      experiments: [MOCK_TRAIN_REPORT.experiment],
    });
    const backtestSpy = vi.spyOn(api, "backtestTimesfm").mockResolvedValue(MOCK_BACKTEST_REPORT);
    const onNotify = vi.fn();

    render(<ModelWorkflowStudio onNotify={onNotify} />);
    await waitFor(() => expect(screen.getByText("TimesFM：已启用")).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: /历史实验记录/ }));
    fireEvent.click(screen.getByRole("button", { name: /载入下游/ }));

    expect(onNotify).toHaveBeenCalledWith("ok", "已将实验 run_tfm_001 载入回测与导出节点");

    fireEvent.click(screen.getByRole("button", { name: "运行样本外回测" }));
    await waitFor(() => {
      expect(backtestSpy).toHaveBeenCalledWith(
        expect.objectContaining({ run_id: "run_tfm_001" })
      );
    });
  });

  it("Qlib 导出频率正确映射 kline_interval，且全流程自动传递 provider_uri 与 model_dir", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    vi.spyOn(api, "getQlibStatus").mockResolvedValue(MOCK_QLIB_STATUS);
    vi.spyOn(api, "listQlibExperiments").mockResolvedValue({ total: 0, experiments: [] });

    const mockExport: QlibExportReport = {
      manifest: {
        source_type: "local_sqlite",
        provider_uri: "/tmp/data/qlib_run_1",
        source_mode: "kline",
        freq: "1h",
        instruments: ["SGE-Au99.99"],
        fields: ["close"],
        calendar_count: 200,
        start_time: "2026-01-01T00:00:00Z",
        end_time: "2026-10-01T00:00:00Z",
        spread_pct: 0.002,
        buy_fee_rate: 0.0,
        sell_fee_rate: 0.0003,
        exported_at: "2026-11-27T08:00:00Z",
      },
      written_files: 6,
      skipped_instruments: [],
    };
    const mockFactors: QlibFactorEvaluateReport = {
      source_type: "local_sqlite",
      provider_uri: "/tmp/data/qlib_run_1",
      instruments: ["SGE-Au99.99"],
      freq: "day",
      horizon: "1d",
      factor_preset: "au9999_timing",
      metrics: [
        {
          factor_name: "roc_5",
          description: "5 日动量变化率",
          expression: "Ref($close, 5) / $close - 1",
          sample_count: 180,
          coverage_ratio: 0.98,
          ic: 0.0412,
          rank_ic: 0.0523,
          icir: 0.85,
        },
      ],
    };
    const mockTrain: QlibTrainReport = {
      experiment: {
        experiment_name: "gold_qlib_research",
        run_id: "qlib_run_01",
        source_type: "local_sqlite",
        provider_uri: "/tmp/data/qlib_run_1",
        instruments: ["SGE-Au99.99"],
        freq: "day",
        model_type: "lgb",
        factor_preset: "au9999_timing",
        horizons: ["1d"],
        oos_summary: {},
        serving_compatible: true,
        model_output_dir: "/tmp/data/models/qlib/v1",
        qlib_recorder_id: null,
        created_at: "2026-11-27T08:05:00Z",
      },
      sample_counts: { "1d": 120 },
      walk_forward_folds: {},
      trained_model_info: null,
    };
    const mockBacktest: QlibBacktestReport = {
      instrument: "SGE-Au99.99",
      provider_uri: "/tmp/data/qlib_run_1",
      freq: "day",
      horizon: "1d",
      factor_preset: "au9999_timing",
      window_mode: "rolling",
      summary: {
        initial_cash: 100000,
        total_return: 0.12,
        benchmark_return: 0.08,
        excess_return: 0.04,
        annual_return: 0.12,
        sharpe_ratio: 1.5,
        calmar_ratio: 4.0,
        max_drawdown: 0.03,
        win_rate: 0.6,
        trade_count: 4,
        round_trip_count: 2,
        total_fees: 20,
        final_equity: 112000,
        bars_evaluated: 100,
      },
      walk_forward_folds: [],
      trades: [],
      equity_curve: [],
    };
    const mockSignal: QlibSignalResponse = {
      signal: {
        signal_id: "qsig_01",
        instrument: "SGE-Au99.99",
        as_of: "2026-11-27T00:00:00Z",
        horizon: "1d",
        predicted_return: 0.005,
        net_return_lcb: 0.002,
        win_probability: 0.65,
        action: "BUY",
        buy_thresh: 0.001,
        sell_thresh: -0.0005,
        latest_close: 610.0,
        model_dir: "/tmp/data/models/qlib/v1",
        alert_id: null,
        feature_snapshot: {},
        created_at: "2026-11-27T08:10:00Z",
      },
    };

    const exportSpy = vi.spyOn(api, "exportQlib").mockResolvedValue(mockExport);
    const factorsSpy = vi.spyOn(api, "evaluateQlibFactors").mockResolvedValue(mockFactors);
    const trainSpy = vi.spyOn(api, "trainQlib").mockResolvedValue(mockTrain);
    const backtestSpy = vi.spyOn(api, "backtestQlib").mockResolvedValue(mockBacktest);
    const signalSpy = vi.spyOn(api, "generateQlibSignal").mockResolvedValue(mockSignal);
    const onNotify = vi.fn();

    render(<ModelWorkflowStudio onNotify={onNotify} />);
    await waitFor(() => expect(screen.getByText("TimesFM：已启用")).toBeTruthy());

    fireEvent.click(screen.getByRole("tab", { name: /Qlib 量化研究/ }));
    await waitFor(() => expect(screen.getByText("pyqlib：v0.9.6")).toBeTruthy());

    expect((screen.getByLabelText("标的代码") as HTMLSelectElement).value).toBe("WG-XAUUSD");
    expect((screen.getByLabelText("K 线周期") as HTMLSelectElement).value).toBe("1h");
    exportSpy.mockResolvedValueOnce({
      ...mockExport,
      manifest: { ...mockExport.manifest, instruments: ["WG-XAUUSD"] },
    });
    fireEvent.click(screen.getByRole("button", { name: /执行全部流程/ }));
    await waitFor(() => expect(onNotify).toHaveBeenCalledWith("ok", "Qlib 工作流执行完成"));
    expect(exportSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({ instruments: ["WG-XAUUSD"], freq: "1h", kline_interval: "m60" })
    );
    expect(factorsSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({ freq: "1h", horizon: "1d", factor_preset: "alpha158_lite", label_mode: "gross" })
    );
    expect(trainSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({ freq: "1h", horizons: ["1d"], model_type: "linear", train_window_bars: 240, step_bars: 10 })
    );
    expect(backtestSpy).toHaveBeenLastCalledWith(expect.objectContaining({
      instrument: "WG-XAUUSD", horizon: "1d", model_type: "linear", train_window_bars: 240, step_bars: 10,
      buy_thresh: 0, sell_thresh: -0.01, use_lcb_gate: true, spread_pct: 0.002, open_cost: 0.0003, close_cost: 0.0003,
    }));
    expect(signalSpy).not.toHaveBeenCalled();

    // Au99.99 小时频工作流继续将训练产物传给信号节点。
    fireEvent.click(screen.getByText("数据导出"));
    fireEvent.click(screen.getByRole("tab", { name: "参数配置" }));
    fireEvent.change(screen.getByLabelText("标的代码"), { target: { value: "SGE-Au99.99" } });
    fireEvent.click(screen.getByRole("button", { name: /执行全部流程/ }));

    await waitFor(() => expect(signalSpy).toHaveBeenCalledTimes(1));
    expect(exportSpy).toHaveBeenCalledWith(expect.objectContaining({ freq: "1h", kline_interval: "m60" }));
    expect(factorsSpy).toHaveBeenCalledWith(expect.objectContaining({ provider_uri: "/tmp/data/qlib_run_1", freq: "1h" }));
    expect(trainSpy).toHaveBeenCalledWith(expect.objectContaining({ provider_uri: "/tmp/data/qlib_run_1", freq: "1h" }));
    expect(backtestSpy).toHaveBeenCalledWith(expect.objectContaining({ provider_uri: "/tmp/data/qlib_run_1", freq: "1h" }));
    expect(signalSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        provider_uri: "/tmp/data/qlib_run_1",
        model_dir: "/tmp/data/models/qlib/v1",
        freq: "1h",
      })
    );

    // 切换至因子评估节点，验证因子展示为「中文描述（代码）」格式且表头含解释提示
    fireEvent.click(screen.getByText("因子评估"));
    expect(screen.getByText("5 日动量变化率")).toBeTruthy();
    expect(screen.getByText("（roc_5）")).toBeTruthy();
    expect(screen.getByLabelText("因子说明")).toBeTruthy();
    expect(screen.getByLabelText("IC说明")).toBeTruthy();
    expect(screen.getByLabelText("RankIC说明")).toBeTruthy();
    expect(screen.getByLabelText("覆盖率说明")).toBeTruthy();

    exportSpy.mockResolvedValueOnce({
      ...mockExport,
      manifest: { ...mockExport.manifest, freq: "1min", instruments: ["WG-XAUUSD"] },
    });
    backtestSpy.mockResolvedValueOnce({
      ...mockBacktest,
      instrument: "WG-XAUUSD",
      freq: "1min",
      horizon: "1d",
      currency: "USD",
      quantity_unit: "oz",
    });
    onNotify.mockClear();
    fireEvent.click(screen.getByText("数据导出"));
    fireEvent.click(screen.getByRole("tab", { name: "参数配置" }));
    fireEvent.change(screen.getByLabelText("K 线周期"), { target: { value: "1min" } });
    fireEvent.click(screen.getByRole("button", { name: /执行全部流程/ }));
    await waitFor(() => expect(onNotify).toHaveBeenCalledWith("ok", "Qlib 工作流执行完成"));
    expect(exportSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({ instruments: ["WG-XAUUSD"], freq: "1min", kline_interval: "m1" })
    );
    expect(trainSpy).toHaveBeenLastCalledWith(expect.objectContaining({
      freq: "1min", horizons: ["1d"], factor_preset: "alpha158_lite", num_boost_round: 30,
      train_window_bars: 5000, step_bars: 480,
    }));
    expect(backtestSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({ instrument: "WG-XAUUSD", freq: "1min", horizon: "1d", trade_unit_grams: 1, buy_thresh: 0.01, sell_thresh: -0.01, use_lcb_gate: false })
    );
    expect(signalSpy).toHaveBeenCalledTimes(1);
  });

  it.each([
    ["5min", "4h", "linear", 80, 480, 96, 0.005, -0.01],
    ["15min", "1h", "lgb", 80, 480, 32, 0, -0.005],
    ["30min", "1d", "lgb", 30, 240, 16, 0, -0.01],
  ] as const)("XAUUSD %s 同步采用网格选参结果", (freq, horizon, model, rounds, window, step, buy, sell) => {
    const params = applyQlibResearchPreset(createInitialQlibParams(), freq, "WG-XAUUSD");
    const modelParams = { freq, model_type: model, num_boost_round: rounds, train_window_bars: window, step_bars: step };
    expect(params.factors).toMatchObject({ freq, horizon });
    expect(params.train).toMatchObject({ ...modelParams, horizons: [horizon] });
    expect(params.backtest).toMatchObject({
      ...modelParams, horizon, buy_thresh: buy, sell_thresh: sell, use_lcb_gate: false,
    });
  });

  it("载入未导出模型的 Qlib 历史实验时清除旧 model_dir，且元数据失败时展示错误提示", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockRejectedValue(new Error("后端不可达"));
    vi.spyOn(api, "listTimesfmExperiments").mockRejectedValue(new Error("后端不可达"));

    const expWithModel: QlibExperimentRecord = {
      experiment_name: "exp_a",
      run_id: "qlib_a",
      source_type: "local_sqlite",
      provider_uri: "/tmp/qlib_a",
      instruments: ["SGE-Au99.99"],
      freq: "day",
      model_type: "lgb",
      factor_preset: "au9999_timing",
      horizons: ["1d"],
      oos_summary: {},
      serving_compatible: true,
      model_output_dir: "/tmp/models/a",
      qlib_recorder_id: null,
      created_at: "2026-11-27T08:00:00Z",
    };
    const expWithoutModel: QlibExperimentRecord = {
      ...expWithModel,
      experiment_name: "exp_b",
      run_id: "qlib_b",
      provider_uri: "/tmp/qlib_b",
      model_output_dir: null,
    };
    vi.spyOn(api, "getQlibStatus").mockResolvedValue(MOCK_QLIB_STATUS);
    vi.spyOn(api, "listQlibExperiments").mockResolvedValue({
      total: 2,
      experiments: [expWithModel, expWithoutModel],
    });
    const signalSpy = vi.spyOn(api, "generateQlibSignal").mockResolvedValue({
      signal: {
        signal_id: "qsig_02",
        instrument: "SGE-Au99.99",
        as_of: "2026-11-27T00:00:00Z",
        horizon: "1d",
        predicted_return: 0.0,
        net_return_lcb: 0.0,
        win_probability: 0.5,
        action: "HOLD",
        buy_thresh: 0.001,
        sell_thresh: -0.0005,
        latest_close: 600.0,
        model_dir: "",
        alert_id: null,
        feature_snapshot: {},
        created_at: "2026-11-27T08:10:00Z",
      },
    });
    const onNotify = vi.fn();

    render(<ModelWorkflowStudio onNotify={onNotify} />);
    await waitFor(() => {
      expect(screen.getByText("TimesFM：状态获取失败")).toBeTruthy();
      expect(screen.getByText(/运行时状态刷新失败：后端不可达/)).toBeTruthy();
    });

    fireEvent.click(screen.getByRole("tab", { name: /Qlib 量化研究/ }));
    await waitFor(() => expect(screen.getByText("pyqlib：v0.9.6")).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: /历史实验记录/ }));
    const loadButtons = screen.getAllByRole("button", { name: /载入下游/ });
    // 先载入有模型的实验 A，再载入无模型的实验 B
    fireEvent.click(loadButtons[0]);
    fireEvent.click(loadButtons[1]);

    fireEvent.click(screen.getByRole("button", { name: "运行盘前信号" }));
    await waitFor(() => expect(signalSpy).toHaveBeenCalledTimes(1));
    expect(signalSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        provider_uri: "/tmp/qlib_b",
        model_dir: undefined,
      })
    );
  });

  it.each([
    ["1min", "lgb", "1d"],
    ["5min", "linear", "4h"],
    ["15min", "lgb", "1h"],
    ["30min", "lgb", "1d"],
  ] as const)(
    "载入 %s 历史 Qlib 实验后正确回填 factors/backtest/signal 频率并同步 model_type=%s",
    async (freq, modelType, horizon) => {
      vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
      vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
      vi.spyOn(api, "getQlibStatus").mockResolvedValue(MOCK_QLIB_STATUS);

      const minuteExp: QlibExperimentRecord = {
        experiment_name: `exp_${freq}`,
        run_id: `qlib_${freq}`,
        source_type: "local_sqlite",
        provider_uri: `/tmp/qlib_${freq}`,
        instruments: ["WG-XAUUSD"],
        freq,
        model_type: modelType,
        factor_preset: "alpha158_lite",
        horizons: [horizon],
        oos_summary: {},
        serving_compatible: true,
        model_output_dir: `/tmp/models/${freq}`,
        qlib_recorder_id: null,
        created_at: "2026-11-27T08:00:00Z",
      };
      // 同时提供一个反向 model_type 的日频实验，验证多次载入能来回切换 backtest.model_type
      const oppositeModelType = modelType === "lgb" ? "linear" : "lgb";
      const dayExp: QlibExperimentRecord = {
        ...minuteExp,
        experiment_name: "exp_day",
        run_id: "qlib_day",
        provider_uri: "/tmp/qlib_day",
        instruments: ["SGE-Au99.99"],
        freq: "day",
        model_type: oppositeModelType,
        factor_preset: "au9999_timing",
        horizons: ["1d"],
        model_output_dir: "/tmp/models/day",
      };

      vi.spyOn(api, "listQlibExperiments").mockResolvedValue({
        total: 2,
        experiments: [minuteExp, dayExp],
      });
      const factorsSpy = vi.spyOn(api, "evaluateQlibFactors").mockResolvedValue({
        source_type: "local_sqlite",
        provider_uri: minuteExp.provider_uri,
        instruments: ["WG-XAUUSD"],
        freq,
        horizon,
        factor_preset: "alpha158_lite",
        metrics: [],
      });
      const backtestSpy = vi.spyOn(api, "backtestQlib").mockResolvedValue({
        instrument: "WG-XAUUSD",
        provider_uri: minuteExp.provider_uri,
        freq,
        horizon,
        factor_preset: "alpha158_lite",
        window_mode: "rolling",
        summary: {
          initial_cash: 100000,
          total_return: 0.05,
          benchmark_return: 0.02,
          excess_return: 0.03,
          annual_return: 0.05,
          sharpe_ratio: 1.2,
          calmar_ratio: 2.0,
          max_drawdown: 0.02,
          win_rate: 0.55,
          trade_count: 2,
          round_trip_count: 1,
          total_fees: 5,
          final_equity: 105000,
          bars_evaluated: 50,
        },
        walk_forward_folds: [],
        trades: [],
        equity_curve: [],
      });
      const signalSpy = vi.spyOn(api, "generateQlibSignal").mockResolvedValue({
        signal: {
          signal_id: `qsig_${freq}`,
          instrument: "WG-XAUUSD",
          as_of: "2026-11-27T00:00:00Z",
          horizon,
          predicted_return: 0.002,
          net_return_lcb: 0.001,
          win_probability: 0.6,
          action: "HOLD",
          buy_thresh: 0.005,
          sell_thresh: -0.005,
          latest_close: 2650,
          model_dir: `/tmp/models/${freq}`,
          alert_id: null,
          feature_snapshot: {},
          created_at: "2026-11-27T08:10:00Z",
        },
      });
      const onNotify = vi.fn();

      render(<ModelWorkflowStudio onNotify={onNotify} />);
      await waitFor(() => expect(screen.getByText("TimesFM：已启用")).toBeTruthy());

      fireEvent.click(screen.getByRole("tab", { name: /Qlib 量化研究/ }));
      await waitFor(() => expect(screen.getByText("pyqlib：v0.9.6")).toBeTruthy());

      fireEvent.click(screen.getByRole("button", { name: /历史实验记录/ }));
      const loadButtons = screen.getAllByRole("button", { name: /载入下游/ });
      // 先载入反向 model_type 的日频实验，再载入目标分钟频实验
      fireEvent.click(loadButtons[1]);
      fireEvent.click(loadButtons[0]);

      fireEvent.click(screen.getByRole("button", { name: "运行因子评估" }));
      await waitFor(() => expect(onNotify).toHaveBeenCalledWith("ok", "节点「因子评估」执行完成"));
      expect(factorsSpy).toHaveBeenLastCalledWith(
        expect.objectContaining({
          provider_uri: `/tmp/qlib_${freq}`,
          freq,
          horizon,
          factor_preset: "alpha158_lite",
        })
      );

      fireEvent.click(screen.getByRole("button", { name: "运行择时回测" }));
      await waitFor(() => expect(onNotify).toHaveBeenCalledWith("ok", "节点「择时回测」执行完成"));
      expect(backtestSpy).toHaveBeenLastCalledWith(
        expect.objectContaining({
          provider_uri: `/tmp/qlib_${freq}`,
          instrument: "WG-XAUUSD",
          freq,
          model_type: modelType,
          horizon,
          factor_preset: "alpha158_lite",
        })
      );

      fireEvent.click(screen.getByRole("button", { name: "运行盘前信号" }));
      await waitFor(() => expect(onNotify).toHaveBeenCalledWith("ok", "节点「盘前信号」执行完成"));
      expect(signalSpy).toHaveBeenLastCalledWith(
        expect.objectContaining({
          provider_uri: `/tmp/qlib_${freq}`,
          model_dir: `/tmp/models/${freq}`,
          instrument: "WG-XAUUSD",
          freq,
          horizon,
        })
      );
    }
  );

  it("表单校验非法参数时禁用执行按钮并提示错误", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    vi.spyOn(api, "getQlibStatus").mockResolvedValue(MOCK_QLIB_STATUS);
    vi.spyOn(api, "listQlibExperiments").mockResolvedValue({ total: 0, experiments: [] });

    render(<ModelWorkflowStudio onNotify={vi.fn()} />);
    await waitFor(() => expect(screen.getByText("TimesFM：已启用")).toBeTruthy());

    fireEvent.click(screen.getByRole("tab", { name: /Qlib 量化研究/ }));
    await waitFor(() => expect(screen.getByText("pyqlib：v0.9.6")).toBeTruthy());

    // 选中择时回测节点，设置开仓阈值 < 平仓阈值
    fireEvent.click(screen.getByText("择时回测"));
    fireEvent.change(screen.getByLabelText("开仓阈值"), { target: { value: "-0.02" } });

    expect(screen.getByText("开仓阈值不得低于平仓阈值")).toBeTruthy();
    const runBtn = screen.getByRole("button", { name: /执行此节点/ }) as HTMLButtonElement;
    expect(runBtn.disabled).toBe(true);
  });

  it("TimesFM holdout_ratio 为 0 且未填 run_id 时拦截样本外回测，填写 run_id 后放行", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });

    render(<ModelWorkflowStudio onNotify={vi.fn()} />);
    await waitFor(() => expect(screen.getByText("TimesFM：已启用")).toBeTruthy());

    // 将训练节点的样本外留出比例设为 0
    fireEvent.click(screen.getByText("模型训练"));
    fireEvent.change(screen.getByLabelText("样本外留出比例"), { target: { value: "0" } });

    // 切换至样本外回测节点：未填 run_id 时应拦截并禁用执行按钮
    fireEvent.click(screen.getByText("样本外回测"));
    expect(
      screen.getByText("样本外留出比例为 0 时无留出区间可供回测，请将训练节点的样本外留出比例设为大于 0")
    ).toBeTruthy();
    const runBtn = screen.getByRole("button", { name: /执行此节点/ }) as HTMLButtonElement;
    expect(runBtn.disabled).toBe(true);

    // 指定已有历史实验 run_id 后解除拦截
    fireEvent.change(screen.getByLabelText(/实验批次号（留空继承上游）/), {
      target: { value: "run_tfm_001" },
    });
    expect(
      screen.queryByText("样本外留出比例为 0 时无留出区间可供回测，请将训练节点的样本外留出比例设为大于 0")
    ).toBeNull();
    expect(runBtn.disabled).toBe(false);
  });

  it("切换至 LightGBM PIT 工作流展示 4 个节点并顺序传递 samples_path", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    vi.spyOn(api, "getModelStatus").mockResolvedValue({
      predictor: { model_version: "lightgbm_v1", is_calibrated: true },
      timesfm: { enabled: false },
      news_llm: { enabled: false, model: "gpt-4o-mini", framework: "pydantic-ai" },
    } as ModelStatusResponse);

    const samplesReport: LightGBMSamplesReport = {
      product_code: "CMBC-JCJ",
      source_mode: "reference",
      horizons: ["1d", "1w"],
      sample_counts: { "1d": 240, "1w": 180 },
      samples_output_path: "/tmp/data/exports/lightgbm_samples.jsonl",
    };
    const validateReport: LightGBMValidateReport = {
      product_code: "CMBC-JCJ",
      source_mode: "jsonl",
      horizons: ["1d", "1w"],
      sample_counts: { "1d": 240, "1w": 180 },
      samples_path: "/tmp/data/exports/lightgbm_samples.jsonl",
      walk_forward_folds: {
        "1d": [
          {
            fold_index: 1,
            train_count: 150,
            test_count: 45,
            test_start_at: "2026-08-01T00:00:00Z",
            test_end_at: "2026-09-15T00:00:00Z",
            mae: 0.004,
            directional_accuracy: 0.62,
            brier_score: 0.21,
            mean_predicted_return: 0.002,
            mean_actual_return: 0.0025,
            lcb_coverage: 0.91,
          },
        ],
      },
      oos_summary: {},
    };
    const trainReport: LightGBMTrainReport = {
      product_code: "CMBC-JCJ",
      source_mode: "jsonl",
      horizons: ["1d", "1w"],
      sample_counts: { "1d": 240, "1w": 180 },
      samples_path: "/tmp/data/exports/lightgbm_samples.jsonl",
      model_output_dir: "/tmp/data/models/lightgbm/v1",
      trained_model_info: { model_version: "lightgbm_v1", is_calibrated: true },
    };
    const backtestReport: BacktestSummary = {
      product_code: "GOLD_ACCUMULATION",
      quote_count: 200,
      shadow_report: {
        initial_cash: 100000,
        final_equity: 103200,
        total_return_pct: 0.032,
        annualized_return_pct: 0.12,
        max_drawdown_pct: 0.012,
        sharpe_ratio: 1.4,
        total_trades: 6,
        win_rate: 0.67,
        total_fees_cny: 24,
        summary: "ok",
      },
      baseline_report: {
        metrics: [
          {
            strategy_name: "DCA",
            final_equity: 101500,
            total_return_pct: 0.015,
            annualized_return_pct: 0.06,
            max_drawdown_pct: 0.02,
            sharpe_ratio: 0.9,
            total_trades: 10,
            total_fee_cny: 20,
          },
        ],
        best_strategy: "DCA",
        summary: "ok",
      },
      excess_return_vs_buy_and_hold: 0.02,
      excess_return_vs_dca: 0.017,
    };

    const samplesSpy = vi.spyOn(api, "buildLightgbmSamples").mockResolvedValue(samplesReport);
    const validateSpy = vi.spyOn(api, "validateLightgbm").mockResolvedValue(validateReport);
    const trainSpy = vi.spyOn(api, "trainLightgbm").mockResolvedValue(trainReport);
    const backtestSpy = vi.spyOn(api, "runBacktest").mockResolvedValue(backtestReport);
    const notify = vi.fn();

    render(<ModelWorkflowStudio onNotify={notify} />);
    await waitFor(() => expect(screen.getByText("TimesFM：已启用")).toBeTruthy());

    fireEvent.click(screen.getByRole("tab", { name: /LightGBM PIT/ }));
    await waitFor(() => expect(screen.getByText("当前预测器：lightgbm_v1")).toBeTruthy());

    expect(screen.getAllByText("PIT 样本构建").length).toBeGreaterThan(0);
    expect(screen.getByText("滚动验证")).toBeTruthy();
    expect(screen.getByText("模型训练与导出")).toBeTruthy();
    expect(screen.getByText("历史回测")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /执行全部流程/ }));

    await waitFor(() => expect(backtestSpy).toHaveBeenCalledTimes(1));
    expect(samplesSpy).toHaveBeenCalledTimes(1);
    expect(validateSpy).toHaveBeenCalledWith(
      expect.objectContaining({ samples_path: "/tmp/data/exports/lightgbm_samples.jsonl" })
    );
    expect(trainSpy).toHaveBeenCalledWith(
      expect.objectContaining({ samples_path: "/tmp/data/exports/lightgbm_samples.jsonl" })
    );
    expect(backtestSpy).toHaveBeenCalledWith(
      expect.objectContaining({ model_dir: "/tmp/data/models/lightgbm/v1" })
    );
    expect(notify).toHaveBeenCalledWith("ok", "LightGBM PIT 工作流执行完成");
  });

  it("LightGBM 切换行情数据源、表单非法校验拦截与状态失败态表现正确", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    vi.spyOn(api, "getModelStatus").mockRejectedValue(new Error("model status down"));
    const samplesSpy = vi.spyOn(api, "buildLightgbmSamples").mockResolvedValue({
      product_code: "GOLD_ACCUMULATION",
      source_mode: "quotes",
      horizons: ["1d", "1w"],
      sample_counts: { "1d": 100, "1w": 90 },
      samples_output_path: "/tmp/data/exports/quotes_samples.jsonl",
    });

    render(<ModelWorkflowStudio onNotify={vi.fn()} />);
    await waitFor(() => expect(screen.getByText("TimesFM：已启用")).toBeTruthy());

    fireEvent.click(screen.getByRole("tab", { name: /LightGBM PIT/ }));
    await waitFor(() => expect(screen.getByText("当前预测器：状态获取失败")).toBeTruthy());
    expect(screen.queryByText("启发式 / 未校准")).toBeNull();

    // 切换行情数据源为 quotes，并验证请求不再携带 reference_product_code
    fireEvent.change(screen.getByLabelText("行情数据源"), { target: { value: "quotes" } });
    fireEvent.click(screen.getByRole("button", { name: /执行此节点/ }));
    await waitFor(() => expect(samplesSpy).toHaveBeenCalledTimes(1));
    expect(samplesSpy).toHaveBeenCalledWith(
      expect.not.objectContaining({ reference_product_code: expect.anything() })
    );

    // 切换到滚动验证节点，输入非 .jsonl 路径触发校验拦截
    fireEvent.click(screen.getByText("滚动验证"));
    fireEvent.change(screen.getByLabelText("样本文件路径（留空继承上游）"), {
      target: { value: "exports/bad.txt" },
    });
    expect(screen.getByText("样本文件路径必须以 .jsonl 结尾")).toBeTruthy();
    expect((screen.getByRole("button", { name: /执行此节点/ }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("NumericInputField 与 Qlib 自定义表达式在编辑中间态时不覆盖用户输入草稿", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    vi.spyOn(api, "getQlibStatus").mockResolvedValue(MOCK_QLIB_STATUS);
    vi.spyOn(api, "listQlibExperiments").mockResolvedValue({ total: 0, experiments: [] });

    render(<ModelWorkflowStudio onNotify={vi.fn()} />);
    await waitFor(() => expect(screen.getByText("TimesFM：已启用")).toBeTruthy());

    // 小数中间态 "0.00" 与 "0." 均应完整保留，不被 useEffect 截断为 "0" 或清空
    const spreadInput = screen.getByLabelText("买卖点差比例") as HTMLInputElement;
    fireEvent.change(spreadInput, { target: { value: "0.00" } });
    expect(spreadInput.value).toBe("0.00");
    fireEvent.change(spreadInput, { target: { value: "0.003" } });
    expect(spreadInput.value).toBe("0.003");

    // 切换至 Qlib 因子评估节点并选择 custom 预设，编辑带空格与空行的多行表达式不被重写
    fireEvent.click(screen.getByRole("tab", { name: /Qlib 量化研究/ }));
    await waitFor(() => expect(screen.getByText("因子评估")).toBeTruthy());
    fireEvent.click(screen.getByText("因子评估"));
    fireEvent.change(screen.getByLabelText("因子组合"), { target: { value: "custom" } });

    const exprBox = screen.getByLabelText("自定义因子表达式（每行：因子名=表达式）") as HTMLTextAreaElement;
    const rawDraft = "mom_5 = $close/Ref($close,5)-1\n\nvol_3 = ";
    fireEvent.change(exprBox, { target: { value: rawDraft } });
    expect(exprBox.value).toBe(rawDraft);
  });

  it("全流程执行中点击停止后续节点应中止下游调用，快速切换工作流应中止旧元数据请求", async () => {
    let capturedSignal: AbortSignal | undefined;
    vi.spyOn(api, "getTimesfmStatus").mockImplementation(
      (signal) =>
        new Promise((resolve) => {
          capturedSignal = signal;
          setTimeout(() => resolve(MOCK_TIMESFM_STATUS), 20);
        })
    );
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    vi.spyOn(api, "getQlibStatus").mockResolvedValue(MOCK_QLIB_STATUS);
    vi.spyOn(api, "listQlibExperiments").mockResolvedValue({ total: 0, experiments: [] });

    let resolveExport!: (val: QlibExportReport) => void;
    const exportSpy = vi.spyOn(api, "exportQlib").mockImplementation(
      () =>
        new Promise<QlibExportReport>((resolve) => {
          resolveExport = resolve;
        })
    );
    const factorsSpy = vi.spyOn(api, "evaluateQlibFactors");
    const notify = vi.fn();

    render(<ModelWorkflowStudio onNotify={notify} />);
    // 立即切换到 Qlib Tab，触发上一轮 TimesFM 元数据请求的 AbortController 中止
    fireEvent.click(screen.getByRole("tab", { name: /Qlib 量化研究/ }));
    await waitFor(() => expect(capturedSignal?.aborted).toBe(true));

    // 启动 Qlib 全流程，并在首节点尚未结束时点击「停止后续节点」
    fireEvent.click(screen.getByRole("button", { name: /执行全部流程/ }));
    await waitFor(() => expect(exportSpy).toHaveBeenCalledTimes(1));
    fireEvent.click(screen.getByRole("button", { name: /停止后续节点/ }));

    resolveExport({
      manifest: {
        source_type: "local_sqlite",
        source_mode: "kline",
        provider_uri: "/tmp/qlib_data",
        freq: "day",
        instruments: ["SGE-AU9999"],
        fields: ["close"],
        calendar_count: 100,
        start_time: "2025-01-01",
        end_time: "2026-01-01",
        spread_pct: 0.002,
        buy_fee_rate: 0.001,
        sell_fee_rate: 0.001,
        exported_at: "2026-11-29T00:00:00Z",
      },
      written_files: 10,
      skipped_instruments: [],
    });

    await waitFor(() => expect(notify).toHaveBeenCalledWith("ok", "已按请求停止后续节点执行"));
    expect(factorsSpy).not.toHaveBeenCalled();
  });

  it("ResearchView 支持在模型工作流与历史回测之间切换", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });

    render(
      <ResearchView
        busyAction={null}
        backtestResult={null}
        onNotify={vi.fn()}
        onRunBacktest={vi.fn()}
      />
    );
    await waitFor(() => expect(screen.getByText("TimesFM：已启用")).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: /历史回测/ }));
    expect(screen.getByText("TimesFM：已启用").closest(".hidden")).not.toBeNull();

    fireEvent.click(screen.getByRole("button", { name: /模型工作流/ }));
    expect(screen.getByText("TimesFM：已启用").closest(".hidden")).toBeNull();
  });

  it("ResearchView 在已有 backtestResult 且处于 hidden 态挂载后再切换至历史回测时正确渲染 K 线图并重新适配宽度", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });

    const observerCallbacks: ResizeObserverCallback[] = [];
    const rafCallbacks: FrameRequestCallback[] = [];
    class MockResizeObserver {
      constructor(cb: ResizeObserverCallback) {
        observerCallbacks.push(cb);
      }
      observe = vi.fn();
      unobserve = vi.fn();
      disconnect = vi.fn();
    }
    vi.stubGlobal("ResizeObserver", MockResizeObserver);
    vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => {
      rafCallbacks.push(cb);
      return rafCallbacks.length;
    });
    vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => {});

    const richBacktestResult: BacktestSummary = {
      product_code: "CMBC-JCJ",
      quote_count: 120,
      kline_interval: "day",
      kline_bars: [
        {
          bar_time: "2026-10-01T00:00:00Z",
          open_price: 600,
          high_price: 610,
          low_price: 595,
          close_price: 605,
        },
        {
          bar_time: "2026-10-02T00:00:00Z",
          open_price: 605,
          high_price: 620,
          low_price: 602,
          close_price: 618,
        },
      ],
      shadow_report: {
        initial_cash: 100000,
        final_equity: 103500,
        total_return_pct: 0.035,
        annualized_return_pct: 0.14,
        max_drawdown_pct: 0.012,
        sharpe_ratio: 1.45,
        total_trades: 2,
        win_rate: 1,
        total_fees_cny: 6,
        summary: "ok",
        trades: [
          { timestamp: "2026-10-01T00:00:00Z", action: "BUY", price: 601, grams: 10, fee: 3 },
          { timestamp: "2026-10-02T00:00:00Z", action: "SELL", price: 618, grams: 10, fee: 3, realized_pnl: 164 },
        ],
      },
      baseline_report: {
        metrics: [
          {
            strategy_name: "买入持有",
            final_equity: 101800,
            total_return_pct: 0.018,
            annualized_return_pct: 0.072,
            max_drawdown_pct: 0.025,
            sharpe_ratio: 0.9,
            total_trades: 1,
            total_fee_cny: 3,
          },
        ],
        best_strategy: "买入持有",
        summary: "ok",
      },
      excess_return_vs_buy_and_hold: 0.017,
      excess_return_vs_dca: 0.013,
    };

    render(
      <ResearchView
        busyAction={null}
        backtestResult={richBacktestResult}
        onNotify={vi.fn()}
        onRunBacktest={vi.fn()}
      />
    );
    await waitFor(() => expect(screen.getByText("TimesFM：已启用")).toBeTruthy());

    // 初始停留在模型工作流，BacktestLab 与 K 线图在 hidden 容器中挂载
    const klineTitle = screen.getByText("CMBC-JCJ 回测 K 线与买卖点");
    expect(klineTitle.closest(".hidden")).not.toBeNull();
    expect(chartCreateMock).toHaveBeenCalledTimes(2);
    expect(chartCreateSeriesMarkersMock).toHaveBeenCalledTimes(1);
    expect(chartCreateSeriesMarkersMock.mock.calls[0][1]).toHaveLength(2);

    const initialFitCount = chartFitContentMock.mock.calls.length;
    // 隐藏态下宽度为 0，不应触发重绘适配
    act(() => {
      for (const cb of observerCallbacks) {
        cb([{ contentRect: { width: 0, height: 0 } } as ResizeObserverEntry], {} as ResizeObserver);
      }
    });
    expect(rafCallbacks).toHaveLength(0);

    // 切换至「历史回测」后容器可见，ResizeObserver 报告有效宽度时应重新 fitContent
    fireEvent.click(screen.getByRole("button", { name: /历史回测/ }));
    expect(klineTitle.closest(".hidden")).toBeNull();

    act(() => {
      for (const cb of observerCallbacks) {
        cb([{ contentRect: { width: 720, height: 220 } } as ResizeObserverEntry], {} as ResizeObserver);
      }
    });
    expect(rafCallbacks.length).toBeGreaterThanOrEqual(1);
    act(() => {
      for (const cb of rafCallbacks) {
        cb(16);
      }
    });
    expect(chartFitContentMock).toHaveBeenCalledTimes(initialFitCount + 1);
  });

  it("三个工作流标的均以下拉选择展示 Au99.99 与国际黄金，并按所选标的提交请求", async () => {
    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    vi.spyOn(api, "getQlibStatus").mockResolvedValue(MOCK_QLIB_STATUS);
    vi.spyOn(api, "listQlibExperiments").mockResolvedValue({ total: 0, experiments: [] });
    vi.spyOn(api, "getModelStatus").mockResolvedValue({
      predictor: { model_version: "lightgbm_v1", is_calibrated: true },
      timesfm: { enabled: false },
      news_llm: { enabled: false, model: "gpt-4o-mini", framework: "pydantic-ai" },
    } as ModelStatusResponse);

    const prepareSpy = vi.spyOn(api, "prepareTimesfm").mockResolvedValue(MOCK_PREPARE_REPORT);
    const exportSpy = vi.spyOn(api, "exportQlib").mockResolvedValue({
      manifest: {
        source_type: "local_sqlite",
        provider_uri: "/tmp/data/qlib_both",
        source_mode: "kline",
        freq: "day",
        instruments: ["SGE-Au99.99", "WG-XAUUSD"],
        fields: ["close"],
        calendar_count: 100,
        start_time: "2026-01-01T00:00:00Z",
        end_time: "2026-10-01T00:00:00Z",
        spread_pct: 0.002,
        buy_fee_rate: 0.0,
        sell_fee_rate: 0.0003,
        exported_at: "2026-11-27T08:00:00Z",
      },
      written_files: 8,
      skipped_instruments: [],
    });
    const samplesSpy = vi.spyOn(api, "buildLightgbmSamples").mockResolvedValue({
      product_code: "WG-XAUUSD",
      source_mode: "reference",
      horizons: ["1d", "1w"],
      sample_counts: { "1d": 120, "1w": 90 },
      samples_output_path: "/tmp/data/exports/xau_samples.jsonl",
    });

    render(<ModelWorkflowStudio onNotify={vi.fn()} />);
    await waitFor(() => expect(screen.getByText("TimesFM：已启用")).toBeTruthy());

    // TimesFM 标的代码下拉切换为国际黄金
    const tfmSelect = screen.getByLabelText("标的代码") as HTMLSelectElement;
    expect(Array.from(tfmSelect.options).map((o) => o.value)).toEqual(["SGE-Au99.99", "WG-XAUUSD"]);
    fireEvent.change(tfmSelect, { target: { value: "WG-XAUUSD" } });
    fireEvent.click(screen.getByRole("button", { name: /执行此节点/ }));
    await waitFor(() => expect(prepareSpy).toHaveBeenCalledWith(expect.objectContaining({ product_code: "WG-XAUUSD" })));

    // Qlib 导出标的代码下拉支持单选或双标的
    fireEvent.click(screen.getByRole("tab", { name: /Qlib 量化研究/ }));
    await waitFor(() => expect(screen.getByText("pyqlib：v0.9.6")).toBeTruthy());
    const qlibSelect = screen.getByLabelText("标的代码") as HTMLSelectElement;
    expect(Array.from(qlibSelect.options).map((o) => o.value)).toEqual([
      "SGE-Au99.99",
      "WG-XAUUSD",
      "SGE-Au99.99,WG-XAUUSD",
    ]);
    fireEvent.change(qlibSelect, { target: { value: "SGE-Au99.99,WG-XAUUSD" } });
    fireEvent.click(screen.getByRole("button", { name: /执行此节点/ }));
    await waitFor(() =>
      expect(exportSpy).toHaveBeenCalledWith(expect.objectContaining({ instruments: ["SGE-Au99.99", "WG-XAUUSD"] }))
    );

    // LightGBM 默认民生积存金（CMBC-JCJ），切换国际黄金后透传 reference_product_code
    fireEvent.click(screen.getByRole("tab", { name: /LightGBM PIT/ }));
    await waitFor(() => expect(screen.getByText("当前预测器：lightgbm_v1")).toBeTruthy());
    const lgbSelect = screen.getByLabelText("标的代码") as HTMLSelectElement;
    expect(lgbSelect.value).toBe("CMBC-JCJ");
    expect(Array.from(lgbSelect.options).map((o) => o.value)).toEqual(["CMBC-JCJ", "SGE-Au99.99", "WG-XAUUSD"]);
    fireEvent.change(lgbSelect, { target: { value: "WG-XAUUSD" } });
    fireEvent.click(screen.getByRole("button", { name: /执行此节点/ }));
    await waitFor(() =>
      expect(samplesSpy).toHaveBeenCalledWith(expect.objectContaining({ reference_product_code: "WG-XAUUSD" }))
    );
  });

  it("LightGBM 新增超参校验与滚动验证/训练载荷透传", async () => {
    const tfmParams = createInitialTimesFMParams();
    const qlibParams = createInitialQlibParams();
    const kronosParams = createInitialKronosParams();

    // 校验 8 个新增超参在 validate 与 train 节点的非法输入拦截
    const invalidCases: Array<[string, Record<string, number>, string]> = [
      ["learning_rate", { learning_rate: 1.5 }, "学习率必须在 (0, 1] 范围内"],
      ["max_depth", { max_depth: 17 }, "最大树深必须为 -1 到 16 之间的整数"],
      ["num_leaves", { num_leaves: 64 }, "最大叶节点数必须为 2 到 63 之间的整数"],
      ["min_data_in_leaf", { min_data_in_leaf: 0 }, "叶节点最小样本数必须为 1 到 200 之间的整数"],
      ["reg_alpha", { reg_alpha: -0.1 }, "L1 正则系数必须为大于等于 0 的有限数值"],
      ["reg_lambda", { reg_lambda: -1 }, "L2 正则系数必须为大于等于 0 的有限数值"],
      ["feature_fraction", { feature_fraction: 0 }, "特征采样比例必须在 (0, 1] 范围内"],
      ["bagging_fraction", { bagging_fraction: 1.2 }, "样本采样比例必须在 (0, 1] 范围内"],
    ];
    for (const nodeId of ["validate", "train"] as const) {
      for (const [, patch, expectedMsg] of invalidCases) {
        const lgbParams = createInitialLightGBMParams();
        lgbParams[nodeId] = { ...lgbParams[nodeId], ...patch };
        expect(
          validateWorkflowNodeParams("lightgbm", nodeId, tfmParams, qlibParams, lgbParams, kronosParams)
        ).toBe(expectedMsg);
      }
    }

    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    vi.spyOn(api, "getModelStatus").mockResolvedValue({
      predictor: { model_version: "lightgbm_v1", is_calibrated: true },
      timesfm: { enabled: false },
      news_llm: { enabled: false, model: "gpt-4o-mini", framework: "pydantic-ai" },
    } as ModelStatusResponse);

    const validateSpy = vi.spyOn(api, "validateLightgbm").mockResolvedValue({
      product_code: "CMBC-JCJ",
      source_mode: "reference",
      horizons: ["1h"],
      samples_path: null,
      sample_counts: { "1h": 120 },
      walk_forward_folds: {},
      oos_summary: {},
    } as LightGBMValidateReport);
    const trainSpy = vi.spyOn(api, "trainLightgbm").mockResolvedValue({
      product_code: "CMBC-JCJ",
      source_mode: "reference",
      horizons: ["1h"],
      samples_path: null,
      model_output_dir: "models/lightgbm/v_test",
      sample_counts: { "1h": 120 },
      trained_model_info: {},
    } as LightGBMTrainReport);

    render(<ModelWorkflowStudio onNotify={vi.fn()} />);
    fireEvent.click(screen.getByRole("tab", { name: /LightGBM PIT/ }));
    await waitFor(() => expect(screen.getByText("当前预测器：lightgbm_v1")).toBeTruthy());

    // 在滚动验证节点填写 8 个新增超参并验证表单错误拦截与正常提交
    fireEvent.click(screen.getByText("滚动验证"));
    fireEvent.change(screen.getByLabelText("学习率"), { target: { value: "0" } });
    expect(screen.getByText("学习率必须在 (0, 1] 范围内")).toBeTruthy();
    expect((screen.getByRole("button", { name: /执行此节点/ }) as HTMLButtonElement).disabled).toBe(true);

    fireEvent.change(screen.getByLabelText("学习率"), { target: { value: "0.03" } });
    fireEvent.change(screen.getByLabelText("最大树深（-1 不限）"), { target: { value: "6" } });
    fireEvent.change(screen.getByLabelText("最大叶节点数"), { target: { value: "31" } });
    fireEvent.change(screen.getByLabelText("叶节点最小样本数"), { target: { value: "25" } });
    fireEvent.change(screen.getByLabelText("L1 正则系数"), { target: { value: "0.5" } });
    fireEvent.change(screen.getByLabelText("L2 正则系数"), { target: { value: "2.5" } });
    fireEvent.change(screen.getByLabelText("特征采样比例"), { target: { value: "0.8" } });
    fireEvent.change(screen.getByLabelText("样本采样比例"), { target: { value: "0.7" } });
    fireEvent.click(screen.getByRole("button", { name: /执行此节点/ }));

    await waitFor(() => expect(validateSpy).toHaveBeenCalledTimes(1));
    expect(validateSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        learning_rate: 0.03,
        max_depth: 6,
        num_leaves: 31,
        min_data_in_leaf: 25,
        reg_alpha: 0.5,
        reg_lambda: 2.5,
        feature_fraction: 0.8,
        bagging_fraction: 0.7,
      })
    );

    // 在模型训练与导出节点填写 8 个新增超参并验证透传
    fireEvent.click(screen.getByText("模型训练与导出"));
    fireEvent.change(screen.getByLabelText("学习率"), { target: { value: "0.02" } });
    fireEvent.change(screen.getByLabelText("最大树深（-1 不限）"), { target: { value: "5" } });
    fireEvent.change(screen.getByLabelText("最大叶节点数"), { target: { value: "15" } });
    fireEvent.change(screen.getByLabelText("叶节点最小样本数"), { target: { value: "30" } });
    fireEvent.change(screen.getByLabelText("L1 正则系数"), { target: { value: "0.2" } });
    fireEvent.change(screen.getByLabelText("L2 正则系数"), { target: { value: "1.5" } });
    fireEvent.change(screen.getByLabelText("特征采样比例"), { target: { value: "0.9" } });
    fireEvent.change(screen.getByLabelText("样本采样比例"), { target: { value: "0.85" } });
    fireEvent.click(screen.getByRole("button", { name: /执行此节点/ }));

    await waitFor(() => expect(trainSpy).toHaveBeenCalledTimes(1));
    expect(trainSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        learning_rate: 0.02,
        max_depth: 5,
        num_leaves: 15,
        min_data_in_leaf: 30,
        reg_alpha: 0.2,
        reg_lambda: 1.5,
        feature_fraction: 0.9,
        bagging_fraction: 0.85,
      })
    );
  });

  it("Qlib 训练与回测新增超参（LGB 与岭回归）校验与载荷透传", async () => {
    const tfmParams = createInitialTimesFMParams();
    const lgbParams = createInitialLightGBMParams();
    const kronosParams = createInitialKronosParams();

    const invalidLgbCases: Array<[Record<string, number>, string]> = [
      [{ lgb_learning_rate: 0 }, "学习率必须在 (0, 1] 范围内"],
      [{ lgb_max_depth: 9 }, "最大树深必须为 2 到 8 之间的整数"],
      [{ lgb_num_leaves: 32 }, "最大叶节点数必须为 4 到 31 之间的整数"],
      [{ lgb_min_data_in_leaf: 201 }, "叶节点最小样本数必须为 1 到 200 之间的整数"],
      [{ lgb_reg_alpha: -0.5 }, "L1 正则系数必须为大于等于 0 的有限数值"],
      [{ lgb_reg_lambda: -0.5 }, "L2 正则系数必须为大于等于 0 的有限数值"],
      [{ lgb_feature_fraction: 1.5 }, "特征采样比例必须在 (0, 1] 范围内"],
      [{ lgb_bagging_fraction: 0 }, "样本采样比例必须在 (0, 1] 范围内"],
    ];
    for (const nodeId of ["train", "backtest"] as const) {
      for (const [patch, expectedMsg] of invalidLgbCases) {
        const qlibParams = createInitialQlibParams();
        qlibParams[nodeId] = { ...qlibParams[nodeId], model_type: "lgb", ...patch };
        expect(
          validateWorkflowNodeParams("qlib", nodeId, tfmParams, qlibParams, lgbParams, kronosParams)
        ).toBe(expectedMsg);
      }
      const ridgeParams = createInitialQlibParams();
      ridgeParams[nodeId] = { ...ridgeParams[nodeId], model_type: "linear", ridge_alpha: 0 };
      expect(
        validateWorkflowNodeParams("qlib", nodeId, tfmParams, ridgeParams, lgbParams, kronosParams)
      ).toBe("岭回归 L2 正则系数必须大于 0");
    }

    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    vi.spyOn(api, "getQlibStatus").mockResolvedValue(MOCK_QLIB_STATUS);
    vi.spyOn(api, "listQlibExperiments").mockResolvedValue({ total: 0, experiments: [] });

    const trainSpy = vi.spyOn(api, "trainQlib").mockResolvedValue({
      experiment: {
        experiment_name: "gold_qlib_exp",
        run_id: "qlib_run_hp",
        provider_uri: "/tmp/qlib",
        factor_preset: "au9999_timing",
        model_type: "lgb",
        freq: "day",
        horizons: ["1d"],
        window_mode: "rolling",
        model_output_dir: "/tmp/models/qlib_hp",
        created_at: "2026-11-27T08:00:00Z",
      },
      sample_counts: { "1d": 200 },
      walk_forward_folds: {},
    } as unknown as QlibTrainReport);
    const backtestSpy = vi.spyOn(api, "backtestQlib").mockResolvedValue({
      instrument: "SGE-Au99.99",
      freq: "day",
      currency: "CNY",
      quantity_unit: "克",
      summary: {
        total_return: 0.05,
        benchmark_return: 0.02,
        sharpe_ratio: 1.2,
        max_drawdown: 0.03,
        win_rate: 0.6,
        round_trip_count: 4,
        trade_count: 8,
        total_fees: 12,
      },
      equity_curve: [],
      trades: [],
    } as unknown as QlibBacktestReport);

    render(<ModelWorkflowStudio onNotify={vi.fn()} />);
    fireEvent.click(screen.getByRole("tab", { name: /Qlib 量化研究/ }));
    await waitFor(() => expect(screen.getByText("pyqlib：v0.9.6")).toBeTruthy());

    // Qlib 模型训练节点：切至 LightGBM 模式，修改全部 LGB 新增超参并提交
    fireEvent.click(screen.getByText("模型训练"));
    fireEvent.change(screen.getByLabelText("模型类型"), { target: { value: "lgb" } });
    fireEvent.change(screen.getByLabelText("学习率"), { target: { value: "0.04" } });
    fireEvent.change(screen.getByLabelText("最大树深"), { target: { value: "5" } });
    fireEvent.change(screen.getByLabelText("最大叶节点数"), { target: { value: "20" } });
    fireEvent.change(screen.getByLabelText("叶节点最小样本数"), { target: { value: "18" } });
    fireEvent.change(screen.getByLabelText("L1 正则系数"), { target: { value: "0.3" } });
    fireEvent.change(screen.getByLabelText("L2 正则系数"), { target: { value: "1.8" } });
    fireEvent.change(screen.getByLabelText("特征采样比例"), { target: { value: "0.75" } });
    fireEvent.change(screen.getByLabelText("样本采样比例"), { target: { value: "0.85" } });
    fireEvent.click(screen.getByRole("button", { name: /执行此节点/ }));

    await waitFor(() => expect(trainSpy).toHaveBeenCalledTimes(1));
    expect(trainSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        model_type: "lgb",
        lgb_learning_rate: 0.04,
        lgb_max_depth: 5,
        lgb_num_leaves: 20,
        lgb_min_data_in_leaf: 18,
        lgb_reg_alpha: 0.3,
        lgb_reg_lambda: 1.8,
        lgb_feature_fraction: 0.75,
        lgb_bagging_fraction: 0.85,
      })
    );

    // Qlib 择时回测节点：验证 LGB 超参透传，随后切换至岭回归验证 ridge_alpha 透传
    fireEvent.click(screen.getByText("择时回测"));
    fireEvent.change(screen.getByLabelText("模型类型"), { target: { value: "lgb" } });
    fireEvent.change(screen.getByLabelText("迭代轮数"), { target: { value: "150" } });
    fireEvent.change(screen.getByLabelText("学习率"), { target: { value: "0.06" } });
    fireEvent.change(screen.getByLabelText("最大树深"), { target: { value: "4" } });
    fireEvent.change(screen.getByLabelText("最大叶节点数"), { target: { value: "12" } });
    fireEvent.change(screen.getByLabelText("叶节点最小样本数"), { target: { value: "22" } });
    fireEvent.change(screen.getByLabelText("L1 正则系数"), { target: { value: "0.4" } });
    fireEvent.change(screen.getByLabelText("L2 正则系数"), { target: { value: "2.2" } });
    fireEvent.change(screen.getByLabelText("特征采样比例"), { target: { value: "0.8" } });
    fireEvent.change(screen.getByLabelText("样本采样比例"), { target: { value: "0.9" } });
    fireEvent.click(screen.getByRole("button", { name: /执行此节点/ }));

    await waitFor(() => expect(backtestSpy).toHaveBeenCalledTimes(1));
    expect(await screen.findByText(/策略累计 \/ 基准/)).toBeTruthy();
    expect(backtestSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        model_type: "lgb",
        num_boost_round: 150,
        lgb_learning_rate: 0.06,
        lgb_max_depth: 4,
        lgb_num_leaves: 12,
        lgb_min_data_in_leaf: 22,
        lgb_reg_alpha: 0.4,
        lgb_reg_lambda: 2.2,
        lgb_feature_fraction: 0.8,
        lgb_bagging_fraction: 0.9,
      })
    );

    fireEvent.click(screen.getByRole("tab", { name: /参数配置/ }));
    fireEvent.change(screen.getByLabelText("模型类型"), { target: { value: "linear" } });
    fireEvent.change(screen.getByLabelText("岭回归 L2 正则系数"), { target: { value: "3.5" } });
    fireEvent.click(screen.getByRole("button", { name: /执行此节点/ }));

    await waitFor(() => expect(backtestSpy).toHaveBeenCalledTimes(2));
    expect(backtestSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({
        model_type: "linear",
        ridge_alpha: 3.5,
      })
    );
  });

  it("TimesFM 融合头超参、微调权重衰减与 LoRA（含目标层逗号输入）校验与载荷透传", async () => {
    const qlibParams = createInitialQlibParams();
    const lgbParams = createInitialLightGBMParams();
    const kronosParams = createInitialKronosParams();

    // 校验融合头超参、权重衰减与 LoRA 参数拦截
    const invalidTimesfmCases: Array<[Record<string, unknown>, string]> = [
      [{ head_model_type: "lgb", lgb_learning_rate: 0 }, "学习率必须在 (0, 1] 范围内"],
      [{ head_model_type: "lgb", lgb_max_depth: 20 }, "最大树深必须为 -1 到 16 之间的整数"],
      [{ head_model_type: "lgb", lgb_num_leaves: 1 }, "最大叶节点数必须为 2 到 63 之间的整数"],
      [{ head_model_type: "lgb", lgb_min_data_in_leaf: 0 }, "叶节点最小样本数必须为 1 到 200 之间的整数"],
      [{ head_model_type: "lgb", lgb_reg_alpha: -1 }, "L1 正则系数必须为大于等于 0 的有限数值"],
      [{ head_model_type: "lgb", lgb_reg_lambda: -1 }, "L2 正则系数必须为大于等于 0 的有限数值"],
      [{ head_model_type: "lgb", lgb_feature_fraction: 1.5 }, "特征采样比例必须在 (0, 1] 范围内"],
      [{ head_model_type: "lgb", lgb_bagging_fraction: 0 }, "样本采样比例必须在 (0, 1] 范围内"],
      [{ head_model_type: "ridge", ridge_alpha: 0 }, "岭回归 L2 正则系数必须大于 0"],
      [{ train_mode: "backbone_finetune", finetune_weight_decay: 1.5 }, "微调权重衰减必须在 0 到 1 之间"],
      [{ train_mode: "backbone_finetune", use_lora: true, lora_rank: 0 }, "LoRA 秩（r）必须为 1 到 128 之间的整数"],
      [{ train_mode: "backbone_finetune", use_lora: true, lora_alpha: 600 }, "LoRA 缩放系数（alpha）必须在 (0, 512] 范围内"],
      [{ train_mode: "backbone_finetune", use_lora: true, lora_dropout: 1 }, "LoRA Dropout 必须在 [0, 1) 范围内"],
    ];
    for (const [patch, expectedMsg] of invalidTimesfmCases) {
      const tfmParams = createInitialTimesFMParams();
      tfmParams.train = { ...tfmParams.train, ...patch };
      expect(
        validateWorkflowNodeParams("timesfm", "train", tfmParams, qlibParams, lgbParams, kronosParams)
      ).toBe(expectedMsg);
    }

    vi.spyOn(api, "getTimesfmStatus").mockResolvedValue(MOCK_TIMESFM_STATUS);
    vi.spyOn(api, "listTimesfmExperiments").mockResolvedValue({ total: 0, experiments: [] });
    const trainSpy = vi.spyOn(api, "trainTimesfm").mockResolvedValue(MOCK_TRAIN_REPORT);

    render(<ModelWorkflowStudio onNotify={vi.fn()} />);
    await waitFor(() => expect(screen.getByText("TimesFM：已启用")).toBeTruthy());

    fireEvent.click(screen.getByText("模型训练"));
    fireEvent.change(screen.getByLabelText("训练模式"), { target: { value: "backbone_finetune" } });
    fireEvent.change(screen.getByLabelText("微调权重衰减"), { target: { value: "0.025" } });
    fireEvent.click(screen.getByLabelText("启用 LoRA 低秩微调"));
    fireEvent.change(screen.getByLabelText("LoRA 秩 (r)"), { target: { value: "16" } });
    fireEvent.change(screen.getByLabelText("LoRA 缩放系数 (alpha)"), { target: { value: "32" } });
    fireEvent.change(screen.getByLabelText("LoRA Dropout"), { target: { value: "0.1" } });

    // lora_target_modules 逗号分隔输入：保留草稿不吞逗号空格，提交时自动去除空格与空项
    const loraModulesInput = screen.getByLabelText("LoRA 目标层（可选，逗号分隔）") as HTMLInputElement;
    fireEvent.change(loraModulesInput, { target: { value: " query_proj , key_proj ,, out_proj " } });
    expect(loraModulesInput.value).toBe(" query_proj , key_proj ,, out_proj ");

    // 融合头 LGB 8 个超参
    fireEvent.change(screen.getByLabelText("学习率"), { target: { value: "0.03" } });
    fireEvent.change(screen.getByLabelText("最大树深（-1 不限）"), { target: { value: "6" } });
    fireEvent.change(screen.getByLabelText("最大叶节点数"), { target: { value: "24" } });
    fireEvent.change(screen.getByLabelText("叶节点最小样本数"), { target: { value: "12" } });
    fireEvent.change(screen.getByLabelText("L1 正则系数"), { target: { value: "0.1" } });
    fireEvent.change(screen.getByLabelText("L2 正则系数"), { target: { value: "0.8" } });
    fireEvent.change(screen.getByLabelText("特征采样比例"), { target: { value: "0.8" } });
    fireEvent.change(screen.getByLabelText("样本采样比例"), { target: { value: "0.9" } });

    fireEvent.click(screen.getByRole("button", { name: /执行此节点/ }));
    await waitFor(() => expect(trainSpy).toHaveBeenCalledTimes(1));
    expect(await screen.findByText(/run_tfm_001/)).toBeTruthy();
    expect(trainSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        train_mode: "backbone_finetune",
        head_model_type: "lgb",
        finetune_weight_decay: 0.025,
        use_lora: true,
        lora_rank: 16,
        lora_alpha: 32,
        lora_dropout: 0.1,
        lora_target_modules: ["query_proj", "key_proj", "out_proj"],
        lgb_learning_rate: 0.03,
        lgb_max_depth: 6,
        lgb_num_leaves: 24,
        lgb_min_data_in_leaf: 12,
        lgb_reg_alpha: 0.1,
        lgb_reg_lambda: 0.8,
        lgb_feature_fraction: 0.8,
        lgb_bagging_fraction: 0.9,
      })
    );

    // 清空 lora_target_modules 并切换融合头为岭回归，验证 undefined 与 ridge_alpha 透传
    fireEvent.click(screen.getByRole("tab", { name: /参数配置/ }));
    fireEvent.change(screen.getByLabelText("LoRA 目标层（可选，逗号分隔）"), { target: { value: " , " } });
    fireEvent.change(screen.getByLabelText("融合头模型"), { target: { value: "ridge" } });
    fireEvent.change(screen.getByLabelText("岭回归 L2 正则系数"), { target: { value: "4.2" } });

    fireEvent.click(screen.getByRole("button", { name: /执行此节点/ }));
    await waitFor(() => expect(trainSpy).toHaveBeenCalledTimes(2));
    expect(trainSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({
        head_model_type: "ridge",
        ridge_alpha: 4.2,
        lora_target_modules: undefined,
      })
    );
  });

  it("NumericInputField 支持清空重输并在外部值变更时同步", () => {
    const onValueChange = vi.fn();

    function ControlledNumericHarness() {
      const [val, setVal] = useState<number | undefined>(16);
      return (
        <div>
          <NumericInputField
            label="测试数值字段"
            value={val}
            onChange={(next) => {
              onValueChange(next);
              setVal(next);
            }}
          />
          <button type="button" onClick={() => setVal(64)}>
            外部重置
          </button>
        </div>
      );
    }

    render(<ControlledNumericHarness />);
    const input = screen.getByLabelText("测试数值字段") as HTMLInputElement;
    expect(input.value).toBe("16");

    // 清空后应保持空字符串并回调 undefined，不被回写成旧值或 0
    fireEvent.change(input, { target: { value: "" } });
    expect(input.value).toBe("");
    expect(onValueChange).toHaveBeenLastCalledWith(undefined);

    // 重新输入有效数字后同步解析回调
    fireEvent.change(input, { target: { value: "32" } });
    expect(input.value).toBe("32");
    expect(onValueChange).toHaveBeenLastCalledWith(32);

    // 外部受控值变化时同步更新草稿
    fireEvent.click(screen.getByRole("button", { name: "外部重置" }));
    expect(input.value).toBe("64");
  });

  it("CommaListInputField 支持手动逐字输入逗号分隔列表并在外部值变更时同步", () => {
    const onValueChange = vi.fn();

    function ControlledCommaListHarness() {
      const [val, setVal] = useState<string[] | undefined>(undefined);
      return (
        <div>
          <CommaListInputField
            label="测试逗号列表"
            value={val}
            onChange={(next) => {
              onValueChange(next);
              setVal(next);
            }}
          />
          <button type="button" onClick={() => setVal(["v_proj", "out_proj"])}>
            外部赋值
          </button>
          <button type="button" onClick={() => setVal(undefined)}>
            外部清空
          </button>
        </div>
      );
    }

    render(<ControlledCommaListHarness />);
    const input = screen.getByLabelText("测试逗号列表") as HTMLInputElement;
    expect(input.value).toBe("");

    // 输入末尾逗号与空格时保留草稿，不被实时过滤吞掉
    fireEvent.change(input, { target: { value: "q_proj," } });
    expect(input.value).toBe("q_proj,");
    expect(onValueChange).toHaveBeenLastCalledWith(["q_proj"]);

    fireEvent.change(input, { target: { value: "q_proj, k_proj" } });
    expect(input.value).toBe("q_proj, k_proj");
    expect(onValueChange).toHaveBeenLastCalledWith(["q_proj", "k_proj"]);

    // 仅剩空白和逗号时回调 undefined，同时保持草稿可继续编辑
    fireEvent.change(input, { target: { value: " , " } });
    expect(input.value).toBe(" , ");
    expect(onValueChange).toHaveBeenLastCalledWith(undefined);

    // 外部受控值变化时同步更新草稿
    fireEvent.click(screen.getByRole("button", { name: "外部赋值" }));
    expect(input.value).toBe("v_proj,out_proj");

    fireEvent.click(screen.getByRole("button", { name: "外部清空" }));
    expect(input.value).toBe("");
  });

  it("NodeOutputPanel 正确渲染 Kronos 回测新增指标列及 null 兜底", () => {
    const report: KronosBacktestReport = {
      run_id: "kr_run_metrics",
      model_info: {},
      holdout_start_at: "2026-09-01T00:00:00Z",
      holdout_end_at: "2026-11-01T00:00:00Z",
      mapped_horizons: {},
      horizon_metrics: {
        "1d": {
          horizon: "1d",
          sample_count: 60,
          mae: 0.0085,
          directional_accuracy: 0.55,
          gross_directional_accuracy: 0.625,
          positive_pred_rate: 0.4,
          positive_actual_rate: 0.52,
          brier_score: 0.21,
          lcb_coverage: 0.8,
          ic: 0.1234,
          rank_ic: 0.2345,
          mean_predicted_return: 0.002,
          mean_actual_return: 0.003,
        },
        "1w": {
          horizon: "1w",
          sample_count: 30,
          mae: 0.014,
          directional_accuracy: 0.48,
          gross_directional_accuracy: null,
          positive_pred_rate: null,
          positive_actual_rate: null,
          brier_score: 0.24,
          lcb_coverage: 0.75,
          ic: null,
          rank_ic: null,
          mean_predicted_return: -0.001,
          mean_actual_return: 0.001,
        },
      },
      backtest_summary: null,
    };

    render(
      <NodeOutputPanel
        pipeline="kronos"
        nodeId="backtest"
        runtime={{
          status: "success",
          enabled: true,
          output: report,
          error: null,
          durationMs: 120,
          updatedAt: "2026-11-27T08:00:00Z",
        }}
      />
    );

    expect(screen.getByText("涨跌方向")).toBeTruthy();
    expect(screen.getByText("净盈利命中")).toBeTruthy();
    expect(screen.getByText("正预测/正实际")).toBeTruthy();

    // 1d 非空指标正常格式化展示
    expect(screen.getByText("62.5%")).toBeTruthy();
    expect(screen.getByText("55.0%")).toBeTruthy();
    expect(screen.getByText("40.0% / 52.0%")).toBeTruthy();
    expect(screen.getByText("0.123 / 0.234")).toBeTruthy();

    // 1w null 字段正确兜底为 "-" 与 "- / -"
    expect(screen.getByText("48.0%")).toBeTruthy();
    const row1w = screen.getByText("1w").closest("tr");
    expect(row1w).not.toBeNull();
    const cells = Array.from(row1w!.querySelectorAll("td")).map((td) => td.textContent?.trim());
    expect(cells).toEqual(["1w", "1.400%", "-", "48.0%", "- / -", "- / -"]);
  });
});
