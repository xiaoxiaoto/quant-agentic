import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ModelRegistryPanel } from "../components/ModelRegistryPanel";

const mockStatus = {
  predictor: {
    model_version: "fusion_czbank_v2",
    backend: "fusion",
    instrument_id: "CZBANK_GOLD",
    parent_model_ids: ["hmm_czbank_v1"],
    is_calibrated: true,
  },
  timesfm: { enabled: true, loaded: true },
  news_llm: { enabled: true, model: "gpt-4o-mini", framework: "pydantic-ai" },
};

const mockRegistry = [
  {
    model_id: "fusion_czbank_v2",
    family: "fusion_lgb",
    instrument_id: "CZBANK_GOLD",
    artifact_dir: "data/models/fusion_lgb/fusion_czbank_v2",
    checksum_sha256: "abcdef1234567890abcdef",
    parent_model_ids: ["hmm_czbank_v1"],
    data_cutoff_at: "2026-12-01T00:00:00+00:00",
    calibrated_until: "2026-12-02T00:00:00+00:00",
    metrics: { feature_count: 6 },
    stage: "champion",
    created_at: "2026-12-02T01:00:00+00:00",
    updated_at: "2026-12-02T02:00:00+00:00",
  },
  {
    model_id: "fusion_czbank_v1",
    family: "fusion_lgb",
    instrument_id: "CZBANK_GOLD",
    artifact_dir: "data/models/fusion_lgb/fusion_czbank_v1",
    checksum_sha256: "123456abcdef7890123456",
    parent_model_ids: ["hmm_czbank_v1"],
    data_cutoff_at: "2026-11-25T00:00:00+00:00",
    calibrated_until: "2026-11-26T00:00:00+00:00",
    metrics: { feature_count: 6 },
    stage: "rollback",
    created_at: "2026-11-26T01:00:00+00:00",
    updated_at: "2026-12-01T02:00:00+00:00",
  },
];

const mockExperiments = [
  {
    run_id: "fusion_czbank_v2",
    experiment_code: "E06",
    backend: "fusion",
    instrument_id: "CZBANK_GOLD",
    metrics: { feature_count: 6, group_dropout_rate: 0.15 },
    notes: "双底座融合验证",
    created_at: "2026-12-02T02:00:00+00:00",
  },
];

describe("ModelRegistryPanel", () => {
  const fetchMock = vi.fn();

  beforeEach(() => {
    vi.stubGlobal("fetch", fetchMock);
    fetchMock.mockImplementation((input: string | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url.startsWith("/api/v1/models/status")) {
        return Promise.resolve(new Response(JSON.stringify(mockStatus), { status: 200 }));
      }
      if (url.startsWith("/api/v1/models/registry")) {
        return Promise.resolve(new Response(JSON.stringify(mockRegistry), { status: 200 }));
      }
      if (url.startsWith("/api/v1/models/experiments")) {
        return Promise.resolve(new Response(JSON.stringify(mockExperiments), { status: 200 }));
      }
      if (url.startsWith("/api/v1/models/training-jobs")) {
        return Promise.resolve(
          new Response(
            JSON.stringify([
              {
                job_id: "job_fusion_001",
                job_type: "full_fusion_pipeline",
                status: "succeeded",
                progress: 1.0,
                pid: 4321,
                request_json: "{}",
                artifact_dir: "data/models/fusion_lgb/fusion_czbank_v2",
                result_json: null,
                error: null,
                created_at: "2026-12-06T00:00:00+00:00",
                updated_at: "2026-12-06T00:05:00+00:00",
              },
            ]),
            { status: 200 },
          ),
        );
      }
      if (url.startsWith("/api/v1/models/fusion/pipeline/defaults")) {
        const parsed = new URL(url, "http://localhost");
        const inst = parsed.searchParams.get("instrument_id") ?? "CZBANK_GOLD";
        const product =
          parsed.searchParams.get("kline_product") ??
          (inst === "SGE_AU9999" ? "SGE-Au99.99" : inst === "CZBANK_GOLD" ? "CMBC-JCJ" : "WG-XAUUSD");
        const interval = parsed.searchParams.get("kline_interval") ?? "day";
        if (inst === "SGE_AU9999" && product === "WG-JDAU" && interval === "day") {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                instrument_id: "SGE_AU9999",
                kline_product: "WG-JDAU",
                kline_interval: "day",
                source: "preset_report",
                reason: null,
                defaults: {
                  evaluation_mode: "research",
                  instrument_id: "SGE_AU9999",
                  kline_product: "WG-JDAU",
                  kline_interval: "day",
                  kline_source: "jd_public_kline",
                  as_of: "2026-11-26T07:30:00+00:00",
                  horizons: ["1d"],
                  spread_pct: 0.002,
                  enable_hmm: false,
                  hmm_n_states: 3,
                  group_dropout_rate: 0.15,
                  num_boost_round: 60,
                  learning_rate: 0.06,
                  lambda_downside: 0.5,
                  lambda_uncertainty: 1.0,
                  entry_threshold: 0.0,
                  exit_threshold: -0.0025,
                  hmm_switch_prob_threshold: 0.35,
                  hmm_entry_penalty: 0.002,
                  max_gold_exposure_pct: 0.6,
                  proposed_position_pct: 0.25,
                  other_instruments_exposure_cny: 0.0,
                  cooldown_seconds: 0,
                  seed: 42,
                  preset_run_id: "fsearch_sge_jdau_preset",
                  auto_promote: false,
                },
                preset_report: {
                  run_id: "fsearch_sge_jdau_preset",
                  schema_version: "fusion_pipeline_search_v1",
                  kline_source: "jd_public_kline",
                  as_of: "2026-11-26T07:30:00+00:00",
                  data_hash: "11223344556677889900",
                  total_bars: 500,
                  executed_at: "2026-12-03T01:00:00+00:00",
                },
              }),
              { status: 200 },
            ),
          );
        }
        if (inst === "SGE_AU9999" && product === "SGE-Au99.99" && interval === "day") {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                instrument_id: "SGE_AU9999",
                kline_product: "SGE-Au99.99",
                kline_interval: "day",
                source: "preset_report",
                reason: null,
                defaults: {
                  evaluation_mode: "research",
                  instrument_id: "SGE_AU9999",
                  kline_product: "SGE-Au99.99",
                  kline_interval: "day",
                  kline_source: "sge_daily",
                  as_of: "2026-11-26T07:30:00+00:00",
                  horizons: ["1d", "3d", "1w"],
                  spread_pct: 0.002,
                  enable_hmm: true,
                  hmm_n_states: 4,
                  group_dropout_rate: 0.15,
                  num_boost_round: 120,
                  learning_rate: 0.03,
                  lambda_downside: 1.0,
                  lambda_uncertainty: 0.5,
                  entry_threshold: 0.001,
                  exit_threshold: -0.004,
                  hmm_switch_prob_threshold: 0.5,
                  hmm_entry_penalty: 0.001,
                  max_gold_exposure_pct: 0.45,
                  proposed_position_pct: 0.4,
                  other_instruments_exposure_cny: 0.0,
                  cooldown_seconds: 259200,
                  auto_promote: false,
                },
                preset_report: {
                  run_id: "fsearch_sge_preset_1",
                  schema_version: "fusion_pipeline_search_v1",
                  kline_source: "sge_daily",
                  as_of: "2026-11-26T07:30:00+00:00",
                  data_hash: "abcdef1234567890abcdef",
                  total_bars: 2394,
                  validation_start_time: "2021-01-01T00:00:00+00:00",
                  validation_end_time: "2023-12-31T00:00:00+00:00",
                  holdout_start_time: "2024-01-01T00:00:00+00:00",
                  holdout_end_time: "2026-11-26T00:00:00+00:00",
                  holdout_e11_return_pct: 5.2,
                  holdout_e11_max_drawdown_pct: 1.8,
                  holdout_e11_sharpe_ratio: 1.4,
                  holdout_e11_trade_count: 6,
                  holdout_baseline_e11_return_pct: 2.1,
                  holdout_e00_return_pct: 3.0,
                  holdout_e01_return_pct: 2.8,
                  factor_coverage: { timesfm: 0, kronos: 0, hmm: 1, tabular: 1 },
                  executed_at: "2026-12-03T01:00:00+00:00",
                },
              }),
              { status: 200 },
            ),
          );
        }
        return Promise.resolve(
          new Response(
            JSON.stringify({
              instrument_id: inst,
              kline_product: product,
              kline_interval: interval,
              source: "builtin_default",
              reason: "当前作用域未配置推荐报告，使用内置默认研究参数",
              defaults: {
                evaluation_mode: "registered",
                instrument_id: inst,
                kline_product: product,
                kline_interval: interval,
                kline_source: null,
                as_of: null,
                horizons: interval === "day" ? ["1d", "1w"] : ["4h", "1d"],
                spread_pct: 0.002,
                enable_hmm: true,
                hmm_n_states: 3,
                group_dropout_rate: 0.15,
                num_boost_round: 80,
                learning_rate: 0.03,
                lambda_downside: 0.5,
                lambda_uncertainty: 0.5,
                entry_threshold: 0.0,
                exit_threshold: -0.0025,
                hmm_switch_prob_threshold: 0.35,
                hmm_entry_penalty: 0.002,
                max_gold_exposure_pct: 0.6,
                proposed_position_pct: 0.5,
                other_instruments_exposure_cny: 0.0,
                cooldown_seconds: 86400,
                auto_promote: false,
              },
              preset_report: null,
            }),
            { status: 200 },
          ),
        );
      }
      if (url === "/api/v1/models/promote" && method === "POST") {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              model_id: "fusion_czbank_v1",
              family: "fusion_lgb",
              instrument_id: "CZBANK_GOLD",
              swap_mode: "lightweight",
              stage: "champion",
            }),
            { status: 200 },
          ),
        );
      }
      if (url === "/api/v1/models/rollback" && method === "POST") {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              model_id: "fusion_czbank_v1",
              family: "fusion_lgb",
              instrument_id: "CZBANK_GOLD",
              swap_mode: "lightweight",
              stage: "champion",
            }),
            { status: 200 },
          ),
        );
      }
      if (url === "/api/v1/models/fusion/pipeline" && method === "POST") {
        const reqBody = init?.body ? JSON.parse(String(init.body)) : {};
        return Promise.resolve(
          new Response(
            JSON.stringify({
              run_id: "fullpipe_czbank_test",
              evaluation_mode: reqBody.evaluation_mode ?? "registered",
              instrument_id: reqBody.instrument_id ?? "CZBANK_GOLD",
              kline_product: reqBody.kline_product ?? "CMBC-JCJ",
              kline_interval: reqBody.kline_interval ?? "day",
              kline_source: reqBody.kline_source ?? null,
              as_of: reqBody.as_of ?? null,
              data_hash: "abcdef1234567890abcdef",
              buy_fee_rate: 0.0005,
              sell_fee_rate: 0.0005,
              preset_verification_status: reqBody.preset_run_id ? "matched" : "not_applicable",
              preset_invalidation_reasons: [],
              total_bars: 120,
              train_bars: 84,
              test_bars: 31,
              oof_factors_written: 140,
              registered_model_ids: ["hmm_czbank_v1", "fusion_czbank_v3"],
              degradation_check_passed: true,
              e11_beats_baseline: true,
              promoted: false,
              effective_request: reqBody,
              stages: [{ stage: "Stage A · HMM", title: "因果 HMM", status: "ok", detail: "完成" }],
              ablations: [
                {
                  experiment_code: "E00",
                  name: "买入持有基线",
                  backend: "buy_and_hold",
                  total_net_return_pct: 1.2,
                  sharpe_ratio: 0.8,
                  max_drawdown_pct: 2.1,
                  win_rate: 1.0,
                  trade_count: 1,
                  fee_drag_pct: 0.6,
                  blocked_by_state_or_risk: 0,
                },
                {
                  experiment_code: "E11",
                  name: "完整主流程（融合 + HMM + 状态机 + 组合风控）",
                  backend: "full_pipeline",
                  total_net_return_pct: 2.45,
                  sharpe_ratio: 1.65,
                  max_drawdown_pct: 1.1,
                  win_rate: 0.75,
                  trade_count: 4,
                  fee_drag_pct: 1.2,
                  blocked_by_state_or_risk: 2,
                },
              ],
              executed_at: "2026-12-03T01:30:00+00:00",
            }),
            { status: 200 },
          ),
        );
      }
      return Promise.resolve(new Response(JSON.stringify({ detail: "not found" }), { status: 404 }));
    });
  });

  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
    fetchMock.mockReset();
  });

  it("renders fusion backend status, SQLite registry entries, and ablation table, and supports promote/rollback", async () => {
    const onNotify = vi.fn();
    render(<ModelRegistryPanel onNotify={onNotify} />);

    expect(await screen.findByText("多模型两级融合 (Fusion)")).toBeTruthy();
    expect(screen.getByText("E06")).toBeTruthy();
    expect(screen.getAllByText("fusion_czbank_v2").length).toBeGreaterThanOrEqual(1);

    fireEvent.click(screen.getByRole("button", { name: "晋升" }));
    await waitFor(() => {
      expect(onNotify).toHaveBeenCalledWith("ok", expect.stringContaining("fusion_czbank_v1"));
    });

    fireEvent.click(screen.getByRole("button", { name: "回滚" }));
    await waitFor(() => {
      expect(onNotify).toHaveBeenCalledWith("ok", expect.stringContaining("已回滚 CZBANK_GOLD"));
    });

    const promoteCall = fetchMock.mock.calls.find(([url]) => String(url).endsWith("/models/promote"));
    const rollbackCall = fetchMock.mock.calls.find(([url]) => String(url).endsWith("/models/rollback"));
    expect(JSON.parse(String(promoteCall?.[1]?.body))).toEqual({ model_id: "fusion_czbank_v1" });
    expect(JSON.parse(String(rollbackCall?.[1]?.body))).toEqual({ family: "fusion_lgb", instrument_id: "CZBANK_GOLD" });

    fireEvent.click(screen.getByRole("button", { name: "运行全流程实验" }));
    expect(await screen.findByText("完整主流程（融合 + HMM + 状态机 + 组合风控）")).toBeTruthy();
    expect(screen.getByText("+2.45%")).toBeTruthy();
  });

  it("loads preset defaults, submits manual overrides, restores recommended params, and ignores stale scope responses", async () => {
    const onNotify = vi.fn();
    render(<ModelRegistryPanel onNotify={onNotify} />);

    // 初始 CZBANK_GOLD 使用内置默认，显示自动晋升勾选框
    expect(await screen.findByText("内置默认研究参数")).toBeTruthy();
    expect(screen.getByLabelText("达标自动晋升 Champion")).toBeTruthy();

    // 切换至 SGE_AU9999，自动预填推荐研究参数并禁用自动晋升
    fireEvent.change(screen.getByLabelText("全流程实验标的"), { target: { value: "SGE_AU9999" } });
    expect(await screen.findByText("已配置验收推荐参数（严格研究模式）")).toBeTruthy();
    expect((screen.getByLabelText("达标自动晋升 Champion") as HTMLInputElement).disabled).toBe(true);
    expect((screen.getByLabelText("融合迭代轮数") as HTMLInputElement).value).toBe("120");
    expect((screen.getByLabelText("冷却时长") as HTMLInputElement).value).toBe("259200");

    // 手动覆盖迭代轮数、仲裁下行惩罚与 HMM 开仓惩罚并提交，断言请求与回放结果区均显示完整覆盖值
    fireEvent.change(screen.getByLabelText("融合迭代轮数"), { target: { value: "40" } });
    fireEvent.change(screen.getByLabelText("下行惩罚系数"), { target: { value: "1.5" } });
    fireEvent.change(screen.getByLabelText("HMM 开仓惩罚"), { target: { value: "0.003" } });
    fireEvent.change(screen.getByLabelText("模拟双边点差比例"), { target: { value: "0.0035" } });
    fireEvent.change(screen.getByLabelText("因子组置空比例"), { target: { value: "0.22" } });
    fireEvent.change(screen.getByLabelText("其他黄金敞口（元）"), { target: { value: "100" } });

    const cutoff = screen.getByLabelText("快照截止时间（带时区）") as HTMLInputElement;
    const presetCutoff = cutoff.value;
    fireEvent.change(cutoff, { target: { value: "2026-01-01T00:00:00" } });
    fireEvent.click(screen.getByRole("button", { name: "运行全流程实验" }));
    expect(onNotify).toHaveBeenCalledWith("error", expect.stringContaining("须包含时区"));
    expect(fetchMock.mock.calls.some(([, init]) => init?.method === "POST")).toBe(false);

    fireEvent.change(cutoff, { target: { value: presetCutoff } });
    fireEvent.click(screen.getByRole("button", { name: "运行全流程实验" }));
    await waitFor(() => {
      const postCall = fetchMock.mock.calls.find(
        ([u, init]) => String(u) === "/api/v1/models/fusion/pipeline" && init?.method === "POST",
      );
      expect(postCall).toBeTruthy();
      const sent = JSON.parse(String(postCall?.[1]?.body));
      expect(sent.evaluation_mode).toBe("research");
      expect(sent.kline_product).toBe("SGE-Au99.99");
      expect(sent.kline_source).toBe("sge_daily");
      expect(sent.num_boost_round).toBe(40);
      expect(sent.lambda_downside).toBe(1.5);
      expect(sent.hmm_entry_penalty).toBe(0.003);
      expect(sent.cooldown_seconds).toBe(259200);
      expect(sent.auto_promote).toBe(false);
      expect(sent.spread_pct).toBe(0.0035);
      expect(sent.group_dropout_rate).toBe(0.22);
      expect(sent.other_instruments_exposure_cny).toBe(100);
      expect(sent.seed).toBe(42);
    });
    expect(await screen.findByText(/λ₁=1\.5/)).toBeTruthy();
    expect(screen.getByText(/hmmPenalty=0\.003/)).toBeTruthy();

    // 点击「恢复推荐参数」应恢复至 120
    fireEvent.click(screen.getByRole("button", { name: "恢复推荐参数" }));
    expect((screen.getByLabelText("融合迭代轮数") as HTMLInputElement).value).toBe("120");

    // 同一标的与周期下切换非默认 K 线品种 WG-JDAU，应加载对应推荐（rounds=60）
    fireEvent.change(screen.getByLabelText("全流程实验 K 线品种"), { target: { value: "WG-JDAU" } });
    await waitFor(() => {
      expect((screen.getByLabelText("融合迭代轮数") as HTMLInputElement).value).toBe("60");
    });

    // 验证旧品种延迟响应不能覆盖新品种表单
    const deferred: { resolve?: (res: Response) => void } = {};
    const baseImpl = fetchMock.getMockImplementation()!;
    fetchMock.mockImplementation((input: string | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes("/api/v1/models/fusion/pipeline/defaults") && url.includes("kline_product=SGE-Au99.99")) {
        return new Promise<Response>((resolve) => {
          deferred.resolve = resolve;
        });
      }
      return baseImpl(input, init);
    });

    fireEvent.change(screen.getByLabelText("全流程实验 K 线品种"), { target: { value: "SGE-Au99.99" } });
    fireEvent.change(screen.getByLabelText("全流程实验 K 线品种"), { target: { value: "WG-JDAU" } });
    await waitFor(() => {
      expect((screen.getByLabelText("融合迭代轮数") as HTMLInputElement).value).toBe("60");
    });

    // 迟到的 SGE-Au99.99 响应到达后，不得把 WG-JDAU 的 60 轮覆盖成 120
    deferred.resolve?.(
      new Response(
        JSON.stringify({
          instrument_id: "SGE_AU9999",
          kline_product: "SGE-Au99.99",
          kline_interval: "day",
          source: "preset_report",
          defaults: {
            evaluation_mode: "research",
            instrument_id: "SGE_AU9999",
            kline_product: "SGE-Au99.99",
            kline_interval: "day",
            horizons: ["1d", "1w"],
            num_boost_round: 120,
          },
          preset_report: null,
        }),
        { status: 200 },
      ),
    );
    await new Promise((r) => setTimeout(r, 20));
    expect((screen.getByLabelText("融合迭代轮数") as HTMLInputElement).value).toBe("60");
  });

  it("渲染统一持久化训练任务，并支持提交盘型/底座/动态风控新参数及展示盘型执行诊断", async () => {
    const baseImpl = fetchMock.getMockImplementation()!;
    fetchMock.mockImplementation((input: string | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/v1/models/fusion/pipeline" && init?.method === "POST") {
        const body = JSON.parse(String(init.body));
        return Promise.resolve(
          new Response(
            JSON.stringify({
              run_id: "fexp_session_diag_01",
              evaluation_mode: body.evaluation_mode ?? "registered",
              instrument_id: body.instrument_id,
              kline_product: body.kline_product ?? "CMBC-JCJ",
              kline_interval: body.kline_interval,
              total_bars: 300,
              train_bars: 200,
              test_bars: 100,
              oof_factors_written: 100,
              registered_model_ids: [],
              degradation_check_passed: true,
              e11_beats_baseline: true,
              promoted: false,
              effective_request: body,
              session_mode: body.session_mode,
              session_ablation: body.session_ablation,
              session_diagnostics: {
                session_mode: "fused",
                session_ablation: "cross_session_factors",
                total_bars: 100,
                unique_decision_timestamps: 96,
                duplicate_overlap_timestamps_removed: 4,
                allowed_entry_timestamps: 80,
                execution_verified: true,
                unverified_sessions: [],
                by_session: [
                  {
                    bucket: "eu_us_overlap",
                    sample_count: 24,
                    decision_count: 20,
                    tradable_bar_count: 24,
                    tradable_coverage: 1.0,
                    bank_quote_bar_count: 24,
                    bank_quote_coverage: 1.0,
                    execution_verified: true,
                    avg_spread_pct: 0.0018,
                    avg_slippage_bps: 1.2,
                    overnight_gap_count: 0,
                    avg_abs_overnight_gap_pct: 0,
                    max_abs_overnight_gap_pct: 0,
                    observed_bid_ask_bar_count: 24,
                    observed_bid_ask_coverage: 1.0,
                    observed_bid_ask_spread_pct: 0.0018,
                  },
                ],
                observed_bid_ask_spread_pct: 0.0018,
                observed_bid_ask_coverage: 1.0,
              },
              stages: [],
              ablations: [
                {
                  experiment_code: "E11",
                  name: "全流程融合",
                  backend: "fusion",
                  total_net_return_pct: 2.35,
                  sharpe_ratio: 1.42,
                  max_drawdown_pct: 0.88,
                  win_rate: 0.6,
                  trade_count: 5,
                  fee_drag_pct: 0.2,
                  blocked_by_state_or_risk: 1,
                  realized_net_pnl_cny: 2350.5,
                  turnover_ratio: 1.25,
                  execution_accepted: true,
                },
              ],
              executed_at: "2026-12-06T01:00:00+00:00",
            }),
            { status: 200 },
          ),
        );
      }
      return baseImpl(input, init);
    });

    const onNotify = vi.fn();
    render(<ModelRegistryPanel onNotify={onNotify} />);

    // 统一持久化训练任务表应正确展示任务 ID 与类型
    expect(await screen.findByText("job_fusion_001")).toBeTruthy();
    expect(screen.getByText("full_fusion_pipeline")).toBeTruthy();

    fireEvent.change(screen.getByLabelText("底座因子消融组"), { target: { value: "timesfm_only" } });
    fireEvent.change(screen.getByLabelText("盘型模式"), { target: { value: "fused" } });
    fireEvent.change(screen.getByLabelText("盘段因子消融"), { target: { value: "cross_session_factors" } });
    fireEvent.change(screen.getByLabelText("波动率自适应阈值缩放"), { target: { value: "1.2" } });
    fireEvent.change(screen.getByLabelText("动态追踪止损倍数"), { target: { value: "2.5" } });
    fireEvent.change(screen.getByLabelText("止损止盈波动率尺度"), { target: { value: "daily_atr" } });
    fireEvent.change(screen.getByLabelText("最长持仓自然日（留空不限）"), { target: { value: "14" } });

    fireEvent.click(screen.getByRole("button", { name: "运行全流程实验" }));

    await waitFor(() => {
      const postCall = fetchMock.mock.calls.find(
        ([u, init]) => String(u) === "/api/v1/models/fusion/pipeline" && init?.method === "POST",
      );
      expect(postCall).toBeTruthy();
      const sent = JSON.parse(String(postCall?.[1]?.body));
      expect(sent.base_factor_group).toBe("timesfm_only");
      expect(sent.session_mode).toBe("fused");
      expect(sent.session_ablation).toBe("cross_session_factors");
      expect(sent.vol_adaptive_threshold_scale).toBe(1.2);
      expect(sent.trailing_stop_vol_mult).toBe(2.5);
      expect(sent.trailing_stop_vol_scale).toBe("daily_atr");
      expect(sent.max_holding_days).toBe(14);
      expect(sent.regime_drawdown_gate_pct).toBe(0.03);
      expect(sent.regime_drawdown_force_exit).toBe(true);
      expect(sent.regime_drawdown_reentry_ratio).toBe(0.33);
      expect(sent.allow_horizon_rollover).toBe(true);
      expect(sent.proposed_position_pct).toBe(0.8);
      expect(sent.max_gold_exposure_pct).toBe(0.85);
      expect(sent.cooldown_seconds).toBe(259200);
    });

    // 切换欧盘时应自动加载欧盘专属默认参数（含 25 日均线门控与 2 态 HMM）
    fireEvent.change(screen.getByLabelText("盘型模式"), { target: { value: "europe" } });
    expect((screen.getByLabelText("日均线趋势门控（交易日）") as HTMLInputElement).value).toBe("25");
    expect((screen.getByLabelText("HMM 状态数") as HTMLInputElement).value).toBe("2");
    expect((screen.getByLabelText("冷却时长") as HTMLInputElement).value).toBe("86400");
    expect((screen.getByLabelText("回撤门控破位主动退出") as HTMLInputElement).checked).toBe(true);
    expect((screen.getByLabelText("持有期到期顺延（不强制换手）") as HTMLInputElement).checked).toBe(true);

    expect(await screen.findByText(/盘型与分盘执行诊断/)).toBeTruthy();
    expect(screen.getByText("真实银行报价已验证")).toBeTruthy();
    expect(screen.getByText("欧美重叠")).toBeTruthy();
    expect(screen.getByText(/净利 ¥2350\.50/)).toBeTruthy();
  });
});
