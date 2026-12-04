import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { GoldUnifiedPanel } from "../components/GoldUnifiedPanel";
import { ResearchView } from "../components/ResearchView";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("GoldUnifiedPanel 与研究流程画布", () => {
  it("渲染黄金联合模型版本核对、影子盘对照记录并支持提交单并发训练任务", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url.startsWith("/api/v1/models/gold-unified/status") && method === "GET") {
        return new Response(
          JSON.stringify({
            version_verification: {
              family: "gold_unified",
              instrument_id: "ALL",
              target_model_id: "gold_unified_v1",
              active_model_id: "gold_unified_v1",
              matched: true,
            },
            active_model_info: { version_id: "gold_unified_v1" },
            shadow_challenger_info: { version_id: "gold_unified_v2" },
            shadow_records: [
              {
                as_of: "2026-12-03T01:00:00Z",
                horizon: "1d",
                primary_expected_net_return: 0.008,
                challenger_expected_net_return: 0.0095,
                expected_return_diff: 0.0015,
                primary_model_version: "gold_unified_v1",
                challenger_model_version: "gold_unified_v2",
              },
            ],
            jobs: [
              {
                job_id: "job_20261203_001",
                job_type: "gold_unified_train",
                status: "succeeded",
                progress: 1.0,
                pid: 1234,
                request_json: "{}",
                artifact_dir: "data/models/gold_unified/gold_unified_v1",
                result_json: null,
                error: null,
                created_at: "2026-12-03T00:00:00Z",
                updated_at: "2026-12-03T00:10:00Z",
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/v1/models/gold-unified/jobs" && method === "POST") {
        return new Response(
          JSON.stringify({
            job_id: "job_20261203_002",
            job_type: "gold_unified_train",
            status: "queued",
            progress: 0.0,
            pid: null,
            request_json: "{}",
            artifact_dir: null,
            result_json: null,
            error: null,
            created_at: "2026-12-03T01:00:00Z",
            updated_at: "2026-12-03T01:00:00Z",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({}), { status: 200, headers: { "Content-Type": "application/json" } });
    });
    vi.stubGlobal("fetch", fetchMock);

    const onNotify = vi.fn();
    render(<GoldUnifiedPanel onNotify={onNotify} />);

    expect(await screen.findByText("目标与生效版本一致")).toBeTruthy();
    expect(screen.getByText("job_20261203_001")).toBeTruthy();
    expect(screen.getByText("0.800%")).toBeTruthy();

    fireEvent.change(screen.getByLabelText("训练比例"), { target: { value: "0.85" } });
    fireEvent.click(screen.getByRole("button", { name: /提交联合训练任务/ }));
    expect(onNotify).toHaveBeenCalledWith("error", expect.stringContaining("两者之和须小于 0.95"));
    expect(fetchMock.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(0);

    fireEvent.change(screen.getByLabelText("训练比例"), { target: { value: "0.7" } });
    fireEvent.change(screen.getByLabelText("校准比例"), { target: { value: "0.12" } });
    fireEvent.change(screen.getByLabelText("主干检查点校验值"), { target: { value: "checkpoint_a" } });
    fireEvent.change(screen.getByLabelText("特征版本"), { target: { value: "feature_a" } });
    fireEvent.change(screen.getByLabelText("标签版本"), { target: { value: "label_a" } });
    fireEvent.change(screen.getByLabelText("最低校准样本数"), { target: { value: "20" } });
    fireEvent.change(screen.getByLabelText("随机种子"), { target: { value: "23" } });
    fireEvent.click(screen.getByRole("checkbox", { name: "4h" }));
    fireEvent.click(screen.getByRole("button", { name: /提交联合训练任务/ }));
    await waitFor(() => {
      expect(onNotify).toHaveBeenCalledWith("ok", "已提交黄金联合训练任务 job_20261203_002");
    });
    const post = fetchMock.mock.calls.find(([, init]) => init?.method === "POST");
    expect(JSON.parse(String(post?.[1]?.body))).toEqual({
      snapshot_id: "gold_snap_latest",
      backbone_family: "timesfm",
      backbone_checkpoint_sha256: "checkpoint_a",
      feature_version: "feature_a",
      label_version: "label_a",
      horizons: ["1h", "4h", "1d", "1w"],
      train_ratio: 0.7,
      cal_ratio: 0.12,
      num_boost_round: 40,
      min_cal_samples: 20,
      seed: 23,
    });
  });

  it("主流程节点说明输入与产出，并保留分布在不同节点的实验参数", () => {
    vi.stubGlobal("ResizeObserver", class {
      observe() {}
      unobserve() {}
      disconnect() {}
    });
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify([]), { status: 200, headers: { "Content-Type": "application/json" } })),
    );
    render(
      <ResearchView
        busyAction={null}
        backtestResult={null}
        onNotify={vi.fn()}
        onRunBacktest={vi.fn()}
      />,
    );
    const market = screen.getByRole("button", { name: "多周期数据集" });
    expect(market.getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(market);
    expect(screen.getByText("读取", { exact: true })).toBeTruthy();
    expect(screen.getByText("产出", { exact: true })).toBeTruthy();
    fireEvent.change(screen.getByLabelText("K 线来源"), { target: { value: "edited_source" } });

    fireEvent.click(screen.getByRole("button", { name: "LightGBM 标的与周期决策矩阵" }));
    expect(screen.getByLabelText("融合学习率")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "黄金联合训练" }));
    fireEvent.change(screen.getByLabelText("冻结 PIT 快照 ID"), { target: { value: "edited_snapshot" } });

    fireEvent.click(screen.getByRole("button", { name: "关闭节点面板" }));
    expect(screen.queryByRole("button", { name: "提交联合训练任务" })).toBeNull();
    fireEvent.click(market);
    expect(screen.getByDisplayValue("edited_source")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "LightGBM 标的与周期决策矩阵" }));
    expect(screen.getByDisplayValue("edited_snapshot")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "回测与验收" }));
    fireEvent.click(screen.getByRole("button", { name: "独立 PIT 回测" }));
    expect(screen.getByRole("button", { name: "运行回测" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "提交联合训练任务" })).toBeNull();
  });
});
