import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { GoldUnifiedPanel } from "../components/GoldUnifiedPanel";
import { ResearchView } from "../components/ResearchView";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("GoldUnifiedPanel & 精简 ResearchView", () => {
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

    fireEvent.click(screen.getByRole("button", { name: /提交联合训练任务/ }));
    await waitFor(() => {
      expect(onNotify).toHaveBeenCalledWith("ok", "已提交黄金联合训练任务 job_20261203_002");
    });
  });

  it("ResearchView 精简为黄金联合预测、模型注册与热切换、历史回测三个子页签", () => {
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
    expect(screen.getByRole("button", { name: /黄金联合预测/ })).toBeTruthy();
    expect(screen.getByRole("button", { name: /模型注册与热切换/ })).toBeTruthy();
    expect(screen.getByRole("button", { name: /历史回测/ })).toBeTruthy();
  });
});
