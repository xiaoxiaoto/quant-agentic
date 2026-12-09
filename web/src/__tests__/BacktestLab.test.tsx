import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { BacktestSummary } from "../api/types";
import { BacktestLab } from "../components/BacktestLab";

const {
  createChartMock,
  setDataMock,
  fitContentMock,
  applyOptionsMock,
  removeMock,
} = vi.hoisted(() => ({
  createChartMock: vi.fn(),
  setDataMock: vi.fn(),
  fitContentMock: vi.fn(),
  applyOptionsMock: vi.fn(),
  removeMock: vi.fn(),
}));

vi.mock("lightweight-charts", () => ({
  ColorType: { Solid: "solid" },
  HistogramSeries: "histogram",
  createChart: (element: unknown, options: unknown) => {
    createChartMock(element, options);
    return {
      addSeries: () => ({
        setData: (data: unknown) => setDataMock(data),
      }),
      timeScale: () => ({ fitContent: fitContentMock }),
      applyOptions: applyOptionsMock,
      remove: removeMock,
    };
  },
}));

const MOCK_RESULT: BacktestSummary = {
  product_code: "CMBC-JCJ",
  quote_count: 120,
  kline_interval: "day",
  kline_bars: [],
  shadow_report: {
    initial_cash: 100000,
    final_equity: 103500,
    total_return_pct: 0.035,
    annualized_return_pct: 0.14,
    max_drawdown_pct: 0.012,
    sharpe_ratio: 1.45,
    total_trades: 6,
    win_rate: 0.67,
    total_fees_cny: 18,
    summary: "ok",
    trades: [],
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
      {
        strategy_name: "定投",
        final_equity: 102200,
        total_return_pct: 0.022,
        annualized_return_pct: 0.088,
        max_drawdown_pct: 0.018,
        sharpe_ratio: 1.1,
        total_trades: 12,
        total_fee_cny: 12,
      },
    ],
    best_strategy: "定投",
    summary: "ok",
  },
  excess_return_vs_buy_and_hold: 0.017,
  excess_return_vs_dca: 0.013,
};

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  createChartMock.mockReset();
  setDataMock.mockReset();
  fitContentMock.mockReset();
  applyOptionsMock.mockReset();
  removeMock.mockReset();
});

describe("BacktestLab", () => {
  it("校验起止时区与顺序，并将全部回测参数交给运行入口", () => {
    const onRunBacktest = vi.fn();
    render(<BacktestLab busyAction={null} result={null} onRunBacktest={onRunBacktest} view="parameters" />);
    const start = screen.getByLabelText("开始时间（带时区）");
    const end = screen.getByLabelText("结束时间（带时区）");
    const run = screen.getByRole("button", { name: "运行回测" });
    fireEvent.change(start, { target: { value: "2026-01-02T10:00:00" } });
    fireEvent.click(run);
    expect(screen.getByRole("alert").textContent).toContain("须包含时区");

    fireEvent.change(start, { target: { value: "2026-01-02T10:00:00+08:00" } });
    fireEvent.change(end, { target: { value: "2026-01-02T01:00:00Z" } });
    fireEvent.click(run);
    expect(screen.getByRole("alert").textContent).toContain("不得晚于结束时间");
    expect(onRunBacktest).not.toHaveBeenCalled();

    fireEvent.change(end, { target: { value: "2026-01-02T03:00:00Z" } });
    fireEvent.change(screen.getByLabelText("行情品种编码"), { target: { value: "CMBC-JCJ" } });
    fireEvent.change(screen.getByLabelText("离线行情 JSONL 文件"), { target: { value: "quotes/sample.jsonl" } });
    fireEvent.change(screen.getByLabelText("模型产物目录"), { target: { value: "models/test" } });
    fireEvent.change(screen.getByLabelText("开仓净收益门槛"), { target: { value: "-0.001" } });
    fireEvent.click(screen.getByLabelText("允许跨标的或跨来源"));
    fireEvent.change(screen.getByLabelText("收益置信下界闸门（LCB）"), { target: { value: "disabled" } });
    fireEvent.click(screen.getByLabelText("启用实时新闻风控"));
    fireEvent.click(run);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(onRunBacktest).toHaveBeenCalledWith({
      product_code: "CMBC-JCJ",
      start_time: "2026-01-02T10:00:00+08:00",
      end_time: "2026-01-02T03:00:00Z",
      quotes_file: "quotes/sample.jsonl",
      model_dir: "models/test",
      initial_cash: 100000,
      trade_grams: 2,
      dca_step_interval: 5,
      edge_threshold: -0.001,
      allow_cross_source: true,
      use_lcb_gate: false,
      apply_news_risk: true,
    });
  });

  it("默认留空开仓门槛与 LCB 闸门时继承决策引擎策略（不覆盖传参）", () => {
    const onRunBacktest = vi.fn();
    render(<BacktestLab busyAction={null} result={null} onRunBacktest={onRunBacktest} view="parameters" />);
    fireEvent.click(screen.getByRole("button", { name: "运行回测" }));
    expect(onRunBacktest).toHaveBeenCalledWith(
      expect.objectContaining({
        edge_threshold: undefined,
        use_lcb_gate: undefined,
      }),
    );
  });
  it("开启柱状图 autoSize 并为容器保留显式高度，避免隐藏状态下 window resize 将宽度置为 0", () => {
    const { unmount } = render(
      <BacktestLab busyAction={null} result={MOCK_RESULT} onRunBacktest={vi.fn()} />
    );

    expect(createChartMock).toHaveBeenCalledTimes(1);
    const [containerEl, chartOptions] = createChartMock.mock.calls[0] as [
      HTMLDivElement,
      { autoSize?: boolean; height?: number },
    ];
    expect(chartOptions.autoSize).toBe(true);
    expect(chartOptions.height).toBe(220);
    expect(containerEl.style.height).toBe("220px");
    expect(setDataMock).toHaveBeenCalledTimes(1);
    expect(fitContentMock).toHaveBeenCalledTimes(1);

    // 模拟隐藏状态下窗口缩放：不再通过 window resize 读取 clientWidth 覆盖为 0
    act(() => {
      window.dispatchEvent(new Event("resize"));
    });
    expect(applyOptionsMock).not.toHaveBeenCalled();

    unmount();
    expect(removeMock).toHaveBeenCalledTimes(1);
  });

  it("容器从隐藏宽度 0 恢复为可见尺寸时通过 ResizeObserver 重新适配时间轴", () => {
    let observerCallback: ResizeObserverCallback | null = null;
    const observeMock = vi.fn();
    const disconnectMock = vi.fn();
    const rafCallbacks: FrameRequestCallback[] = [];

    class MockResizeObserver {
      constructor(cb: ResizeObserverCallback) {
        observerCallback = cb;
      }
      observe = observeMock;
      unobserve = vi.fn();
      disconnect = disconnectMock;
    }

    vi.stubGlobal("ResizeObserver", MockResizeObserver);
    vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => {
      rafCallbacks.push(cb);
      return rafCallbacks.length;
    });
    const cancelRafSpy = vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => {});

    const { unmount } = render(
      <BacktestLab busyAction={null} result={MOCK_RESULT} onRunBacktest={vi.fn()} />
    );

    expect(observeMock).toHaveBeenCalledTimes(1);
    expect(fitContentMock).toHaveBeenCalledTimes(1);
    expect(observerCallback).not.toBeNull();

    // 初次在 display: none 下触发 0×0 观察事件，不应调度 fitContent
    act(() => {
      observerCallback?.(
        [{ contentRect: { width: 0, height: 0 } } as ResizeObserverEntry],
        {} as ResizeObserver
      );
    });
    expect(rafCallbacks).toHaveLength(0);

    // 切换回历史回测后容器变为可见尺寸，应在下一帧重新调用 fitContent
    act(() => {
      observerCallback?.(
        [{ contentRect: { width: 640, height: 220 } } as ResizeObserverEntry],
        {} as ResizeObserver
      );
    });
    expect(rafCallbacks).toHaveLength(1);
    act(() => {
      rafCallbacks[0](16);
    });
    expect(fitContentMock).toHaveBeenCalledTimes(2);

    // 若再次隐藏且有挂起帧，卸载时清理 ResizeObserver 与定时器
    act(() => {
      observerCallback?.(
        [{ contentRect: { width: 0, height: 0 } } as ResizeObserverEntry],
        {} as ResizeObserver
      );
      observerCallback?.(
        [{ contentRect: { width: 720, height: 220 } } as ResizeObserverEntry],
        {} as ResizeObserver
      );
    });
    expect(rafCallbacks).toHaveLength(2);

    unmount();
    expect(disconnectMock).toHaveBeenCalledTimes(1);
    expect(cancelRafSpy).toHaveBeenCalledWith(2);
    expect(removeMock).toHaveBeenCalledTimes(1);
  });
});
