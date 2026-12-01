import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  BUY_MARKER_COLOR,
  BacktestKLineChart,
  SELL_MARKER_COLOR,
  buildTradeMarkers,
  formatIntervalLabel,
  isIntradayInterval,
  normalizeBacktestBars,
} from "../components/BacktestKLineChart";
import { BacktestLab } from "../components/BacktestLab";
import { NodeOutputPanel, RawJsonViewer } from "../components/workflow/NodeOutputPanel";

const {
  createChartMock,
  setDataMock,
  createSeriesMarkersMock,
  subscribeCrosshairMoveMock,
  detachMock,
  removeMock,
} = vi.hoisted(() => ({
  createChartMock: vi.fn(),
  setDataMock: vi.fn(),
  createSeriesMarkersMock: vi.fn(),
  subscribeCrosshairMoveMock: vi.fn(),
  detachMock: vi.fn(),
  removeMock: vi.fn(),
}));

vi.mock("lightweight-charts", () => ({
  CandlestickSeries: "candlestick",
  HistogramSeries: "histogram",
  ColorType: { Solid: "solid" },
  CrosshairMode: { Normal: 0 },
  createChart: (element: unknown, options: unknown) => {
    createChartMock(element, options);
    return {
      addSeries: () => ({
        setData: (data: unknown) => setDataMock(data),
      }),
      timeScale: () => ({ fitContent: vi.fn() }),
      subscribeCrosshairMove: subscribeCrosshairMoveMock,
      remove: removeMock,
    };
  },
  createSeriesMarkers: (series: unknown, markers: unknown) => {
    createSeriesMarkersMock(series, markers);
    return { detach: detachMock };
  },
}));

afterEach(() => {
  cleanup();
  createChartMock.mockReset();
  setDataMock.mockReset();
  createSeriesMarkersMock.mockReset();
  subscribeCrosshairMoveMock.mockReset();
  detachMock.mockReset();
  removeMock.mockReset();
});

describe("BacktestKLineChart", () => {
  it("正确格式化各类 K 线时间周期标签", () => {
    expect(formatIntervalLabel("day")).toBe("日K");
    expect(formatIntervalLabel("week")).toBe("周K");
    expect(formatIntervalLabel("month")).toBe("月K");
    expect(formatIntervalLabel("year")).toBe("年K");
    expect(formatIntervalLabel("1h")).toBe("60分K");
    expect(formatIntervalLabel("m60")).toBe("60分K");
    expect(formatIntervalLabel("m15")).toBe("15分K");
    expect(formatIntervalLabel("5min")).toBe("5分K");
  });

  it("正确区分日内与非日内 K 线周期，避免将 month 误判为日内", () => {
    expect(isIntradayInterval("month")).toBe(false);
    expect(isIntradayInterval("week")).toBe(false);
    expect(isIntradayInterval("year")).toBe(false);
    expect(isIntradayInterval("day")).toBe(false);
    expect(isIntradayInterval("1d")).toBe(false);
    expect(isIntradayInterval(null)).toBe(false);

    expect(isIntradayInterval("m1")).toBe(true);
    expect(isIntradayInterval("m15")).toBe(true);
    expect(isIntradayInterval("m60")).toBe(true);
    expect(isIntradayInterval("5min")).toBe(true);
    expect(isIntradayInterval("1h")).toBe(true);
  });

  it("月K/周K/年K 渲染时关闭日内时间并在时间轴保留年份", () => {
    const sampleTime = Math.floor(Date.parse("2026-10-01T00:00:00Z") / 1000);
    for (const interval of ["month", "week", "year"] as const) {
      createChartMock.mockReset();
      const { unmount } = render(
        <BacktestKLineChart
          interval={interval}
          bars={[
            {
              bar_time: "2026-10-01T00:00:00Z",
              open_price: 600,
              high_price: 610,
              low_price: 595,
              close_price: 605,
            },
          ]}
          trades={[]}
        />,
      );

      expect(createChartMock).toHaveBeenCalledTimes(1);
      const chartOptions = createChartMock.mock.calls[0][1] as {
        timeScale: { timeVisible: boolean; tickMarkFormatter: (time: number) => string };
        localization: { timeFormatter: (time: number) => string };
      };
      expect(chartOptions.timeScale.timeVisible).toBe(false);
      expect(chartOptions.timeScale.tickMarkFormatter(sampleTime)).toBe("2026/10/01");
      expect(chartOptions.localization.timeFormatter(sampleTime)).toBe("2026/10/01");
      unmount();
    }
  });

  it("将买卖点对齐到对应 K 线并按时间升序生成标记", () => {
    const bars = normalizeBacktestBars([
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
      {
        bar_time: "2026-10-03T00:00:00Z",
        open_price: 618,
        high_price: 625,
        low_price: 610,
        close_price: 612,
      },
    ]);

    const { markers } = buildTradeMarkers(bars, [
      { timestamp: "2026-10-03T08:00:00Z", action: "SELL", price: 615, grams: 4 },
      { timestamp: "2026-10-01T04:00:00Z", action: "BUY", price: 601, grams: 2 },
      { timestamp: "2026-10-01T12:00:00Z", action: "BUY", price: 604, grams: 2 },
    ]);

    expect(markers).toHaveLength(2);
    expect(markers[0]).toMatchObject({
      time: bars[0].time,
      position: "belowBar",
      shape: "arrowUp",
      color: BUY_MARKER_COLOR,
      text: "买×2",
    });
    expect(markers[1]).toMatchObject({
      time: bars[2].time,
      position: "aboveBar",
      shape: "arrowDown",
      color: SELL_MARKER_COLOR,
      text: "卖",
    });
  });

  it("渲染 K 线与买卖点标记并支持放大弹窗", () => {
    render(
      <BacktestKLineChart
        title="Au99.99 回测 K 线"
        interval="day"
        bars={[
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
        ]}
        trades={[
          { timestamp: "2026-10-01T00:00:00Z", action: "BUY", price: 601, grams: 10 },
          { timestamp: "2026-10-02T00:00:00Z", action: "SELL", price: 618, grams: 10, realized_pnl: 170 },
        ]}
      />,
    );

    expect(screen.getByText("Au99.99 回测 K 线")).toBeTruthy();
    expect(screen.getByText("日K")).toBeTruthy();
    expect(setDataMock).toHaveBeenCalledTimes(1);
    expect(createSeriesMarkersMock).toHaveBeenCalledTimes(1);
    expect(createSeriesMarkersMock.mock.calls[0][1]).toHaveLength(2);

    fireEvent.click(screen.getByRole("button", { name: "放大查看 K 线买卖点" }));
    expect(screen.getByRole("dialog")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "关闭放大视图" }));
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("bars 或 trades 更新为新回测结果时清空旧的 hover 摘要", () => {
    const initialBars = [
      {
        bar_time: "2026-10-01T00:00:00Z",
        open_price: 600,
        high_price: 610,
        low_price: 595,
        close_price: 605,
      },
    ];
    const initialTrades = [
      { timestamp: "2026-10-01T00:00:00Z", action: "BUY" as const, price: 601, grams: 10 },
    ];
    const { rerender } = render(
      <BacktestKLineChart interval="day" bars={initialBars} trades={initialTrades} />,
    );

    const crosshairHandler = subscribeCrosshairMoveMock.mock.calls[0]?.[0] as
      | ((param: { time?: number }) => void)
      | undefined;
    expect(crosshairHandler).toBeDefined();

    const firstBarTime = Math.floor(Date.parse("2026-10-01T00:00:00Z") / 1000);
    act(() => {
      crosshairHandler?.({ time: firstBarTime });
    });
    expect(screen.getByText(/买入 ¥601\.00 · 10\.00g/)).toBeTruthy();

    rerender(
      <BacktestKLineChart
        interval="day"
        bars={[
          {
            bar_time: "2026-10-02T00:00:00Z",
            open_price: 620,
            high_price: 630,
            low_price: 615,
            close_price: 625,
          },
        ]}
        trades={[]}
      />,
    );

    expect(screen.queryByText(/买入 ¥601\.00 · 10\.00g/)).toBeNull();
    expect(screen.getByText("滚轮缩放 · 拖拽平移 · 悬停查看 K 线与买卖点明细")).toBeTruthy();
  });

  it("十字光标在同一根 K 线内重复移动时按时间戳去重，离焦后重置", () => {
    const initialBars = [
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
    ];
    render(<BacktestKLineChart interval="day" bars={initialBars} trades={[]} />);

    const crosshairHandler = subscribeCrosshairMoveMock.mock.calls[0]?.[0] as
      | ((param: { time?: number }) => void)
      | undefined;
    expect(crosshairHandler).toBeDefined();

    const firstBarTime = Math.floor(Date.parse("2026-10-01T00:00:00Z") / 1000);
    const secondBarTime = Math.floor(Date.parse("2026-10-02T00:00:00Z") / 1000);

    // 悬停到第一根 K 线，并在同一根 K 线内重复触发
    act(() => {
      crosshairHandler?.({ time: firstBarTime });
      crosshairHandler?.({ time: firstBarTime });
      crosshairHandler?.({ time: firstBarTime });
    });
    expect(screen.getByText("605.00")).toBeTruthy();
    expect(createChartMock).toHaveBeenCalledTimes(1);

    // 移动到第二根 K 线
    act(() => {
      crosshairHandler?.({ time: secondBarTime });
    });
    expect(screen.getByText("618.00")).toBeTruthy();

    // 移出图表清空 hover 摘要
    act(() => {
      crosshairHandler?.({});
      crosshairHandler?.({});
    });
    expect(screen.getByText("滚轮缩放 · 拖拽平移 · 悬停查看 K 线与买卖点明细")).toBeTruthy();
  });

  it("bars 变更或变为空数组时重置放大弹窗状态并清理 keydown 监听", () => {
    const addSpy = vi.spyOn(window, "addEventListener");
    const removeSpy = vi.spyOn(window, "removeEventListener");
    const initialBars = [
      {
        bar_time: "2026-10-01T00:00:00Z",
        open_price: 600,
        high_price: 610,
        low_price: 595,
        close_price: 605,
      },
    ];

    const { rerender } = render(
      <BacktestKLineChart interval="day" bars={initialBars} trades={[]} />,
    );

    fireEvent.click(screen.getByRole("button", { name: "放大查看 K 线买卖点" }));
    expect(screen.getByRole("dialog")).toBeTruthy();
    expect(addSpy).toHaveBeenCalledWith("keydown", expect.any(Function));

    // bars 变为空数组时，重置 expanded 并移除 keydown 监听
    rerender(<BacktestKLineChart interval="day" bars={[]} trades={[]} />);
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(screen.getByText("暂无回测 K 线数据可展示。")).toBeTruthy();
    expect(removeSpy).toHaveBeenCalledWith("keydown", expect.any(Function));

    // 恢复数据后不应重新自动弹出放大弹窗
    rerender(<BacktestKLineChart interval="day" bars={initialBars} trades={[]} />);
    expect(screen.queryByRole("dialog")).toBeNull();

    addSpy.mockRestore();
    removeSpy.mockRestore();
  });

  it("Qlib 回测节点输出面板渲染对应周期 K 线买卖点图", () => {
    render(
      <NodeOutputPanel
        pipeline="qlib"
        nodeId="backtest"
        runtime={{
          status: "success",
          enabled: true,
          error: null,
          durationMs: 120,
          updatedAt: "2026-11-30T00:00:00Z",
          output: {
            instrument: "SGE-Au99.99",
            provider_uri: "data/qlib",
            freq: "1h",
            horizon: "1d",
            factor_preset: "au9999_timing",
            window_mode: "rolling",
            summary: {
              initial_cash: 100000,
              final_equity: 102000,
              total_return: 0.02,
              annual_return: 0.12,
              sharpe_ratio: 1.5,
              max_drawdown: 0.01,
              calmar_ratio: 12,
              benchmark_return: 0.01,
              excess_return: 0.01,
              trade_count: 2,
              round_trip_count: 1,
              win_rate: 1.0,
              total_fees: 6,
              bars_evaluated: 2,
            },
            walk_forward_folds: [],
            trades: [
              {
                timestamp: "2026-10-01T01:00:00Z",
                action: "BUY",
                price: 600,
                grams: 10,
                fee: 3,
                score: 0.005,
                net_return_lcb: 0.001,
                cash_after: 93997,
                position_grams_after: 10,
                equity_after: 99997,
              },
              {
                timestamp: "2026-10-01T02:00:00Z",
                action: "SELL",
                price: 610,
                grams: 10,
                fee: 3,
                score: -0.002,
                net_return_lcb: -0.001,
                cash_after: 100094,
                position_grams_after: 0,
                equity_after: 100094,
              },
            ],
            equity_curve: [],
            kline_bars: [
              {
                bar_time: "2026-10-01T01:00:00Z",
                open_price: 598,
                high_price: 602,
                low_price: 597,
                close_price: 600,
              },
              {
                bar_time: "2026-10-01T02:00:00Z",
                open_price: 600,
                high_price: 612,
                low_price: 599,
                close_price: 610,
              },
            ],
          },
        }}
      />,
    );

    expect(screen.getByText("SGE-Au99.99 买卖点 K 线")).toBeTruthy();
    expect(screen.getByText("60分K")).toBeTruthy();
    expect(createSeriesMarkersMock).toHaveBeenCalledTimes(1);
    expect(createSeriesMarkersMock.mock.calls[0][1]).toHaveLength(2);
  });

  it("TimesFM 与 LightGBM 回测节点输出面板均正确渲染买卖点 K 线图", () => {
    const sampleBars = [
      {
        bar_time: "2026-10-01T01:00:00Z",
        open_price: 598,
        high_price: 602,
        low_price: 597,
        close_price: 600,
      },
      {
        bar_time: "2026-10-01T02:00:00Z",
        open_price: 600,
        high_price: 612,
        low_price: 599,
        close_price: 610,
      },
    ];
    const sampleTrades = [
      { timestamp: "2026-10-01T01:00:00Z", action: "BUY" as const, price: 600, grams: 10, fee: 3 },
      { timestamp: "2026-10-01T02:00:00Z", action: "SELL" as const, price: 610, grams: 10, fee: 3, realized_pnl: 94 },
    ];
    const baseSummary = {
      product_code: "SGE-Au99.99",
      quote_count: 100,
      kline_interval: "m60",
      kline_bars: sampleBars,
      shadow_report: {
        initial_cash: 100000,
        final_equity: 101500,
        total_return_pct: 0.015,
        annualized_return_pct: 0.09,
        max_drawdown_pct: 0.01,
        sharpe_ratio: 1.3,
        total_trades: 2,
        win_rate: 1,
        total_fees_cny: 6,
        summary: "ok",
        trades: sampleTrades,
      },
      baseline_report: { metrics: [], best_strategy: "DCA", summary: "ok" },
      excess_return_vs_buy_and_hold: 0.005,
      excess_return_vs_dca: 0.008,
    };

    const { unmount } = render(
      <NodeOutputPanel
        pipeline="timesfm"
        nodeId="backtest"
        runtime={{
          status: "success",
          enabled: true,
          error: null,
          durationMs: 150,
          updatedAt: "2026-11-30T00:00:00Z",
          output: {
            run_id: "run_tfm_kline",
            model_info: {},
            holdout_start_at: "2026-10-01T00:00:00Z",
            holdout_end_at: "2026-10-02T00:00:00Z",
            horizon_metrics: {},
            mapped_horizons: {},
            backtest_summary: baseSummary,
          },
        }}
      />,
    );

    expect(screen.getByText("SGE-Au99.99 买卖点 K 线")).toBeTruthy();
    expect(screen.getByText("60分K")).toBeTruthy();
    expect(createSeriesMarkersMock).toHaveBeenCalledTimes(1);
    expect(createSeriesMarkersMock.mock.calls[0][1]).toHaveLength(2);

    unmount();
    createSeriesMarkersMock.mockReset();

    render(
      <NodeOutputPanel
        pipeline="lightgbm"
        nodeId="backtest"
        runtime={{
          status: "success",
          enabled: true,
          error: null,
          durationMs: 110,
          updatedAt: "2026-11-30T00:00:00Z",
          output: {
            ...baseSummary,
            product_code: "CMBC-JCJ",
            kline_interval: "day",
          },
        }}
      />,
    );

    expect(screen.getByText("CMBC-JCJ 买卖点 K 线")).toBeTruthy();
    expect(screen.getByText("日K")).toBeTruthy();
    expect(createSeriesMarkersMock).toHaveBeenCalledTimes(1);
    expect(createSeriesMarkersMock.mock.calls[0][1]).toHaveLength(2);
  });

  it("BacktestLab 包含 kline_bars 时集成渲染 BacktestKLineChart 与买卖点标记", () => {
    render(
      <BacktestLab
        busyAction={null}
        onRunBacktest={vi.fn()}
        result={{
          product_code: "CMBC-JCJ",
          quote_count: 80,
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
            final_equity: 102000,
            total_return_pct: 0.02,
            annualized_return_pct: 0.1,
            max_drawdown_pct: 0.01,
            sharpe_ratio: 1.4,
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
                final_equity: 101000,
                total_return_pct: 0.01,
                annualized_return_pct: 0.05,
                max_drawdown_pct: 0.02,
                sharpe_ratio: 0.8,
                total_trades: 1,
                total_fee_cny: 3,
              },
            ],
            best_strategy: "买入持有",
            summary: "ok",
          },
          excess_return_vs_buy_and_hold: 0.01,
          excess_return_vs_dca: 0.008,
        }}
      />,
    );

    expect(screen.getByText("CMBC-JCJ 回测 K 线与买卖点")).toBeTruthy();
    expect(screen.getByText("日K")).toBeTruthy();
    expect(createChartMock).toHaveBeenCalledTimes(2);
    expect(createSeriesMarkersMock).toHaveBeenCalledTimes(1);
    expect(createSeriesMarkersMock.mock.calls[0][1]).toHaveLength(2);
  });

  it("RawJsonViewer 超过 100 KB 时默认截断并在点击展开全部后展示完整内容", () => {
    const largePayload = {
      padding: "x".repeat(105_000),
      tail: "TAIL_SENTINEL_MARKER",
    };

    const { container } = render(<RawJsonViewer data={largePayload} />);
    expect(container.querySelector("pre")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: /原始 JSON 输出/ }));
    expect(screen.getByText("仅展示前 100 KB 以避免界面卡顿")).toBeTruthy();
    const truncatedPre = container.querySelector("pre");
    expect(truncatedPre?.textContent).toContain("...（已截断，完整内容共");
    expect(truncatedPre?.textContent).not.toContain("TAIL_SENTINEL_MARKER");

    fireEvent.click(screen.getByRole("button", { name: "展开全部" }));
    expect(screen.queryByText("仅展示前 100 KB 以避免界面卡顿")).toBeNull();
    const fullPre = container.querySelector("pre");
    expect(fullPre?.textContent).toContain("TAIL_SENTINEL_MARKER");
  });
});
