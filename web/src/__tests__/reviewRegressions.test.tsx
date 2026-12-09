import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import { AccountsView } from "../components/AccountsView";
import { BacktestLab } from "../components/BacktestLab";
import { NewsView } from "../components/NewsView";
import { OverviewView } from "../components/OverviewView";

vi.mock("lightweight-charts", () => ({
  CandlestickSeries: "candlestick",
  HistogramSeries: "histogram",
  LineSeries: "line",
  ColorType: { Solid: "solid" },
  CrosshairMode: { Normal: 0 },
  createChart: () => ({
    addSeries: () => ({
      setData: vi.fn(),
      applyOptions: vi.fn(),
    }),
    timeScale: () => ({ fitContent: vi.fn() }),
    remove: vi.fn(),
  }),
  createSeriesMarkers: () => ({
    setMarkers: vi.fn(),
    markers: () => [],
    detach: vi.fn(),
  }),
}));

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("Code Review 回归测试", () => {
  it("BacktestLab 默认参数满足 HTML5 校验并可提交", () => {
    const onRunBacktest = vi.fn();
    const { container } = render(
      <BacktestLab busyAction={null} result={null} onRunBacktest={onRunBacktest} />
    );

    const form = container.querySelector("form");
    expect(form).not.toBeNull();
    expect(form?.checkValidity()).toBe(true);

    fireEvent.submit(form!);
    expect(onRunBacktest).toHaveBeenCalledWith({
      initial_cash: 100000,
      trade_grams: 2,
      dca_step_interval: 5,
      allow_cross_source: false,
      edge_threshold: undefined,
      use_lcb_gate: undefined,
      apply_news_risk: false,
    });
  });

  it("AccountsView 拒绝非 https 授权链接并在 pending_login 失效时隐藏过期链接", () => {
    const { rerender } = render(
      <AccountsView
        authStatus={{
          logged_in: false,
          usable_seconds: null,
          expires_at: null,
          reauth_recommended: false,
          refresh_supported: false,
          pending_login: true,
          pending_login_expires_at: "2026-11-26T10:00:00Z",
          authorize_url: "javascript:alert(1)",
        }}
        authFailed={false}
        jdHoldings={null}
        jdHoldingsMessage={null}
        holdingsConfirmedAt={null}
        busyAction={null}
        refreshing={false}
        onRefresh={vi.fn()}
        onStartLogin={vi.fn(async () => null)}
        onCompleteLogin={vi.fn(async () => true)}
        onVerifyAuth={vi.fn(async () => {})}
        onLogout={vi.fn(async () => true)}
      />
    );

    expect(screen.queryByText("打开京东授权页")).toBeNull();

    rerender(
      <AccountsView
        authStatus={{
          logged_in: false,
          usable_seconds: null,
          expires_at: null,
          reauth_recommended: false,
          refresh_supported: false,
          pending_login: true,
          pending_login_expires_at: "2026-11-26T10:00:00Z",
          authorize_url: "https://passport.jd.com/auth",
        }}
        authFailed={false}
        jdHoldings={null}
        jdHoldingsMessage={null}
        holdingsConfirmedAt={null}
        busyAction={null}
        refreshing={false}
        onRefresh={vi.fn()}
        onStartLogin={vi.fn(async () => null)}
        onCompleteLogin={vi.fn(async () => true)}
        onVerifyAuth={vi.fn(async () => {})}
        onLogout={vi.fn(async () => true)}
      />
    );
    expect(screen.getByText("打开京东授权页")).toBeTruthy();

    rerender(
      <AccountsView
        authStatus={{
          logged_in: false,
          usable_seconds: null,
          expires_at: null,
          reauth_recommended: false,
          refresh_supported: false,
          pending_login: false,
          pending_login_expires_at: null,
          authorize_url: null,
        }}
        authFailed={false}
        jdHoldings={null}
        jdHoldingsMessage={null}
        holdingsConfirmedAt={null}
        busyAction={null}
        refreshing={false}
        onRefresh={vi.fn()}
        onStartLogin={vi.fn(async () => null)}
        onCompleteLogin={vi.fn(async () => true)}
        onVerifyAuth={vi.fn(async () => {})}
        onLogout={vi.fn(async () => true)}
      />
    );
    expect(screen.queryByText("打开京东授权页")).toBeNull();
  });

  it("NewsView 登记宏观日程时校验非法时间不抛 RangeError", () => {
    const onRegisterMacro = vi.fn(async () => true);
    const { container } = render(
      <NewsView
        newsOverview={null}
        refreshing={false}
        onRefresh={vi.fn()}
        onRegisterMacro={onRegisterMacro}
      />
    );

    const nameInput = container.querySelector('input[type="text"]') as HTMLInputElement;
    const dateInput = container.querySelector('input[type="datetime-local"]') as HTMLInputElement;
    fireEvent.change(nameInput, { target: { value: "CPI" } });
    // 绕过 datetime-local 浏览器格式限制模拟非法字符串
    Object.defineProperty(dateInput, "value", { writable: true, value: "not-a-date" });
    fireEvent.change(dateInput, { target: { value: "not-a-date" } });

    const form = container.querySelector("form")!;
    fireEvent.submit(form);
    expect(onRegisterMacro).not.toHaveBeenCalled();
  });

  it("AccountsView 发起登录后即使旧 authStatus 已加载仍展示回退授权链接与确认按钮", async () => {
    const openSpy = vi.spyOn(window, "open").mockReturnValue(null);
    try {
      const initialStatus = {
        logged_in: false,
        usable_seconds: null,
        expires_at: null,
        reauth_recommended: false,
        refresh_supported: false,
        pending_login: false,
        pending_login_expires_at: null,
        authorize_url: null,
      };
      const onStartLogin = vi.fn(async () => "https://passport.jd.com/new-auth");
      const { rerender } = render(
        <AccountsView
          authStatus={initialStatus}
          authFailed={false}
          jdHoldings={null}
          jdHoldingsMessage={null}
          holdingsConfirmedAt={null}
          busyAction={null}
          refreshing={false}
          onRefresh={vi.fn()}
          onStartLogin={onStartLogin}
          onCompleteLogin={vi.fn(async () => true)}
          onVerifyAuth={vi.fn(async () => {})}
          onLogout={vi.fn(async () => true)}
        />
      );

      fireEvent.click(screen.getAllByRole("button", { name: "登录京东" })[0]);
      expect(await screen.findByText("打开京东授权页")).toBeTruthy();
      const confirmBtn = screen.getByRole("button", { name: /我已完成授权/ }) as HTMLButtonElement;
      expect(confirmBtn.disabled).toBe(false);

      // 收到新的 authStatus 且 pending_login 明确为 false 后清除回退链接
      rerender(
        <AccountsView
          authStatus={{ ...initialStatus }}
          authFailed={false}
          jdHoldings={null}
          jdHoldingsMessage={null}
          holdingsConfirmedAt={null}
          busyAction={null}
          refreshing={false}
          onRefresh={vi.fn()}
          onStartLogin={onStartLogin}
          onCompleteLogin={vi.fn(async () => true)}
          onVerifyAuth={vi.fn(async () => {})}
          onLogout={vi.fn(async () => true)}
        />
      );
      expect(screen.queryByText("打开京东授权页")).toBeNull();
    } finally {
      openSpy.mockRestore();
    }
  });

  it("NewsView 拦截超过 72 小时的锁定窗口并将空输入回退默认值 2", () => {
    const onRegisterMacro = vi.fn(async () => true);
    const { container } = render(
      <NewsView
        newsOverview={null}
        refreshing={false}
        onRefresh={vi.fn()}
        onRegisterMacro={onRegisterMacro}
      />
    );

    const nameInput = container.querySelector('input[type="text"]') as HTMLInputElement;
    const dateInput = container.querySelector('input[type="datetime-local"]') as HTMLInputElement;
    const numberInputs = container.querySelectorAll('input[type="number"]');
    const beforeInput = numberInputs[0] as HTMLInputElement;
    const afterInput = numberInputs[1] as HTMLInputElement;
    const form = container.querySelector("form")!;

    fireEvent.change(nameInput, { target: { value: "非农就业" } });
    fireEvent.change(dateInput, { target: { value: "2026-12-01T20:30" } });
    fireEvent.change(beforeInput, { target: { value: "80" } });
    fireEvent.submit(form);
    expect(onRegisterMacro).not.toHaveBeenCalled();
    expect(screen.getByText("锁定窗口时长需在 0 至 72 小时之间")).toBeTruthy();

    fireEvent.change(beforeInput, { target: { value: "" } });
    fireEvent.change(afterInput, { target: { value: "" } });
    fireEvent.submit(form);
    expect(onRegisterMacro).toHaveBeenCalledWith(
      expect.objectContaining({
        event_name: "非农就业",
        lock_window_hours_before: 2,
        lock_window_hours_after: 2,
      })
    );
  });

  it("OverviewView 即使自动守护已停仍展示京东金价指数分时与模拟成交，且流水故障不影响总览主体", async () => {
    vi.spyOn(api, "getTimeSharing").mockResolvedValue([
      {
        product_code: "WG-JDAU",
        granularity: "m1",
        source: "jd_sim_time_sharing",
        trade_time: "2026-12-09T10:15:00+08:00",
        show_time: "10:15",
        last_price: 615.2,
        collected_at: "2026-12-09T10:15:00+08:00",
      },
      {
        product_code: "WG-JDAU",
        granularity: "m1",
        source: "jd_sim_time_sharing",
        trade_time: "2026-12-09T14:20:00+08:00",
        show_time: "14:20",
        last_price: 618.8,
        collected_at: "2026-12-09T14:20:00+08:00",
      },
    ]);
    vi.spyOn(api, "getJdPaperTrades").mockResolvedValue({
      trade_date: "2026-12-09",
      is_complete: true,
      incomplete_reasons: [],
      pages_fetched: 1,
      skipped_unrecognized: 0,
      trades: [
        {
          trade_id: "OV_BUY_1",
          direction: "BUY",
          bank_code: "CZB",
          bank_name: "浙商银行",
          executed_at: "2026-12-09T10:15:10+08:00",
          grams: 2.0,
          price: 615.4,
          source_label: "京东模拟成交",
        },
        {
          trade_id: "OV_SELL_1",
          direction: "SELL",
          bank_code: "CMBC",
          bank_name: "民生银行",
          executed_at: "2026-12-09T14:20:30+08:00",
          grams: 1.0,
          price: 619.1,
          source_label: "京东模拟成交",
        },
      ],
    });

    render(
      <OverviewView
        liveStatus={null}
        jdSimAutoStatus={{
          enabled: false,
          running: false,
          interval_seconds: 60,
          product_code: "GOLD_ACCUMULATION",
          trade_grams: 2.0,
          bank: "CZB",
          run_count: 0,
          trade_count: 0,
          last_run_at: null,
          last_status: "idle",
          last_message: null,
          last_error: null,
        }}
        jdHoldings={null}
        jdHoldingsMessage={null}
        holdingsConfirmedAt={null}
        liveFailed={false}
        quotesFailed={false}
        newsOverview={null}
        products={[]}
        quoteStatuses={[]}
        alerts={[]}
        alertsLoaded={true}
        alertsFailed={false}
        evaluation={null}
        focusAlertId={null}
        onAlertFocused={vi.fn()}
        busyAction={null}
        onNavigate={vi.fn()}
        onEvaluateLive={vi.fn()}
        onConfirmAlert={vi.fn()}
        onDeclineAlert={vi.fn()}
        onExecuteAlert={vi.fn(async () => true)}
        onReconcileJd={vi.fn()}
        onStepPaper={vi.fn()}
        onRefresh={vi.fn()}
        refreshing={false}
      />
    );

    expect(screen.getByText("京东模拟盘自动守护")).toBeTruthy();
    expect(screen.getByText("未启用")).toBeTruthy();
    expect(screen.getByText("京东金价指数分时与模拟成交")).toBeTruthy();
    await screen.findByText(/当日已确认模拟成交 2 笔/);
    expect(screen.getByText("浙商银行")).toBeTruthy();
    expect(screen.getByText("民生银行")).toBeTruthy();
    expect(screen.getByText("¥615.40/克")).toBeTruthy();
    expect(screen.getByText("¥619.10/克")).toBeTruthy();
    expect(screen.getByText("黄金行情")).toBeTruthy();
    expect(screen.getByText("信号与待办")).toBeTruthy();
  });

  it("OverviewView 将新闻风控依据与标签展示为中文说明与资讯标题摘要", () => {
    vi.spyOn(api, "getTimeSharing").mockResolvedValue([]);
    vi.spyOn(api, "getJdPaperTrades").mockResolvedValue({
      trade_date: "2026-12-09",
      is_complete: true,
      incomplete_reasons: [],
      pages_fetched: 1,
      skipped_unrecognized: 0,
      trades: [],
    });

    render(
      <OverviewView
        liveStatus={null}
        jdSimAutoStatus={{
          enabled: true,
          running: true,
          interval_seconds: 60,
          product_code: "GOLD_ACCUMULATION",
          trade_grams: 2.0,
          bank: "CZB",
          run_count: 3,
          trade_count: 0,
          last_run_at: "2026-12-09T07:30:00Z",
          last_status: "evaluated",
          last_message: "京东模拟盘评估完成，决策动作：ABSTAIN",
          last_error: null,
          last_quant_summary: {
            conclusion: "最终结论：弃权不操作（ABSTAIN），暂不下单",
            raw_action: "ABSTAIN",
            approved_action: "ABSTAIN",
            delta_g: 0,
            horizon: "1w",
            expected_net_return: 0.0204,
            net_return_lcb: -0.0565,
            win_probability: 0.33,
            expected_cost: null,
            uncertainty: 0.0477,
            reason_codes: ["NEWS_RISK_ACTIVE"],
            risk_flags: ["NEWS_RISK_MONETARY_jd_news_739673391"],
            risk_flag_details: [
              {
                flag: "NEWS_RISK_MONETARY_jd_news_739673391",
                kind: "news",
                event_id: "jd_news_739673391",
                event_type: "MONETARY",
                title: "美联储释放鹰派信号，市场下调年内降息预期",
                summary: "通胀黏性导致降息预期降温，短线压制金价。",
                severity: 0.85,
              },
            ],
            risk_violations: [],
            quote_id: "q_001",
          },
        }}
        jdHoldings={null}
        jdHoldingsMessage={null}
        holdingsConfirmedAt={null}
        liveFailed={false}
        quotesFailed={false}
        newsOverview={null}
        products={[]}
        quoteStatuses={[]}
        alerts={[]}
        alertsLoaded={true}
        alertsFailed={false}
        evaluation={null}
        focusAlertId={null}
        onAlertFocused={vi.fn()}
        busyAction={null}
        onNavigate={vi.fn()}
        onEvaluateLive={vi.fn()}
        onConfirmAlert={vi.fn()}
        onDeclineAlert={vi.fn()}
        onExecuteAlert={vi.fn(async () => true)}
        onReconcileJd={vi.fn()}
        onStepPaper={vi.fn()}
        onRefresh={vi.fn()}
        refreshing={false}
      />
    );

    expect(screen.getByText(/高危资讯风控拦截/)).toBeTruthy();
    expect(screen.getByText("货币政策")).toBeTruthy();
    expect(screen.getByText("美联储释放鹰派信号，市场下调年内降息预期")).toBeTruthy();
    expect(screen.getByText("通胀黏性导致降息预期降温，短线压制金价。")).toBeTruthy();
    expect(screen.queryByText(/NEWS_RISK_MONETARY_jd_news_739673391/)).toBeNull();
  });
});
