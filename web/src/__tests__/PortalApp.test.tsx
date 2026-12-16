import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { api } from "../api/client";
import type { LiveQuoteStatus, NewsOverviewResponse, ReferenceProduct } from "../api/types";
import { PortalApp } from "../portal/PortalApp";
import type { AccountActionResult } from "../portal/portalData";

beforeEach(() => {
  vi.spyOn(api, "getKLines").mockResolvedValue([
    {
      bar_time: "2026-12-13T00:00:00Z",
      open_price: 796.0,
      high_price: 800.0,
      low_price: 794.0,
      close_price: 798.5,
      volume: 120,
    },
    {
      bar_time: "2026-12-14T00:00:00Z",
      open_price: 798.5,
      high_price: 804.0,
      low_price: 797.0,
      close_price: 802.0,
      volume: 150,
    },
  ]);
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const okAction = (message = "ok"): AccountActionResult => ({ ok: true, message });

const SAMPLE_PRODUCTS: ReferenceProduct[] = [
  { code: "CZB-JCJ", name: "浙商银行积存金", unit: "CNY/g", category: "bank", price_side: "reference" },
  { code: "CMBC-JCJ", name: "民生银行积存金", unit: "CNY/g", category: "bank", price_side: "reference" },
  { code: "WG-XAUUSD", name: "伦敦金", unit: "USD/oz", category: "international", price_side: "reference" },
  { code: "SGE-Au99.99", name: "黄金9999", unit: "CNY/g", category: "sge", price_side: "reference" },
  { code: "WG-JDAU", name: "京东金价指数", unit: "CNY/g", category: "index", price_side: "reference" },
];

const SAMPLE_QUOTES: LiveQuoteStatus[] = [
  {
    product_code: "CZB-JCJ",
    enabled: true,
    running: true,
    interval_seconds: 60,
    records_saved: 10,
    failures: 0,
    last_attempt_at: "2026-12-14T03:20:00Z",
    last_success_at: "2026-12-14T03:20:00Z",
    last_error: null,
    latest: {
      quote_id: "q1",
      source_id: "jd",
      product_code: "CZB-JCJ",
      unit: "CNY/g",
      price_side: "reference",
      price: 798.5,
      quote_at: "2026-12-14T03:20:00Z",
      received_at: "2026-12-14T03:20:01Z",
      available_at: "2026-12-14T03:20:01Z",
      is_tradable: false,
      quality_state: "NORMAL",
    },
  },
  {
    product_code: "CMBC-JCJ",
    enabled: true,
    running: true,
    interval_seconds: 60,
    records_saved: 10,
    failures: 0,
    last_attempt_at: "2026-12-14T03:20:00Z",
    last_success_at: "2026-12-14T03:20:00Z",
    last_error: null,
    latest: {
      quote_id: "q2",
      source_id: "jd",
      product_code: "CMBC-JCJ",
      unit: "CNY/g",
      price_side: "reference",
      price: 799.2,
      quote_at: "2026-12-14T03:20:00Z",
      received_at: "2026-12-14T03:20:01Z",
      available_at: "2026-12-14T03:20:01Z",
      is_tradable: false,
      quality_state: "NORMAL",
    },
  },
  {
    product_code: "WG-XAUUSD",
    enabled: true,
    running: true,
    interval_seconds: 60,
    records_saved: 10,
    failures: 0,
    last_attempt_at: "2026-12-14T03:20:00Z",
    last_success_at: "2026-12-14T03:20:00Z",
    last_error: null,
    cny_per_g: 795.4,
    fx_rate_usd_cny: 7.245,
    latest: {
      quote_id: "q3",
      source_id: "jd",
      product_code: "WG-XAUUSD",
      unit: "USD/oz",
      price_side: "reference",
      price: 3415.2,
      quote_at: "2026-12-14T03:20:00Z",
      received_at: "2026-12-14T03:20:01Z",
      available_at: "2026-12-14T03:20:01Z",
      is_tradable: false,
      quality_state: "NORMAL",
    },
  },
  {
    product_code: "SGE-Au99.99",
    enabled: true,
    running: true,
    interval_seconds: 60,
    records_saved: 10,
    failures: 0,
    last_attempt_at: "2026-12-14T03:20:00Z",
    last_success_at: "2026-12-14T03:20:00Z",
    last_error: null,
    latest: {
      quote_id: "q4",
      source_id: "jd",
      product_code: "SGE-Au99.99",
      unit: "CNY/g",
      price_side: "reference",
      price: 796.8,
      quote_at: "2026-12-14T03:20:00Z",
      received_at: "2026-12-14T03:20:01Z",
      available_at: "2026-12-14T03:20:01Z",
      is_tradable: false,
      quality_state: "NORMAL",
    },
  },
  {
    product_code: "WG-JDAU",
    enabled: true,
    running: true,
    interval_seconds: 60,
    records_saved: 10,
    failures: 0,
    last_attempt_at: "2026-12-14T03:20:00Z",
    last_success_at: "2026-12-14T03:20:00Z",
    last_error: null,
    latest: {
      quote_id: "q5",
      source_id: "jd",
      product_code: "WG-JDAU",
      unit: "CNY/g",
      price_side: "reference",
      price: 798.1,
      quote_at: "2026-12-14T03:20:00Z",
      received_at: "2026-12-14T03:20:01Z",
      available_at: "2026-12-14T03:20:01Z",
      is_tradable: false,
      quality_state: "NORMAL",
    },
  },
];

const SAMPLE_NEWS: NewsOverviewResponse = {
  event_locked: false,
  lock_reason: null,
  active_risk_flags: [],
  news_events: [
    {
      event_id: "ev-1",
      source: "京东黄金快讯",
      title: "美联储释放降息预期信号",
      content: "内容",
      published_at: "2026-12-14T02:00:00Z",
      available_at: "2026-12-14T02:01:00Z",
      event_type: "MONETARY",
      severity: 0.82,
      confidence: 0.9,
      summary: "偏鸽信号提振金价",
      risk_flags: ["EVENT_HIGH_RISK"],
    },
    {
      event_id: "ev-2",
      source: "京东黄金资讯",
      title: "地缘紧张推升避险买盘",
      content: "内容",
      published_at: "2026-12-14T01:30:00Z",
      available_at: "2026-12-14T01:31:00Z",
      event_type: "GEOPOLITICAL",
      severity: 0.76,
      confidence: 0.85,
      summary: "短线波动率放大",
      risk_flags: [],
    },
    {
      event_id: "ev-3",
      source: "京东早报",
      title: "国内现货成交平稳",
      content: "内容",
      published_at: "2026-12-14T00:30:00Z",
      available_at: "2026-12-14T00:31:00Z",
      event_type: "MARKET",
      severity: 0.35,
      confidence: 0.8,
      summary: "点差稳定",
      risk_flags: [],
    },
  ],
  jd_articles: [
    {
      article_id: "art-1",
      channel: "morning",
      source: "京东早报",
      title: "黄金早报：隔夜金价企稳",
      content: "美元指数走弱带动现货黄金回升。",
      published_at: "2026-12-14T00:15:00Z",
    },
  ],
  macro_events: [],
};

function renderPortal(overrides: Partial<Parameters<typeof PortalApp>[0]> = {}) {
  return render(
    <PortalApp
      products={[]}
      quoteStatuses={[]}
      quotesFailed={false}
      referenceGoldPrice={null}
      newsOverview={null}
      liveStatus={null}
      jdHoldings={null}
      orders={[]}
      reconReports={[]}
      jdAuth={null}
      lastUpdated={null}
      onVerifyAuth={vi.fn(async () => okAction("授权有效"))}
      onRenewAuth={vi.fn(async () => okAction("续期成功"))}
      onStartLogin={vi.fn(async () => ({ ok: true, message: "已创建登录会话", authorizeUrl: "https://passport.jd.com/auth" }))}
      onCompleteLogin={vi.fn(async () => okAction("登录成功"))}
      onLogout={vi.fn(async () => okAction("已注销"))}
      {...overrides}
    />
  );
}

describe("PortalApp 门户主界面", () => {
  it("渲染完整七大板块并包含真实账号入口，无数据时不渲染伪造回退数据", async () => {
    renderPortal();

    expect(screen.getByRole("heading", { name: "全球黄金市场" })).toBeTruthy();
    expect(screen.getByRole("heading", { name: "融合盘" })).toBeTruthy();
    expect(screen.getByRole("heading", { name: "市场行情" })).toBeTruthy();
    expect(screen.getByRole("heading", { name: "研究方法" })).toBeTruthy();
    expect(screen.getByRole("heading", { name: "宏观资讯" })).toBeTruthy();
    expect(await screen.findByRole("heading", { name: "影子账本" })).toBeTruthy();
    expect(await screen.findByRole("heading", { name: "研究洞察" })).toBeTruthy();

    expect(screen.getByRole("link", { name: /关于本站/ })).toBeTruthy();
    expect(screen.getByRole("button", { name: /京东黄金账号/ })).toBeTruthy();
    expect(screen.getByText("暂无实时行情品种数据")).toBeTruthy();
    expect(screen.getByText("暂无已入库的宏观事件信号")).toBeTruthy();
    expect(screen.getByText("暂无历史订单流水")).toBeTruthy();
  });

  it("市场行情基于真实品种支持分类筛选与关键词搜索", () => {
    renderPortal({
      products: SAMPLE_PRODUCTS,
      quoteStatuses: SAMPLE_QUOTES,
    });

    expect(screen.getByText("显示 5 项")).toBeTruthy();
    const catGroup = screen.getByRole("group", { name: "按品种分类筛选行情" });
    fireEvent.click(within(catGroup).getByRole("button", { name: "银行积存金" }));
    expect(screen.getByText("显示 2 项")).toBeTruthy();

    const searchInput = screen.getByRole("searchbox", { name: "搜索行情品种" });
    fireEvent.change(searchInput, { target: { value: "浙商" } });
    expect(screen.getByText("显示 1 项")).toBeTruthy();
    expect(screen.getByText("浙商银行积存金")).toBeTruthy();
    // 汇率卡片展示真实 USD/CNY 汇率
    expect(screen.getByText("7.2450")).toBeTruthy();
  });

  it("宏观资讯基于真实事件支持类型筛选与仅看高风险过滤", () => {
    renderPortal({ newsOverview: SAMPLE_NEWS });

    expect(screen.getByText("显示 3 条资讯")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "仅看高风险" }));
    expect(screen.getByText("显示 2 条资讯")).toBeTruthy();

    const typeGroup = screen.getByRole("group", { name: "按事件类型筛选资讯" });
    fireEvent.click(within(typeGroup).getByRole("button", { name: "地缘政治" }));
    expect(screen.getByText("显示 1 条资讯")).toBeTruthy();
    expect(screen.getByText("地缘紧张推升避险买盘")).toBeTruthy();
  });

  it("影子账本支持净值区间切换与真实流水方向筛选", async () => {
    renderPortal({
      orders: [
        {
          client_order_id: "ord_1",
          bank_order_id: "BK101",
          order_type: "MARKET",
          direction: "BUY",
          requested_grams: 1,
          filled_grams: 1,
          execution_price: 798.0,
          fee: 0,
          state: "FILLED",
          bank_event_at: "2026-12-13T02:00:00Z",
          received_at: "2026-12-13T02:00:00Z",
        },
        {
          client_order_id: "ord_2",
          bank_order_id: "BK102",
          order_type: "LIMIT",
          direction: "BUY",
          requested_grams: 1,
          filled_grams: 0,
          execution_price: null,
          fee: 0,
          state: "REJECTED",
          bank_event_at: "2026-12-14T02:00:00Z",
          received_at: "2026-12-14T02:00:00Z",
        },
      ],
    });

    const rangeGroup = await screen.findByRole("group", { name: "选择净值区间" });
    fireEvent.click(within(rangeGroup).getByRole("button", { name: "近 7 日" }));
    expect(screen.getByText(/近 7 日 · 区间首日归零/)).toBeTruthy();

    const kindGroup = screen.getByRole("group", { name: "按流水类型筛选" });
    fireEvent.click(within(kindGroup).getByRole("button", { name: "风控拦截" }));
    const region = await screen.findByRole("region", { name: "影子账本历史流水表" });
    expect(within(region).getAllByRole("row").length).toBe(2);
    expect(within(region).getByText("BK102")).toBeTruthy();
  });

  it("研究方法支持切换模块与 PIT 截止时点验证", () => {
    renderPortal();

    const layerGroup = screen.getByRole("group", { name: "选择研究架构模块" });
    fireEvent.click(within(layerGroup).getByRole("button", { name: "03 融合预测" }));
    expect(screen.getByText("Point-in-Time 截断与决策矩阵")).toBeTruthy();

    const cutoffGroup = screen.getByRole("group", { name: "选择回放截止时点" });
    fireEvent.click(within(cutoffGroup).getByRole("button", { name: "截止 09:30:02" }));
    expect(screen.getByText("拦截 · 数据尚未可用")).toBeTruthy();
  });

  it("账号面板完整支持启动登录、https 授权链接校验与完成登录确认", async () => {
    const onStartLogin = vi.fn(async () => ({
      ok: true,
      message: "已启动登录会话，请扫码确认",
      authorizeUrl: "https://passport.jd.com/auth",
    }));
    const onCompleteLogin = vi.fn(async () => okAction("京东授权已完成"));

    const { rerender } = renderPortal({
      jdAuth: {
        logged_in: false,
        usable_seconds: null,
        expires_at: null,
        reauth_recommended: false,
        refresh_supported: false,
        pending_login: true,
        pending_login_expires_at: "2026-12-14T10:00:00Z",
        authorize_url: "javascript:alert(1)",
      },
      onStartLogin,
      onCompleteLogin,
    });

    fireEvent.click(screen.getByRole("button", { name: /京东黄金账号/ }));

    // 非 https 授权链接必须被拒绝
    expect(screen.queryByRole("link", { name: /打开京东授权页/ })).toBeNull();

    // 合法 https 授权链接正常展示，且可触发启动/完成登录
    rerender(
      <PortalApp
        products={[]}
        quoteStatuses={[]}
        quotesFailed={false}
        referenceGoldPrice={null}
        newsOverview={null}
        liveStatus={null}
        jdHoldings={null}
        orders={[]}
        reconReports={[]}
        jdAuth={{
          logged_in: false,
          usable_seconds: null,
          expires_at: null,
          reauth_recommended: false,
          refresh_supported: false,
          pending_login: true,
          pending_login_expires_at: "2026-12-14T10:00:00Z",
          authorize_url: "https://passport.jd.com/auth",
        }}
        lastUpdated={null}
        onVerifyAuth={vi.fn(async () => okAction("授权有效"))}
        onRenewAuth={vi.fn(async () => okAction("续期成功"))}
        onStartLogin={onStartLogin}
        onCompleteLogin={onCompleteLogin}
        onLogout={vi.fn(async () => okAction("已注销"))}
      />
    );

    expect(screen.getByRole("link", { name: /打开京东授权页/ })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "启动浏览器登录" }));
    await waitFor(() => expect(onStartLogin).toHaveBeenCalledTimes(1));
    expect(screen.getByText("已启动登录会话，请扫码确认")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "确认已完成登录" }));
    await waitFor(() => expect(onCompleteLogin).toHaveBeenCalledTimes(1));
    expect(screen.getByText("京东授权已完成")).toBeTruthy();
  });

  it("影子账本完整支持京东实盘持仓明细、对账/重置、仿真委托及 FIFO 仅看在持筛选", async () => {
    const onReconcileJd = vi.fn(async () => ({ ok: true, message: "京东持仓对账一致" }));
    const onInitLedgerFromJd = vi.fn(async () => ({ ok: true, message: "影子账本已按实盘重置" }));
    const onSubmitPaperOrder = vi.fn(async () => ({ ok: true, message: "本地模拟盘已成交：买入 5g @ ¥710.00" }));
    vi.spyOn(window, "confirm").mockReturnValue(true);

    renderPortal({
      referenceGoldPrice: 710,
      liveStatus: {
        risk_state: "NORMAL",
        kill_switch_active: false,
        is_trading_session: true,
        total_alerts: 0,
        pending_alerts: 0,
        jd_logged_in: true,
        jd_token_expired: false,
        default_initial_cash: 100000,
        sell_fee_rate: 0.004,
        last_reconciliation: null,
        snapshot: {
          as_of: null,
          cash_available: 93000,
          cash_frozen: 0,
          gold_available_g: 10,
          gold_frozen_g: 0,
          gold_total_g: 10,
          cost_basis_per_g: 700,
          realized_pnl: 120,
          unrealized_pnl: 100,
          interest_credited_g: 0.0123,
          interest_pending_g: 0.001,
        },
      },
      jdHoldings: {
        totalGramAll: 10,
        avgCostPrice: 700,
        holdingList: [
          {
            bankCode: "CMBC",
            bankName: "民生银行",
            totalGram: 10,
            avgCostPrice: 700,
            totalIncome: 88.5,
          },
        ],
      },
      orders: [
        {
          client_order_id: "ord_b1",
          bank_order_id: "BK001",
          order_type: "MARKET",
          direction: "BUY",
          requested_grams: 10,
          filled_grams: 10,
          execution_price: 700,
          fee: 0,
          state: "FILLED",
          bank_event_at: "2026-12-10T02:00:00Z",
          received_at: "2026-12-10T02:00:00Z",
        },
        {
          client_order_id: "ord_b2",
          bank_order_id: "BK002",
          order_type: "LIMIT",
          direction: "BUY",
          requested_grams: 5,
          filled_grams: 5,
          limit_price: 705,
          execution_price: 702,
          fee: 0,
          state: "FILLED",
          bank_event_at: "2026-12-11T02:00:00Z",
          received_at: "2026-12-11T02:00:00Z",
        },
        {
          client_order_id: "ord_s1",
          bank_order_id: "BK003",
          order_type: "MARKET",
          direction: "SELL",
          requested_grams: 10,
          filled_grams: 10,
          execution_price: 712,
          fee: 28.48,
          state: "FILLED",
          bank_event_at: "2026-12-12T02:00:00Z",
          received_at: "2026-12-12T02:00:00Z",
        },
      ],
      onReconcileJd,
      onInitLedgerFromJd,
      onSubmitPaperOrder,
    });

    // 签约行明细表展示
    expect(await screen.findByText("民生银行")).toBeTruthy();
    expect(screen.getByText("CMBC")).toBeTruthy();

    // 京东持仓对账与按实盘重置
    fireEvent.click(screen.getByRole("button", { name: "京东持仓对账" }));
    await waitFor(() => expect(onReconcileJd).toHaveBeenCalledTimes(1));
    expect(screen.getByText("京东持仓对账一致")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "按实盘重置影子账本" }));
    await waitFor(() => expect(onInitLedgerFromJd).toHaveBeenCalledTimes(1));
    expect(screen.getByText("影子账本已按实盘重置")).toBeTruthy();

    // 模拟盘快捷克重 + 限价单提交
    fireEvent.click(screen.getByRole("button", { name: "5g" }));
    fireEvent.change(screen.getByLabelText("委托限价"), { target: { value: "708.5" } });
    fireEvent.click(screen.getByRole("button", { name: "模拟买入" }));
    await waitFor(() => expect(onSubmitPaperOrder).toHaveBeenCalledWith("BUY", 5, 708.5));
    expect(screen.getByText("本地模拟盘已成交：买入 5g @ ¥710.00")).toBeTruthy();

    // FIFO 仅看在持筛选（3 笔订单中 BK001 已平仓、BK003 为卖出，仅 BK002 在持）
    const holdToggle = screen.getByRole("button", { name: "仅看在持 (1)" });
    fireEvent.click(holdToggle);
    const region = await screen.findByRole("region", { name: "影子账本历史流水表" });
    expect(within(region).getByText("BK002")).toBeTruthy();
    expect(within(region).queryByText("BK001")).toBeNull();
    expect(within(region).queryByText("BK003")).toBeNull();
  });

  it("全球黄金市场图表支持全屏展示、市场与周期切换及退出全屏", () => {
    renderPortal({ quoteStatuses: SAMPLE_QUOTES });

    const fsBtn = screen.getByRole("button", { name: "全屏查看图表" });
    fireEvent.click(fsBtn);

    const dialog = screen.getByRole("dialog", { name: "全球黄金市场图表全屏视图" });
    expect(within(dialog).getByRole("img", { name: "全球黄金市场全屏分时与K线图" })).toBeTruthy();

    // 在全屏内切换市场与周期
    const marketGroup = within(dialog).getByRole("group", { name: "全屏切换黄金市场" });
    fireEvent.click(within(marketGroup).getByRole("button", { name: "上金所黄金" }));
    expect(within(dialog).getByText("SGE Au99.99")).toBeTruthy();

    const tfGroup = within(dialog).getByRole("group", { name: "全屏切换图表周期" });
    const btn15m = within(tfGroup).getByRole("button", { name: "15m" });
    fireEvent.click(btn15m);
    expect(btn15m.getAttribute("aria-pressed")).toBe("true");

    // 点击退出全屏按钮关闭
    fireEvent.click(within(dialog).getByRole("button", { name: "退出全屏" }));
    expect(screen.queryByRole("dialog", { name: "全球黄金市场图表全屏视图" })).toBeNull();

    // 重新打开后支持按 Escape 退出
    fireEvent.click(fsBtn);
    expect(screen.getByRole("dialog", { name: "全球黄金市场图表全屏视图" })).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("dialog", { name: "全球黄金市场图表全屏视图" })).toBeNull();
  });

  it("全息投影光束首屏计算不受入场缩放动画影响，与切换市场后的展开高度一致", async () => {
    const makeRect = (left: number, top: number, width: number, height: number): DOMRect =>
      ({
        left,
        top,
        width,
        height,
        right: left + width,
        bottom: top + height,
        x: left,
        y: top,
        toJSON: () => ({}),
      }) as DOMRect;

    const origRect = HTMLElement.prototype.getBoundingClientRect;
    const rectSpy = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (
      this: HTMLElement
    ) {
      if (this.classList.contains("market-scene")) return makeRect(0, 0, 1000, 440);
      if (this.classList.contains("globe")) return makeRect(270, 5, 460, 460);
      if (this.classList.contains("holo-wrap")) return makeRect(690, 14, 320, 160);
      // 模拟首帧 holo-project 动画将 .holo-panel 纵向压扁至 12px
      if (this.classList.contains("holo-panel")) return makeRect(690, 96, 70, 12);
      return origRect.call(this);
    });

    try {
      const { container } = renderPortal({ quoteStatuses: SAMPLE_QUOTES });
      const lines = container.querySelectorAll(".holo-beam-svg line");
      expect(lines.length).toBe(2);

      await waitFor(() => {
        const yTop = Number(lines[0].getAttribute("y2"));
        const yBot = Number(lines[1].getAttribute("y2"));
        expect(yTop).toBeCloseTo(22, 1);
        expect(yBot).toBeCloseTo(166, 1);
      });
    } finally {
      rectSpy.mockRestore();
    }
  });

  it("影子账本历史流水默认显示 10 条并支持按 10 条步长加载更多", async () => {
    const orders = Array.from({ length: 15 }, (_, idx) => ({
      client_order_id: `ord-${idx + 1}`,
      bank_order_id: `BK${String(idx + 1).padStart(3, "0")}`,
      order_type: "MARKET",
      direction: "BUY",
      requested_grams: 1,
      filled_grams: 1,
      execution_price: 700 + idx,
      fee: 0,
      state: "FILLED",
      bank_event_at: `2026-12-14T00:${String(idx).padStart(2, "0")}:00Z`,
      received_at: `2026-12-14T00:${String(idx).padStart(2, "0")}:00Z`,
    }));

    renderPortal({ orders });

    const region = await screen.findByRole("region", { name: "影子账本历史流水表" });
    // 表头 1 行 + 默认显示 10 条流水
    expect(within(region).getAllByRole("row").length).toBe(11);
    const loadMoreBtn = within(region).getByRole("button", { name: "加载更多（已显示 10 / 15 条）" });
    fireEvent.click(loadMoreBtn);
    // 加载更多后展示全部 15 条，且按钮消失
    expect(within(region).getAllByRole("row").length).toBe(16);
    expect(within(region).queryByRole("button", { name: /加载更多/ })).toBeNull();
  });

  it("影子账本拒绝非法委托克重与限价输入，并在取消重置确认时不触发回调", async () => {
    const onSubmitPaperOrder = vi.fn(async () => ({ ok: true, message: "ok" }));
    const onInitLedgerFromJd = vi.fn(async () => ({ ok: true, message: "reset" }));
    vi.spyOn(window, "confirm").mockReturnValue(false);

    renderPortal({
      referenceGoldPrice: 710,
      liveStatus: {
        risk_state: "NORMAL",
        kill_switch_active: false,
        is_trading_session: true,
        total_alerts: 0,
        pending_alerts: 0,
        jd_logged_in: true,
        jd_token_expired: false,
        default_initial_cash: 100000,
        sell_fee_rate: 0.004,
        last_reconciliation: null,
        snapshot: {
          as_of: null,
          cash_available: 100000,
          cash_frozen: 0,
          gold_available_g: 0,
          gold_frozen_g: 0,
          gold_total_g: 0,
          cost_basis_per_g: 0,
          realized_pnl: 0,
          unrealized_pnl: 0,
          interest_credited_g: 0,
          interest_pending_g: 0,
        },
      },
      onSubmitPaperOrder,
      onInitLedgerFromJd,
    });

    // 非法克重（<= 0）应拦截并提示
    const gramsInput = await screen.findByLabelText("委托克重");
    fireEvent.change(gramsInput, { target: { value: "0" } });
    fireEvent.click(screen.getByRole("button", { name: "模拟买入" }));
    expect(screen.getByRole("alert").textContent).toContain("请输入大于 0 的有效委托克重");
    expect(onSubmitPaperOrder).not.toHaveBeenCalled();

    // 合法克重但非法限价（<= 0）应拦截并提示
    fireEvent.change(gramsInput, { target: { value: "2" } });
    const limitInput = screen.getByLabelText("委托限价");
    fireEvent.change(limitInput, { target: { value: "-5" } });
    fireEvent.click(screen.getByRole("button", { name: "模拟买入" }));
    expect(screen.getByRole("alert").textContent).toContain("请输入大于 0 的有效委托限价");
    expect(onSubmitPaperOrder).not.toHaveBeenCalled();

    // 取消按实盘重置确认弹窗不应触发回调
    fireEvent.click(screen.getByRole("button", { name: "按实盘重置影子账本" }));
    expect(window.confirm).toHaveBeenCalledTimes(1);
    expect(onInitLedgerFromJd).not.toHaveBeenCalled();
  });

  it("融合盘支持盘段切换并正确展示 K 线读取失败状态", async () => {
    vi.spyOn(api, "getKLines").mockRejectedValue(new Error("kline error"));

    renderPortal();

    // 融合盘 K 线读取失败提示
    await waitFor(() => {
      expect(screen.getByText("融合盘 K 线读取失败")).toBeTruthy();
    });

    // 切换盘段更新激活状态、时段说明与活跃窗口
    const sessionGroup = screen.getByRole("group", { name: "选择研究盘段" });
    const asiaBtn = within(sessionGroup).getByRole("button", { name: "亚盘" });
    fireEvent.click(asiaBtn);
    expect(asiaBtn.getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByText("08:00–15:00 (7H)")).toBeTruthy();

    const europeBtn = within(sessionGroup).getByRole("button", { name: "欧盘" });
    fireEvent.click(europeBtn);
    expect(europeBtn.getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByText("15:00–20:00 (5H)")).toBeTruthy();

    const usBtn = within(sessionGroup).getByRole("button", { name: "美盘" });
    fireEvent.click(usBtn);
    expect(usBtn.getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByText("20:00–05:00 (9H)")).toBeTruthy();
  });

  it("研究洞察支持打开与关闭文章详情弹窗", () => {
    const showModalSpy = vi.fn(function (this: HTMLDialogElement) {
      this.setAttribute("open", "");
    });
    const closeSpy = vi.fn(function (this: HTMLDialogElement) {
      this.removeAttribute("open");
    });
    const origShowModal = HTMLDialogElement.prototype.showModal;
    const origClose = HTMLDialogElement.prototype.close;
    HTMLDialogElement.prototype.showModal = showModalSpy;
    HTMLDialogElement.prototype.close = closeSpy;

    try {
      renderPortal();

      const dialog = document.getElementById("article-dialog") as HTMLDialogElement;
      expect(dialog).toBeTruthy();
      expect(dialog.open).toBe(false);

      // 点击文章卡片按钮打开弹窗并渲染正文
      fireEvent.click(
        screen.getByRole("button", { name: "阅读文章：如何在回测中避免用到未来数据？" })
      );
      expect(showModalSpy).toHaveBeenCalledTimes(1);
      expect(dialog.open).toBe(true);
      expect(within(dialog).getByRole("heading", { level: 2 }).textContent).toBe(
        "如何在回测中避免用到未来数据？"
      );

      // 点击关闭按钮清空并关闭弹窗
      fireEvent.click(within(dialog).getByRole("button", { name: "关闭" }));
      expect(closeSpy).toHaveBeenCalledTimes(1);
      expect(dialog.open).toBe(false);
      expect(document.getElementById("article-title")?.textContent).toBe("");
    } finally {
      HTMLDialogElement.prototype.showModal = origShowModal;
      HTMLDialogElement.prototype.close = origClose;
    }
  });

  it("研究洞察弹窗在缺少 showModal/close 时通过 open 属性降级开关", () => {
    const origShowModal = HTMLDialogElement.prototype.showModal;
    const origClose = HTMLDialogElement.prototype.close;
    // 模拟不支持原生 showModal / close 的运行环境
    Object.defineProperty(HTMLDialogElement.prototype, "showModal", {
      value: undefined,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(HTMLDialogElement.prototype, "close", {
      value: undefined,
      configurable: true,
      writable: true,
    });

    try {
      renderPortal();

      const dialog = document.getElementById("article-dialog") as HTMLDialogElement;
      expect(dialog.hasAttribute("open")).toBe(false);

      fireEvent.click(
        screen.getByRole("button", { name: "阅读文章：如何在回测中避免用到未来数据？" })
      );
      expect(dialog.hasAttribute("open")).toBe(true);

      fireEvent.click(within(dialog).getByRole("button", { name: "关闭" }));
      expect(dialog.hasAttribute("open")).toBe(false);
    } finally {
      Object.defineProperty(HTMLDialogElement.prototype, "showModal", {
        value: origShowModal,
        configurable: true,
        writable: true,
      });
      Object.defineProperty(HTMLDialogElement.prototype, "close", {
        value: origClose,
        configurable: true,
        writable: true,
      });
    }
  });

  it("账号面板遇到无效到期时间不渲染 Invalid Date，且非法 authorize_url 可回退至 pendingUrl", async () => {
    const onStartLogin = vi.fn(async () => ({
      ok: true,
      message: "已启动登录会话",
      authorizeUrl: "https://passport.jd.com/fallback-auth",
    }));

    renderPortal({
      jdAuth: {
        logged_in: true,
        usable_seconds: 3600,
        expires_at: "not-a-valid-date",
        reauth_recommended: false,
        refresh_supported: false,
        pending_login: true,
        pending_login_expires_at: "2026-12-14T10:00:00Z",
        authorize_url: "",
      },
      onStartLogin,
    });

    fireEvent.click(screen.getByRole("button", { name: /京东黄金账号/ }));

    // 无效 expires_at 回退为"有效"，不渲染 "Invalid Date"
    const dialog = document.getElementById("account-dialog") as HTMLDialogElement;
    expect(dialog.textContent).not.toContain("Invalid Date");
    expect(within(dialog).getByText("有效")).toBeTruthy();

    // 后端 authorize_url 为空字符串时，启动登录后回退展示合法 pendingUrl
    fireEvent.click(within(dialog).getByRole("button", { name: "浏览器重新登录" }));
    await waitFor(() => expect(onStartLogin).toHaveBeenCalledTimes(1));

    const authLink = within(dialog).getByRole("link", { name: /打开京东授权页/ });
    expect(authLink.getAttribute("href")).toBe("https://passport.jd.com/fallback-auth");
  });

  it("全局 lastUpdated 高频更新时不触发 Hero/Fusion/Ledger K 线重拉", async () => {
    const getKLinesSpy = vi.spyOn(api, "getKLines").mockResolvedValue([]);
    const props = {
      products: [],
      quoteStatuses: [],
      quotesFailed: false,
      referenceGoldPrice: null,
      newsOverview: null,
      liveStatus: null,
      jdHoldings: null,
      orders: [],
      reconReports: [],
      jdAuth: null,
      lastUpdated: "2026-12-14T08:00:00Z",
      onVerifyAuth: vi.fn(async () => okAction("授权有效")),
      onRenewAuth: vi.fn(async () => okAction("续期成功")),
      onStartLogin: vi.fn(async () => ({
        ok: true,
        message: "已创建登录会话",
        authorizeUrl: "https://passport.jd.com/auth",
      })),
      onCompleteLogin: vi.fn(async () => okAction("登录成功")),
      onLogout: vi.fn(async () => okAction("已注销")),
    };

    const { rerender } = render(<PortalApp {...props} />);
    await waitFor(() => {
      // 首屏分别拉取 Hero(60)、Fusion(1H)、Ledger(日线) 各 1 次
      expect(getKLinesSpy).toHaveBeenCalledTimes(3);
    });

    // 模拟 10 秒轮询更新 lastUpdated，不应触发 K 线重拉
    rerender(<PortalApp {...props} lastUpdated="2026-12-14T08:00:10Z" />);
    rerender(<PortalApp {...props} lastUpdated="2026-12-14T08:00:20Z" />);
    await Promise.resolve();
    expect(getKLinesSpy).toHaveBeenCalledTimes(3);
  });

  it("影子账本接入真实实盘评估、急停开关、交易提醒与京东远程模拟盘", async () => {
    vi.spyOn(api, "getKLines").mockResolvedValue([]);
    vi.spyOn(api, "getJdPaperStatus").mockResolvedValue({
      engine: "jd",
      kill_switch_active: false,
      account: { availableAmount: 82000 },
      overview: { totalAsset: 102500.5, totalGram: 30.25 },
      records: [],
    });
    vi.spyOn(api, "getJdPaperTrades").mockResolvedValue({
      trade_date: "2026-12-14",
      trades: [
        {
          trade_id: "jd_tr_1",
          direction: "BUY",
          bank_code: "CZB",
          bank_name: "浙商银行",
          executed_at: "2026-12-14T02:15:00Z",
          grams: 2,
          price: 621.5,
          source_label: "模拟成交",
        },
      ],
      is_complete: true,
      incomplete_reasons: [],
      pages_fetched: 1,
      skipped_unrecognized: 0,
    });
    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(true);

    const onRunLiveStep = vi.fn(async () => okAction("实盘信号评估完成：HOLD"));
    const onStepPaper = vi.fn(async () => okAction("本地模拟推演完成：无新成交"));
    const onToggleKillSwitch = vi.fn(async () => okAction("已触发实盘人工急停开关"));
    const onConfirmAlert = vi.fn(async () => okAction("已确认交易提醒 alt_99"));
    const onSubmitJdPaperOrder = vi.fn(async () => okAction("京东远程模拟盘已提交：CZB 买入 2g"));

    render(
      <PortalApp
        products={[]}
        quoteStatuses={[]}
        quotesFailed={false}
        referenceGoldPrice={621.5}
        newsOverview={null}
        liveStatus={{
          risk_state: "NORMAL",
          kill_switch_active: false,
          is_trading_session: true,
          total_alerts: 1,
          pending_alerts: 1,
          jd_logged_in: true,
          jd_token_expired: false,
          last_reconciliation: null,
          snapshot: {
            cash_available: 90000,
            cash_frozen: 0,
            gold_total_g: 10,
            gold_available_g: 10,
            gold_frozen_g: 0,
            cost_basis_per_g: 615,
            realized_pnl: 0,
            unrealized_pnl: 65,
            interest_pending_g: 0,
            interest_credited_g: 0,
            as_of: "2026-12-14T08:00:00Z",
          },
        }}
        jdHoldings={null}
        jdSimAutoStatus={{
          enabled: true,
          running: true,
          interval_seconds: 60,
          product_code: "GOLD_ACCUMULATION",
          trade_grams: 2,
          bank: "CZB",
          run_count: 18,
          trade_count: 1,
          last_run_at: "2026-12-14T02:20:00Z",
          last_status: "traded",
          last_message: "自动守护已执行一笔买入",
          last_error: null,
          last_quant_summary: {
            conclusion: "1w 周期满足净收益下界门槛，放行买入",
            raw_action: "BUY",
            approved_action: "BUY",
            delta_g: 2,
            horizon: "1w",
            expected_net_return: 0.0125,
            net_return_lcb: 0.0042,
            win_probability: 0.64,
            expected_cost: 0.004,
            uncertainty: 0.008,
            reason_codes: ["LCB_PASS"],
            risk_flags: [],
            risk_violations: [],
            quote_id: "q_1",
          },
        }}
        alerts={[
          {
            alert_id: "alt_99",
            decision_id: "dec_99",
            created_at: "2026-12-14T02:10:00Z",
            expires_at: "2026-12-14T03:10:00Z",
            action: "BUY",
            suggested_grams: 2,
            current_bid_price: 620.5,
            current_ask_price: 621.5,
            spread: 1.0,
            break_even_price: 624.0,
            net_exit_loss_cny: 5.0,
            horizon_primary: "1w",
            reason_codes: ["LCB_PASS"],
            risk_flags: [],
            state: "ALERT_SENT",
            disclaimer: "研究参考",
            user_confirmed_at: null,
            user_executed_at: null,
          },
        ]}
        orders={[]}
        reconReports={[]}
        jdAuth={null}
        lastUpdated="2026-12-14T08:00:00Z"
        onVerifyAuth={vi.fn(async () => okAction("授权有效"))}
        onRenewAuth={vi.fn(async () => okAction("续期成功"))}
        onStartLogin={vi.fn(async () => okAction("已启动登录"))}
        onCompleteLogin={vi.fn(async () => okAction("登录成功"))}
        onLogout={vi.fn(async () => okAction("已注销"))}
        onRunLiveStep={onRunLiveStep}
        onStepPaper={onStepPaper}
        onToggleKillSwitch={onToggleKillSwitch}
        onConfirmAlert={onConfirmAlert}
        onSubmitJdPaperOrder={onSubmitJdPaperOrder}
      />
    );

    // 验证京东远程模拟盘守护摘要、模拟账户资产与今日成交渲染
    expect(screen.getByText("1w 周期满足净收益下界门槛，放行买入")).toBeTruthy();
    await waitFor(() => {
      expect(screen.getByText("¥102,500.50")).toBeTruthy();
      expect(screen.getByText(/浙商银行/)).toBeTruthy();
    });

    // 触发实盘评估、本地模拟推演、急停开关与交易提醒确认
    fireEvent.click(screen.getByRole("button", { name: "单步实盘评估" }));
    await waitFor(() => expect(onRunLiveStep).toHaveBeenCalledTimes(1));

    fireEvent.click(screen.getByRole("button", { name: "单步本地模拟" }));
    await waitFor(() => expect(onStepPaper).toHaveBeenCalledTimes(1));

    fireEvent.click(screen.getByRole("button", { name: "人工急停" }));
    await waitFor(() => expect(onToggleKillSwitch).toHaveBeenCalledWith(false));

    fireEvent.click(screen.getByRole("button", { name: "确认" }));
    await waitFor(() => expect(onConfirmAlert).toHaveBeenCalledWith("alt_99"));

    // 切换至京东远程模拟盘手动委托并提交买入
    fireEvent.click(screen.getByRole("button", { name: "京东模拟盘" }));
    fireEvent.click(screen.getByRole("button", { name: "京东模拟买入" }));
    await waitFor(() => {
      expect(confirmSpy).toHaveBeenCalledTimes(1);
      expect(onSubmitJdPaperOrder).toHaveBeenCalledWith("BUY", "CZB", 2);
    });
  });
});

describe("App 根组件并发锁与异常处理", () => {
  it("操作并发锁拦截重叠请求，并在后端异常时向用户展示错误信息", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify([]), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );

    let resolveLogin!: (value: Awaited<ReturnType<typeof api.startJdLogin>>) => void;
    const startLoginSpy = vi.spyOn(api, "startJdLogin").mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveLogin = resolve;
        })
    );
    const paperOrderSpy = vi
      .spyOn(api, "submitLocalPaperOrder")
      .mockRejectedValue(new Error("账本服务不可用"));

    render(<App />);

    // 先触发一个进行中的账号登录动作，占住全局并发锁
    fireEvent.click(screen.getByRole("button", { name: /京东黄金账号/ }));
    fireEvent.click(screen.getByRole("button", { name: "启动浏览器登录" }));
    await waitFor(() => expect(startLoginSpy).toHaveBeenCalledTimes(1));

    // 在前一个操作未完成时触发模拟盘下单，应被并发锁直接拦截
    fireEvent.click(screen.getByRole("button", { name: "模拟买入" }));
    await waitFor(() => {
      expect(screen.getByRole("alert").textContent).toContain("已有操作正在执行，请稍候");
    });
    expect(paperOrderSpy).not.toHaveBeenCalled();

    // 释放并发锁后再次提交模拟盘下单，后端抛错应展示错误提示
    resolveLogin({
      authorize_url: "https://passport.jd.com/auth",
      expires_at: null,
      message: "已启动登录会话",
    });
    await waitFor(() => {
      expect(screen.getByText("已启动登录会话")).toBeTruthy();
    });

    fireEvent.click(screen.getByRole("button", { name: "模拟买入" }));
    await waitFor(() => {
      expect(paperOrderSpy).toHaveBeenCalledTimes(1);
      expect(screen.getByRole("alert").textContent).toContain("账本服务不可用");
    });
  });

  it("卫星轨道在星群容器内拆分为地球前后双层弧段，形成真实环绕遮挡层级", () => {
    const { container } = renderPortal({
      products: SAMPLE_PRODUCTS,
      quoteStatuses: SAMPLE_QUOTES,
      lastUpdated: "2026-12-14T03:20:00Z",
    });

    const cluster = container.querySelector(".orbital-cluster");
    expect(cluster).toBeTruthy();

    const children = Array.from(cluster!.children);
    const backIdx = children.findIndex((el) => el.classList.contains("sat-orbit-back"));
    const globeIdx = children.findIndex((el) => el.classList.contains("globe"));
    const frontIdx = children.findIndex((el) => el.classList.contains("sat-orbit-front"));
    const dialIdx = children.findIndex((el) => el.classList.contains("dial-row"));

    expect(backIdx).toBeGreaterThanOrEqual(0);
    expect(globeIdx).toBeGreaterThan(backIdx);
    expect(frontIdx).toBeGreaterThan(globeIdx);
    expect(dialIdx).toBeGreaterThan(frontIdx);

    expect(cluster!.querySelectorAll(".sat-orbit-arc-back")).toHaveLength(3);
    expect(cluster!.querySelectorAll(".sat-orbit-ellipse.sat-orbit-arc-front")).toHaveLength(3);
    expect(cluster!.querySelectorAll(".sat-orbit-front line")).toHaveLength(3);

    const bankDial = container.querySelector('.dial[data-market="bank"]');
    expect(bankDial?.getAttribute("aria-pressed")).toBe("true");
  });
});
