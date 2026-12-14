import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import type {
  AlertPayload,
  JDHoldingsResponse,
  JDSimAutoTradeStatus,
  KLineBar,
  LiveStatusResponse,
  OrderEvent,
  ReconciliationReport,
} from "../api/types";
import { computeFifoOrders, type LotStatus } from "./ledgerFifo";
import type { LedgerActionResult, LedgerKindKey, SimulationStepFeedback } from "./portalData";
import { PortalLiveSimPanel } from "./PortalLiveSimPanel";
import { formatBjtDateTime, formatBjtMonthDay } from "./portalTime";

export { computeFifoOrders } from "./ledgerFifo";

interface PortalLedgerProps {
  liveStatus: LiveStatusResponse | null;
  jdHoldings: JDHoldingsResponse | null;
  jdHoldingsMessage?: string | null;
  holdingsConfirmedAt?: string | null;
  liveFailed?: boolean;
  jdSimAutoStatus?: JDSimAutoTradeStatus | null;
  jdSimAutoFailed?: boolean;
  alerts?: AlertPayload[];
  alertsFailed?: boolean;
  lastStepFeedback?: SimulationStepFeedback | null;
  orders: OrderEvent[];
  ordersLoaded?: boolean;
  ordersFailed?: boolean;
  reconReports: ReconciliationReport[];
  referenceGoldPrice: number | null;
  lastUpdated?: string | null;
  onReconcileJd?: () => Promise<LedgerActionResult>;
  onInitLedgerFromJd?: () => Promise<LedgerActionResult>;
  onRunLiveStep?: () => Promise<LedgerActionResult>;
  onStepPaper?: () => Promise<LedgerActionResult>;
  onToggleKillSwitch?: (resume: boolean) => Promise<LedgerActionResult>;
  onConfirmAlert?: (alertId: string) => Promise<LedgerActionResult>;
  onDeclineAlert?: (alertId: string) => Promise<LedgerActionResult>;
  onExecuteAlert?: (
    alertId: string,
    payload: { filled_grams: number; filled_price: number; fee?: number; bank_order_id?: string }
  ) => Promise<LedgerActionResult>;
  onSubmitPaperOrder?: (
    direction: "BUY" | "SELL",
    grams: number,
    limitPrice?: number
  ) => Promise<LedgerActionResult>;
  onSubmitJdPaperOrder?: (
    direction: "BUY" | "SELL",
    bank: string,
    grams: number
  ) => Promise<LedgerActionResult>;
}

function formatCny(value: number, signed = false): string {
  const formatted = Math.abs(value).toLocaleString("zh-CN", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  if (!signed) return `¥${formatted}`;
  return `${value >= 0 ? "+" : "-"}¥${formatted}`;
}

function lotStatusLabel(status: LotStatus, remainingGrams: number): { text: string; tone: string } {
  switch (status) {
    case "HOLDING":
      return { text: "在持", tone: "ok" };
    case "PARTIAL":
      return { text: `余 ${remainingGrams.toFixed(4)}g`, tone: "stale" };
    case "CLOSED":
      return { text: "已平仓", tone: "ref" };
    case "SELL":
      return { text: "卖出", tone: "sell" };
    case "UNFILLED":
      return { text: "未成交", tone: "ref" };
  }
}

const ORDER_PAGE_SIZE = 10;

const JD_SIM_BANKS = [
  { code: "CZB", label: "浙商银行 (CZB)" },
  { code: "CMBC", label: "民生银行 (CMBC)" },
  { code: "ICBC", label: "工商银行 (ICBC)" },
  { code: "CIB", label: "兴业银行 (CIB)" },
  { code: "GDB", label: "广发银行 (GDB)" },
  { code: "SPDB", label: "浦发银行 (SPDB)" },
] as const;

export const PortalLedger = memo(function PortalLedger({
  liveStatus,
  jdHoldings,
  jdHoldingsMessage = null,
  holdingsConfirmedAt = null,
  liveFailed = false,
  jdSimAutoStatus = null,
  jdSimAutoFailed = false,
  alerts = [],
  alertsFailed = false,
  lastStepFeedback = null,
  orders,
  ordersLoaded = true,
  ordersFailed = false,
  reconReports,
  referenceGoldPrice,
  onReconcileJd,
  onInitLedgerFromJd,
  onRunLiveStep,
  onStepPaper,
  onToggleKillSwitch,
  onConfirmAlert,
  onDeclineAlert,
  onExecuteAlert,
  onSubmitPaperOrder,
  onSubmitJdPaperOrder,
}: PortalLedgerProps) {
  const [navRange, setNavRange] = useState<7 | 30 | 90>(30);
  const [kindFilter, setKindFilter] = useState<LedgerKindKey>("all");
  const [onlyHolding, setOnlyHolding] = useState(false);
  const [orderDisplayLimit, setOrderDisplayLimit] = useState(ORDER_PAGE_SIZE);
  const [orderEngine, setOrderEngine] = useState<"local" | "jd">("local");
  const [jdBank, setJdBank] = useState<string>(jdSimAutoStatus?.bank || "CZB");
  const [grams, setGrams] = useState("2");
  const [limitPrice, setLimitPrice] = useState("");
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<LedgerActionResult | null>(null);
  const [dailyBars, setDailyBars] = useState<KLineBar[]>([]);
  const [dailyBarsLoading, setDailyBarsLoading] = useState(true);
  const [dailyBarsFailed, setDailyBarsFailed] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // 拉取 CMBC-JCJ 真实日线用于计算影子净值曲线与买入持有基准（挂载加载 + 5 分钟低频静默刷新）
  useEffect(() => {
    let active = true;
    let hasData = false;
    let currentController: AbortController | null = null;

    const loadDailyBars = async (silent: boolean) => {
      if (silent && typeof document !== "undefined" && document.hidden) return;
      currentController?.abort();
      const controller = new AbortController();
      currentController = controller;
      if (!silent) {
        setDailyBarsLoading(true);
        setDailyBarsFailed(false);
      }

      try {
        const bars = await api.getKLines("CMBC-JCJ", "day", controller.signal, 100);
        if (!active || controller.signal.aborted) return;
        hasData = bars.length > 0;
        setDailyBars(bars);
        setDailyBarsFailed(false);
        setDailyBarsLoading(false);
      } catch {
        if (!active || controller.signal.aborted) return;
        if (!hasData) {
          setDailyBars([]);
          setDailyBarsFailed(true);
        }
        setDailyBarsLoading(false);
      }
    };

    void loadDailyBars(false);
    const timer = window.setInterval(() => {
      void loadDailyBars(true);
    }, 300_000);

    return () => {
      active = false;
      window.clearInterval(timer);
      currentController?.abort();
    };
  }, []);

  const snap = liveStatus?.snapshot ?? null;
  const configuredInitialCash = liveStatus?.default_initial_cash ?? 100000;
  const sellFeeRate = liveStatus?.sell_fee_rate ?? 0.004;

  // 基于真实日线与历史成交流水重建区间净值曲线
  const navMetrics = useMemo(() => {
    if (!ordersLoaded || ordersFailed) {
      return null;
    }

    const slice = dailyBars
      .map((bar) => ({ bar, ts: new Date(bar.bar_time).getTime() }))
      .filter((item) => Number.isFinite(item.ts))
      .slice(-navRange);
    if (slice.length < 2) {
      return null;
    }

    const filledOrders = orders
      .filter(
        (o) =>
          (o.state === "FILLED" || o.state === "PARTIALLY_FILLED") &&
          o.execution_price != null &&
          (o.filled_grams ?? o.requested_grams) > 0
      )
      .map((o) => {
        const rawTime = o.bank_event_at ?? o.received_at;
        return {
          ts: rawTime ? new Date(rawTime).getTime() : Number.NaN,
          side: o.direction.toUpperCase(),
          grams: o.filled_grams ?? o.requested_grams,
          price: o.execution_price as number,
          fee: o.fee ?? 0,
        };
      })
      .filter((o) => Number.isFinite(o.ts))
      .sort((a, b) => a.ts - b.ts);

    const strategyRaw: number[] = [];
    const benchRaw: number[] = [];
    const labels: string[] = [];

    for (const { bar, ts } of slice) {
      const barEndMs = ts + 24 * 3600 * 1000;
      let cash = configuredInitialCash;
      let gold = 0;

      if (filledOrders.length > 0) {
        for (const ord of filledOrders) {
          if (ord.ts > barEndMs) break;
          if (ord.side === "BUY") {
            cash -= ord.grams * ord.price + ord.fee;
            gold += ord.grams;
          } else if (ord.side === "SELL") {
            cash += ord.grams * ord.price - ord.fee;
            gold = Math.max(0, gold - ord.grams);
          }
        }
      } else if (snap) {
        cash = snap.cash_available + snap.cash_frozen;
        gold = snap.gold_total_g;
      }

      const nav = cash + gold * bar.close_price;
      strategyRaw.push(nav > 0 ? nav : configuredInitialCash);
      benchRaw.push(bar.close_price);
      labels.push(formatBjtMonthDay(bar.bar_time, { dotSeparator: true }));
    }

    const s0 = strategyRaw[0];
    const b0 = benchRaw[0];
    const sN = strategyRaw.map((v) => (s0 > 0 ? v / s0 - 1 : 0));
    const bN = benchRaw.map((v) => (b0 > 0 ? v / b0 - 1 : 0));
    const last = sN.length - 1;
    const ret = sN[last];
    const excess = (sN[last] - bN[last]) * 100;
    return { sN, bN, labels, ret, excess };
  }, [dailyBars, navRange, orders, ordersLoaded, ordersFailed, configuredInitialCash, snap]);

  const drawNavChart = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w < 10 || h < 10) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    if (!navMetrics) {
      ctx.font = '12px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
      ctx.fillStyle = "rgba(155, 188, 204, 0.78)";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(
        dailyBarsLoading
          ? "正在加载真实日线净值数据…"
          : dailyBarsFailed
            ? "日线行情读取失败，暂无法绘制净值曲线"
            : ordersFailed
              ? "订单流水读取失败，暂无法绘制净值曲线"
              : !ordersLoaded
                ? "正在加载历史订单数据…"
                : "暂无足够日线数据绘制净值曲线",
        w / 2,
        h / 2
      );
      return;
    }

    const { sN, bN, labels } = navMetrics;
    const count = sN.length;
    const all = sN.concat(bN);
    let lo = Math.min(...all, 0);
    let hi = Math.max(...all, 0);
    const pad = (hi - lo) * 0.15 || 0.01;
    lo -= pad;
    hi += pad;

    const L = 14;
    const R = 56;
    const T = 16;
    const B = 26;
    const pw = w - L - R;
    const ph = h - T - B;
    const x = (i: number) => L + (i / (count - 1)) * pw;
    const y = (v: number) => T + ((hi - v) / (hi - lo)) * ph;

    ctx.font = '10px "SF Mono", Menlo, monospace';
    ctx.textBaseline = "middle";
    for (let k = 0; k <= 4; k++) {
      const v = hi - (k / 4) * (hi - lo);
      const yy = T + (k / 4) * ph;
      ctx.strokeStyle = "rgba(116,162,184,0.12)";
      ctx.beginPath();
      ctx.moveTo(L, yy);
      ctx.lineTo(L + pw, yy);
      ctx.stroke();
      ctx.fillStyle = "rgba(155,188,204,0.72)";
      ctx.textAlign = "left";
      ctx.fillText(`${v >= 0 ? "+" : ""}${(v * 100).toFixed(1)}%`, L + pw + 6, yy);
    }

    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = "rgba(200,225,235,0.28)";
    ctx.beginPath();
    ctx.moveTo(L, y(0));
    ctx.lineTo(L + pw, y(0));
    ctx.stroke();
    ctx.restore();

    const grad = ctx.createLinearGradient(0, T, 0, T + ph);
    grad.addColorStop(0, "rgba(107,216,230,0.28)");
    grad.addColorStop(1, "rgba(107,216,230,0)");
    ctx.beginPath();
    sN.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
    ctx.lineTo(x(count - 1), y(lo));
    ctx.lineTo(x(0), y(lo));
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    const strokeLine = (arr: number[], color: string, width: number) => {
      ctx.beginPath();
      arr.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.lineJoin = "round";
      ctx.stroke();
    };
    strokeLine(bN, "rgba(240,190,116,0.9)", 1.4);
    strokeLine(sN, "#6bd8e6", 1.9);

    const last = count - 1;
    ctx.fillStyle = "#e8fcff";
    ctx.beginPath();
    ctx.arc(x(last), y(sN[last]), 3, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "rgba(155,188,204,0.78)";
    ctx.textBaseline = "top";
    for (const [i, align] of [
      [0, "left"],
      [Math.floor(last / 2), "center"],
      [last, "right"],
    ] as const) {
      ctx.textAlign = align;
      ctx.fillText(labels[i], x(i), T + ph + 8);
    }
  }, [navMetrics, dailyBarsLoading, dailyBarsFailed, ordersLoaded, ordersFailed]);

  useEffect(() => {
    drawNavChart();
    window.addEventListener("resize", drawNavChart);
    const canvas = canvasRef.current;
    const ro =
      canvas && typeof ResizeObserver !== "undefined"
        ? new ResizeObserver(() => drawNavChart())
        : null;
    if (canvas && ro) ro.observe(canvas);
    return () => {
      window.removeEventListener("resize", drawNavChart);
      ro?.disconnect();
    };
  }, [drawNavChart]);

  // 京东实盘统计指标
  const jdTotalIncome = useMemo(
    () => (jdHoldings?.holdingList ?? []).reduce((sum, item) => sum + (item.totalIncome ?? 0), 0),
    [jdHoldings]
  );
  const jdHoldingCost = jdHoldings ? jdHoldings.totalGramAll * jdHoldings.avgCostPrice : null;
  const jdGrossValue =
    jdHoldings && referenceGoldPrice !== null ? jdHoldings.totalGramAll * referenceGoldPrice : null;
  const jdSellFee = jdGrossValue !== null ? jdGrossValue * sellFeeRate : null;
  const jdSellValuation = jdGrossValue !== null && jdSellFee !== null ? jdGrossValue - jdSellFee : null;

  // 真实订单 FIFO 批次核算（倒序展示最新流水）
  const enrichedOrders = useMemo(
    () => computeFifoOrders(orders, referenceGoldPrice).reverse(),
    [orders, referenceGoldPrice]
  );
  const openPositionCost = useMemo(
    () =>
      enrichedOrders.reduce((sum, item) => {
        if (item.remainingGrams <= 0 || item.order.execution_price == null) return sum;
        return sum + item.remainingGrams * item.order.execution_price;
      }, 0),
    [enrichedOrders]
  );
  const deductedCashCost = snap ? Math.max(0, configuredInitialCash - snap.cash_available) : openPositionCost;
  const holdingCount = useMemo(
    () => enrichedOrders.filter((item) => item.lotStatus === "HOLDING" || item.lotStatus === "PARTIAL").length,
    [enrichedOrders]
  );

  // 按方向和 FIFO 在持状态过滤真实订单
  const visibleRealOrders = useMemo(() => {
    return enrichedOrders.filter((item) => {
      if (onlyHolding && item.lotStatus !== "HOLDING" && item.lotStatus !== "PARTIAL") {
        return false;
      }
      if (kindFilter === "all") return true;
      const side = item.order.direction.toUpperCase();
      const kind: Exclude<LedgerKindKey, "all"> =
        item.lotStatus === "UNFILLED"
          ? "block"
          : side === "BUY"
            ? "buy"
            : side === "SELL"
              ? "sell"
              : "block";
      return kind === kindFilter;
    });
  }, [enrichedOrders, kindFilter, onlyHolding]);

  // 核心指标严格取真实状态，缺失时不伪造演示数值
  const shadowGrams = snap?.gold_total_g ?? null;
  const shadowAvgCost = snap?.cost_basis_per_g ?? null;
  const interestCreditedGrams = snap?.interest_credited_g ?? 0;
  const jdGrams = jdHoldings?.totalGramAll ?? null;
  const jdAvgCost = jdHoldings && jdHoldings.avgCostPrice > 0 ? jdHoldings.avgCostPrice : null;
  const costBasisDiff =
    jdAvgCost !== null && shadowAvgCost !== null ? Math.abs(jdAvgCost - shadowAvgCost) : null;
  const gramDiff = jdGrams !== null && shadowGrams !== null ? Math.abs(jdGrams - shadowGrams) : null;
  const latestRecon = reconReports[0] ?? null;
  const reconOk = latestRecon ? latestRecon.matched : null;
  const reconBreachLabel = useMemo(() => {
    if (!latestRecon || latestRecon.matched || !latestRecon.discrepancies?.length) return "";
    const fieldMap: Record<string, { name: string; unit: string; digits: number }> = {
      gold_total_g: { name: "持仓克重", unit: "g", digits: 4 },
      cost_basis_per_g: { name: "单位成本", unit: "元/克", digits: 4 },
      cash_available: { name: "可用现金", unit: "元", digits: 2 },
    };
    const items = latestRecon.discrepancies
      .filter((d) => d.is_breached)
      .map((d) => {
        const meta = fieldMap[d.field_name];
        if (!meta) return d.field_name;
        return `${meta.name}差 ${d.difference.toFixed(meta.digits)} ${meta.unit}`;
      });
    return items.length > 0 ? `（${items.join("、")}）` : "";
  }, [latestRecon]);

  const markPrice = referenceGoldPrice;
  const floatPnl =
    snap?.unrealized_pnl != null
      ? snap.unrealized_pnl
      : markPrice !== null && shadowAvgCost !== null && shadowGrams !== null
        ? (markPrice - shadowAvgCost) * shadowGrams
        : null;
  const navValue =
    snap != null && markPrice !== null
      ? snap.cash_available + snap.cash_frozen + snap.gold_total_g * markPrice
      : snap != null && snap.gold_total_g === 0
        ? snap.cash_available + snap.cash_frozen
        : null;
  const navReturnPct =
    navValue !== null && configuredInitialCash > 0
      ? (navValue - configuredInitialCash) / configuredInitialCash
      : null;

  // 预计现金流估算
  const estimatedCashflow = useMemo(() => {
    const parsedGrams = Number(grams);
    const trimmedLimit = limitPrice.trim();
    const estPrice =
      trimmedLimit !== "" && Number(trimmedLimit) > 0 ? Number(trimmedLimit) : referenceGoldPrice;
    if (!estPrice || !Number.isFinite(parsedGrams) || parsedGrams <= 0) return null;
    return parsedGrams * estPrice;
  }, [grams, limitPrice, referenceGoldPrice]);

  const runLedgerAction = useCallback(
    async (key: string, fn: (() => Promise<LedgerActionResult>) | undefined) => {
      if (!fn || busyAction !== null) return;
      setBusyAction(key);
      setFeedback(null);
      try {
        const res = await fn();
        setFeedback(res);
      } catch (err) {
        setFeedback({
          ok: false,
          message: err instanceof Error ? err.message : "操作失败，请稍后重试",
        });
      } finally {
        setBusyAction(null);
      }
    },
    [busyAction]
  );

  const handleInitLedgerFromJd = () => {
    if (!onInitLedgerFromJd || busyAction !== null) return;
    if (
      !window.confirm(
        `将清空当前本地影子账本流水，按京东真实黄金历史订单流水与持仓重放初始化（初始资金 ¥${configuredInitialCash.toLocaleString("zh-CN")}）。确认继续？`
      )
    ) {
      return;
    }
    void runLedgerAction("init-ledger-jd", onInitLedgerFromJd);
  };

  const handleReconcileJd = () => {
    void runLedgerAction("reconcile-jd", onReconcileJd);
  };

  const handlePaperOrder = (direction: "BUY" | "SELL") => {
    if (busyAction !== null) return;
    const val = Number(grams);
    if (!Number.isFinite(val) || val <= 0) {
      setFeedback({ ok: false, message: "请输入大于 0 的有效委托克重" });
      return;
    }
    if (orderEngine === "jd") {
      if (!onSubmitJdPaperOrder) return;
      const sideText = direction === "BUY" ? "买入" : "卖出";
      if (!window.confirm(`确认向京东远程模拟盘（${jdBank}）提交${sideText} ${val}g 委托？`)) {
        return;
      }
      void runLedgerAction(`paper-${direction.toLowerCase()}`, () =>
        onSubmitJdPaperOrder(direction, jdBank, val)
      );
      return;
    }
    if (!onSubmitPaperOrder) return;
    const trimmedLimit = limitPrice.trim();
    if (trimmedLimit !== "") {
      const parsedLimit = Number(trimmedLimit);
      if (!Number.isFinite(parsedLimit) || parsedLimit <= 0) {
        setFeedback({ ok: false, message: "请输入大于 0 的有效委托限价" });
        return;
      }
      void runLedgerAction(`paper-${direction.toLowerCase()}`, () =>
        onSubmitPaperOrder(direction, val, parsedLimit)
      );
      return;
    }
    void runLedgerAction(`paper-${direction.toLowerCase()}`, () => onSubmitPaperOrder(direction, val));
  };

  const jdActionsDisabled = busyAction !== null || !liveStatus?.jd_logged_in || liveFailed;

  return (
    <section className="ledger-section" id="ledger" aria-labelledby="ledger-title">
      <div className="inner ledger-wrap">
        <div className="portal-sec-header">
          <div className="portal-sec-heading">
            <h2 id="ledger-title">影子账本</h2>
            <p>
              本地影子盘按京东积存金双边报价仿真成交，按先进先出核算批次成本，并与京东实盘持仓逐日对账。
            </p>
          </div>
          <div className="filter-pills" role="group" aria-label="选择净值区间">
            {([7, 30, 90] as const).map((days) => (
              <button
                key={days}
                type="button"
                aria-pressed={navRange === days}
                onClick={() => setNavRange(days)}
              >
                近 {days} 日
              </button>
            ))}
          </div>
        </div>

        {/* 操作结果反馈横幅 */}
        {feedback && (
          <div
            className={`ledger-feedback ${feedback.ok ? "ok" : "error"}`}
            role={feedback.ok ? "status" : "alert"}
          >
            <span>{feedback.message}</span>
            <button
              type="button"
              className="ledger-feedback-close"
              aria-label="关闭提示"
              onClick={() => setFeedback(null)}
            >
              ×
            </button>
          </div>
        )}

        {/* 01: 顶部核心指标 */}
        <dl className="ledger-kpis" aria-label="影子账本核心指标">
          <div className="ledger-kpi">
            <dt>影子账本净值</dt>
            <dd>{navValue !== null ? formatCny(navValue) : "—"}</dd>
            <p>
              {navReturnPct !== null ? (
                <span className={navReturnPct >= 0 ? "up" : "down"}>
                  {navReturnPct >= 0 ? "+" : ""}
                  {(navReturnPct * 100).toFixed(2)}%
                </span>
              ) : (
                <span>—</span>
              )}{" "}
              · 初始资金 ¥{configuredInitialCash.toLocaleString("zh-CN")}
            </p>
          </div>
          <div className="ledger-kpi">
            <dt>当前持仓</dt>
            <dd>
              {shadowGrams !== null ? (
                <>
                  {shadowGrams.toFixed(4)}
                  <small>g</small>
                </>
              ) : (
                "—"
              )}
            </dd>
            <p>FIFO 均价 {shadowAvgCost !== null ? `¥${shadowAvgCost.toFixed(2)}/g` : "—"}</p>
          </div>
          <div className="ledger-kpi">
            <dt>扣点差浮动盈亏</dt>
            <dd className={floatPnl === null ? "" : floatPnl >= 0 ? "up" : "down"}>
              {floatPnl !== null ? formatCny(floatPnl, true) : "—"}
            </dd>
            <p>{markPrice !== null ? `按参考价 ¥${markPrice.toFixed(2)}/g 估值` : "等待实时参考价"}</p>
          </div>
          <div className="ledger-kpi">
            <dt>账实对账</dt>
            <dd className={reconOk === null ? "" : reconOk ? "ok" : "down"}>
              {reconOk === null ? "未对账" : reconOk ? "一致" : "有差异"}
            </dd>
            <p>{latestRecon ? `最近核对 ${formatBjtDateTime(latestRecon.as_of)}` : "尚未执行对账"}</p>
          </div>
        </dl>

        {/* 02: 京东实盘官方持仓与签约行明细 */}
        <div className="ledger-card ledger-block">
          <div className="ledger-card-head">
            <div>
              <strong>京东实盘持仓</strong>
              {holdingsConfirmedAt && (
                <span className="sub">最近采集成功 {formatBjtDateTime(holdingsConfirmedAt)}</span>
              )}
              {jdHoldingsMessage && <span className="sub ledger-warn-text">{jdHoldingsMessage}</span>}
            </div>
            <div className="ledger-head-actions">
              <button
                type="button"
                className="account-btn ledger-btn-emerald"
                disabled={jdActionsDisabled || !onInitLedgerFromJd}
                onClick={handleInitLedgerFromJd}
              >
                {busyAction === "init-ledger-jd" ? "重置中…" : "按实盘重置影子账本"}
              </button>
              <button
                type="button"
                className="account-btn gold"
                disabled={jdActionsDisabled || !onReconcileJd}
                onClick={handleReconcileJd}
              >
                {busyAction === "reconcile-jd" ? "对账中…" : "京东持仓对账"}
              </button>
            </div>
          </div>

          {liveStatus?.jd_token_expired && (
            <div className="ledger-token-alert" role="alert">
              <strong>京东登录凭据已到期失效</strong>
              <p>
                实盘持仓查询与自动同步已受阻。请在右上角账号面板重新登录，或在终端执行{" "}
                <code>uv run python main.py auth login</code> 续期。
              </p>
            </div>
          )}

          {!jdHoldings ? (
            <div className="ledger-empty-body">{jdHoldingsMessage ?? "正在读取本地持仓…"}</div>
          ) : (
            <div className="ledger-custody-body">
              <dl className="ledger-subkpis cols-5" aria-label="京东实盘持仓指标">
                <div className="ledger-subkpi">
                  <dt>黄金持仓</dt>
                  <dd className="gold">
                    {jdHoldings.totalGramAll.toFixed(4)}
                    <small>g</small>
                  </dd>
                  <p>托管行 {jdHoldings.holdingList.length} 家</p>
                </div>
                <div className="ledger-subkpi">
                  <dt>成本均价</dt>
                  <dd>{jdHoldings.avgCostPrice > 0 ? `¥${jdHoldings.avgCostPrice.toFixed(2)}` : "—"}</dd>
                  <p>加权均价 (CNY/g)</p>
                </div>
                <div className="ledger-subkpi">
                  <dt>持仓成本</dt>
                  <dd>{jdHoldingCost !== null ? formatCny(jdHoldingCost) : "—"}</dd>
                  <p>实盘克重 × 均价</p>
                </div>
                <div className="ledger-subkpi">
                  <dt>卖出估值</dt>
                  <dd>{jdSellValuation !== null ? formatCny(jdSellValuation) : "—"}</dd>
                  <p>
                    扣费 ({(sellFeeRate * 100).toFixed(1)}%):{" "}
                    {jdSellFee !== null ? `¥${jdSellFee.toFixed(2)}` : "—"}
                  </p>
                </div>
                <div className="ledger-subkpi">
                  <dt>累计收益</dt>
                  <dd className={jdTotalIncome >= 0 ? "up" : "down"}>{formatCny(jdTotalIncome, true)}</dd>
                  <p>官方清算口径</p>
                </div>
              </dl>

              {jdHoldings.holdingList.length > 0 && (
                <div className="markets-table-scroll ledger-bank-table" tabIndex={0} role="region" aria-label="签约行持仓明细表">
                  <table className="markets-table">
                    <thead>
                      <tr>
                        <th scope="col">托管行</th>
                        <th scope="col">银行代码</th>
                        <th scope="col" className="num">
                          持有克重
                        </th>
                        <th scope="col" className="num">
                          持仓均价
                        </th>
                        <th scope="col" className="num">
                          持仓总成本
                        </th>
                        <th scope="col" className="num">
                          官方累计收益
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {jdHoldings.holdingList.map((item) => (
                        <tr key={item.bankCode}>
                          <td className="mkt-name">{item.bankName}</td>
                          <td>
                            <span className="mkt-tag ref">{item.bankCode}</span>
                          </td>
                          <td className="num ledger-gold-num">{item.totalGram.toFixed(4)} g</td>
                          <td className="num">¥{item.avgCostPrice.toFixed(2)}</td>
                          <td className="num">{formatCny(item.totalGram * item.avgCostPrice)}</td>
                          <td
                            className={`num ${
                              item.totalIncome === null
                                ? ""
                                : item.totalIncome >= 0
                                  ? "mkt-spread-neg"
                                  : "ledger-loss-num"
                            }`}
                          >
                            {item.totalIncome === null ? "—" : formatCny(item.totalIncome, true)}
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

        {/* 02.5: 实盘模拟、风控闭环、交易提醒与京东远程模拟盘 */}
        <PortalLiveSimPanel
          liveStatus={liveStatus}
          liveFailed={liveFailed}
          jdSimAutoStatus={jdSimAutoStatus}
          jdSimAutoFailed={jdSimAutoFailed}
          alerts={alerts}
          alertsFailed={alertsFailed}
          lastStepFeedback={lastStepFeedback}
          busyAction={busyAction}
          onRunAction={runLedgerAction}
          onRunLiveStep={onRunLiveStep}
          onStepPaper={onStepPaper}
          onToggleKillSwitch={onToggleKillSwitch}
          onConfirmAlert={onConfirmAlert}
          onDeclineAlert={onDeclineAlert}
          onExecuteAlert={onExecuteAlert}
        />

        {/* 03: 本地影子账本资产镜像 + 模拟盘手动委托 */}
        <div className="ledger-trade-grid">
          <div className="ledger-card">
            <div className="ledger-card-head">
              <div>
                <strong>本地影子账本 · 资产镜像</strong>
              </div>
              <span className="markets-count">
                初始资金 ¥{configuredInitialCash.toLocaleString("zh-CN")}
              </span>
            </div>
            <div className="ledger-custody-body">
              <dl className="ledger-subkpis cols-3" aria-label="本地影子账本明细">
                <div className="ledger-subkpi">
                  <dt>可用现金</dt>
                  <dd>{snap ? formatCny(snap.cash_available) : "—"}</dd>
                  <p title={`初始 ¥${configuredInitialCash.toLocaleString("zh-CN")} - 在持净成本 ¥${deductedCashCost.toFixed(2)}`}>
                    扣减在持成本 ¥{deductedCashCost.toFixed(2)}
                  </p>
                </div>
                <div className="ledger-subkpi">
                  <dt>黄金持仓</dt>
                  <dd className="gold">
                    {snap ? (
                      <>
                        {snap.gold_total_g.toFixed(4)}
                        <small>g</small>
                      </>
                    ) : (
                      "—"
                    )}
                  </dd>
                  <p>可用: {snap ? `${snap.gold_available_g.toFixed(4)} g` : "—"}</p>
                </div>
                <div className="ledger-subkpi">
                  <dt>持仓均价</dt>
                  <dd>{snap && snap.cost_basis_per_g !== null ? `¥${snap.cost_basis_per_g.toFixed(2)}` : "—"}</dd>
                  <p>单位成本 (元/克)</p>
                </div>
                <div className="ledger-subkpi">
                  <dt>已实现盈亏</dt>
                  <dd className={(snap?.realized_pnl ?? 0) >= 0 ? "up" : "down"}>
                    {snap ? formatCny(snap.realized_pnl, true) : "—"}
                  </dd>
                  <p>已平仓结算</p>
                </div>
                <div className="ledger-subkpi">
                  <dt>浮动盈亏</dt>
                  <dd className={(snap?.unrealized_pnl ?? 0) >= 0 ? "up" : "down"}>
                    {snap ? formatCny(snap.unrealized_pnl, true) : "—"}
                  </dd>
                  <p>在持浮动盯盘</p>
                </div>
                <div className="ledger-subkpi">
                  <dt>累计计息克重</dt>
                  <dd>
                    {snap ? (
                      <>
                        {snap.interest_credited_g.toFixed(4)}
                        <small>g</small>
                      </>
                    ) : (
                      "—"
                    )}
                  </dd>
                  <p>待结: {snap ? `${snap.interest_pending_g.toFixed(4)} g` : "—"}</p>
                </div>
              </dl>
            </div>
          </div>

          <div className="ledger-card ledger-order-card">
            <div className="ledger-card-head">
              <strong>{orderEngine === "local" ? "影子盘 · 仿真执行" : "京东远程模拟盘 · 手动委托"}</strong>
              <div className="ledger-head-actions">
                <div className="filter-pills" role="group" aria-label="选择模拟盘执行引擎">
                  <button
                    type="button"
                    aria-pressed={orderEngine === "local"}
                    onClick={() => setOrderEngine("local")}
                  >
                    本地影子盘
                  </button>
                  <button
                    type="button"
                    aria-pressed={orderEngine === "jd"}
                    onClick={() => setOrderEngine("jd")}
                  >
                    京东模拟盘
                  </button>
                </div>
                <span className="markets-count ledger-gold-num">
                  REF: {referenceGoldPrice ? `¥${referenceGoldPrice.toFixed(2)}/g` : "N/A"}
                </span>
              </div>
            </div>
            <div className="ledger-order-body">
              {orderEngine === "jd" && (
                <div className="ledger-field-group">
                  <div className="ledger-field-label">
                    <label htmlFor="ledger-order-bank">京东模拟盘通道银行</label>
                    {!liveStatus?.jd_logged_in && <span className="ledger-warn-text">需先完成京东授权</span>}
                  </div>
                  <div className="ledger-input-wrap">
                    <select
                      id="ledger-order-bank"
                      value={jdBank}
                      onChange={(e) => setJdBank(e.target.value)}
                      className="ledger-select"
                    >
                      {JD_SIM_BANKS.map((bank) => (
                        <option key={bank.code} value={bank.code}>
                          {bank.label}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              )}

              <div className="ledger-field-group">
                <div className="ledger-field-label">
                  <label htmlFor="ledger-order-grams">委托克重</label>
                  <div className="ledger-quick-grams" role="group" aria-label="快捷克重">
                    {["1", "2", "5", "10"].map((q) => (
                      <button
                        key={q}
                        type="button"
                        aria-pressed={grams === q}
                        onClick={() => setGrams(q)}
                      >
                        {q}g
                      </button>
                    ))}
                  </div>
                </div>
                <div className="ledger-input-wrap">
                  <input
                    id="ledger-order-grams"
                    type="number"
                    step="0.1"
                    min="0.1"
                    value={grams}
                    onChange={(e) => setGrams(e.target.value)}
                    placeholder="2.0000"
                  />
                  <span>克</span>
                </div>
              </div>

              {orderEngine === "local" && (
                <div className="ledger-field-group">
                  <div className="ledger-field-label">
                    <label htmlFor="ledger-order-limit">委托限价（选填，留空为市价单）</label>
                    {limitPrice.trim() !== "" && (
                      <button
                        type="button"
                        className="ledger-clear-btn"
                        onClick={() => setLimitPrice("")}
                      >
                        清除
                      </button>
                    )}
                  </div>
                  <div className="ledger-input-wrap">
                    <input
                      id="ledger-order-limit"
                      type="number"
                      step="0.01"
                      min="0.01"
                      value={limitPrice}
                      onChange={(e) => setLimitPrice(e.target.value)}
                      aria-label="委托限价"
                      placeholder={referenceGoldPrice ? `参考 ¥${referenceGoldPrice.toFixed(2)}` : "留空按市价成交"}
                    />
                    <span>元/克</span>
                  </div>
                </div>
              )}

              <div className="ledger-estimate">
                <span>预计现金流</span>
                <b>{estimatedCashflow !== null ? formatCny(estimatedCashflow) : "—"}</b>
              </div>

              <div className="ledger-order-actions">
                <button
                  type="button"
                  className="ledger-submit buy"
                  disabled={
                    busyAction !== null ||
                    (orderEngine === "local"
                      ? !onSubmitPaperOrder
                      : !onSubmitJdPaperOrder || !liveStatus?.jd_logged_in || Boolean(liveStatus?.kill_switch_active))
                  }
                  onClick={() => handlePaperOrder("BUY")}
                >
                  {busyAction === "paper-buy"
                    ? "委托中…"
                    : orderEngine === "local"
                      ? "模拟买入"
                      : "京东模拟买入"}
                </button>
                <button
                  type="button"
                  className="ledger-submit sell"
                  disabled={
                    busyAction !== null ||
                    (orderEngine === "local"
                      ? !onSubmitPaperOrder
                      : !onSubmitJdPaperOrder || !liveStatus?.jd_logged_in || Boolean(liveStatus?.kill_switch_active))
                  }
                  onClick={() => handlePaperOrder("SELL")}
                >
                  {busyAction === "paper-sell"
                    ? "委托中…"
                    : orderEngine === "local"
                      ? "模拟卖出"
                      : "京东模拟卖出"}
                </button>
              </div>
            </div>
          </div>
        </div>

        {/* 04: 净值曲线 + 实盘/影子镜像 + 对账审计记录 */}
        <div className="ledger-main">
          <div className="ledger-card">
            <div className="ledger-card-head">
              <div>
                <strong>净值曲线</strong>
                <span className="sub">
                  近 {navRange} 日 · 区间首日归零 ·{" "}
                  {navMetrics
                    ? `超额 ${navMetrics.excess >= 0 ? "+" : ""}${navMetrics.excess.toFixed(2)}%`
                    : "待日线计算"}
                </span>
              </div>
              <div className="nav-legend" aria-hidden="true">
                <span>
                  <i style={{ background: "#6bd8e6" }} />
                  影子账本净值
                </span>
                <span>
                  <i style={{ background: "#f0be74" }} />
                  买入持有基准 (CMBC-JCJ)
                </span>
              </div>
            </div>
            <canvas
              className="nav-canvas"
              ref={canvasRef}
              role="img"
              aria-label="影子账本与买入持有基准净值对比曲线"
            />
          </div>

          <div className="ledger-side">
            <div className="ledger-card">
              <div className="ledger-card-head">
                <strong>实盘 / 影子镜像</strong>
                <span className="markets-count">CMBC-JCJ</span>
              </div>
              <div className="mirror-body">
                <div className="mirror-row">
                  <span>京东实盘持仓</span>
                  <b>{jdGrams !== null ? `${jdGrams.toFixed(4)} g` : "—"}</b>
                  <em>{holdingsConfirmedAt ? formatBjtDateTime(holdingsConfirmedAt) : "—"}</em>
                </div>
                <div className="mirror-row">
                  <span>影子账本持仓</span>
                  <b>{shadowGrams !== null ? `${shadowGrams.toFixed(4)} g` : "—"}</b>
                  <em>{latestRecon ? formatBjtDateTime(latestRecon.as_of) : "—"}</em>
                </div>
                <div className="mirror-row">
                  <span>持仓克重差</span>
                  <b>{gramDiff !== null ? `${gramDiff.toFixed(4)} g` : "—"}</b>
                  <em>容差 0.0001 g</em>
                </div>
                {interestCreditedGrams > 0 && (
                  <div className="mirror-row">
                    <span>累计生息入账</span>
                    <b>+{interestCreditedGrams.toFixed(4)} g</b>
                    <em>已计入影子持仓</em>
                  </div>
                )}
                {costBasisDiff !== null && jdAvgCost !== null && (
                  <div className="mirror-row">
                    <span>单位成本差</span>
                    <b>{costBasisDiff.toFixed(4)} 元/克</b>
                    <em>实盘 ¥{jdAvgCost.toFixed(2)} / 容差 0.01</em>
                  </div>
                )}
                <div className={`mirror-verdict ${reconOk === false ? "warn" : ""}`} role="status">
                  <i aria-hidden="true" />
                  {reconOk === null
                    ? "尚未执行账实对账"
                    : reconOk
                      ? "账实一致 · 无需人工介入"
                      : `检测到账实差异${reconBreachLabel} · 建议核查`}
                </div>
              </div>
            </div>

            <div className="ledger-card">
              <div className="ledger-card-head">
                <strong>账实对账审计记录</strong>
                <span className="markets-count">共 {reconReports.length} 条</span>
              </div>
              <ul className="recon-list">
                {reconReports.length > 0 ? (
                  reconReports.map((r) => (
                    <li key={r.report_id} className="recon-item">
                      <time>{formatBjtDateTime(r.as_of)}</time>
                      <span title={r.summary}>{r.summary || (r.matched ? "持仓与成本逐批一致" : "发现差异项")}</span>
                      <span className={`mkt-tag ${r.matched ? "ok" : "stale"}`}>
                        {r.matched ? "账实一致" : "存在差异"}
                      </span>
                    </li>
                  ))
                ) : (
                  <li className="recon-item">
                    <span className="mkt-empty">暂无账实对账记录</span>
                  </li>
                )}
              </ul>
            </div>
          </div>
        </div>

        {/* 05: 影子账本历史流水与 FIFO 在持批次 */}
        <div className="markets-card">
          <div className="markets-toolbar">
            <div className="markets-toolbar-title">
              <strong>影子账本历史流水</strong>
              <span>在持批次按先进先出计算{orders.length > 0 ? ` · 共 ${orders.length} 笔` : ""}</span>
            </div>
            <div className="ledger-toolbar-controls">
              <div className="filter-pills" role="group" aria-label="按流水类型筛选">
                {(
                  [
                    ["all", "全部"],
                    ["buy", "买入"],
                    ["sell", "卖出"],
                    ["block", "风控拦截"],
                  ] as const
                ).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    aria-pressed={kindFilter === key}
                    onClick={() => {
                      setKindFilter(key);
                      setOrderDisplayLimit(ORDER_PAGE_SIZE);
                    }}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                className="ledger-holding-toggle"
                aria-pressed={onlyHolding}
                onClick={() => {
                  setOnlyHolding((prev) => !prev);
                  setOrderDisplayLimit(ORDER_PAGE_SIZE);
                }}
              >
                仅看在持 ({holdingCount})
              </button>
            </div>
          </div>

          <div className="markets-table-scroll" tabIndex={0} role="region" aria-label="影子账本历史流水表">
            {visibleRealOrders.length === 0 ? (
              <div className="mkt-empty">
                {ordersFailed
                  ? "订单流水读取失败，请点击刷新重试"
                  : !ordersLoaded
                    ? "正在读取历史订单…"
                    : onlyHolding
                      ? "暂无在持批次"
                      : orders.length === 0
                        ? "暂无历史订单流水"
                        : "当前筛选下暂无流水"}
              </div>
            ) : (
              <>
                <table className="markets-table">
                  <thead>
                    <tr>
                      <th scope="col">流水单号</th>
                      <th scope="col">方向</th>
                      <th scope="col">FIFO 状态</th>
                      <th scope="col" className="num">
                        成交克重
                      </th>
                      <th scope="col" className="num">
                        成交价
                      </th>
                      <th scope="col" className="num">
                        手续费
                      </th>
                      <th scope="col" className="num">
                        当前浮盈
                      </th>
                      <th scope="col" className="num">
                        时间戳 (CST)
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {visibleRealOrders
                      .slice(0, orderDisplayLimit)
                      .map(({ order: ord, lotStatus, remainingGrams, lotPnl }) => {
                        const isOpen = lotStatus === "HOLDING" || lotStatus === "PARTIAL";
                        const statusMeta = lotStatusLabel(lotStatus, remainingGrams);
                        const side = ord.direction.toUpperCase();
                        const dirClass =
                          lotStatus === "UNFILLED" ? "block" : side === "BUY" ? "buy" : "sell";
                        const dirLabel = side === "BUY" ? "买入" : side === "SELL" ? "卖出" : ord.direction;
                        const filledGrams = ord.filled_grams ?? ord.requested_grams;
                        return (
                          <tr key={ord.client_order_id} className={isOpen ? "ledger-row-open" : undefined}>
                            <td title={ord.client_order_id} style={{ fontFamily: "var(--mono)", fontSize: 11 }}>
                              {ord.bank_order_id || ord.client_order_id}
                            </td>
                            <td>
                              <span className={`ledger-dir ${dirClass}`}>{dirLabel}</span>
                            </td>
                            <td>
                              <span className={`mkt-tag ${statusMeta.tone === "sell" ? "stale" : statusMeta.tone}`}>
                                {statusMeta.text}
                              </span>
                            </td>
                            <td className="num">
                              {filledGrams.toFixed(4)} g
                              {ord.state === "PARTIALLY_FILLED" && (
                                <span className="ledger-inline-note">
                                  部分成交 / 委 {ord.requested_grams.toFixed(4)}g
                                </span>
                              )}
                            </td>
                            <td className="num ledger-gold-num">
                              {ord.execution_price != null ? `¥${ord.execution_price.toFixed(2)}` : "—"}
                              {ord.limit_price != null && (
                                <span className="ledger-inline-note">限 ¥{ord.limit_price.toFixed(2)}</span>
                              )}
                            </td>
                            <td className="num">{ord.fee != null ? `¥${ord.fee.toFixed(2)}` : "—"}</td>
                            <td
                              className={`num ${
                                lotPnl === null
                                  ? ""
                                  : lotPnl >= 0
                                    ? "mkt-spread-neg"
                                    : "ledger-loss-num"
                              }`}
                            >
                              {lotPnl !== null ? formatCny(lotPnl, true) : "—"}
                            </td>
                            <td className="num" style={{ color: "var(--quiet)", fontSize: 11 }}>
                              {formatBjtDateTime(ord.bank_event_at ?? ord.received_at)}
                            </td>
                          </tr>
                        );
                      })}
                  </tbody>
                </table>
                {visibleRealOrders.length > orderDisplayLimit && (
                  <div className="ledger-load-more">
                    <button
                      type="button"
                      className="account-btn"
                      onClick={() => setOrderDisplayLimit((prev) => prev + ORDER_PAGE_SIZE)}
                    >
                      加载更多（已显示 {orderDisplayLimit} / {visibleRealOrders.length} 条）
                    </button>
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      </div>
    </section>
  );
});

export default PortalLedger;
