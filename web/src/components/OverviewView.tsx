import { ArrowRight, ArrowUpRight, MoreHorizontal, Newspaper, Play, Scale } from "lucide-react";
import type {
  AlertPayload,
  Evaluation,
  JDHoldingsResponse,
  JDSimAutoTradeStatus,
  LiveQuoteStatus,
  LiveStatusResponse,
  NewsOverviewResponse,
  ReferenceProduct,
} from "../api/types";
import { formatBeijingTime, londonSpread, quoteBasis } from "../quotes";
import { AlertsPanel } from "./AlertsPanel";
import { QuoteQuality, QuoteTime } from "./QuoteMetadata";
import { JDSimTimeSharingTrend } from "./ScreenTrend";
import type { WorkspaceTab } from "./WorkspaceNav";

interface OverviewViewProps {
  liveStatus: LiveStatusResponse | null;
  jdSimAutoStatus?: JDSimAutoTradeStatus | null;
  jdHoldings: JDHoldingsResponse | null;
  jdHoldingsMessage: string | null;
  holdingsConfirmedAt: string | null;
  liveFailed: boolean;
  quotesFailed: boolean;
  newsOverview: NewsOverviewResponse | null;
  products: ReferenceProduct[];
  quoteStatuses: LiveQuoteStatus[];
  alerts: AlertPayload[];
  alertsLoaded: boolean;
  alertsFailed: boolean;
  evaluation: Evaluation | null;
  focusAlertId: string | null;
  onAlertFocused: () => void;
  busyAction: string | null;
  onNavigate: (tab: WorkspaceTab) => void;
  onEvaluateLive: () => void;
  onConfirmAlert: (id: string) => void;
  onDeclineAlert: (id: string) => void;
  onExecuteAlert: (
    id: string,
    payload: { filled_grams: number; filled_price: number; fee?: number; bank_order_id?: string }
  ) => Promise<boolean>;
  onReconcileJd: () => void;
  onStepPaper: () => void;
  onRefresh: () => void;
  refreshing: boolean;
}

const CORE_QUOTES = [
  { code: "CZB-JCJ", name: "浙商积存金" },
  { code: "ICBC-JCJ", name: "工行积存金" },
  { code: "SGE-Au99.99", name: "上金所 Au99.99" },
];
const formatCny = (value: number) => value.toLocaleString("zh-CN", {
  style: "currency", currency: "CNY", minimumFractionDigits: 2, maximumFractionDigits: 2,
});

const RISK_REASONS: Record<string, string> = {
  KILL_SWITCH_ACTIVE: "急停已启用",
  HALT_RECONCILE_ACTIVE: "对账熔断保护",
  WEEKLY_LOSS_LIMIT_BREACHED: "触及周止损上限",
  DAILY_LOSS_LIMIT_BREACHED: "触及日止损上限",
  NO_NEW_RISK_BLOCKS_BUY: "当前禁止开新仓",
  REDUCE_ONLY_BLOCKS_BUY: "当前仅允许减仓",
  INVALID_TRADE_PRICE_OR_QUANTITY: "价格或克重无效",
  INVALID_TRADE_DIRECTION: "交易方向无效",
  INSUFFICIENT_CASH: "可用资金不足",
  INSUFFICIENT_GOLD_INVENTORY: "可用持仓不足",
  MAX_GOLD_EXPOSURE_EXCEEDED: "敞口上限保护",
  PORTFOLIO_GOLD_EXPOSURE_LIMIT_BREACHED: "组合总黄金敞口超限",
  DEGRADED_TIMESFM: "TimesFM 底座降级",
  DEGRADED_KRONOS: "Kronos 底座降级",
  DEGRADED_HMM: "HMM 体制模型降级",
  POSITION_STATE_BLOCKS_ENTRY_ENTRY_PENDING: "开仓在途防重复下单",
  POSITION_STATE_BLOCKS_ENTRY_LONG: "已有持仓禁止重复开仓",
  POSITION_STATE_BLOCKS_ENTRY_COOLDOWN: "平仓冷却期限制",
  POSITION_STATE_BLOCKS_ENTRY_HALTED: "持仓状态机熔断",
  UNVERIFIED_HOLDOUT_STRATEGY: "未通过留出验收（仅观察）",
  AUXILIARY_STRATEGY_ERROR: "辅助策略评估异常",
};

const ACTION_LABELS: Record<string, string> = {
  BUY: "买入",
  SELL: "卖出",
  HOLD: "观望",
  ABSTAIN: "弃权",
};

function LatestEvaluation({ evaluation }: { evaluation: Evaluation | null }) {
  if (!evaluation) return <p className="text-sm text-slate-400">尚未运行评估。</p>;
  const strategies = "result" in evaluation ? (evaluation.result.strategy_results ?? []) : [];
  return (
    <div className="space-y-2 text-sm">
      <p className="break-words">
        {"error" in evaluation
          ? <span className="text-rose-200">评估失败 · {evaluation.error}</span>
          : evaluation.result.message}
      </p>
      <div className="flex flex-wrap gap-x-2 text-xs text-slate-400">
        <time dateTime={evaluation.at}>{formatBeijingTime(evaluation.at)} 北京时间</time>
        {"result" in evaluation && <span>{evaluation.result.product_code}</span>}
        {"result" in evaluation && evaluation.result.is_reference_estimated && (
          <span className="text-amber-300">参考价估算辅助</span>
        )}
      </div>
      {"result" in evaluation && evaluation.result.risk_violations.length > 0 && (
        <p className="break-words text-xs text-rose-200">
          风控原因 · {evaluation.result.risk_violations.map((reason) => RISK_REASONS[reason] ?? reason).join("、")}
        </p>
      )}
      {strategies.length > 0 && (
        <div className="mt-2 space-y-1.5 border-t border-white/10 pt-2">
          <p className="text-xs font-medium text-slate-300">并行策略结果（{strategies.length} 套）</p>
          <div className="grid gap-1.5 sm:grid-cols-2">
            {strategies.map((item) => {
              const action = item.approved_decision?.action ?? "—";
              const actionLabel = ACTION_LABELS[action] ?? action;
              const lcb = item.prediction?.net_return_lcb;
              const expRet = item.prediction?.expected_net_return;
              return (
                <div
                  key={item.strategy_id}
                  className="rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-2 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-1">
                    <span className="font-medium text-slate-100">{item.strategy_label}</span>
                    <span
                      className={
                        action === "BUY"
                          ? "rounded bg-emerald-500/20 px-1.5 py-0.5 font-medium text-emerald-200"
                          : action === "SELL"
                            ? "rounded bg-rose-500/20 px-1.5 py-0.5 font-medium text-rose-200"
                            : "rounded bg-white/10 px-1.5 py-0.5 text-slate-200"
                      }
                    >
                      {actionLabel}
                    </span>
                  </div>
                  <div className="mt-1 flex flex-wrap gap-x-2 gap-y-0.5 text-[11px] text-slate-400">
                    {item.prediction && (
                      <span>
                        周期 {item.prediction.horizon} · 预期 {(expRet! * 100).toFixed(2)}% · LCB {(lcb! * 100).toFixed(2)}%
                      </span>
                    )}
                    {!item.holdout_verified && (
                      <span className="text-amber-300">未通过留出验收·仅观察</span>
                    )}
                    {item.alert && (
                      <span className="text-sky-300">
                        提醒 {item.alert.category === "RESEARCH_ONLY" ? "研究参考" : "可执行"}
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

export function OverviewView({
  liveStatus, jdSimAutoStatus, jdHoldings, jdHoldingsMessage, holdingsConfirmedAt, liveFailed, quotesFailed, newsOverview,
  products, quoteStatuses, alerts, alertsLoaded, alertsFailed, evaluation, focusAlertId, onAlertFocused,
  busyAction, onNavigate, onEvaluateLive, onConfirmAlert, onDeclineAlert, onExecuteAlert,
  onReconcileJd, onStepPaper, onRefresh, refreshing,
}: OverviewViewProps) {
  const statusMap = new Map(quoteStatuses.map((status) => [status.product_code, status]));
  const productMap = new Map(products.map((product) => [product.code, product]));
  const domestic = statusMap.get("CMBC-JCJ");
  const london = statusMap.get("WG-XAUUSD");
  const domesticQuote = domestic?.latest;
  const londonQuote = london?.latest;
  const spread = londonSpread(domestic, london, quotesFailed);
  const snapshot = liveStatus?.snapshot;
  const equity = snapshot && (snapshot.gold_total_g === 0 || domesticQuote)
    ? snapshot.cash_available + snapshot.cash_frozen + snapshot.gold_total_g * (domesticQuote?.price ?? 0)
    : null;
  const reconciliation = liveStatus?.last_reconciliation;
  const recentNews = newsOverview?.news_events.slice(0, 3);

  return (
    <div className="flex flex-col gap-6 sm:gap-8">
      <section className="market-stage" aria-labelledby="market-title">
        <div className="market-orbit" aria-hidden="true"><span /></div>
        <div className="relative p-5 sm:p-9 lg:px-11 lg:pt-10">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h1 id="market-title" className="text-[1.65rem] font-semibold tracking-tight sm:text-3xl">黄金行情</h1>
            <button type="button" onClick={() => onNavigate("markets")} className="quiet-button min-h-9 px-2 text-sm">
              查看全部行情 <ArrowUpRight className="size-4" />
            </button>
          </div>
          <div className="mt-7 sm:mt-9">
            <p className="text-sm text-slate-300">民生银行积存金</p>
            <p className="market-price overview-price mt-1 flex items-baseline gap-2">
              <span>{domesticQuote ? formatCny(domesticQuote.price) : "—"}</span>
              <span className="text-sm font-medium tracking-normal text-slate-300 sm:text-base">元/克</span>
            </p>
            <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-300 sm:text-sm">
              <span>{quoteBasis(domesticQuote?.price_side)}</span>
              <QuoteQuality quote={domesticQuote} />
              <QuoteTime quote={domesticQuote} showLabel />
              {domesticQuote && <span>北京时间</span>}
            </div>
          </div>
          <div className="mt-7 grid grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)] gap-x-3 border-t border-white/12 pt-4 sm:mt-9 sm:gap-x-8 sm:pt-5 lg:max-w-3xl">
            <div>
              <p className="text-sm text-slate-300">伦敦金折合</p>
              <p className="mt-1 text-xl font-medium tracking-tight tabular-nums">
                <span>{london?.cny_per_g != null ? formatCny(london.cny_per_g) : "—"}</span>
                <span className="ml-1.5 text-xs font-normal text-slate-300">元/克</span>
              </p>
              <p className="mt-1.5 flex flex-wrap gap-x-2 gap-y-1 text-xs text-slate-300">
                <QuoteQuality quote={londonQuote} />
                <QuoteTime quote={londonQuote} showLabel />
              </p>
            </div>
            <div className="min-w-0 border-l border-white/12 pl-3 sm:pl-6">
              <p className="text-sm text-slate-300">{spread.value === null ? "价差不可用" : spread.reason ? "参考价差" : "溢价"}</p>
              {spread.value !== null && (
                <p className="mt-1 text-xl font-medium tracking-tight tabular-nums">
                  {spread.value >= 0 ? "+" : ""}{spread.value.toFixed(2)}
                  <span className="ml-1.5 text-xs font-normal text-slate-300">元/克</span>
                </p>
              )}
              {spread.reason && <p className="mt-1.5 text-xs text-slate-300">{spread.reason}</p>}
            </div>
          </div>
        </div>
      </section>

      <ul aria-label="更多黄金报价" className="quote-tape order-1 grid divide-y divide-white/10 sm:order-none sm:grid-cols-3 sm:divide-x sm:divide-y-0">
        {CORE_QUOTES.map(({ code, name }) => {
          const quote = statusMap.get(code)?.latest;
          const product = productMap.get(code);
          return (
            <li key={code} className="min-w-0 px-4 py-3.5 sm:px-5">
              <div className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-1 text-sm">
                <span className="text-slate-200">{product?.name ?? name}</span>
                <span className="font-semibold tabular-nums">{quote ? formatCny(quote.price) : "—"}</span>
              </div>
              <div className="mt-1.5 flex flex-wrap gap-x-2 gap-y-1 text-xs text-slate-400">
                <span>{quoteBasis(quote?.price_side ?? product?.price_side)}{quote && " · 元/克"}</span>
                <QuoteQuality quote={quote} />
                <QuoteTime quote={quote} showLabel />
              </div>
            </li>
          );
        })}
      </ul>

      <div className="grid items-start gap-8 lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
        <section className="surface p-5 sm:p-6" aria-labelledby="signals-title">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 id="signals-title" className="section-heading">信号与待办</h2>
              <p className="mt-1 text-sm text-slate-400">评估可能生成待人工处理的交易提醒。</p>
            </div>
            <button type="button" onClick={onEvaluateLive} disabled={busyAction !== null}
              className="primary-button">
              {busyAction === "live-step" ? "评估中…" : "评估实盘信号"} <ArrowRight className="size-4" />
            </button>
          </div>
          <div className="mt-4 border-t border-white/10 pt-4">
            <AlertsPanel alerts={alerts} alertsLoaded={alertsLoaded} alertsFailed={alertsFailed}
              focusAlertId={focusAlertId} onAlertFocused={onAlertFocused}
              busyAction={busyAction} onConfirm={onConfirmAlert} onDecline={onDeclineAlert} onExecute={onExecuteAlert} />
          </div>
          <div className="mt-4 border-t border-white/10 pt-4" role="status">
            <h3 className="mb-1.5 text-sm font-medium text-slate-200">最近一次评估</h3>
            <LatestEvaluation evaluation={evaluation} />
          </div>
          <details className="mt-4 border-t border-white/10 pt-2.5">
            <summary className="quiet-button min-h-9 cursor-pointer select-none px-1 text-sm">
              <MoreHorizontal className="size-4" /> 快捷操作
            </summary>
            <div className="mt-1 flex flex-wrap gap-2">
              <button type="button" onClick={onStepPaper} disabled={busyAction !== null} className="secondary-button">
                <Play className="size-4" />{busyAction === "paper-step" ? "模拟中…" : "运行一次本地模拟盘"}
              </button>
              <button type="button" onClick={onRefresh} disabled={refreshing} className="secondary-button">
                <Newspaper className="size-4" />{refreshing ? "读取中…" : "刷新资讯"}
              </button>
            </div>
          </details>
        </section>

        <div className="min-w-0 space-y-7">
          <section aria-labelledby="holdings-title">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 id="holdings-title" className="section-heading">持仓与账本</h2>
              <button type="button" onClick={() => onNavigate("portfolio")} className="quiet-button min-h-9 px-1 text-sm">
                查看账本 <ArrowUpRight className="size-4" />
              </button>
            </div>
            <dl className="mt-3 grid grid-cols-2 gap-3 border-y border-white/10 py-4">
              <div>
                <dt className="text-xs text-slate-400">京东实盘持仓</dt>
                <dd className="mt-1 text-lg font-medium tabular-nums">
                  {jdHoldings ? `${jdHoldings.totalGramAll.toFixed(4)} 克` : "—"}
                  {jdHoldingsMessage && <span className="mt-1 block text-xs text-amber-200">{jdHoldingsMessage}</span>}
                  {holdingsConfirmedAt && <time className="mt-1 block text-xs text-slate-400" dateTime={holdingsConfirmedAt}>{formatBeijingTime(holdingsConfirmedAt)}</time>}
                </dd>
              </div>
              <div className="border-l border-white/10 pl-3">
                <dt className="text-xs text-slate-400">影子账本权益</dt>
                <dd className="mt-1 text-lg font-medium tabular-nums">
                  {equity === null ? "—" : formatCny(equity)}
                  {snapshot && <span className="mt-1 block text-xs text-slate-400">持仓 {snapshot.gold_total_g.toFixed(4)} 克</span>}
                </dd>
              </div>
            </dl>
            {jdHoldings && (
              <p className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-400">
                <span>京东成本均价 {formatCny(jdHoldings.avgCostPrice)}/克</span>
                <span>累计收益 {formatCny(jdHoldings.holdingList.reduce((sum, item) => sum + (item.totalIncome ?? 0), 0))}</span>
              </p>
            )}
            <div className="mt-2 flex flex-wrap items-center justify-between gap-x-2 gap-y-1 text-xs text-slate-300">
              <p>
                {liveFailed && liveStatus && "上次已知 · "}
                <span>{reconciliation ? reconciliation.matched ? "账实一致" : "对账存在差异" : liveStatus ? "待对账" : "对账状态未知"}</span>
                {reconciliation && <> · <time dateTime={reconciliation.as_of}>{formatBeijingTime(reconciliation.as_of)}</time></>}
              </p>
              {liveStatus?.jd_logged_in && !liveFailed ? (
                <button type="button" onClick={onReconcileJd} disabled={busyAction !== null} className="quiet-button min-h-8 px-1">
                  <Scale className="size-3.5" />{busyAction === "reconcile-jd" ? "对账中…" : "京东持仓对账"}
                </button>
              ) : liveStatus && !liveFailed && <span>京东未授权</span>}
            </div>
          </section>
          {jdSimAutoStatus && (
            <section className="surface p-4 sm:p-5" aria-labelledby="jd-sim-auto-title">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 id="jd-sim-auto-title" className="section-heading">京东模拟盘自动守护</h2>
                <span
                  className={`rounded-full px-2 py-0.5 text-xs font-medium ${
                    jdSimAutoStatus.last_status === "halted" || jdSimAutoStatus.last_status === "error" || jdSimAutoStatus.last_status === "jd_error"
                      ? "bg-rose-500/15 text-rose-200"
                      : jdSimAutoStatus.last_status === "auth_required"
                        ? "bg-amber-500/15 text-amber-200"
                        : jdSimAutoStatus.running
                          ? "bg-emerald-500/15 text-emerald-200"
                          : "bg-slate-500/20 text-slate-300"
                  }`}
                >
                  {jdSimAutoStatus.last_status === "halted"
                    ? "急停拦截中"
                    : jdSimAutoStatus.last_status === "auth_required"
                      ? "等待京东授权"
                      : jdSimAutoStatus.last_status === "traded"
                        ? "已自动下单"
                        : jdSimAutoStatus.running
                          ? "守护运行中"
                          : jdSimAutoStatus.enabled
                            ? "已启用待运行"
                            : "未启用"}
                </span>
              </div>
              <dl className="mt-3 grid grid-cols-3 gap-2 border-y border-white/10 py-3 text-xs">
                <div>
                  <dt className="text-slate-400">通道 / 克重</dt>
                  <dd className="mt-1 font-medium text-slate-100 tabular-nums">
                    {jdSimAutoStatus.bank} · {jdSimAutoStatus.trade_grams}g
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-400">轮询 / 成交</dt>
                  <dd className="mt-1 font-medium text-slate-100 tabular-nums">
                    {jdSimAutoStatus.run_count} 次 / {jdSimAutoStatus.trade_count} 笔
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-400">周期</dt>
                  <dd className="mt-1 font-medium text-slate-100 tabular-nums">{jdSimAutoStatus.interval_seconds}s</dd>
                </div>
              </dl>
              {jdSimAutoStatus.last_quant_summary && (
                <div className="mt-3 space-y-2 rounded-lg border border-white/10 bg-white/[0.03] p-2.5 text-xs">
                  <p className="font-medium text-slate-100">{jdSimAutoStatus.last_quant_summary.conclusion}</p>
                  <dl className="grid grid-cols-3 gap-x-2 gap-y-1.5 text-[11px]">
                    <div>
                      <dt className="text-slate-400">主周期 / 动作</dt>
                      <dd className="mt-0.5 text-slate-100 tabular-nums">
                        {jdSimAutoStatus.last_quant_summary.horizon ?? "—"} ·{" "}
                        {jdSimAutoStatus.last_quant_summary.approved_action
                          ? (ACTION_LABELS[jdSimAutoStatus.last_quant_summary.approved_action] ?? jdSimAutoStatus.last_quant_summary.approved_action)
                          : "—"}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-400">期望净收益</dt>
                      <dd className="mt-0.5 text-slate-100 tabular-nums">
                        {jdSimAutoStatus.last_quant_summary.expected_net_return != null
                          ? `${(jdSimAutoStatus.last_quant_summary.expected_net_return * 100).toFixed(2)}%`
                          : "—"}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-400">置信下界 LCB</dt>
                      <dd className="mt-0.5 text-slate-100 tabular-nums">
                        {jdSimAutoStatus.last_quant_summary.net_return_lcb != null
                          ? `${(jdSimAutoStatus.last_quant_summary.net_return_lcb * 100).toFixed(2)}%`
                          : "—"}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-400">预估胜率</dt>
                      <dd className="mt-0.5 text-slate-100 tabular-nums">
                        {jdSimAutoStatus.last_quant_summary.win_probability != null
                          ? `${(jdSimAutoStatus.last_quant_summary.win_probability * 100).toFixed(1)}%`
                          : "—"}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-400">往返成本</dt>
                      <dd className="mt-0.5 text-slate-100 tabular-nums">
                        {jdSimAutoStatus.last_quant_summary.expected_cost != null
                          ? `${(jdSimAutoStatus.last_quant_summary.expected_cost * 100).toFixed(2)}%`
                          : "—"}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-400">不确定性</dt>
                      <dd className="mt-0.5 text-slate-100 tabular-nums">
                        {jdSimAutoStatus.last_quant_summary.uncertainty != null
                          ? `${(jdSimAutoStatus.last_quant_summary.uncertainty * 100).toFixed(2)}%`
                          : "—"}
                      </dd>
                    </div>
                  </dl>
                  {(jdSimAutoStatus.last_quant_summary.reason_codes.length > 0 ||
                    jdSimAutoStatus.last_quant_summary.risk_flags.length > 0) && (
                    <p className="break-words text-[11px] text-slate-400">
                      {jdSimAutoStatus.last_quant_summary.reason_codes.length > 0 &&
                        `依据：${jdSimAutoStatus.last_quant_summary.reason_codes.join("、")}`}
                      {jdSimAutoStatus.last_quant_summary.reason_codes.length > 0 &&
                        jdSimAutoStatus.last_quant_summary.risk_flags.length > 0 &&
                        " ｜ "}
                      {jdSimAutoStatus.last_quant_summary.risk_flags.length > 0 &&
                        `风控标签：${jdSimAutoStatus.last_quant_summary.risk_flags.join("、")}`}
                    </p>
                  )}
                </div>
              )}
              {jdSimAutoStatus.last_message && (
                <p className="mt-2.5 text-xs leading-relaxed text-slate-300">{jdSimAutoStatus.last_message}</p>
              )}
              {jdSimAutoStatus.last_run_at && (
                <p className="mt-1 text-[11px] text-slate-400">
                  最近评估 · <time dateTime={jdSimAutoStatus.last_run_at}>{formatBeijingTime(jdSimAutoStatus.last_run_at)}</time>
                </p>
              )}
            </section>
          )}
          <JDSimTimeSharingTrend />
          <section aria-labelledby="news-title">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 id="news-title" className="section-heading">最新资讯</h2>
              <button type="button" onClick={() => onNavigate("news")} className="quiet-button min-h-9 px-1 text-sm">
                查看资讯 <ArrowUpRight className="size-4" />
              </button>
            </div>
            {recentNews?.length ? (
              <ul className="mt-2 divide-y divide-white/10 border-t border-white/10">
                {recentNews.map((event) => (
                  <li key={event.event_id} className="py-3">
                    <p className="text-sm font-medium text-slate-100">{event.title}</p>
                    <p className="mt-1 line-clamp-2 text-xs leading-relaxed text-slate-400">{event.summary}</p>
                  </li>
                ))}
              </ul>
            ) : <p className="mt-2 text-sm text-slate-400">{newsOverview ? "暂无资讯。" : "资讯待获取。"}</p>}
          </section>
        </div>
      </div>
    </div>
  );
}
