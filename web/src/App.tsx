import { useCallback, useMemo, useRef, useState } from "react";
import { api } from "./api/client";
import type {
  AlertPayload,
  LiveQuoteStatus,
  OrderEvent,
  ReconciliationReport,
  ReferenceProduct,
} from "./api/types";
import {
  useWorkspaceData,
  type QueryKey,
  type WorkspaceTab,
} from "./api/useWorkspaceData";
import { PortalApp } from "./portal/PortalApp";
import type {
  AccountActionResult,
  LedgerActionResult,
  SimulationStepFeedback,
} from "./portal/portalData";

const EMPTY_ALERTS: AlertPayload[] = [];
const EMPTY_PRODUCTS: ReferenceProduct[] = [];
const EMPTY_QUOTES: LiveQuoteStatus[] = [];
const EMPTY_ORDERS: OrderEvent[] = [];
const EMPTY_RECON_REPORTS: ReconciliationReport[] = [];

const AUTH_INVALIDATE_KEYS: readonly QueryKey[] = ["jdAuth", "holdings", "jdSimAuto"];
const RECONCILE_INVALIDATE_KEYS: readonly QueryKey[] = ["reconciliation", "holdings", "live"];
const INIT_LEDGER_INVALIDATE_KEYS: readonly QueryKey[] = ["live", "holdings", "orders"];
const LIVE_STEP_INVALIDATE_KEYS: readonly QueryKey[] = ["live", "alerts", "orders"];
const PAPER_STEP_INVALIDATE_KEYS: readonly QueryKey[] = ["live", "orders"];
const KILL_SWITCH_INVALIDATE_KEYS: readonly QueryKey[] = ["live"];
const ALERT_DECISION_INVALIDATE_KEYS: readonly QueryKey[] = ["alerts"];
const ALERT_EXECUTE_INVALIDATE_KEYS: readonly QueryKey[] = ["alerts", "orders", "live"];
const PAPER_ORDER_INVALIDATE_KEYS: readonly QueryKey[] = ["orders", "live"];
const JD_PAPER_ORDER_INVALIDATE_KEYS: readonly QueryKey[] = ["jdSimAuto", "holdings", "orders"];

/** 黄金量化研究门户应用根组件。 */
export default function App() {
  const busyActionRef = useRef<string | null>(null);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("overview");
  const [lastStepFeedback, setLastStepFeedback] = useState<SimulationStepFeedback | null>(null);
  const { queries, lastUpdated, invalidate, rememberAlert } = useWorkspaceData(
    true,
    false,
    true,
    activeTab
  );

  const holdingsSnapshot = queries.holdings?.data;
  const jdHoldings = holdingsSnapshot?.data ?? null;
  const jdHoldingsMessage = queries.holdings?.failed
    ? "本地持仓读取失败"
    : holdingsSnapshot?.status === "auth_required"
      ? "京东授权待恢复"
      : holdingsSnapshot?.status === "stale"
        ? "当前显示上次成功采集的持仓"
        : holdingsSnapshot?.status === "pending"
          ? "等待后台首次采集"
          : null;
  const holdingsConfirmedAt = holdingsSnapshot?.last_success_at ?? null;
  const liveStatus = queries.live?.data ?? null;
  const liveFailed = !!queries.live?.failed;
  const jdAuth = queries.jdAuth?.data ?? null;
  const jdAuthFailed = !!queries.jdAuth?.failed;
  const jdSimAutoStatus = queries.jdSimAuto?.data ?? null;
  const jdSimAutoFailed = !!queries.jdSimAuto?.failed;
  const alerts = queries.alerts?.data ?? EMPTY_ALERTS;
  const alertsFailed = !!queries.alerts?.failed;
  const modelStatus = queries.models?.data ?? null;
  const newsOverview = queries.news?.data ?? null;
  const newsLoaded = !!queries.news?.updatedAt;
  const newsFailed = !!queries.news?.failed;
  const products = queries.products?.data ?? EMPTY_PRODUCTS;
  const quoteStatuses = queries.quotes?.data ?? EMPTY_QUOTES;
  const quotesLoaded = !!queries.quotes?.updatedAt;
  const orders = queries.orders?.data ?? EMPTY_ORDERS;
  const ordersLoaded = !!queries.orders?.updatedAt;
  const ordersFailed = !!queries.orders?.failed;
  const reconReports = queries.reconciliation?.data ?? EMPTY_RECON_REPORTS;
  const quotesFailed = !!queries.quotes?.failed;

  const referenceGoldPrice = useMemo(() => {
    const cmbcLatest = quoteStatuses.find((s) => s.product_code === "CMBC-JCJ")?.latest;
    return cmbcLatest &&
      cmbcLatest.quality_state !== "ANOMALY" &&
      Number.isFinite(cmbcLatest.price) &&
      cmbcLatest.price > 0
      ? cmbcLatest.price
      : null;
  }, [quoteStatuses]);

  const runAuthAction = useCallback(
    async (
      key: string,
      fn: () => Promise<{ message: string; authorize_url?: string | null }>
    ): Promise<AccountActionResult> => {
      if (busyActionRef.current !== null) {
        return { ok: false, message: "已有操作正在执行，请稍候" };
      }
      busyActionRef.current = key;
      try {
        const res = await fn();
        await invalidate(AUTH_INVALIDATE_KEYS);
        return {
          ok: true,
          message: res.message || "操作已完成",
          authorizeUrl: res.authorize_url ?? null,
        };
      } catch (err) {
        return {
          ok: false,
          message: err instanceof Error ? err.message : "请求后端授权接口失败，请确认后端服务已启动",
        };
      } finally {
        busyActionRef.current = null;
      }
    },
    [invalidate]
  );

  const runLedgerAction = useCallback(
    async (
      key: string,
      invalidateKeys: readonly QueryKey[],
      fn: () => Promise<string>
    ): Promise<LedgerActionResult> => {
      if (busyActionRef.current !== null) {
        return { ok: false, message: "已有操作正在执行，请稍候" };
      }
      busyActionRef.current = key;
      try {
        const message = await fn();
        await invalidate(invalidateKeys);
        return { ok: true, message };
      } catch (err) {
        return {
          ok: false,
          message: err instanceof Error ? err.message : "请求后端账本接口失败，请确认后端服务已启动",
        };
      } finally {
        busyActionRef.current = null;
      }
    },
    [invalidate]
  );

  const handleVerifyAuth = useCallback(
    () => runAuthAction("jd-verify", () => api.verifyJdAuth()),
    [runAuthAction]
  );
  const handleRenewAuth = useCallback(
    () => runAuthAction("jd-renew", () => api.renewJdAuth()),
    [runAuthAction]
  );
  const handleStartLogin = useCallback(
    () => runAuthAction("jd-login", () => api.startJdLogin()),
    [runAuthAction]
  );
  const handleCompleteLogin = useCallback(
    () => runAuthAction("jd-complete", () => api.completeJdLogin()),
    [runAuthAction]
  );
  const handleLogout = useCallback(
    () => runAuthAction("jd-logout", () => api.logoutJdAuth()),
    [runAuthAction]
  );

  const handleReconcileJd = useCallback(
    () =>
      runLedgerAction("reconcile", RECONCILE_INVALIDATE_KEYS, async () => {
        const res = await api.reconcileJdHoldings();
        return res.report.summary;
      }),
    [runLedgerAction]
  );

  const handleInitLedgerFromJd = useCallback(
    () =>
      runLedgerAction("ledger-init", INIT_LEDGER_INVALIDATE_KEYS, async () => {
        const snap = await api.initLedgerFromJd();
        return `影子账本已按京东持仓初始化：持仓 ${snap.gold_total_g.toFixed(4)}g，可用现金 ¥${snap.cash_available.toFixed(2)}`;
      }),
    [runLedgerAction]
  );

  const handleRunLiveStep = useCallback(
    () =>
      runLedgerAction("live-step", LIVE_STEP_INVALIDATE_KEYS, async () => {
        const result = await api.runLiveStep();
        if (result.alert) rememberAlert(result.alert);
        setLastStepFeedback({ kind: "live", at: new Date().toISOString(), result });
        return result.message || "实盘信号评估已完成";
      }),
    [rememberAlert, runLedgerAction]
  );

  const handleStepPaper = useCallback(
    () =>
      runLedgerAction("paper-step", PAPER_STEP_INVALIDATE_KEYS, async () => {
        const result = await api.stepPaper();
        setLastStepFeedback({ kind: "paper", at: new Date().toISOString(), result });
        return result.message || "本地模拟盘单步推演已完成";
      }),
    [runLedgerAction]
  );

  const handleToggleKillSwitch = useCallback(
    (resume: boolean) =>
      runLedgerAction("kill-switch", KILL_SWITCH_INVALIDATE_KEYS, async () => {
        const res = await (resume ? api.resumeLive() : api.haltLive());
        return res.message;
      }),
    [runLedgerAction]
  );

  const handleConfirmAlert = useCallback(
    (alertId: string) =>
      runLedgerAction(`alert-${alertId}`, ALERT_DECISION_INVALIDATE_KEYS, async () => {
        await api.confirmAlert(alertId);
        return `已确认交易提醒 ${alertId}`;
      }),
    [runLedgerAction]
  );

  const handleDeclineAlert = useCallback(
    (alertId: string) =>
      runLedgerAction(`alert-${alertId}`, ALERT_DECISION_INVALIDATE_KEYS, async () => {
        await api.declineAlert(alertId);
        return `已忽略交易提醒 ${alertId}`;
      }),
    [runLedgerAction]
  );

  const handleExecuteAlert = useCallback(
    (
      alertId: string,
      payload: { filled_grams: number; filled_price: number; fee?: number; bank_order_id?: string }
    ) =>
      runLedgerAction(`alert-${alertId}`, ALERT_EXECUTE_INVALIDATE_KEYS, async () => {
        await api.executeAlert(alertId, payload);
        return `已登记成交：${payload.filled_grams}g @ ¥${payload.filled_price.toFixed(2)}/g`;
      }),
    [runLedgerAction]
  );

  const handleSubmitPaperOrder = useCallback(
    (direction: "BUY" | "SELL", grams: number, limitPrice?: number) =>
      runLedgerAction("paper-order", PAPER_ORDER_INVALIDATE_KEYS, async () => {
        const res = await api.submitLocalPaperOrder({
          direction,
          grams,
          ...(limitPrice !== undefined ? { limit_price: limitPrice } : {}),
        });
        const side = direction === "BUY" ? "买入" : "卖出";
        if (!res.fill.is_filled) {
          const reason =
            res.fill.rejection_reason === "LIMIT_PRICE_NOT_MET"
              ? "成交价未满足限价条件"
              : (res.fill.rejection_reason ?? "未成交");
          return `本地模拟盘${side}未成交：${reason}`;
        }
        if (res.order.state === "PARTIALLY_FILLED") {
          return `本地模拟盘部分成交：${side} ${res.fill.filled_grams}g / 委 ${grams}g @ ¥${res.fill.filled_price?.toFixed(2) ?? "—"}`;
        }
        return `本地模拟盘已成交：${side} ${res.fill.filled_grams}g @ ¥${res.fill.filled_price?.toFixed(2) ?? "—"}`;
      }),
    [runLedgerAction]
  );

  const handleSubmitJdPaperOrder = useCallback(
    (direction: "BUY" | "SELL", bank: string, grams: number) =>
      runLedgerAction("jd-paper-order", JD_PAPER_ORDER_INVALIDATE_KEYS, async () => {
        await api.submitJdPaperOrder({
          direction,
          bank,
          grams,
          confirm: true,
        });
        const side = direction === "BUY" ? "买入" : "卖出";
        return `京东远程模拟盘已提交：${bank} ${side} ${grams}g`;
      }),
    [runLedgerAction]
  );

  return (
    <PortalApp
      products={products}
      quoteStatuses={quoteStatuses}
      quotesLoaded={quotesLoaded}
      quotesFailed={quotesFailed}
      referenceGoldPrice={referenceGoldPrice}
      modelStatus={modelStatus}
      newsOverview={newsOverview}
      newsLoaded={newsLoaded}
      newsFailed={newsFailed}
      liveStatus={liveStatus}
      liveFailed={liveFailed}
      jdHoldings={jdHoldings}
      jdHoldingsMessage={jdHoldingsMessage}
      holdingsConfirmedAt={holdingsConfirmedAt}
      orders={orders}
      ordersLoaded={ordersLoaded}
      ordersFailed={ordersFailed}
      reconReports={reconReports}
      jdAuth={jdAuth}
      jdAuthFailed={jdAuthFailed}
      jdSimAutoStatus={jdSimAutoStatus}
      jdSimAutoFailed={jdSimAutoFailed}
      alerts={alerts}
      alertsFailed={alertsFailed}
      lastStepFeedback={lastStepFeedback}
      lastUpdated={lastUpdated}
      onActiveTabChange={setActiveTab}
      onVerifyAuth={handleVerifyAuth}
      onRenewAuth={handleRenewAuth}
      onStartLogin={handleStartLogin}
      onCompleteLogin={handleCompleteLogin}
      onLogout={handleLogout}
      onReconcileJd={handleReconcileJd}
      onInitLedgerFromJd={handleInitLedgerFromJd}
      onRunLiveStep={handleRunLiveStep}
      onStepPaper={handleStepPaper}
      onToggleKillSwitch={handleToggleKillSwitch}
      onConfirmAlert={handleConfirmAlert}
      onDeclineAlert={handleDeclineAlert}
      onExecuteAlert={handleExecuteAlert}
      onSubmitPaperOrder={handleSubmitPaperOrder}
      onSubmitJdPaperOrder={handleSubmitJdPaperOrder}
    />
  );
}
