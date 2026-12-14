import { useCallback, useRef } from "react";
import { api } from "./api/client";
import { useWorkspaceData } from "./api/useWorkspaceData";
import { PortalApp } from "./portal/PortalApp";
import type { AccountActionResult, LedgerActionResult } from "./portal/portalData";

/** 黄金量化研究门户应用根组件。 */
export default function App() {
  const busyActionRef = useRef<string | null>(null);
  const { queries, lastUpdated, refresh } = useWorkspaceData(true, false, true);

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
  const modelStatus = queries.models?.data ?? null;
  const newsOverview = queries.news?.data ?? null;
  const newsLoaded = !!queries.news?.updatedAt;
  const newsFailed = !!queries.news?.failed;
  const products = queries.products?.data ?? [];
  const quoteStatuses = queries.quotes?.data ?? [];
  const quotesLoaded = !!queries.quotes?.updatedAt;
  const orders = queries.orders?.data ?? [];
  const ordersLoaded = !!queries.orders?.updatedAt;
  const ordersFailed = !!queries.orders?.failed;
  const reconReports = queries.reconciliation?.data ?? [];
  const quotesFailed = !!queries.quotes?.failed;

  const cmbcLatest = quoteStatuses.find((s) => s.product_code === "CMBC-JCJ")?.latest;
  const referenceGoldPrice =
    cmbcLatest &&
    cmbcLatest.quality_state !== "ANOMALY" &&
    Number.isFinite(cmbcLatest.price) &&
    cmbcLatest.price > 0
      ? cmbcLatest.price
      : null;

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
        await refresh();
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
    [refresh]
  );

  const runLedgerAction = useCallback(
    async (key: string, fn: () => Promise<string>): Promise<LedgerActionResult> => {
      if (busyActionRef.current !== null) {
        return { ok: false, message: "已有操作正在执行，请稍候" };
      }
      busyActionRef.current = key;
      try {
        const message = await fn();
        await refresh();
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
    [refresh]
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
      lastUpdated={lastUpdated}
      onVerifyAuth={() => runAuthAction("jd-verify", () => api.verifyJdAuth())}
      onRenewAuth={() => runAuthAction("jd-renew", () => api.renewJdAuth())}
      onStartLogin={() => runAuthAction("jd-login", () => api.startJdLogin())}
      onCompleteLogin={() => runAuthAction("jd-complete", () => api.completeJdLogin())}
      onLogout={() => runAuthAction("jd-logout", () => api.logoutJdAuth())}
      onReconcileJd={() =>
        runLedgerAction("reconcile-jd", async () => {
          const res = await api.reconcileJdHoldings();
          return res.report.summary;
        })
      }
      onInitLedgerFromJd={() =>
        runLedgerAction("init-ledger-jd", async () => {
          const snap = await api.initLedgerFromJd();
          return `影子账本已按京东持仓初始化：持仓 ${snap.gold_total_g.toFixed(4)}g，可用现金 ¥${snap.cash_available.toFixed(2)}`;
        })
      }
      onSubmitPaperOrder={(direction, grams, limitPrice) =>
        runLedgerAction("paper-order", async () => {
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
        })
      }
    />
  );
}
