import { lazy, Suspense, useCallback, useEffect, useState } from "react";
import type {
  AlertPayload,
  JDAuthStatusResponse,
  JDHoldingsResponse,
  JDSimAutoTradeStatus,
  LiveQuoteStatus,
  LiveStatusResponse,
  ModelStatusResponse,
  NewsOverviewResponse,
  OrderEvent,
  ReconciliationReport,
  ReferenceProduct,
} from "../api/types";
import type { WorkspaceTab } from "../api/useWorkspaceData";
import { PortalAccountDialog } from "./PortalAccountDialog";
import { PortalFusion } from "./PortalFusion";
import { PortalHero } from "./PortalHero";
import { PortalMarkets } from "./PortalMarkets";
import { PortalMethod } from "./PortalMethod";
import { PortalNews } from "./PortalNews";
import type {
  AccountActionResult,
  ArticleKey,
  LedgerActionResult,
  SimulationStepFeedback,
} from "./portalData";
import "./tokens.css";
import "./portal.css";

const PortalLedger = lazy(() => import("./PortalLedger"));
const PortalResearch = lazy(() => import("./PortalResearch"));

const HASH_TO_TAB: Record<string, WorkspaceTab> = {
  "#top": "overview",
  "#markets": "markets",
  "#method": "research",
  "#news": "news",
  "#ledger": "portfolio",
  "#research": "research",
};

interface PortalAppProps {
  products: ReferenceProduct[];
  quoteStatuses: LiveQuoteStatus[];
  quotesLoaded?: boolean;
  quotesFailed: boolean;
  referenceGoldPrice: number | null;
  modelStatus?: ModelStatusResponse | null;
  newsOverview: NewsOverviewResponse | null;
  newsLoaded?: boolean;
  newsFailed?: boolean;
  liveStatus: LiveStatusResponse | null;
  liveFailed?: boolean;
  jdHoldings: JDHoldingsResponse | null;
  jdHoldingsMessage?: string | null;
  holdingsConfirmedAt?: string | null;
  orders: OrderEvent[];
  ordersLoaded?: boolean;
  ordersFailed?: boolean;
  reconReports: ReconciliationReport[];
  jdAuth: JDAuthStatusResponse | null;
  jdAuthFailed?: boolean;
  jdSimAutoStatus?: JDSimAutoTradeStatus | null;
  jdSimAutoFailed?: boolean;
  alerts?: AlertPayload[];
  alertsFailed?: boolean;
  lastStepFeedback?: SimulationStepFeedback | null;
  lastUpdated: string | null;
  onActiveTabChange?: (tab: WorkspaceTab) => void;
  onVerifyAuth: () => Promise<AccountActionResult>;
  onRenewAuth: () => Promise<AccountActionResult>;
  onStartLogin: () => Promise<AccountActionResult>;
  onCompleteLogin: () => Promise<AccountActionResult>;
  onLogout: () => Promise<AccountActionResult>;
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

const NAV_ITEMS = [
  { href: "#top", label: "全球市场" },
  { href: "#markets", label: "市场行情" },
  { href: "#method", label: "研究方法" },
  { href: "#news", label: "宏观资讯" },
  { href: "#ledger", label: "影子账本" },
  { href: "#research", label: "研究洞察" },
] as const;

export function PortalApp({
  products,
  quoteStatuses,
  quotesLoaded = true,
  quotesFailed,
  referenceGoldPrice,
  modelStatus = null,
  newsOverview,
  newsLoaded = true,
  newsFailed = false,
  liveStatus,
  liveFailed = false,
  jdHoldings,
  jdHoldingsMessage = null,
  holdingsConfirmedAt = null,
  orders,
  ordersLoaded = true,
  ordersFailed = false,
  reconReports,
  jdAuth,
  jdAuthFailed = false,
  jdSimAutoStatus = null,
  jdSimAutoFailed = false,
  alerts = [],
  alertsFailed = false,
  lastStepFeedback = null,
  lastUpdated,
  onActiveTabChange,
  onVerifyAuth,
  onRenewAuth,
  onStartLogin,
  onCompleteLogin,
  onLogout,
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
}: PortalAppProps) {
  const [activeHash, setActiveHash] = useState<string>("#top");
  const [activeArticle, setActiveArticle] = useState<ArticleKey | null>(null);
  const [accountOpen, setAccountOpen] = useState(false);

  const handleCloseArticle = useCallback(() => setActiveArticle(null), []);
  const handleOpenAccount = useCallback(() => setAccountOpen(true), []);
  const handleCloseAccount = useCallback(() => setAccountOpen(false), []);

  useEffect(() => {
    const tab = HASH_TO_TAB[activeHash];
    if (tab && onActiveTabChange) {
      onActiveTabChange(tab);
    }
  }, [activeHash, onActiveTabChange]);

  // 随页面滚动平滑同步顶部导航激活态（Scroll-Spy）
  useEffect(() => {
    const ids = ["top", "markets", "method", "news", "ledger", "research"] as const;
    if (typeof IntersectionObserver === "undefined") return;

    const observed = new Map<string, Element>();
    const ratios = new Map<string, number>();

    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          for (const [id, el] of observed) {
            if (el === entry.target) {
              ratios.set(id, entry.isIntersecting ? entry.intersectionRatio : 0);
            }
          }
        }
        let bestId: string | null = null;
        let bestRatio = 0;
        for (const id of ids) {
          const ratio = ratios.get(id) ?? 0;
          if (ratio > bestRatio) {
            bestRatio = ratio;
            bestId = id;
          }
        }
        if (bestId) setActiveHash(`#${bestId}`);
      },
      { rootMargin: "-20% 0px -55% 0px", threshold: [0.05, 0.2, 0.45, 0.7] }
    );

    const syncTargets = () => {
      for (const id of ids) {
        const el =
          id === "top"
            ? document.querySelector(".portal-root .hero")
            : document.getElementById(id);
        const prev = observed.get(id);
        if (prev === el) continue;
        if (prev) {
          observer.unobserve(prev);
          observed.delete(id);
          ratios.delete(id);
        }
        if (el) {
          observed.set(id, el);
          observer.observe(el);
        }
      }
    };

    syncTargets();

    const mainEl = document.querySelector(".portal-root main");
    const mutationObserver =
      typeof MutationObserver !== "undefined" && mainEl
        ? new MutationObserver(syncTargets)
        : null;
    if (mutationObserver && mainEl) {
      mutationObserver.observe(mainEl, { childList: true });
    }

    return () => {
      mutationObserver?.disconnect();
      observer.disconnect();
    };
  }, []);

  const authLoggedIn = jdAuth ? jdAuth.logged_in : false;
  const authLabel = jdAuthFailed
    ? "服务未连接"
    : jdAuth === null
      ? "读取中"
      : jdAuth.logged_in
        ? "已授权"
        : jdAuth.pending_login
          ? "待扫码"
          : "未授权";

  return (
    <div className="portal-root">
      <div className="site" id="top">
        <header className="header">
          <div className="inner header-row">
            <a className="brand" href="#top" aria-label="黄金量化研究首页">
              <span className="brand-mark" aria-hidden="true" />
              <span>
                <span className="brand-name">黄金量化研究</span>
                <span className="brand-en">GOLD RESEARCH</span>
              </span>
            </a>

            <nav className="navigation" aria-label="网站导航">
              {NAV_ITEMS.map((item) => (
                <a
                  key={item.href}
                  href={item.href}
                  aria-current={activeHash === item.href ? "location" : undefined}
                  onClick={() => setActiveHash(item.href)}
                >
                  {item.label}
                </a>
              ))}
            </nav>

            <div className="header-actions">
              <a className="header-link" href="#about">
                关于本站 <span aria-hidden="true">↗</span>
              </a>
              <button
                type="button"
                className="account-chip"
                id="account-open"
                aria-haspopup="dialog"
                aria-controls="account-dialog"
                onClick={handleOpenAccount}
              >
                <span className="account-avatar" data-auth={authLoggedIn ? "on" : "off"} aria-hidden="true">
                  京
                </span>
                <span className="account-chip-text">
                  <b>京东黄金账号</b>
                  <small className={authLoggedIn ? undefined : "is-unauth"}>
                    {authLabel}
                  </small>
                </span>
              </button>
            </div>
          </div>
        </header>

        <main>
          <PortalHero quoteStatuses={quoteStatuses} lastUpdated={lastUpdated} />
          <PortalFusion />
          <PortalMarkets
            products={products}
            quoteStatuses={quoteStatuses}
            quotesLoaded={quotesLoaded}
            quotesFailed={quotesFailed}
          />
          <PortalMethod
            onOpenArticle={setActiveArticle}
            products={products}
            quoteStatuses={quoteStatuses}
            modelStatus={modelStatus}
            liveStatus={liveStatus}
            orders={orders}
          />
          <PortalNews
            newsOverview={newsOverview}
            newsLoaded={newsLoaded}
            newsFailed={newsFailed}
          />
          <Suspense fallback={<section id="ledger" className="section" aria-busy="true" />}>
            <PortalLedger
              liveStatus={liveStatus}
              liveFailed={liveFailed}
              jdHoldings={jdHoldings}
              jdHoldingsMessage={jdHoldingsMessage}
              holdingsConfirmedAt={holdingsConfirmedAt}
              jdSimAutoStatus={jdSimAutoStatus}
              jdSimAutoFailed={jdSimAutoFailed}
              alerts={alerts}
              alertsFailed={alertsFailed}
              lastStepFeedback={lastStepFeedback}
              orders={orders}
              ordersLoaded={ordersLoaded}
              ordersFailed={ordersFailed}
              reconReports={reconReports}
              referenceGoldPrice={referenceGoldPrice}
              onReconcileJd={onReconcileJd}
              onInitLedgerFromJd={onInitLedgerFromJd}
              onRunLiveStep={onRunLiveStep}
              onStepPaper={onStepPaper}
              onToggleKillSwitch={onToggleKillSwitch}
              onConfirmAlert={onConfirmAlert}
              onDeclineAlert={onDeclineAlert}
              onExecuteAlert={onExecuteAlert}
              onSubmitPaperOrder={onSubmitPaperOrder}
              onSubmitJdPaperOrder={onSubmitJdPaperOrder}
            />
          </Suspense>
          <Suspense fallback={<section id="research" className="section" aria-busy="true" />}>
            <PortalResearch
              activeArticle={activeArticle}
              onOpenArticle={setActiveArticle}
              onCloseArticle={handleCloseArticle}
            />
          </Suspense>
        </main>
      </div>

      <PortalAccountDialog
        open={accountOpen}
        onClose={handleCloseAccount}
        jdAuth={jdAuth}
        jdAuthFailed={jdAuthFailed}
        onVerifyAuth={onVerifyAuth}
        onRenewAuth={onRenewAuth}
        onStartLogin={onStartLogin}
        onCompleteLogin={onCompleteLogin}
        onLogout={onLogout}
      />
    </div>
  );
}
