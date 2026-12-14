import { useEffect, useState } from "react";
import type {
  JDAuthStatusResponse,
  JDHoldingsResponse,
  LiveQuoteStatus,
  LiveStatusResponse,
  ModelStatusResponse,
  NewsOverviewResponse,
  OrderEvent,
  ReconciliationReport,
  ReferenceProduct,
} from "../api/types";
import { PortalAccountDialog } from "./PortalAccountDialog";
import { PortalFusion } from "./PortalFusion";
import { PortalHero } from "./PortalHero";
import { PortalLedger } from "./PortalLedger";
import { PortalMarkets } from "./PortalMarkets";
import { PortalMethod } from "./PortalMethod";
import { PortalNews } from "./PortalNews";
import { PortalResearch } from "./PortalResearch";
import type { AccountActionResult, ArticleKey, LedgerActionResult } from "./portalData";
import "./portal.css";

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
  lastUpdated: string | null;
  onVerifyAuth: () => Promise<AccountActionResult>;
  onRenewAuth: () => Promise<AccountActionResult>;
  onStartLogin: () => Promise<AccountActionResult>;
  onCompleteLogin: () => Promise<AccountActionResult>;
  onLogout: () => Promise<AccountActionResult>;
  onReconcileJd?: () => Promise<LedgerActionResult>;
  onInitLedgerFromJd?: () => Promise<LedgerActionResult>;
  onSubmitPaperOrder?: (
    direction: "BUY" | "SELL",
    grams: number,
    limitPrice?: number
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
  lastUpdated,
  onVerifyAuth,
  onRenewAuth,
  onStartLogin,
  onCompleteLogin,
  onLogout,
  onReconcileJd,
  onInitLedgerFromJd,
  onSubmitPaperOrder,
}: PortalAppProps) {
  const [activeHash, setActiveHash] = useState<string>("#top");
  const [activeArticle, setActiveArticle] = useState<ArticleKey | null>(null);
  const [accountOpen, setAccountOpen] = useState(false);

  // 随页面滚动平滑同步顶部导航激活态（Scroll-Spy）
  useEffect(() => {
    const ids = ["top", "markets", "method", "news", "ledger", "research"];
    const targets = ids
      .map((id) => ({
        id,
        el: id === "top" ? document.querySelector(".portal-root .hero") : document.getElementById(id),
      }))
      .filter((item): item is { id: string; el: Element } => item.el !== null);

    if (typeof IntersectionObserver === "undefined" || targets.length === 0) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio);
        if (visible[0]) {
          const matched = targets.find((t) => t.el === visible[0].target);
          if (matched) setActiveHash(`#${matched.id}`);
        }
      },
      { rootMargin: "-20% 0px -55% 0px", threshold: [0.1, 0.35, 0.6] }
    );
    for (const item of targets) observer.observe(item.el);
    return () => observer.disconnect();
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
                onClick={() => setAccountOpen(true)}
              >
                <span className="account-avatar" aria-hidden="true">
                  京
                </span>
                <span className="account-chip-text">
                  <b>京东黄金账号</b>
                  <small style={{ color: authLoggedIn ? undefined : "#ffb0a2" }}>
                    {authLabel}
                  </small>
                </span>
              </button>
            </div>
          </div>
        </header>

        <main>
          <PortalHero quoteStatuses={quoteStatuses} lastUpdated={lastUpdated} />
          <PortalFusion lastUpdated={lastUpdated} />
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
          <PortalLedger
            liveStatus={liveStatus}
            liveFailed={liveFailed}
            jdHoldings={jdHoldings}
            jdHoldingsMessage={jdHoldingsMessage}
            holdingsConfirmedAt={holdingsConfirmedAt}
            orders={orders}
            ordersLoaded={ordersLoaded}
            ordersFailed={ordersFailed}
            reconReports={reconReports}
            referenceGoldPrice={referenceGoldPrice}
            lastUpdated={lastUpdated}
            onReconcileJd={onReconcileJd}
            onInitLedgerFromJd={onInitLedgerFromJd}
            onSubmitPaperOrder={onSubmitPaperOrder}
          />
          <PortalResearch
            activeArticle={activeArticle}
            onOpenArticle={setActiveArticle}
            onCloseArticle={() => setActiveArticle(null)}
          />
        </main>
      </div>

      <PortalAccountDialog
        open={accountOpen}
        onClose={() => setAccountOpen(false)}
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
