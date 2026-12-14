import { memo, useMemo, useState } from "react";
import type { LiveQuoteStatus, ReferenceProduct } from "../api/types";
import { comparableQuote, londonSpread, quoteBasis } from "../quotes";
import type { MarketCategoryKey, PortalMarketRow } from "./portalData";
import { formatBjtTime } from "./portalTime";

interface PortalMarketsProps {
  products: ReferenceProduct[];
  quoteStatuses: LiveQuoteStatus[];
  quotesLoaded?: boolean;
  quotesFailed: boolean;
}

export const PortalMarkets = memo(function PortalMarkets({
  products,
  quoteStatuses,
  quotesLoaded = true,
  quotesFailed,
}: PortalMarketsProps) {
  const [category, setCategory] = useState<MarketCategoryKey>("all");
  const [keyword, setKeyword] = useState("");

  const statusMap = useMemo(
    () => new Map(quoteStatuses.map((s) => [s.product_code, s])),
    [quoteStatuses]
  );
  const londonStatus = statusMap.get("WG-XAUUSD");
  const londonCny =
    londonStatus?.cny_per_g != null && Number.isFinite(londonStatus.cny_per_g)
      ? londonStatus.cny_per_g
      : null;

  // 严格从后端实时行情映射，无数据时展示空态或加载态
  const rows: PortalMarketRow[] = useMemo(() => {
    if (products.length === 0) return [];
    const bankProducts = products.filter((p) => p.category === "bank");
    const eligiblePrices = bankProducts
      .map((p) => statusMap.get(p.code)?.latest)
      .filter(comparableQuote)
      .filter((q) => q.unit === "CNY/g")
      .map((q) => q.price);
    const minBankPrice = !quotesFailed && eligiblePrices.length >= 2 ? Math.min(...eligiblePrices) : null;

    return products.map((product) => {
      const st = statusMap.get(product.code);
      const quote = st?.latest;
      const cat = (
        product.category === "bank" ||
        product.category === "international" ||
        product.category === "sge" ||
        product.category === "index"
          ? product.category
          : "index"
      ) as Exclude<MarketCategoryKey, "all">;

      const currencyPrefix = quote?.unit === "USD/oz" ? "$" : quote?.unit === "CNY/g" ? "¥" : "";
      const priceStr = quote
        ? `${currencyPrefix}${quote.price.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
        : "—";

      let spreadStr = "—";
      let spreadTone: "pos" | "neg" | "" = "";
      if (product.code === "WG-XAUUSD") {
        spreadStr = londonCny !== null ? `基准 ¥${londonCny.toFixed(2)}` : "—";
      } else if (cat === "bank" || cat === "sge" || product.code === "WG-JDAU") {
        const sp = londonSpread(st, londonStatus, quotesFailed);
        if (sp.value !== null) {
          spreadStr = `${sp.value >= 0 ? "+" : ""}${sp.value.toFixed(2)}`;
          spreadTone = sp.value >= 0 ? "pos" : "neg";
        }
      }

      const qState = quote?.quality_state;
      const quality = !quote
        ? "暂无报价"
        : qState === "NORMAL"
          ? "正常"
          : qState === "STALE"
            ? "报价过期"
            : qState === "ANOMALY"
              ? "异常"
              : "仅供展示";
      const qTone: "ok" | "stale" | "ref" =
        qState === "NORMAL" ? "ok" : qState === "STALE" || qState === "ANOMALY" ? "stale" : "ref";

      return {
        cat,
        name: product.name,
        code: product.code,
        price: priceStr,
        unit: quote?.unit ?? product.unit,
        basis: quoteBasis(product.price_side),
        spread: spreadStr,
        spreadTone,
        time: quote ? formatBjtTime(quote.quote_at, { fallback: "缺源时间", withSuffix: true }) : "—",
        quality,
        qTone,
        lowest:
          minBankPrice !== null &&
          cat === "bank" &&
          quote != null &&
          comparableQuote(quote) &&
          quote.price === minBankPrice,
      };
    });
  }, [products, quotesFailed, statusMap, londonStatus, londonCny]);

  const filtered = useMemo(() => {
    const q = keyword.trim().toLowerCase();
    return rows.filter(
      (r) =>
        (category === "all" || r.cat === category) &&
        (!q || r.name.toLowerCase().includes(q) || r.code.toLowerCase().includes(q))
    );
  }, [rows, category, keyword]);

  const londonPrice = londonStatus?.latest?.price ?? null;
  const sgeStatus = statusMap.get("SGE-Au99.99");
  const jdAuStatus = statusMap.get("WG-JDAU");
  const fxRate =
    londonStatus?.fx_rate_usd_cny != null && Number.isFinite(londonStatus.fx_rate_usd_cny)
      ? londonStatus.fx_rate_usd_cny
      : null;
  const jdSpread = londonSpread(jdAuStatus, londonStatus, quotesFailed);

  return (
    <section className="markets-section" id="markets" aria-labelledby="markets-title">
      <div className="inner markets-wrap">
        <div className="portal-sec-header">
          <div className="portal-sec-heading">
            <h2 id="markets-title">市场行情</h2>
            <p>集中比价银行积存金与国际贵金属、上金所现货及京东金价指数，并列呈现伦敦金折合价差、源时间与数据质量。</p>
          </div>
          <div className="filter-pills" role="group" aria-label="按品种分类筛选行情">
            {(
              [
                ["all", "全部"],
                ["bank", "银行积存金"],
                ["international", "国际贵金属"],
                ["sge", "上金所"],
                ["index", "指数"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                aria-pressed={category === key}
                onClick={() => setCategory(key)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="markets-highlights" aria-label="核心基准行情卡片">
          <article className="market-mini-card">
            <div className="market-mini-top">
              <span>伦敦金现货</span>
              <span className="market-mini-code">WG-XAUUSD</span>
            </div>
            <div className="market-mini-price">
              {londonPrice !== null
                ? londonPrice.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })
                : "—"}
              <small>USD/oz</small>
            </div>
            <div className="market-mini-meta">
              <span className={londonCny !== null ? "up" : ""}>
                {londonCny !== null ? `折合 ¥${londonCny.toFixed(2)}/g` : "折合克价待计算"}
              </span>
              <span>{formatBjtTime(londonStatus?.latest?.quote_at, { fallback: "—" })}</span>
            </div>
          </article>

          <article className="market-mini-card">
            <div className="market-mini-top">
              <span>上金所 Au99.99</span>
              <span className="market-mini-code">SGE-Au99.99</span>
            </div>
            <div className="market-mini-price">
              {sgeStatus?.latest?.price != null ? sgeStatus.latest.price.toFixed(2) : "—"}
              <small>CNY/g</small>
            </div>
            <div className="market-mini-meta">
              <span className={sgeStatus?.latest?.quality_state === "NORMAL" ? "up" : "warn"}>
                {!sgeStatus?.latest
                  ? "等待行情"
                  : sgeStatus.latest.quality_state === "NORMAL"
                    ? "交易所现货正常"
                    : sgeStatus.latest.quality_state === "STALE"
                      ? "报价已过期"
                      : "仅供展示"}
              </span>
              <span>{formatBjtTime(sgeStatus?.latest?.quote_at, { fallback: "—" })}</span>
            </div>
          </article>

          <article className="market-mini-card">
            <div className="market-mini-top">
              <span>京东金价指数</span>
              <span className="market-mini-code">WG-JDAU</span>
            </div>
            <div className="market-mini-price">
              {jdAuStatus?.latest?.price != null ? jdAuStatus.latest.price.toFixed(2) : "—"}
              <small>CNY/g</small>
            </div>
            <div className="market-mini-meta">
              <span className={jdSpread.value !== null ? (jdSpread.value >= 0 ? "up" : "warn") : ""}>
                {jdSpread.value !== null
                  ? `较伦敦金 ${jdSpread.value >= 0 ? "+" : ""}${jdSpread.value.toFixed(2)}`
                  : "参考价差待计算"}
              </span>
              <span>{formatBjtTime(jdAuStatus?.latest?.quote_at, { fallback: "—" })}</span>
            </div>
          </article>

          <article className="market-mini-card">
            <div className="market-mini-top">
              <span>在岸人民币汇率</span>
              <span className="market-mini-code">USD/CNY</span>
            </div>
            <div className="market-mini-price">
              {fxRate !== null ? fxRate.toFixed(4) : "—"}
              <small>CNY/USD</small>
            </div>
            <div className="market-mini-meta">
              <span>克价折算基准</span>
              <span>{formatBjtTime(londonStatus?.last_success_at, { fallback: "—" })}</span>
            </div>
          </article>
        </div>

        <div className="markets-card">
          <div className="markets-toolbar">
            <div className="markets-toolbar-title">
              <strong>银行积存金比价与全品种行情</strong>
              <span>
                元/克 · 北京时间 · 伦敦金折合基准{" "}
                {londonCny !== null ? `¥${londonCny.toFixed(2)}/g` : "—"}
              </span>
            </div>
            <div className="markets-search-wrap">
              <input
                type="search"
                className="markets-search"
                value={keyword}
                onChange={(e) => setKeyword(e.target.value)}
                placeholder="搜索银行、品种或代码…"
                aria-label="搜索行情品种"
              />
              <span className="markets-count">显示 {filtered.length} 项</span>
            </div>
          </div>
          <div className="markets-table-scroll" tabIndex={0} role="region" aria-label="市场行情与银行积存金比价表">
            <table className="markets-table">
              <thead>
                <tr>
                  <th scope="col">品种 / 商业银行</th>
                  <th scope="col" className="num">
                    参考报价
                  </th>
                  <th scope="col">价格口径</th>
                  <th scope="col" className="num">
                    较伦敦金折合价差
                  </th>
                  <th scope="col">源报价时间</th>
                  <th scope="col" className="num">
                    数据质量
                  </th>
                </tr>
              </thead>
              <tbody>
                {filtered.length === 0 ? (
                  <tr>
                    <td colSpan={6} className="mkt-empty">
                      {quotesFailed
                        ? "行情服务读取失败，请确认后端服务已启动"
                        : !quotesLoaded
                          ? "正在加载实时行情…"
                          : rows.length === 0
                            ? "暂无实时行情品种数据"
                            : "未找到匹配的行情品种"}
                    </td>
                  </tr>
                ) : (
                  filtered.map((r) => (
                    <tr key={r.code}>
                      <td>
                        <span className="mkt-name">{r.name}</span>
                        <span className="mkt-code">{r.code}</span>
                      </td>
                      <td className="num">
                        <span className="mkt-price">{r.price}</span>
                        {r.lowest && <span className="mkt-tag lowest">组内最低</span>}
                      </td>
                      <td>{r.basis}</td>
                      <td className={`num ${r.spreadTone === "pos" ? "mkt-spread-pos" : r.spreadTone === "neg" ? "mkt-spread-neg" : ""}`}>
                        {r.spread}
                      </td>
                      <td style={{ fontFamily: "var(--mono)", fontSize: 11, color: "var(--quiet)" }}>{r.time}</td>
                      <td className="num">
                        <span className={`mkt-tag ${r.qTone}`}>{r.quality}</span>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
});
