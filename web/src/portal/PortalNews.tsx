import { memo, useMemo, useState } from "react";
import type { NewsOverviewResponse } from "../api/types";
import type { NewsCategoryKey, PortalMacroScheduleItem, PortalNewsItem } from "./portalData";
import { formatBjtMonthDayTime, formatBjtTime } from "./portalTime";

interface PortalNewsProps {
  newsOverview: NewsOverviewResponse | null;
  newsLoaded?: boolean;
  newsFailed?: boolean;
}

const TYPE_META: Record<
  string,
  { type: Exclude<NewsCategoryKey, "ALL">; label: string; badgeCls: "mon" | "geo" | "mac" | "mkt" }
> = {
  MONETARY: { type: "MONETARY", label: "货币政策", badgeCls: "mon" },
  GEOPOLITICAL: { type: "GEOPOLITICAL", label: "地缘政治", badgeCls: "geo" },
  MACRO: { type: "MACRO", label: "宏观经济", badgeCls: "mac" },
  MARKET: { type: "MARKET", label: "市场行情", badgeCls: "mkt" },
};

export const PortalNews = memo(function PortalNews({
  newsOverview,
  newsLoaded = true,
  newsFailed = false,
}: PortalNewsProps) {
  const [activeType, setActiveType] = useState<NewsCategoryKey>("ALL");
  const [onlyHighRisk, setOnlyHighRisk] = useState(false);

  const items: PortalNewsItem[] = useMemo(() => {
    const live = newsOverview?.news_events ?? [];
    return live.slice(0, 20).map((ev) => {
      const meta = TYPE_META[ev.event_type] ?? {
        type: "MARKET" as const,
        label: "市场行情",
        badgeCls: "mkt" as const,
      };
      return {
        id: ev.event_id,
        type: meta.type,
        typeLabel: meta.label,
        badgeCls: meta.badgeCls,
        highRisk: ev.severity >= 0.7 || ev.risk_flags.length > 0,
        severity: ev.severity,
        time: formatBjtTime(ev.published_at, { includeSeconds: false, withSuffix: true }),
        source: ev.source || "黄金资讯",
        title: ev.title,
        summary: ev.summary || ev.content || ev.title,
        impact:
          ev.risk_flags.length > 0
            ? `风控标记：${ev.risk_flags.join(" / ")}`
            : `LLM 事件引擎 · 置信度 ${(ev.confidence * 100).toFixed(0)}%`,
      };
    });
  }, [newsOverview]);

  const macros: PortalMacroScheduleItem[] = useMemo(() => {
    const live = newsOverview?.macro_events ?? [];
    return live.slice(0, 6).map((m) => ({
      title: m.event_name,
      time: formatBjtMonthDayTime(m.scheduled_at, { dotSeparator: true }),
      windowText: `锁窗 前${m.lock_window_hours_before}h / 后${m.lock_window_hours_after}h`,
      tag: "高影响 · 宏观保护",
    }));
  }, [newsOverview]);

  const morningArticles = useMemo(() => {
    const articles = newsOverview?.jd_articles ?? [];
    const morning = articles.filter((a) => a.channel === "morning");
    return (morning.length > 0 ? morning : articles).slice(0, 3);
  }, [newsOverview]);

  const latestBriefTime = formatBjtMonthDayTime(morningArticles[0]?.published_at, {
    dotSeparator: true,
  });

  const filtered = useMemo(
    () =>
      items.filter(
        (item) => (activeType === "ALL" || item.type === activeType) && (!onlyHighRisk || item.highRisk)
      ),
    [items, activeType, onlyHighRisk]
  );

  const isLocked = Boolean(newsOverview?.event_locked);

  return (
    <section className="news-section" id="news" aria-labelledby="news-title">
      <div className="inner news-wrap">
        <div className="portal-sec-header">
          <div className="portal-sec-heading">
            <h2 id="news-title">宏观资讯</h2>
            <p>整合京东黄金快讯、早报与 LLM 事件引擎结构化信号，同步监控高影响宏观日程与交易锁窗状态。</p>
          </div>
          <div className="news-controls">
            <div className="filter-pills" role="group" aria-label="按事件类型筛选资讯">
              {(
                [
                  ["ALL", "全部"],
                  ["MONETARY", "货币政策"],
                  ["GEOPOLITICAL", "地缘政治"],
                  ["MACRO", "宏观经济"],
                  ["MARKET", "市场行情"],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  aria-pressed={activeType === key}
                  onClick={() => setActiveType(key)}
                >
                  {label}
                </button>
              ))}
            </div>
            <button
              type="button"
              className="risk-toggle"
              aria-pressed={onlyHighRisk}
              onClick={() => setOnlyHighRisk((v) => !v)}
            >
              仅看高风险
            </button>
          </div>
        </div>

        <div className="news-telemetry" role="status">
          <div className="news-telemetry-pills">
            <span className={`tel-pill ${isLocked ? "warn" : "open"}`}>
              <i aria-hidden="true" />
              {isLocked ? `宏观事件已锁定 · ${newsOverview?.lock_reason ?? "保护期"}` : "宏观日程窗口开放"}
            </span>
            <span className={`tel-pill ${macros[0] ? "warn" : ""}`}>
              {macros[0] && <i aria-hidden="true" />}
              {macros[0] ? `临近锁窗：${macros[0].title}（${macros[0].time}）` : "暂无临近宏观锁窗"}
            </span>
            <span className="tel-pill">
              {newsFailed
                ? "资讯服务读取失败"
                : !newsLoaded
                  ? "资讯同步读取中…"
                  : `已同步事件 ${items.length} 条 · 京东资讯 ${newsOverview?.jd_articles?.length ?? 0} 条`}
            </span>
          </div>
          <span className="markets-count">显示 {filtered.length} 条资讯</span>
        </div>

        <div className="news-grid">
          <div className="news-feed-panel">
            <div className="news-feed-head">
              <strong>实时快讯与事件信号</strong>
              <span>共 {filtered.length} 条 · 可滚动浏览</span>
            </div>
            <div className="news-feed">
              {filtered.length === 0 ? (
                <div className="news-card">
                  <p className="mkt-empty">
                    {newsFailed
                      ? "宏观资讯读取失败，请确认后端服务已启动"
                      : !newsLoaded
                        ? "正在读取宏观资讯…"
                        : items.length === 0
                          ? "暂无已入库的宏观事件信号"
                          : "当前筛选条件下暂无宏观资讯"}
                  </p>
                </div>
              ) : (
                filtered.map((item) => (
                  <article key={item.id} className="news-card" data-high-risk={String(item.highRisk)}>
                    <div className="news-card-meta">
                      <div className="news-badges">
                        <span className={`news-badge ${item.badgeCls}`}>{item.typeLabel}</span>
                        {item.highRisk && <span className="news-badge sev">高风险 · {item.severity.toFixed(2)}</span>}
                      </div>
                      <span className="news-time">
                        {item.time} · {item.source}
                      </span>
                    </div>
                    <h3>{item.title}</h3>
                    <p>{item.summary}</p>
                    <div className="news-card-foot">
                      <span>{item.impact}</span>
                      <span>严重度 {item.severity.toFixed(2)}</span>
                    </div>
                  </article>
                ))
              )}
            </div>
          </div>

          <aside className="news-side" aria-label="宏观日程锁窗与京东早报">
            <div className="news-side-card">
              <h3>
                宏观日程锁窗 <span>{macros.length > 0 ? `共 ${macros.length} 项` : "未登记"}</span>
              </h3>
              {macros.length === 0 ? (
                <p className="mkt-empty">暂无已登记的宏观日程锁窗</p>
              ) : (
                <ul className="macro-list">
                  {macros.map((m) => (
                    <li key={`${m.title}-${m.time}`} className="macro-item">
                      <div className="macro-item-top">
                        <strong>{m.title}</strong>
                        <time>{m.time}</time>
                      </div>
                      <div className="macro-item-sub">
                        <span>{m.windowText}</span>
                        <span>{m.tag}</span>
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="news-side-card">
              <h3>
                京东黄金早报速览 <span>{latestBriefTime}</span>
              </h3>
              {morningArticles.length === 0 ? (
                <p className="mkt-empty">暂无已同步的京东黄金早报</p>
              ) : (
                <ul className="brief-list">
                  {morningArticles.map((a) => (
                    <li key={a.article_id}>
                      {a.title}
                      {a.content ? `：${a.content.slice(0, 56)}${a.content.length > 56 ? "…" : ""}` : ""}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </aside>
        </div>
      </div>
    </section>
  );
});
