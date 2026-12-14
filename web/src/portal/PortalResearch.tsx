import { memo, useEffect, useRef } from "react";
import { PORTAL_ARTICLES, type ArticleKey } from "./portalData";

interface PortalResearchProps {
  activeArticle: ArticleKey | null;
  onOpenArticle: (key: ArticleKey) => void;
  onCloseArticle: () => void;
}

export const PortalResearch = memo(function PortalResearch({
  activeArticle,
  onOpenArticle,
  onCloseArticle,
}: PortalResearchProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (activeArticle) {
      if (!dialog.open) {
        if (typeof dialog.showModal === "function") dialog.showModal();
        else dialog.setAttribute("open", "");
      }
    } else if (dialog.open) {
      if (typeof dialog.close === "function") dialog.close();
      else dialog.removeAttribute("open");
    }
  }, [activeArticle]);

  const article = activeArticle ? PORTAL_ARTICLES[activeArticle] : null;

  return (
    <>
      <section className="inner research" id="research" aria-labelledby="research-title">
        <header className="section-head">
          <div>
            <h2 id="research-title">研究洞察</h2>
            <p>以固定快照、双边点差与影子账单，拆解积存金策略在真实成本下的表现。</p>
          </div>
        </header>

        <div className="research-grid">
          <article className="feature">
            <figure className="diagram">
              <figcaption>一条报价何时可以进入历史决策？</figcaption>
              <ol className="timeline">
                <li>
                  报价产生<time dateTime="09:30:00">09:30:00</time>
                </li>
                <li>
                  数据可用<time dateTime="09:30:04">09:30:04</time>
                </li>
                <li>
                  决策时点<time dateTime="09:31:00">09:31:00</time>
                </li>
              </ol>
            </figure>
            <div className="article-copy">
              <span className="category">历史回放</span>
              <h3>如何在回测中避免用到未来数据？</h3>
              <p>一条报价的产生时刻与可用时刻可能相差几秒。这几秒决定它能否进入一次历史决策。</p>
              <button
                type="button"
                className="text-link"
                aria-label="阅读文章：如何在回测中避免用到未来数据？"
                onClick={() => onOpenArticle("pit")}
              >
                阅读文章 <span aria-hidden="true">↗</span>
              </button>
            </div>
          </article>

          <div className="story-list">
            <article className="article-copy">
              <span className="category">研究笔记</span>
              <h3>点差如何改写回测结论</h3>
              <p>把买卖两侧报价代入同一笔交易，检查策略要覆盖多少成本才会盈利。</p>
              <div className="article-evidence">
                <span>示例往返点差</span>
                <strong>¥0.80/g</strong>
              </div>
              <button
                type="button"
                className="text-link"
                aria-label="阅读文章：点差如何改写回测结论"
                onClick={() => onOpenArticle("spread")}
              >
                阅读文章 <span aria-hidden="true">↗</span>
              </button>
            </article>

            <article className="article-copy">
              <span className="category">影子交易</span>
              <h3>从策略信号走到影子成交</h3>
              <p>沿着一笔模拟交易，核对信号、报价、账本和持仓变动。</p>
              <div className="article-evidence">
                <span>信号</span>
                <span>→</span>
                <span>模拟成交</span>
                <span>→</span>
                <span>持仓核对</span>
              </div>
              <button
                type="button"
                className="text-link"
                aria-label="阅读文章：从策略信号走到影子成交"
                onClick={() => onOpenArticle("shadow")}
              >
                阅读文章 <span aria-hidden="true">↗</span>
              </button>
            </article>
          </div>
        </div>
      </section>

      <section className="about" id="about" aria-labelledby="about-title">
        <div className="inner about-row">
          <h2 id="about-title">关于本站</h2>
          <div>
            <p>本站研究积存金策略在真实交易成本下的表现，关注报价质量，以及从预测到成交的可复核过程。</p>
            <dl className="about-scope">
              <div>
                <dt>市场视图</dt>
                <dd>全量接入后端实时行情与多周期历史 K 线数据，盘段与报价统一按北京时间展示。</dd>
              </div>
              <div>
                <dt>研究示例</dt>
                <dd>以 PIT 时点回放、双边点差和模拟记账验证方法。</dd>
              </div>
              <div>
                <dt>口径声明</dt>
                <dd>本站仅用于量化研究与方法演示，不构成任何投资建议。</dd>
              </div>
            </dl>
          </div>
        </div>
      </section>

      <footer className="footer">
        <div className="inner footer-row">
          <span>黄金量化研究</span>
          <a href="https://svs.gsfc.nasa.gov/12564/" target="_blank" rel="noreferrer">
            地球影像 NASA GSFC · Reto Stockli
          </a>
          <a href="#top">返回顶部 ↑</a>
        </div>
      </footer>

      <dialog
        id="article-dialog"
        ref={dialogRef}
        aria-labelledby="article-title"
        onClose={onCloseArticle}
      >
        <div className="dialog-top">
          <span className="category">{article?.category ?? ""}</span>
          <button className="text-link" type="button" onClick={onCloseArticle}>
            关闭
          </button>
        </div>
        <h2 id="article-title">{article?.title ?? ""}</h2>
        <div>
          {article?.paragraphs.map((text, idx) => (
            <p key={idx}>{text}</p>
          ))}
        </div>
      </dialog>
    </>
  );
});

export default PortalResearch;
