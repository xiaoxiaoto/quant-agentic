import { memo, useEffect, useMemo, useRef, useState } from "react";
import type {
  LiveQuoteStatus,
  LiveStatusResponse,
  ModelStatusResponse,
  OrderEvent,
  ReferenceProduct,
} from "../api/types";
import type { Factory3DController } from "./factory3dEngine";
import {
  PIT_CUTOFFS,
  RESEARCH_SCENES,
  RESEARCH_SCENE_ORDER,
  type ArticleKey,
  type ResearchSceneKey,
} from "./portalData";

interface PortalMethodProps {
  onOpenArticle: (key: ArticleKey) => void;
  products?: ReferenceProduct[];
  quoteStatuses?: LiveQuoteStatus[];
  modelStatus?: ModelStatusResponse | null;
  liveStatus?: LiveStatusResponse | null;
  orders?: OrderEvent[];
}

const LAYER_LABELS: [ResearchSceneKey, string][] = [
  ["overview", "全景架构"],
  ["ingest", "01 行情接入"],
  ["models", "02 模型因子"],
  ["fusion", "03 融合预测"],
  ["admission", "04 研究准入"],
  ["execution", "05 决策执行"],
];

export const PortalMethod = memo(function PortalMethod({
  onOpenArticle,
  products = [],
  quoteStatuses = [],
  modelStatus = null,
  liveStatus = null,
  orders = [],
}: PortalMethodProps) {
  const [sceneKey, setSceneKey] = useState<ResearchSceneKey>("overview");
  const [cutoff, setCutoff] = useState<"before" | "after">("after");
  const labRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const hudRef = useRef<HTMLCanvasElement>(null);
  const ctrlRef = useRef<Factory3DController | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const hud = hudRef.current;
    const lab = labRef.current;
    if (!canvas || !hud) return;

    let cancelled = false;
    let mounted = false;

    const loadEngine = () => {
      if (mounted || cancelled) return;
      mounted = true;
      void import("./factory3dEngine")
        .then(({ mountFactory3D }) => {
          if (cancelled) return;
          try {
            ctrlRef.current = mountFactory3D(canvas, hud, lab, (nextScene) => {
              setSceneKey(nextScene);
            });
          } catch {
            // jsdom 测试环境或无 WebGL 上下文时静默降级
            ctrlRef.current = null;
          }
        })
        .catch(() => {
          ctrlRef.current = null;
        });
    };

    if (typeof IntersectionObserver !== "undefined" && lab) {
      const observer = new IntersectionObserver(
        (entries) => {
          if (entries.some((entry) => entry.isIntersecting)) {
            observer.disconnect();
            loadEngine();
          }
        },
        { rootMargin: "300px 0px" }
      );
      observer.observe(lab);
      return () => {
        cancelled = true;
        observer.disconnect();
        ctrlRef.current?.dispose();
        ctrlRef.current = null;
      };
    }

    loadEngine();
    return () => {
      cancelled = true;
      ctrlRef.current?.dispose();
      ctrlRef.current = null;
    };
  }, []);

  const selectScene = (key: ResearchSceneKey) => {
    setSceneKey(key);
    ctrlRef.current?.setScene(key);
  };

  const stepScene = (delta: number) => {
    const nextIdx =
      (RESEARCH_SCENE_ORDER.indexOf(sceneKey) + delta + RESEARCH_SCENE_ORDER.length) %
      RESEARCH_SCENE_ORDER.length;
    selectScene(RESEARCH_SCENE_ORDER[nextIdx]);
  };

  const handleCutoff = (val: "before" | "after") => {
    setCutoff(val);
    ctrlRef.current?.setCutoff(val);
  };

  // 将真实运行时状态动态注入各研究阶段的摘要与证据项
  const liveSceneData = useMemo(() => {
    const normalQuotes = quoteStatuses.filter((q) => q.latest?.quality_state === "NORMAL").length;
    const cmbcPrice = quoteStatuses.find((q) => q.product_code === "CMBC-JCJ")?.latest?.price;
    const backendName = modelStatus?.predictor?.backend ?? "—";
    const modelVersion = modelStatus?.predictor?.model_version ?? "—";
    const timesfmReady = modelStatus?.timesfm?.enabled ? (modelStatus.timesfm.loaded ? "已加载" : "懒加载就绪") : "未启用";
    const kronosReady = modelStatus?.kronos?.enabled ? (modelStatus.kronos.available ? "可用" : "未就绪") : "未启用";
    const llmModel = modelStatus?.news_llm?.enabled ? modelStatus.news_llm.model || "已启用" : "未启用";
    const riskState = liveStatus?.risk_state ?? "—";
    const goldTotal = liveStatus?.snapshot?.gold_total_g;

    const base = RESEARCH_SCENES[sceneKey];
    if (sceneKey === "overview") {
      return {
        ...base,
        verdict:
          products.length > 0 || modelStatus
            ? `已接入 ${products.length} 品种 · 预测引擎 ${backendName}`
            : base.verdict,
        evidence: [
          ["监控品种", products.length > 0 ? `${products.length} 个（正常 ${normalQuotes}）` : "—"],
          ["主预测后端", String(backendName)],
          ["风控状态", String(riskState)],
        ] as [string, string][],
      };
    }
    if (sceneKey === "ingest") {
      return {
        ...base,
        verdict:
          quoteStatuses.length > 0
            ? `正常报价 ${normalQuotes} / ${quoteStatuses.length} 品种`
            : "等待实时行情采集",
        evidence: [
          ["已注册品种", products.length > 0 ? `${products.length} 个参考品种` : "—"],
          ["民生积存金", cmbcPrice != null ? `¥${cmbcPrice.toFixed(2)}/g` : "—"],
          ["多周期输出", "1m / 5m / 15m / 1h / 1d"],
        ] as [string, string][],
      };
    }
    if (sceneKey === "models") {
      return {
        ...base,
        verdict: modelStatus ? `当前预测后端：${backendName}` : "等待模型服务状态",
        evidence: [
          ["TimesFM / Kronos", `${timesfmReady} / ${kronosReady}`],
          ["新闻 LLM", llmModel],
          ["主模型版本", String(modelVersion)],
        ] as [string, string][],
      };
    }
    if (sceneKey === "admission") {
      const calibrated = modelStatus?.predictor?.is_calibrated;
      return {
        ...base,
        verdict: modelStatus
          ? calibrated
            ? "当前模型已完成概率校准"
            : `已注册后端 ${backendName}`
          : "等待模型注册状态",
        evidence: [
          ["当前版本", String(modelVersion)],
          ["标的配置", String(modelStatus?.predictor?.instrument_id ?? "—")],
          ["概率校准", calibrated === true ? "已校准" : calibrated === false ? "未校准" : "—"],
        ] as [string, string][],
      };
    }
    if (sceneKey === "execution") {
      return {
        ...base,
        verdict: liveStatus
          ? `风控 ${riskState} · 持仓 ${goldTotal != null ? `${goldTotal.toFixed(4)}g` : "—"}`
          : "等待影子账本状态",
        evidence: [
          ["风控状态", liveStatus?.kill_switch_active ? "已熔断 (Kill Switch)" : String(riskState)],
          ["影子持仓", goldTotal != null ? `${goldTotal.toFixed(4)} g` : "—"],
          ["累计流水", `${orders.length} 笔订单`],
        ] as [string, string][],
      };
    }
    return base;
  }, [sceneKey, products, quoteStatuses, modelStatus, liveStatus, orders]);

  const cutoffMeta = PIT_CUTOFFS[cutoff];
  const evidence: [string, string][] =
    sceneKey === "fusion" ? [...liveSceneData.evidence, ["决策时点", cutoffMeta.time]] : liveSceneData.evidence;
  const description = sceneKey === "fusion" ? cutoffMeta.description : liveSceneData.description;
  const verdict = sceneKey === "fusion" ? cutoffMeta.verdict : liveSceneData.verdict;
  const tone = sceneKey === "fusion" ? cutoffMeta.tone : liveSceneData.tone;

  return (
    <section className="method" id="method" aria-labelledby="method-title">
      <div className="inner method-row">
        <div className="method-intro">
          <div>
            <h2 id="method-title">研究方法</h2>
            <p>完整还原五段式量化研究与执行架构：行情接入、五路模型与因子、PIT 融合预测、Qlib 研究准入及决策执行反馈闭环。</p>
          </div>
          <span className="method-flow-pill">
            <strong>01</strong> 行情接入 → <strong>02</strong> 五路模型 → <strong>03</strong> PIT 融合 ⇄{" "}
            <strong>04</strong> Qlib 准入 → <strong>05</strong> 决策执行
          </span>
        </div>

        <div
          className="research-lab"
          id="research-lab"
          ref={labRef}
          data-scene={sceneKey}
          data-cutoff={cutoff}
        >
          <figure className="lab-figure">
            <figcaption className="lab-caption">
              <div className="lab-caption-meta">
                <span className="lab-step-badge">{liveSceneData.step}</span>
                <span className="lab-scene-title">{liveSceneData.caption}</span>
              </div>
              <div className="lab-caption-actions">
                <button
                  type="button"
                  className="lab-replay"
                  onClick={() => ctrlRef.current?.replay()}
                >
                  重播视角
                </button>
              </div>
            </figcaption>

            <div className="audit-viewer" id="research-scenes">
              <div className="audit-canvas-wrap">
                <canvas
                  className="audit-canvas"
                  ref={canvasRef}
                  role="img"
                  aria-label="五段式量化研究与执行闭环三维架构模型"
                />
                <canvas className="audit-hud" ref={hudRef} aria-hidden="true" />
              </div>

              <div className="audit-toolbar">
                <div className="audit-rotation" role="group" aria-label="控制三维模型视角">
                  <span aria-hidden="true">点击设备 / 拖动浏览</span>
                  <button type="button" aria-label="向左旋转" onClick={() => ctrlRef.current?.turn(-1)}>
                    ↶
                  </button>
                  <button type="button" aria-label="向右旋转" onClick={() => ctrlRef.current?.turn(1)}>
                    ↷
                  </button>
                </div>

                <div className="research-scene" hidden={sceneKey !== "overview"}>
                  5 大模块 + 2 路反馈 · <strong>全链路闭环</strong>
                </div>
                <div className="research-scene" hidden={sceneKey !== "ingest"}>
                  多市场治理 → <strong>多周期数据集 + LLM 输入</strong>
                </div>
                <div className="research-scene" hidden={sceneKey !== "models"}>
                  TimesFM · Kronos · HMM · 跨市场 · LLM <strong>五路并行</strong>
                </div>
                <div className="research-scene pit-scene" hidden={sceneKey !== "fusion"} data-cutoff={cutoff}>
                  <strong>{cutoffMeta.result}</strong>
                </div>
                <div className="research-scene" hidden={sceneKey !== "admission"}>
                  Qlib 样本外回测 → <strong>模型注册准入</strong>
                </div>
                <div className="research-scene" hidden={sceneKey !== "execution"}>
                  风控拦截检验 → <strong>影子成交 + 账本双路回流</strong>
                </div>
              </div>
            </div>

            <div className="layer-controls" role="group" aria-label="选择研究架构模块">
              {LAYER_LABELS.map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  data-research-layer={key}
                  aria-pressed={sceneKey === key}
                  onClick={() => selectScene(key)}
                >
                  {label}
                </button>
              ))}
            </div>
          </figure>

          <div className="lab-content" id="lab-content">
            <span className="lab-verdict" data-tone={tone}>
              {verdict}
            </span>
            <span className="category">{liveSceneData.category}</span>
            <h3>{liveSceneData.title}</h3>
            <p>{description}</p>

            {sceneKey === "fusion" && (
              <div className="pit-cutoff-box">
                <span className="pit-cutoff-label">PIT 时点截断验证</span>
                <div className="cutoff-controls" role="group" aria-label="选择回放截止时点">
                  <button
                    type="button"
                    className="cutoff-button"
                    aria-pressed={cutoff === "before"}
                    onClick={() => handleCutoff("before")}
                  >
                    截止 09:30:02
                  </button>
                  <button
                    type="button"
                    className="cutoff-button"
                    aria-pressed={cutoff === "after"}
                    onClick={() => handleCutoff("after")}
                  >
                    截止 09:31:00
                  </button>
                </div>
              </div>
            )}

            <dl className="lab-evidence">
              {evidence.map(([label, value]) => (
                <div key={label}>
                  <dt>{label}</dt>
                  <dd>{value}</dd>
                </div>
              ))}
            </dl>

            <div className="lab-footer-actions">
              <div className="audit-step-nav" role="group" aria-label="按流程切换模块">
                <button type="button" data-audit-step="-1" onClick={() => stepScene(-1)}>
                  ← 上一模块
                </button>
                <button type="button" data-audit-step="1" onClick={() => stepScene(1)}>
                  下一模块 →
                </button>
              </div>
              <button
                type="button"
                className="text-link"
                onClick={() => onOpenArticle(liveSceneData.article)}
              >
                阅读研究笔记 <span aria-hidden="true">↗</span>
              </button>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
});

export default PortalMethod;
