/** 黄金量化研究门户共享数据结构与研究方法说明文本。 */

export type HeroMarketKey = "london" | "shanghai" | "bank";
export type HoloTimeframe = "1m" | "5m" | "15m" | "60m";
export type SessionFilterKey = "fused" | "asia" | "europe" | "us";
export type MarketCategoryKey = "all" | "bank" | "international" | "sge" | "index";
export type NewsCategoryKey = "ALL" | "MONETARY" | "GEOPOLITICAL" | "MACRO" | "MARKET";
export type LedgerKindKey = "all" | "buy" | "sell" | "block";
export type ArticleKey = "pit" | "spread" | "shadow";

/** 京东账号授权异步操作返回结果。 */
export interface AccountActionResult {
  ok: boolean;
  message: string;
  authorizeUrl?: string | null;
}

/** 影子账本异步操作返回结果。 */
export interface LedgerActionResult {
  ok: boolean;
  message: string;
}

/** 单次实盘评估或本地模拟推演结果快照。 */
export type SimulationStepFeedback =
  | {
      kind: "live";
      at: string;
      result: import("../api/types").LiveStepResult;
    }
  | {
      kind: "paper";
      at: string;
      result: import("../api/types").PaperStepResult;
    };

export interface PortalMarketRow {
  cat: Exclude<MarketCategoryKey, "all">;
  name: string;
  code: string;
  price: string;
  unit: string;
  basis: string;
  spread: string;
  spreadTone: "pos" | "neg" | "";
  time: string;
  quality: string;
  qTone: "ok" | "stale" | "ref";
  lowest: boolean;
}

export interface PortalNewsItem {
  id: string;
  type: Exclude<NewsCategoryKey, "ALL">;
  typeLabel: string;
  badgeCls: "mon" | "geo" | "mac" | "mkt";
  highRisk: boolean;
  severity: number;
  time: string;
  source: string;
  title: string;
  summary: string;
  impact: string;
}

export interface PortalMacroScheduleItem {
  title: string;
  time: string;
  windowText: string;
  tag: string;
}

export interface FusionHourlyBar {
  /** 相对于交易日 08:00 BJT 的小时偏移（0..23）。 */
  slot: number;
  /** 真实 K 线时间戳（ISO UTC）。 */
  barTime: string;
  /** 北京时间小时（0..23）。 */
  bjtHour: number;
  /** 是否属于次日（00:00–07:59 BJT）。 */
  isNextDay: boolean;
  o: number;
  high: number;
  low: number;
  c: number;
  v: number;
}

export const PORTAL_ARTICLES: Record<ArticleKey, { category: string; title: string; paragraphs: string[] }> = {
  pit: {
    category: "历史回放",
    title: "如何在回测中避免用到未来数据？",
    paragraphs: [
      "假设一条报价的源时间为 09:30:00，经采集和校验后，在 09:30:04 才可用。当回放到 09:30:02 时，这条报价还不能进入计算。回放到 09:31:00 时，它才通过数据可见性检查，之后还要判断报价是否仍在有效期。",
      "时间点回放（PIT）按可用时间截断行情和因子。如果改变决策时点，选中的输入也应随之变化。复现时可以在截止时间前后各放一条测试报价，核对决策究竟用了哪一条。",
    ],
  },
  spread: {
    category: "研究笔记",
    title: "点差如何改写回测结论",
    paragraphs: [
      "用一组双边报价观察交易成本：银行买入价与卖出价之间存在价差，投资者按银行卖价买入、按银行买价卖出，即使中间行情未变，往返仍需覆盖买卖点差及卖出手续费。",
      "比较两种策略时，要使用相同的样本区间、初始资金和成本口径。报告应记录双边报价来自银行历史数据还是参考价合成数据，以便定位差异来自信号还是成本假设。",
    ],
  },
  shadow: {
    category: "影子交易",
    title: "从策略信号走到影子成交",
    paragraphs: [
      "一次影子运行会先检查报价时效与风控约束，再计算可模拟成交的方向、价格和克重。信号、成交和账本是三份相互关联的记录。信号为持有、报价过期或风控拦截时，可以只有决策记录。",
      "对账时，在同一时点核对持仓与账单。如果账面克重出现偏差，追查对应的成交记录、费用和填报时间，可以区分真实差异与时间口径不一致。",
    ],
  },
};

export interface ResearchSceneMeta {
  step: string;
  caption: string;
  category: string;
  title: string;
  description: string;
  verdict: string;
  tone: "pass" | "warn" | "gold";
  evidence: [string, string][];
  article: ArticleKey;
}

export type ResearchSceneKey = "overview" | "ingest" | "models" | "fusion" | "admission" | "execution";

export const RESEARCH_SCENE_ORDER: ResearchSceneKey[] = [
  "overview",
  "ingest",
  "models",
  "fusion",
  "admission",
  "execution",
];

export const RESEARCH_SCENES: Record<ResearchSceneKey, ResearchSceneMeta> = {
  overview: {
    step: "01 / 06",
    caption: "五段式量化架构 · 全链路总览",
    category: "ARCHITECTURE · 完整研究流程",
    title: "五段式量化研究与执行闭环",
    description: "全景呈现多市场行情接入、五路模型与因子、PIT 因子融合预测、Qlib 研究准入以及决策风控执行，同时展示账本回流至模型与风控的两条反馈回路。",
    verdict: "五段式架构全链路就绪",
    tone: "pass",
    evidence: [
      ["架构模块", "5 大模块 + 2 路反馈"],
      ["模型底座", "5 路并行推理"],
      ["风控与账本", "独立风控 + 影子对账"],
    ],
    article: "shadow",
  },
  ingest: {
    step: "02 / 06",
    caption: "01 行情接入 · 采集与多周期治理",
    category: "STAGE 01 · 行情接入",
    title: "多市场采集、治理与多周期数据集",
    description: "汇聚伦敦金、上金所与银行积存金报价，经过数据治理、标的注册与时效校验，沉淀为标准多周期数据集并同步注入 LLM 事件引擎。",
    verdict: "多市场采集校验中",
    tone: "gold",
    evidence: [
      ["采集源", "伦敦金 / 上金所 / 银行"],
      ["多周期输出", "1m / 5m / 15m / 1h / 1d"],
    ],
    article: "spread",
  },
  models: {
    step: "03 / 06",
    caption: "02 模型与因子 · 五路并行推理",
    category: "STAGE 02 · 模型与因子",
    title: "五路异构模型与跨市场因子并行",
    description: "TimesFM 3.0、Kronos-base 两大时序底座与 HMM 状态机、传统及跨市场因子、LLM 事件引擎五路并行运算，接收研究准入与账本反馈持续校准。",
    verdict: "等待模型状态",
    tone: "pass",
    evidence: [
      ["时序大模型", "TimesFM 3.0 + Kronos"],
      ["状态与因子", "HMM + 跨市场因子"],
      ["事件驱动", "LLM 宏观事件引擎"],
    ],
    article: "pit",
  },
  fusion: {
    step: "04 / 06",
    caption: "03 因子融合与预测 · PIT 与 LightGBM",
    category: "STAGE 03 · 因子融合与预测",
    title: "Point-in-Time 截断与决策矩阵",
    description: "统一因子引擎写入 Point-in-Time Factor Store，按数据可用时刻严格截断防未来函数，再由 LightGBM 标的与周期决策矩阵输出融合预测信号。",
    verdict: "PIT 可见性校验通过",
    tone: "pass",
    evidence: [
      ["报价产生", "09:30:00"],
      ["数据可用", "09:30:04"],
    ],
    article: "pit",
  },
  admission: {
    step: "05 / 06",
    caption: "04 研究与准入 · Qlib 回测与注册",
    category: "STAGE 04 · 研究与准入",
    title: "Qlib 训练回测与模型注册准入",
    description: "旁路研究线承接 PIT 因子库，在 Qlib 完成样本外训练与扣费回测；仅通过夏普、回撤与点差压力测试的候选模型才允许进入注册准入并上线。",
    verdict: "等待模型注册状态",
    tone: "pass",
    evidence: [
      ["回测引擎", "Qlib 扣点差样本外"],
      ["准入闸门", "夏普 / 回撤 / 胜率"],
      ["上线回路", "注册后回流模型层"],
    ],
    article: "spread",
  },
  execution: {
    step: "06 / 06",
    caption: "05 决策与执行 · 风控与账本闭环",
    category: "STAGE 05 · 决策与执行",
    title: "信号仲裁、独立风控与影子成交账本",
    description: "经动态周期选择与信号仲裁、组合管理后进入独立风控拦截检验；放行信号由市场执行适配器完成影子成交并记入持仓账本，再回流至风控与模型层。",
    verdict: "等待实盘与账本状态",
    tone: "gold",
    evidence: [
      ["信号与风控", "仲裁 → 组合 → 独立风控"],
      ["闭环回流", "账本 → 风控 & 模型层"],
    ],
    article: "shadow",
  },
};

export const PIT_CUTOFFS = {
  before: {
    time: "09:30:02",
    result: "报价尚未可用",
    verdict: "拦截 · 数据尚未可用",
    tone: "warn" as const,
    description: "截止到 09:30:02 时，报价虽已产生但尚未写入 Point-in-Time Factor Store，PIT 闸门将其阻挡，杜绝未来数据泄漏。",
  },
  after: {
    time: "09:31:00",
    result: "通过可见性检查",
    verdict: "放行 · PIT 校验通过",
    tone: "pass" as const,
    description: "报价于 09:30:04 进入 PIT 因子库，早于 09:31:00 的决策时点，顺利通过时间闸门进入 LightGBM 决策矩阵。",
  },
};
