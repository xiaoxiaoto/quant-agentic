import { Position, type XYPosition } from "@xyflow/react";
import {
  Activity, ArrowLeftRight, Boxes, BrainCircuit, ChartNoAxesCombined, Database, DatabaseZap, FlaskConical,
  GitPullRequest, Layers, ListChecks, Network, Newspaper, Radio, Scale, ShieldCheck, Timer, Wallet,
  type LucideIcon,
} from "lucide-react";

type StageId = "A" | "B" | "C" | "D" | "E" | "F" | "G" | "H" | "I" | "J" | "K" | "L" | "M" | "N" | "O" | "P" | "Q" | "R";
export type PipelineView = "market" | "factors" | "model" | "decision" | "validation" | "registry" | "hidden";

export type ResearchNodeShape = "tile" | "trigger" | "model" | "operation";

export interface ResearchStage {
  id: StageId;
  label: string;
  category: "行情与数据" | "模型与因子" | "决策与执行" | "研究与准入";
  icon: LucideIcon;
  tone: "gold" | "blue" | "mint" | "slate";
  position: XYPosition;
  shape?: ResearchNodeShape;
  description: string;
  input: string;
  output: string;
  pipeline?: PipelineView;
}

export const RESEARCH_STAGES: readonly ResearchStage[] = [
  {
    id: "A", label: "多市场数据采集", category: "行情与数据", icon: Radio, tone: "gold", position: { x: 0, y: 250 }, shape: "trigger",
    description: "采集京东侧参考行情及外部黄金 K 线。已授权的双边报价与单边参考价分别存储。",
    input: "银行积存金、上金所、国际贵金属行情与已录入的双边报价",
    output: "行情原始记录、来源和可用时间",
  },
  {
    id: "B", label: "数据治理与标的注册中心", category: "行情与数据", icon: ListChecks, tone: "gold", position: { x: 158, y: 250 },
    description: "统一标的编码、单位、行情来源和时间语义。PIT 回放仅使用研究时点已经可获得的数据。",
    input: "多来源行情与项目标的目录",
    output: "按标的和来源校验的行情记录",
    pipeline: "market",
  },
  {
    id: "C", label: "多周期数据集", category: "行情与数据", icon: Database, tone: "gold", position: { x: 316, y: 250 },
    description: "按行情周期与持有期冻结数据集，构建训练和样本外评估窗口。模型流水线各自读取已准备的数据集。",
    input: "标的、K 线周期、单一来源及快照截止时间",
    output: "多周期样本、独立标签和冻结快照",
    pipeline: "market",
  },
  {
    id: "D", label: "TimesFM 3.0", category: "模型与因子", icon: BrainCircuit, tone: "blue", position: { x: 474, y: 10 }, shape: "model",
    description: "用历史序列与协变量生成时序预测。TimesFM 研究流水线支持融合头训练及可选主干微调。",
    input: "单独准备的 TimesFM 数据集与模型训练参数",
    output: "时序预测因子、Walk-Forward 验证结果与实验产物",
  },
  {
    id: "E", label: "Kronos-base", category: "模型与因子", icon: ChartNoAxesCombined, tone: "blue", position: { x: 474, y: 130 }, shape: "model",
    description: "对黄金 K 线生成候选预测，在独立流水线中做收益校准、滚动验证和可选主干微调。",
    input: "Kronos 多周期 K 线数据集与训练参数",
    output: "Kronos 预测、校准结果与模型产物",
  },
  {
    id: "F", label: "HMM", category: "模型与因子", icon: Activity, tone: "blue", position: { x: 474, y: 250 }, shape: "model",
    description: "用因果过滤估计市场体制和状态切换概率。训练阶段使用折外体制因子。",
    input: "历史 K 线、体制观测特征与隐状态数量",
    output: "市场体制、状态概率和切换风险因子",
    pipeline: "factors",
  },
  {
    id: "G", label: "LLM事件引擎", category: "模型与因子", icon: Newspaper, tone: "slate", position: { x: 474, y: 490 }, shape: "model",
    description: "从已接入的新闻或宏观事件提取结构化风险信息，按可用时间参与特征补充或新闻风控。",
    input: "新闻与宏观事件、来源、时间和结构化提取配置",
    output: "分类、严重度、置信度与新闻风险信号",
  },
  {
    id: "H", label: "传统及跨市场因子", category: "模型与因子", icon: Layers, tone: "blue", position: { x: 474, y: 370 }, shape: "model",
    description: "从可用行情计算价格、趋势、波动和跨市场参考特征，并对齐到决策时点。",
    input: "目标标的历史行情、跨市场参考行情及行情成本参数",
    output: "技术、成本及跨市场因子和扣费样本",
    pipeline: "factors",
  },
  {
    id: "I", label: "统一因子引擎", category: "模型与因子", icon: Network, tone: "blue", position: { x: 632, y: 250 }, shape: "operation",
    description: "把可用的底座预测、体制、事件和技术因子对齐成统一特征。具体因子覆盖取决于实验口径与源数据。",
    input: "可用的模型预测、HMM 状态、事件及行情特征",
    output: "统一时点和字段口径的因子记录",
    pipeline: "model",
  },
  {
    id: "J", label: "Point-in-time Factor Store", category: "行情与数据", icon: DatabaseZap, tone: "gold", position: { x: 790, y: 250 },
    description: "按标的和可用时点保存、查询因子快照。登记模式可落库，严格研究模式使用隔离的数据与产物。",
    input: "含因子时间、可用时间和来源的快照",
    output: "可按时点查询的特征，供决策训练与离线研究使用",
  },
  {
    id: "K", label: "LightGBM 标的与周期决策矩阵", category: "模型与因子", icon: Boxes, tone: "blue", position: { x: 948, y: 250 }, shape: "operation",
    description: "融合因子来估计不同标的和持有期的扣费净收益及不确定性。这里可进入融合训练、黄金联合训练和 E11 验收。",
    input: "PIT 特征、扣费标签、持有期和融合模型超参数",
    output: "按标的和持有期组织的预测，供信号仲裁使用",
    pipeline: "model",
  },
  {
    id: "L", label: "动态周期选择与信号仲裁", category: "决策与执行", icon: Timer, tone: "mint", position: { x: 1106, y: 250 }, shape: "operation",
    description: "研究主流程比较不同持有期的预期收益和风险。账本状态为后续开平仓判断提供上下文。",
    input: "多周期预测、HMM 体制和当前持仓状态",
    output: "候选持有期、方向和策略动作",
    pipeline: "decision",
  },
  {
    id: "M", label: "组合管理", category: "决策与执行", icon: Scale, tone: "mint", position: { x: 1264, y: 250 },
    description: "将信号转换为仓位意图，结合现有持仓和跨标的敞口计算可用仓位。",
    input: "候选信号、组合净值、仓位比例和已占用敞口",
    output: "待风控审核的仓位与交易量意图",
    pipeline: "decision",
  },
  {
    id: "N", label: "独立风控", category: "决策与执行", icon: ShieldCheck, tone: "mint", position: { x: 1422, y: 250 }, shape: "operation",
    description: "独立核验现金、库存、黄金敞口、亏损熔断和冷却期。发生对账偏差时可进入暂停状态。",
    input: "交易意图、实时账本、风控状态和可用报价",
    output: "审核结果、拦截原因及风控状态更新",
    pipeline: "decision",
  },
  {
    id: "O", label: "市场执行适配器", category: "决策与执行", icon: ArrowLeftRight, tone: "mint", position: { x: 1580, y: 250 },
    description: "项目使用模拟 RFQ 执行，并支持人工确认或官方成交流水回填。研究画布中的实验仅使用研究接口。",
    input: "审核通过的意图、报价和交易时段",
    output: "模拟成交、人工执行提醒或已核验的成交记录",
  },
  {
    id: "P", label: "订单成交与持仓账本", category: "决策与执行", icon: Wallet, tone: "mint", position: { x: 1738, y: 250 },
    description: "记录模拟或已确认成交、库存、成本和现金。最新仓位与盈亏继续供信号仲裁及风控使用。",
    input: "模拟成交或官方成交回填、账户和对账记录",
    output: "持仓、现金、已实现盈亏和风险反馈",
  },
  {
    id: "Q", label: "Qlib训练与回测", category: "研究与准入", icon: FlaskConical, tone: "slate", position: { x: 948, y: 432 },
    description: "Qlib 是独立研究支线，使用其自身的数据导出、因子评估、训练、回测和信号接口。",
    input: "导出的历史研究数据、因子配置和回测条件",
    output: "独立实验记录、样本外回测和待比较的模型产物",
  },
  {
    id: "R", label: "模型注册与准入", category: "研究与准入", icon: GitPullRequest, tone: "slate", position: { x: 1106, y: 432 },
    description: "关联候选模型、产物哈希和模型血缘，核验准入后由用户显式晋升或回滚。回灌箭头表示版本关系。",
    input: "候选版本、校验记录和样本外评估证据",
    output: "注册记录、生效版本与回滚指针",
    pipeline: "registry",
  },
];

export type EdgeKind = "flow" | "research" | "feedback";

interface ResearchLink {
  source: StageId;
  target: StageId;
  sourcePosition?: Position;
  targetPosition?: Position;
  kind?: EdgeKind;
  via?: XYPosition[];
}

export const NODE_SIZES = {
  tile: { width: 70, height: 70 },
  trigger: { width: 70, height: 70 },
  model: { width: 62, height: 62 },
  operation: { width: 132, height: 70 },
} satisfies Record<ResearchNodeShape, { width: number; height: number }>;
export const MAIN_FLOW_CENTER_Y = 285;

export const RESEARCH_REGIONS = [
  { label: "行情接入", tone: "gold", x: -32, y: 204, width: 442, height: 168 },
  { label: "模型与因子", tone: "blue", x: 435, y: -82, width: 150, height: 691 },
  { label: "因子融合与预测", tone: "blue", x: 592, y: 204, width: 465, height: 168 },
  { label: "决策与执行", tone: "mint", x: 1065, y: 204, width: 778, height: 168 },
  { label: "研究与准入", tone: "slate", x: 919, y: 403, width: 303, height: 150 },
] as const;

export const RESEARCH_LINKS: readonly ResearchLink[] = [
  { source: "A", target: "B" },
  { source: "B", target: "C" },
  { source: "B", target: "G", via: [{ x: 266, y: 285 }, { x: 266, y: 525 }] },
  { source: "C", target: "D" },
  { source: "C", target: "E" },
  { source: "C", target: "F" },
  { source: "C", target: "H" },
  { source: "D", target: "I" },
  { source: "E", target: "I" },
  { source: "F", target: "I" },
  { source: "G", target: "I", kind: "research" },
  { source: "H", target: "I" },
  { source: "I", target: "J" },
  { source: "J", target: "K" },
  { source: "J", target: "Q", kind: "research", via: [{ x: 896, y: 285 }, { x: 896, y: 467 }] },
  { source: "K", target: "L" },
  { source: "L", target: "M" },
  { source: "M", target: "N" },
  { source: "N", target: "O" },
  { source: "O", target: "P" },
  { source: "P", target: "L", kind: "feedback", via: [{ x: 1860, y: 285 }, { x: 1860, y: 394 }, { x: 1060, y: 394 }, { x: 1060, y: 285 }] },
  { source: "P", target: "N", kind: "feedback", via: [{ x: 1839, y: 285 }, { x: 1839, y: 373 }, { x: 1376, y: 373 }, { x: 1376, y: 285 }] },
  { source: "Q", target: "R", kind: "research" },
  { source: "R", target: "D", kind: "feedback", via: [{ x: 1214, y: 467 }, { x: 1214, y: -35 }, { x: 447, y: -35 }, { x: 447, y: 45 }] },
  { source: "R", target: "E", kind: "feedback", via: [{ x: 1235, y: 467 }, { x: 1235, y: -15 }, { x: 428, y: -15 }, { x: 428, y: 165 }] },
  { source: "R", target: "K", kind: "feedback", targetPosition: Position.Right,
    via: [{ x: 1202, y: 467 }, { x: 1202, y: 568 }, { x: 1068, y: 568 }, { x: 1068, y: 285 }] },
];
