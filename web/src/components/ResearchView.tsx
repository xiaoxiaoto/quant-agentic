import {
  Background,
  BaseEdge,
  Controls,
  Handle,
  MarkerType,
  Position,
  ReactFlow,
  ViewportPortal,
  getBezierPath,
  useReactFlow,
  type EdgeProps,
  type XYPosition,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { Maximize, Minimize, Workflow, X } from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState, type RefObject } from "react";
import type { BacktestSummary, LightGBMBacktestRequest } from "../api/types";
import { BacktestLab } from "./BacktestLab";
import { GoldUnifiedPanel } from "./GoldUnifiedPanel";
import { ModelRegistryPanel } from "./ModelRegistryPanel";
import { QlibExperimentsPanel } from "./QlibExperimentsPanel";
import { BackboneFinetunePanel } from "./BackboneFinetunePanel";
import {
  MAIN_FLOW_CENTER_Y, NODE_SIZES, RESEARCH_LINKS, RESEARCH_REGIONS, RESEARCH_STAGES,
  type EdgeKind, type PipelineView, type ResearchStage,
} from "./researchArchitecture";
import "./research-workspace.css";

interface ResearchViewProps {
  busyAction: string | null;
  backtestResult: BacktestSummary | null;
  onNotify: (type: "ok" | "error", text: string) => void;
  onRunBacktest: (params: LightGBMBacktestRequest) => void;
}

type StageId = ResearchStage["id"];
type ResearchNode = Node<{
  stage: ResearchStage;
  targets: Position[];
  sources: Position[];
  panelId: string;
  buttonId: string;
  active: boolean;
  select: (id: StageId) => void;
}, "research">;
type ResearchEdge = Edge<{ via?: XYPosition[] }, "architecture">;

const FIT_OPTIONS = { padding: { x: "7%", y: 43 }, maxZoom: 1.15 } as const;
const EDGE_COLORS: Record<EdgeKind, { normal: string; selected: string }> = {
  flow: { normal: "#879db4", selected: "#79eee1" },
  research: { normal: "#4fa99b", selected: "#88f5d5" },
  feedback: { normal: "#a38767", selected: "#f2cd8b" },
};

const GRAPH_STAGES = RESEARCH_STAGES.map((stage) => ({
  stage,
  targets: Array.from(new Set(RESEARCH_LINKS.filter(({ target }) => target === stage.id).map(({ targetPosition }) => targetPosition ?? Position.Left))),
  sources: Array.from(new Set(RESEARCH_LINKS.filter(({ source }) => source === stage.id).map(({ sourcePosition }) => sourcePosition ?? Position.Right))),
}));

function roundedRoute(start: XYPosition, corners: XYPosition[], end: XYPosition) {
  const points = [start, ...corners, end];
  const bends = corners.map((corner, index) => {
    const before = points[index];
    const after = points[index + 2];
    const incoming = Math.hypot(before.x - corner.x, before.y - corner.y);
    const outgoing = Math.hypot(after.x - corner.x, after.y - corner.y);
    const radius = Math.min(13, incoming / 2, outgoing / 2);
    if (radius === 0) return `L ${corner.x} ${corner.y}`;

    const entry = { x: corner.x + (before.x - corner.x) * radius / incoming, y: corner.y + (before.y - corner.y) * radius / incoming };
    const exit = { x: corner.x + (after.x - corner.x) * radius / outgoing, y: corner.y + (after.y - corner.y) * radius / outgoing };
    return `L ${entry.x} ${entry.y} Q ${corner.x} ${corner.y} ${exit.x} ${exit.y}`;
  });
  return [`M ${start.x} ${start.y}`, ...bends, `L ${end.x} ${end.y}`].join(" ");
}

function ArchitectureEdge(props: EdgeProps<ResearchEdge>) {
  const { id, data, sourceX, sourceY, targetX, targetY, markerEnd, style } = props;
  const path = data?.via
    ? roundedRoute({ x: sourceX, y: sourceY }, data.via, { x: targetX, y: targetY })
    : getBezierPath(props)[0];
  return <BaseEdge id={id} path={path} markerEnd={markerEnd} style={style} />;
}

const EDGE_TYPES = { architecture: ArchitectureEdge };

function ResearchNodeCard({ data }: NodeProps<ResearchNode>) {
  const { stage, targets, sources, active, buttonId, panelId, select } = data;
  const Icon = stage.icon;

  return (
    <>
      {targets.map((position) => <Handle key={position} id={position} type="target" position={position} />)}
      <button
        id={buttonId}
        type="button"
        className="research-node nodrag"
        aria-label={stage.label}
        aria-pressed={active}
        aria-controls={panelId}
        onClick={(event) => {
          event.stopPropagation();
          select(stage.id);
        }}
      >
        <span className="research-node-icon"><Icon size={30} aria-hidden="true" /></span>
        <span className="research-node-copy">
          <strong>{stage.label}</strong>
        </span>
      </button>
      {sources.map((position) => <Handle key={position} id={position} type="source" position={position} />)}
    </>
  );
}

const NODE_TYPES = { research: ResearchNodeCard };

function FitCanvas({ canvasRef, activeStage }: {
  canvasRef: RefObject<HTMLDivElement | null>;
  activeStage?: ResearchStage;
}) {
  const { fitView, setCenter, setViewport } = useReactFlow();
  const narrow = useRef<boolean | undefined>(undefined);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof ResizeObserver === "undefined") return;
    let frame = 0;
    const resize = () => {
      const isNarrow = canvas.clientWidth < 640;
      const enteringNarrow = isNarrow && narrow.current !== true;
      narrow.current = isNarrow;
      const showFocus = activeStage && window.matchMedia?.("(min-width: 1024px)").matches;
      if (isNarrow && !enteringNarrow && !showFocus) return;

      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        if (showFocus) {
          const { x, y } = activeStage.position;
          const duration = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ? 0 : 180;
          void setCenter(x + NODE_SIZES.tile.width / 2, y + NODE_SIZES.tile.height / 2, { zoom: 0.9, duration });
        } else if (isNarrow) {
          const zoom = 0.82;
          void setViewport({ x: 48, y: canvas.clientHeight / 2 - MAIN_FLOW_CENTER_Y * zoom, zoom });
        } else {
          void fitView(FIT_OPTIONS);
        }
      });
    };
    const observer = new ResizeObserver(resize);
    observer.observe(canvas);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
    };
  }, [activeStage, canvasRef, fitView, setCenter, setViewport]);

  return null;
}

const MODEL_OPTIONS = [
  { id: "fusion", label: "融合训练" },
  { id: "evaluation", label: "回测与验收" },
  { id: "gold-train", label: "黄金联合训练" },
  { id: "gold-status", label: "任务与影子对照" },
] as const;

const VALIDATION_OPTIONS = [
  { id: "fusion-report", label: "E11 样本外验收" },
  { id: "backtest", label: "独立 PIT 回测" },
  { id: "backtest-result", label: "回测结果" },
] as const;

function ExperimentChoices<T extends string>({ options, selected, onSelect }: {
  options: readonly { id: T; label: string }[];
  selected: T;
  onSelect: (option: T) => void;
}) {
  return (
    <div className="research-experiments" role="group" aria-label="节点实验">
      {options.map(({ id, label }) => (
        <button key={id} type="button" aria-pressed={selected === id} onClick={() => onSelect(id)}>{label}</button>
      ))}
    </div>
  );
}

export function ResearchView({ busyAction, backtestResult, onNotify, onRunBacktest }: ResearchViewProps) {
  const [activeNode, setActiveNode] = useState<StageId | null>(null);
  const [fullscreen, setFullscreen] = useState(false);
  const [modelExperiment, setModelExperiment] = useState<(typeof MODEL_OPTIONS)[number]["id"]>("fusion");
  const [validationExperiment, setValidationExperiment] = useState<(typeof VALIDATION_OPTIONS)[number]["id"]>("fusion-report");
  const workspaceRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLDivElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const panelId = useId();
  const titleId = useId();
  const nodes = useMemo<ResearchNode[]>(() => GRAPH_STAGES.map(({ stage, sources, targets }) => {
    const shape = stage.shape ?? "tile";
    const size = NODE_SIZES[shape];
    const { width, height } = NODE_SIZES.tile;
    return {
      id: stage.id,
      type: "research",
      className: `research-stage research-tone-${stage.tone} research-shape-${shape}`,
      position: { x: stage.position.x + (width - size.width) / 2, y: stage.position.y + (height - size.height) / 2 },
      ...size,
      data: { stage, sources, targets, active: activeNode === stage.id, panelId, buttonId: `${panelId}-${stage.id}`, select: setActiveNode },
    };
  }), [activeNode, panelId]);

  const edges = useMemo<ResearchEdge[]>(() => RESEARCH_LINKS.map((link) => {
    const id = `${link.source}-${link.target}`;
    const kind = link.kind ?? "flow";
    const current = activeNode === link.source || activeNode === link.target;
    const colors = EDGE_COLORS[kind];
    const stroke = current ? colors.selected : colors.normal;
    const from = RESEARCH_STAGES.find(({ id }) => id === link.source)?.label;
    const to = RESEARCH_STAGES.find(({ id }) => id === link.target)?.label;
    return {
      id,
      source: link.source,
      target: link.target,
      sourceHandle: link.sourcePosition ?? Position.Right,
      targetHandle: link.targetPosition ?? Position.Left,
      type: "architecture",
      className: current ? "research-edge-active" : undefined,
      data: { via: link.via },
      ariaLabel: `从${from}到${to}`,
      markerEnd: { type: MarkerType.ArrowClosed, color: stroke, width: 12, height: 12 },
      style: { stroke, strokeWidth: current ? 3.2 : 2.05, strokeDasharray: kind === "flow" ? undefined : "7 5", strokeLinecap: "round", strokeLinejoin: "round" },
    };
  }), [activeNode]);

  const active = RESEARCH_STAGES.find(({ id }) => id === activeNode);
  const showModel = activeNode === "K";
  const showValidation = showModel && modelExperiment === "evaluation";
  const pipelineView: PipelineView = showModel && modelExperiment !== "fusion"
    ? showValidation && validationExperiment === "fusion-report" ? "validation" : "hidden"
    : active?.pipeline ?? "hidden";

  useEffect(() => {
    if (activeNode && window.matchMedia?.("(max-width: 1023px)").matches) closeRef.current?.focus();
  }, [activeNode]);

  useEffect(() => {
    if (contentRef.current) contentRef.current.scrollTop = 0;
  }, [activeNode, modelExperiment, validationExperiment]);

  useEffect(() => {
    const syncFullscreen = () => setFullscreen(document.fullscreenElement === workspaceRef.current);
    document.addEventListener("fullscreenchange", syncFullscreen);
    return () => document.removeEventListener("fullscreenchange", syncFullscreen);
  }, []);

  const closePanel = () => {
    setActiveNode(null);
    requestAnimationFrame(() => {
      if (activeNode) document.getElementById(`${panelId}-${activeNode}`)?.focus({ preventScroll: true });
    });
  };

  const toggleFullscreen = async () => {
    const workspace = workspaceRef.current;
    if (!workspace) return;
    try {
      if (document.fullscreenElement === workspace) {
        await document.exitFullscreen();
      } else {
        await workspace.requestFullscreen();
      }
    } catch {
      onNotify("error", "当前无法切换全屏。");
    }
  };

  return (
    <div ref={workspaceRef} className="research-workspace" data-panel-open={Boolean(active)} onKeyDown={(event) => {
      if (event.key === "Escape" && activeNode) closePanel();
    }}>
      <header className="research-workflow-header">
        <div className="research-toolbar-title">
          <span><Workflow size={21} aria-hidden="true" /></span>
          <h1>研究工作台</h1>
        </div>
        <div className="research-toolbar-actions">
          <label className="research-node-picker">
            <span className="sr-only">打开架构节点</span>
            <select value={activeNode ?? ""} onChange={(event) => {
              const stage = RESEARCH_STAGES.find(({ id }) => id === event.target.value);
              setActiveNode(stage?.id ?? null);
            }}>
              <option value="">打开节点</option>
              {RESEARCH_STAGES.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
            </select>
          </label>
          {document.fullscreenEnabled && (
            <button type="button" onClick={() => void toggleFullscreen()} className="research-fullscreen-button">
              {fullscreen ? <Minimize size={16} aria-hidden="true" /> : <Maximize size={16} aria-hidden="true" />}
              {fullscreen ? "退出全屏" : "全屏画布"}
            </button>
          )}
        </div>
      </header>
      <div className="research-workspace-body">
        <section className="research-workflow" aria-label="研究、决策与执行架构">
          <div className="workflow-canvas research-canvas" ref={canvasRef}>
            <ReactFlow
              nodes={nodes}
              edges={edges}
              nodeTypes={NODE_TYPES}
              onNodeClick={(_, node) => setActiveNode(node.data.stage.id)}
              ariaLabelConfig={{
                "controls.ariaLabel": "画布控件",
                "controls.zoomIn.ariaLabel": "放大",
                "controls.zoomOut.ariaLabel": "缩小",
                "controls.fitView.ariaLabel": "适应画布",
              }}
              edgeTypes={EDGE_TYPES}
              nodesDraggable={false}
              nodesConnectable={false}
              nodesFocusable={false}
              edgesFocusable={false}
              elementsSelectable={false}
              zoomOnScroll={false}
              panOnDrag
              minZoom={0.12}
              maxZoom={1.65}
              fitViewOptions={FIT_OPTIONS}
              proOptions={{ hideAttribution: true }}
            >
              <Background id="research-dot-grid" gap={25} size={1.8} color="#7794b055" />
              <ViewportPortal>
                <div className="research-regions" aria-hidden="true">
                  {RESEARCH_REGIONS.map(({ label, tone, x, y, width, height }) => (
                    <div key={label} className={`research-region research-tone-${tone}`} style={{ left: x, top: y, width, height }}>
                      <span>{label}</span>
                    </div>
                  ))}
                </div>
              </ViewportPortal>
              <Controls position="bottom-right" orientation="horizontal" showInteractive={false} fitViewOptions={FIT_OPTIONS} />
              <FitCanvas canvasRef={canvasRef} activeStage={active} />
            </ReactFlow>
          </div>
          <div className="research-legend" aria-label="连线图例">
            <span data-kind="flow">主流程</span>
            <span data-kind="research">研究或因子补充</span>
            <span data-kind="feedback">账本与版本反馈</span>
            <span className="research-pan-hint">拖动画布查看后续节点</span>
            <small className="research-graph-count">{nodes.length} 个节点 <i aria-hidden="true" /> {edges.length} 条连线</small>
          </div>
        </section>
        <section id={panelId} className="research-inspector" aria-labelledby={titleId} data-tone={active?.tone} hidden={!active}>
          {active && (
            <header className="research-inspector-header">
              <span className="research-inspector-icon"><active.icon size={21} aria-hidden="true" /></span>
              <div>
                <p>{active.category}</p>
                <h2 id={titleId}>{active.label}</h2>
              </div>
              <button type="button" ref={closeRef} className="research-inspector-close" onClick={closePanel} aria-label="关闭节点面板">
                <X size={18} aria-hidden="true" />
              </button>
            </header>
          )}
          <div ref={contentRef} className="research-inspector-scroll">
            {active && (
              <div className="research-node-guide">
                <p>{active.description}</p>
                <dl>
                  <div><dt>读取</dt><dd>{active.input}</dd></div>
                  <div><dt>产出</dt><dd>{active.output}</dd></div>
                </dl>
              </div>
            )}
            {showModel && <ExperimentChoices options={MODEL_OPTIONS} selected={modelExperiment} onSelect={setModelExperiment} />}
            {showValidation && <ExperimentChoices options={VALIDATION_OPTIONS} selected={validationExperiment} onSelect={setValidationExperiment} />}
            <div className="research-inspector-content">
              <BackboneFinetunePanel family="timesfm" visible={activeNode === "D"} />
              <BackboneFinetunePanel family="kronos" visible={activeNode === "E"} />
              <GoldUnifiedPanel onNotify={onNotify}
                view={showModel && modelExperiment === "gold-train" ? "train" : showModel && modelExperiment === "gold-status" ? "status" : "hidden"}
              />
              {activeNode === "Q" && <QlibExperimentsPanel />}
              <ModelRegistryPanel onNotify={onNotify} view={pipelineView} />
              <BacktestLab busyAction={busyAction} result={backtestResult} onRunBacktest={onRunBacktest}
                view={showValidation && validationExperiment === "backtest" ? "parameters" : showValidation && validationExperiment === "backtest-result" ? "result" : "hidden"}
              />
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
