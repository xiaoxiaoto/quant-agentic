import {
  Background,
  BackgroundVariant,
  Controls,
  MarkerType,
  ReactFlow,
  useReactFlow,
  type Edge,
  type NodeTypes,
  type OnNodeDrag,
  type OnNodesChange,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from "react";
import { WorkflowNodeCard, type WorkflowFlowNode } from "./WorkflowNodeCard";
import {
  extractNodeSummaryChips,
  type WorkflowEdgeDefinition,
  type WorkflowNodeDefinition,
  type WorkflowNodeRuntime,
  type WorkflowCanvasPipelineId,
} from "./types";

interface WorkflowCanvasProps {
  pipeline: WorkflowCanvasPipelineId;
  nodeDefs: WorkflowNodeDefinition[];
  edgeDefs: WorkflowEdgeDefinition[];
  runtimes: Record<string, WorkflowNodeRuntime>;
  selectedNodeId: string;
  busy: boolean;
  onSelectNode: (nodeId: string) => void;
  onRunNode: (nodeId: string) => void;
  onToggleEnabled: (nodeId: string) => void;
}

const NODE_TYPES: NodeTypes = {
  workflowNode: WorkflowNodeCard,
};

const FIT_VIEW_OPTIONS = { padding: 0.16 };
const PRO_OPTIONS = { hideAttribution: true };
// 与 WorkflowNodeCard 的固定宽度 w-[252px] 保持一致，避免受控 nodes 更新时因缺少尺寸被 @xyflow 隐藏
const DEFAULT_NODE_WIDTH = 252;
const DEFAULT_NODE_HEIGHT = 116;

// 监听画布容器尺寸变化并在可见时重新居中适配，避免缩窄窗口或切换子页签后节点移出视口
function WorkflowCanvasViewportSync({
  containerRef,
}: {
  containerRef: RefObject<HTMLDivElement | null>;
}) {
  const { fitView } = useReactFlow();

  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;

    let rafId: number | null = null;
    let lastWidth = el.clientWidth;
    let lastHeight = el.clientHeight;

    const observer = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (!rect) return;
      const width = Math.round(rect.width);
      const height = Math.round(rect.height);
      if (width <= 0 || height <= 0) {
        lastWidth = 0;
        lastHeight = 0;
        return;
      }
      if (Math.abs(width - lastWidth) < 2 && Math.abs(height - lastHeight) < 2) {
        return;
      }
      lastWidth = width;
      lastHeight = height;
      if (rafId !== null) cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        void fitView(FIT_VIEW_OPTIONS);
      });
    });

    observer.observe(el);
    return () => {
      observer.disconnect();
      if (rafId !== null) cancelAnimationFrame(rafId);
    };
  }, [containerRef, fitView]);

  return null;
}

export function WorkflowCanvas({
  pipeline,
  nodeDefs,
  edgeDefs,
  runtimes,
  selectedNodeId,
  busy,
  onSelectNode,
  onRunNode,
  onToggleEnabled,
}: WorkflowCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  // 允许用户在画布内拖拽微调节点位置，切换工作流时恢复默认拓扑坐标
  const [positions, setPositions] = useState<Record<string, { x: number; y: number }>>(() =>
    Object.fromEntries(nodeDefs.map((def) => [def.id, def.position]))
  );
  // 持久化 ReactFlow 实测节点尺寸，防止受控 nodes 重建时 adoptUserNodes 清空 measured 导致节点 visibility: hidden
  const [measuredById, setMeasuredById] = useState<Record<string, { width: number; height: number }>>({});

  const nodes: WorkflowFlowNode[] = useMemo(
    () =>
      nodeDefs.map((def) => {
        const rt = runtimes[def.id];
        const measured = measuredById[def.id];
        return {
          id: def.id,
          type: "workflowNode",
          position: positions[def.id] ?? def.position,
          initialWidth: DEFAULT_NODE_WIDTH,
          initialHeight: DEFAULT_NODE_HEIGHT,
          ...(measured ? { measured } : {}),
          selected: def.id === selectedNodeId,
          deletable: false,
          data: {
            nodeId: def.id,
            title: def.title,
            subtitle: def.subtitle,
            endpoint: def.endpoint,
            icon: def.icon,
            hasInput: def.hasInput,
            hasOutput: def.hasOutput,
            enabled: rt?.enabled ?? true,
            status: rt?.status ?? "idle",
            error: rt?.error ?? null,
            durationMs: rt?.durationMs ?? null,
            chips: extractNodeSummaryChips(pipeline, def.id, rt?.output),
            busy,
            onRunNode,
            onToggleEnabled,
          },
        };
      }),
    [nodeDefs, positions, measuredById, runtimes, selectedNodeId, pipeline, busy, onRunNode, onToggleEnabled]
  );

  const edges: Edge[] = useMemo(
    () =>
      edgeDefs.map((edgeDef) => {
        const srcStatus = runtimes[edgeDef.source]?.status ?? "idle";
        const tgtRuntime = runtimes[edgeDef.target];
        const tgtStatus = tgtRuntime?.status ?? "idle";
        const tgtDisabled = tgtRuntime ? !tgtRuntime.enabled : false;

        const isFlowing = tgtStatus === "running" || (srcStatus === "running" && !tgtDisabled);
        const isCompleted = srcStatus === "success" && tgtStatus === "success";
        const isReady = srcStatus === "success" && !tgtDisabled;

        const stroke = tgtDisabled
          ? "#475569"
          : isFlowing
            ? "#f0d5a0"
            : isCompleted
              ? "#34d399"
              : isReady
                ? "#93c5fd"
                : "#475569";

        return {
          id: edgeDef.id,
          source: edgeDef.source,
          target: edgeDef.target,
          type: "smoothstep",
          animated: isFlowing,
          label: edgeDef.label,
          labelStyle: {
            fill: isFlowing ? "#f0d5a0" : isCompleted ? "#a7f3d0" : "#94a3b8",
            fontSize: 10,
            fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
          },
          labelBgStyle: {
            fill: "#0b1018",
            fillOpacity: 0.9,
          },
          labelBgPadding: [6, 3] as [number, number],
          labelBgBorderRadius: 4,
          style: {
            stroke,
            strokeWidth: isFlowing || isCompleted ? 2.2 : 1.5,
            strokeDasharray: tgtDisabled ? "5 5" : undefined,
          },
          markerEnd: {
            type: MarkerType.ArrowClosed,
            color: stroke,
            width: 16,
            height: 16,
          },
        };
      }),
    [edgeDefs, runtimes]
  );

  const handleNodesChange: OnNodesChange<WorkflowFlowNode> = useCallback(
    (changes) => {
      const nextMeasured: Record<string, { width: number; height: number }> = {};
      const nextPositions: Record<string, { x: number; y: number }> = {};

      for (const def of nodeDefs) {
        for (const change of changes.getForNode(def.id)) {
          if (change.type === "dimensions" && change.dimensions) {
            const { width, height } = change.dimensions;
            if (width > 0 && height > 0) {
              nextMeasured[def.id] = { width, height };
            }
          } else if (change.type === "position" && change.position) {
            nextPositions[def.id] = change.position;
          }
        }
      }

      if (Object.keys(nextMeasured).length > 0) {
        setMeasuredById((prev) => {
          let changed = false;
          const merged = { ...prev };
          for (const [id, dims] of Object.entries(nextMeasured)) {
            const cur = prev[id];
            if (!cur || cur.width !== dims.width || cur.height !== dims.height) {
              merged[id] = dims;
              changed = true;
            }
          }
          return changed ? merged : prev;
        });
      }

      if (Object.keys(nextPositions).length > 0) {
        setPositions((prev) => ({ ...prev, ...nextPositions }));
      }
    },
    [nodeDefs]
  );

  const handleNodeDragStop: OnNodeDrag<WorkflowFlowNode> = useCallback((_event, node) => {
    setPositions((prev) => ({
      ...prev,
      [node.id]: node.position,
    }));
  }, []);

  const handleNodeClick = useCallback(
    (_event: unknown, node: WorkflowFlowNode) => {
      onSelectNode(node.id);
    },
    [onSelectNode]
  );

  return (
    <div
      ref={containerRef}
      className="workflow-canvas relative h-[430px] w-full overflow-hidden rounded-xl border border-white/[0.08] bg-[#0b1018] lg:h-[540px]"
    >
      <ReactFlow
        key={pipeline}
        nodes={nodes}
        edges={edges}
        nodeTypes={NODE_TYPES}
        onNodesChange={handleNodesChange}
        onNodeDragStop={handleNodeDragStop}
        onNodeClick={handleNodeClick}
        deleteKeyCode={null}
        fitView
        fitViewOptions={FIT_VIEW_OPTIONS}
        minZoom={0.25}
        maxZoom={1.5}
        proOptions={PRO_OPTIONS}
      >
        <Background variant={BackgroundVariant.Dots} gap={20} size={1.2} color="#253449" />
        <Controls showInteractive={false} />
        <WorkflowCanvasViewportSync containerRef={containerRef} />
      </ReactFlow>

      <div className="pointer-events-none absolute top-3 left-3 flex items-center gap-2 rounded-lg border border-white/[0.08] bg-[#0b1018]/85 px-2.5 py-1 text-[11px] text-slate-400 backdrop-blur-sm">
        <span>点击节点配置参数与查看输出 · 可拖拽节点与缩放画布</span>
      </div>
    </div>
  );
}
