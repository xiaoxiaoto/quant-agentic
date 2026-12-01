import { FlaskConical, Workflow } from "lucide-react";
import { useState } from "react";
import type { BacktestSummary } from "../api/types";
import { BacktestLab } from "./BacktestLab";
import { ModelWorkflowStudio } from "./workflow/ModelWorkflowStudio";

interface ResearchViewProps {
  busyAction: string | null;
  backtestResult: BacktestSummary | null;
  onNotify: (type: "ok" | "error", text: string) => void;
  onRunBacktest: (params: { initial_cash: number; trade_grams: number; dca_step_interval: number }) => void;
}

export function ResearchView({
  busyAction,
  backtestResult,
  onNotify,
  onRunBacktest,
}: ResearchViewProps) {
  const [subTab, setSubTab] = useState<"backtest" | "workflow">("workflow");

  return (
    <div className="space-y-6">
      {/* 实验室子导航 (SUB NAV HUD) */}
      <div className="segmented-control">
        <button
          type="button"
          onClick={() => setSubTab("workflow")}
          aria-pressed={subTab === "workflow"}
          className="segment"
        >
          <Workflow className="size-3.5" />
          模型工作流
        </button>
        <button
          type="button"
          onClick={() => setSubTab("backtest")}
          aria-pressed={subTab === "backtest"}
          className="segment"
        >
          <FlaskConical className="size-3.5" />
          历史回测
        </button>
      </div>

      <div className={subTab === "backtest" ? "" : "hidden"}>
        <BacktestLab busyAction={busyAction} result={backtestResult} onRunBacktest={onRunBacktest} />
      </div>
      <div className={subTab === "workflow" ? "" : "hidden"}>
        <ModelWorkflowStudio onNotify={onNotify} />
      </div>
    </div>
  );
}
