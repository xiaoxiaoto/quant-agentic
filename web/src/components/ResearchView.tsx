import { Database, FlaskConical, Sparkles } from "lucide-react";
import { useState } from "react";
import type { BacktestSummary } from "../api/types";
import { BacktestLab } from "./BacktestLab";
import { GoldUnifiedPanel } from "./GoldUnifiedPanel";
import { ModelRegistryPanel } from "./ModelRegistryPanel";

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
  const [subTab, setSubTab] = useState<"unified" | "registry" | "backtest">("unified");

  return (
    <div className="space-y-6">
      {/* 精简实验室子导航 (SUB NAV HUD) */}
      <div className="segmented-control">
        <button
          type="button"
          onClick={() => setSubTab("unified")}
          aria-pressed={subTab === "unified"}
          className="segment"
        >
          <Sparkles className="size-3.5" />
          黄金联合预测
        </button>
        <button
          type="button"
          onClick={() => setSubTab("registry")}
          aria-pressed={subTab === "registry"}
          className="segment"
        >
          <Database className="size-3.5" />
          模型注册与热切换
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

      <div className={subTab === "unified" ? "" : "hidden"}>
        <GoldUnifiedPanel onNotify={onNotify} />
      </div>
      <div className={subTab === "registry" ? "" : "hidden"}>
        <ModelRegistryPanel onNotify={onNotify} />
      </div>
      <div className={subTab === "backtest" ? "" : "hidden"}>
        <BacktestLab busyAction={busyAction} result={backtestResult} onRunBacktest={onRunBacktest} />
      </div>
    </div>
  );
}
