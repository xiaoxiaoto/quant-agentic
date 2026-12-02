import { AlertCircle, CheckCircle2, ChevronDown, ChevronRight } from "lucide-react";
import { useMemo, useState } from "react";
import type {
  BacktestKLineBar,
  BacktestSummary,
  KronosBacktestReport,
  KronosExportReport,
  KronosPrepareReport,
  KronosTrainReport,
  LightGBMSamplesReport,
  LightGBMTrainReport,
  LightGBMValidateReport,
  QlibBacktestReport,
  QlibExportReport,
  QlibFactorEvaluateReport,
  QlibSignalResponse,
  QlibTrainReport,
  TimesFMBacktestReport,
  TimesFMExportReport,
  TimesFMPrepareReport,
  TimesFMTrainReport,
  WalkForwardFoldReport,
} from "../../api/types";
import { BacktestKLineChart, EMPTY_BARS, EMPTY_TRADES } from "../BacktestKLineChart";
import type { WorkflowNodeRuntime, WorkflowPipelineId } from "./types";

function HeaderWithTip({
  label,
  tip,
  align = "left",
}: {
  label: string;
  tip: string;
  align?: "left" | "center" | "right";
}) {
  const justifyClass = align === "center" ? "justify-center" : align === "right" ? "justify-end" : "justify-start";
  const tipPosClass =
    align === "right" ? "right-0" : align === "center" ? "left-1/2 -translate-x-1/2" : "left-0";
  return (
    <span className={`inline-flex items-center gap-1 whitespace-nowrap ${justifyClass}`}>
      <span>{label}</span>
      <button
        type="button"
        className="group relative inline-flex shrink-0 cursor-help items-center focus:outline-none"
        aria-label={`${label}说明`}
      >
        <AlertCircle className="size-3 text-slate-500 transition-colors group-hover:text-amber-300 group-focus:text-amber-300" />
        <span
          role="tooltip"
          className={`pointer-events-none invisible absolute top-full ${tipPosClass} z-30 mt-1.5 w-48 whitespace-normal rounded-md border border-white/15 bg-[#0b111a]/95 px-2.5 py-1.5 text-left text-[11px] font-normal leading-relaxed text-slate-200 opacity-0 shadow-xl transition-opacity group-hover:visible group-hover:opacity-100 group-focus:visible group-focus:opacity-100`}
        >
          {tip}
        </span>
      </button>
    </span>
  );
}

function FoldsTable({ folds }: { folds: WalkForwardFoldReport[] }) {
  if (folds.length === 0) {
    return <p className="text-xs text-slate-400">暂无有效滚动验证折次。</p>;
  }
  return (
    <div className="overflow-x-auto rounded-lg border border-white/[0.06] bg-[#101722]">
      <table className="data-table w-full text-left text-[11px]">
        <thead className="border-b border-white/[0.06] bg-black/40 text-slate-400">
          <tr>
            <th className="whitespace-nowrap px-2.5 py-1.5">
              <HeaderWithTip label="折" tip="时间滚动样本外验证的折次编号（按时间顺序切分）。" />
            </th>
            <th className="whitespace-nowrap px-2.5 py-1.5">
              <HeaderWithTip label="训练/测试" tip="该折清除跨边界标签后的训练样本数与样本外测试样本数。" />
            </th>
            <th className="whitespace-nowrap px-2.5 py-1.5">
              <HeaderWithTip label="MAE" tip="平均绝对误差，衡量预测净收益率与实际净收益率的平均偏差，越小越好。" />
            </th>
            <th className="whitespace-nowrap px-2.5 py-1.5">
              <HeaderWithTip label="方向率" tip="样本外盈利方向（涨跌）判定正确的比例，越高越好。" />
            </th>
            <th className="whitespace-nowrap px-2.5 py-1.5">
              <HeaderWithTip
                label="LCB覆盖"
                tip="实际净收益不低于预测收益置信下界（LCB）的比例，理想值接近设定置信度。"
                align="right"
              />
            </th>
          </tr>
        </thead>
        <tbody className="divide-y divide-white/[0.04]">
          {folds.map((f) => (
            <tr key={f.fold_index}>
              <td className="px-2.5 py-1.5 text-slate-300">#{f.fold_index}</td>
              <td className="px-2.5 py-1.5 text-slate-300">
                {f.train_count}/{f.test_count}
              </td>
              <td className="px-2.5 py-1.5 text-amber-300">{(f.mae * 100).toFixed(3)}%</td>
              <td className="px-2.5 py-1.5 text-emerald-300">{(f.directional_accuracy * 100).toFixed(1)}%</td>
              <td className="px-2.5 py-1.5 text-cyan-300">{(f.lcb_coverage * 100).toFixed(1)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const MAX_RAW_JSON_PREVIEW_CHARS = 100_000;

export function RawJsonViewer({ data }: { data: unknown }) {
  const [open, setOpen] = useState(false);
  const [showFull, setShowFull] = useState(false);
  const formatted = useMemo(() => (open ? JSON.stringify(data, null, 2) : ""), [open, data]);
  const isTruncated = open && !showFull && formatted.length > MAX_RAW_JSON_PREVIEW_CHARS;
  const preview = isTruncated ? `${formatted.slice(0, MAX_RAW_JSON_PREVIEW_CHARS)}\n...（已截断，完整内容共 ${Math.ceil(formatted.length / 1024)} KB）` : formatted;

  return (
    <div className="rounded-lg border border-white/[0.07] bg-black/30">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between px-3 py-2 text-xs text-slate-400 hover:text-slate-200"
      >
        <span>原始 JSON 输出</span>
        {open ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />}
      </button>
      {open && (
        <div className="border-t border-white/[0.06]">
          <pre className="max-h-60 overflow-auto p-3 font-mono text-[11px] text-slate-300">
            {preview}
          </pre>
          {isTruncated && (
            <div className="flex items-center justify-between border-t border-white/[0.06] px-3 py-1.5 text-[11px] text-slate-400">
              <span>仅展示前 100 KB 以避免界面卡顿</span>
              <button
                type="button"
                onClick={() => setShowFull(true)}
                className="text-amber-300 hover:text-amber-200"
              >
                展开全部
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

interface NodeOutputPanelProps {
  pipeline: WorkflowPipelineId;
  nodeId: string;
  runtime: WorkflowNodeRuntime;
}

export function NodeOutputPanel({ pipeline, nodeId, runtime }: NodeOutputPanelProps) {
  const rawKey = `${pipeline}:${nodeId}`;
  const qlibBacktestReport =
    pipeline === "qlib" && nodeId === "backtest" && !runtime.error && runtime.status !== "running" && runtime.output
      ? (runtime.output as QlibBacktestReport)
      : null;

  const qlibKlineBars = useMemo<BacktestKLineBar[]>(() => {
    if (!qlibBacktestReport) return EMPTY_BARS;
    if (qlibBacktestReport.kline_bars && qlibBacktestReport.kline_bars.length > 0) {
      return qlibBacktestReport.kline_bars;
    }
    return qlibBacktestReport.equity_curve.map((pt) => ({
      bar_time: pt.timestamp,
      open_price: pt.close_price,
      high_price: pt.close_price,
      low_price: pt.close_price,
      close_price: pt.close_price,
    }));
  }, [qlibBacktestReport]);

  if (runtime.error) {
    return (
      <div className="space-y-3">
        <div
          role="alert"
          className="flex items-start gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200"
        >
          <AlertCircle className="mt-0.5 size-4 shrink-0 text-rose-400" />
          <div className="space-y-1">
            <p className="font-semibold">节点执行失败</p>
            <p className="leading-relaxed">{runtime.error}</p>
          </div>
        </div>
      </div>
    );
  }

  if (runtime.status === "running") {
    return (
      <div className="rounded-lg border border-amber-400/25 bg-amber-400/5 px-4 py-10 text-center text-xs text-amber-200">
        节点正在执行中，请稍候...
      </div>
    );
  }

  if (!runtime.output) {
    return (
      <div className="rounded-lg border border-dashed border-white/10 bg-black/20 px-4 py-10 text-center text-xs text-slate-400">
        尚未执行此节点。点击右上角「执行此节点」或在顶部运行整条工作流。
      </div>
    );
  }

  if (pipeline === "kronos") {
    if (nodeId === "prepare") {
      const rep = runtime.output as KronosPrepareReport;
      return (
        <div className="space-y-3 text-xs">
          <div className="grid grid-cols-2 gap-2">
            <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
              <p className="text-slate-400">标的 / 周期</p>
              <p className="mt-0.5 font-semibold text-slate-100">
                {rep.manifest.product_code} · {rep.manifest.freq}
              </p>
            </div>
            <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
              <p className="text-slate-400">K 线根数 / 文件</p>
              <p className="mt-0.5 font-semibold text-amber-300">
                {rep.manifest.total_bars} 根 K 线 · {rep.written_files} 文件
              </p>
            </div>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
            <p className="text-slate-400">各持仓周期有效样本</p>
            <div className="mt-1.5 flex flex-wrap gap-2">
              {Object.entries(rep.manifest.sample_counts).map(([h, cnt]) => (
                <span key={h} className="rounded border border-amber-400/25 bg-amber-400/10 px-2 py-0.5 text-amber-200">
                  {h}: {cnt}
                </span>
              ))}
            </div>
          </div>
          <RawJsonViewer key={rawKey} data={rep} />
        </div>
      );
    }

    if (nodeId === "train") {
      const rep = runtime.output as KronosTrainReport;
      return (
        <div className="space-y-3 text-xs">
          <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
            <p className="text-slate-400">
              实验批次号：<span className="font-mono text-cyan-300">{rep.experiment.run_id}</span>
            </p>
            <p className="mt-1 text-slate-400">
              训练样本数：
              {Object.entries(rep.sample_counts)
                .map(([k, v]) => `${k}=${v}`)
                .join(" / ")}
            </p>
          </div>
          {Object.entries(rep.walk_forward_folds).map(([h, folds]) => (
            <div key={h} className="space-y-1.5">
              <p className="font-semibold text-slate-200">持仓周期 {h}（样本 {rep.sample_counts[h] ?? 0}）</p>
              <FoldsTable folds={folds} />
            </div>
          ))}
          <RawJsonViewer key={rawKey} data={rep} />
        </div>
      );
    }

    if (nodeId === "backtest") {
      const rep = runtime.output as KronosBacktestReport;
      const horizonEntries = Object.entries(rep.horizon_metrics ?? {});
      return (
        <div className="space-y-3 text-xs">
          {rep.backtest_summary && (
            <>
              <p className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5 text-slate-200">
                主流程影子净收益 {(rep.backtest_summary.shadow_report.total_return_pct * 100).toFixed(2)}% · 成交{" "}
                {rep.backtest_summary.shadow_report.total_trades} 笔
              </p>
              {(rep.backtest_summary.kline_bars?.length ?? 0) > 0 && (
                <BacktestKLineChart
                  bars={rep.backtest_summary.kline_bars ?? EMPTY_BARS}
                  trades={rep.backtest_summary.shadow_report.trades ?? EMPTY_TRADES}
                  interval={rep.backtest_summary.kline_interval}
                  title={`${rep.backtest_summary.product_code} 买卖点 K 线`}
                  height={220}
                  compact
                />
              )}
            </>
          )}
          {horizonEntries.length > 0 && (
            <div className="overflow-x-auto rounded-lg border border-white/[0.06] bg-[#101722]">
              <table className="data-table w-full text-left text-[11px]">
                <thead className="border-b border-white/[0.06] bg-black/40 text-slate-400">
                  <tr>
                    <th className="whitespace-nowrap px-2.5 py-1.5">
                      <HeaderWithTip label="周期" tip="预测目标持仓周期。" />
                    </th>
                    <th className="whitespace-nowrap px-2.5 py-1.5">
                      <HeaderWithTip label="MAE" tip="样本外平均绝对误差，越小越准确。" />
                    </th>
                    <th className="whitespace-nowrap px-2.5 py-1.5">
                      <HeaderWithTip
                        label="涨跌方向"
                        tip="原始预测价格涨跌与实际收盘价涨跌一致的比例（剔除交易成本偏移）。"
                      />
                    </th>
                    <th className="whitespace-nowrap px-2.5 py-1.5">
                      <HeaderWithTip
                        label="净盈利命中"
                        tip="校准后预测扣费净收益正负与实际扣费净收益正负一致的比例；若预测恒为负会退化为多数类基准率。"
                      />
                    </th>
                    <th className="whitespace-nowrap px-2.5 py-1.5">
                      <HeaderWithTip
                        label="正预测/正实际"
                        tip="预测扣费净收益为正的占比 / 实际扣费净收益为正的占比，用于识别恒负预测退化。"
                      />
                    </th>
                    <th className="whitespace-nowrap px-2.5 py-1.5">
                      <HeaderWithTip label="IC / RankIC" tip="预测值与真实收益的皮尔逊/斯皮尔曼相关系数。" align="right" />
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.04]">
                  {horizonEntries.map(([h, m]) => (
                    <tr key={h}>
                      <td className="px-2.5 py-1.5 text-slate-200">{h}</td>
                      <td className="px-2.5 py-1.5 text-amber-300">{(m.mae * 100).toFixed(3)}%</td>
                      <td className="px-2.5 py-1.5 text-emerald-300">
                        {m.gross_directional_accuracy != null
                          ? `${(m.gross_directional_accuracy * 100).toFixed(1)}%`
                          : "-"}
                      </td>
                      <td className="px-2.5 py-1.5 text-slate-300">{(m.directional_accuracy * 100).toFixed(1)}%</td>
                      <td className="px-2.5 py-1.5 text-slate-400">
                        {m.positive_pred_rate != null ? `${(m.positive_pred_rate * 100).toFixed(1)}%` : "-"} /{" "}
                        {m.positive_actual_rate != null ? `${(m.positive_actual_rate * 100).toFixed(1)}%` : "-"}
                      </td>
                      <td className="px-2.5 py-1.5 text-cyan-300">
                        {m.ic !== null ? m.ic.toFixed(3) : "-"} / {m.rank_ic !== null ? m.rank_ic.toFixed(3) : "-"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <RawJsonViewer key={rawKey} data={rep} />
        </div>
      );
    }

    const rep = runtime.output as KronosExportReport;
    return (
      <div className="space-y-3 text-xs">
        <div
          className={`flex items-center gap-2 rounded-lg border p-2.5 ${
            rep.verified
              ? "border-emerald-400/30 bg-emerald-500/10 text-emerald-200"
              : "border-rose-400/30 bg-rose-500/10 text-rose-200"
          }`}
        >
          {rep.verified ? <CheckCircle2 className="size-4 shrink-0" /> : <AlertCircle className="size-4 shrink-0" />}
          <span>
            {rep.verified ? "不可变模型包回读自检通过" : "校验未通过"} · {Object.keys(rep.files).length} 个文件
          </span>
        </div>
        <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5 font-mono text-[11px] text-slate-300">
          <p className="break-all">目录: {rep.output_model_dir}</p>
          <p className="mt-1 break-all text-slate-400">校验文件: {rep.checksum_path}</p>
        </div>
        <RawJsonViewer key={rawKey} data={rep} />
      </div>
    );
  }

  if (pipeline === "timesfm") {
    if (nodeId === "prepare") {
      const rep = runtime.output as TimesFMPrepareReport;
      return (
        <div className="space-y-3 text-xs">
          <div className="grid grid-cols-2 gap-2">
            <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
              <p className="text-slate-400">数据集 ID</p>
              <p className="mt-0.5 truncate font-mono text-slate-100">{rep.manifest.dataset_id}</p>
            </div>
            <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
              <p className="text-slate-400">序列条数 / 文件</p>
              <p className="mt-0.5 font-semibold text-amber-300">
                {rep.manifest.total_bars} 条 · {rep.written_files} 文件
              </p>
            </div>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
            <p className="text-slate-400">各持仓周期有效样本</p>
            <div className="mt-1.5 flex flex-wrap gap-2">
              {Object.entries(rep.manifest.sample_counts).map(([h, cnt]) => (
                <span key={h} className="rounded border border-amber-400/25 bg-amber-400/10 px-2 py-0.5 text-amber-200">
                  {h}: {cnt}
                </span>
              ))}
            </div>
          </div>
          <RawJsonViewer key={rawKey} data={rep} />
        </div>
      );
    }

    if (nodeId === "train") {
      const rep = runtime.output as TimesFMTrainReport;
      return (
        <div className="space-y-3 text-xs">
          <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
            <p className="text-slate-400">
              实验批次号：<span className="font-mono text-cyan-300">{rep.experiment.run_id}</span>
            </p>
            <p className="mt-1 text-slate-400">
              暂存目录：<span className="font-mono text-slate-200">{rep.experiment.staging_dir}</span>
            </p>
          </div>
          {Object.entries(rep.walk_forward_folds).map(([h, folds]) => (
            <div key={h} className="space-y-1.5">
              <p className="font-semibold text-slate-200">持仓周期 {h}（样本 {rep.sample_counts[h] ?? 0}）</p>
              <FoldsTable folds={folds} />
            </div>
          ))}
          <RawJsonViewer key={rawKey} data={rep} />
        </div>
      );
    }

    if (nodeId === "backtest") {
      const rep = runtime.output as TimesFMBacktestReport;
      return (
        <div className="space-y-3 text-xs">
          {rep.backtest_summary && (
            <div className="grid grid-cols-2 gap-2">
              <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
                <p className="text-slate-400">策略总收益</p>
                <p
                  className={`mt-0.5 text-sm font-semibold ${
                    rep.backtest_summary.shadow_report.total_return_pct >= 0 ? "text-emerald-300" : "text-rose-300"
                  }`}
                >
                  {(rep.backtest_summary.shadow_report.total_return_pct * 100).toFixed(2)}%
                </p>
              </div>
              <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
                <p className="text-slate-400">最大回撤 / 成交</p>
                <p className="mt-0.5 text-sm font-semibold text-amber-200">
                  {(rep.backtest_summary.shadow_report.max_drawdown_pct * 100).toFixed(2)}% ·{" "}
                  {rep.backtest_summary.shadow_report.total_trades} 笔
                </p>
              </div>
            </div>
          )}
          {rep.backtest_summary && (rep.backtest_summary.kline_bars?.length ?? 0) > 0 && (
            <BacktestKLineChart
              bars={rep.backtest_summary.kline_bars ?? EMPTY_BARS}
              trades={rep.backtest_summary.shadow_report.trades ?? EMPTY_TRADES}
              interval={rep.backtest_summary.kline_interval}
              title={`${rep.backtest_summary.product_code} 买卖点 K 线`}
              height={220}
              compact
            />
          )}
          <div className="overflow-x-auto rounded-lg border border-white/[0.06] bg-[#101722]">
            <table className="data-table w-full text-left text-[11px]">
              <thead className="border-b border-white/[0.06] bg-black/40 text-slate-400">
                <tr>
                  <th className="whitespace-nowrap px-2.5 py-1.5">
                    <HeaderWithTip label="周期" tip="预测目标持仓周期。" />
                  </th>
                  <th className="whitespace-nowrap px-2.5 py-1.5">
                    <HeaderWithTip label="MAE" tip="样本外平均绝对误差，越小越准确。" />
                  </th>
                  <th className="whitespace-nowrap px-2.5 py-1.5">
                    <HeaderWithTip label="方向率" tip="样本外涨跌方向判断正确的比例。" />
                  </th>
                  <th className="whitespace-nowrap px-2.5 py-1.5">
                    <HeaderWithTip label="IC / RankIC" tip="预测值与真实收益的皮尔逊/斯皮尔曼相关系数。" align="right" />
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.04]">
                {Object.entries(rep.horizon_metrics).map(([h, m]) => (
                  <tr key={h}>
                    <td className="px-2.5 py-1.5 text-slate-200">{h}</td>
                    <td className="px-2.5 py-1.5 text-amber-300">{(m.mae * 100).toFixed(3)}%</td>
                    <td className="px-2.5 py-1.5 text-emerald-300">{(m.directional_accuracy * 100).toFixed(1)}%</td>
                    <td className="px-2.5 py-1.5 text-cyan-300">
                      {m.ic !== null ? m.ic.toFixed(3) : "-"} / {m.rank_ic !== null ? m.rank_ic.toFixed(3) : "-"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <RawJsonViewer key={rawKey} data={rep} />
        </div>
      );
    }

    const rep = runtime.output as TimesFMExportReport;
    return (
      <div className="space-y-3 text-xs">
        <div
          className={`flex items-center gap-2 rounded-lg border p-2.5 ${
            rep.verified
              ? "border-emerald-400/30 bg-emerald-500/10 text-emerald-200"
              : "border-rose-400/30 bg-rose-500/10 text-rose-200"
          }`}
        >
          {rep.verified ? <CheckCircle2 className="size-4 shrink-0" /> : <AlertCircle className="size-4 shrink-0" />}
          <span>
            {rep.verified ? "不可变模型包回读自检通过" : "校验未通过"} · {Object.keys(rep.files).length} 个文件
          </span>
        </div>
        <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5 font-mono text-[11px] text-slate-300">
          <p className="truncate">目录: {rep.output_model_dir}</p>
          <p className="mt-1 truncate text-slate-400">校验文件: {rep.checksum_path}</p>
        </div>
        <RawJsonViewer key={rawKey} data={rep} />
      </div>
    );
  }

  if (pipeline === "lightgbm") {
    if (nodeId === "samples") {
      const rep = runtime.output as LightGBMSamplesReport;
      return (
        <div className="space-y-3 text-xs">
          <div className="grid grid-cols-2 gap-2">
            <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
              <p className="text-slate-400">标的代码 / 行情数据源</p>
              <p className="mt-0.5 font-semibold text-slate-100">
                {rep.product_code} ({rep.source_mode})
              </p>
            </div>
            <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
              <p className="text-slate-400">样本导出路径</p>
              <p className="mt-0.5 truncate font-mono text-[11px] text-cyan-300" title={rep.samples_output_path}>
                {rep.samples_output_path}
              </p>
            </div>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
            <p className="text-slate-400">各持仓周期有效 PIT 样本</p>
            <div className="mt-1.5 flex flex-wrap gap-2">
              {Object.entries(rep.sample_counts).map(([h, cnt]) => (
                <span key={h} className="rounded border border-amber-400/25 bg-amber-400/10 px-2 py-0.5 text-amber-200">
                  {h}: {cnt}
                </span>
              ))}
            </div>
          </div>
          <RawJsonViewer key={rawKey} data={rep} />
        </div>
      );
    }

    if (nodeId === "validate") {
      const rep = runtime.output as LightGBMValidateReport;
      return (
        <div className="space-y-3 text-xs">
          <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
            <p className="text-slate-400">
              标的代码：<span className="font-semibold text-slate-100">{rep.product_code}</span> ({rep.source_mode})
            </p>
            {rep.samples_path && (
              <p className="mt-1 truncate font-mono text-[11px] text-cyan-300">样本文件路径：{rep.samples_path}</p>
            )}
          </div>
          {Object.entries(rep.walk_forward_folds).map(([h, folds]) => (
            <div key={h} className="space-y-1.5">
              <p className="font-semibold text-slate-200">持仓周期 {h}（样本 {rep.sample_counts[h] ?? 0}）</p>
              <FoldsTable folds={folds} />
            </div>
          ))}
          <RawJsonViewer key={rawKey} data={rep} />
        </div>
      );
    }

    if (nodeId === "train") {
      const rep = runtime.output as LightGBMTrainReport;
      return (
        <div className="space-y-3 text-xs">
          <div className="flex items-center gap-2 rounded-lg border border-emerald-400/30 bg-emerald-500/10 p-2.5 text-emerald-200">
            <CheckCircle2 className="size-4 shrink-0" />
            <span>LightGBM 回归 + 分类 + 时间校准产物已落盘</span>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5 font-mono text-[11px] text-slate-300">
            <p className="truncate">模型导出目录：{rep.model_output_dir}</p>
            {rep.samples_path && <p className="mt-1 truncate text-slate-400">样本文件路径：{rep.samples_path}</p>}
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
            <p className="text-slate-400">各持仓周期训练样本</p>
            <div className="mt-1.5 flex flex-wrap gap-2">
              {Object.entries(rep.sample_counts).map(([h, cnt]) => (
                <span key={h} className="rounded border border-amber-400/25 bg-amber-400/10 px-2 py-0.5 text-amber-200">
                  {h}: {cnt}
                </span>
              ))}
            </div>
          </div>
          <RawJsonViewer key={rawKey} data={rep} />
        </div>
      );
    }

    const rep = runtime.output as BacktestSummary;
    const s = rep.shadow_report;
    return (
      <div className="space-y-3 text-xs">
        <div className="grid grid-cols-2 gap-2">
          <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
            <p className="text-slate-400">策略总收益</p>
            <p
              className={`mt-0.5 text-sm font-semibold ${
                s.total_return_pct >= 0 ? "text-emerald-300" : "text-rose-300"
              }`}
            >
              {(s.total_return_pct * 100).toFixed(2)}%
            </p>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
            <p className="text-slate-400">最大回撤 / 成交</p>
            <p className="mt-0.5 text-sm font-semibold text-amber-200">
              {(s.max_drawdown_pct * 100).toFixed(2)}% · {s.total_trades} 笔
            </p>
          </div>
        </div>
        {(rep.kline_bars?.length ?? 0) > 0 && (
          <BacktestKLineChart
            bars={rep.kline_bars ?? EMPTY_BARS}
            trades={s.trades ?? EMPTY_TRADES}
            interval={rep.kline_interval}
            title={`${rep.product_code} 买卖点 K 线`}
            height={220}
            compact
          />
        )}
        <RawJsonViewer key={rawKey} data={rep} />
      </div>
    );
  }

  if (nodeId === "export") {
    const rep = runtime.output as QlibExportReport;
    return (
      <div className="space-y-3 text-xs">
        <div className="grid grid-cols-2 gap-2">
          <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
            <p className="text-slate-400">日历时点数</p>
            <p className="mt-0.5 font-semibold text-amber-300">{rep.manifest.calendar_count}</p>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
            <p className="text-slate-400">导出文件数</p>
            <p className="mt-0.5 font-semibold text-cyan-300">{rep.written_files}</p>
          </div>
        </div>
        <p className="truncate font-mono text-[11px] text-slate-400">provider_uri: {rep.manifest.provider_uri}</p>
        <RawJsonViewer key={rawKey} data={rep} />
      </div>
    );
  }

  if (nodeId === "factors") {
    const rep = runtime.output as QlibFactorEvaluateReport;
    return (
      <div className="space-y-3 text-xs">
        <div className="max-h-64 overflow-auto rounded-lg border border-white/[0.06] bg-[#101722]">
          <table className="data-table w-full text-left text-[11px]">
            <thead className="border-b border-white/[0.06] bg-black/40 text-slate-400">
              <tr>
                <th className="whitespace-nowrap px-2.5 py-1.5 text-center">
                  <HeaderWithTip
                    label="因子"
                    tip="参与预测力评估的因子中文名称及对应代码。"
                    align="center"
                  />
                </th>
                <th className="whitespace-nowrap px-2.5 py-1.5">
                  <HeaderWithTip
                    label="IC"
                    tip="信息系数（皮尔逊相关系数），衡量因子值与未来收益率的线性相关性，取值 -1 到 1，绝对值越大预测力越强。"
                  />
                </th>
                <th className="whitespace-nowrap px-2.5 py-1.5">
                  <HeaderWithTip
                    label="RankIC"
                    tip="秩信息系数（斯皮尔曼相关系数），衡量因子排序与未来收益排序的相关性，抗异常值干扰更稳健。"
                    align="center"
                  />
                </th>
                <th className="whitespace-nowrap px-2.5 py-1.5">
                  <HeaderWithTip
                    label="覆盖率"
                    tip="非空有效样本占总样本的比例，过低说明该因子在较多时间点存在数据缺失。"
                    align="right"
                  />
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.04]">
              {rep.metrics.map((m) => (
                <tr key={m.factor_name}>
                  <td className="px-2.5 py-1.5 text-center text-slate-200">
                    {m.description ? (
                      <div className="flex flex-col items-center leading-tight">
                        <span>{m.description}</span>
                        <span className="mt-0.5 font-mono text-[10px] text-slate-400">（{m.factor_name}）</span>
                      </div>
                    ) : (
                      <span className="font-mono">{m.factor_name}</span>
                    )}
                  </td>
                  <td className="px-2.5 py-1.5 text-amber-300">{m.ic !== null ? m.ic.toFixed(4) : "-"}</td>
                  <td className="px-2.5 py-1.5 text-emerald-300">{m.rank_ic !== null ? m.rank_ic.toFixed(4) : "-"}</td>
                  <td className="px-2.5 py-1.5 text-slate-300">{(m.coverage_ratio * 100).toFixed(0)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <RawJsonViewer key={rawKey} data={rep} />
      </div>
    );
  }

  if (nodeId === "train") {
    const rep = runtime.output as QlibTrainReport;
    return (
      <div className="space-y-3 text-xs">
        <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
          <p className="text-slate-400">
            实验批次号：<span className="font-mono text-cyan-300">{rep.experiment.run_id}</span>
          </p>
          {rep.experiment.model_output_dir && (
            <p className="mt-1 truncate text-emerald-300">模型导出目录：{rep.experiment.model_output_dir}</p>
          )}
        </div>
        {Object.entries(rep.walk_forward_folds).map(([h, folds]) => (
          <div key={h} className="space-y-1.5">
            <p className="font-semibold text-slate-200">持仓周期 {h}（样本 {rep.sample_counts[h] ?? 0}）</p>
            <FoldsTable folds={folds} />
          </div>
        ))}
        <RawJsonViewer key={rawKey} data={rep} />
      </div>
    );
  }

  if (nodeId === "backtest") {
    const rep = runtime.output as QlibBacktestReport;
    const s = rep.summary;
    return (
      <div className="space-y-3 text-xs">
        <div className="grid grid-cols-2 gap-2">
          <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
            <p className="text-slate-400">策略累计 / 基准</p>
            <p
              className={`mt-0.5 font-semibold ${s.total_return >= 0 ? "text-emerald-300" : "text-rose-300"}`}
            >
              {(s.total_return * 100).toFixed(2)}% / {(s.benchmark_return * 100).toFixed(2)}%
            </p>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
            <p className="text-slate-400">夏普 / 最大回撤</p>
            <p className="mt-0.5 font-semibold text-amber-300">
              {s.sharpe_ratio.toFixed(2)} / {(s.max_drawdown * 100).toFixed(2)}%
            </p>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
            <p className="text-slate-400">胜率 / 回合数</p>
            <p className="mt-0.5 font-semibold text-cyan-300">
              {(s.win_rate * 100).toFixed(1)}% ({s.round_trip_count})
            </p>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-black/30 p-2.5">
            <p className="text-slate-400">成交 / 费用</p>
            <p className="mt-0.5 font-semibold text-slate-200">
              {s.trade_count} 笔 · {rep.currency === "USD" ? "$" : "¥"}{s.total_fees.toFixed(1)}
            </p>
          </div>
        </div>
        {qlibKlineBars.length > 0 && (
          <BacktestKLineChart
            bars={qlibKlineBars}
            trades={rep.trades ?? EMPTY_TRADES}
            interval={rep.freq}
            currency={rep.currency}
            quantityUnit={rep.quantity_unit}
            title={`${rep.instrument} ${rep.freq.endsWith("min") ? "短线模拟成交" : "买卖点"} K 线`}
            height={220}
            compact
          />
        )}
        <RawJsonViewer key={rawKey} data={rep} />
      </div>
    );
  }

  const rep = runtime.output as QlibSignalResponse;
  return (
    <div className="space-y-3 text-xs">
      <div className="rounded-lg border border-amber-400/30 bg-amber-400/10 p-3">
        <div className="flex items-center justify-between">
          <span className="font-semibold text-amber-200">{rep.signal.instrument} 盘前建议</span>
          <span className="rounded bg-black/50 px-2 py-0.5 font-mono text-sm font-bold text-white">
            {rep.signal.action}
          </span>
        </div>
        <div className="mt-2 grid grid-cols-2 gap-2 text-[11px] text-slate-300">
          <span>预期收益：{(rep.signal.predicted_return * 100).toFixed(3)}%</span>
          <span>胜率：{(rep.signal.win_probability * 100).toFixed(1)}%</span>
          <span>净收益下界：{(rep.signal.net_return_lcb * 100).toFixed(3)}%</span>
          <span>最新收盘：¥{rep.signal.latest_close.toFixed(2)}</span>
        </div>
        {rep.signal.alert_id && (
          <p className="mt-2 text-[11px] text-emerald-300">已推送人工复核提醒：{rep.signal.alert_id}</p>
        )}
      </div>
      <RawJsonViewer key={rawKey} data={rep} />
    </div>
  );
}
