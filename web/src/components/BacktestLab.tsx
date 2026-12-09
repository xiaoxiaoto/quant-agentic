import { ColorType, HistogramSeries, createChart, type Time } from "lightweight-charts";
import { Play } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { BacktestSummary, LightGBMBacktestRequest } from "../api/types";
import { BacktestKLineChart, EMPTY_BARS, EMPTY_TRADES } from "./BacktestKLineChart";
import { parseZonedTimestamp, ZONED_TIMESTAMP_EXAMPLE } from "./researchParameters";

interface BacktestLabProps {
  busyAction: string | null;
  result: BacktestSummary | null;
  onRunBacktest: (params: LightGBMBacktestRequest) => void;
  view?: "all" | "parameters" | "result" | "hidden";
}

const HISTOGRAM_CHART_HEIGHT = 220;

const BACKTEST_TEXT_FIELDS = [
  { key: "product_code", label: "行情品种编码", placeholder: "留空使用默认品种" },
  { key: "start_time", label: "开始时间（带时区）", placeholder: ZONED_TIMESTAMP_EXAMPLE },
  { key: "end_time", label: "结束时间（带时区）", placeholder: ZONED_TIMESTAMP_EXAMPLE },
  { key: "quotes_file", label: "离线行情 JSONL 文件", placeholder: "留空使用行情仓储" },
  { key: "model_dir", label: "模型产物目录", placeholder: "留空使用当前预测器" },
] as const;

const BACKTEST_NUMBER_FIELDS = [
  { key: "initial_cash", label: "初始资金（元）", value: "100000", step: "any", min: 0 },
  { key: "trade_grams", label: "单笔克重", value: "2", step: "any", min: 0 },
  { key: "dca_step_interval", label: "定投步长", value: "5", step: 1, min: 1 },
  { key: "edge_threshold", label: "开仓净收益门槛", value: "", step: "any", placeholder: "留空继承决策引擎策略" },
] as const;

const BACKTEST_FLAGS = [
  { key: "allow_cross_source", label: "允许跨标的或跨来源" },
  { key: "apply_news_risk", label: "启用实时新闻风控" },
] as const;

type LcbGateMode = "inherit" | "enabled" | "disabled";

export function BacktestLab({ busyAction, result, onRunBacktest, view = "all" }: BacktestLabProps) {
  const [fields, setFields] = useState<Record<string, string>>(() => Object.fromEntries([
    ...BACKTEST_TEXT_FIELDS.map(({ key }) => [key, ""]),
    ...BACKTEST_NUMBER_FIELDS.map(({ key, value }) => [key, value]),
  ]));
  const [flags, setFlags] = useState(() => ({
    allow_cross_source: false,
    apply_news_risk: false,
  }));
  const [lcbGateMode, setLcbGateMode] = useState<LcbGateMode>("inherit");
  const [error, setError] = useState<string | null>(null);
  const showForm = view === "all" || view === "parameters";
  const showResult = view === "all" || view === "result";
  const chartContainerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!showResult || !result || !chartContainerRef.current) return;
    const container = chartContainerRef.current;
    const chart = createChart(container, {
      autoSize: true,
      height: HISTOGRAM_CHART_HEIGHT,
      layout: {
        background: { type: ColorType.Solid, color: "#101722" },
        textColor: "#64748b",
      },
      grid: {
        vertLines: { color: "rgba(255, 255, 255, 0.04)" },
        horzLines: { color: "rgba(255, 255, 255, 0.04)" },
      },
      rightPriceScale: {
        borderColor: "rgba(255, 255, 255, 0.06)",
      },
      timeScale: {
        borderColor: "rgba(255, 255, 255, 0.06)",
        visible: false,
      },
    });

    const series = chart.addSeries(HistogramSeries, {
      priceFormat: { type: "percent" },
    });

    const points = [
      { label: "策略", value: result.shadow_report.total_return_pct * 100, color: "#f59e0b" },
      ...result.baseline_report.metrics.map((m, idx) => ({
        label: m.strategy_name,
        value: m.total_return_pct * 100,
        color: idx === 0 ? "#38bdf8" : "#a78bfa",
      })),
    ];

    series.setData(
      points.map((pt, idx) => ({
        time: (1700000000 + idx * 86400) as Time,
        value: Number(pt.value.toFixed(4)),
        color: pt.color,
      }))
    );
    chart.timeScale().fitContent();

    // 隐藏态挂载或隐藏期间窗口缩放会导致初始宽度为 0，恢复可见后需重新适配时间轴
    let rafId: number | null = null;
    let lastWidth = container.clientWidth;
    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined") {
      observer = new ResizeObserver((entries) => {
        const rect = entries[entries.length - 1]?.contentRect;
        if (!rect) return;
        const width = Math.round(rect.width);
        const height = Math.round(rect.height);
        if (width <= 0 || height <= 0) {
          lastWidth = 0;
          if (rafId !== null) {
            cancelAnimationFrame(rafId);
            rafId = null;
          }
          return;
        }
        if (lastWidth > 0 && Math.abs(width - lastWidth) < 2) {
          return;
        }
        lastWidth = width;
        if (rafId !== null) cancelAnimationFrame(rafId);
        rafId = requestAnimationFrame(() => {
          rafId = null;
          chart.timeScale().fitContent();
        });
      });
      observer.observe(container);
    }

    return () => {
      observer?.disconnect();
      if (rafId !== null) cancelAnimationFrame(rafId);
      chart.remove();
    };
  }, [result, showResult]);

  const handleSubmit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (busyAction !== null) return;

    const startTime = fields.start_time.trim();
    const endTime = fields.end_time.trim();
    const start = startTime ? parseZonedTimestamp(startTime) : null;
    const end = endTime ? parseZonedTimestamp(endTime) : null;
    const cash = fields.initial_cash === "" ? undefined : Number(fields.initial_cash);
    const grams = fields.trade_grams === "" ? undefined : Number(fields.trade_grams);
    let validationError = "";
    if ((startTime && start === null) || (endTime && end === null)) {
      validationError = `起止时间须包含时区，例如 ${ZONED_TIMESTAMP_EXAMPLE}。`;
    } else if (start !== null && end !== null && start > end) {
      validationError = "回测开始时间不得晚于结束时间。";
    } else if (cash === 0 || grams === 0) {
      validationError = "初始资金和单笔克重必须大于 0。";
    }

    setError(validationError || null);
    if (validationError) {
      return;
    }

    onRunBacktest({
      product_code: fields.product_code.trim() || undefined,
      start_time: startTime || undefined,
      end_time: endTime || undefined,
      quotes_file: fields.quotes_file.trim() || undefined,
      model_dir: fields.model_dir.trim() || undefined,
      initial_cash: cash,
      trade_grams: grams,
      dca_step_interval: fields.dca_step_interval === "" ? undefined : Number(fields.dca_step_interval),
      edge_threshold: fields.edge_threshold === "" ? undefined : Number(fields.edge_threshold),
      use_lcb_gate: lcbGateMode === "inherit" ? undefined : lcbGateMode === "enabled",
      ...flags,
    });
  };

  return (
    <section className="surface p-4 sm:p-6 relative overflow-hidden" hidden={view === "hidden"}>
      <form onSubmit={handleSubmit} className="space-y-4 text-sm" hidden={!showForm}>
        <h3 className="section-heading">历史 PIT 回测参数</h3>
        <fieldset className="grid gap-3 sm:grid-cols-2">
          <legend className="mb-2 text-xs text-slate-400">行情与模型</legend>
          {BACKTEST_TEXT_FIELDS.map(({ key, label, placeholder }) => (
            <label className="research-field" key={key}>
              {label}
              <input className="field" value={fields[key]} placeholder={placeholder} onChange={(event) => setFields({ ...fields, [key]: event.target.value })} />
            </label>
          ))}
        </fieldset>
        <fieldset className="grid gap-3 sm:grid-cols-2">
          <legend className="mb-2 text-xs text-slate-400">资金与策略</legend>
          {BACKTEST_NUMBER_FIELDS.map(({ key, label, step, ...constraints }) => (
            <label className="research-field" key={key}>
              {label}
              <input
                className="field"
                type="number"
                step={step}
                min={"min" in constraints ? constraints.min : undefined}
                placeholder={"placeholder" in constraints ? constraints.placeholder : undefined}
                value={fields[key]}
                onChange={(event) => setFields({ ...fields, [key]: event.target.value })}
              />
            </label>
          ))}
          <label className="research-field">
            收益置信下界闸门（LCB）
            <select
              className="field"
              value={lcbGateMode}
              onChange={(event) => setLcbGateMode(event.target.value as LcbGateMode)}
            >
              <option value="inherit">继承决策引擎策略（默认）</option>
              <option value="enabled">强制启用</option>
              <option value="disabled">强制关闭</option>
            </select>
          </label>
        </fieldset>
        <fieldset className="flex flex-wrap gap-3 text-xs text-slate-200">
          <legend className="mb-2 text-slate-400">来源与风控</legend>
          {BACKTEST_FLAGS.map(({ key, label }) => (
            <label className="inline-flex items-center gap-1.5" key={key}>
              <input type="checkbox" checked={flags[key]} onChange={(event) => setFlags({ ...flags, [key]: event.target.checked })} />
              {label}
            </label>
          ))}
        </fieldset>
        {error && <p role="alert" className="text-xs text-rose-300">{error}</p>}
        <button type="submit" disabled={busyAction !== null} className="primary-button">
          <Play className="size-3" />
          {busyAction === "backtest" ? "回测中…" : "运行回测"}
        </button>
      </form>

      {showResult && (
        <div className={showForm ? "mt-5" : undefined}>
          {!result ? (
            <div className="empty-state py-12 text-center text-xs text-slate-400">
              设置参数后运行回测。
            </div>
          ) : (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
                <div className="metric-panel p-3.5 sm:p-4">
                  <span className="metric-label">
                    策略收益
                  </span>
                  <div className="mt-2 text-xl font-bold text-amber-300">
                    {(result.shadow_report.total_return_pct * 100).toFixed(2)}%
                  </div>
                </div>

                <div className="metric-panel p-3.5 sm:p-4">
                  <span className="metric-label">
                    最大回撤
                  </span>
                  <div className="mt-2 text-xl font-bold text-rose-300">
                    {(result.shadow_report.max_drawdown_pct * 100).toFixed(2)}%
                  </div>
                </div>

                <div className="metric-panel p-3.5 sm:p-4">
                  <span className="metric-label">
                    夏普比率
                  </span>
                  <div className="mt-2 text-xl font-bold text-slate-100">
                    {result.shadow_report.sharpe_ratio !== null ? result.shadow_report.sharpe_ratio.toFixed(2) : "—"}
                  </div>
                </div>

                <div className="metric-panel p-3.5 sm:p-4">
                  <span className="metric-label">
                    超额收益
                  </span>
                  <div className="mt-2 text-xl font-bold text-cyan-300">
                    {result.excess_return_vs_buy_and_hold !== null
                      ? `${(result.excess_return_vs_buy_and_hold * 100).toFixed(2)}%`
                      : "—"}
                  </div>
                </div>

                <div className="metric-panel p-3.5 sm:p-4">
                  <span className="metric-label">
                    行情 / 交易
                  </span>
                  <div className="mt-2 text-xl font-bold text-slate-200">
                    {result.quote_count} / {result.shadow_report.total_trades}
                  </div>
                </div>
              </div>

              {(result.kline_bars?.length ?? 0) > 0 && (
                <BacktestKLineChart
                  bars={result.kline_bars ?? EMPTY_BARS}
                  trades={result.shadow_report.trades ?? EMPTY_TRADES}
                  interval={result.kline_interval}
                  title={`${result.product_code} 回测 K 线与买卖点`}
                  height={320}
                />
              )}

              <div className="overflow-hidden rounded-xl border border-white/[0.06] bg-black/30 p-3 backdrop-blur-md">
                <div className="mb-2 flex items-center gap-4 px-2 text-[11px] text-slate-400">
                  <span className="inline-flex items-center gap-1.5">
                    <span className="size-2 rounded-full bg-amber-400" />
                    策略
                  </span>
                  {result.baseline_report.metrics.map((m, idx) => (
                    <span key={m.strategy_name} className="inline-flex items-center gap-1.5">
                      <span className={`size-2 rounded-full ${idx === 0 ? "bg-cyan-400" : "bg-violet-400"}`} />
                      {m.strategy_name} ({(m.total_return_pct * 100).toFixed(2)}%)
                    </span>
                  ))}
                </div>
                <div ref={chartContainerRef} style={{ height: HISTOGRAM_CHART_HEIGHT }} className="w-full" />
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
