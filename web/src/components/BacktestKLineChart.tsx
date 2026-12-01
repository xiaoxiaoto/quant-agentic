import {
  CandlestickSeries,
  ColorType,
  CrosshairMode,
  createChart,
  createSeriesMarkers,
  type SeriesMarker,
  type Time,
  type UTCTimestamp,
} from "lightweight-charts";
import { Maximize2, X } from "lucide-react";
import { memo, useEffect, useMemo, useRef, useState } from "react";
import type { BacktestKLineBar } from "../api/types";

export interface BacktestTradePoint {
  timestamp: string;
  action: "BUY" | "SELL";
  price: number;
  grams: number;
  fee?: number;
  realized_pnl?: number | null;
}

interface NormalizedBar {
  time: UTCTimestamp;
  open: number;
  high: number;
  low: number;
  close: number;
}

interface HoverSummary {
  bar: NormalizedBar;
  trades: BacktestTradePoint[];
}

export interface BacktestKLineChartProps {
  bars: BacktestKLineBar[];
  trades: BacktestTradePoint[];
  interval?: string | null;
  currency?: "CNY" | "USD";
  quantityUnit?: "g" | "oz";
  title?: string;
  height?: number;
  compact?: boolean;
}

export const EMPTY_BARS: BacktestKLineBar[] = [];
export const EMPTY_TRADES: BacktestTradePoint[] = [];

const beijingDay = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
});

const beijingDateTime = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai",
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  hourCycle: "h23",
});

const INTERVAL_LABELS: Record<string, string> = {
  m1: "1分K",
  "1min": "1分K",
  m5: "5分K",
  "5min": "5分K",
  m15: "15分K",
  "15min": "15分K",
  m30: "30分K",
  "30min": "30分K",
  m60: "60分K",
  "1h": "60分K",
  day: "日K",
  "1d": "日K",
  week: "周K",
  month: "月K",
  year: "年K",
};

export function formatIntervalLabel(interval?: string | null): string {
  if (!interval) return "K线";
  const key = interval.trim().toLowerCase();
  return INTERVAL_LABELS[key] ?? interval;
}

export function isIntradayInterval(interval?: string | null): boolean {
  if (!interval) return false;
  const key = interval.trim().toLowerCase();
  return /^(?:m\d+|\d+(?:min|h))$/.test(key);
}

function toSeconds(value: string): UTCTimestamp {
  return Math.floor(Date.parse(value) / 1000) as UTCTimestamp;
}

function formatTime(intraday: boolean, time: Time): string {
  return (intraday ? beijingDateTime : beijingDay).format(Number(time) * 1000);
}

export function normalizeBacktestBars(rawBars: BacktestKLineBar[]): NormalizedBar[] {
  const byTime = new Map<number, NormalizedBar>();
  for (const item of rawBars) {
    const time = toSeconds(item.bar_time);
    if (
      !Number.isFinite(time) ||
      !Number.isFinite(item.open_price) ||
      !Number.isFinite(item.high_price) ||
      !Number.isFinite(item.low_price) ||
      !Number.isFinite(item.close_price)
    ) {
      continue;
    }
    const existing = byTime.get(time);
    if (existing) {
      existing.high = Math.max(existing.high, item.high_price);
      existing.low = Math.min(existing.low, item.low_price);
      existing.close = item.close_price;
    } else {
      byTime.set(time, {
        time,
        open: item.open_price,
        high: item.high_price,
        low: item.low_price,
        close: item.close_price,
      });
    }
  }
  return [...byTime.values()].sort((a, b) => a.time - b.time);
}

function findNearestBarTime(bars: NormalizedBar[], targetSec: number): UTCTimestamp {
  let lo = 0;
  let hi = bars.length - 1;
  if (targetSec <= bars[0].time) return bars[0].time;
  if (targetSec >= bars[hi].time) return bars[hi].time;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (bars[mid].time === targetSec) return bars[mid].time;
    if (bars[mid].time < targetSec) {
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return bars[Math.max(0, hi)].time;
}

/** 股票常用买卖点配色：红买绿卖 */
export const BUY_MARKER_COLOR = "#ef4444";
export const SELL_MARKER_COLOR = "#22c55e";

export function buildTradeMarkers(
  bars: NormalizedBar[],
  trades: BacktestTradePoint[],
): {
  markers: SeriesMarker<Time>[];
  tradesByBarTime: Map<number, BacktestTradePoint[]>;
} {
  const tradesByBarTime = new Map<number, BacktestTradePoint[]>();
  if (bars.length === 0 || trades.length === 0) {
    return { markers: [], tradesByBarTime };
  }

  for (const trade of trades) {
    const sec = toSeconds(trade.timestamp);
    if (!Number.isFinite(sec)) continue;
    const barTime = findNearestBarTime(bars, sec);
    const list = tradesByBarTime.get(barTime);
    if (list) {
      list.push(trade);
    } else {
      tradesByBarTime.set(barTime, [trade]);
    }
  }

  const markers: SeriesMarker<Time>[] = [];
  const sortedTimes = [...tradesByBarTime.keys()].sort((a, b) => a - b);
  for (const barTime of sortedTimes) {
    const list = tradesByBarTime.get(barTime) ?? [];
    const buys = list.filter((t) => t.action === "BUY");
    const sells = list.filter((t) => t.action === "SELL");
    if (buys.length > 0) {
      markers.push({
        time: barTime as UTCTimestamp,
        position: "belowBar",
        shape: "arrowUp",
        color: BUY_MARKER_COLOR,
        text: buys.length > 1 ? `买×${buys.length}` : "买",
      });
    }
    if (sells.length > 0) {
      markers.push({
        time: barTime as UTCTimestamp,
        position: "aboveBar",
        shape: "arrowDown",
        color: SELL_MARKER_COLOR,
        text: sells.length > 1 ? `卖×${sells.length}` : "卖",
      });
    }
  }

  return { markers, tradesByBarTime };
}

const ChartCanvas = memo(function ChartCanvas({
  bars,
  markers,
  tradesByBarTime,
  intraday,
  height,
  onHover,
}: {
  bars: NormalizedBar[];
  markers: SeriesMarker<Time>[];
  tradesByBarTime: Map<number, BacktestTradePoint[]>;
  intraday: boolean;
  height: number;
  onHover: (summary: HoverSummary | null) => void;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const barByTime = useMemo(() => new Map<number, NormalizedBar>(bars.map((b) => [b.time, b])), [bars]);

  useEffect(() => {
    const element = containerRef.current;
    if (!element || bars.length === 0) return;

    const chart = createChart(element, {
      autoSize: true,
      height,
      layout: {
        background: { type: ColorType.Solid, color: "#101722" },
        textColor: "#b6bfcb",
      },
      grid: {
        vertLines: { color: "rgba(255, 255, 255, 0.05)" },
        horzLines: { color: "rgba(255, 255, 255, 0.05)" },
      },
      rightPriceScale: {
        borderColor: "rgba(255, 255, 255, 0.08)",
      },
      timeScale: {
        timeVisible: intraday,
        secondsVisible: false,
        borderColor: "rgba(255, 255, 255, 0.08)",
        tickMarkFormatter: (time: Time) => formatTime(intraday, time),
      },
      localization: {
        timeFormatter: (time: Time) => formatTime(intraday, time),
      },
      crosshair: { mode: CrosshairMode.Normal },
      handleScroll: true,
      handleScale: true,
    });

    const series = chart.addSeries(CandlestickSeries, {
      upColor: "#f47b77",
      downColor: "#51b79a",
      borderVisible: false,
      wickUpColor: "#f47b77",
      wickDownColor: "#51b79a",
    });

    series.setData(bars);
    const markerPlugin = createSeriesMarkers(series, markers);
    chart.timeScale().fitContent();

    // 按 K 线时间戳去重，避免光标在同一根 K 线内像素级移动时高频触发父组件重渲染
    let lastSec: number | null = null;
    chart.subscribeCrosshairMove((param) => {
      if (!param.time) {
        if (lastSec !== null) {
          lastSec = null;
          onHover(null);
        }
        return;
      }
      const sec = Number(param.time);
      if (sec === lastSec) {
        return;
      }
      const bar = barByTime.get(sec);
      if (!bar) {
        if (lastSec !== null) {
          lastSec = null;
          onHover(null);
        }
        return;
      }
      lastSec = sec;
      onHover({ bar, trades: tradesByBarTime.get(sec) ?? [] });
    });

    return () => {
      markerPlugin.detach();
      chart.remove();
    };
  }, [bars, markers, tradesByBarTime, barByTime, intraday, height, onHover]);

  return <div ref={containerRef} style={{ height }} className="w-full" />;
});

export function BacktestKLineChart({
  bars,
  trades,
  interval,
  currency = "CNY",
  quantityUnit = "g",
  title = "回测 K 线与买卖点",
  height = 280,
  compact = false,
}: BacktestKLineChartProps) {
  const [expanded, setExpanded] = useState(false);
  const [hover, setHover] = useState<HoverSummary | null>(null);

  const normalizedBars = useMemo(() => normalizeBacktestBars(bars), [bars]);
  const intraday = useMemo(() => isIntradayInterval(interval), [interval]);
  const intervalLabel = useMemo(() => formatIntervalLabel(interval), [interval]);
  const { markers, tradesByBarTime } = useMemo(
    () => buildTradeMarkers(normalizedBars, trades),
    [normalizedBars, trades],
  );

  const buyCount = useMemo(() => trades.filter((t) => t.action === "BUY").length, [trades]);
  const sellCount = useMemo(() => trades.filter((t) => t.action === "SELL").length, [trades]);

  useEffect(() => {
    setHover(null);
  }, [normalizedBars, trades]);

  useEffect(() => {
    setExpanded(false);
  }, [normalizedBars]);

  useEffect(() => {
    if (!expanded || normalizedBars.length === 0) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setExpanded(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [expanded, normalizedBars.length]);

  if (normalizedBars.length === 0) {
    return (
      <div className="rounded-xl border border-white/[0.06] bg-black/30 p-4 text-center text-xs text-slate-400">
        暂无回测 K 线数据可展示。
      </div>
    );
  }

  const renderHoverBar = () => {
    if (!hover) {
      return (
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
          <span>滚轮缩放 · 拖拽平移 · 悬停查看 K 线与买卖点明细</span>
          <span>共 {normalizedBars.length} 根 {intervalLabel}</span>
        </div>
      );
    }
    return (
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px]">
        <span className="font-mono text-slate-300">{formatTime(intraday, hover.bar.time)}</span>
        <span className="text-slate-400">
          开 <span className="font-mono text-slate-200">{hover.bar.open.toFixed(2)}</span>
        </span>
        <span className="text-slate-400">
          高 <span className="font-mono text-rose-300">{hover.bar.high.toFixed(2)}</span>
        </span>
        <span className="text-slate-400">
          低 <span className="font-mono text-emerald-300">{hover.bar.low.toFixed(2)}</span>
        </span>
        <span className="text-slate-400">
          收 <span className="font-mono text-slate-100">{hover.bar.close.toFixed(2)}</span>
        </span>
        {hover.trades.map((trade, idx) => (
          <span
            key={`${trade.timestamp}-${trade.action}-${idx}`}
            className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[10px] ${
              trade.action === "BUY"
                ? "border border-red-500/40 bg-red-500/15 text-red-300"
                : "border border-green-500/40 bg-green-500/15 text-green-300"
            }`}
          >
            {trade.action === "BUY" ? "买入" : "卖出"} {currency === "USD" ? "$" : "¥"}{trade.price.toFixed(2)} · {trade.grams.toFixed(2)}{quantityUnit}
            {trade.realized_pnl !== undefined && trade.realized_pnl !== null && (
              <span className={trade.realized_pnl >= 0 ? "text-emerald-300" : "text-rose-300"}>
                ({trade.realized_pnl >= 0 ? "+" : ""}¥{trade.realized_pnl.toFixed(2)})
              </span>
            )}
          </span>
        ))}
      </div>
    );
  };

  return (
    <>
      <div className="overflow-hidden rounded-xl border border-white/[0.06] bg-[#101722] p-3">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-semibold text-slate-100">{title}</span>
            <span className="rounded border border-amber-400/30 bg-amber-400/10 px-1.5 py-0.5 text-[10px] font-medium text-amber-200">
              {intervalLabel}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-2.5 text-[11px] text-slate-400">
            <span className="inline-flex items-center gap-1">
              <span className="inline-block size-2 rounded-full bg-red-500" />
              买 {buyCount}
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="inline-block size-2 rounded-full bg-green-500" />
              卖 {sellCount}
            </span>
            <button
              type="button"
              onClick={() => setExpanded(true)}
              title="放大查看 K 线买卖点"
              aria-label="放大查看 K 线买卖点"
              className="inline-flex items-center gap-1 rounded border border-white/10 bg-white/[0.04] px-1.5 py-0.5 text-[10px] text-slate-300 hover:border-amber-300/40 hover:text-amber-200"
            >
              <Maximize2 className="size-3" />
              {!compact && <span>放大</span>}
            </button>
          </div>
        </div>

        <div className="mb-2 min-h-5 border-b border-white/[0.05] pb-1.5">{renderHoverBar()}</div>

        <ChartCanvas
          bars={normalizedBars}
          markers={markers}
          tradesByBarTime={tradesByBarTime}
          intraday={intraday}
          height={height}
          onHover={setHover}
        />
      </div>

      {expanded && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={`${title}（放大视图）`}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
          onClick={() => setExpanded(false)}
        >
          <div
            className="w-full max-w-6xl rounded-2xl border border-white/10 bg-[#101722] p-4 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-3 flex items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-sm font-semibold text-white">{title}</h3>
                <span className="rounded border border-amber-400/30 bg-amber-400/10 px-2 py-0.5 text-xs text-amber-200">
                  {intervalLabel}
                </span>
                <span className="text-xs text-slate-400">
                  买入 {buyCount} 笔 · 卖出 {sellCount} 笔 · 北京时间
                </span>
              </div>
              <button
                type="button"
                onClick={() => setExpanded(false)}
                aria-label="关闭放大视图"
                className="rounded-lg border border-white/10 bg-white/[0.05] p-1.5 text-slate-300 hover:text-white"
              >
                <X className="size-4" />
              </button>
            </div>
            <div className="mb-2 min-h-5 border-b border-white/[0.06] pb-2">{renderHoverBar()}</div>
            <ChartCanvas
              bars={normalizedBars}
              markers={markers}
              tradesByBarTime={tradesByBarTime}
              intraday={intraday}
              height={460}
              onHover={setHover}
            />
          </div>
        </div>
      )}
    </>
  );
}
