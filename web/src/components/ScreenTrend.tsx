import {
  CandlestickSeries,
  ColorType,
  createChart,
  createSeriesMarkers,
  CrosshairMode,
  LineSeries,
  type IChartApi,
  type ISeriesApi,
  type ISeriesMarkersPluginApi,
  type SeriesMarker,
  type Time,
  type UTCTimestamp,
} from "lightweight-charts";
import { memo, useEffect, useId, useMemo, useRef, useState } from "react";
import { ApiError, api } from "../api/client";
import type { JDSimTradeRecord, KLineInterval, TimeSharingPoint } from "../api/types";

const PERIODS = [
  ["intraday", "分时"],
  ["m1", "1分"], ["m5", "5分"], ["m15", "15分"], ["m30", "30分"], ["m60", "60分"],
  ["day", "日K"], ["week", "周K"], ["month", "月K"], ["year", "年K"],
] as const;

const FAST_POLL_MS = 60_000;
const SLOW_POLL_MS = 300_000;
const VISIBILITY_COOLDOWN_MS = 15_000;
const REQUEST_TIMEOUT_MS = 10_000;
const EMPTY_PROBE_TTL_MS = 300_000;
const BEIJING_OFFSET_S = 28_800;
const SECONDS_PER_DAY = 86_400;

type Period = (typeof PERIODS)[number][0];
type Bar = { time: UTCTimestamp; open: number; high: number; low: number; close: number };
type ChartData = { bars: Bar[]; source: string };
type ChartSeriesHandle =
  | { kind: "line"; series: ISeriesApi<"Line"> }
  | { kind: "candlestick"; series: ISeriesApi<"Candlestick"> };

const beijingDay = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai", year: "numeric", month: "2-digit", day: "2-digit",
});
const beijingMinute = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
const beijingDateTime = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai", month: "2-digit", day: "2-digit",
  hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
const beijingTimeWithSeconds = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hourCycle: "h23",
});
const toSeconds = (value: string) => Math.floor(Date.parse(value) / 1000) as UTCTimestamp;
const formatTime = (formatter: Intl.DateTimeFormat, time: Time) => formatter.format(Number(time) * 1000);
const SIM_BUY_MARKER_COLOR = "#ef4444";
const SIM_SELL_MARKER_COLOR = "#22c55e";

export interface SimLinePoint {
  time: UTCTimestamp;
  value: number;
}

export interface SimTradeDetailItem {
  trade: JDSimTradeRecord;
  matchedTime: UTCTimestamp | null;
  missingMarketMinute: boolean;
}

export function toBeijingDateKey(utcSec: number): string {
  const bj = new Date((utcSec + BEIJING_OFFSET_S) * 1000);
  const year = bj.getUTCFullYear();
  const month = String(bj.getUTCMonth() + 1).padStart(2, "0");
  const day = String(bj.getUTCDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

export function toBeijingMinuteKey(utcSec: number): number {
  return Math.floor((utcSec + BEIJING_OFFSET_S) / 60);
}

export function normalizeTimeSharingPoints(rawPoints: TimeSharingPoint[]): {
  points: SimLinePoint[];
  marketDate: string | null;
} {
  const valid = rawPoints
    .map((item) => ({
      time: toSeconds(item.trade_time),
      value: item.last_price,
    }))
    .filter((point) => Number.isFinite(point.time) && Number.isFinite(point.value) && point.value > 0)
    .sort((a, b) => a.time - b.time);

  const dedupedByTime = new Map<number, SimLinePoint>();
  for (const point of valid) {
    dedupedByTime.set(point.time, point);
  }
  const ordered = [...dedupedByTime.values()];
  const last = ordered.at(-1);
  if (!last) {
    return { points: [], marketDate: null };
  }
  const marketDate = toBeijingDateKey(last.time);
  const dayStart =
    Math.floor((last.time + BEIJING_OFFSET_S) / SECONDS_PER_DAY) * SECONDS_PER_DAY - BEIJING_OFFSET_S;
  const dayEnd = dayStart + SECONDS_PER_DAY;
  const dayPoints = ordered.filter((point) => point.time >= dayStart && point.time < dayEnd);
  return { points: dayPoints, marketDate };
}

export function buildSimTradeMarkers(
  points: SimLinePoint[],
  trades: JDSimTradeRecord[],
  marketDate: string | null,
): {
  markers: SeriesMarker<Time>[];
  details: SimTradeDetailItem[];
} {
  const pointTimeByMinute = new Map<number, UTCTimestamp>();
  for (const point of points) {
    pointTimeByMinute.set(toBeijingMinuteKey(point.time), point.time);
  }

  const seenIds = new Set<string>();
  const grouped = new Map<UTCTimestamp, { buys: JDSimTradeRecord[]; sells: JDSimTradeRecord[] }>();
  const details: SimTradeDetailItem[] = [];

  for (const trade of trades) {
    if (!trade.trade_id || seenIds.has(trade.trade_id)) continue;
    seenIds.add(trade.trade_id);
    const tradeSec = toSeconds(trade.executed_at);
    if (!Number.isFinite(tradeSec)) continue;
    if (marketDate && toBeijingDateKey(tradeSec) !== marketDate) continue;

    const matchedTime = pointTimeByMinute.get(toBeijingMinuteKey(tradeSec)) ?? null;
    details.push({
      trade,
      matchedTime,
      missingMarketMinute: matchedTime === null,
    });
    if (matchedTime === null) continue;

    let bucket = grouped.get(matchedTime);
    if (!bucket) {
      bucket = { buys: [], sells: [] };
      grouped.set(matchedTime, bucket);
    }
    if (trade.direction === "BUY") {
      bucket.buys.push(trade);
    } else if (trade.direction === "SELL") {
      bucket.sells.push(trade);
    }
  }

  const markers: SeriesMarker<Time>[] = [];
  const sortedTimes = [...grouped.keys()].sort((a, b) => a - b);
  for (const time of sortedTimes) {
    const bucket = grouped.get(time);
    if (!bucket) continue;
    if (bucket.buys.length > 0) {
      markers.push({
        time,
        position: "belowBar",
        shape: "arrowUp",
        color: SIM_BUY_MARKER_COLOR,
        text: bucket.buys.length > 1 ? `买×${bucket.buys.length}` : "买",
      });
    }
    if (bucket.sells.length > 0) {
      markers.push({
        time,
        position: "aboveBar",
        shape: "arrowDown",
        color: SIM_SELL_MARKER_COLOR,
        text: bucket.sells.length > 1 ? `卖×${bucket.sells.length}` : "卖",
      });
    }
  }

  return { markers, details };
}

function rollUp(records: Bar[], bucket: (time: UTCTimestamp) => UTCTimestamp): Bar[] {
  const bars = new Map<number, Bar>();
  for (const record of records) {
    const time = bucket(record.time);
    const bar = bars.get(time);
    if (bar) {
      bar.high = Math.max(bar.high, record.high);
      bar.low = Math.min(bar.low, record.low);
      bar.close = record.close;
    } else {
      bars.set(time, { ...record, time });
    }
  }
  return [...bars.values()];
}

function normalizeBars(records: Bar[]): Bar[] {
  const valid = records.filter(
    (bar) =>
      Number.isFinite(bar.time) &&
      Number.isFinite(bar.open) &&
      Number.isFinite(bar.high) &&
      Number.isFinite(bar.low) &&
      Number.isFinite(bar.close),
  );
  valid.sort((a, b) => a.time - b.time);
  return rollUp(valid, (time) => time);
}

function getPollIntervalMs(period: Period): number {
  return period === "intraday" || /^m\d/.test(period) ? FAST_POLL_MS : SLOW_POLL_MS;
}

function isEmptyProbeCached(cache: Map<string, number>, key: string, now: number): boolean {
  const expiresAt = cache.get(key);
  if (expiresAt === undefined) return false;
  if (expiresAt <= now) {
    cache.delete(key);
    return false;
  }
  return true;
}

async function loadChart(
  productCode: string,
  period: Period,
  signal: AbortSignal,
  knownEmptyProbes: Map<string, number>,
  bypassEmptyCache: boolean,
): Promise<ChartData> {
  const interval: KLineInterval = period === "intraday" ? "m1" : period;
  const probeKey = `${productCode}:${interval}`;
  const now = Date.now();
  const cachedEmpty = !bypassEmptyCache && isEmptyProbeCached(knownEmptyProbes, probeKey, now);
  const skipCmbcMinuteProbe = productCode === "CMBC-JCJ" && /^m\d/.test(interval) && cachedEmpty;
  const skipYearProbe = period === "year" && cachedEmpty;

  let records = skipCmbcMinuteProbe || skipYearProbe
    ? []
    : await api.getKLines(productCode, interval, signal, period === "intraday" ? 1440 : 240);
  if (records.length === 0 && (period === "year" || (productCode === "CMBC-JCJ" && /^m\d/.test(interval)))) {
    if (knownEmptyProbes.size >= 32) knownEmptyProbes.clear();
    knownEmptyProbes.set(probeKey, now + EMPTY_PROBE_TTL_MS);
  } else if (records.length > 0) {
    knownEmptyProbes.delete(probeKey);
  }
  const yearlyFallback = period === "year" && records.length === 0;
  if (yearlyFallback) records = await api.getKLines(productCode, "month", signal, 5000);
  let bars = normalizeBars(records.map((bar) => ({
    time: toSeconds(bar.bar_time),
    open: bar.open_price, high: bar.high_price, low: bar.low_price, close: bar.close_price,
  })));
  let source = productCode === "WG-XAUUSD" && !["week", "month", "year"].includes(interval)
    ? "合并行情"
    : "京东 K 线";

  if (yearlyFallback) {
    bars = normalizeBars(rollUp(bars, (time) => {
      const year = Number(beijingDay.formatToParts(time * 1000).find(({ type }) => type === "year")?.value);
      return toSeconds(`${year}-01-01T00:00:00+08:00`);
    }));
    source = "京东月 K 聚合";
  } else if (bars.length === 0 && productCode === "CMBC-JCJ" && /^m\d/.test(interval)) {
    const quotes = await api.getQuoteHistory(productCode, signal);
    const ordered = quotes
      .map(([timestamp, price]) => ({ ms: Date.parse(timestamp), price }))
      .filter(({ ms, price }) => Number.isFinite(ms) && Number.isFinite(price))
      .sort((a, b) => a.ms - b.ms)
      .map(({ ms, price }) => ({
        time: Math.floor(ms / 1000) as UTCTimestamp,
        open: price, high: price, low: price, close: price,
      }));
    const seconds = period === "intraday" ? 1 : Number(interval.slice(1)) * 60;
    bars = rollUp(ordered, (time) => (Math.floor(time / seconds) * seconds) as UTCTimestamp);
    source = period === "intraday" ? "民生参考报价" : "民生参考报价聚合";
  } else if (period === "intraday") {
    source += " · 1分钟收盘价";
  }

  const last = bars.at(-1);
  if (period === "intraday" && last) {
    const dayStart =
      Math.floor((last.time + BEIJING_OFFSET_S) / SECONDS_PER_DAY) * SECONDS_PER_DAY - BEIJING_OFFSET_S;
    bars = bars.filter((bar) => bar.time >= dayStart);
  } else {
    bars = bars.slice(-240);
  }
  return { bars, source };
}

export const ScreenTrend = memo(function ScreenTrend({ productCode, title, unit, refreshKey }: {
  productCode: string;
  title: string;
  unit: string;
  refreshKey: number;
}) {
  const titleId = useId();
  const host = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const seriesRef = useRef<ChartSeriesHandle | null>(null);
  const hasDataRef = useRef(false);
  const emptyProbeCacheRef = useRef<Map<string, number>>(new Map());
  const lastRefreshKeyRef = useRef(refreshKey);
  const [period, setPeriod] = useState<Period>("intraday");
  const [result, setResult] = useState<{ productCode: string; period: Period; data?: ChartData; failed: boolean }>();
  const [renderFailed, setRenderFailed] = useState(false);
  const current = result?.productCode === productCode && result?.period === period ? result : undefined;
  const data = current?.data;

  useEffect(() => {
    let disposed = false;
    let activeController: AbortController | null = null;
    let timer: number | undefined;
    let lastSuccessAt = 0;
    const manualRefresh = refreshKey !== lastRefreshKeyRef.current;
    if (manualRefresh) {
      lastRefreshKeyRef.current = refreshKey;
      emptyProbeCacheRef.current.clear();
    }

    function clearScheduled() {
      if (timer !== undefined) {
        window.clearTimeout(timer);
        timer = undefined;
      }
    }

    function scheduleNext(delayMs: number) {
      clearScheduled();
      if (!disposed && !document.hidden) {
        timer = window.setTimeout(() => void load(false), delayMs);
      }
    }

    async function load(bypassEmptyCache: boolean) {
      clearScheduled();
      const previous = activeController;
      activeController = null;
      previous?.abort();

      const controller = new AbortController();
      activeController = controller;
      let timedOut = false;
      const requestTimeout = window.setTimeout(() => {
        timedOut = true;
        controller.abort();
      }, REQUEST_TIMEOUT_MS);
      controller.signal.addEventListener("abort", () => window.clearTimeout(requestTimeout), { once: true });

      try {
        const nextData = await loadChart(
          productCode,
          period,
          controller.signal,
          emptyProbeCacheRef.current,
          bypassEmptyCache,
        );
        if (!disposed && activeController === controller) {
          if (timedOut) {
            setResult((prev) => ({
              productCode,
              period,
              data: prev?.productCode === productCode && prev?.period === period ? prev.data : undefined,
              failed: true,
            }));
          } else if (!controller.signal.aborted) {
            lastSuccessAt = Date.now();
            setResult({ productCode, period, data: nextData, failed: false });
          }
        }
      } catch {
        if (!disposed && activeController === controller) {
          setResult((prev) => ({
            productCode,
            period,
            data: prev?.productCode === productCode && prev?.period === period ? prev.data : undefined,
            failed: true,
          }));
        }
      } finally {
        window.clearTimeout(requestTimeout);
        if (!disposed && activeController === controller && !document.hidden) {
          scheduleNext(getPollIntervalMs(period));
        }
      }
    }

    function onVisibilityChange() {
      if (document.hidden) {
        clearScheduled();
        const inflight = activeController;
        activeController = null;
        inflight?.abort();
      } else if (!disposed) {
        const elapsed = Date.now() - lastSuccessAt;
        if (lastSuccessAt > 0 && elapsed < VISIBILITY_COOLDOWN_MS) {
          scheduleNext(VISIBILITY_COOLDOWN_MS - elapsed);
        } else {
          void load(false);
        }
      }
    }

    document.addEventListener("visibilitychange", onVisibilityChange);
    if (!document.hidden) {
      void load(manualRefresh);
    }
    return () => {
      disposed = true;
      const inflight = activeController;
      activeController = null;
      inflight?.abort();
      clearScheduled();
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [productCode, period, refreshKey]);

  const intraday = period === "intraday";
  const minuteScale = /^m\d/.test(period);

  useEffect(() => {
    const element = host.current;
    if (!element) return;

    const chart = createChart(element, {
      autoSize: true,
      layout: {
        textColor: "#b6bfcb",
        background: { type: ColorType.Solid, color: "#131b27" },
        attributionLogo: true,
      },
      grid: { vertLines: { color: "#263247" }, horzLines: { color: "#27354a" } },
      rightPriceScale: { borderColor: "#2c3a50" },
      timeScale: {
        timeVisible: intraday || minuteScale,
        secondsVisible: false,
        borderColor: "#2c3a50",
        tickMarkFormatter: (time: Time) => formatTime(intraday ? beijingMinute : minuteScale ? beijingDateTime : beijingDay, time),
      },
      localization: { timeFormatter: (time: Time) => formatTime(intraday || minuteScale ? beijingDateTime : beijingDay, time) },
      crosshair: { mode: CrosshairMode.Normal },
      handleScroll: false,
      handleScale: false,
    });
    const handle: ChartSeriesHandle = intraday
      ? { kind: "line", series: chart.addSeries(LineSeries, { color: "#f0d5a0", lineWidth: 2, priceLineVisible: false }) }
      : {
          kind: "candlestick",
          series: chart.addSeries(CandlestickSeries, {
            upColor: "#f47b77", downColor: "#51b79a", borderVisible: false,
            wickUpColor: "#f47b77", wickDownColor: "#51b79a",
          }),
        };
    chartRef.current = chart;
    seriesRef.current = handle;
    hasDataRef.current = false;
    return () => {
      chartRef.current = null;
      seriesRef.current = null;
      hasDataRef.current = false;
      chart.remove();
    };
  }, [intraday, minuteScale]);

  useEffect(() => {
    const chart = chartRef.current;
    const handle = seriesRef.current;
    if (!chart || !handle) return;
    const bars = data?.bars ?? [];
    if (bars.length === 0) {
      setRenderFailed(false);
      if (hasDataRef.current) {
        hasDataRef.current = false;
        try {
          handle.series.setData([]);
        } catch {
          // 忽略图表清空异常
        }
      }
      return;
    }
    try {
      if (handle.kind === "line") {
        handle.series.applyOptions?.({ pointMarkersVisible: bars.length === 1 });
        handle.series.setData(bars.map(({ time, close }) => ({ time, value: close })));
      } else {
        handle.series.setData(bars);
      }
      chart.timeScale().fitContent();
      hasDataRef.current = true;
      setRenderFailed(false);
    } catch {
      hasDataRef.current = false;
      try {
        handle.series.setData([]);
      } catch {
        // 忽略清理旧图时的二次异常
      }
      setRenderFailed(true);
    }
  }, [data, intraday, minuteScale]);

  const latest = data?.bars.at(-1);
  return (
    <section className="surface screen-panel flex min-w-0 flex-col" aria-labelledby={titleId}>
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <h2 id={titleId} className="text-lg font-semibold">{title}</h2>
        <p className="text-xs text-slate-400">{unit} · 北京时间</p>
      </div>
      <div role="group" aria-label={`${title}周期`} className="mt-3 flex flex-wrap gap-1">
        {PERIODS.map(([value, label]) => (
          <button key={value} type="button" aria-pressed={period === value} onClick={() => {
            if (value !== period) {
              setResult(undefined);
              setRenderFailed(false);
              setPeriod(value);
            }
          }} className="min-h-8 rounded border border-transparent px-2 text-xs text-slate-300 hover:bg-white/8 aria-pressed:border-amber-200/30 aria-pressed:bg-amber-200/10 aria-pressed:text-amber-100">
            {label}
          </button>
        ))}
      </div>
      <div className="relative mt-3 min-h-56 flex-1">
        <div ref={host} className="absolute inset-0" aria-hidden="true" />
        {(!latest || renderFailed) && (
          <p role="status" className="absolute inset-0 grid place-items-center bg-[#131b27] p-3 text-center text-sm text-slate-300">
            {renderFailed ? "行情图渲染失败" : current?.failed ? "行情图加载失败" : current ? "该周期暂无行情" : "正在读取行情…"}
          </p>
        )}
      </div>
      {data && latest && !renderFailed && (
        <p className="mt-2 text-xs text-slate-400" role="status">
          {data.source} · {intraday ? "行情日期" : "末根"} {formatTime(minuteScale ? beijingDateTime : beijingDay, latest.time)}
          {current?.failed && <span className="text-amber-200"> · 更新失败，显示上次数据</span>}
        </p>
      )}
    </section>
  );
});

type SimTradesStatus = "idle" | "ok" | "empty" | "incomplete" | "unauthorized" | "failed";

interface SimChartState {
  marketDate: string | null;
  points: SimLinePoint[];
  quoteFailed: boolean;
  quoteLoaded: boolean;
  updatedAt: string | null;
  trades: JDSimTradeRecord[];
  tradesDate: string | null;
  tradesStatus: SimTradesStatus;
  tradesIncompleteReasons: string[];
  tradesSkippedUnrecognized: number;
  tradesStaleFailed: boolean;
  tradesUpdatedAt: string | null;
}

const INITIAL_SIM_CHART_STATE: SimChartState = {
  marketDate: null,
  points: [],
  quoteFailed: false,
  quoteLoaded: false,
  updatedAt: null,
  trades: [],
  tradesDate: null,
  tradesStatus: "idle",
  tradesIncompleteReasons: [],
  tradesSkippedUnrecognized: 0,
  tradesStaleFailed: false,
  tradesUpdatedAt: null,
};

function isUnauthorizedError(err: unknown): boolean {
  if (err instanceof ApiError && err.status === 401) return true;
  if (err instanceof Error && /未授权|登录态已过期|\b401\b/.test(err.message)) return true;
  return false;
}

export const JDSimTimeSharingTrend = memo(function JDSimTimeSharingTrend({
  productCode = "WG-JDAU",
  title = "京东金价指数分时与模拟成交",
  unit = "元/克",
  refreshKey = 0,
}: {
  productCode?: string;
  title?: string;
  unit?: string;
  refreshKey?: number;
}) {
  const titleId = useId();
  const host = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const seriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const markerPluginRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null);
  const hasDataRef = useRef(false);
  const [localRefreshKey, setLocalRefreshKey] = useState(0);
  const [state, setState] = useState<SimChartState>(INITIAL_SIM_CHART_STATE);
  const [renderFailed, setRenderFailed] = useState(false);
  const [markerFailed, setMarkerFailed] = useState(false);

  const effectiveRefreshKey = refreshKey + localRefreshKey;

  useEffect(() => {
    let disposed = false;
    let activeController: AbortController | null = null;
    let timer: number | undefined;
    let lastSuccessAt = 0;

    function clearScheduled() {
      if (timer !== undefined) {
        window.clearTimeout(timer);
        timer = undefined;
      }
    }

    function scheduleNext(delayMs: number) {
      clearScheduled();
      if (!disposed && !document.hidden) {
        timer = window.setTimeout(() => void load(), delayMs);
      }
    }

    async function load() {
      clearScheduled();
      const previous = activeController;
      activeController = null;
      previous?.abort();

      const controller = new AbortController();
      activeController = controller;
      let timedOut = false;
      const requestTimeout = window.setTimeout(() => {
        timedOut = true;
        controller.abort();
      }, REQUEST_TIMEOUT_MS);
      controller.signal.addEventListener("abort", () => window.clearTimeout(requestTimeout), { once: true });

      try {
        const rawPoints = await api.getTimeSharing(productCode, "m1", controller.signal, { limit: 1500 });
        if (disposed || activeController !== controller) return;
        if (timedOut) {
          setState((prev) => ({ ...prev, quoteFailed: true }));
          return;
        }
        if (controller.signal.aborted) return;

        const { points, marketDate } = normalizeTimeSharingPoints(rawPoints);
        const nowIso = new Date().toISOString();
        lastSuccessAt = Date.now();

        if (points.length === 0 || !marketDate) {
          setState({
            ...INITIAL_SIM_CHART_STATE,
            quoteLoaded: true,
            updatedAt: nowIso,
          });
          return;
        }

        // 换日时立即清空上一日模拟成交与标记，避免跨日残留
        setState((prev) => {
          const sameDay = prev.marketDate === marketDate;
          return {
            ...prev,
            marketDate,
            points,
            quoteFailed: false,
            quoteLoaded: true,
            updatedAt: nowIso,
            ...(sameDay
              ? {}
              : {
                  trades: [],
                  tradesDate: null,
                  tradesStatus: "idle",
                  tradesIncompleteReasons: [],
                  tradesSkippedUnrecognized: 0,
                  tradesStaleFailed: false,
                  tradesUpdatedAt: null,
                }),
          };
        });

        try {
          const tradesResp = await api.getJdPaperTrades(marketDate, controller.signal);
          if (disposed || activeController !== controller) return;
          if (timedOut) {
            setState((prev) => {
              if (prev.marketDate !== marketDate) return prev;
              const keepSameDayTrades = prev.tradesDate === marketDate && prev.tradesUpdatedAt !== null;
              return {
                ...prev,
                trades: keepSameDayTrades ? prev.trades : [],
                tradesStatus: keepSameDayTrades ? prev.tradesStatus : "failed",
                tradesStaleFailed: keepSameDayTrades,
              };
            });
            return;
          }
          if (controller.signal.aborted) return;
          if (tradesResp.trade_date !== marketDate) return;

          const tradesUpdatedAt = new Date().toISOString();
          const nextStatus: SimTradesStatus = !tradesResp.is_complete
            ? "incomplete"
            : tradesResp.trades.length === 0
              ? "empty"
              : "ok";
          setState((prev) => {
            if (prev.marketDate !== marketDate) return prev;
            return {
              ...prev,
              trades: tradesResp.trades,
              tradesDate: marketDate,
              tradesStatus: nextStatus,
              tradesIncompleteReasons: tradesResp.incomplete_reasons ?? [],
              tradesSkippedUnrecognized: tradesResp.skipped_unrecognized ?? 0,
              tradesStaleFailed: false,
              tradesUpdatedAt,
            };
          });
        } catch (err) {
          if (disposed || activeController !== controller) return;
          const unauthorized = isUnauthorizedError(err);
          setState((prev) => {
            if (prev.marketDate !== marketDate) return prev;
            if (unauthorized) {
              return {
                ...prev,
                trades: [],
                tradesDate: null,
                tradesStatus: "unauthorized",
                tradesIncompleteReasons: [],
                tradesSkippedUnrecognized: 0,
                tradesStaleFailed: false,
                tradesUpdatedAt: null,
              };
            }
            const keepSameDayTrades = prev.tradesDate === marketDate && prev.tradesUpdatedAt !== null;
            return {
              ...prev,
              trades: keepSameDayTrades ? prev.trades : [],
              tradesStatus: keepSameDayTrades ? prev.tradesStatus : "failed",
              tradesStaleFailed: keepSameDayTrades,
            };
          });
        }
      } catch {
        if (!disposed && activeController === controller) {
          setState((prev) => ({ ...prev, quoteFailed: true }));
        }
      } finally {
        window.clearTimeout(requestTimeout);
        if (!disposed && activeController === controller && !document.hidden) {
          scheduleNext(FAST_POLL_MS);
        }
      }
    }

    function onVisibilityChange() {
      if (document.hidden) {
        clearScheduled();
        const inflight = activeController;
        activeController = null;
        inflight?.abort();
      } else if (!disposed) {
        const elapsed = Date.now() - lastSuccessAt;
        if (lastSuccessAt > 0 && elapsed < VISIBILITY_COOLDOWN_MS) {
          scheduleNext(VISIBILITY_COOLDOWN_MS - elapsed);
        } else {
          void load();
        }
      }
    }

    document.addEventListener("visibilitychange", onVisibilityChange);
    if (!document.hidden) {
      void load();
    }
    return () => {
      disposed = true;
      const inflight = activeController;
      activeController = null;
      inflight?.abort();
      clearScheduled();
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [productCode, effectiveRefreshKey]);

  useEffect(() => {
    const element = host.current;
    if (!element) return;

    const chart = createChart(element, {
      autoSize: true,
      layout: {
        textColor: "#b6bfcb",
        background: { type: ColorType.Solid, color: "#131b27" },
        attributionLogo: true,
      },
      grid: { vertLines: { color: "#263247" }, horzLines: { color: "#27354a" } },
      rightPriceScale: { borderColor: "#2c3a50" },
      timeScale: {
        timeVisible: true,
        secondsVisible: false,
        borderColor: "#2c3a50",
        tickMarkFormatter: (time: Time) => formatTime(beijingMinute, time),
      },
      localization: { timeFormatter: (time: Time) => formatTime(beijingDateTime, time) },
      crosshair: { mode: CrosshairMode.Normal },
      handleScroll: false,
      handleScale: false,
    });
    const series = chart.addSeries(LineSeries, { color: "#f0d5a0", lineWidth: 2, priceLineVisible: false });
    let plugin: ISeriesMarkersPluginApi<Time> | null = null;
    try {
      plugin = createSeriesMarkers(series, []);
      setMarkerFailed(false);
    } catch {
      plugin = null;
      setMarkerFailed(true);
    }

    chartRef.current = chart;
    seriesRef.current = series;
    markerPluginRef.current = plugin;
    hasDataRef.current = false;

    return () => {
      try {
        markerPluginRef.current?.detach();
      } catch {
        // 忽略卸载标记插件时的二次异常
      }
      markerPluginRef.current = null;
      chartRef.current = null;
      seriesRef.current = null;
      hasDataRef.current = false;
      chart.remove();
    };
  }, []);

  const { markers, details } = useMemo(
    () => buildSimTradeMarkers(state.points, state.trades, state.marketDate),
    [state.points, state.trades, state.marketDate],
  );

  useEffect(() => {
    const chart = chartRef.current;
    const series = seriesRef.current;
    const markerPlugin = markerPluginRef.current;
    if (!chart || !series) return;

    if (state.points.length === 0) {
      setRenderFailed(false);
      if (hasDataRef.current) {
        hasDataRef.current = false;
        try {
          series.setData([]);
        } catch {
          // 忽略清空折线时的异常
        }
      }
      if (markerPlugin) {
        try {
          markerPlugin.setMarkers([]);
          setMarkerFailed(false);
        } catch {
          // 忽略清空标记时的异常
        }
      }
      return;
    }

    try {
      series.applyOptions?.({ pointMarkersVisible: state.points.length === 1 });
      series.setData(state.points);
      chart.timeScale().fitContent();
      hasDataRef.current = true;
      setRenderFailed(false);
    } catch {
      hasDataRef.current = false;
      try {
        series.setData([]);
      } catch {
        // 忽略清理旧图时的二次异常
      }
      try {
        markerPlugin?.setMarkers([]);
      } catch {
        // 忽略清理标记时的二次异常
      }
      setRenderFailed(true);
      return;
    }

    if (markerPlugin) {
      try {
        markerPlugin.setMarkers(markers);
        setMarkerFailed(false);
      } catch {
        try {
          markerPlugin.setMarkers([]);
        } catch {
          // 忽略清空失败标记时的二次异常
        }
        setMarkerFailed(true);
      }
    }
  }, [state.points, markers]);

  const latest = state.points.at(-1);
  const buyCount = details.filter((item) => item.trade.direction === "BUY").length;
  const sellCount = details.filter((item) => item.trade.direction === "SELL").length;

  return (
    <section className="surface p-4 sm:p-5" aria-labelledby={titleId}>
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <h2 id={titleId} className="section-heading">{title}</h2>
        <div className="flex items-center gap-2 text-xs text-slate-400">
          <span>{unit} · 北京时间</span>
          <button
            type="button"
            onClick={() => setLocalRefreshKey((value) => value + 1)}
            className="quiet-button min-h-7 px-1.5 text-xs"
          >
            刷新
          </button>
        </div>
      </div>

      <p className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-400">
        <span>折线：京东金价指数参考价（{productCode}）</span>
        <span>箭头：模拟成交时刻（<span className="text-rose-300">↑ 买</span> / <span className="text-emerald-300">↓ 卖</span>）</span>
      </p>

      <div className="relative mt-3 min-h-56">
        <div ref={host} className="absolute inset-0" aria-hidden="true" />
        {(!latest || renderFailed) && (
          <p role="status" className="absolute inset-0 grid place-items-center bg-[#131b27] p-3 text-center text-sm text-slate-300">
            {renderFailed
              ? "行情图渲染失败"
              : state.quoteFailed
                ? "行情图加载失败"
                : state.quoteLoaded
                  ? "暂无分时行情"
                  : "正在读取行情…"}
          </p>
        )}
      </div>

      {latest && !renderFailed && (
        <div className="mt-2.5 space-y-1.5 text-xs">
          <p className="flex flex-wrap items-center gap-x-2 gap-y-1 text-slate-400" role="status">
            <span>京东金价指数分时 · 1分钟参考价</span>
            {state.marketDate && <span>行情日期 {state.marketDate}</span>}
            {state.updatedAt && (
              <span>
                更新于 <time dateTime={state.updatedAt}>{beijingTimeWithSeconds.format(new Date(state.updatedAt))}</time>
              </span>
            )}
            {state.quoteFailed && <span className="text-amber-200">更新失败，显示上次数据</span>}
          </p>

          {markerFailed && (
            <p role="status" className="text-amber-200">
              买卖标记渲染失败，仍可查看指数参考价折线与成交明细
            </p>
          )}

          {state.tradesStatus === "empty" && !state.tradesStaleFailed && (
            <p role="status" className="text-slate-400">当日暂无模拟成交</p>
          )}
          {state.tradesStatus === "unauthorized" && (
            <p role="status" className="text-amber-200">京东账户未授权，暂无法读取模拟成交</p>
          )}
          {state.tradesStatus === "failed" && (
            <p role="status" className="text-amber-200">模拟流水加载失败，仍可查看指数参考价</p>
          )}
          {state.tradesStaleFailed && (
            <p role="status" className="text-amber-200">
              模拟流水更新失败，显示上次数据
              {state.tradesUpdatedAt && (
                <>（更新于 <time dateTime={state.tradesUpdatedAt}>{beijingTimeWithSeconds.format(new Date(state.tradesUpdatedAt))}</time>）</>
              )}
            </p>
          )}
          {state.tradesStatus === "incomplete" && (
            <p role="status" className="text-amber-200">
              模拟流水不完整，部分记录可能缺失
              {state.tradesSkippedUnrecognized > 0 && `（跳过 ${state.tradesSkippedUnrecognized} 条未识别记录）`}
            </p>
          )}
          {(state.tradesStatus === "ok" || (state.tradesStatus === "incomplete" && details.length > 0)) && (
            <p className="text-slate-300">
              当日已确认模拟成交 {details.length} 笔（买入 {buyCount} 笔 · 卖出 {sellCount} 笔）
            </p>
          )}
        </div>
      )}

      {latest && !renderFailed && details.length > 0 && (
        <ul aria-label="当日模拟成交明细" className="mt-3 divide-y divide-white/10 border-t border-white/10 text-xs">
          {details.map(({ trade, missingMarketMinute }) => (
            <li key={trade.trade_id} className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 py-2">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`rounded px-1.5 py-0.5 font-medium ${
                    trade.direction === "BUY"
                      ? "bg-rose-500/15 text-rose-200"
                      : "bg-emerald-500/15 text-emerald-200"
                  }`}
                >
                  {trade.direction === "BUY" ? "买入" : "卖出"}
                </span>
                <time dateTime={trade.executed_at} className="font-mono text-slate-300 tabular-nums">
                  {beijingTimeWithSeconds.format(new Date(trade.executed_at))}
                </time>
                <span className="text-slate-200">{trade.bank_name}</span>
                <span className="text-slate-400">{trade.source_label}</span>
                {missingMarketMinute && (
                  <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-amber-200">该分钟无行情</span>
                )}
              </div>
              <div className="flex flex-wrap items-center gap-x-2.5 text-slate-200 tabular-nums">
                <span>{trade.grams.toFixed(4)} 克</span>
                <span className="text-slate-300">
                  {trade.price !== null ? `¥${trade.price.toFixed(2)}/克` : "成交价未提供"}
                </span>
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
});
