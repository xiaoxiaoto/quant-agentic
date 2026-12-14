import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import type { KLineBar, KLineInterval, LiveQuoteStatus } from "../api/types";
import type { HeroMarketKey, HoloTimeframe } from "./portalData";
import { formatBjtDateTime, formatBjtMonthDayTime, formatBjtTime } from "./portalTime";

interface PortalHeroProps {
  quoteStatuses: LiveQuoteStatus[];
  lastUpdated: string | null;
}

interface OhlcBar {
  time: string;
  o: number;
  h: number;
  l: number;
  c: number;
  v: number;
  vwap: number;
}

const DIAL_CIRCUMFERENCE = 2 * Math.PI * 44;

const TF_TO_INTERVAL: Record<HoloTimeframe, KLineInterval> = {
  "1m": "m1",
  "5m": "m5",
  "15m": "m15",
  "60m": "m60",
};

const HOLO_META: Record<
  HeroMarketKey,
  {
    name: string;
    symbol: string;
    unit: string;
    productCode: string;
    klineProductCode: string;
    klineSource: string | null | undefined;
    color: string;
    fill: string;
    lat: number;
    lon: number;
  }
> = {
  london: {
    name: "伦敦金",
    symbol: "XAU/USD",
    unit: "USD/oz",
    productCode: "WG-XAUUSD",
    klineProductCode: "WG-XAUUSD",
    klineSource: undefined,
    color: "#8ce7f2",
    fill: "rgba(140,231,242,0.18)",
    lat: 51.5,
    lon: -0.1,
  },
  shanghai: {
    name: "上金所黄金",
    symbol: "SGE Au99.99",
    unit: "CNY/g",
    productCode: "SGE-Au99.99",
    klineProductCode: "SGE-Au99.99",
    klineSource: null,
    color: "#f0be74",
    fill: "rgba(240,190,116,0.18)",
    lat: 31.2,
    lon: 121.5,
  },
  bank: {
    name: "民生积存金",
    symbol: "CMBC-JCJ",
    unit: "CNY/g",
    productCode: "CMBC-JCJ",
    klineProductCode: "WG-JDAU",
    klineSource: "jd_sim_kline",
    color: "#b4b9ff",
    fill: "rgba(180,185,255,0.18)",
    lat: 39.9,
    lon: 116.4,
  },
};

function formatPrice(val: number | null): string {
  if (val === null || !Number.isFinite(val)) return "—";
  return val.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function mapBarsToOhlc(bars: KLineBar[], tf: HoloTimeframe): OhlcBar[] {
  let cumPV = 0;
  let cumV = 0;
  let cumTyp = 0;
  return bars.map((b, idx) => {
    const typ = (b.high_price + b.low_price + b.close_price) / 3;
    const vol = b.volume != null && Number.isFinite(b.volume) && b.volume > 0 ? b.volume : 0;
    cumPV += typ * vol;
    cumV += vol;
    cumTyp += typ;
    return {
      time:
        tf === "60m"
          ? formatBjtMonthDayTime(b.bar_time)
          : formatBjtTime(b.bar_time, { includeSeconds: false }),
      o: b.open_price,
      h: b.high_price,
      l: b.low_price,
      c: b.close_price,
      v: vol,
      vwap: cumV > 0 ? cumPV / cumV : cumTyp / (idx + 1),
    };
  });
}

function latLonToVec3(latDeg: number, lonDeg: number): [number, number, number] {
  const lat = (latDeg * Math.PI) / 180;
  const lon = (lonDeg * Math.PI) / 180;
  return [Math.cos(lat) * Math.sin(lon), Math.sin(lat), Math.cos(lat) * Math.cos(lon)];
}

function projectCity(
  latDeg: number,
  lonDeg: number,
  rotLonRad: number,
  rotLatRad: number
): { x: number; y: number; visible: boolean; depth: number } {
  const [vx, vy, vz] = latLonToVec3(latDeg, lonDeg);
  const cY = Math.cos(-rotLonRad);
  const sY = Math.sin(-rotLonRad);
  const x1 = vx * cY + vz * sY;
  const z1 = -vx * sY + vz * cY;
  const cX = Math.cos(-rotLatRad);
  const sX = Math.sin(-rotLatRad);
  const y2 = vy * cX - z1 * sX;
  const z2 = vy * sX + z1 * cX;
  return { x: 50 + x1 * 48.2, y: 50 - y2 * 48.2, visible: z2 > 0.08, depth: z2 };
}

const COMPACT_PAD = { left: 4, right: 46, top: 8, bottom: 16 };
const FULLSCREEN_PAD = { left: 12, right: 68, top: 16, bottom: 28 };

function drawHoloChart(
  canvas: HTMLCanvasElement,
  params: {
    series: OhlcBar[];
    activeMarket: HeroMarketKey;
    activeTf: HoloTimeframe;
    hoverIdx: number;
    seriesLoading: boolean;
    seriesError: boolean;
    isFullscreen: boolean;
  }
): void {
  const { series, activeMarket, activeTf, hoverIdx, seriesLoading, seriesError, isFullscreen } = params;
  const w = Math.max(120, canvas.clientWidth);
  const h = Math.max(96, canvas.clientHeight);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  if (series.length === 0) {
    ctx.font = `${isFullscreen ? 14 : 11}px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif`;
    ctx.fillStyle = "rgba(165, 200, 215, 0.72)";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(
      seriesLoading ? "正在加载真实行情 K 线…" : seriesError ? "行情 K 线读取失败" : "暂无该周期 K 线数据",
      w / 2,
      h / 2
    );
    return;
  }

  const cfg = HOLO_META[activeMarket];
  const pad = isFullscreen ? FULLSCREEN_PAD : COMPACT_PAD;
  const plotW = Math.max(1, w - pad.left - pad.right);
  const plotH = Math.max(1, h - pad.top - pad.bottom);
  const hasVol = series.some((b) => b.v > 0);
  const volH = hasVol ? Math.max(isFullscreen ? 48 : 18, plotH * 0.22) : 0;
  const priceH = hasVol ? plotH - volH - (isFullscreen ? 12 : 6) : plotH;

  let minP = Infinity;
  let maxP = -Infinity;
  let maxV = 0;
  for (const b of series) {
    if (b.l < minP) minP = b.l;
    if (b.h > maxP) maxP = b.h;
    if (b.v > maxV) maxV = b.v;
  }
  const span = Math.max(maxP - minP, 0.01);
  minP -= span * 0.08;
  maxP += span * 0.08;
  const yOf = (val: number) => pad.top + ((maxP - val) / (maxP - minP)) * priceH;
  const stepW = plotW / series.length;

  const gridCount = isFullscreen ? 4 : 2;
  ctx.strokeStyle = isFullscreen ? "rgba(130, 190, 210, 0.14)" : "rgba(130, 190, 210, 0.12)";
  ctx.lineWidth = 1;
  ctx.font = `${isFullscreen ? 11 : 9}px "SF Mono", Menlo, monospace`;
  ctx.fillStyle = "rgba(165, 200, 215, 0.76)";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  for (let i = 0; i <= gridCount; i++) {
    const y = pad.top + (i / gridCount) * priceH;
    const val = maxP - (i / gridCount) * (maxP - minP);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + plotW, y);
    ctx.stroke();
    ctx.fillText(val.toFixed(isFullscreen ? 2 : 1), pad.left + plotW + (isFullscreen ? 8 : 4), y);
  }

  const volBot = pad.top + plotH;
  if (hasVol && maxV > 0) {
    for (let i = 0; i < series.length; i++) {
      const b = series[i];
      const cx = pad.left + (i + 0.5) * stepW;
      const vh = (b.v / maxV) * volH;
      ctx.fillStyle = b.c >= b.o ? "rgba(91, 224, 181, 0.34)" : "rgba(244, 139, 120, 0.34)";
      const barW = Math.max(isFullscreen ? 4 : 3, stepW * 0.56);
      ctx.fillRect(cx - barW / 2, volBot - vh, barW, vh);
    }
  }

  if (activeTf === "1m") {
    const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + priceH);
    grad.addColorStop(0, cfg.fill);
    grad.addColorStop(1, "rgba(0,0,0,0)");
    ctx.beginPath();
    series.forEach((b, i) => {
      const cx = pad.left + (i + 0.5) * stepW;
      const cy = yOf(b.c);
      if (i === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.lineTo(pad.left + (series.length - 0.5) * stepW, pad.top + priceH);
    ctx.lineTo(pad.left + 0.5 * stepW, pad.top + priceH);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.beginPath();
    series.forEach((b, i) => {
      const cx = pad.left + (i + 0.5) * stepW;
      const cy = yOf(b.c);
      if (i === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.strokeStyle = cfg.color;
    ctx.lineWidth = isFullscreen ? 2 : 1.6;
    ctx.stroke();

    ctx.save();
    ctx.setLineDash(isFullscreen ? [5, 4] : [3, 3]);
    ctx.beginPath();
    series.forEach((b, i) => {
      const cx = pad.left + (i + 0.5) * stepW;
      const cy = yOf(b.vwap);
      if (i === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.strokeStyle = "rgba(240, 190, 116, 0.78)";
    ctx.lineWidth = isFullscreen ? 1.4 : 1;
    ctx.stroke();
    ctx.restore();
  } else {
    const cw = Math.max(3, Math.min(isFullscreen ? 14 : 8, stepW * 0.58));
    for (let i = 0; i < series.length; i++) {
      const b = series[i];
      const cx = pad.left + (i + 0.5) * stepW;
      const up = b.c >= b.o;
      const col = up ? "#5be0b5" : "#f48b78";
      ctx.strokeStyle = col;
      ctx.lineWidth = isFullscreen ? 1.4 : 1;
      ctx.beginPath();
      ctx.moveTo(cx, yOf(b.h));
      ctx.lineTo(cx, yOf(b.l));
      ctx.stroke();
      const top = Math.min(yOf(b.o), yOf(b.c));
      const bh = Math.max(1.5, Math.abs(yOf(b.c) - yOf(b.o)));
      ctx.fillStyle = col;
      ctx.fillRect(cx - cw / 2, top, cw, bh);
    }
    ctx.beginPath();
    series.forEach((_b, i) => {
      const st = Math.max(0, i - 4);
      let sum = 0;
      for (let j = st; j <= i; j++) sum += series[j].c;
      const cx = pad.left + (i + 0.5) * stepW;
      const cy = yOf(sum / (i - st + 1));
      if (i === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.strokeStyle = cfg.color;
    ctx.lineWidth = isFullscreen ? 1.6 : 1.2;
    ctx.stroke();
  }

  ctx.fillStyle = "rgba(155, 190, 206, 0.78)";
  ctx.textBaseline = "top";
  const xTicks: Array<[number, CanvasTextAlign]> = isFullscreen
    ? [
        [0, "left"],
        [Math.floor(series.length * 0.25), "center"],
        [Math.floor(series.length * 0.5), "center"],
        [Math.floor(series.length * 0.75), "center"],
        [series.length - 1, "right"],
      ]
    : [
        [0, "left"],
        [Math.floor(series.length / 2), "center"],
        [series.length - 1, "right"],
      ];
  for (const [idx, align] of xTicks) {
    ctx.textAlign = align;
    ctx.fillText(series[idx].time, pad.left + (idx + 0.5) * stepW, volBot + (isFullscreen ? 8 : 3));
  }

  if (hoverIdx >= 0 && hoverIdx < series.length) {
    const b = series[hoverIdx];
    const cx = pad.left + (hoverIdx + 0.5) * stepW;
    const cy = yOf(b.c);
    ctx.save();
    ctx.setLineDash(isFullscreen ? [4, 3] : [2, 2]);
    ctx.strokeStyle = "rgba(220, 248, 255, 0.48)";
    ctx.beginPath();
    ctx.moveTo(cx, pad.top);
    ctx.lineTo(cx, volBot);
    ctx.moveTo(pad.left, cy);
    ctx.lineTo(pad.left + plotW, cy);
    ctx.stroke();
    ctx.restore();

    if (isFullscreen) {
      const priceLabel = b.c.toFixed(2);
      const tagX = pad.left + plotW + 3;
      const tagW = pad.right - 6;
      const tagH = 20;
      ctx.fillStyle = "#0e2938";
      ctx.strokeStyle = cfg.color;
      ctx.lineWidth = 1;
      ctx.fillRect(tagX, cy - tagH / 2, tagW, tagH);
      ctx.strokeRect(tagX, cy - tagH / 2, tagW, tagH);
      ctx.fillStyle = "#eefcff";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(priceLabel, tagX + 5, cy);
    }
  }
}

export const PortalHero = memo(function PortalHero({ quoteStatuses, lastUpdated }: PortalHeroProps) {
  const [activeMarket, setActiveMarket] = useState<HeroMarketKey>("london");
  const [activeTf, setActiveTf] = useState<HoloTimeframe>("1m");
  const [hoverIdx, setHoverIdx] = useState<number>(-1);
  const [holoPopping, setHoloPopping] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [series, setSeries] = useState<OhlcBar[]>([]);
  const [seriesLoading, setSeriesLoading] = useState(true);
  const [seriesError, setSeriesError] = useState(false);

  const globeCanvasRef = useRef<HTMLCanvasElement>(null);
  const globeBoxRef = useRef<HTMLDivElement>(null);
  const sceneBoxRef = useRef<HTMLDivElement>(null);
  const holoCanvasRef = useRef<HTMLCanvasElement>(null);
  const holoFsCanvasRef = useRef<HTMLCanvasElement>(null);
  const holoWrapRef = useRef<HTMLDivElement>(null);
  const beamPolyRef = useRef<SVGPolygonElement>(null);
  const beamTopRef = useRef<SVGLineElement>(null);
  const beamBotRef = useRef<SVGLineElement>(null);

  const [pinStates, setPinStates] = useState<
    Record<HeroMarketKey, { x: number; y: number; visible: boolean }>
  >({
    london: { x: 50, y: 34, visible: true },
    shanghai: { x: 82, y: 42, visible: true },
    bank: { x: 78, y: 34, visible: true },
  });
  const pinStatesRef = useRef(pinStates);
  const wakeGlobeRef = useRef<((forceBeam?: boolean) => void) | null>(null);

  // 从后端拉取当前选中市场与周期的真实 K 线序列（按周期低频静默刷新，与 10 秒全局轮询解耦）
  useEffect(() => {
    const cfg = HOLO_META[activeMarket];
    const interval = TF_TO_INTERVAL[activeTf];
    const refreshMs = activeTf === "1m" ? 30_000 : 60_000;
    let active = true;
    let hasData = false;
    let currentController: AbortController | null = null;

    const loadSeries = async (silent: boolean) => {
      if (silent && typeof document !== "undefined" && document.hidden) return;
      currentController?.abort();
      const controller = new AbortController();
      currentController = controller;
      if (!silent) {
        setSeriesLoading(true);
        setSeriesError(false);
      }

      try {
        const bars = await api.getKLines(
          cfg.klineProductCode,
          interval,
          controller.signal,
          60,
          cfg.klineSource
        );
        if (!active || controller.signal.aborted) return;
        const mapped = mapBarsToOhlc(bars, activeTf);
        hasData = mapped.length > 0;
        setSeries(mapped);
        setSeriesError(false);
        setSeriesLoading(false);
      } catch {
        if (!active || controller.signal.aborted) return;
        if (!hasData) {
          setSeries([]);
          setSeriesError(true);
        }
        setSeriesLoading(false);
      }
    };

    void loadSeries(false);
    const timer = window.setInterval(() => {
      void loadSeries(true);
    }, refreshMs);

    return () => {
      active = false;
      window.clearInterval(timer);
      currentController?.abort();
    };
  }, [activeMarket, activeTf]);

  // 严格从后端实时行情状态映射三只主仪表盘，缺失时不伪造演示价格
  const liveMarketInfo = useMemo(() => {
    const map = new Map(quoteStatuses.map((s) => [s.product_code, s]));
    const resolve = (key: HeroMarketKey) => {
      const cfg = HOLO_META[key];
      const latest = map.get(cfg.productCode)?.latest;
      if (latest && Number.isFinite(latest.price) && latest.price > 0) {
        const srcTime = formatBjtTime(latest.quote_at, { fallback: "" });
        const stateText =
          latest.quality_state === "STALE"
            ? " · 报价已过期"
            : latest.quality_state === "ANOMALY"
              ? " · 质量异常"
              : latest.quality_state === "GAP"
                ? " · 仅供展示"
                : "";
        return {
          price: latest.price,
          note: `${latest.price_side === "buy" ? "银行买价参考" : "市场参考价"}${stateText} · ${srcTime ? `源时间 ${srcTime} BJT` : "缺源时间"}`,
          isLive: true,
        };
      }
      return { price: null, note: "等待后端实时行情数据", isLive: false };
    };
    return {
      london: resolve("london"),
      shanghai: resolve("shanghai"),
      bank: resolve("bank"),
    };
  }, [quoteStatuses]);

  const isAnyLive =
    liveMarketInfo.london.isLive || liveMarketInfo.shanghai.isLive || liveMarketInfo.bank.isLive;

  const activeDelta = useMemo(() => {
    if (series.length < 2) return null;
    const base = series[0].o;
    const last = series[series.length - 1].c;
    if (!Number.isFinite(base) || base <= 0) return null;
    const pct = ((last - base) / base) * 100;
    return `${pct >= 0 ? "+" : ""}${pct.toFixed(2)}%`;
  }, [series]);

  const activePriceRatio = useMemo(() => {
    if (series.length === 0) return 0.5;
    let lo = Infinity;
    let hi = -Infinity;
    for (const b of series) {
      if (b.l < lo) lo = b.l;
      if (b.h > hi) hi = b.h;
    }
    const span = hi - lo;
    if (span <= 0) return 0.5;
    const cur = liveMarketInfo[activeMarket].price ?? series[series.length - 1].c;
    return Math.max(0.12, Math.min(0.92, (cur - lo) / span));
  }, [series, liveMarketInfo, activeMarket]);

  // 动态更新全息光束连接活跃城市锚点与图表左侧（基于未受入场缩放动画影响的布局盒计算）
  const updateBeam = useCallback(
    (pins: Record<HeroMarketKey, { x: number; y: number; visible: boolean }>, mKey: HeroMarketKey) => {
      const sceneEl = sceneBoxRef.current;
      const globeEl = globeBoxRef.current;
      const wrapEl = holoWrapRef.current;
      const poly = beamPolyRef.current;
      const topL = beamTopRef.current;
      const botL = beamBotRef.current;
      if (!sceneEl || !globeEl || !wrapEl || !poly || !topL || !botL) return;
      const sceneRect = sceneEl.getBoundingClientRect();
      const globeRect = globeEl.getBoundingClientRect();
      const panelRect = wrapEl.getBoundingClientRect();
      const gw = globeEl.offsetWidth > 0 ? globeEl.offsetWidth : globeRect.width;
      const gh = globeEl.offsetHeight > 0 ? globeEl.offsetHeight : globeRect.height;
      const gLeft = globeRect.left + (globeRect.width - gw) / 2;
      const gTop = globeRect.top + (globeRect.height - gh) / 2;
      const pin = pins[mKey];
      const px = gLeft - sceneRect.left + (pin.x / 100) * gw;
      const py = gTop - sceneRect.top + (pin.y / 100) * gh;
      const tx = panelRect.left - sceneRect.left + 2;
      const ty1 = panelRect.top - sceneRect.top + 8;
      const ty2 = Math.max(ty1, panelRect.bottom - sceneRect.top - 8);
      poly.setAttribute("points", `${px.toFixed(1)},${py.toFixed(1)} ${tx.toFixed(1)},${ty1.toFixed(1)} ${tx.toFixed(1)},${ty2.toFixed(1)}`);
      topL.setAttribute("x1", px.toFixed(1));
      topL.setAttribute("y1", py.toFixed(1));
      topL.setAttribute("x2", tx.toFixed(1));
      topL.setAttribute("y2", ty1.toFixed(1));
      botL.setAttribute("x1", px.toFixed(1));
      botL.setAttribute("y1", py.toFixed(1));
      botL.setAttribute("x2", tx.toFixed(1));
      botL.setAttribute("y2", ty2.toFixed(1));
    },
    []
  );

  // WebGL 3D 旋转地球引擎
  const targetRotRef = useRef({
    lon: (HOLO_META.london.lon * Math.PI) / 180,
    lat: (HOLO_META.london.lat * 0.45 * Math.PI) / 180,
  });
  const curRotRef = useRef({
    lon: (HOLO_META.london.lon * Math.PI) / 180,
    lat: (HOLO_META.london.lat * 0.45 * Math.PI) / 180,
  });
  const activeMarketRef = useRef<HeroMarketKey>(activeMarket);
  activeMarketRef.current = activeMarket;

  useEffect(() => {
    const cfg = HOLO_META[activeMarket];
    targetRotRef.current = {
      lon: (cfg.lon * Math.PI) / 180,
      lat: (cfg.lat * 0.45 * Math.PI) / 180,
    };
    wakeGlobeRef.current?.(true);
  }, [activeMarket]);

  useEffect(() => {
    const canvas = globeCanvasRef.current;
    if (!canvas) return;
    const gl = canvas.getContext("webgl", { alpha: true, antialias: true, premultipliedAlpha: true });
    let rafId = 0;
    let alive = true;
    let vs: WebGLShader | null = null;
    let fs: WebGLShader | null = null;
    let prog: WebGLProgram | null = null;
    let buf: WebGLBuffer | null = null;
    let tex: WebGLTexture | null = null;
    let img: HTMLImageElement | null = null;
    let uRotLoc: WebGLUniformLocation | null = null;
    let uReadyLoc: WebGLUniformLocation | null = null;
    let texReady = 0;

    let inViewport = true;
    let docHidden = typeof document !== "undefined" ? document.hidden : false;
    const motionQuery =
      typeof window !== "undefined" && typeof window.matchMedia === "function"
        ? window.matchMedia("(prefers-reduced-motion: reduce)")
        : null;
    let reducedMotion = motionQuery?.matches ?? false;
    let needsRender = true;
    let beamDirty = true;
    let lastBeamMarket: HeroMarketKey | null = null;
    let lastBeamPin: { x: number; y: number; visible: boolean } | null = null;

    const stopLoop = () => {
      if (rafId !== 0) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
    };

    const step = () => {
      rafId = 0;
      if (!alive || !inViewport || docHidden) return;

      const cur = curRotRef.current;
      const tgt = targetRotRef.current;
      let dLon = tgt.lon - cur.lon;
      while (dLon > Math.PI) dLon -= Math.PI * 2;
      while (dLon < -Math.PI) dLon += Math.PI * 2;
      const dLat = tgt.lat - cur.lat;

      // 偏好减弱动效或旋转角已收敛时直接吸附目标角度并停止 rAF 空转
      const converged =
        reducedMotion || (Math.abs(dLon) < 0.0005 && Math.abs(dLat) < 0.0005);
      if (converged) {
        cur.lon = tgt.lon;
        cur.lat = tgt.lat;
      } else {
        cur.lon += dLon * 0.1;
        cur.lat += dLat * 0.1;
      }

      if (gl && prog && uRotLoc && uReadyLoc) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const sz = Math.max(200, Math.round(canvas.clientWidth * dpr));
        if (canvas.width !== sz || canvas.height !== sz) {
          canvas.width = sz;
          canvas.height = sz;
        }
        gl.viewport(0, 0, canvas.width, canvas.height);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.useProgram(prog);
        gl.uniform2f(uRotLoc, cur.lon, cur.lat);
        gl.uniform1f(uReadyLoc, texReady);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }

      const nextPins: Record<HeroMarketKey, { x: number; y: number; visible: boolean }> = {
        london: projectCity(HOLO_META.london.lat, HOLO_META.london.lon, cur.lon, cur.lat),
        shanghai: projectCity(HOLO_META.shanghai.lat, HOLO_META.shanghai.lon, cur.lon, cur.lat),
        bank: projectCity(HOLO_META.bank.lat, HOLO_META.bank.lon, cur.lon, cur.lat),
      };

      const prevPins = pinStatesRef.current;
      const pinsChanged = (["london", "shanghai", "bank"] as const).some((k) => {
        const a = prevPins[k];
        const b = nextPins[k];
        return (
          Math.abs(a.x - b.x) > 0.15 ||
          Math.abs(a.y - b.y) > 0.15 ||
          a.visible !== b.visible
        );
      });
      if (pinsChanged) {
        pinStatesRef.current = nextPins;
        setPinStates(nextPins);
      }

      // 仅在活跃锚点位置/可见性变化、切换市场或布局变更时更新光束，避免每帧触发回流
      const curMarket = activeMarketRef.current;
      const curPin = nextPins[curMarket];
      const activePinMoved =
        !lastBeamPin ||
        Math.abs(lastBeamPin.x - curPin.x) > 0.05 ||
        Math.abs(lastBeamPin.y - curPin.y) > 0.05 ||
        lastBeamPin.visible !== curPin.visible;
      if (beamDirty || lastBeamMarket !== curMarket || activePinMoved) {
        updateBeam(nextPins, curMarket);
        beamDirty = false;
        lastBeamMarket = curMarket;
        lastBeamPin = curPin;
      }

      needsRender = !converged;
      if (!converged) {
        rafId = requestAnimationFrame(step);
      }
    };

    const scheduleRender = (forceBeam = false) => {
      if (!alive) return;
      needsRender = true;
      if (forceBeam) beamDirty = true;
      if (rafId !== 0 || !inViewport || docHidden) return;
      rafId = requestAnimationFrame(step);
    };

    wakeGlobeRef.current = scheduleRender;

    if (gl) {
      const vsSrc = `attribute vec2 p; varying vec2 v; void main(){ v=p; gl_Position=vec4(p,0.,1.); }`;
      const fsSrc = `precision highp float;
        varying vec2 v;
        uniform sampler2D uTex;
        uniform vec2 uRot;
        uniform float uReady;
        const float PI = 3.14159265359;
        void main(){
          float r2 = dot(v, v);
          if(r2 > 1.0) discard;
          float z = sqrt(1.0 - r2);
          vec3 n = vec3(v.x, v.y, z);
          float edgeAA = smoothstep(1.0, 0.982, sqrt(r2));
          float cX = cos(uRot.y), sX = sin(uRot.y);
          vec3 p1 = vec3(n.x, n.y * cX - n.z * sX, n.y * sX + n.z * cX);
          float cY = cos(uRot.x), sY = sin(uRot.x);
          vec3 p2 = vec3(p1.x * cY + p1.z * sY, p1.y, -p1.x * sY + p1.z * cY);
          float lon = atan(p2.x, p2.z);
          float lat = asin(clamp(p2.y, -1.0, 1.0));
          vec2 uv = vec2(lon / (2.0 * PI) + 0.5, 0.5 - lat / PI);
          vec3 tex = uReady > 0.5 ? texture2D(uTex, uv).rgb : vec3(0.08, 0.22, 0.30);
          float lum = dot(tex, vec3(0.299, 0.587, 0.114));
          tex = mix(vec3(lum) * vec3(0.76, 0.92, 1.0), tex, 0.85);
          vec3 L = normalize(vec3(-0.36, 0.54, 0.76));
          float diff = max(dot(n, L), 0.0);
          float shade = 0.26 + 0.88 * pow(diff, 0.85);
          float fres = pow(1.0 - z, 3.0);
          vec3 rim = vec3(0.32, 0.86, 0.98) * fres * 0.95;
          vec3 col = tex * shade + rim;
          float a = edgeAA;
          gl_FragColor = vec4(col * a, a);
        }`;
      const compile = (type: number, src: string) => {
        const sh = gl.createShader(type);
        if (!sh) return null;
        gl.shaderSource(sh, src);
        gl.compileShader(sh);
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
          gl.deleteShader(sh);
          return null;
        }
        return sh;
      };
      vs = compile(gl.VERTEX_SHADER, vsSrc);
      fs = compile(gl.FRAGMENT_SHADER, fsSrc);
      if (vs && fs) {
        prog = gl.createProgram();
        if (prog) {
          gl.attachShader(prog, vs);
          gl.attachShader(prog, fs);
          gl.linkProgram(prog);
          buf = gl.createBuffer();
          gl.bindBuffer(gl.ARRAY_BUFFER, buf);
          gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
          const loc = gl.getAttribLocation(prog, "p");
          gl.enableVertexAttribArray(loc);
          gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
          uRotLoc = gl.getUniformLocation(prog, "uRot");
          uReadyLoc = gl.getUniformLocation(prog, "uReady");
          tex = gl.createTexture();
          gl.bindTexture(gl.TEXTURE_2D, tex);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
          img = new Image();
          img.onload = () => {
            if (!alive || !tex || !img) return;
            gl.bindTexture(gl.TEXTURE_2D, tex);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
            texReady = 1;
            scheduleRender();
          };
          img.src = "/earth-blue-marble.jpg";
        }
      }
    }

    // 监听视口可见性、页面前后台切换与减弱动效偏好，暂停不可见或静止帧
    let observer: IntersectionObserver | null = null;
    const observeTarget = sceneBoxRef.current ?? canvas;
    if (typeof IntersectionObserver !== "undefined" && observeTarget) {
      observer = new IntersectionObserver((entries) => {
        const visible = entries.some((entry) => entry.isIntersecting);
        inViewport = visible;
        if (!visible) {
          stopLoop();
        } else if (needsRender) {
          scheduleRender();
        }
      });
      observer.observe(observeTarget);
    }

    const onVisibilityChange = () => {
      docHidden = document.hidden;
      if (docHidden) {
        stopLoop();
      } else if (needsRender) {
        scheduleRender();
      }
    };
    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", onVisibilityChange);
    }

    const onMotionChange = (e: MediaQueryListEvent) => {
      reducedMotion = e.matches;
      if (reducedMotion && needsRender) {
        scheduleRender();
      }
    };
    motionQuery?.addEventListener?.("change", onMotionChange);

    scheduleRender(true);

    return () => {
      alive = false;
      stopLoop();
      wakeGlobeRef.current = null;
      observer?.disconnect();
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", onVisibilityChange);
      }
      motionQuery?.removeEventListener?.("change", onMotionChange);
      if (img) {
        img.onload = null;
        img.onerror = null;
      }
      if (gl) {
        if (tex) gl.deleteTexture(tex);
        if (buf) gl.deleteBuffer(buf);
        if (prog) gl.deleteProgram(prog);
        if (vs) gl.deleteShader(vs);
        if (fs) gl.deleteShader(fs);
      }
    };
  }, [updateBeam]);

  // 绘制 HiDPI 真实分时 / K 线图（同时支持悬浮小窗与全屏视图）
  const drawHolo = useCallback(() => {
    const common = {
      series,
      activeMarket,
      activeTf,
      hoverIdx,
      seriesLoading,
      seriesError,
    };
    if (holoCanvasRef.current) {
      drawHoloChart(holoCanvasRef.current, { ...common, isFullscreen: false });
    }
    if (isFullscreen && holoFsCanvasRef.current) {
      drawHoloChart(holoFsCanvasRef.current, { ...common, isFullscreen: true });
    }
  }, [activeMarket, activeTf, hoverIdx, isFullscreen, series, seriesLoading, seriesError]);

  useEffect(() => {
    drawHolo();
    const syncBeam = () => {
      if (wakeGlobeRef.current) {
        wakeGlobeRef.current(true);
      } else {
        updateBeam(pinStatesRef.current, activeMarketRef.current);
      }
    };
    const onResize = () => {
      drawHolo();
      syncBeam();
    };
    window.addEventListener("resize", onResize);
    let resizeObserver: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined") {
      resizeObserver = new ResizeObserver(syncBeam);
      if (holoWrapRef.current) resizeObserver.observe(holoWrapRef.current);
      if (sceneBoxRef.current) resizeObserver.observe(sceneBoxRef.current);
    }
    return () => {
      window.removeEventListener("resize", onResize);
      resizeObserver?.disconnect();
    };
  }, [drawHolo, updateBeam]);

  // 全屏视图支持 Escape 退出与背景滚动锁定，并在容器尺寸变化时重绘
  useEffect(() => {
    if (!isFullscreen) return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setIsFullscreen(false);
        setHoverIdx(-1);
      }
    };
    window.addEventListener("keydown", onKeyDown);

    const rafId = requestAnimationFrame(() => drawHolo());
    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined" && holoFsCanvasRef.current) {
      observer = new ResizeObserver(() => drawHolo());
      observer.observe(holoFsCanvasRef.current);
    }

    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener("keydown", onKeyDown);
      cancelAnimationFrame(rafId);
      observer?.disconnect();
    };
  }, [isFullscreen, drawHolo]);

  const handlePointerMoveOnCanvas = useCallback(
    (e: React.PointerEvent<HTMLCanvasElement>, fullscreen: boolean) => {
      if (series.length === 0) return;
      const rect = e.currentTarget.getBoundingClientRect();
      const pad = fullscreen ? FULLSCREEN_PAD : COMPACT_PAD;
      const plotW = Math.max(1, rect.width - pad.left - pad.right);
      const idx = Math.max(
        0,
        Math.min(series.length - 1, Math.floor(((e.clientX - rect.left - pad.left) / plotW) * series.length))
      );
      setHoverIdx(idx);
    },
    [series.length]
  );

  const handleSelectMarket = (key: HeroMarketKey) => {
    setActiveMarket(key);
    setHoverIdx(-1);
    setHoloPopping(false);
    requestAnimationFrame(() => setHoloPopping(true));
  };

  const activeBar =
    series.length > 0
      ? series[hoverIdx >= 0 && hoverIdx < series.length ? hoverIdx : series.length - 1]
      : null;
  const activeCfg = HOLO_META[activeMarket];
  const formattedUpdated = formatBjtDateTime(lastUpdated, {
    fallback: "",
    padFields: true,
    dotSeparator: true,
    withSuffix: true,
  });
  const snapshotTimeText =
    isAnyLive && formattedUpdated ? `实时行情 · ${formattedUpdated}` : "等待实时行情接入";

  return (
    <>
    <section className="hero" aria-labelledby="hero-title">
      <div className="hero-intro">
        <p className="snapshot">{snapshotTimeText}</p>
        <h1 id="hero-title">全球黄金市场</h1>
        <p className="hero-description">
          从伦敦金到银行积存金，观察报价与
          <a className="hero-session-link" href="#fusion">
            三盘融合 ↓
          </a>
        </p>
      </div>

      <div className="market-scene" ref={sceneBoxRef}>
        <div className="orbits" aria-hidden="true">
          <i className="orbit" style={{ ["--ratio" as string]: 1.11 }} />
          <i className="orbit" style={{ ["--ratio" as string]: 1.22 }} />
          <i className="orbit" style={{ ["--ratio" as string]: 1.46 }} />
          <i className="orbit-ticks" />
          <i className="orbit-sweep" />
          <i className="axis" />
        </div>

        <div
          className="globe"
          id="hero-globe"
          ref={globeBoxRef}
          onAnimationEnd={() => wakeGlobeRef.current?.(true)}
        >
          <canvas className="globe-canvas" id="globe-canvas" ref={globeCanvasRef} aria-hidden="true" />
          {(["london", "shanghai", "bank"] as const).map((key) => {
            const pin = pinStates[key];
            const label = key === "london" ? "伦敦" : key === "shanghai" ? "上海" : "北京";
            return (
              <span
                key={key}
                className="venue"
                data-active={activeMarket === key ? "" : undefined}
                aria-hidden="true"
                style={{
                  ["--x" as string]: `${pin.x.toFixed(2)}%`,
                  ["--y" as string]: `${pin.y.toFixed(2)}%`,
                  opacity: pin.visible ? 1 : 0,
                }}
              >
                <span>{label}</span>
              </span>
            );
          })}
        </div>

        <svg className="holo-beam-svg" data-market={activeMarket} aria-hidden="true">
          <defs>
            <linearGradient id="holo-beam-grad" x1="0" y1="0.5" x2="1" y2="0.5">
              <stop offset="0%" stopColor="currentColor" stopOpacity="0.46" />
              <stop offset="60%" stopColor="currentColor" stopOpacity="0.14" />
              <stop offset="100%" stopColor="currentColor" stopOpacity="0.03" />
            </linearGradient>
          </defs>
          <polygon ref={beamPolyRef} fill="url(#holo-beam-grad)" points="0,0 0,0 0,0" />
          <line ref={beamTopRef} stroke="currentColor" strokeOpacity="0.52" strokeWidth="1" strokeDasharray="3 3" />
          <line ref={beamBotRef} stroke="currentColor" strokeOpacity="0.52" strokeWidth="1" strokeDasharray="3 3" />
        </svg>

        <div className="holo-wrap" data-market={activeMarket} ref={holoWrapRef}>
          <div
            className="holo-stage"
            data-pop={holoPopping ? "1" : undefined}
            onAnimationEnd={() => wakeGlobeRef.current?.(true)}
          >
            <div className="holo-panel">
              <div className="holo-top">
                <div className="holo-title-group">
                  <strong>{activeCfg.name}</strong>
                  <span className="holo-delta">{activeDelta ?? "—"}</span>
                </div>
                <div className="holo-controls">
                  <div className="holo-tf" role="group" aria-label="切换全息图表周期">
                    {(
                      [
                        ["1m", "分时"],
                        ["5m", "5m"],
                        ["15m", "15m"],
                        ["60m", "60m"],
                      ] as const
                    ).map(([tf, label]) => (
                      <button
                        key={tf}
                        type="button"
                        aria-pressed={activeTf === tf}
                        onClick={() => {
                          setActiveTf(tf);
                          setHoverIdx(-1);
                        }}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                  <button
                    type="button"
                    className="holo-fs-btn"
                    aria-label="全屏查看图表"
                    title="全屏查看图表"
                    onClick={() => {
                      setHoverIdx(-1);
                      setIsFullscreen(true);
                    }}
                  >
                    <svg viewBox="0 0 16 16" width="12" height="12" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
                      <path d="M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                  </button>
                </div>
              </div>
              <div className="holo-ohlc">
                {!activeBar ? (
                  <span>{seriesLoading ? "加载实时 K 线中…" : "暂无该周期 K 线数据"}</span>
                ) : activeTf === "1m" ? (
                  <>
                    {activeBar.time} 价 <b>{activeBar.c.toFixed(2)}</b> 均 <b>{activeBar.vwap.toFixed(2)}</b>
                    {activeBar.v > 0 && (
                      <>
                        {" "}
                        量 <b>{activeBar.v.toFixed(0)}</b>
                      </>
                    )}
                  </>
                ) : (
                  <>
                    {activeBar.time} 开 <b>{activeBar.o.toFixed(2)}</b> 高 <b>{activeBar.h.toFixed(2)}</b> 低{" "}
                    <b>{activeBar.l.toFixed(2)}</b> 收 <b>{activeBar.c.toFixed(2)}</b>
                  </>
                )}
              </div>
              <canvas
                className="holo-canvas"
                ref={holoCanvasRef}
                role="img"
                aria-label="全息投影行情分时与K线图"
                onPointerMove={(e) => handlePointerMoveOnCanvas(e, false)}
                onPointerLeave={() => setHoverIdx(-1)}
              />
            </div>
          </div>
        </div>

        <div className="dial-row" role="group" aria-label="切换参考行情">
          {(["london", "shanghai", "bank"] as const).map((key, idx) => {
            const cfg = HOLO_META[key];
            const info = liveMarketInfo[key];
            const ratio = info.isLive ? (activeMarket === key ? activePriceRatio : 0.5) : 0;
            const arcLen = DIAL_CIRCUMFERENCE * 0.75 * ratio;
            const dotAngle = -135 + 270 * ratio;
            return (
              <button
                key={key}
                className="dial"
                type="button"
                data-market={key}
                aria-pressed={activeMarket === key}
                aria-controls="market-detail"
                style={{ ["--delay" as string]: `${60 + idx * 90}ms` }}
                onClick={() => handleSelectMarket(key)}
              >
                <svg className="dial-gauge" viewBox="0 0 100 100" aria-hidden="true">
                  <circle className="dial-track" cx="50" cy="50" r="44" />
                  <circle
                    className="dial-arc"
                    cx="50"
                    cy="50"
                    r="44"
                    transform="rotate(-135 50 50)"
                    style={{ strokeDasharray: `${arcLen.toFixed(2)} ${DIAL_CIRCUMFERENCE.toFixed(2)}` }}
                  />
                  <circle
                    className="dial-dot"
                    cx="50"
                    cy="6"
                    r="2.6"
                    style={{ transform: `rotate(${dotAngle.toFixed(1)}deg)` }}
                  />
                </svg>
                <span className="dial-label">{cfg.name}</span>
                <span className="dial-value">{formatPrice(info.price)}</span>
                <span className="dial-unit">{cfg.unit}</span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="market-detail" id="market-detail" role="status">
        <strong>{activeCfg.name}</strong>
        <span>{activeCfg.symbol}</span>
        <p>{liveMarketInfo[activeMarket].note}</p>
      </div>

      <div className="hero-actions">
        <a className="primary" href="#research">
          阅读研究 <span aria-hidden="true">↗</span>
        </a>
        <a className="secondary" href="#method">
          了解研究方法 <span aria-hidden="true">→</span>
        </a>
      </div>
    </section>

    {isFullscreen && (
      <div
        className="holo-fs-backdrop"
        role="dialog"
        aria-modal="true"
        aria-label="全球黄金市场图表全屏视图"
        onClick={(e) => {
          if (e.target === e.currentTarget) {
            setIsFullscreen(false);
            setHoverIdx(-1);
          }
        }}
      >
        <div className="holo-fs-panel" data-market={activeMarket}>
          <div className="holo-fs-top">
            <div className="holo-fs-title">
              <strong>{activeCfg.name}</strong>
              <span className="holo-fs-symbol">{activeCfg.symbol}</span>
              <span className="holo-fs-unit">{activeCfg.unit}</span>
              <span className="holo-delta">{activeDelta ?? "—"}</span>
            </div>

            <div className="holo-fs-actions">
              <div className="holo-tf holo-fs-markets" role="group" aria-label="全屏切换黄金市场">
                {(["london", "shanghai", "bank"] as const).map((key) => (
                  <button
                    key={key}
                    type="button"
                    aria-pressed={activeMarket === key}
                    onClick={() => handleSelectMarket(key)}
                  >
                    {HOLO_META[key].name}
                  </button>
                ))}
              </div>

              <div className="holo-tf" role="group" aria-label="全屏切换图表周期">
                {(
                  [
                    ["1m", "分时"],
                    ["5m", "5m"],
                    ["15m", "15m"],
                    ["60m", "60m"],
                  ] as const
                ).map(([tf, label]) => (
                  <button
                    key={tf}
                    type="button"
                    aria-pressed={activeTf === tf}
                    onClick={() => {
                      setActiveTf(tf);
                      setHoverIdx(-1);
                    }}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <button
                type="button"
                className="holo-fs-close"
                aria-label="退出全屏"
                onClick={() => {
                  setIsFullscreen(false);
                  setHoverIdx(-1);
                }}
              >
                <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
                  <path d="M6 2.5V6H2.5M13.5 6H10V2.5M10 13.5V10h3.5M2.5 10H6v3.5" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                <span>退出全屏</span>
              </button>
            </div>
          </div>

          <div className="holo-fs-ohlc">
            <div className="holo-fs-ohlc-values">
              {!activeBar ? (
                <span>{seriesLoading ? "加载实时 K 线中…" : "暂无该周期 K 线数据"}</span>
              ) : activeTf === "1m" ? (
                <>
                  <span>{activeBar.time}</span>
                  <span>
                    价 <b>{activeBar.c.toFixed(2)}</b>
                  </span>
                  <span>
                    均 <b>{activeBar.vwap.toFixed(2)}</b>
                  </span>
                  {activeBar.v > 0 && (
                    <span>
                      量 <b>{activeBar.v.toFixed(0)}</b>
                    </span>
                  )}
                </>
              ) : (
                <>
                  <span>{activeBar.time}</span>
                  <span>
                    开 <b>{activeBar.o.toFixed(2)}</b>
                  </span>
                  <span>
                    高 <b>{activeBar.h.toFixed(2)}</b>
                  </span>
                  <span>
                    低 <b>{activeBar.l.toFixed(2)}</b>
                  </span>
                  <span>
                    收 <b>{activeBar.c.toFixed(2)}</b>
                  </span>
                  {activeBar.v > 0 && (
                    <span>
                      量 <b>{activeBar.v.toFixed(0)}</b>
                    </span>
                  )}
                </>
              )}
            </div>
            <span className="holo-fs-note">{liveMarketInfo[activeMarket].note}</span>
          </div>

          <div className="holo-fs-canvas-wrap">
            <canvas
              className="holo-fs-canvas"
              ref={holoFsCanvasRef}
              role="img"
              aria-label="全球黄金市场全屏分时与K线图"
              onPointerMove={(e) => handlePointerMoveOnCanvas(e, true)}
              onPointerLeave={() => setHoverIdx(-1)}
            />
          </div>
        </div>
      </div>
    )}
    </>
  );
});
