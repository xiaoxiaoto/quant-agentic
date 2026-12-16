import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import type { KLineBar, KLineInterval, LiveQuoteStatus } from "../api/types";
import { mountGlobe3D, type Globe3DController } from "./globe3dEngine";
import type { HeroMarketKey, HoloTimeframe } from "./portalData";
import { formatBjtDateTime, formatBjtMonthDayTime, formatBjtTime } from "./portalTime";
import type { Vec3 } from "./webglPbrEngine";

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

const SAT_SPRITE_SRC: Record<HeroMarketKey, string> = {
  london: "/sat-london.webp",
  shanghai: "/sat-shanghai.webp",
  bank: "/sat-bank.webp",
};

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
    lonOffset: number;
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
    lonOffset: 16,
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
    lonOffset: -14,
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
    lonOffset: -14,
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

const MARKET_RIM_COLORS: Record<HeroMarketKey, Vec3> = {
  london: [0.32, 0.86, 0.98],
  shanghai: [0.94, 0.74, 0.45],
  bank: [0.68, 0.72, 1.0],
};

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
  const [activeMarket, setActiveMarket] = useState<HeroMarketKey>("bank");
  const [activeTf, setActiveTf] = useState<HoloTimeframe>("1m");
  const [hoverIdx, setHoverIdx] = useState<number>(-1);
  const [holoPopping, setHoloPopping] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [series, setSeries] = useState<OhlcBar[]>([]);
  const [seriesLoading, setSeriesLoading] = useState(true);
  const [seriesError, setSeriesError] = useState(false);

  const globeCanvasRef = useRef<HTMLCanvasElement>(null);
  const globeBoxRef = useRef<HTMLDivElement>(null);
  const clusterBoxRef = useRef<HTMLDivElement>(null);
  const sceneBoxRef = useRef<HTMLDivElement>(null);
  const holoCanvasRef = useRef<HTMLCanvasElement>(null);
  const holoFsCanvasRef = useRef<HTMLCanvasElement>(null);
  const holoWrapRef = useRef<HTMLDivElement>(null);
  const holoStageRef = useRef<HTMLDivElement>(null);
  const beamSvgRef = useRef<SVGSVGElement>(null);
  const beamGradRef = useRef<SVGLinearGradientElement>(null);
  const beamCoreGradRef = useRef<SVGLinearGradientElement>(null);
  const beamPolyRef = useRef<SVGPolygonElement>(null);
  const beamCorePolyRef = useRef<SVGPolygonElement>(null);
  const beamEmitterHaloRef = useRef<SVGCircleElement>(null);
  const beamEmitterCoreRef = useRef<SVGCircleElement>(null);
  const beamTopRef = useRef<SVGLineElement>(null);
  const beamBotRef = useRef<SVGLineElement>(null);
  const dialRefs = useRef<Record<HeroMarketKey, HTMLButtonElement | null>>({
    london: null,
    shanghai: null,
    bank: null,
  });
  const satBeamRef = useRef<SVGPolygonElement>(null);
  const satOrbitFrontRefs = useRef<Record<HeroMarketKey, SVGPathElement | null>>({
    london: null,
    shanghai: null,
    bank: null,
  });
  const satOrbitBackRefs = useRef<Record<HeroMarketKey, SVGPathElement | null>>({
    london: null,
    shanghai: null,
    bank: null,
  });
  const satTetherRefs = useRef<Record<HeroMarketKey, SVGLineElement | null>>({
    london: null,
    shanghai: null,
    bank: null,
  });
  const satAnchorRefs = useRef<Record<HeroMarketKey, SVGCircleElement | null>>({
    london: null,
    shanghai: null,
    bank: null,
  });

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

  // 动态更新全息光束连接活跃城市锚点与图表左侧（基于未受入场缩放动画影响的布局盒计算）
  const updateBeam = useCallback(
    (pins: Record<HeroMarketKey, { x: number; y: number; visible: boolean }>, mKey: HeroMarketKey) => {
      const sceneEl = sceneBoxRef.current;
      const clusterEl = clusterBoxRef.current;
      const globeEl = globeBoxRef.current;
      const wrapEl = holoWrapRef.current;
      const poly = beamPolyRef.current;
      const topL = beamTopRef.current;
      const botL = beamBotRef.current;
      if (!sceneEl || !clusterEl || !globeEl || !wrapEl || !poly || !topL || !botL) return;
      const sceneRect = sceneEl.getBoundingClientRect();
      const clusterRect = clusterEl.getBoundingClientRect();
      const globeRect = globeEl.getBoundingClientRect();
      const panelRect = wrapEl.getBoundingClientRect();
      const gw = globeEl.offsetWidth > 0 ? globeEl.offsetWidth : globeRect.width;
      const gh = globeEl.offsetHeight > 0 ? globeEl.offsetHeight : globeRect.height;
      const gLeft = globeRect.left + (globeRect.width - gw) / 2;
      const gTop = globeRect.top + (globeRect.height - gh) / 2;
      const pin = pins[mKey];
      // 在星群局部坐标系下同步计算三颗卫星的前/后半环 3D 倾斜轨道、天底对地姿态与星地遥测连线
      const gcx = gLeft - clusterRect.left + gw / 2;
      const gcy = gTop - clusterRect.top + gh / 2;
      const gr = gw / 2;
      const satKeys: HeroMarketKey[] = ["london", "shanghai", "bank"];
      let activeSatX = gLeft - sceneRect.left + (pin.x / 100) * gw;
      let activeSatY = gTop - sceneRect.top + (pin.y / 100) * gh;

      for (const key of satKeys) {
        const dialEl = dialRefs.current[key];
        const tetherEl = satTetherRefs.current[key];
        const anchorEl = satAnchorRefs.current[key];
        const frontArcEl = satOrbitFrontRefs.current[key];
        const backArcEl = satOrbitBackRefs.current[key];
        if (!dialEl || !tetherEl || !anchorEl) continue;
        const spriteEl = dialEl.querySelector<HTMLElement>(".sat-sprite");
        const dRect = (spriteEl ?? dialEl).getBoundingClientRect();
        if (dRect.width <= 0 || dRect.height <= 0) continue;
        const sx = dRect.left - clusterRect.left + dRect.width / 2;
        const sy = dRect.top - clusterRect.top + dRect.height / 2;
        const dx = sx - gcx;
        const dy = sy - gcy;
        const dist = Math.hypot(dx, dy);
        const angle = Math.atan2(dy, dx);
        const cityPin = pins[key];
        const cityX = gLeft - clusterRect.left + (cityPin.x / 100) * gw;
        const cityY = gTop - clusterRect.top + (cityPin.y / 100) * gh;

        // 星地通视判定：城市位于正面半球时直连地面站坐标，转至背面时降级至地平线切点
        const aimX = cityPin.visible ? cityX : gcx;
        const aimY = cityPin.visible ? cityY : gcy;

        // 精确机身主轴角（28.8°）与前端发光天线口相对中心偏移（实测自 sat-london.webp）
        const w0 = spriteEl && spriteEl.offsetWidth > 0 ? spriteEl.offsetWidth : dRect.width;
        const h0 = spriteEl && spriteEl.offsetHeight > 0 ? spriteEl.offsetHeight : dRect.height;
        const toTargetDeg = dist > 1 ? (Math.atan2(aimY - sy, aimX - sx) * 180) / Math.PI : 0;
        const rotDegSat = toTargetDeg - 28.8;
        if (spriteEl && dist > 1) {
          spriteEl.style.transform = `rotate(${rotDegSat.toFixed(1)}deg)`;
        }

        // 计算旋转后前端发光天线口在星群坐标系中的精确坐标 (nx, ny)
        const rotRadSat = (rotDegSat * Math.PI) / 180;
        const dx0 = w0 * 0.3075;
        const dy0 = h0 * 0.1006;
        const nx = sx + dx0 * Math.cos(rotRadSat) - dy0 * Math.sin(rotRadSat);
        const ny = sy + dx0 * Math.sin(rotRadSat) + dy0 * Math.cos(rotRadSat);

        if (key === mKey) {
          activeSatX = sx + (clusterRect.left - sceneRect.left);
          activeSatY = sy + (clusterRect.top - sceneRect.top);
        }

        // 将每条倾斜椭圆轨道沿长轴拆分为前景弧段（经过地球前方）与背面弧段（穿过地球后方被球体自然遮挡）
        if (frontArcEl && backArcEl && dist > gr + 8) {
          const rotDeg = (angle * 180) / Math.PI;
          const ry = Math.min(gr * 0.84, Math.max(gr * 0.52, dist * 0.42));
          const rxStr = dist.toFixed(1);
          const ryStr = ry.toFixed(1);
          const xL = (gcx - dist).toFixed(1);
          const xR = (gcx + dist).toFixed(1);
          const yM = gcy.toFixed(1);
          const transformStr = `rotate(${rotDeg.toFixed(2)} ${gcx.toFixed(1)} ${yM})`;
          const frontSweep = Math.cos(angle) >= 0 ? 0 : 1;
          const backSweep = frontSweep === 0 ? 1 : 0;

          frontArcEl.setAttribute("d", `M ${xL} ${yM} A ${rxStr} ${ryStr} 0 0 ${frontSweep} ${xR} ${yM}`);
          frontArcEl.setAttribute("rx", rxStr);
          frontArcEl.setAttribute("ry", ryStr);
          frontArcEl.setAttribute("transform", transformStr);
          frontArcEl.setAttribute("opacity", key === mKey ? "0.92" : "0.48");

          backArcEl.setAttribute("d", `M ${xL} ${yM} A ${rxStr} ${ryStr} 0 0 ${backSweep} ${xR} ${yM}`);
          backArcEl.setAttribute("transform", transformStr);
          backArcEl.setAttribute("opacity", key === mKey ? "0.52" : "0.24");
        } else {
          if (frontArcEl) {
            frontArcEl.setAttribute("opacity", "0");
            frontArcEl.setAttribute("rx", "0");
            frontArcEl.setAttribute("ry", "0");
          }
          if (backArcEl) {
            backArcEl.setAttribute("opacity", "0");
          }
        }

        const txTarget = cityPin.visible ? cityX : gcx + (dx / Math.max(1, dist)) * (gr + 4);
        const tyTarget = cityPin.visible ? cityY : gcy + (dy / Math.max(1, dist)) * (gr + 4);
        const ldx = txTarget - nx;
        const ldy = tyTarget - ny;
        const lDist = Math.hypot(ldx, ldy);
        if (lDist > 6) {
          const lux = ldx / lDist;
          const luy = ldy / lDist;
          const x1 = nx;
          const y1 = ny;
          const x2 = txTarget;
          const y2 = tyTarget;
          tetherEl.setAttribute("x1", x1.toFixed(1));
          tetherEl.setAttribute("y1", y1.toFixed(1));
          tetherEl.setAttribute("x2", x2.toFixed(1));
          tetherEl.setAttribute("y2", y2.toFixed(1));
          tetherEl.setAttribute("opacity", key === mKey ? "0.95" : cityPin.visible ? "0.45" : "0.22");
          anchorEl.setAttribute("cx", x2.toFixed(1));
          anchorEl.setAttribute("cy", y2.toFixed(1));
          anchorEl.setAttribute("r", key === mKey ? "3.4" : cityPin.visible ? "2.4" : "1.8");
          anchorEl.setAttribute("opacity", key === mKey ? "1" : cityPin.visible ? "0.68" : "0.3");
          if (key === mKey && satBeamRef.current) {
            const perpX = -luy * 9;
            const perpY = lux * 9;
            satBeamRef.current.setAttribute(
              "points",
              `${x1.toFixed(1)},${y1.toFixed(1)} ${(x2 + perpX).toFixed(1)},${(y2 + perpY).toFixed(1)} ${(x2 - perpX).toFixed(1)},${(y2 - perpY).toFixed(1)}`
            );
            satBeamRef.current.setAttribute("opacity", "1");
          }
        } else {
          tetherEl.setAttribute("opacity", "0");
          anchorEl.setAttribute("opacity", "0");
          if (key === mKey && satBeamRef.current) {
            satBeamRef.current.setAttribute("opacity", "0");
          }
        }
      }

      // 几何驱动双模全息光锥路由：图表在右侧走左缘入射，图表在下方走顶缘入射
      const px = activeSatX;
      const py = activeSatY;
      const isHorizontal = panelRect.left >= globeRect.left + globeRect.width * 0.55;

      if (beamSvgRef.current) {
        // 地理重排后：桌面端左侧伦敦卫星跨球投影，移动端上方卫星跨球投影
        const crossGlobe = isHorizontal ? mKey === "london" : mKey !== "shanghai";
        if (crossGlobe) {
          beamSvgRef.current.setAttribute("data-cross-globe", "true");
        } else {
          beamSvgRef.current.removeAttribute("data-cross-globe");
        }
      }

      if (isHorizontal) {
        const tx = panelRect.left - sceneRect.left + 2;
        const ty1 = panelRect.top - sceneRect.top + 8;
        const ty2 = Math.max(ty1, panelRect.bottom - sceneRect.top - 8);
        const midY = (ty1 + ty2) / 2;
        const coreInset = Math.max(14, (ty2 - ty1) * 0.24);
        poly.setAttribute(
          "points",
          `${px.toFixed(1)},${py.toFixed(1)} ${tx.toFixed(1)},${ty1.toFixed(1)} ${tx.toFixed(1)},${ty2.toFixed(1)}`
        );
        if (beamCorePolyRef.current) {
          beamCorePolyRef.current.setAttribute(
            "points",
            `${px.toFixed(1)},${py.toFixed(1)} ${tx.toFixed(1)},${(ty1 + coreInset).toFixed(1)} ${tx.toFixed(1)},${(ty2 - coreInset).toFixed(1)}`
          );
        }
        for (const grad of [beamGradRef.current, beamCoreGradRef.current]) {
          if (!grad) continue;
          grad.setAttribute("x1", px.toFixed(1));
          grad.setAttribute("y1", py.toFixed(1));
          grad.setAttribute("x2", tx.toFixed(1));
          grad.setAttribute("y2", midY.toFixed(1));
        }
        if (holoStageRef.current && panelRect.height > 0) {
          const originY = Math.max(8, Math.min(92, ((py - (panelRect.top - sceneRect.top)) / panelRect.height) * 100));
          holoStageRef.current.style.transformOrigin = `0% ${originY.toFixed(1)}%`;
        }
        topL.setAttribute("x1", px.toFixed(1));
        topL.setAttribute("y1", py.toFixed(1));
        topL.setAttribute("x2", tx.toFixed(1));
        topL.setAttribute("y2", ty1.toFixed(1));
        botL.setAttribute("x1", px.toFixed(1));
        botL.setAttribute("y1", py.toFixed(1));
        botL.setAttribute("x2", tx.toFixed(1));
        botL.setAttribute("y2", ty2.toFixed(1));
      } else {
        const tx1 = panelRect.left - sceneRect.left + 12;
        const tx2 = Math.max(tx1, panelRect.right - sceneRect.left - 12);
        const ty = panelRect.top - sceneRect.top + 2;
        const midX = (tx1 + tx2) / 2;
        const coreInset = Math.max(18, (tx2 - tx1) * 0.24);
        poly.setAttribute(
          "points",
          `${px.toFixed(1)},${py.toFixed(1)} ${tx1.toFixed(1)},${ty.toFixed(1)} ${tx2.toFixed(1)},${ty.toFixed(1)}`
        );
        if (beamCorePolyRef.current) {
          beamCorePolyRef.current.setAttribute(
            "points",
            `${px.toFixed(1)},${py.toFixed(1)} ${(tx1 + coreInset).toFixed(1)},${ty.toFixed(1)} ${(tx2 - coreInset).toFixed(1)},${ty.toFixed(1)}`
          );
        }
        for (const grad of [beamGradRef.current, beamCoreGradRef.current]) {
          if (!grad) continue;
          grad.setAttribute("x1", px.toFixed(1));
          grad.setAttribute("y1", py.toFixed(1));
          grad.setAttribute("x2", midX.toFixed(1));
          grad.setAttribute("y2", ty.toFixed(1));
        }
        if (holoStageRef.current && panelRect.width > 0) {
          const originX = Math.max(8, Math.min(92, ((px - (panelRect.left - sceneRect.left)) / panelRect.width) * 100));
          holoStageRef.current.style.transformOrigin = `${originX.toFixed(1)}% 0%`;
        }
        topL.setAttribute("x1", px.toFixed(1));
        topL.setAttribute("y1", py.toFixed(1));
        topL.setAttribute("x2", tx1.toFixed(1));
        topL.setAttribute("y2", ty.toFixed(1));
        botL.setAttribute("x1", px.toFixed(1));
        botL.setAttribute("y1", py.toFixed(1));
        botL.setAttribute("x2", tx2.toFixed(1));
        botL.setAttribute("y2", ty.toFixed(1));
      }
      if (beamEmitterHaloRef.current) {
        beamEmitterHaloRef.current.setAttribute("cx", px.toFixed(1));
        beamEmitterHaloRef.current.setAttribute("cy", py.toFixed(1));
      }
      if (beamEmitterCoreRef.current) {
        beamEmitterCoreRef.current.setAttribute("cx", px.toFixed(1));
        beamEmitterCoreRef.current.setAttribute("cy", py.toFixed(1));
      }
    },
    []
  );

  // 共享 WebGL PBR 3D 旋转地球引擎（与研究方法三维工厂使用同一套 webglPbrEngine 管线）
  const globeCtrlRef = useRef<Globe3DController | null>(null);
  const activeMarketRef = useRef<HeroMarketKey>(activeMarket);
  activeMarketRef.current = activeMarket;

  useEffect(() => {
    const cfg = HOLO_META[activeMarket];
    const lon = ((cfg.lon + cfg.lonOffset) * Math.PI) / 180;
    const lat = (cfg.lat * 0.45 * Math.PI) / 180;
    globeCtrlRef.current?.setTarget(lon, lat, MARKET_RIM_COLORS[activeMarket]);
  }, [activeMarket]);

  useEffect(() => {
    const canvas = globeCanvasRef.current;
    if (!canvas) return;

    let lastBeamMarket: HeroMarketKey | null = null;
    let lastBeamPin: { x: number; y: number; visible: boolean } | null = null;

    const initCfg = HOLO_META[activeMarketRef.current];
    const ctrl = mountGlobe3D({
      canvas,
      observeTarget: sceneBoxRef.current ?? canvas,
      cities: [
        { key: "london", lat: HOLO_META.london.lat, lon: HOLO_META.london.lon },
        { key: "shanghai", lat: HOLO_META.shanghai.lat, lon: HOLO_META.shanghai.lon },
        { key: "bank", lat: HOLO_META.bank.lat, lon: HOLO_META.bank.lon },
      ],
      initialLon: ((initCfg.lon + initCfg.lonOffset) * Math.PI) / 180,
      initialLat: (initCfg.lat * 0.45 * Math.PI) / 180,
      onFrame: (nextPins, forceBeam) => {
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

        const curMarket = activeMarketRef.current;
        const curPin = nextPins[curMarket];
        const activePinMoved =
          !lastBeamPin ||
          Math.abs(lastBeamPin.x - curPin.x) > 0.05 ||
          Math.abs(lastBeamPin.y - curPin.y) > 0.05 ||
          lastBeamPin.visible !== curPin.visible;
        if (forceBeam || lastBeamMarket !== curMarket || activePinMoved) {
          updateBeam(nextPins, curMarket);
          lastBeamMarket = curMarket;
          lastBeamPin = curPin;
        }
      },
    });

    globeCtrlRef.current = ctrl;
    wakeGlobeRef.current = ctrl.invalidate;

    return () => {
      globeCtrlRef.current = null;
      wakeGlobeRef.current = null;
      ctrl.dispose();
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
      if (clusterBoxRef.current) resizeObserver.observe(clusterBoxRef.current);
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
        <div className="orbital-cluster" ref={clusterBoxRef}>
          <svg className="sat-orbit-svg sat-orbit-back" data-market={activeMarket} aria-hidden="true">
            {(["london", "shanghai", "bank"] as const).map((key) => (
              <path
                key={`orbit-back-${key}`}
                ref={(el) => {
                  satOrbitBackRefs.current[key] = el;
                }}
                className="sat-orbit-arc-back"
                fill="none"
                stroke={activeMarket === key ? HOLO_META[key].color : "rgba(182, 224, 240, 0.62)"}
                strokeWidth={activeMarket === key ? 1.25 : 0.95}
                strokeLinecap="round"
                opacity="0"
              />
            ))}
          </svg>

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
                  data-market={key}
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

          <svg className="sat-orbit-svg sat-orbit-front" data-market={activeMarket} aria-hidden="true">
            <defs>
              <linearGradient id="sat-downlink-grad" x1="0" y1="0.5" x2="1" y2="0.5">
                <stop offset="0%" stopColor="currentColor" stopOpacity="0.34" />
                <stop offset="100%" stopColor="currentColor" stopOpacity="0.04" />
              </linearGradient>
            </defs>
            {(["london", "shanghai", "bank"] as const).map((key) => (
              <path
                key={`orbit-front-${key}`}
                ref={(el) => {
                  satOrbitFrontRefs.current[key] = el;
                }}
                className="sat-orbit-ellipse sat-orbit-arc-front"
                fill="none"
                stroke={activeMarket === key ? HOLO_META[key].color : "rgba(182, 224, 240, 0.78)"}
                strokeWidth={activeMarket === key ? 1.6 : 1.1}
                strokeLinecap="round"
                opacity="0"
              />
            ))}
            <polygon ref={satBeamRef} fill="url(#sat-downlink-grad)" points="0,0 0,0 0,0" opacity="0" />
            {(["london", "shanghai", "bank"] as const).map((key) => {
              const color = HOLO_META[key].color;
              return (
                <g key={key}>
                  <line
                    ref={(el) => {
                      satTetherRefs.current[key] = el;
                    }}
                    stroke={color}
                    strokeWidth={activeMarket === key ? 1.4 : 1}
                    strokeDasharray={activeMarket === key ? "none" : "3 3"}
                    opacity="0"
                  />
                  <circle
                    ref={(el) => {
                      satAnchorRefs.current[key] = el;
                    }}
                    fill={color}
                    r="2.4"
                    opacity="0"
                  />
                </g>
              );
            })}
          </svg>

          <div className="dial-row" role="group" aria-label="切换参考行情">
            {(["london", "shanghai", "bank"] as const).map((key, idx) => {
              const cfg = HOLO_META[key];
              const info = liveMarketInfo[key];
              return (
                <button
                  key={key}
                  ref={(el) => {
                    dialRefs.current[key] = el;
                  }}
                  className="dial"
                  type="button"
                  data-market={key}
                  aria-pressed={activeMarket === key}
                  aria-controls="market-detail"
                  style={{ ["--delay" as string]: `${60 + idx * 90}ms` }}
                  onClick={() => handleSelectMarket(key)}
                >
                  <img
                    className="sat-sprite"
                    src={SAT_SPRITE_SRC[key]}
                    alt=""
                    aria-hidden="true"
                    draggable={false}
                  />
                  <span className="sat-callout">
                    <span className="sat-callout-head">
                      <span className="dial-label">{cfg.name}</span>
                      <span className="dial-unit">{cfg.unit}</span>
                    </span>
                    <span className="dial-value">{formatPrice(info.price)}</span>
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <svg
          ref={beamSvgRef}
          className="holo-beam-svg"
          data-market={activeMarket}
          aria-hidden="true"
        >
          <defs>
            <linearGradient ref={beamGradRef} id="holo-beam-grad" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="100" y2="0">
              <stop offset="0%" stopColor="currentColor" stopOpacity="0.52" />
              <stop offset="45%" stopColor="currentColor" stopOpacity="0.18" />
              <stop offset="100%" stopColor="currentColor" stopOpacity="0.04" />
            </linearGradient>
            <linearGradient ref={beamCoreGradRef} id="holo-beam-core-grad" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="100" y2="0">
              <stop offset="0%" stopColor="currentColor" stopOpacity="0.64" />
              <stop offset="55%" stopColor="currentColor" stopOpacity="0.16" />
              <stop offset="100%" stopColor="currentColor" stopOpacity="0.02" />
            </linearGradient>
            <filter id="holo-emitter-glow" x="-80%" y="-80%" width="260%" height="260%">
              <feGaussianBlur stdDeviation="4.5" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>
          <polygon ref={beamPolyRef} fill="url(#holo-beam-grad)" points="0,0 0,0 0,0" />
          <polygon ref={beamCorePolyRef} fill="url(#holo-beam-core-grad)" points="0,0 0,0 0,0" />
          <line ref={beamTopRef} stroke="currentColor" strokeOpacity="0.58" strokeWidth="1" strokeDasharray="4 3" />
          <line ref={beamBotRef} stroke="currentColor" strokeOpacity="0.58" strokeWidth="1" strokeDasharray="4 3" />
          <circle ref={beamEmitterHaloRef} cx="0" cy="0" r="9" fill="currentColor" fillOpacity="0.34" filter="url(#holo-emitter-glow)" />
          <circle ref={beamEmitterCoreRef} cx="0" cy="0" r="3.2" fill="#f4fdff" filter="url(#holo-emitter-glow)" />
        </svg>

        <div className="holo-wrap" data-market={activeMarket} ref={holoWrapRef}>
          <div
            className="holo-stage"
            ref={holoStageRef}
            data-pop={holoPopping ? "1" : undefined}
            onAnimationEnd={() => wakeGlobeRef.current?.(true)}
          >
            <div className="holo-panel">
              <span className="holo-reticle" aria-hidden="true" />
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
