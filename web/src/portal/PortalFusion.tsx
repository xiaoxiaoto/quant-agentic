import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import type { KLineBar } from "../api/types";
import type { FusionHourlyBar, SessionFilterKey } from "./portalData";
import { formatBjtMonthDayTime } from "./portalTime";

interface PortalFusionProps {
  lastUpdated?: string | null;
}

const SESSION_NOTES: Record<SessionFilterKey, [string, string]> = {
  fused: ["08:00–次日 05:00", "亚盘、欧盘与美盘按同一北京时间轴连续衔接。"],
  asia: ["08:00–15:00", "亚洲交易时段，覆盖上海与东京主要报价窗口。"],
  europe: ["15:00–20:00", "欧洲交易时段，按伦敦当地研究窗口换算。"],
  us: ["20:00–次日 05:00", "美洲交易时段，按纽约当地研究窗口换算，波动与成交相对活跃。"],
};

const SESSION_META: Record<SessionFilterKey, { window: string; rule: string }> = {
  fused: { window: "21 小时连续", rule: "WG-JDAU · 京东 1H K线" },
  asia: { window: "08:00–15:00 (7H)", rule: "WG-JDAU · 亚盘 1H" },
  europe: { window: "15:00–20:00 (5H)", rule: "WG-JDAU · 欧盘 1H" },
  us: { window: "20:00–05:00 (9H)", rule: "WG-JDAU · 美盘 1H" },
};

const FUSION_BANDS = [
  { key: "asia", label: "亚盘", shortLabel: "亚盘", s: 0, e: 7, fill: "rgba(92, 212, 230, 0.10)", activeFill: "rgba(92, 212, 230, 0.20)", tag: "#7ce6f4" },
  { key: "europe", label: "欧盘", shortLabel: "欧盘", s: 7, e: 12, fill: "rgba(155, 165, 233, 0.11)", activeFill: "rgba(155, 165, 233, 0.21)", tag: "#bcc4f8" },
  { key: "us", label: "美盘", shortLabel: "美盘", s: 12, e: 21, fill: "rgba(231, 186, 122, 0.11)", activeFill: "rgba(231, 186, 122, 0.21)", tag: "#f0cb8d" },
  { key: "buffer", label: "休市缓冲", shortLabel: "休市", s: 21, e: 24, fill: "rgba(120, 146, 164, 0.05)", activeFill: "rgba(120, 146, 164, 0.06)", tag: "#7b98a8" },
] as const;

const FUSION_DIVIDERS = [
  { offset: 7, color: "rgba(155, 165, 233, 0.62)" },
  { offset: 12, color: "rgba(231, 186, 122, 0.68)" },
  { offset: 21, color: "rgba(150, 178, 194, 0.48)" },
];

function getBjtHour(iso: string): number | null {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return null;
  // 东八区固定 UTC+8，无夏令时
  const bjtMs = d.getTime() + 8 * 3600 * 1000;
  return new Date(bjtMs).getUTCHours();
}

function mapKlinesToFusionBars(rawBars: KLineBar[]): FusionHourlyBar[] {
  // 取最近 24 根真实 1H K 线并按北京时间 08:00-次日08:00 槽位映射，同槽位保留最新
  const recent = rawBars.slice(-24);
  const bySlot = new Map<number, FusionHourlyBar>();
  for (const bar of recent) {
    const bjtHour = getBjtHour(bar.bar_time);
    if (bjtHour === null) continue;
    const slot = (bjtHour + 16) % 24;
    bySlot.set(slot, {
      slot,
      barTime: bar.bar_time,
      bjtHour,
      isNextDay: bjtHour < 8,
      o: bar.open_price,
      high: bar.high_price,
      low: bar.low_price,
      c: bar.close_price,
      v: bar.volume != null && Number.isFinite(bar.volume) && bar.volume > 0 ? bar.volume : 0,
    });
  }
  return Array.from(bySlot.values()).sort((a, b) => a.slot - b.slot);
}

function barSessionLabel(slot: number): string {
  if (slot < 7) return "亚盘";
  if (slot < 12) return "欧盘";
  if (slot < 21) return "美盘";
  return "休市缓冲";
}

function isSlotInSelected(slot: number, selected: SessionFilterKey): boolean {
  if (selected === "fused") return slot < 21;
  if (selected === "asia") return slot >= 0 && slot < 7;
  if (selected === "europe") return slot >= 7 && slot < 12;
  return slot >= 12 && slot < 21;
}

const FUSION_REFRESH_MS = 60_000;

export const PortalFusion = memo(function PortalFusion(_props: PortalFusionProps) {
  const [selected, setSelected] = useState<SessionFilterKey>("fused");
  const [hoverSlot, setHoverSlot] = useState<number | null>(null);
  const [bars, setBars] = useState<FusionHourlyBar[]>([]);
  const [loading, setLoading] = useState(true);
  const [failed, setFailed] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    let active = true;
    let hasData = false;
    let currentController: AbortController | null = null;

    const loadBars = async (silent: boolean) => {
      if (silent && typeof document !== "undefined" && document.hidden) return;
      currentController?.abort();
      const controller = new AbortController();
      currentController = controller;
      if (!silent) {
        setLoading(true);
        setFailed(false);
      }

      try {
        const raw = await api.getKLines("WG-JDAU", "m60", controller.signal, 48, "jd_sim_kline");
        if (!active || controller.signal.aborted) return;
        const mapped = mapKlinesToFusionBars(raw);
        hasData = mapped.length > 0;
        setBars(mapped);
        setFailed(false);
        setLoading(false);
      } catch {
        if (!active || controller.signal.aborted) return;
        if (!hasData) {
          setBars([]);
          setFailed(true);
        }
        setLoading(false);
      }
    };

    void loadBars(false);
    const timer = window.setInterval(() => {
      void loadBars(true);
    }, FUSION_REFRESH_MS);

    return () => {
      active = false;
      window.clearInterval(timer);
      currentController?.abort();
    };
  }, []);

  const activeBar = useMemo(() => {
    if (bars.length === 0) return null;
    if (hoverSlot !== null) {
      const exact = bars.find((b) => b.slot === hoverSlot);
      if (exact) return exact;
      // 找最近的有数据槽位
      let best = bars[0];
      let bestDist = Math.abs(best.slot - hoverSlot);
      for (const b of bars) {
        const d = Math.abs(b.slot - hoverSlot);
        if (d < bestDist) {
          best = b;
          bestDist = d;
        }
      }
      return best;
    }
    // 默认取当前所选盘段的最后一根真实 K 线
    const inSession = bars.filter((b) => isSlotInSelected(b.slot, selected));
    return inSession.length > 0 ? inSession[inSession.length - 1] : bars[bars.length - 1];
  }, [bars, hoverSlot, selected]);

  const stats = useMemo(() => {
    const cfg = SESSION_META[selected];
    const slice = bars.filter((b) => isSlotInSelected(b.slot, selected));
    if (slice.length === 0) {
      return { window: cfg.window, rule: cfg.rule, rangeText: "—" };
    }
    const open0 = slice[0].o;
    const closeN = slice[slice.length - 1].c;
    let hi = -Infinity;
    let lo = Infinity;
    for (const b of slice) {
      if (b.high > hi) hi = b.high;
      if (b.low < lo) lo = b.low;
    }
    const chgPct = open0 > 0 ? ((closeN - open0) / open0) * 100 : 0;
    const ampPct = open0 > 0 ? ((hi - lo) / open0) * 100 : 0;
    return {
      window: cfg.window,
      rule: cfg.rule,
      rangeText: `${chgPct >= 0 ? "+" : ""}${chgPct.toFixed(2)}% / ${ampPct.toFixed(2)}%`,
    };
  }, [bars, selected]);

  const drawChart = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w < 10 || h < 10) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    if (bars.length === 0) {
      ctx.font = '12px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
      ctx.fillStyle = "rgba(155, 188, 204, 0.78)";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(
        loading ? "正在加载真实 1H 融合盘 K 线…" : failed ? "融合盘 K 线读取失败" : "暂无 1H 融合盘 K 线数据",
        w / 2,
        h / 2
      );
      return;
    }

    const padL = 12;
    const padR = 56;
    const padT = 14;
    const isNarrow = w < 680;
    const padB = isNarrow ? 42 : 28;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const hasVol = bars.some((b) => b.v > 0);
    const volH = hasVol ? Math.max(32, plotH * 0.19) : 0;
    const priceH = hasVol ? plotH - volH - 12 : plotH;
    const priceTop = padT;
    const priceBot = priceTop + priceH;
    const volTop = priceBot + 12;
    const volBot = padT + plotH;
    const xOfOffset = (off: number) => padL + (off / 24) * plotW;

    for (const band of FUSION_BANDS) {
      const x0 = xOfOffset(band.s);
      const x1 = xOfOffset(band.e);
      const hi = selected === "fused" ? band.key !== "buffer" : band.key === selected;
      ctx.fillStyle = hi ? (selected === "fused" ? band.fill : band.activeFill) : "rgba(8, 18, 26, 0.35)";
      ctx.fillRect(x0, priceTop, x1 - x0, volBot - priceTop);
    }

    let minP = Infinity;
    let maxP = -Infinity;
    let maxV = 0;
    for (const b of bars) {
      if (b.low < minP) minP = b.low;
      if (b.high > maxP) maxP = b.high;
      if (b.v > maxV) maxV = b.v;
    }
    const pPad = Math.max((maxP - minP) * 0.12, 0.1);
    minP -= pPad;
    maxP += pPad;
    const yOfPrice = (val: number) => priceTop + ((maxP - val) / (maxP - minP)) * priceH;

    ctx.strokeStyle = "rgba(116, 162, 184, 0.12)";
    ctx.lineWidth = 1;
    ctx.font = '10px "SF Mono", Menlo, monospace';
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const ratio = i / 4;
      const y = priceTop + ratio * priceH;
      const val = maxP - ratio * (maxP - minP);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      ctx.fillStyle = "rgba(155, 188, 204, 0.72)";
      ctx.fillText(val.toFixed(2), padL + plotW + 6, y);
    }

    if (hasVol) {
      ctx.strokeStyle = "rgba(116, 162, 184, 0.18)";
      ctx.beginPath();
      ctx.moveTo(padL, volTop - 4);
      ctx.lineTo(padL + plotW, volTop - 4);
      ctx.stroke();
    }

    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1;
    for (const div of FUSION_DIVIDERS) {
      const x = Math.round(xOfOffset(div.offset)) + 0.5;
      ctx.strokeStyle = div.color;
      ctx.beginPath();
      ctx.moveTo(x, priceTop);
      ctx.lineTo(x, volBot);
      ctx.stroke();
    }
    ctx.restore();

    const stepW = plotW / 24;
    const candleW = Math.max(4, Math.min(14, stepW * 0.56));
    for (const b of bars) {
      const cx = padL + (b.slot + 0.5) * stepW;
      const up = b.c >= b.o;
      const alpha = isSlotInSelected(b.slot, selected) ? 1.0 : 0.24;
      const col = up ? `rgba(91, 224, 181, ${alpha})` : `rgba(244, 139, 120, ${alpha})`;

      ctx.strokeStyle = col;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(cx, yOfPrice(b.high));
      ctx.lineTo(cx, yOfPrice(b.low));
      ctx.stroke();

      const bodyTop = Math.min(yOfPrice(b.o), yOfPrice(b.c));
      const bodyH = Math.max(1.8, Math.abs(yOfPrice(b.c) - yOfPrice(b.o)));
      ctx.fillStyle = col;
      ctx.fillRect(cx - candleW * 0.5, bodyTop, candleW, bodyH);

      if (hasVol && maxV > 0) {
        const vh = (b.v / maxV) * (volBot - volTop);
        ctx.fillStyle = up ? `rgba(91, 224, 181, ${alpha * 0.42})` : `rgba(244, 139, 120, ${alpha * 0.42})`;
        ctx.fillRect(cx - candleW * 0.5, volBot - vh, candleW, vh);
      }
    }

    // 5 周期均线
    ctx.save();
    ctx.beginPath();
    ctx.strokeStyle = "rgba(140, 231, 242, 0.85)";
    ctx.lineWidth = 1.4;
    for (let i = 0; i < bars.length; i++) {
      const st = Math.max(0, i - 4);
      let sum = 0;
      for (let j = st; j <= i; j++) sum += bars[j].c;
      const cx = padL + (bars[i].slot + 0.5) * stepW;
      const cy = yOfPrice(sum / (i - st + 1));
      if (i === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    }
    ctx.stroke();
    ctx.restore();

    const axisTicks = w < 460 ? [0, 7, 12, 21] : [0, 7, 12, 21, 24];
    ctx.font = '10px "SF Mono", Menlo, monospace';
    ctx.fillStyle = "rgba(155, 188, 204, 0.78)";
    ctx.textBaseline = "top";
    for (const off of axisTicks) {
      const x = xOfOffset(off);
      const rawH = 8 + off;
      const hh = Math.floor(rawH % 24);
      const mm = Math.round((rawH - Math.floor(rawH)) * 60);
      const txt = off === 24 ? "次日08:00" : `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}`;
      ctx.textAlign = off === 0 ? "left" : off === 24 ? "right" : "center";
      ctx.fillText(txt, x, volBot + 7);
    }

    ctx.font = '600 11px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const labelY = isNarrow ? volBot + 22 : volBot + 6;
    for (const band of FUSION_BANDS) {
      const x0 = xOfOffset(band.s);
      const x1 = xOfOffset(band.e);
      const bandW = x1 - x0;
      if (band.key === "buffer" && bandW < 110) continue;
      if (bandW < 40) continue;
      const hi = selected === "fused" ? band.key !== "buffer" : band.key === selected;
      ctx.fillStyle = hi ? band.tag : "rgba(130, 160, 176, 0.35)";
      const labelText = bandW < 150 ? band.shortLabel : band.label;
      ctx.fillText(labelText, (x0 + x1) * 0.5, labelY);
    }

    if (activeBar) {
      const cx = padL + (activeBar.slot + 0.5) * stepW;
      const cy = yOfPrice(activeBar.c);
      ctx.save();
      ctx.strokeStyle = "rgba(232, 248, 255, 0.38)";
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx, priceTop);
      ctx.lineTo(cx, volBot);
      ctx.moveTo(padL, cy);
      ctx.lineTo(padL + plotW, cy);
      ctx.stroke();

      ctx.setLineDash([]);
      ctx.fillStyle = "#183948";
      ctx.strokeStyle = "#78c4d6";
      ctx.fillRect(padL + plotW + 2, cy - 9, padR - 4, 18);
      ctx.strokeRect(padL + plotW + 2, cy - 9, padR - 4, 18);
      ctx.fillStyle = "#e8fcff";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(activeBar.c.toFixed(2), padL + plotW + 6, cy);
      ctx.restore();
    }
  }, [activeBar, bars, failed, loading, selected]);

  useEffect(() => {
    drawChart();
    window.addEventListener("resize", drawChart);
    return () => window.removeEventListener("resize", drawChart);
  }, [drawChart]);

  const [noteHours, noteDesc] = SESSION_NOTES[selected];

  return (
    <section className="fusion-session" id="fusion" aria-labelledby="fusion-title">
      <div className="inner fusion-wrap">
        <div className="fusion-header">
          <div className="fusion-heading">
            <h2 id="fusion-title">融合盘</h2>
            <p>24 小时小时级（1H）K 线按北京时间贯通亚盘、欧盘与美盘，以纵向虚线和分区底色区分各交易盘段。</p>
          </div>
          <div className="session-switch" role="group" aria-label="选择研究盘段">
            {(
              [
                ["fused", "融合盘"],
                ["asia", "亚盘"],
                ["europe", "欧盘"],
                ["us", "美盘"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                aria-pressed={selected === key}
                aria-controls="fusion-kline-card"
                onClick={() => {
                  setSelected(key);
                  setHoverSlot(null);
                }}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="fusion-kline-card" id="fusion-kline-card" data-selected={selected}>
          <div className="fusion-topbar">
            <div className="fusion-symbol">
              <strong>京东积存金 24H 融合盘（1H K线）</strong>
              <span>WG-JDAU · 京东金价指数 · CNY/g · 08:00 – 次日 08:00 BJT</span>
            </div>
            <div className="fusion-legend" aria-label="盘段颜色图例">
              <span>
                <i style={{ background: "#57cfe088", border: "1px solid #6bd8e6" }} />
                亚盘 08:00–15:00
              </span>
              <span>
                <i style={{ background: "#8a96e888", border: "1px solid #9ba5e9" }} />
                欧盘 15:00–20:00
              </span>
              <span>
                <i style={{ background: "#e7ba7a88", border: "1px solid #f0be74" }} />
                美盘 20:00–05:00
              </span>
            </div>
          </div>

          <div className="fusion-ohlc-bar" role="status">
            {activeBar ? (
              <>
                <div className="fusion-ohlc-values">
                  <span>{formatBjtMonthDayTime(activeBar.barTime, { withSuffix: true })}</span>
                  <span>
                    开 <b>{activeBar.o.toFixed(2)}</b>
                  </span>
                  <span>
                    高 <b>{activeBar.high.toFixed(2)}</b>
                  </span>
                  <span>
                    低 <b>{activeBar.low.toFixed(2)}</b>
                  </span>
                  <span>
                    收 <b className={activeBar.c >= activeBar.o ? "up" : "down"}>{activeBar.c.toFixed(2)}</b>
                  </span>
                  {activeBar.v > 0 && (
                    <span>
                      量 <b>{activeBar.v.toFixed(0)}</b>
                    </span>
                  )}
                </div>
                <span className="fusion-ohlc-badge">{barSessionLabel(activeBar.slot)}</span>
              </>
            ) : (
              <>
                <div className="fusion-ohlc-values">
                  <span>{loading ? "正在加载真实 1H K 线…" : failed ? "融合盘 K 线读取失败" : "暂无 1H K 线数据"}</span>
                </div>
                <span className="fusion-ohlc-badge">—</span>
              </>
            )}
          </div>

          <div className="fusion-chart-stage">
            <canvas
              className="fusion-kline-canvas"
              ref={canvasRef}
              role="img"
              aria-label="京东积存金 24 小时 1H K 线图，使用纵向虚线和不同背景色区分亚盘、欧盘、美盘时间段"
              onPointerMove={(e) => {
                if (bars.length === 0) return;
                const rect = e.currentTarget.getBoundingClientRect();
                const plotW = Math.max(1, rect.width - 12 - 56);
                const relX = e.clientX - rect.left - 12;
                if (relX < 0 || relX > plotW) return;
                const slot = Math.max(0, Math.min(23, Math.floor((relX / plotW) * 24)));
                setHoverSlot(slot);
              }}
              onPointerLeave={() => setHoverSlot(null)}
            />
          </div>

          <div className="fusion-footer">
            <p className="session-note" role="status">
              <strong>{noteHours}</strong>
              <span>{noteDesc}</span>
            </p>
            <dl className="fusion-stat">
              <dt>活跃窗口</dt>
              <dd className="tone-cyan">{stats.window}</dd>
            </dl>
            <dl className="fusion-stat">
              <dt>区间涨跌 / 振幅</dt>
              <dd className="tone-gold">{stats.rangeText}</dd>
            </dl>
            <dl className="fusion-stat">
              <dt>数据来源</dt>
              <dd>{stats.rule}</dd>
            </dl>
          </div>
        </div>
      </div>
    </section>
  );
});
