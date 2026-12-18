/** 五段式量化研究洁净室产线 2.5D 高精分层合成渲染引擎（复刻全球黄金市场卫星的实景抠图 + 像素级几何标定 + 分层遮挡方法，100% 还原设备并驱动四段透视传送带运转）。 */

import type { ResearchSceneKey } from "./portalData";
import { clamp, lerp } from "./webglPbrEngine";

export type PitCutoff = "before" | "after";

export interface Factory3DController {
  setScene: (key: ResearchSceneKey) => void;
  setCutoff: (val: PitCutoff) => void;
  turn: (dir: number) => void;
  replay: () => void;
  dispose: () => void;
}

interface CameraPreset {
  /** 聚焦中心归一化坐标 X（0..1，对应原图宽度）。 */
  focusX: number;
  /** 聚焦中心归一化坐标 Y（0..1，对应原图高度）。 */
  focusY: number;
  /** 缩放倍率（1.0 为全景 100% 完整展示）。 */
  zoom: number;
}

interface ConveyorSegmentSpec {
  id: string;
  /** 归一化顶边左端（后铝轨左端，对应 2720x1530 实测坐标）。 */
  tl: readonly [number, number];
  /** 归一化顶边右端（后铝轨右端）。 */
  tr: readonly [number, number];
  /** 归一化底边右端（前铝轨右端）。 */
  br: readonly [number, number];
  /** 归一化底边左端（前铝轨左端）。 */
  bl: readonly [number, number];
  /** 在整条产线逻辑进度 [0..1] 上对应的起止区间。 */
  uStart: number;
  uEnd: number;
  /** 载具精灵图在段首与段尾的透视缩放比（相对 1920x1080 基准画幅）。 */
  scaleStart: number;
  scaleEnd: number;
  /** 该段外露滚筒数量（决定透视滚筒密度）。 */
  rollerCount: number;
  /** 位于 PIT 闸门（03 工位）之后，截断拦截时触发下游停机。 */
  afterPitGate: boolean;
}

interface TowerLightSpec {
  scene: ResearchSceneKey;
  x: number;
  /** 红灯（顶层）归一化 Y 坐标。 */
  redY: number;
  /** 黄灯（中层）归一化 Y 坐标。 */
  amberY: number;
  /** 绿灯（底层）归一化 Y 坐标。 */
  greenY: number;
  radius: number;
}

interface FeedbackRelayRoute {
  /** 按传递顺序排列的灯塔索引（从发射端到接收端）。 */
  towers: readonly number[];
  /** 脉冲主色 RGB。 */
  rgb: readonly [number, number, number];
  /** 弧线拱高比例（相对两灯塔水平距离）。 */
  arcLift: number;
  /** 全程单次传递周期（秒）。 */
  periodSec: number;
  /** 相位偏移（0..1）。 */
  phaseOffset: number;
  /** 仅在 PIT 闸门拦截态激活，或仅在正常运行态激活。 */
  mode: "normal" | "blocked";
}

interface StationHitbox {
  scene: Exclude<ResearchSceneKey, "overview">;
  label: string;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

interface FactoryEngineState {
  scene: ResearchSceneKey;
  hoveredScene: Exclude<ResearchSceneKey, "overview"> | null;
  cutoff: PitCutoff;
  focusX: number;
  focusY: number;
  zoom: number;
  targetFocusX: number;
  targetFocusY: number;
  targetZoom: number;
  userPanX: number;
  userPanY: number;
  targetUserPanX: number;
  targetUserPanY: number;
  conveyorPhase: number;
  lastFrameNow: number;
  playStart: number;
  visible: boolean;
  rafId: number;
  reducedMotion: boolean;
}

const ASSET_CLEANPLATE = "/factory-cleanplate.webp";
const ASSET_FG_MASKS = "/factory-fg-masks.webp";
const ASSET_CARRIER = "/factory-carrier.webp";

/** 参考图原始基准分辨率比例（16:9）。 */
const BASE_IMG_W = 1920;
const BASE_IMG_H = 1080;
/** 载具精灵图在 1920x1080 基准画幅下的标准显示尺寸（源自 2720x1530 的 114x54 裁切）。 */
const CARRIER_BASE_W = (114 / 2720) * BASE_IMG_W;
const CARRIER_BASE_H = (54 / 1530) * BASE_IMG_H;

/** 传送带全线运行速度（全线进度/秒）与均匀分布的载具数量。 */
const CONVEYOR_SPEED = 0.085;
const CARRIER_COUNT = 10;

/** 各研究架构视角镜头预设（基于参考图 5 大工位实测归一化中心坐标）。 */
const SCENE_CAMERAS: Record<ResearchSceneKey, CameraPreset> = {
  overview: { focusX: 0.50, focusY: 0.50, zoom: 1.0 },
  ingest: { focusX: 0.14, focusY: 0.50, zoom: 1.95 },
  models: { focusX: 0.20, focusY: 0.51, zoom: 1.92 },
  fusion: { focusX: 0.32, focusY: 0.52, zoom: 1.85 },
  admission: { focusX: 0.54, focusY: 0.60, zoom: 1.52 },
  execution: { focusX: 0.80, focusY: 0.68, zoom: 1.78 },
};

/** HUD 标注锚点（归一化原图坐标，指向各工位顶部核心区）。 */
const SCENE_ANCHORS: Record<ResearchSceneKey, readonly [number, number]> = {
  overview: [0.52, 0.34],
  ingest: [0.10, 0.39],
  models: [0.19, 0.39],
  fusion: [0.31, 0.34],
  admission: [0.54, 0.45],
  execution: [0.83, 0.52],
};

/** 各架构场景聚焦时的 HUD 标注文案。 */
const SCENE_CALLOUTS: Record<ResearchSceneKey, string> = {
  overview: "五段式量化架构 · 全链路闭环",
  ingest: "01 行情接入 · 多市场治理与时效校验",
  models: "02 五层模型塔 · 五路并行推理",
  fusion: "03 PIT 时钟闸门 · LightGBM 融合压合",
  admission: "04 Qlib 质检线 · 样本外回测准入",
  execution: "05 独立风控机械臂 · 影子成交金库",
};

/** PIT 截断验证场景的 HUD 标注文案。 */
const PIT_CUTOFF_CALLOUTS: Record<PitCutoff, string> = {
  before: "09:30:02 截断 · 报价尚未可用（闸门拦截）",
  after: "09:31:00 截断 · 通过 PIT 可见性检查",
};

/** 四段外露传送带的实测归一化透视几何参数（严格校准自 2720x1530 参考图）。 */
const CONVEYOR_SEGMENTS: readonly ConveyorSegmentSpec[] = [
  {
    id: "seg1",
    tl: [286 / 2720, 731 / 1530],
    tr: [373 / 2720, 744 / 1530],
    br: [373 / 2720, 767 / 1530],
    bl: [286 / 2720, 754 / 1530],
    uStart: 0.04,
    uEnd: 0.135,
    scaleStart: 0.47,
    scaleEnd: 0.52,
    rollerCount: 7,
    afterPitGate: false,
  },
  {
    id: "seg2",
    tl: [520 / 2720, 768 / 1530],
    tr: [626 / 2720, 785 / 1530],
    br: [625 / 2720, 811 / 1530],
    bl: [520 / 2720, 793 / 1530],
    uStart: 0.21,
    uEnd: 0.315,
    scaleStart: 0.56,
    scaleEnd: 0.62,
    rollerCount: 8,
    afterPitGate: false,
  },
  {
    id: "seg3",
    tl: [856 / 2720, 822 / 1530],
    tr: [1065 / 2720, 858 / 1530],
    br: [1063 / 2720, 891 / 1530],
    bl: [856 / 2720, 853 / 1530],
    uStart: 0.39,
    uEnd: 0.555,
    scaleStart: 0.68,
    scaleEnd: 0.79,
    rollerCount: 13,
    afterPitGate: true,
  },
  {
    id: "seg4",
    tl: [1770 / 2720, 984 / 1530],
    tr: [2083 / 2720, 1041 / 1530],
    br: [2079 / 2720, 1091 / 1530],
    bl: [1770 / 2720, 1035 / 1530],
    uStart: 0.72,
    uEnd: 0.945,
    scaleStart: 0.92,
    scaleEnd: 1.05,
    rollerCount: 16,
    afterPitGate: true,
  },
];

/** 设备顶部三色信号灯塔实测归一化坐标（顶红 / 中黄 / 底绿，严格校准自 2720x1530 参考图）。 */
const TOWER_LIGHTS: readonly TowerLightSpec[] = [
  { scene: "ingest", x: 228 / 2720, redY: 592 / 1530, amberY: 605 / 1530, greenY: 618 / 1530, radius: 0.011 },
  { scene: "models", x: 544 / 2720, redY: 588 / 1530, amberY: 602 / 1530, greenY: 615 / 1530, radius: 0.011 },
  { scene: "fusion", x: 943 / 2720, redY: 630 / 1530, amberY: 644 / 1530, greenY: 658 / 1530, radius: 0.013 },
  { scene: "admission", x: 1179 / 2720, redY: 678 / 1530, amberY: 694 / 1530, greenY: 710 / 1530, radius: 0.013 },
  { scene: "admission", x: 1758 / 2720, redY: 748 / 1530, amberY: 766 / 1530, greenY: 784 / 1530, radius: 0.015 },
  { scene: "execution", x: 2212 / 2720, redY: 812 / 1530, amberY: 832 / 1530, greenY: 852 / 1530, radius: 0.016 },
];

/** 按真实量化架构定义的信号灯反馈链路（仅存在真实回流的节点间建立光脉冲传递，01 行情接入为纯上游采集源，不接收反馈）：
 *  1. 研究准入回流（青蓝）：04 Qlib 准入(左塔) → 03 PIT 融合 → 02 模型与因子（对应 03 ⇄ 04 及注册模型回流模型层）
 *  2. 影子账本回流模型层（琥珀金）：05 决策执行 → 02 模型与因子（高位单弧直达模型层，不经过 04/03/01）
 *  （05 影子账本 → 独立风控为同工位自闭环，在 05 灯塔自身以局部脉冲环体现；PIT 拦截时仅 03 闸门红灯告警，不反向回传至 01）
 */
const FEEDBACK_ROUTES: readonly FeedbackRelayRoute[] = [
  // 反馈 1（青蓝）：04 Qlib 准入 -> 03 PIT 融合 -> 02 五路模型
  { towers: [3, 2, 1], rgb: [92, 232, 255], arcLift: 0.18, periodSec: 3.0, phaseOffset: 0.0, mode: "normal" },
  // 反馈 2（琥珀金）：05 决策执行（账本） -> 直达 02 五路模型
  { towers: [5, 1], rgb: [255, 198, 92], arcLift: 0.17, periodSec: 3.8, phaseOffset: 0.42, mode: "normal" },
];

/** 五座设备工位的可点击命中热区（归一化原图坐标，实测自 2720x1530 参考图）。 */
const STATION_HITBOXES: readonly StationHitbox[] = [
  { scene: "ingest", label: "01 行情接入", x0: 0.050, y0: 0.375, x1: 0.128, y1: 0.600 },
  { scene: "models", label: "02 模型因子", x0: 0.130, y0: 0.380, x1: 0.220, y1: 0.630 },
  { scene: "fusion", label: "03 PIT 融合", x0: 0.226, y0: 0.305, x1: 0.368, y1: 0.680 },
  { scene: "admission", label: "04 Qlib 准入", x0: 0.386, y0: 0.435, x1: 0.682, y1: 0.820 },
  { scene: "execution", label: "05 决策执行", x0: 0.752, y0: 0.520, x1: 0.928, y1: 0.940 },
];

/** 异步加载图像资产，在无 Image 构造函数或加载失败时安全降级。 */
function loadImageAsset(src: string, onLoad: () => void): HTMLImageElement | null {
  if (typeof Image === "undefined") return null;
  const img = new Image();
  img.decoding = "async";
  img.onload = onLoad;
  img.src = src;
  return img;
}

/** 计算包含缩放与平移的归一化原图区域到画布坐标的映射参数（保持 16:9 完整裁切不留黑边）。 */
function computeViewportTransform(
  canvasW: number,
  canvasH: number,
  focusX: number,
  focusY: number,
  zoom: number
): { drawX: number; drawY: number; drawW: number; drawH: number } {
  const imgAspect = BASE_IMG_W / BASE_IMG_H;
  const viewAspect = canvasW / Math.max(1, canvasH);
  // Cover 模式：保证画面铺满容器，无变形拉伸
  const baseW = viewAspect >= imgAspect ? canvasW : canvasH * imgAspect;
  const baseH = baseW / imgAspect;
  const drawW = baseW * zoom;
  const drawH = baseH * zoom;

  const rawX = canvasW * 0.5 - focusX * drawW;
  const rawY = canvasH * 0.5 - focusY * drawH;

  // 边界夹紧：防止缩放或平移露出画布边缘空白
  const minX = Math.min(0, canvasW - drawW);
  const maxX = Math.max(0, (canvasW - drawW) * 0.5);
  const minY = Math.min(0, canvasH - drawH);
  const maxY = Math.max(0, (canvasH - drawH) * 0.5);

  return {
    drawX: clamp(rawX, minX, maxX),
    drawY: clamp(rawY, minY, maxY),
    drawW,
    drawH,
  };
}

/** 挂载五段式量化研究洁净室产线 2.5D 高精渲染引擎。 */
export function mountFactory3D(
  auditCanvas: HTMLCanvasElement,
  auditHud: HTMLCanvasElement,
  labEl: HTMLElement | null,
  onSelectScene?: (key: ResearchSceneKey) => void
): Factory3DController {
  const rawCtx = auditCanvas.getContext("2d");
  // 在 jsdom 测试桩中 getContext("2d") 可能返回 null 或非 2D 上下文，按需做能力检测
  const ctx: CanvasRenderingContext2D | null =
    rawCtx && typeof rawCtx.drawImage === "function" && typeof rawCtx.save === "function" ? rawCtx : null;
  const hudCtx = auditHud.getContext("2d");

  const reducedMotion =
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const state: FactoryEngineState = {
    scene: "overview",
    hoveredScene: null,
    cutoff: "after",
    focusX: SCENE_CAMERAS.overview.focusX,
    focusY: SCENE_CAMERAS.overview.focusY,
    zoom: SCENE_CAMERAS.overview.zoom,
    targetFocusX: SCENE_CAMERAS.overview.focusX,
    targetFocusY: SCENE_CAMERAS.overview.focusY,
    targetZoom: SCENE_CAMERAS.overview.zoom,
    userPanX: 0,
    userPanY: 0,
    targetUserPanX: 0,
    targetUserPanY: 0,
    conveyorPhase: 0,
    lastFrameNow: 0,
    playStart: typeof performance !== "undefined" ? performance.now() : 0,
    visible: true,
    rafId: 0,
    reducedMotion,
  };

  let disposed = false;
  let canvasW = 0;
  let canvasH = 0;
  let dpr = 1;

  const scheduleStaticRedraw = (): void => {
    if (!disposed) renderFrame(typeof performance !== "undefined" ? performance.now() : 0);
  };

  const cleanplateImg = loadImageAsset(ASSET_CLEANPLATE, scheduleStaticRedraw);
  const fgMasksImg = loadImageAsset(ASSET_FG_MASKS, scheduleStaticRedraw);
  const carrierImg = loadImageAsset(ASSET_CARRIER, scheduleStaticRedraw);

  function resizeCanvases(): boolean {
    const rect = auditCanvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width || 640));
    const h = Math.max(1, Math.round(rect.height || 360));
    const nextDpr = Math.min(typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1, 2);
    if (w !== canvasW || h !== canvasH || nextDpr !== dpr) {
      canvasW = w;
      canvasH = h;
      dpr = nextDpr;
      auditCanvas.width = Math.round(w * dpr);
      auditCanvas.height = Math.round(h * dpr);
      auditHud.width = Math.round(w * dpr);
      auditHud.height = Math.round(h * dpr);
      return true;
    }
    return false;
  }

  /** 将归一化原图坐标 (nx, ny) 投影为画布像素坐标。 */
  function toScreen(
    nx: number,
    ny: number,
    vp: { drawX: number; drawY: number; drawW: number; drawH: number }
  ): [number, number] {
    return [vp.drawX + nx * vp.drawW, vp.drawY + ny * vp.drawH];
  }

  /** 在指定传送带段内绘制同步透视滚动的金属滚筒与履带阴影。 */
  function drawSegmentRollers(
    c: CanvasRenderingContext2D,
    seg: ConveyorSegmentSpec,
    vp: { drawX: number; drawY: number; drawW: number; drawH: number },
    phase: number,
    halted: boolean
  ): void {
    const [tlx, tly] = toScreen(seg.tl[0], seg.tl[1], vp);
    const [trx, try_] = toScreen(seg.tr[0], seg.tr[1], vp);
    const [brx, bry] = toScreen(seg.br[0], seg.br[1], vp);
    const [blx, bly] = toScreen(seg.bl[0], seg.bl[1], vp);

    c.save();
    c.beginPath();
    c.moveTo(tlx, tly);
    c.lineTo(trx, try_);
    c.lineTo(brx, bry);
    c.lineTo(blx, bly);
    c.closePath();
    c.clip();

    // 按当前段世界进度跨度换算滚筒相位，保证滚筒线速度与载具 100% 同步无打滑
    const segSpan = seg.uEnd - seg.uStart;
    const rollerStep = segSpan / seg.rollerCount;
    const localPhase = ((phase % rollerStep) + rollerStep) % rollerStep;
    const fracOffset = localPhase / segSpan;

    const skewPx = Math.max(4, (bry - try_) * 0.32);

    for (let i = -1; i <= seg.rollerCount + 1; i++) {
      const t = i / seg.rollerCount + fracOffset;
      if (t < -0.12 || t > 1.12) continue;

      const xTop = lerp(tlx, trx, t) + skewPx * 0.45;
      const yTop = lerp(tly, try_, t);
      const xBot = lerp(blx, brx, t) - skewPx * 0.45;
      const yBot = lerp(bly, bry, t);
      const scale = lerp(seg.scaleStart, seg.scaleEnd, clamp(t, 0, 1));
      const rollerW = Math.max(1.4, 3.2 * scale * (vp.drawW / BASE_IMG_W));

      // 滚筒深色底影
      c.strokeStyle = "rgba(7, 11, 16, 0.72)";
      c.lineWidth = rollerW * 1.45;
      c.beginPath();
      c.moveTo(xTop + rollerW * 0.4, yTop + 1);
      c.lineTo(xBot + rollerW * 0.4, yBot + 1);
      c.stroke();

      // 金属滚筒高光圆柱面
      c.strokeStyle = halted ? "rgba(148, 162, 174, 0.48)" : "rgba(196, 214, 228, 0.72)";
      c.lineWidth = rollerW;
      c.beginPath();
      c.moveTo(xTop, yTop);
      c.lineTo(xBot, yBot);
      c.stroke();
    }

    c.restore();
  }

  /** 在指定传送带段内绘制透视缩放的同源实景 PCB 载具（含底部接触阴影）。 */
  function drawSegmentCarriers(
    c: CanvasRenderingContext2D,
    seg: ConveyorSegmentSpec,
    vp: { drawX: number; drawY: number; drawW: number; drawH: number },
    phase: number
  ): void {
    const carrierReady = Boolean(carrierImg && carrierImg.complete && carrierImg.naturalWidth > 0);
    const [tlx, tly] = toScreen(seg.tl[0], seg.tl[1], vp);
    const [trx, try_] = toScreen(seg.tr[0], seg.tr[1], vp);
    const [brx, bry] = toScreen(seg.br[0], seg.br[1], vp);
    const [blx, bly] = toScreen(seg.bl[0], seg.bl[1], vp);

    // 裁剪区严格对齐左右门框开口，避免载具外溢到机台外壳面板，同时由前景遮罩完成门框边缘融合
    const padYTop = Math.max(12, (bry - try_) * 0.55);
    const padYBot = Math.max(8, (bry - try_) * 0.25);

    c.save();
    c.beginPath();
    c.moveTo(tlx, tly - padYTop);
    c.lineTo(trx, try_ - padYTop);
    c.lineTo(brx, bry + padYBot);
    c.lineTo(blx, bly + padYBot);
    c.closePath();
    c.clip();

    const segSpan = seg.uEnd - seg.uStart;
    const margin = 0.065;
    const imgScale = vp.drawW / BASE_IMG_W;

    for (let i = 0; i < CARRIER_COUNT; i++) {
      const u = (phase + i / CARRIER_COUNT) % 1;
      if (u < seg.uStart - margin || u > seg.uEnd + margin) continue;

      const t = (u - seg.uStart) / segSpan;
      const cx = lerp((tlx + blx) * 0.5, (trx + brx) * 0.5, t);
      const cy = lerp((tly + bly) * 0.5, (try_ + bry) * 0.5, t);
      const pScale = lerp(seg.scaleStart, seg.scaleEnd, clamp(t, 0, 1)) * imgScale;

      const cw = CARRIER_BASE_W * pScale;
      const ch = CARRIER_BASE_H * pScale;

      // 载具底部柔和接触阴影，贴合铝轨槽内光影
      c.save();
      c.fillStyle = "rgba(6, 10, 15, 0.42)";
      c.beginPath();
      c.ellipse(cx, cy + ch * 0.16, cw * 0.44, ch * 0.24, 0.17, 0, Math.PI * 2);
      c.fill();
      c.restore();

      if (carrierReady && carrierImg) {
        c.drawImage(carrierImg, cx - cw * 0.5, cy - ch * 0.56, cw, ch);
      } else {
        // 图片尚未解码完成时的轻量占位
        c.fillStyle = "rgba(44, 118, 86, 0.9)";
        c.fillRect(cx - cw * 0.38, cy - ch * 0.3, cw * 0.76, ch * 0.55);
      }
    }

    c.restore();
  }

  /** 在设备三色信号灯塔间绘制反馈信号接力传递（灯塔分层点亮 + 光学脉冲弧线 + 抵达涟漪）与 PIT 拦截光幕。 */
  function drawStatusAccents(
    c: CanvasRenderingContext2D,
    vp: { drawX: number; drawY: number; drawW: number; drawH: number },
    elapsedSec: number,
    gateBlocked: boolean
  ): void {
    const pulse = 0.72 + 0.28 * Math.sin(elapsedSec * 3.2);
    const activeMode = gateBlocked ? "blocked" : "normal";

    // 记录每座灯塔当前是否被反馈脉冲击中（用于触发灯塔对应灯层高亮与光环扩散）
    const towerExcite: Array<{ strength: number; rgb: readonly [number, number, number]; ripple: number }> =
      TOWER_LIGHTS.map(() => ({ strength: 0, rgb: [92, 232, 186], ripple: 0 }));

    c.save();
    c.globalCompositeOperation = "lighter";

    // 1) 绘制各条信号灯反馈接力弧线与流动光脉冲
    for (const route of FEEDBACK_ROUTES) {
      if (route.mode !== activeMode) continue;
      const hops = route.towers.length - 1;
      if (hops <= 0) continue;

      const [cr, cg, cb] = route.rgb;
      const cyclePos = ((elapsedSec / route.periodSec + route.phaseOffset) % 1 + 1) % 1;
      const globalHop = cyclePos * hops;
      const activeHopIdx = Math.min(hops - 1, Math.floor(globalHop));
      const hopT = globalHop - activeHopIdx;

      for (let h = 0; h < hops; h++) {
        const fromIdx = route.towers[h];
        const toIdx = route.towers[h + 1];
        const fromTower = TOWER_LIGHTS[fromIdx];
        const toTower = TOWER_LIGHTS[toIdx];
        const [x0, y0] = toScreen(fromTower.x, fromTower.amberY, vp);
        const [x1, y1] = toScreen(toTower.x, toTower.amberY, vp);
        const span = Math.hypot(x1 - x0, y1 - y0);
        const cx = (x0 + x1) * 0.5;
        const cy = Math.min(y0, y1) - span * route.arcLift;

        // 细微的信号灯反馈引导虚线弧（让反馈路径清晰可辨且不抢设备主体）
        c.save();
        c.strokeStyle = `rgba(${cr}, ${cg}, ${cb}, ${gateBlocked ? 0.34 : 0.22})`;
        c.lineWidth = Math.max(1.0, vp.drawW * 0.0011);
        c.setLineDash([4, 5]);
        c.lineDashOffset = elapsedSec * 18;
        c.beginPath();
        c.moveTo(x0, y0);
        c.quadraticCurveTo(cx, cy, x1, y1);
        c.stroke();
        c.restore();

        // 当前活跃跳段：绘制带拖尾的反馈信号光脉冲
        if (h === activeHopIdx) {
          const evalQuad = (t: number): [number, number] => {
            const mt = 1 - t;
            return [
              mt * mt * x0 + 2 * mt * t * cx + t * t * x1,
              mt * mt * y0 + 2 * mt * t * cy + t * t * y1,
            ];
          };

          // 渐隐拖尾弧段
          const tailSteps = 10;
          const tailLen = 0.28;
          for (let s = 0; s < tailSteps; s++) {
            const tA = clamp(hopT - (s / tailSteps) * tailLen, 0, 1);
            const tB = clamp(hopT - ((s + 1) / tailSteps) * tailLen, 0, 1);
            if (tA <= tB) continue;
            const [ax, ay] = evalQuad(tA);
            const [bx, by] = evalQuad(tB);
            const alpha = (1 - s / tailSteps) * 0.78;
            c.strokeStyle = `rgba(${cr}, ${cg}, ${cb}, ${alpha.toFixed(3)})`;
            c.lineWidth = Math.max(1.8, vp.drawW * 0.0024 * (1 - s / tailSteps * 0.6));
            c.beginPath();
            c.moveTo(ax, ay);
            c.lineTo(bx, by);
            c.stroke();
          }

          // 脉冲头部高亮光核
          const [px, py] = evalQuad(hopT);
          const headR = Math.max(4, vp.drawW * 0.0075);
          const headGrad = c.createRadialGradient(px, py, 0, px, py, headR);
          headGrad.addColorStop(0, "rgba(255, 255, 255, 0.96)");
          headGrad.addColorStop(0.35, `rgba(${cr}, ${cg}, ${cb}, 0.85)`);
          headGrad.addColorStop(1, `rgba(${cr}, ${cg}, ${cb}, 0)`);
          c.fillStyle = headGrad;
          c.beginPath();
          c.arc(px, py, headR, 0, Math.PI * 2);
          c.fill();

          // 发射端与接收端灯塔触发接力响应
          if (hopT < 0.22) {
            const sOut = 1 - hopT / 0.22;
            if (sOut > towerExcite[fromIdx].strength) {
              towerExcite[fromIdx] = { strength: sOut, rgb: route.rgb, ripple: hopT / 0.22 };
            }
          }
          if (hopT > 0.72) {
            const sIn = (hopT - 0.72) / 0.28;
            if (sIn > towerExcite[toIdx].strength) {
              towerExcite[toIdx] = { strength: sIn, rgb: route.rgb, ripple: 1 - sIn };
            }
          }
        }
      }
    }

    // 2) 绘制 6 座信号灯塔的分层状态灯与反馈抵达扩散环
    for (let idx = 0; idx < TOWER_LIGHTS.length; idx++) {
      const light = TOWER_LIGHTS[idx];
      const excite = towerExcite[idx];
      const isFocused = state.scene === "overview" || state.scene === light.scene;
      const isAlert = gateBlocked && light.scene === "fusion";
      const isDownstreamHalted = gateBlocked && (light.scene === "admission" || light.scene === "execution");

      // 根据状态点亮对应灯层：告警点亮顶红、反馈中继点亮中黄、正常运行点亮底绿
      const targetY = isAlert ? light.redY : excite.strength > 0.15 ? light.amberY : light.greenY;
      const [lx, ly] = toScreen(light.x, targetY, vp);
      const baseR = light.radius * vp.drawW;
      const r = baseR * (isAlert ? 1.55 : excite.strength > 0.15 ? 1.25 + excite.strength * 0.65 : isFocused ? 1.0 : 0.65);

      const grad = c.createRadialGradient(lx, ly, 0, lx, ly, r);
      if (isAlert) {
        grad.addColorStop(0, `rgba(255, 118, 72, ${(0.72 * pulse).toFixed(3)})`);
        grad.addColorStop(0.45, `rgba(255, 72, 48, ${(0.34 * pulse).toFixed(3)})`);
        grad.addColorStop(1, "rgba(255, 72, 48, 0)");
      } else if (excite.strength > 0.15) {
        const [er, eg, eb] = excite.rgb;
        grad.addColorStop(0, `rgba(255, 255, 255, ${(0.75 * excite.strength).toFixed(3)})`);
        grad.addColorStop(0.35, `rgba(${er}, ${eg}, ${eb}, ${(0.62 * excite.strength).toFixed(3)})`);
        grad.addColorStop(1, `rgba(${er}, ${eg}, ${eb}, 0)`);
      } else if (isDownstreamHalted) {
        grad.addColorStop(0, "rgba(255, 178, 92, 0.18)");
        grad.addColorStop(1, "rgba(255, 178, 92, 0)");
      } else if (isFocused) {
        grad.addColorStop(0, `rgba(88, 236, 172, ${(0.42 * pulse).toFixed(3)})`);
        grad.addColorStop(0.55, `rgba(72, 212, 186, ${(0.15 * pulse).toFixed(3)})`);
        grad.addColorStop(1, "rgba(72, 212, 186, 0)");
      } else {
        grad.addColorStop(0, "rgba(110, 220, 188, 0.16)");
        grad.addColorStop(1, "rgba(110, 220, 188, 0)");
      }
      c.fillStyle = grad;
      c.beginPath();
      c.arc(lx, ly, r, 0, Math.PI * 2);
      c.fill();

      // 05 决策执行（影子账本 → 独立风控自闭环）：常态下在 05 灯塔自身周期性释放琥珀色局部自闭环波纹
      if (!gateBlocked && light.scene === "execution") {
        const selfCycle = (elapsedSec * 0.55) % 1;
        const selfAlpha = Math.sin(selfCycle * Math.PI) * 0.52;
        if (selfAlpha > 0.05) {
          const selfRingR = baseR * (0.65 + selfCycle * 1.45);
          c.strokeStyle = `rgba(255, 198, 92, ${selfAlpha.toFixed(3)})`;
          c.lineWidth = Math.max(1.2, vp.drawW * 0.0014);
          c.beginPath();
          c.arc(lx, ly, selfRingR, 0, Math.PI * 2);
          c.stroke();
        }
      }

      // 脉冲抵达灯塔时的同心无线电扩散波纹
      if (excite.strength > 0.15) {
        const [er, eg, eb] = excite.rgb;
        const ringR = baseR * (0.7 + excite.ripple * 1.65);
        c.strokeStyle = `rgba(${er}, ${eg}, ${eb}, ${(excite.strength * 0.65).toFixed(3)})`;
        c.lineWidth = Math.max(1.2, vp.drawW * 0.0014);
        c.beginPath();
        c.arc(lx, ly, ringR, 0, Math.PI * 2);
        c.stroke();
      }
    }

    // 3) PIT 截断拦截时，在 03 工位出口门框叠加琥珀色拦截光幕
    if (gateBlocked) {
      const seg3 = CONVEYOR_SEGMENTS[2];
      const [gx, gyTop] = toScreen(seg3.tl[0], seg3.tl[1] - 0.015, vp);
      const [, gyBot] = toScreen(seg3.bl[0], seg3.bl[1] + 0.008, vp);
      const beamW = Math.max(4, vp.drawW * 0.005);
      const grad = c.createLinearGradient(gx - beamW, gyTop, gx + beamW, gyTop);
      grad.addColorStop(0, "rgba(255, 152, 72, 0)");
      grad.addColorStop(0.5, `rgba(255, 178, 92, ${(0.68 * pulse).toFixed(3)})`);
      grad.addColorStop(1, "rgba(255, 152, 72, 0)");
      c.fillStyle = grad;
      c.fillRect(gx - beamW, gyTop, beamW * 2, gyBot - gyTop);
    }

    c.restore();
  }

  /** 绘制前景 HUD 标注文案胶囊（带锚点引线）。 */
  function drawHud(
    vp: { drawX: number; drawY: number; drawW: number; drawH: number },
    gateBlocked: boolean
  ): void {
    if (!hudCtx) return;
    hudCtx.save();
    if (typeof hudCtx.setTransform === "function") {
      hudCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    hudCtx.clearRect(0, 0, canvasW, canvasH);

    const text = state.scene === "fusion" ? PIT_CUTOFF_CALLOUTS[state.cutoff] : SCENE_CALLOUTS[state.scene];
    const anchor = SCENE_ANCHORS[state.scene];
    const [ax, ay] = toScreen(anchor[0], anchor[1], vp);

    hudCtx.font = "600 12px 'SF Pro Display', 'PingFang SC', system-ui, sans-serif";
    const textW = hudCtx.measureText(text).width;
    const pillW = textW + 24;
    const pillH = 28;
    const pad = 14;
    const px = clamp(ax - pillW * 0.5, pad, Math.max(pad, canvasW - pillW - pad));
    const py = clamp(ay - 52, pad, Math.max(pad, canvasH - pillH - pad));

    const accent = gateBlocked ? "#ff9e5e" : "#7ee6ff";

    // 锚点引线与圆点
    hudCtx.strokeStyle = gateBlocked ? "rgba(255, 158, 94, 0.72)" : "rgba(126, 230, 255, 0.68)";
    hudCtx.lineWidth = 1.25;
    hudCtx.beginPath();
    hudCtx.moveTo(ax, ay);
    hudCtx.lineTo(px + pillW * 0.5, py + pillH);
    hudCtx.stroke();

    hudCtx.fillStyle = accent;
    hudCtx.beginPath();
    hudCtx.arc(ax, ay, 3.2, 0, Math.PI * 2);
    hudCtx.fill();

    // 胶囊底板
    hudCtx.fillStyle = "rgba(8, 22, 34, 0.84)";
    hudCtx.strokeStyle = gateBlocked ? "rgba(255, 158, 94, 0.78)" : "rgba(126, 230, 255, 0.52)";
    hudCtx.lineWidth = 1;
    hudCtx.beginPath();
    if (typeof hudCtx.roundRect === "function") {
      hudCtx.roundRect(px, py, pillW, pillH, 6);
    } else {
      hudCtx.rect(px, py, pillW, pillH);
    }
    hudCtx.fill();
    hudCtx.stroke();

    hudCtx.fillStyle = "#eef9ff";
    hudCtx.textAlign = "left";
    hudCtx.textBaseline = "middle";
    hudCtx.fillText(text, px + 12, py + pillH * 0.5 + 0.5);

    // 鼠标悬停到其他设备时，在其顶部绘制轻量交互提示框，强化可点击反馈
    if (state.hoveredScene && state.hoveredScene !== state.scene) {
      const box = STATION_HITBOXES.find((b) => b.scene === state.hoveredScene);
      if (box) {
        const [bx0, by0] = toScreen(box.x0, box.y0, vp);
        const [bx1, by1] = toScreen(box.x1, box.y1, vp);
        const bw = bx1 - bx0;
        const corner = Math.max(8, Math.min(18, bw * 0.12));

        // 四角工业取景折角框（不遮挡设备本体）
        hudCtx.strokeStyle = "rgba(126, 230, 255, 0.82)";
        hudCtx.lineWidth = 1.8;
        hudCtx.beginPath();
        hudCtx.moveTo(bx0, by0 + corner); hudCtx.lineTo(bx0, by0); hudCtx.lineTo(bx0 + corner, by0);
        hudCtx.moveTo(bx1 - corner, by0); hudCtx.lineTo(bx1, by0); hudCtx.lineTo(bx1, by0 + corner);
        hudCtx.moveTo(bx0, by1 - corner); hudCtx.lineTo(bx0, by1); hudCtx.lineTo(bx0 + corner, by1);
        hudCtx.moveTo(bx1 - corner, by1); hudCtx.lineTo(bx1, by1); hudCtx.lineTo(bx1, by1 - corner);
        hudCtx.stroke();

        const tip = `点击聚焦 · ${box.label}`;
        hudCtx.font = "500 11px 'SF Pro Display', 'PingFang SC', system-ui, sans-serif";
        const tw = hudCtx.measureText(tip).width + 18;
        const th = 22;
        const tx = clamp((bx0 + bx1 - tw) * 0.5, 8, Math.max(8, canvasW - tw - 8));
        const ty = clamp(by0 - th - 6, 8, Math.max(8, canvasH - th - 8));
        hudCtx.fillStyle = "rgba(8, 22, 34, 0.88)";
        hudCtx.strokeStyle = "rgba(126, 230, 255, 0.62)";
        hudCtx.lineWidth = 1;
        hudCtx.beginPath();
        if (typeof hudCtx.roundRect === "function") {
          hudCtx.roundRect(tx, ty, tw, th, 5);
        } else {
          hudCtx.rect(tx, ty, tw, th);
        }
        hudCtx.fill();
        hudCtx.stroke();
        hudCtx.fillStyle = "#dcf6ff";
        hudCtx.fillText(tip, tx + 9, ty + th * 0.5 + 0.5);
      }
    }

    hudCtx.restore();
  }

  function renderFrame(now: number): void {
    resizeCanvases();

    const dtSec = state.lastFrameNow > 0 ? clamp((now - state.lastFrameNow) / 1000, 0, 0.08) : 0;
    state.lastFrameNow = now;
    const elapsedSec = (now - state.playStart) / 1000;

    // 镜头平滑插值
    const camLerp = state.reducedMotion ? 1 : clamp(dtSec * 6.5, 0.08, 0.35);
    state.focusX = lerp(state.focusX, state.targetFocusX, camLerp);
    state.focusY = lerp(state.focusY, state.targetFocusY, camLerp);
    state.zoom = lerp(state.zoom, state.targetZoom, camLerp);
    state.userPanX = lerp(state.userPanX, state.targetUserPanX, camLerp);
    state.userPanY = lerp(state.userPanY, state.targetUserPanY, camLerp);

    const gateBlocked = state.scene === "fusion" && state.cutoff === "before";
    if (!state.reducedMotion && dtSec > 0) {
      const speedScale = gateBlocked ? 0.0 : 1.0;
      state.conveyorPhase = (state.conveyorPhase + dtSec * CONVEYOR_SPEED * speedScale) % 1;
    }

    const effFocusX = clamp(state.focusX + state.userPanX, 0.05, 0.95);
    const effFocusY = clamp(state.focusY + state.userPanY, 0.08, 0.92);
    const vp = computeViewportTransform(canvasW, canvasH, effFocusX, effFocusY, state.zoom);

    if (ctx) {
      ctx.save();
      if (typeof ctx.setTransform === "function") {
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
      ctx.clearRect(0, 0, canvasW, canvasH);

      const cleanReady = Boolean(cleanplateImg && cleanplateImg.complete && cleanplateImg.naturalWidth > 0);
      if (cleanReady && cleanplateImg) {
        ctx.drawImage(cleanplateImg, vp.drawX, vp.drawY, vp.drawW, vp.drawH);
      } else {
        ctx.fillStyle = "#b8c3ce";
        ctx.fillRect(0, 0, canvasW, canvasH);
      }

      // 分层合成：1) 透视金属滚筒 -> 2) 同源实景 PCB 载具 -> 3) 前景机台门框与前铝轨遮罩
      for (const seg of CONVEYOR_SEGMENTS) {
        const segHalted = gateBlocked && seg.afterPitGate;
        drawSegmentRollers(ctx, seg, vp, state.conveyorPhase, segHalted);
        drawSegmentCarriers(ctx, seg, vp, state.conveyorPhase);
      }

      const fgReady = Boolean(fgMasksImg && fgMasksImg.complete && fgMasksImg.naturalWidth > 0);
      if (fgReady && fgMasksImg) {
        ctx.drawImage(fgMasksImg, vp.drawX, vp.drawY, vp.drawW, vp.drawH);
      }

      drawStatusAccents(ctx, vp, elapsedSec, gateBlocked);
      ctx.restore();
    }

    drawHud(vp, gateBlocked);
  }

  function loop(now: number): void {
    if (disposed) return;
    if (state.visible) {
      renderFrame(now);
    }
    state.rafId = typeof requestAnimationFrame !== "undefined" ? requestAnimationFrame(loop) : 0;
  }

  /** 根据画布局部坐标反算归一化原图坐标并命中检测 5 座设备工位。 */
  function hitTestStation(clientX: number, clientY: number): Exclude<ResearchSceneKey, "overview"> | null {
    const rect = auditCanvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const localX = clientX - rect.left;
    const localY = clientY - rect.top;
    const effFocusX = clamp(state.focusX + state.userPanX, 0.05, 0.95);
    const effFocusY = clamp(state.focusY + state.userPanY, 0.08, 0.92);
    const vp = computeViewportTransform(canvasW || rect.width, canvasH || rect.height, effFocusX, effFocusY, state.zoom);
    const nx = (localX - vp.drawX) / Math.max(1, vp.drawW);
    const ny = (localY - vp.drawY) / Math.max(1, vp.drawH);
    for (const box of STATION_HITBOXES) {
      if (nx >= box.x0 && nx <= box.x1 && ny >= box.y0 && ny <= box.y1) {
        return box.scene;
      }
    }
    return null;
  }

  function applyScene(key: ResearchSceneKey, notify: boolean): void {
    state.scene = key;
    const preset = SCENE_CAMERAS[key] ?? SCENE_CAMERAS.overview;
    state.targetFocusX = preset.focusX;
    state.targetFocusY = preset.focusY;
    state.targetZoom = preset.zoom;
    state.targetUserPanX = 0;
    state.targetUserPanY = 0;
    if (notify) {
      onSelectScene?.(key);
    }
    renderFrame(typeof performance !== "undefined" ? performance.now() : 0);
  }

  // 指针点击选择设备 + 拖拽平移视角（移动距离 < 6px 视为点击设备，>= 6px 视为拖拽浏览）
  let dragging = false;
  let lastPtrX = 0;
  let lastPtrY = 0;
  let movedDist = 0;

  const onPointerDown = (ev: PointerEvent): void => {
    dragging = true;
    lastPtrX = ev.clientX;
    lastPtrY = ev.clientY;
    movedDist = 0;
    auditCanvas.style.cursor = "grabbing";
  };

  const onPointerMove = (ev: PointerEvent): void => {
    if (dragging) {
      const dx = ev.clientX - lastPtrX;
      const dy = ev.clientY - lastPtrY;
      lastPtrX = ev.clientX;
      lastPtrY = ev.clientY;
      movedDist += Math.hypot(dx, dy);
      if (movedDist >= 6) {
        const panStep = 0.0012 / Math.max(1, state.zoom);
        state.targetUserPanX = clamp(state.targetUserPanX - dx * panStep, -0.24, 0.24);
        state.targetUserPanY = clamp(state.targetUserPanY - dy * panStep, -0.14, 0.14);
        if (state.zoom < 1.15) {
          state.targetZoom = 1.16;
        }
      }
      return;
    }

    // 非拖拽态悬停命中检测：切换指针样式并更新悬停高亮框
    const hit = hitTestStation(ev.clientX, ev.clientY);
    if (hit !== state.hoveredScene) {
      state.hoveredScene = hit;
      auditCanvas.style.cursor = hit ? "pointer" : "grab";
      if (state.reducedMotion) {
        renderFrame(typeof performance !== "undefined" ? performance.now() : 0);
      }
    }
  };

  const onPointerUp = (ev: PointerEvent): void => {
    if (!dragging) return;
    dragging = false;
    const hit = hitTestStation(ev.clientX, ev.clientY);
    auditCanvas.style.cursor = hit ? "pointer" : "grab";

    if (movedDist < 6) {
      if (hit) {
        // 点击已聚焦设备时返回全景，点击其他设备时聚焦该设备
        const nextScene: ResearchSceneKey = hit === state.scene ? "overview" : hit;
        applyScene(nextScene, true);
      } else if (state.scene !== "overview") {
        // 聚焦状态下点击洁净室空白处返回全景
        applyScene("overview", true);
      }
    }
  };

  const onPointerLeave = (): void => {
    if (state.hoveredScene !== null) {
      state.hoveredScene = null;
      if (!dragging) auditCanvas.style.cursor = "grab";
      if (state.reducedMotion) {
        renderFrame(typeof performance !== "undefined" ? performance.now() : 0);
      }
    }
  };

  auditCanvas.style.cursor = "grab";
  auditCanvas.addEventListener("pointerdown", onPointerDown);
  auditCanvas.addEventListener("pointerleave", onPointerLeave);
  window.addEventListener("pointermove", onPointerMove);
  window.addEventListener("pointerup", onPointerUp);

  let intersectionObserver: IntersectionObserver | null = null;
  if (typeof IntersectionObserver !== "undefined" && labEl) {
    intersectionObserver = new IntersectionObserver(
      (entries) => {
        state.visible = entries.some((entry) => entry.isIntersecting);
      },
      { threshold: 0.05 }
    );
    intersectionObserver.observe(labEl);
  }

  const onResize = (): void => {
    if (!disposed) renderFrame(typeof performance !== "undefined" ? performance.now() : 0);
  };
  window.addEventListener("resize", onResize);

  // 首帧同步渲染，保证挂载后 HUD 立即就绪
  renderFrame(typeof performance !== "undefined" ? performance.now() : 0);
  if (!state.reducedMotion && typeof requestAnimationFrame !== "undefined") {
    state.rafId = requestAnimationFrame(loop);
  }

  return {
    setScene(key: ResearchSceneKey): void {
      applyScene(key, false);
    },
    setCutoff(val: PitCutoff): void {
      state.cutoff = val;
      renderFrame(typeof performance !== "undefined" ? performance.now() : 0);
    },
    turn(dir: number): void {
      // 点击左右视角按钮时沿产线横向平稳巡检（全景自动微幅推进以便浏览细节）
      if (state.targetZoom < 1.2) {
        state.targetZoom = 1.28;
      }
      state.targetUserPanX = clamp(state.targetUserPanX + dir * 0.14, -0.32, 0.32);
      renderFrame(typeof performance !== "undefined" ? performance.now() : 0);
    },
    replay(): void {
      const preset = SCENE_CAMERAS[state.scene] ?? SCENE_CAMERAS.overview;
      state.targetFocusX = preset.focusX;
      state.targetFocusY = preset.focusY;
      state.targetZoom = preset.zoom;
      state.targetUserPanX = 0;
      state.targetUserPanY = 0;
      state.conveyorPhase = 0;
      state.playStart = typeof performance !== "undefined" ? performance.now() : 0;
      renderFrame(state.playStart);
    },
    dispose(): void {
      disposed = true;
      if (state.rafId && typeof cancelAnimationFrame !== "undefined") {
        cancelAnimationFrame(state.rafId);
        state.rafId = 0;
      }
      auditCanvas.removeEventListener("pointerdown", onPointerDown);
      auditCanvas.removeEventListener("pointerleave", onPointerLeave);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("resize", onResize);
      intersectionObserver?.disconnect();
    },
  };
}
