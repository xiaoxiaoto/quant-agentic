/** 五段式量化研究三维智能工厂 WebGL PBR 渲染引擎（与全球黄金市场三维地球共享 webglPbrEngine 渲染管线）。 */

import type { ResearchSceneKey } from "./portalData";
import {
  attachOrbitPointerControls,
  bindPbrMesh,
  buildBeveledBoxMesh,
  buildBeveledCylinderMesh,
  buildDishMesh,
  buildGoldBarMesh,
  clamp,
  createSharedPbrPipeline,
  disposeSharedPbrPipeline,
  drawPbrMesh,
  lerp,
  mat4LookAt,
  mat4Mul,
  mat4Perspective,
  mat4Pipe,
  mat4TRS,
  projectWorldToScreen,
  uploadPbrMesh,
  type GpuMesh,
  type PbrMaterialSpec,
  type SharedPbrPipeline,
  type Vec3,
} from "./webglPbrEngine";

export type PitCutoff = "before" | "after";

export interface Factory3DController {
  setScene: (key: ResearchSceneKey) => void;
  setCutoff: (val: PitCutoff) => void;
  turn: (dir: number) => void;
  replay: () => void;
  dispose: () => void;
}

interface CameraPreset {
  yaw: number;
  pitch: number;
  zoom: number;
  panX: number;
  panY: number;
}

interface FactoryPbrResources extends SharedPbrPipeline {
  box: GpuMesh;
  cyl: GpuMesh;
  ingot: GpuMesh;
  dish: GpuMesh;
}

type MaterialSpec = PbrMaterialSpec;

interface AuditState {
  scene: ResearchSceneKey;
  cutoff: PitCutoff;
  yaw: number;
  pitch: number;
  zoom: number;
  panX: number;
  panY: number;
  targetYaw: number;
  targetPitch: number;
  targetZoom: number;
  targetPanX: number;
  targetPanY: number;
  userYawOffset: number;
  userPitchOffset: number;
  towerFan: number;
  admissionPull: number;
  ledgerTray: number;
  gatePos: number;
  lightX: number;
  lightY: number;
  lightZ: number;
  pulse: number;
  playStart: number;
  visible: boolean;
  rafId: number;
}

const SCENE_CAMERAS: Record<ResearchSceneKey, CameraPreset> = {
  overview: { yaw: -0.34, pitch: 0.44, zoom: 0.86, panX: -0.08, panY: 0.08 },
  ingest: { yaw: -0.26, pitch: 0.36, zoom: 1.56, panX: -2.02, panY: 0.06 },
  models: { yaw: -0.46, pitch: 0.38, zoom: 1.48, panX: -1.16, panY: 0.24 },
  fusion: { yaw: -0.22, pitch: 0.36, zoom: 1.54, panX: 0.05, panY: 0.04 },
  admission: { yaw: -0.14, pitch: 0.42, zoom: 1.56, panX: 0.08, panY: -0.42 },
  execution: { yaw: -0.40, pitch: 0.38, zoom: 1.44, panX: 1.84, panY: 0.06 },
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

export function mountFactory3D(
  auditCanvas: HTMLCanvasElement,
  auditHud: HTMLCanvasElement,
  labEl: HTMLElement | null
): Factory3DController {
  const hudCtx = auditHud.getContext("2d");
  const gl = auditCanvas.getContext("webgl", {
    antialias: true,
    alpha: true,
    powerPreference: "high-performance",
  });
  const reduceMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");

  const auditState: AuditState = {
    scene: "overview",
    cutoff: "after",
    yaw: -0.34,
    pitch: 0.44,
    zoom: 0.86,
    panX: -0.08,
    panY: 0.08,
    targetYaw: -0.34,
    targetPitch: 0.44,
    targetZoom: 0.86,
    targetPanX: -0.08,
    targetPanY: 0.08,
    userYawOffset: 0,
    userPitchOffset: 0,
    towerFan: 0,
    admissionPull: 0,
    ledgerTray: 0.1,
    gatePos: 0.42,
    lightX: 0.4,
    lightY: 0.9,
    lightZ: 0.4,
    pulse: 0,
    playStart: performance.now(),
    visible: false,
    rafId: 0,
  };

  function resizeAuditCanvas(): void {
    const rect = auditCanvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (auditCanvas.width !== w || auditCanvas.height !== h) {
      auditCanvas.width = w;
      auditCanvas.height = h;
      auditHud.width = w;
      auditHud.height = h;
    }
  }

  // 初始化共享 WebGL PBR 渲染管线（与全球黄金市场地球共享同一套着色器与网格上传机制）
  let pbr: FactoryPbrResources | null = null;
  function initFactoryGpu(): void {
    if (!gl) return;
    const shared = createSharedPbrPipeline(gl);
    pbr = {
      ...shared,
      box: uploadPbrMesh(gl, shared, buildBeveledBoxMesh()),
      cyl: uploadPbrMesh(gl, shared, buildBeveledCylinderMesh(32)),
      ingot: uploadPbrMesh(gl, shared, buildGoldBarMesh()),
      dish: uploadPbrMesh(gl, shared, buildDishMesh()),
    };
  }
  initFactoryGpu();

  function samplePolyline(pts: Vec3[], t: number): Vec3 {
    const segs = pts.length - 1;
    const scaled = clamp(t, 0, 0.9999) * segs;
    const idx = Math.floor(scaled);
    const local = scaled - idx;
    const a = pts[idx], b = pts[idx + 1];
    return [lerp(a[0], b[0], local), lerp(a[1], b[1], local), lerp(a[2], b[2], local)];
  }

  function renderAuditModel(now: number): void {
    if (!gl || !pbr) return;
    const glCtx = gl;
    const pipeline = pbr;
    resizeAuditCanvas();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = auditCanvas.width;
    const height = auditCanvas.height;

    const reduced = reduceMotionQuery.matches;
    const dt = reduced ? 1 : 0.095;
    const targetTowerFan = auditState.scene === "models" ? 0.12 : 0;
    const targetAdmissionPull = auditState.scene === "admission" ? 0.42 : 0;
    const targetLedgerTray = auditState.scene === "execution" ? 0.56 : 0.1;
    const targetGateDrop = auditState.cutoff === "before" ? 0.0 : 0.42;

    auditState.yaw = lerp(auditState.yaw, auditState.targetYaw + auditState.userYawOffset, dt);
    auditState.pitch = lerp(
      auditState.pitch,
      clamp(auditState.targetPitch + auditState.userPitchOffset, 0.14, 0.95),
      dt
    );
    auditState.zoom = lerp(auditState.zoom, auditState.targetZoom, dt);
    auditState.panX = lerp(auditState.panX, auditState.targetPanX, dt);
    auditState.panY = lerp(auditState.panY, auditState.targetPanY, dt);
    auditState.towerFan = lerp(auditState.towerFan, targetTowerFan, dt);
    auditState.admissionPull = lerp(auditState.admissionPull, targetAdmissionPull, dt);
    auditState.ledgerTray = lerp(auditState.ledgerTray, targetLedgerTray, dt);
    auditState.gatePos = lerp(auditState.gatePos, targetGateDrop, dt);

    const elapsed = (now - auditState.playStart) / 1000;
    auditState.pulse = reduced ? 0.62 : (elapsed * 0.22) % 1;
    const beltPhase = reduced ? 0 : (elapsed * 1.35) % 1;
    const armPhase = reduced ? 0.35 : Math.sin(elapsed * 2.1);

    const active = auditState.scene;
    const gateBlocked = auditState.cutoff === "before";
    const isIngest = active === "ingest";
    const isModels = active === "models";
    const isFusion = active === "fusion";
    const isAdmission = active === "admission";
    const isExec = active === "execution";
    const isOver = active === "overview";

    // 将暖琥珀/橙色影棚主补光平滑移动至当前聚焦工位上方
    let targetLX = 0.45, targetLY = 1.05, targetLZ = 0.72;
    let warmCol: Vec3 = [1.0, 0.48, 0.18]; // 默认熔金琥珀暖光
    if (isIngest) { targetLX = -2.05; targetLY = 0.72; targetLZ = 0.68; warmCol = [1.0, 0.54, 0.2]; }
    else if (isModels) { targetLX = -0.88; targetLY = 0.82; targetLZ = 0.35; warmCol = [1.0, 0.48, 0.22]; }
    else if (isFusion) {
      targetLX = 0.48; targetLY = 0.78; targetLZ = 0.78;
      warmCol = gateBlocked ? [1.0, 0.44, 0.14] : [0.35, 0.88, 1.0];
    }
    else if (isAdmission) { targetLX = 0.66; targetLY = 0.56; targetLZ = 1.65; warmCol = [0.32, 0.95, 0.68]; }
    else if (isExec) { targetLX = 2.58; targetLY = 0.78; targetLZ = 0.72; warmCol = [1.0, 0.52, 0.18]; }
    auditState.lightX = lerp(auditState.lightX, targetLX, dt);
    auditState.lightY = lerp(auditState.lightY, targetLY, dt);
    auditState.lightZ = lerp(auditState.lightZ, targetLZ, dt);

    // 轨道相机视图与投影矩阵
    const dist = 6.9 / auditState.zoom;
    const target: Vec3 = [-auditState.panX, -auditState.panY - 0.08, 0.08];
    const camPos: Vec3 = [
      target[0] + dist * Math.sin(-auditState.yaw) * Math.cos(auditState.pitch),
      target[1] + dist * Math.sin(auditState.pitch),
      target[2] + dist * Math.cos(-auditState.yaw) * Math.cos(auditState.pitch),
    ];
    const proj = mat4Perspective(0.62, width / height, 0.2, 40.0);
    const view = mat4LookAt(camPos, target, [0, 1, 0]);
    const vp = mat4Mul(proj, view);

    glCtx.viewport(0, 0, width, height);
    glCtx.clearColor(0, 0, 0, 0);
    glCtx.clear(glCtx.COLOR_BUFFER_BIT | glCtx.DEPTH_BUFFER_BIT);
    glCtx.enable(glCtx.DEPTH_TEST);
    glCtx.enable(glCtx.BLEND);
    glCtx.blendFunc(glCtx.SRC_ALPHA, glCtx.ONE_MINUS_SRC_ALPHA);
    glCtx.useProgram(pipeline.prog);
    glCtx.uniformMatrix4fv(pipeline.uVP, false, vp);
    glCtx.uniform3fv(pipeline.uCamPos, camPos);
    glCtx.uniform3f(pipeline.uWarmLightPos, auditState.lightX, auditState.lightY, auditState.lightZ);
    glCtx.uniform3fv(pipeline.uWarmLightColor, warmCol);

    let boundMesh: GpuMesh | null = null;
    function drawMeshMat(mesh: GpuMesh, modelMat: Float32Array, mat: MaterialSpec, isFloor = false): void {
      if (boundMesh !== mesh) {
        boundMesh = mesh;
        bindPbrMesh(glCtx, pipeline, mesh);
      }
      drawPbrMesh(glCtx, pipeline, mesh, modelMat, { ...mat, isFloor });
    }
    function drawMesh(
      mesh: GpuMesh,
      tx: number,
      ty: number,
      tz: number,
      sx: number,
      sy: number,
      sz: number,
      mat: MaterialSpec,
      rotX = 0,
      rotZ = 0,
      isFloor = false
    ): void {
      drawMeshMat(mesh, mat4TRS(tx, ty, tz, sx, sy, sz, rotX, rotZ), mat, isFloor);
    }
    function draw3DPipe(pts: Vec3[], radius: number, pipeMat: MaterialSpec, jointMat?: MaterialSpec): void {
      for (let i = 0; i < pts.length - 1; i++) {
        drawMeshMat(pipeline.cyl, mat4Pipe(pts[i], pts[i + 1], radius), pipeMat, false);
      }
      for (let i = 1; i < pts.length - 1; i++) {
        const j = pts[i];
        drawMesh(pipeline.box, j[0], j[1], j[2], radius * 2.5, radius * 2.5, radius * 2.5, jointMat || pipeMat);
      }
    }

    // 精加工金属材质库（阳极氧化钛、缎面银、黑曜石与熔金发光材质）
    const M: Record<string, MaterialSpec> = {
      floor:       { a: [0.09, 0.13, 0.17], m: 0.72, r: 0.34 },
      obsidian:    { a: [0.12, 0.16, 0.21], m: 0.88, r: 0.28 },
      titanium:    { a: [0.36, 0.44, 0.51], m: 0.92, r: 0.24 },
      silver:      { a: [0.76, 0.83, 0.89], m: 0.96, r: 0.18 },
      gold:        { a: [0.95, 0.76, 0.42], m: 0.97, r: 0.17 },
      radiantGold: { a: [1.0, 0.85, 0.44],  m: 0.96, r: 0.13, e: [0.68, 0.44, 0.08] },
      amberGlow:   { a: [1.0, 0.62, 0.28],  m: 0.85, r: 0.2,  e: [0.85, 0.34, 0.06] },
      cyanGlow:    { a: [0.55, 0.92, 0.98], m: 0.82, r: 0.18, e: [0.14, 0.58, 0.72] },
      mintGlow:    { a: [0.45, 0.94, 0.76], m: 0.82, r: 0.18, e: [0.10, 0.52, 0.38] },
    };

    const floorY = -0.84;
    const beltY = -0.22;

    // 1. 深色拉丝影棚地面
    drawMesh(pipeline.box, 0.1, floorY - 0.03, 0.15, 9.2, 0.06, 5.4, M.floor, 0, 0, true);

    // 2. 工业主传送带床身、精加工侧护栏、圆柱支柱与旋转滚筒
    drawMesh(pipeline.box, 0.08, beltY - 0.08, 0, 6.18, 0.16, 0.68, M.obsidian);
    drawMesh(pipeline.box, 0.08, beltY + 0.02, -0.36, 6.18, 0.1, 0.07, M.titanium);
    drawMesh(pipeline.box, 0.08, beltY + 0.02, 0.36, 6.18, 0.1, 0.07, M.titanium);
    for (const lx of [-2.72, -1.62, -0.45, 0.75, 1.95, 2.94]) {
      drawMesh(pipeline.cyl, lx, (floorY + beltY - 0.14) / 2, -0.26, 0.1, beltY - 0.14 - floorY, 0.1, M.titanium);
      drawMesh(pipeline.cyl, lx, (floorY + beltY - 0.14) / 2, 0.26, 0.1, beltY - 0.14 - floorY, 0.1, M.titanium);
      drawMesh(pipeline.box, lx, floorY + 0.03, 0, 0.24, 0.07, 0.74, M.obsidian);
    }
    // 沿主传送带均匀滚动的不锈钢圆柱滚筒
    const rollerSpacing = 0.28;
    for (let rx = -2.84 + beltPhase * rollerSpacing; rx <= 2.96; rx += rollerSpacing) {
      drawMesh(pipeline.cyl, rx, beltY + 0.01, 0, 0.07, 0.56, 0.07, M.silver, Math.PI / 2, 0);
    }

    // 3. 工位 01（左侧）：行情接入 — 卫星行情接收天线与光学激光扫描通道
    const s1Mat = isIngest ? M.silver : M.titanium;
    // 接收基座与倾斜抛物面卫星天线，采集全球黄金行情
    drawMesh(pipeline.box, -2.68, beltY + 0.24, 0, 0.5, 0.34, 0.62, s1Mat);
    drawMesh(pipeline.cyl, -2.68, beltY + 0.48, -0.06, 0.14, 0.22, 0.14, M.obsidian);
    drawMesh(pipeline.dish, -2.68, beltY + 0.68, -0.1, 0.66, 0.66, 0.66, isIngest ? M.silver : M.titanium, 0.58, 0.25);
    drawMesh(pipeline.cyl, -2.62, beltY + 0.78, 0.04, 0.06, 0.24, 0.06, isIngest ? M.amberGlow : M.cyanGlow, 0.58, 0.25);
    // 肋板式光学激光扫描通道（数据治理与标的注册中心）
    for (const dx of [-0.14, 0, 0.14]) {
      drawMesh(pipeline.box, -2.02 + dx, beltY + 0.36, -0.38, 0.08, 0.74, 0.12, s1Mat);
      drawMesh(pipeline.box, -2.02 + dx, beltY + 0.36, 0.38, 0.08, 0.74, 0.12, s1Mat);
      drawMesh(pipeline.box, -2.02 + dx, beltY + 0.74, 0, 0.1, 0.1, 0.88, s1Mat);
    }
    // 扫描通道内往复移动的激光幕帘
    const scanSweep = reduced ? 0 : Math.sin(elapsed * 3.2) * 0.1;
    drawMesh(pipeline.box, -2.02 + scanSweep, beltY + 0.36, 0, 0.03, 0.54, 0.56, isIngest ? M.amberGlow : M.cyanGlow);
    // 多周期数据集圆柱存储鼓
    drawMesh(pipeline.cyl, -1.52, beltY + 0.22, -0.48, 0.36, 0.48, 0.36, s1Mat);
    drawMesh(pipeline.cyl, -1.52, beltY + 0.48, -0.48, 0.24, 0.06, 0.24, isIngest ? M.amberGlow : M.cyanGlow);

    // 计算两条回流传送带的抵达脉冲，使闭环反馈直接作用于主产线视觉状态
    // （1）高架回流小车抵达五层模型塔（x = -0.92）时触发模型校准闪烁
    const topArr0 = (auditState.pulse + 0.1) % 1;
    const topArr1 = (auditState.pulse + 0.6) % 1;
    const towerFeedbackPulse = Math.max(
      topArr0 > 0.88 ? Math.sin(((topArr0 - 0.88) / 0.12) * Math.PI) : 0,
      topArr1 > 0.88 ? Math.sin(((topArr1 - 0.88) / 0.12) * Math.PI) : 0
    );
    // （2）前置风控回流小车抵达风控闸门（x = 2.16）时触发扫描幕帘与警示灯脉冲
    const riskFeedbackPulse = auditState.pulse > 0.84 ? Math.sin(((auditState.pulse - 0.84) / 0.16) * Math.PI) : 0;

    // 将工位 02（五层模型塔）的因子核注入周期与到达 towerX = -0.92 的托盘相位同步
    const towerX = -0.92, towerZ = -0.62;
    const towerPhase = (towerX - (-2.72)) / (2.86 - (-2.72));
    const modelCycle = reduced ? 0.85 : ((((auditState.pulse - towerPhase) * 3) % 1 + 1) % 1);
    // 0.00-0.12：融合瞬间，因子核直接注入经过 towerX = -0.92 的主线托盘
    // 0.12-0.65：升降梯沿五层模型塔上升，依次采集 TimesFM / Kronos / HMM / 因子 / LLM 输出
    // 0.65-0.88：升降梯携多因子发光核下降至传送带高度
    // 0.88-1.00：推杆沿进料桥将青色因子核推送至即将抵达的主线托盘
    const inModelInject = modelCycle >= 0.86 || modelCycle < 0.10;
    const towerInjectFlash = inModelInject
      ? Math.sin((modelCycle >= 0.86 ? (modelCycle - 0.86) / 0.24 : (modelCycle + 0.14) / 0.24) * Math.PI)
      : 0;

    // 4. 工位 02：模型与因子 — 五层刀片算力塔与相位同步因子核注入器
    const tierGap = 0.35 + auditState.towerFan;
    const towerH = 0.34 + tierGap * 5;
    drawMesh(pipeline.cyl, towerX - 0.36, floorY + towerH / 2, towerZ - 0.22, 0.08, towerH, 0.08, M.titanium);
    drawMesh(pipeline.cyl, towerX + 0.36, floorY + towerH / 2, towerZ - 0.22, 0.08, towerH, 0.08, M.titanium);
    drawMesh(pipeline.cyl, towerX - 0.36, floorY + towerH / 2, towerZ + 0.22, 0.08, towerH, 0.08, M.titanium);
    drawMesh(pipeline.cyl, towerX + 0.36, floorY + towerH / 2, towerZ + 0.22, 0.08, towerH, 0.08, M.titanium);
    const tierYs = [0, 1, 2, 3, 4].map((i) => floorY + 0.28 + i * tierGap);
    tierYs.forEach((ty, idx) => {
      const isLlm = idx === 0;
      const calibrating = towerFeedbackPulse > 0.25;
      drawMesh(pipeline.box, towerX, ty, towerZ, 0.68, 0.21, 0.46, (isModels || calibrating) ? M.silver : M.titanium);
      // 嵌入式刀片 LED 状态条，收到高架回流校准信号时闪烁琥珀金光
      drawMesh(
        pipeline.box,
        towerX - 0.08,
        ty,
        towerZ + 0.23,
        0.34,
        0.045,
        0.04,
        calibrating ? M.amberGlow : (isLlm ? M.mintGlow : (isModels ? M.amberGlow : M.cyanGlow))
      );
      drawMesh(pipeline.cyl, towerX + 0.2, ty, towerZ + 0.23, 0.13, 0.04, 0.13, M.obsidian, Math.PI / 2, 0);
    });
    // 垂直升降穿梭梯收集五层模型输出并下降至 beltY 高度注入因子核
    let liftY = beltY + 0.12;
    if (modelCycle >= 0.12 && modelCycle < 0.50) {
      liftY = lerp(beltY + 0.12, tierYs[4], (modelCycle - 0.12) / 0.38);
    } else if (modelCycle >= 0.50 && modelCycle < 0.84) {
      liftY = lerp(tierYs[4], beltY + 0.12, (modelCycle - 0.50) / 0.34);
    }
    drawMesh(pipeline.cyl, towerX, floorY + towerH / 2, towerZ + 0.3, 0.04, towerH, 0.04, M.obsidian);
    drawMesh(
      pipeline.box,
      towerX,
      liftY,
      towerZ + 0.34,
      0.28,
      0.12,
      0.18,
      (isModels || towerFeedbackPulse > 0.25) ? M.amberGlow : M.silver
    );
    // 进料桥与滑动青色多因子核，物理注入经过的主线托盘
    drawMesh(
      pipeline.box,
      towerX,
      beltY + 0.04,
      -0.34,
      0.32,
      0.1,
      0.38,
      (towerFeedbackPulse > 0.25 || towerInjectFlash > 0.2) ? M.cyanGlow : M.titanium
    );
    if (modelCycle >= 0.84 && modelCycle < 0.99) {
      const coreZ = lerp(towerZ + 0.34, -0.02, (modelCycle - 0.84) / 0.15);
      drawMesh(pipeline.box, towerX, beltY + 0.19, coreZ, 0.18, 0.12, 0.2, M.cyanGlow);
    } else if (modelCycle >= 0.45 && modelCycle < 0.84) {
      // 随升降穿梭梯下降的青色发光多因子核
      drawMesh(pipeline.box, towerX, liftY + 0.09, towerZ + 0.34, 0.16, 0.1, 0.14, M.cyanGlow);
    }

    // 5. 工位 03（中景）：因子融合与预测 — PIT 时钟闸门与四柱液压压合机
    const pitX = 0.48;
    const s3Mat = isFusion ? M.silver : M.titanium;
    // 统一因子汇流龙门
    drawMesh(pipeline.box, -0.02, beltY + 0.3, -0.36, 0.14, 0.64, 0.12, s3Mat);
    drawMesh(pipeline.box, -0.02, beltY + 0.3, 0.36, 0.14, 0.64, 0.12, s3Mat);
    drawMesh(pipeline.box, -0.02, beltY + 0.64, 0, 0.24, 0.12, 0.84, s3Mat);
    // PIT 重型时间闸门及顶部标志性圆形三维时钟表盘
    drawMesh(pipeline.box, pitX, beltY + 0.44, -0.4, 0.18, 0.9, 0.16, s3Mat);
    drawMesh(pipeline.box, pitX, beltY + 0.44, 0.4, 0.18, 0.9, 0.16, s3Mat);
    drawMesh(pipeline.box, pitX, beltY + 0.9, 0, 0.34, 0.14, 0.96, s3Mat);
    // 三维时钟外壳、表盘与摆动指针（直观标识 Point-in-Time 时点可见性约束）
    drawMesh(pipeline.cyl, pitX, beltY + 1.18, 0.12, 0.44, 0.1, 0.44, M.obsidian, Math.PI / 2, 0);
    drawMesh(pipeline.cyl, pitX, beltY + 1.18, 0.17, 0.36, 0.04, 0.36, gateBlocked ? M.amberGlow : M.cyanGlow, Math.PI / 2, 0);
    const clockAngle = gateBlocked ? -0.9 : 0.65;
    drawMesh(
      pipeline.box,
      pitX + Math.sin(clockAngle) * 0.06,
      beltY + 1.18 + Math.cos(clockAngle) * 0.06,
      0.21,
      0.04,
      0.16,
      0.03,
      M.obsidian,
      0,
      -clockAngle
    );
    // PIT 闸门内部升降式激光截断挡板
    const barrierY = beltY + 0.26 + auditState.gatePos;
    drawMesh(pipeline.box, pitX, barrierY, 0, 0.07, 0.44, 0.64, gateBlocked ? M.amberGlow : M.cyanGlow);
    // 将 Qlib 质检线与主线融合周期同步到每个到达 LightGBM 压合机（pressX = 1.08）的主线托盘
    // 主传送带覆盖 x = -2.72 到 2.86，pressX = 1.08 对应相位约 0.681
    // 主线共 3 个等距托盘，每经过 1/3 个 auditState.pulse 周期即有托盘抵达压合机
    const pressX = 1.08;
    const pressPhase = (pressX - (-2.72)) / (2.86 - (-2.72));
    const qcCycle = reduced ? 0.88 : ((((auditState.pulse - pressPhase) * 3) % 1 + 1) % 1);
    // 当 qcCycle 处于 0.96..1.00 及 0.00..0.05 时，主线托盘正位于 LightGBM 压合机正下方
    // 0.05-0.22：PIT 出口拨叉摆动，将样本沿左侧滑槽分流至 Qlib 回测鼓
    // 0.22-0.46：左侧薄荷绿光学探头下压执行回测扫描
    // 0.46-0.60：样本沿中桥移送至模型注册准入鼓
    // 0.60-0.80：右侧金色准入印章下压认证模型晶圆
    // 0.80-0.95：已认证金色模型晶圆沿右侧滑槽回送至 LightGBM 压合机
    // 0.95-1.00 与 0.00-0.06：压合融合，认证晶圆落到抵达的主线托盘上由液压机压合成型
    const diverterSwing = (qcCycle >= 0.05 && qcCycle < 0.20) ? Math.sin(((qcCycle - 0.05) / 0.15) * Math.PI) : 0;
    const leftDip = (qcCycle >= 0.22 && qcCycle < 0.46) ? Math.sin(((qcCycle - 0.22) / 0.24) * Math.PI) : 0;
    const rightDip = (qcCycle >= 0.60 && qcCycle < 0.80) ? Math.sin(((qcCycle - 0.60) / 0.20) * Math.PI) : 0;
    const inFusionWindow = qcCycle >= 0.94 || qcCycle < 0.06;
    const fusionPhase = qcCycle >= 0.94 ? (qcCycle - 0.94) / 0.12 : (qcCycle + 0.06) / 0.12;
    const pressSyncFlash = (!gateBlocked && inFusionWindow) ? Math.sin(fusionPhase * Math.PI) : 0;
    const headT = qcCycle < 0.46
      ? 0
      : (qcCycle < 0.60 ? (qcCycle - 0.46) / 0.14 : (qcCycle < 0.88 ? 1 : 1 - (qcCycle - 0.88) / 0.12));
    const headX = lerp(0.36, 0.96, headT);

    // LightGBM 四柱液压融合压合机（将 Qlib 认证模型晶圆压合至主线行情锭坯）
    for (const pxOff of [-0.14, 0.14]) {
      drawMesh(pipeline.cyl, pressX + pxOff, beltY + 0.38, -0.36, 0.07, 0.78, 0.07, M.silver);
      drawMesh(pipeline.cyl, pressX + pxOff, beltY + 0.38, 0.36, 0.07, 0.78, 0.07, M.silver);
    }
    drawMesh(pipeline.box, pressX, beltY + 0.78, 0, 0.42, 0.14, 0.88, s3Mat);
    const pistonDrop = pressSyncFlash * 0.21;
    drawMesh(pipeline.cyl, pressX, beltY + 0.64 - pistonDrop * 0.5, 0, 0.14, 0.36, 0.14, M.silver);
    drawMesh(
      pipeline.box,
      pressX,
      beltY + 0.48 - pistonDrop,
      0,
      0.36,
      0.12,
      0.48,
      (pressSyncFlash > 0.2 || isFusion) ? M.amberGlow : M.titanium
    );

    // 6. 工位 04（前侧支线）：研究与准入 — 与主传送带联动的 Qlib 自动质检台
    const qcZ = 1.24 + auditState.admissionPull * 0.35;
    const s4Mat = isAdmission ? M.silver : M.titanium;

    // PIT 出口处的摆动分流拨叉臂（将样本分流至 Qlib 质检线）
    const divPivotX = 0.56, divPivotZ = 0.34;
    drawMesh(pipeline.cyl, divPivotX, beltY + 0.12, divPivotZ, 0.1, 0.16, 0.1, M.obsidian);
    const divTip: Vec3 = [
      divPivotX - 0.12 - diverterSwing * 0.08,
      beltY + 0.14,
      divPivotZ - 0.06 - diverterSwing * 0.28,
    ];
    drawMeshMat(
      pipeline.cyl,
      mat4Pipe([divPivotX, beltY + 0.14, divPivotZ], divTip, 0.032),
      diverterSwing > 0.15 ? M.mintGlow : M.silver,
      false
    );

    // 质检台台面与落地支柱
    drawMesh(pipeline.box, 0.66, beltY - 0.12, qcZ, 1.32, 0.12, 0.74, M.obsidian);
    drawMesh(pipeline.cyl, 0.16, (floorY + beltY - 0.18) / 2, qcZ, 0.1, beltY - 0.18 - floorY, 0.1, M.titanium);
    drawMesh(pipeline.cyl, 1.16, (floorY + beltY - 0.18) / 2, qcZ, 0.1, beltY - 0.18 - floorY, 0.1, M.titanium);
    // 左工位鼓（Qlib 训练回测）与右工位鼓（模型注册准入）
    drawMesh(pipeline.box, 0.36, beltY + 0.08, qcZ, 0.48, 0.3, 0.52, s4Mat);
    drawMesh(pipeline.cyl, 0.36, beltY + 0.25, qcZ, 0.34, 0.08, 0.34, leftDip > 0.35 ? M.mintGlow : M.silver);
    drawMesh(pipeline.box, 0.96, beltY + 0.08, qcZ, 0.48, 0.3, 0.52, s4Mat);
    drawMesh(pipeline.cyl, 0.96, beltY + 0.25, qcZ, 0.34, 0.08, 0.34, rightDip > 0.35 ? M.amberGlow : M.silver);
    // 左右工位鼓之间的中央移送轨道
    drawMesh(pipeline.box, 0.66, beltY + 0.22, qcZ, 0.32, 0.05, 0.18, M.obsidian);
    // 顶部双柱质检龙门导轨与可滑移下压光学检测头
    drawMesh(pipeline.cyl, 0.16, beltY + 0.3, qcZ - 0.24, 0.07, 0.66, 0.07, M.silver);
    drawMesh(pipeline.cyl, 1.16, beltY + 0.3, qcZ - 0.24, 0.07, 0.66, 0.07, M.silver);
    drawMesh(pipeline.box, 0.66, beltY + 0.62, qcZ - 0.24, 1.08, 0.08, 0.12, s4Mat);
    const probeDip = Math.max(leftDip, rightDip) * 0.14;
    const isRightSide = headX > 0.66;
    drawMesh(pipeline.box, headX, beltY + 0.62, qcZ - 0.12, 0.24, 0.12, 0.34, M.silver);
    drawMesh(pipeline.cyl, headX, beltY + 0.50 - probeDip * 0.5, qcZ, 0.07, 0.22 + probeDip, 0.07, M.obsidian);
    drawMesh(pipeline.cyl, headX, beltY + 0.40 - probeDip, qcZ, 0.13, 0.08, 0.13, isRightSide ? M.amberGlow : M.mintGlow);

    // 侧置 Qlib 与主传送带双传输滑槽（左槽从 PIT 取样，右槽回送至 LightGBM 压合机）
    const qcOutPath: Vec3[] = [
      [0.44, beltY + 0.12, 0.22],
      [0.36, beltY + 0.28, qcZ - 0.24],
      [0.36, beltY + 0.31, qcZ],
    ];
    const qcInPath: Vec3[] = [
      [0.96, beltY + 0.31, qcZ],
      [0.96, beltY + 0.34, qcZ - 0.24],
      [pressX, beltY + 0.34, 0.04],
    ];
    const qcMat = (isAdmission || isFusion || isOver) ? M.silver : M.titanium;
    draw3DPipe([[0.44, beltY - 0.06, 0.34], [0.36, beltY + 0.12, qcZ - 0.24]], 0.044, qcMat, M.obsidian);
    draw3DPipe([[0.96, beltY + 0.12, qcZ - 0.24], [pressX, beltY + 0.06, 0.34]], 0.044, qcMat, M.obsidian);

    // 统一 Qlib 模型晶圆：自 PIT 抽样 -> 回测验证 -> 金色准入认证 -> 落入 LightGBM 压合机与主线托盘融合
    if (!inFusionWindow && !gateBlocked) {
      let tokenPos: Vec3 = [0.36, beltY + 0.31, qcZ];
      let tokenMat = M.cyanGlow;
      if (qcCycle < 0.22) {
        tokenPos = samplePolyline(qcOutPath, clamp((qcCycle - 0.05) / 0.17, 0, 1));
        tokenMat = M.cyanGlow;
      } else if (qcCycle < 0.46) {
        tokenPos = [0.36, beltY + 0.31, qcZ];
        tokenMat = leftDip > 0.35 ? M.mintGlow : M.cyanGlow;
      } else if (qcCycle < 0.60) {
        tokenPos = [lerp(0.36, 0.96, (qcCycle - 0.46) / 0.14), beltY + 0.31, qcZ];
        tokenMat = M.mintGlow;
      } else if (qcCycle < 0.80) {
        tokenPos = [0.96, beltY + 0.31, qcZ];
        tokenMat = rightDip > 0.35 ? M.gold : M.mintGlow;
      } else {
        tokenPos = samplePolyline(qcInPath, (qcCycle - 0.80) / 0.14);
        tokenMat = M.amberGlow;
      }
      drawMesh(pipeline.cyl, tokenPos[0], tokenPos[1], tokenPos[2], 0.17, 0.075, 0.17, tokenMat);
    }

    // 7. 工位 05（右侧）：决策与执行 — 双警示灯风控闸门、多关节机械臂与金库保险门
    const s5Mat = isExec ? M.silver : M.titanium;
    drawMesh(pipeline.box, 1.62, beltY + 0.2, -0.46, 0.44, 0.42, 0.32, s5Mat);
    // 将工位 05 风控修边质检机械头相位同步至每个抵达 riskX = 2.16 的融合金锭
    const riskX = 2.16;
    const riskPhase = (riskX - (-2.72)) / (2.86 - (-2.72));
    const riskTrimCycle = reduced ? 0.04 : ((((auditState.pulse - riskPhase) * 3) % 1 + 1) % 1);
    // 0.90..1.00 与 0.00..0.14：金锭进入风控闸门，修边机械头下压剥离暗琥珀色风险毛刺
    // 0.05..0.38：剥离的风险毛刺沿抛物线落入侧方风控废料箱（z = -0.52）
    const inRiskTrim = !gateBlocked && (riskTrimCycle >= 0.90 || riskTrimCycle < 0.14);
    const trimIntensity = inRiskTrim
      ? Math.sin(((riskTrimCycle >= 0.90 ? riskTrimCycle - 0.90 : riskTrimCycle + 0.10) / 0.24) * Math.PI)
      : 0;
    const ejectT = (!gateBlocked && riskTrimCycle >= 0.04 && riskTrimCycle < 0.36) ? (riskTrimCycle - 0.04) / 0.32 : -1;

    // 独立风控装甲金色安全门、双警示灯、顶置修边质检头与风险废料回收箱
    drawMesh(pipeline.box, riskX, beltY + 0.42, -0.4, 0.16, 0.88, 0.16, M.gold);
    drawMesh(pipeline.box, riskX, beltY + 0.42, 0.4, 0.16, 0.88, 0.16, M.gold);
    drawMesh(pipeline.box, riskX, beltY + 0.86, 0, 0.3, 0.15, 0.94, M.gold);
    const beaconScale = 0.14 + Math.max(riskFeedbackPulse, trimIntensity) * 0.045;
    drawMesh(pipeline.cyl, riskX, beltY + 0.98, -0.32, beaconScale, 0.12, beaconScale, M.amberGlow);
    drawMesh(pipeline.cyl, riskX, beltY + 0.98, 0.32, beaconScale, 0.12, beaconScale, M.amberGlow);
    // 顶置下压式风控修边质检机械头（精密激光修剪器，去除金条风险瑕疵）
    const trimDrop = trimIntensity * 0.22;
    drawMesh(pipeline.cyl, riskX, beltY + 0.68 - trimDrop * 0.5, 0, 0.11, 0.24 + trimDrop, 0.11, M.silver);
    drawMesh(pipeline.box, riskX, beltY + 0.56 - trimDrop, 0, 0.22, 0.09, 0.32, M.obsidian);
    // 双精密修边探针与瑕疵剥离期间激活的琥珀激光幕帘
    drawMesh(pipeline.cyl, riskX, beltY + 0.48 - trimDrop, -0.1, 0.045, 0.12, 0.045, trimIntensity > 0.2 ? M.amberGlow : M.gold);
    drawMesh(pipeline.cyl, riskX, beltY + 0.48 - trimDrop, 0.1, 0.045, 0.12, 0.045, trimIntensity > 0.2 ? M.amberGlow : M.gold);
    if (trimIntensity > 0.18 || riskFeedbackPulse > 0.2) {
      drawMesh(pipeline.box, riskX, beltY + 0.32, 0, 0.025, 0.34, 0.42, M.amberGlow);
    }
    // 风控闸门旁边的风险废料回收箱（收集被剥离的风险毛刺）
    drawMesh(pipeline.box, riskX, floorY + 0.24, -0.68, 0.34, 0.42, 0.3, M.obsidian);
    drawMesh(pipeline.box, riskX, floorY + 0.46, -0.68, 0.38, 0.05, 0.34, M.gold);
    // 被剥离的风险瑕疵碎屑沿抛物线飞出风控门落入废料箱
    if (ejectT >= 0) {
      const ex = riskX + Math.sin(ejectT * Math.PI) * 0.06;
      const ey = beltY + 0.22 + Math.sin(ejectT * Math.PI) * 0.24 - ejectT * 0.46;
      const ez = lerp(-0.14, -0.68, ejectT);
      drawMesh(pipeline.box, ex, ey, ez, 0.1, 0.09, 0.1, M.amberGlow, ejectT * 3.1, ejectT * 2.2);
    }

    // 市场执行适配器：六轴多关节工业机械臂与双指夹爪
    const armX = 2.58, armZ = -0.64;
    const baseTop: Vec3 = [armX, beltY + 0.18, armZ];
    const elbowPt: Vec3 = [armX, beltY + 0.72, armZ + 0.14 + armPhase * 0.05];
    const wristPt: Vec3 = [armX, beltY + 0.44 + armPhase * 0.06, armZ + 0.56 + armPhase * 0.06];
    // 重型回转基座与转塔
    drawMesh(pipeline.cyl, armX, floorY + 0.32, armZ, 0.44, 0.64, 0.44, M.obsidian);
    drawMesh(pipeline.cyl, armX, beltY + 0.1, armZ, 0.32, 0.2, 0.32, s5Mat);
    // 精确三维圆柱定向的大臂、前臂与琥珀发光伺服关节
    drawMeshMat(pipeline.cyl, mat4Pipe(baseTop, elbowPt, 0.075), M.silver, false);
    drawMesh(pipeline.cyl, elbowPt[0], elbowPt[1], elbowPt[2], 0.2, 0.18, 0.2, M.amberGlow, 0, Math.PI / 2);
    drawMeshMat(pipeline.cyl, mat4Pipe(elbowPt, wristPt, 0.058), M.silver, false);
    drawMesh(pipeline.cyl, wristPt[0], wristPt[1], wristPt[2], 0.14, 0.12, 0.14, M.obsidian);
    // 悬垂在传送带金条上方的双指机械夹爪
    drawMesh(pipeline.box, wristPt[0] - 0.08, wristPt[1] - 0.12, wristPt[2], 0.04, 0.18, 0.06, M.gold);
    drawMesh(pipeline.box, wristPt[0] + 0.08, wristPt[1] - 0.12, wristPt[2], 0.04, 0.18, 0.06, M.gold);

    // 严格锁相的出库交接与 AGV 搬运机器人周期：
    // 主线托盘在 pPhase = 1.00 时离开金库闸门（x = 2.86），对应 agvCycle = (auditState.pulse * 3) % 1 === 0.00
    // 0.00-0.16：成品金条刚出金库，AGV 保持完全停靠，金条平稳落入 AGV 托架
    // 0.16-0.54：装载完成后，AGV 载金条沿 +X 方向平滑驶出交付
    // 0.54-0.86：交付完成后，空载 AGV 沿 -X 方向平滑返回传送带末端停靠位
    // 0.86-1.00：AGV 静止待命，等待下一根金条穿过金库门（同时转动金库转轮）
    const agvCycle = reduced ? 0.16 : (((auditState.pulse * 3) % 1 + 1) % 1);
    const completeT = (!gateBlocked && agvCycle < 0.16) ? agvCycle / 0.16 : -1;
    const vaultWheelT = (!gateBlocked && agvCycle >= 0.88) ? (agvCycle - 0.88) / 0.12 : (completeT >= 0 ? 1 : 0);

    // 订单成交与持仓账本：装甲金库门拱与末端 AGV 搬运机器人
    const vaultX = 2.94;
    drawMesh(pipeline.box, vaultX, beltY + 0.34, -0.34, 0.42, 0.68, 0.16, s5Mat);
    drawMesh(pipeline.box, vaultX, beltY + 0.34, 0.34, 0.42, 0.68, 0.16, s5Mat);
    drawMesh(pipeline.box, vaultX, beltY + 0.7, 0, 0.48, 0.14, 0.86, s5Mat);
    // 圆形辐条式银行金库锁闭手轮（金条通过金库门时旋转）
    const wheelSpin = vaultWheelT * Math.PI * 1.5;
    drawMesh(pipeline.cyl, vaultX, beltY + 0.38, 0.44, 0.3, 0.055, 0.3, M.gold, Math.PI / 2, wheelSpin);
    drawMesh(pipeline.box, vaultX, beltY + 0.38, 0.47, 0.24, 0.035, 0.04, M.obsidian, 0, wheelSpin);
    drawMesh(pipeline.box, vaultX, beltY + 0.38, 0.47, 0.035, 0.24, 0.04, M.obsidian, 0, wheelSpin);

    let agvSlide = 0;
    let showThirdBar = true;
    let dropOffset = 0;
    if (!gateBlocked) {
      if (agvCycle < 0.16) {
        // 停靠静止，成品金条平稳落入 AGV 托架
        agvSlide = 0;
        const loadT = agvCycle / 0.16;
        const eased = 1 - Math.pow(1 - loadT, 3);
        dropOffset = (1 - eased) * 0.18;
        showThirdBar = true;
      } else if (agvCycle < 0.54) {
        // 确认金条落座后，满载沿 +X 方向驶离
        const depT = (agvCycle - 0.16) / 0.38;
        agvSlide = depT * depT * (3 - 2 * depT);
        showThirdBar = true;
      } else if (agvCycle < 0.86) {
        // 交付完成，沿 -X 方向返回传送带末端停靠位
        const retT = (agvCycle - 0.54) / 0.32;
        agvSlide = 1 - retT * retT * (3 - 2 * retT);
        showThirdBar = false;
      } else {
        // 稳固停靠待命，等待下一根金条驶出金库门
        agvSlide = 0;
        showThirdBar = false;
      }
    }
    const outX = 3.42 + agvSlide * 0.56;
    const agvDeckY = floorY + 0.38;

    // 贴合地面 floorY 的四只精加工圆柱驱动轮
    for (const [wxOff, wzOff] of [[-0.24, -0.34], [0.24, -0.34], [-0.24, 0.34], [0.24, 0.34]]) {
      drawMesh(pipeline.cyl, outX + wxOff, floorY + 0.12, wzOff, 0.22, 0.09, 0.22, M.obsidian, Math.PI / 2, 0);
      drawMesh(pipeline.cyl, outX + wxOff, floorY + 0.12, wzOff + (wzOff > 0 ? 0.04 : -0.04), 0.11, 0.04, 0.11, M.silver, Math.PI / 2, 0);
    }
    // 重型倒角 AGV 机器人底盘与紧凑型激光雷达前鼻
    drawMesh(pipeline.box, outX, floorY + 0.24, 0, 0.78, 0.2, 0.74, M.obsidian);
    drawMesh(pipeline.box, outX, floorY + 0.36, 0, 0.72, 0.08, 0.68, s5Mat);
    drawMesh(pipeline.box, outX + 0.39, floorY + 0.25, 0, 0.04, 0.06, 0.44, M.silver);
    drawMesh(pipeline.box, outX, floorY + 0.25, 0.37, 0.42, 0.045, 0.03, M.gold);
    drawMesh(pipeline.cyl, outX + 0.34, floorY + 0.43, 0, 0.12, 0.08, 0.12, M.obsidian);
    drawMesh(pipeline.cyl, outX + 0.34, floorY + 0.48, 0, 0.08, 0.035, 0.08, M.silver);

    // 安装于 AGV 顶部的液压升降立柱与敞顶装甲金条托架
    drawMesh(pipeline.cyl, outX - 0.02, (agvDeckY + beltY - 0.06) / 2, 0, 0.24, Math.max(0.12, beltY - 0.06 - agvDeckY), 0.24, M.silver);
    drawMesh(pipeline.box, outX - 0.02, beltY - 0.04, 0, 0.68, 0.1, 0.74, M.obsidian);
    drawMesh(pipeline.box, outX - 0.02, beltY + 0.02, 0, 0.58, 0.045, 0.62, M.gold);
    drawMesh(pipeline.box, outX, beltY + 0.1, -0.34, 0.64, 0.18, 0.07, s5Mat);
    drawMesh(pipeline.box, outX, beltY + 0.1, 0.34, 0.64, 0.18, 0.07, s5Mat);
    drawMesh(pipeline.box, outX + 0.3, beltY + 0.1, 0, 0.07, 0.18, 0.74, s5Mat);
    for (const [cxOff, czOff] of [[-0.31, -0.34], [-0.31, 0.34], [0.3, -0.34], [0.3, 0.34]]) {
      drawMesh(pipeline.box, outX + cxOff, beltY + 0.11, czOff, 0.1, 0.22, 0.1, M.gold);
    }
    // 承载于 AGV 托架上的 24K 纯金条：停靠时装入空托架，满载驶离，空载返回
    if (showThirdBar) {
      drawMesh(pipeline.ingot, outX - 0.02, beltY + 0.16 + dropOffset, 0, 0.44, 0.17, 0.24, M.gold);
    }

    // 8. 主产线托盘 — 沿主传送带完成三阶段物料形态演变：
    //    阶段 1（x < towerX）：哑光银原料行情坯（行情接入原料坯）
    //    阶段 2（towerX <= x < pressX）：吸收五层模型塔青色因子核 -> 发光青色因子锭
    //    阶段 3（x >= pressX）：在 LightGBM 压合机中与 Qlib 金色模型晶圆压合 -> 带模型印记的 24K 金条
    for (let k = 0; k < 3; k++) {
      const pPhase = (auditState.pulse + k / 3) % 1;
      const rawX = lerp(-2.72, 2.86, pPhase);
      const px = gateBlocked && rawX > pitX - 0.26 ? (pitX - 0.26 - k * 0.06) : rawX;
      const blockedHere = gateBlocked && rawX > pitX - 0.26;
      const hasFactors = px >= towerX - 0.04;
      const isInjectingNow = Math.abs(px - towerX) < 0.14;
      const isFused = !blockedHere && px >= pressX - 0.04;
      const isFusingNow = !blockedHere && Math.abs(px - pressX) < 0.14;
      drawMesh(pipeline.box, px, beltY + 0.08, 0, 0.34, 0.07, 0.4, M.silver);
      if (!hasFactors) {
        // 到达五层模型塔前的原始行情原料坯
        drawMesh(pipeline.box, px, beltY + 0.18, 0, 0.24, 0.14, 0.3, M.titanium);
      } else {
        // 充能青色因子锭（模型塔与压合机之间）-> 含毛刺融合金锭 -> 纯净拉丝 24K 金条（通过风控修边后）
        const isPureGold = isFused && px >= riskX;
        const ingotMat = blockedHere
          ? M.amberGlow
          : (isPureGold ? M.gold : (isFusingNow ? M.amberGlow : (isFused ? M.gold : (isInjectingNow ? M.mintGlow : M.cyanGlow))));
        drawMesh(
          pipeline.ingot,
          px,
          beltY + 0.19,
          0,
          isPureGold ? 0.26 : 0.24,
          isPureGold ? 0.16 : 0.15,
          isPureGold ? 0.38 : 0.32,
          ingotMat
        );
        if (isFused) {
          // 压合在 24K 金条顶部的 Qlib 认证模型印记
          drawMesh(pipeline.cyl, px, beltY + 0.28, 0, 0.13, 0.045, 0.13, isFusingNow ? M.amberGlow : M.mintGlow);
          // 通过风控修边机械头前（pressX <= px < riskX）：金条侧面附着暗琥珀色风险毛刺
          // 通过风控修边机械头后（px >= riskX）：风险毛刺被剥离，呈现纯净无瑕 24K 金条
          if (px < riskX) {
            drawMesh(pipeline.box, px + 0.04, beltY + 0.2, -0.17, 0.11, 0.1, 0.09, M.obsidian, 0.25, 0.35);
            drawMesh(pipeline.box, px - 0.05, beltY + 0.17, 0.17, 0.09, 0.08, 0.08, M.amberGlow, -0.2, 0.2);
          }
        }
      }
    }

    // 9. 统一风格的三维反向滚筒回流传送带（两条反馈闭环采用一致的精加工迷你传送带结构）
    // （a）后置高架回流迷你传送带：持仓账本 -> 高架反向滚筒回流传送带 -> 五层模型加工塔
    const railY = 1.44;
    const railZ = -0.44;
    const railStart = 2.98;
    const railEnd = -0.92;
    const railLen = railStart - railEnd;
    const railMidX = (railStart + railEnd) * 0.5;
    const pipeGoldActive = isExec || isModels || isOver;
    const railGuardMat = pipeGoldActive ? M.gold : M.titanium;

    // 位于主传送带后方、直接落地的独立高架支撑立柱
    for (const cxRail of [railEnd + 0.08, 1.04, railStart - 0.08]) {
      drawMesh(pipeline.cyl, cxRail, (floorY + railY - 0.06) / 2, railZ - 0.08, 0.07, railY - 0.06 - floorY, 0.07, M.titanium);
      drawMesh(pipeline.cyl, cxRail, (floorY + railY - 0.06) / 2, railZ + 0.08, 0.07, railY - 0.06 - floorY, 0.07, M.titanium);
      drawMesh(pipeline.box, cxRail, floorY + 0.025, railZ, 0.18, 0.05, 0.26, M.obsidian);
    }
    // 精加工高架 U 型槽床身与双侧拉丝金色护栏
    drawMesh(pipeline.box, railMidX, railY - 0.03, railZ, railLen + 0.2, 0.075, 0.26, M.obsidian);
    drawMesh(pipeline.box, railMidX, railY + 0.02, railZ - 0.13, railLen + 0.2, 0.055, 0.038, railGuardMat);
    drawMesh(pipeline.box, railMidX, railY + 0.02, railZ + 0.13, railLen + 0.2, 0.055, 0.038, railGuardMat);
    // 沿高架回流传送带由右向左反向滚动的迷你不锈钢滚筒
    const topRollerSpacing = 0.16;
    for (let trx = railStart - 0.04 - beltPhase * topRollerSpacing; trx >= railEnd + 0.04; trx -= topRollerSpacing) {
      drawMesh(pipeline.cyl, trx, railY + 0.01, railZ, 0.032, 0.2, 0.032, M.silver, Math.PI / 2, 0);
    }
    // 连接右侧金库与左侧五层模型塔的垂直对接升降井
    drawMesh(pipeline.box, railStart, (beltY + 0.56 + railY) / 2, (railZ - 0.16) * 0.5, 0.18, railY - beltY - 0.52, 0.18, M.obsidian);
    drawMesh(pipeline.box, railStart, railY + 0.08, railZ, 0.18, 0.09, 0.22, M.titanium);
    drawMesh(pipeline.box, railEnd, (tierYs[4] + 0.12 + railY) / 2, (railZ + towerZ) * 0.5, 0.18, railY - tierYs[4] - 0.1, 0.18, M.obsidian);
    drawMesh(pipeline.box, railEnd, railY + 0.08, railZ, 0.18, 0.09, 0.22, M.gold);
    // 两台沿高架回流滚筒自右向左运行的发光遥测反馈穿梭车
    for (const off of [0.1, 0.6]) {
      const topShuttleX = lerp(railStart - 0.12, railEnd + 0.12, (auditState.pulse + off) % 1);
      drawMesh(pipeline.box, topShuttleX, railY + 0.07, railZ, 0.16, 0.06, 0.18, M.silver);
      drawMesh(pipeline.cyl, topShuttleX, railY + 0.115, railZ, 0.11, 0.06, 0.11, M.amberGlow);
    }

    // （b）前侧精密回流迷你传送带闭环：持仓账本 -> 独立侧置回流迷你传送带 -> 独立风控安全门
    const retZ = 0.78;
    const retY = beltY - 0.14;
    const retX1 = 2.16, retX2 = 2.98;
    const retLen = retX2 - retX1;
    const retMidX = (retX1 + retX2) * 0.5;
    // 避让主传送带底板的独立落地支柱
    for (const rxLeg of [retX1 + 0.08, retX2 - 0.08]) {
      drawMesh(pipeline.cyl, rxLeg, (floorY + retY - 0.05) / 2, retZ, 0.065, retY - 0.05 - floorY, 0.065, M.titanium);
      drawMesh(pipeline.box, rxLeg, floorY + 0.025, retZ, 0.16, 0.05, 0.18, M.obsidian);
    }
    // 精加工迷你传送带 U 型槽床身与金色装饰侧栏
    drawMesh(pipeline.box, retMidX, retY - 0.03, retZ, retLen + 0.18, 0.07, 0.24, M.obsidian);
    drawMesh(pipeline.box, retMidX, retY + 0.02, retZ - 0.12, retLen + 0.18, 0.05, 0.035, (isExec || isOver) ? M.gold : M.titanium);
    drawMesh(pipeline.box, retMidX, retY + 0.02, retZ + 0.12, retLen + 0.18, 0.05, 0.035, (isExec || isOver) ? M.gold : M.titanium);
    // 沿侧置回流带由右向左反向滚动的迷你不锈钢滚筒
    const miniSpacing = 0.14;
    for (let mrx = retX2 - 0.04 - beltPhase * miniSpacing; mrx >= retX1 + 0.02; mrx -= miniSpacing) {
      drawMesh(pipeline.cyl, mrx, retY + 0.01, retZ, 0.032, 0.18, 0.032, M.silver, Math.PI / 2, 0);
    }
    // 精准对接右侧金库与左侧风控门的进出转接桥
    drawMesh(pipeline.box, retX2, retY + 0.02, (0.38 + retZ) * 0.5, 0.18, 0.07, retZ - 0.36, M.obsidian);
    drawMesh(pipeline.box, retX1, retY + 0.02, (0.38 + retZ) * 0.5, 0.18, 0.07, retZ - 0.36, M.obsidian);
    drawMesh(pipeline.box, retX2, retY + 0.08, retZ, 0.16, 0.09, 0.18, M.titanium);
    drawMesh(pipeline.box, retX1, retY + 0.08, retZ, 0.16, 0.09, 0.18, M.gold);
    // 沿侧置回流迷你传送带自右向左运行的发光风控遥测穿梭车
    const retShuttleX = lerp(retX2 - 0.08, retX1 + 0.08, auditState.pulse);
    drawMesh(pipeline.box, retShuttleX, retY + 0.07, retZ, 0.15, 0.06, 0.16, M.silver);
    drawMesh(pipeline.cyl, retShuttleX, retY + 0.11, retZ, 0.1, 0.06, 0.1, M.amberGlow);

    // （c）Qlib 传输滑槽与同步样本晶圆已在上方工位 04 中统一绘制

    // =========================================================================
    // 高清 HUD 叠加层（仅绘制全景工位标签与聚焦态标注胶囊）
    // =========================================================================
    if (!hudCtx) return;
    hudCtx.clearRect(0, 0, width, height);

    hudCtx.save();
    if (isOver) {
      hudCtx.font = `600 ${9.5 * dpr}px "PingFang SC", "Microsoft YaHei", sans-serif`;
      const labels: [number, number, number, string, string][] = [
        [-2.2, floorY - 0.14, 0.76, "01 行情上料", "#b8e9f5"],
        [towerX, tierYs[4] + 0.36, towerZ, "02 五层模型加工塔", "#b8e9f5"],
        [0.48, beltY + 1.54, 0, "03 PIT时钟闸门与压合", "#b8e9f5"],
        [0.66, floorY - 0.14, qcZ + 0.48, "04 Qlib质检准入", "#88ecc8"],
        [2.56, beltY + 1.26, 0, "05 风控机械臂与金库", "#f5ca8a"],
      ];
      for (const [zx, zy, zz, text, color] of labels) {
        const s = projectWorldToScreen([zx, zy, zz], vp, width, height);
        hudCtx.fillStyle = color;
        hudCtx.textAlign = "center";
        hudCtx.fillText(text, s.x, s.y);
      }
    } else {
      let anchor3d: Vec3 = [-2.04, beltY + 0.72, 0];
      let accent = "#8ce3f1";
      let labelText = SCENE_CALLOUTS[active] || SCENE_CALLOUTS.overview;
      if (isIngest) { anchor3d = [-2.04, beltY + 0.72, 0]; accent = "#ffae64"; }
      else if (isModels) { anchor3d = [towerX, tierYs[4] + 0.14, towerZ + 0.24]; accent = "#ffae64"; }
      else if (isFusion) {
        anchor3d = [pitX, barrierY + 0.22, 0.2];
        accent = gateBlocked ? "#ffae64" : "#8ce3f1";
        labelText = PIT_CUTOFF_CALLOUTS[auditState.cutoff] || PIT_CUTOFF_CALLOUTS.after;
      }
      else if (isAdmission) { anchor3d = [0.66, beltY + 0.34, qcZ]; accent = "#7ee8c4"; }
      else if (isExec) { anchor3d = [2.58, beltY + 0.62, 0]; accent = "#ffae64"; }

      const anchor2d = projectWorldToScreen(anchor3d, vp, width, height);
      const toRight = anchor2d.x < width * 0.52;
      const elbowX = clamp(anchor2d.x + (toRight ? 40 * dpr : -40 * dpr), 24 * dpr, width - 24 * dpr);
      const elbowY = clamp(anchor2d.y - 34 * dpr, 28 * dpr, height - 28 * dpr);
      const endX = clamp(elbowX + (toRight ? 115 * dpr : -115 * dpr), 18 * dpr, width - 18 * dpr);

      hudCtx.strokeStyle = accent;
      hudCtx.lineWidth = 1.25 * dpr;
      hudCtx.beginPath();
      hudCtx.moveTo(anchor2d.x, anchor2d.y);
      hudCtx.lineTo(elbowX, elbowY);
      hudCtx.lineTo(endX, elbowY);
      hudCtx.stroke();

      hudCtx.beginPath();
      hudCtx.arc(anchor2d.x, anchor2d.y, 4 * dpr, 0, Math.PI * 2);
      hudCtx.fillStyle = accent;
      hudCtx.fill();
      hudCtx.beginPath();
      hudCtx.arc(anchor2d.x, anchor2d.y, 8.5 * dpr, 0, Math.PI * 2);
      hudCtx.strokeStyle = accent;
      hudCtx.globalAlpha = 0.45;
      hudCtx.stroke();
      hudCtx.globalAlpha = 1;

      hudCtx.font = `600 ${11 * dpr}px "PingFang SC", "Microsoft YaHei", sans-serif`;
      const textW = hudCtx.measureText(labelText).width;
      const pillW = textW + 16 * dpr;
      const pillH = 23 * dpr;
      const pillX = toRight ? Math.min(endX - pillW, width - pillW - 10 * dpr) : Math.max(endX, 10 * dpr);
      const pillY = elbowY - pillH - 4 * dpr;
      hudCtx.fillStyle = "rgba(7, 16, 25, 0.92)";
      hudCtx.strokeStyle = accent;
      hudCtx.lineWidth = 1 * dpr;
      hudCtx.beginPath();
      hudCtx.roundRect(pillX, pillY, pillW, pillH, 5 * dpr);
      hudCtx.fill();
      hudCtx.stroke();
      hudCtx.fillStyle = "#f2fbff";
      hudCtx.textAlign = "left";
      hudCtx.textBaseline = "middle";
      hudCtx.fillText(labelText, pillX + 8 * dpr, pillY + pillH / 2 + 0.5 * dpr);
    }
    hudCtx.restore();
  }

  function startAuditLoop(): void {
    if (reduceMotionQuery.matches) {
      renderAuditModel(performance.now());
      return;
    }
    if (auditState.rafId) return;
    function tick(now: number): void {
      renderAuditModel(now);
      auditState.rafId = requestAnimationFrame(tick);
    }
    auditState.rafId = requestAnimationFrame(tick);
  }

  function stopAuditLoop(): void {
    if (auditState.rafId) {
      cancelAnimationFrame(auditState.rafId);
      auditState.rafId = 0;
    }
  }

  const detachOrbit = attachOrbitPointerControls(auditCanvas, (dx, dy) => {
    auditState.userYawOffset += dx * 0.0085;
    auditState.userPitchOffset = clamp(auditState.userPitchOffset + dy * 0.0055, -0.35, 0.45);
    renderAuditModel(performance.now());
  });

  const onResize = (): void => renderAuditModel(performance.now());
  const onMotionChange = (): void => {
    if (reduceMotionQuery.matches) {
      stopAuditLoop();
      renderAuditModel(performance.now());
    } else if (auditState.visible) {
      startAuditLoop();
    }
  };

  const onVisibilityChange = (): void => {
    if (document.hidden) {
      stopAuditLoop();
    } else if (auditState.visible) {
      startAuditLoop();
    }
  };

  const onContextLost = (e: Event): void => {
    e.preventDefault();
    stopAuditLoop();
    auditCanvas.setAttribute("data-webgl-lost", "true");
  };
  const onContextRestored = (): void => {
    auditCanvas.removeAttribute("data-webgl-lost");
    initFactoryGpu();
    if (auditState.visible) startAuditLoop();
    renderAuditModel(performance.now());
  };

  auditCanvas.addEventListener("webglcontextlost", onContextLost);
  auditCanvas.addEventListener("webglcontextrestored", onContextRestored);
  window.addEventListener("resize", onResize);
  if (typeof document !== "undefined") {
    document.addEventListener("visibilitychange", onVisibilityChange);
  }
  reduceMotionQuery.addEventListener("change", onMotionChange);

  let labObserver: IntersectionObserver | null = null;
  if (typeof IntersectionObserver !== "undefined" && labEl) {
    labObserver = new IntersectionObserver(
      (entries) => {
        auditState.visible = entries[0].isIntersecting;
        if (auditState.visible) startAuditLoop();
        else stopAuditLoop();
      },
      { threshold: 0.1 }
    );
    labObserver.observe(labEl);
  } else {
    auditState.visible = true;
    startAuditLoop();
  }

  renderAuditModel(performance.now());

  return {
    setScene(key: ResearchSceneKey): void {
      const cam = SCENE_CAMERAS[key] || SCENE_CAMERAS.overview;
      auditState.scene = key;
      auditState.targetYaw = cam.yaw;
      auditState.targetPitch = cam.pitch;
      auditState.targetZoom = cam.zoom;
      auditState.targetPanX = cam.panX;
      auditState.targetPanY = cam.panY;
      auditState.userYawOffset = 0;
      auditState.userPitchOffset = 0;
      auditState.playStart = performance.now();
      renderAuditModel(performance.now());
    },
    setCutoff(val: PitCutoff): void {
      auditState.cutoff = val;
      auditState.playStart = performance.now();
      renderAuditModel(performance.now());
    },
    turn(dir: number): void {
      auditState.userYawOffset += dir * 0.42;
      renderAuditModel(performance.now());
    },
    replay(): void {
      auditState.playStart = performance.now();
      auditState.userYawOffset = 0;
      auditState.userPitchOffset = 0;
      if (!reduceMotionQuery.matches) {
        auditState.towerFan *= 0.15;
        auditState.admissionPull *= 0.15;
        auditState.ledgerTray *= 0.15;
      }
      renderAuditModel(performance.now());
    },
    dispose(): void {
      stopAuditLoop();
      detachOrbit();
      if (labObserver) labObserver.disconnect();
      auditCanvas.removeEventListener("webglcontextlost", onContextLost);
      auditCanvas.removeEventListener("webglcontextrestored", onContextRestored);
      window.removeEventListener("resize", onResize);
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", onVisibilityChange);
      }
      reduceMotionQuery.removeEventListener("change", onMotionChange);
      disposeSharedPbrPipeline(gl, pbr);
      pbr = null;
    },
  };
}
