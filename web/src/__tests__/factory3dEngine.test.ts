import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { mountFactory3D } from "../portal/factory3dEngine";
import type { ResearchSceneKey } from "../portal/portalData";

/** 构造最小可用的 WebGL 渲染上下文桩对象，覆盖引擎初始化与绘制调用。 */
function createMockWebGLContext() {
  return {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    STATIC_DRAW: 0x88e4,
    COLOR_BUFFER_BIT: 0x4000,
    DEPTH_BUFFER_BIT: 0x0100,
    DEPTH_TEST: 0x0b71,
    BLEND: 0x0be2,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    FLOAT: 0x1406,
    TRIANGLES: 0x0004,
    UNSIGNED_SHORT: 0x1403,
    createShader: () => ({}),
    shaderSource: vi.fn(),
    compileShader: vi.fn(),
    getShaderParameter: () => true,
    getShaderInfoLog: () => "",
    createProgram: () => ({}),
    attachShader: vi.fn(),
    linkProgram: vi.fn(),
    getProgramParameter: () => true,
    getProgramInfoLog: () => "",
    createBuffer: () => ({}),
    bindBuffer: vi.fn(),
    bufferData: vi.fn(),
    getAttribLocation: () => 0,
    getUniformLocation: () => ({}),
    viewport: vi.fn(),
    clearColor: vi.fn(),
    clear: vi.fn(),
    enable: vi.fn(),
    blendFunc: vi.fn(),
    useProgram: vi.fn(),
    uniformMatrix4fv: vi.fn(),
    uniform3fv: vi.fn(),
    uniform3f: vi.fn(),
    uniform1f: vi.fn(),
    enableVertexAttribArray: vi.fn(),
    vertexAttribPointer: vi.fn(),
    drawElements: vi.fn(),
  };
}

/** 构造 2D HUD 上下文桩对象，用于验证标注文案渲染。 */
function createMockHudContext() {
  return {
    clearRect: vi.fn(),
    save: vi.fn(),
    restore: vi.fn(),
    fillText: vi.fn(),
    measureText: (text: string) => ({ width: text.length * 10 }),
    beginPath: vi.fn(),
    moveTo: vi.fn(),
    lineTo: vi.fn(),
    stroke: vi.fn(),
    arc: vi.fn(),
    fill: vi.fn(),
    roundRect: vi.fn(),
    font: "",
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    textAlign: "left",
    textBaseline: "alphabetic",
    globalAlpha: 1,
  };
}

/** 构造带尺寸与上下文桩的画布元素。 */
function createCanvasMock(context: unknown): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  vi.spyOn(canvas, "getBoundingClientRect").mockReturnValue({
    width: 640,
    height: 360,
    top: 0,
    left: 0,
    right: 640,
    bottom: 360,
    x: 0,
    y: 0,
    toJSON: () => ({}),
  });
  vi.spyOn(canvas, "getContext").mockReturnValue(context as never);
  return canvas;
}

describe("factory3dEngine", () => {
  const originalMatchMedia = window.matchMedia;

  beforeEach(() => {
    Object.defineProperty(window, "matchMedia", {
      writable: true,
      configurable: true,
      value: vi.fn().mockReturnValue({
        matches: true,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      }),
    });
  });

  afterEach(() => {
    Object.defineProperty(window, "matchMedia", {
      writable: true,
      configurable: true,
      value: originalMatchMedia,
    });
    vi.restoreAllMocks();
  });

  it("切换所有场景与 PIT 截断点时正常渲染 HUD 标注文案而不抛出异常", () => {
    const gl = createMockWebGLContext();
    const hudCtx = createMockHudContext();
    const auditCanvas = createCanvasMock(gl);
    const auditHud = createCanvasMock(hudCtx);

    const ctrl = mountFactory3D(auditCanvas, auditHud, null);
    const scenes: ResearchSceneKey[] = ["overview", "ingest", "models", "fusion", "admission", "execution"];

    for (const scene of scenes) {
      expect(() => ctrl.setScene(scene)).not.toThrow();
    }

    ctrl.setScene("fusion");
    expect(() => ctrl.setCutoff("before")).not.toThrow();
    expect(() => ctrl.setCutoff("after")).not.toThrow();

    const renderedTexts = hudCtx.fillText.mock.calls.map((args) => args[0]);
    expect(renderedTexts).toContain("01 行情接入 · 多市场治理与时效校验");
    expect(renderedTexts).toContain("09:30:02 截断 · 报价尚未可用（闸门拦截）");
    expect(renderedTexts).toContain("09:31:00 截断 · 通过 PIT 可见性检查");

    ctrl.dispose();
  });

  it("当 HUD 2D 上下文不可用时安全跳过 HUD 绘制", () => {
    const gl = createMockWebGLContext();
    const auditCanvas = createCanvasMock(gl);
    const auditHud = createCanvasMock(null);

    const ctrl = mountFactory3D(auditCanvas, auditHud, null);
    expect(() => ctrl.setScene("ingest")).not.toThrow();
    expect(() => ctrl.setScene("fusion")).not.toThrow();
    ctrl.dispose();
  });

  it("点击画布中不同设备热区时同步触发场景切换回调，点击空白返回全景", () => {
    const gl = createMockWebGLContext();
    const hudCtx = createMockHudContext();
    const auditCanvas = createCanvasMock(gl);
    const auditHud = createCanvasMock(hudCtx);
    const onSelect = vi.fn();

    const ctrl = mountFactory3D(auditCanvas, auditHud, null, onSelect);

    // 点击 04 Qlib 准入长机台中心附近（画布 640x360，x=54% -> 346, y=62% -> 223）
    auditCanvas.dispatchEvent(new MouseEvent("pointerdown", { clientX: 346, clientY: 223, bubbles: true }));
    window.dispatchEvent(new MouseEvent("pointerup", { clientX: 346, clientY: 223, bubbles: true }));
    expect(onSelect).toHaveBeenLastCalledWith("admission");

    // 聚焦状态下点击洁净室空白区域（右上角洁净墙面）返回全景
    auditCanvas.dispatchEvent(new MouseEvent("pointerdown", { clientX: 610, clientY: 20, bubbles: true }));
    window.dispatchEvent(new MouseEvent("pointerup", { clientX: 610, clientY: 20, bubbles: true }));
    expect(onSelect).toHaveBeenLastCalledWith("overview");

    ctrl.dispose();
  });
});
