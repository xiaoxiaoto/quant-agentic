import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { mountGlobe3D } from "../portal/globe3dEngine";

/** 构造最小可用的共享 PBR WebGL 上下文桩对象。 */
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
    TEXTURE_2D: 0x0de1,
    TEXTURE0: 0x84c0,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    REPEAT: 0x2901,
    CLAMP_TO_EDGE: 0x812f,
    LINEAR: 0x2601,
    RGBA: 0x1908,
    UNSIGNED_BYTE: 0x1401,
    createShader: vi.fn(() => ({})),
    shaderSource: vi.fn(),
    compileShader: vi.fn(),
    getShaderParameter: () => true,
    getShaderInfoLog: () => "",
    deleteShader: vi.fn(),
    createProgram: vi.fn(() => ({})),
    attachShader: vi.fn(),
    linkProgram: vi.fn(),
    getProgramParameter: () => true,
    getProgramInfoLog: () => "",
    deleteProgram: vi.fn(),
    createBuffer: vi.fn(() => ({})),
    bindBuffer: vi.fn(),
    bufferData: vi.fn(),
    deleteBuffer: vi.fn(),
    createTexture: vi.fn(() => ({})),
    activeTexture: vi.fn(),
    bindTexture: vi.fn(),
    texParameteri: vi.fn(),
    texImage2D: vi.fn(),
    deleteTexture: vi.fn(),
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
    uniform1i: vi.fn(),
    enableVertexAttribArray: vi.fn(),
    vertexAttribPointer: vi.fn(),
    drawElements: vi.fn(),
  };
}

describe("globe3dEngine", () => {
  const originalMatchMedia = window.matchMedia;
  const originalRaf = window.requestAnimationFrame;
  const originalCancelRaf = window.cancelAnimationFrame;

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
    vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => {
      cb(performance.now());
      return 1;
    });
    vi.stubGlobal("cancelAnimationFrame", vi.fn());
  });

  afterEach(() => {
    Object.defineProperty(window, "matchMedia", {
      writable: true,
      configurable: true,
      value: originalMatchMedia,
    });
    vi.stubGlobal("requestAnimationFrame", originalRaf);
    vi.stubGlobal("cancelAnimationFrame", originalCancelRaf);
    vi.restoreAllMocks();
  });

  it("使用共享 PBR 三角网格管线渲染地球，投影城市坐标并在 dispose 时释放 GPU 资源", () => {
    const gl = createMockWebGLContext();
    const canvas = document.createElement("canvas");
    vi.spyOn(canvas, "getContext").mockReturnValue(gl as never);
    const onFrame = vi.fn();

    const ctrl = mountGlobe3D({
      canvas,
      observeTarget: canvas,
      cities: [
        { key: "london", lat: 51.5, lon: -0.1 },
        { key: "shanghai", lat: 31.2, lon: 121.5 },
        { key: "bank", lat: 39.9, lon: 116.4 },
      ],
      initialLon: (102.4 * Math.PI) / 180,
      initialLat: (39.9 * 0.45 * Math.PI) / 180,
      onFrame,
    });

    expect(gl.drawElements).toHaveBeenCalled();
    expect(onFrame).toHaveBeenCalled();
    const [pins] = onFrame.mock.calls[0];
    expect(pins.bank.visible).toBe(true);
    expect(pins.shanghai.visible).toBe(true);

    ctrl.setTarget((15.9 * Math.PI) / 180, (51.5 * 0.45 * Math.PI) / 180, [0.32, 0.86, 0.98]);
    const [londonPins] = onFrame.mock.calls[onFrame.mock.calls.length - 1];
    expect(londonPins.london.visible).toBe(true);

    ctrl.dispose();
    expect(gl.deleteBuffer).toHaveBeenCalled();
    expect(gl.deleteProgram).toHaveBeenCalled();
    expect(gl.deleteShader).toHaveBeenCalledTimes(2);
    expect(gl.deleteTexture).toHaveBeenCalled();
  });

  it("支持 webglcontextlost 标记与 webglcontextrestored 管线重建", () => {
    const gl = createMockWebGLContext();
    const canvas = document.createElement("canvas");
    vi.spyOn(canvas, "getContext").mockReturnValue(gl as never);

    const ctrl = mountGlobe3D({
      canvas,
      observeTarget: canvas,
      cities: [
        { key: "london", lat: 51.5, lon: -0.1 },
        { key: "shanghai", lat: 31.2, lon: 121.5 },
        { key: "bank", lat: 39.9, lon: 116.4 },
      ],
      initialLon: 0,
      initialLat: 0,
      onFrame: vi.fn(),
    });

    const lostEvent = new Event("webglcontextlost", { cancelable: true });
    canvas.dispatchEvent(lostEvent);
    expect(lostEvent.defaultPrevented).toBe(true);
    expect(canvas.getAttribute("data-webgl-lost")).toBe("true");

    canvas.dispatchEvent(new Event("webglcontextrestored"));
    expect(canvas.getAttribute("data-webgl-lost")).toBeNull();
    expect(gl.createProgram).toHaveBeenCalledTimes(2);

    ctrl.dispose();
  });
});
