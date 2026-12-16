/** 全球黄金市场三维地球 WebGL PBR 渲染引擎（与研究方法三维工厂共享 webglPbrEngine 渲染管线）。 */

import type { HeroMarketKey } from "./portalData";
import {
  attachOrbitPointerControls,
  bindPbrMesh,
  buildUvSphereMesh,
  clamp,
  createSharedPbrPipeline,
  disposeSharedPbrPipeline,
  drawPbrMesh,
  mat4LookAt,
  mat4Mul,
  mat4Perspective,
  mat4RotateXY,
  projectWorldToScreen,
  uploadPbrMesh,
  type GpuMesh,
  type SharedPbrPipeline,
  type Vec3,
} from "./webglPbrEngine";

export interface GlobeCitySpec {
  key: HeroMarketKey;
  lat: number;
  lon: number;
}

export interface ProjectedCityPin {
  x: number;
  y: number;
  visible: boolean;
  depth: number;
}

export interface Globe3DController {
  setTarget: (lonRad: number, latRad: number, accentRgb?: Vec3) => void;
  invalidate: (forceBeam?: boolean) => void;
  dispose: () => void;
}

export interface MountGlobe3DOptions {
  canvas: HTMLCanvasElement;
  observeTarget: HTMLElement | null;
  cities: readonly GlobeCitySpec[];
  initialLon: number;
  initialLat: number;
  textureUrl?: string;
  onFrame: (pins: Record<HeroMarketKey, ProjectedCityPin>, forceBeam: boolean) => void;
}

const CAMERA_DIST = 5.2;
const CAMERA_FOV = 2 * Math.atan(1 / (CAMERA_DIST * 0.964));
const DEFAULT_RIM: Vec3 = [0.32, 0.86, 0.98];

/** 将经纬度转换为单位球面三维坐标。 */
export function latLonToVec3(latDeg: number, lonDeg: number): Vec3 {
  const lat = (latDeg * Math.PI) / 180;
  const lon = (lonDeg * Math.PI) / 180;
  return [Math.cos(lat) * Math.sin(lon), Math.sin(lat), Math.cos(lat) * Math.cos(lon)];
}

/** 使用与 PBR 地球完全一致的旋转与透视矩阵将城市坐标投影到画布百分比坐标。 */
export function projectGlobeCity(
  latDeg: number,
  lonDeg: number,
  rotLonRad: number,
  rotLatRad: number,
  vp: Float32Array
): ProjectedCityPin {
  const [vx, vy, vz] = latLonToVec3(latDeg, lonDeg);
  const cY = Math.cos(-rotLonRad);
  const sY = Math.sin(-rotLonRad);
  const x1 = vx * cY + vz * sY;
  const z1 = -vx * sY + vz * cY;
  const cX = Math.cos(-rotLatRad);
  const sX = Math.sin(-rotLatRad);
  const y2 = vy * cX - z1 * sX;
  const z2 = vy * sX + z1 * cX;
  const screen = projectWorldToScreen([x1, y2, z2], vp, 100, 100);
  return {
    x: screen.x,
    y: screen.y,
    visible: z2 > 0.08,
    depth: z2,
  };
}

/** 挂载全球黄金市场三维地球（共享 PBR 管线、按需渲染、触控/鼠标拖拽与上下文丢失恢复）。 */
export function mountGlobe3D(options: MountGlobe3DOptions): Globe3DController {
  const {
    canvas,
    observeTarget,
    cities,
    initialLon,
    initialLat,
    textureUrl = "/earth-blue-marble.jpg",
    onFrame,
  } = options;

  const gl = canvas.getContext("webgl", {
    alpha: true,
    antialias: true,
    premultipliedAlpha: true,
    powerPreference: "high-performance",
  });

  let pipeline: SharedPbrPipeline | null = null;
  let sphereMesh: GpuMesh | null = null;
  let tex: WebGLTexture | null = null;
  let img: HTMLImageElement | null = null;
  let texReady = false;
  let alive = true;
  let rafId = 0;

  const curRot = { lon: initialLon, lat: initialLat };
  const targetRot = { lon: initialLon, lat: initialLat };
  let rimColor: Vec3 = DEFAULT_RIM;

  let inViewport = true;
  let docHidden = typeof document !== "undefined" ? document.hidden : false;
  const motionQuery =
    typeof window !== "undefined" && typeof window.matchMedia === "function"
      ? window.matchMedia("(prefers-reduced-motion: reduce)")
      : null;
  let reducedMotion = motionQuery?.matches ?? false;
  let needsRender = true;
  let pendingForceBeam = true;

  const viewMat = mat4LookAt([0, 0, CAMERA_DIST], [0, 0, 0], [0, 1, 0]);
  const projMat = mat4Perspective(CAMERA_FOV, 1, 0.5, 20);
  const vpMat = mat4Mul(projMat, viewMat);

  const initGpu = (): void => {
    if (!gl) return;
    pipeline = createSharedPbrPipeline(gl);
    sphereMesh = uploadPbrMesh(gl, pipeline, buildUvSphereMesh(36, 56));
    if (gl.createTexture && gl.bindTexture && gl.texParameteri) {
      tex = gl.createTexture();
      if (tex) {
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      }
    }
    if (typeof Image !== "undefined") {
      img = new Image();
      img.onload = () => {
        if (!alive || !gl || !tex || !img) return;
        gl.bindTexture?.(gl.TEXTURE_2D, tex);
        gl.texImage2D?.(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        texReady = true;
        scheduleRender(false);
      };
      img.src = textureUrl;
    }
  };

  const stopLoop = (): void => {
    if (rafId !== 0) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
  };

  const step = (): void => {
    rafId = 0;
    if (!alive || !inViewport || docHidden) return;

    let dLon = targetRot.lon - curRot.lon;
    while (dLon > Math.PI) dLon -= Math.PI * 2;
    while (dLon < -Math.PI) dLon += Math.PI * 2;
    const dLat = targetRot.lat - curRot.lat;

    const converged =
      reducedMotion || (Math.abs(dLon) < 0.0005 && Math.abs(dLat) < 0.0005);
    if (converged) {
      curRot.lon = targetRot.lon;
      curRot.lat = targetRot.lat;
    } else {
      curRot.lon += dLon * 0.12;
      curRot.lat += dLat * 0.12;
    }

    if (gl && pipeline && sphereMesh) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const sz = Math.max(200, Math.round((canvas.clientWidth || 220) * dpr));
      if (canvas.width !== sz || canvas.height !== sz) {
        canvas.width = sz;
        canvas.height = sz;
      }
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

      gl.useProgram(pipeline.prog);
      gl.uniformMatrix4fv(pipeline.uVP, false, vpMat);
      gl.uniform3f(pipeline.uCamPos, 0, 0, CAMERA_DIST);
      gl.uniform3f(pipeline.uWarmLightPos, 2.2, 1.4, 2.8);
      gl.uniform3f(pipeline.uWarmLightColor, 0.96, 0.78, 0.48);

      bindPbrMesh(gl, pipeline, sphereMesh);
      const model = mat4RotateXY(-curRot.lat, -curRot.lon, 1.0);
      drawPbrMesh(gl, pipeline, sphereMesh, model, {
        a: texReady ? [1.25, 1.28, 1.32] : [0.14, 0.34, 0.46],
        m: 0.08,
        r: 0.62,
        e: texReady ? [0.02, 0.04, 0.06] : [0.03, 0.08, 0.12],
        hasTex: texReady,
        tex,
        rimColor,
        rimStrength: 0.92,
      });
    }

    const pins = {} as Record<HeroMarketKey, ProjectedCityPin>;
    for (const city of cities) {
      pins[city.key] = projectGlobeCity(city.lat, city.lon, curRot.lon, curRot.lat, vpMat);
    }

    const forceBeam = pendingForceBeam;
    pendingForceBeam = false;
    onFrame(pins, forceBeam);

    needsRender = !converged;
    if (!converged) {
      rafId = requestAnimationFrame(step);
    }
  };

  const scheduleRender = (forceBeam = false): void => {
    if (!alive) return;
    needsRender = true;
    if (forceBeam) pendingForceBeam = true;
    if (rafId !== 0 || !inViewport || docHidden) return;
    let ranSync = false;
    const id = requestAnimationFrame(() => {
      ranSync = true;
      step();
    });
    if (!ranSync) {
      rafId = id;
    }
  };

  initGpu();

  const detachOrbit = attachOrbitPointerControls(canvas, (dx, dy) => {
    targetRot.lon -= dx * 0.0085;
    targetRot.lat = clamp(targetRot.lat + dy * 0.0065, -0.85, 0.85);
    scheduleRender(true);
  });

  const onContextLost = (e: Event): void => {
    e.preventDefault();
    stopLoop();
    canvas.setAttribute("data-webgl-lost", "true");
  };
  const onContextRestored = (): void => {
    canvas.removeAttribute("data-webgl-lost");
    texReady = false;
    initGpu();
    scheduleRender(true);
  };
  canvas.addEventListener("webglcontextlost", onContextLost);
  canvas.addEventListener("webglcontextrestored", onContextRestored);

  let observer: IntersectionObserver | null = null;
  const target = observeTarget ?? canvas;
  if (typeof IntersectionObserver !== "undefined" && target) {
    observer = new IntersectionObserver((entries) => {
      const visible = entries.some((entry) => entry.isIntersecting);
      inViewport = visible;
      if (!visible) {
        stopLoop();
      } else if (needsRender) {
        scheduleRender(false);
      }
    });
    observer.observe(target);
  }

  const onVisibilityChange = (): void => {
    docHidden = document.hidden;
    if (docHidden) {
      stopLoop();
    } else if (needsRender) {
      scheduleRender(false);
    }
  };
  if (typeof document !== "undefined") {
    document.addEventListener("visibilitychange", onVisibilityChange);
  }

  const onMotionChange = (e: MediaQueryListEvent): void => {
    reducedMotion = e.matches;
    if (reducedMotion && needsRender) {
      scheduleRender(false);
    }
  };
  motionQuery?.addEventListener?.("change", onMotionChange);

  scheduleRender(true);

  return {
    setTarget(lonRad: number, latRad: number, accentRgb?: Vec3): void {
      targetRot.lon = lonRad;
      targetRot.lat = latRad;
      if (accentRgb) rimColor = accentRgb;
      scheduleRender(true);
    },
    invalidate(forceBeam = false): void {
      scheduleRender(forceBeam);
    },
    dispose(): void {
      alive = false;
      stopLoop();
      detachOrbit();
      observer?.disconnect();
      canvas.removeEventListener("webglcontextlost", onContextLost);
      canvas.removeEventListener("webglcontextrestored", onContextRestored);
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", onVisibilityChange);
      }
      motionQuery?.removeEventListener?.("change", onMotionChange);
      if (img) {
        img.onload = null;
        img.onerror = null;
      }
      if (gl && tex) {
        gl.deleteTexture?.(tex);
        tex = null;
      }
      disposeSharedPbrPipeline(gl, pipeline);
      pipeline = null;
      sphereMesh = null;
    },
  };
}
