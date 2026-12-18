/** 黄金量化研究门户共享 WebGL PBR 渲染引擎核心（统一全球黄金市场地球与研究方法三维工厂的渲染管线、几何、光照与交互）。 */

export type Vec3 = [number, number, number];

export interface MeshGeometry {
  pos: Float32Array;
  norm: Float32Array;
  uv: Float32Array;
  idx: Uint16Array;
}

export interface GpuMesh {
  vb: WebGLBuffer | null;
  nb: WebGLBuffer | null;
  uvb: WebGLBuffer | null;
  ib: WebGLBuffer | null;
  count: number;
}

export interface PbrMaterialSpec {
  a: Vec3;
  m: number;
  r: number;
  e?: Vec3;
  alpha?: number;
  unlit?: boolean;
  hasTex?: boolean;
  tex?: WebGLTexture | null;
  rimColor?: Vec3;
  rimStrength?: number;
  isFloor?: boolean;
}

export interface SharedPbrPipeline {
  prog: WebGLProgram;
  vs: WebGLShader;
  fs: WebGLShader;
  aPos: number;
  aNorm: number;
  aUv: number;
  uModel: WebGLUniformLocation | null;
  uVP: WebGLUniformLocation | null;
  uCamPos: WebGLUniformLocation | null;
  uAlbedo: WebGLUniformLocation | null;
  uMetallic: WebGLUniformLocation | null;
  uRoughness: WebGLUniformLocation | null;
  uEmissive: WebGLUniformLocation | null;
  uAlpha: WebGLUniformLocation | null;
  uUnlit: WebGLUniformLocation | null;
  uWarmLightPos: WebGLUniformLocation | null;
  uWarmLightColor: WebGLUniformLocation | null;
  uIsFloor: WebGLUniformLocation | null;
  uHasTex: WebGLUniformLocation | null;
  uTex: WebGLUniformLocation | null;
  uRimColor: WebGLUniformLocation | null;
  uRimStrength: WebGLUniformLocation | null;
  meshes: GpuMesh[];
}

export function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/** 4x4 列主序矩阵乘法。 */
export function mat4Mul(a: Float32Array, b: Float32Array): Float32Array {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      o[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return o;
}

/** 透视投影矩阵。 */
export function mat4Perspective(
  fovRad: number,
  aspect: number,
  near: number,
  far: number
): Float32Array {
  const f = 1 / Math.tan(fovRad / 2);
  const nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}

/** 相机视图矩阵。 */
export function mat4LookAt(eye: Vec3, target: Vec3, up: Vec3): Float32Array {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  const zl = Math.hypot(zx, zy, zz) || 1;
  zx /= zl;
  zy /= zl;
  zz /= zl;
  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  const xl = Math.hypot(xx, xy, xz) || 1;
  xx /= xl;
  xy /= xl;
  xz /= xl;
  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;
  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
    1,
  ]);
}

/** 平移 + 旋转（Rz * Rx）+ 缩放变换矩阵。 */
export function mat4TRS(
  tx: number,
  ty: number,
  tz: number,
  sx: number,
  sy: number,
  sz: number,
  rotX = 0,
  rotZ = 0
): Float32Array {
  const cx = Math.cos(rotX);
  const sxr = Math.sin(rotX);
  const cz = Math.cos(rotZ);
  const szr = Math.sin(rotZ);
  const m00 = cz * sx;
  const m01 = szr * sx;
  const m02 = 0;
  const m10 = -szr * cx * sy;
  const m11 = cz * cx * sy;
  const m12 = sxr * sy;
  const m20 = szr * sxr * sz;
  const m21 = -cz * sxr * sz;
  const m22 = cx * sz;
  return new Float32Array([
    m00, m01, m02, 0,
    m10, m11, m12, 0,
    m20, m21, m22, 0,
    tx, ty, tz, 1,
  ]);
}

/** 围绕 X/Y 轴旋转的球体/轨道模型矩阵（先绕 Y 轴转经度，再绕 X 轴转纬度）。 */
export function mat4RotateXY(rotX: number, rotY: number, scale = 1): Float32Array {
  const cy = Math.cos(rotY);
  const sy = Math.sin(rotY);
  const cx = Math.cos(rotX);
  const sx = Math.sin(rotX);
  // R = Rx(rotX) * Ry(rotY)
  return new Float32Array([
    cy * scale, sx * sy * scale, -cx * sy * scale, 0,
    0, cx * scale, sx * scale, 0,
    sy * scale, -sx * cy * scale, cx * cy * scale, 0,
    0, 0, 0, 1,
  ]);
}

/** 连接两点的圆柱管段变换矩阵。 */
export function mat4Pipe(p1: Vec3, p2: Vec3, radius: number): Float32Array {
  const dx = p2[0] - p1[0];
  const dy = p2[1] - p1[1];
  const dz = p2[2] - p1[2];
  const len = Math.hypot(dx, dy, dz) || 0.0001;
  const uy: Vec3 = [dx / len, dy / len, dz / len];
  const ref: Vec3 = Math.abs(uy[1]) < 0.92 ? [0, 1, 0] : [1, 0, 0];
  let ux: Vec3 = [
    uy[1] * ref[2] - uy[2] * ref[1],
    uy[2] * ref[0] - uy[0] * ref[2],
    uy[0] * ref[1] - uy[1] * ref[0],
  ];
  const uxl = Math.hypot(ux[0], ux[1], ux[2]) || 1;
  ux = [ux[0] / uxl, ux[1] / uxl, ux[2] / uxl];
  const uz: Vec3 = [
    ux[1] * uy[2] - ux[2] * uy[1],
    ux[2] * uy[0] - ux[0] * uy[2],
    ux[0] * uy[1] - ux[1] * uy[0],
  ];
  const d = radius * 2;
  const mx = (p1[0] + p2[0]) * 0.5;
  const my = (p1[1] + p2[1]) * 0.5;
  const mz = (p1[2] + p2[2]) * 0.5;
  return new Float32Array([
    ux[0] * d, ux[1] * d, ux[2] * d, 0,
    uy[0] * len, uy[1] * len, uy[2] * len, 0,
    uz[0] * d, uz[1] * d, uz[2] * d, 0,
    mx, my, mz, 1,
  ]);
}

/** 将三维世界坐标投影为二维屏幕坐标。 */
export function projectWorldToScreen(
  pt: Vec3,
  vp: Float32Array,
  width: number,
  height: number
): { x: number; y: number } {
  const x = pt[0];
  const y = pt[1];
  const z = pt[2];
  const cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12];
  const cy = vp[1] * x + vp[5] * y + vp[9] * z + vp[13];
  const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
  const invW = cw > 0.001 ? 1 / cw : 1;
  return {
    x: (cx * invW * 0.5 + 0.5) * width,
    y: (0.5 - cy * invW * 0.5) * height,
  };
}

/** 构建带球面 UV 坐标的单位球体网格（供全球黄金市场三维地球使用）。 */
export function buildUvSphereMesh(latBands = 40, lonBands = 64): MeshGeometry {
  const p: number[] = [];
  const n: number[] = [];
  const uv: number[] = [];
  const idx: number[] = [];

  for (let latIdx = 0; latIdx <= latBands; latIdx++) {
    const v = latIdx / latBands;
    const lat = (0.5 - v) * Math.PI; // +PI/2 (北极) -> -PI/2 (南极)
    const cosLat = Math.cos(lat);
    const sinLat = Math.sin(lat);

    for (let lonIdx = 0; lonIdx <= lonBands; lonIdx++) {
      const u = lonIdx / lonBands;
      const lon = (u - 0.5) * Math.PI * 2; // -PI -> +PI
      const x = cosLat * Math.sin(lon);
      const y = sinLat;
      const z = cosLat * Math.cos(lon);
      p.push(x, y, z);
      n.push(x, y, z);
      uv.push(u, v);
    }
  }

  const stride = lonBands + 1;
  for (let i = 0; i < latBands; i++) {
    for (let j = 0; j < lonBands; j++) {
      const a = i * stride + j;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      idx.push(a, c, b, b, c, d);
    }
  }

  return {
    pos: new Float32Array(p),
    norm: new Float32Array(n),
    uv: new Float32Array(uv),
    idx: new Uint16Array(idx),
  };
}

/** 构建超椭球倒角金属方块网格。 */
export function buildBeveledBoxMesh(): MeshGeometry {
  const p: number[] = [];
  const n: number[] = [];
  const uv: number[] = [];
  const idx: number[] = [];
  const pow = 0.24;
  const spow = (v: number, e: number): number => Math.sign(v) * Math.pow(Math.abs(v), e);
  const rings = 18;
  const slices = 28;
  for (let i = 0; i <= rings; i++) {
    const v = (i / rings) * Math.PI - Math.PI / 2;
    const cv = Math.cos(v);
    const sv = Math.sin(v);
    for (let j = 0; j <= slices; j++) {
      const u = (j / slices) * Math.PI * 2;
      const cu = Math.cos(u);
      const su = Math.sin(u);
      const x = 0.5 * spow(cv, pow) * spow(cu, pow);
      const y = 0.5 * spow(sv, pow);
      const z = 0.5 * spow(cv, pow) * spow(su, pow);
      const nx = spow(cv, 2 - pow) * spow(cu, 2 - pow);
      const ny = spow(sv, 2 - pow);
      const nz = spow(cv, 2 - pow) * spow(su, 2 - pow);
      const nl = Math.hypot(nx, ny, nz) || 1;
      p.push(x, y, z);
      n.push(nx / nl, ny / nl, nz / nl);
      uv.push(j / slices, i / rings);
    }
  }
  const stride = slices + 1;
  for (let i = 0; i < rings; i++) {
    for (let j = 0; j < slices; j++) {
      const a = i * stride + j;
      const b1 = a + 1;
      const c = a + stride;
      const d = c + 1;
      idx.push(a, c, b1, b1, c, d);
    }
  }
  return {
    pos: new Float32Array(p),
    norm: new Float32Array(n),
    uv: new Float32Array(uv),
    idx: new Uint16Array(idx),
  };
}

/** 构建带上下倒角的精加工圆柱体网格。 */
export function buildBeveledCylinderMesh(segs = 32): MeshGeometry {
  const p: number[] = [];
  const n: number[] = [];
  const uv: number[] = [];
  const idx: number[] = [];
  const profile: [number, number, number, number][] = [
    [-0.5, 0.0, -1, 0],
    [-0.5, 0.43, -1, 0],
    [-0.45, 0.5, -0.5, 0.86],
    [0.43, 0.5, 0, 1],
    [0.48, 0.46, 0.6, 0.8],
    [0.5, 0.41, 1, 0],
    [0.5, 0.0, 1, 0],
  ];
  for (let r = 0; r < profile.length; r++) {
    const [y, rad, ny, nr] = profile[r];
    for (let s = 0; s <= segs; s++) {
      const a = (s / segs) * Math.PI * 2;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      p.push(ca * rad, y, sa * rad);
      const nl = Math.hypot(ca * nr, ny, sa * nr) || 1;
      n.push((ca * nr) / nl, ny / nl, (sa * nr) / nl);
      uv.push(s / segs, r / (profile.length - 1));
    }
  }
  const stride = segs + 1;
  for (let r = 0; r < profile.length - 1; r++) {
    for (let s = 0; s < segs; s++) {
      const a = r * stride + s;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      idx.push(a, b, c, b, d, c);
    }
  }
  return {
    pos: new Float32Array(p),
    norm: new Float32Array(n),
    uv: new Float32Array(uv),
    idx: new Uint16Array(idx),
  };
}

/** 构建梯形倒角浇铸金条网格。 */
export function buildGoldBarMesh(): MeshGeometry {
  const p: number[] = [];
  const n: number[] = [];
  const uv: number[] = [];
  const idx: number[] = [];
  const rings = [
    { y: -0.5, sx: 0.5, sz: 0.5, ny: -1.0, nr: 0.0 },
    { y: -0.46, sx: 0.5, sz: 0.5, ny: -0.35, nr: 0.93 },
    { y: 0.4, sx: 0.36, sz: 0.32, ny: 0.28, nr: 0.96 },
    { y: 0.5, sx: 0.31, sz: 0.27, ny: 0.85, nr: 0.52 },
    { y: 0.5, sx: 0.0, sz: 0.0, ny: 1.0, nr: 0.0 },
  ];
  const S = 24;
  const spow = (v: number, e: number): number => Math.sign(v) * Math.pow(Math.abs(v), e);
  for (let r = 0; r < rings.length; r++) {
    const { y, sx, sz, ny, nr } = rings[r];
    for (let s = 0; s <= S; s++) {
      const a = (s / S) * Math.PI * 2;
      const ca = spow(Math.cos(a), 0.32);
      const sa = spow(Math.sin(a), 0.32);
      p.push(ca * sx, y, sa * sz);
      const nx = Math.cos(a) * nr;
      const nz = Math.sin(a) * nr;
      const nl = Math.hypot(nx, ny, nz) || 1;
      n.push(nx / nl, ny / nl, nz / nl);
      uv.push(s / S, r / (rings.length - 1));
    }
  }
  const stride = S + 1;
  for (let r = 0; r < rings.length - 1; r++) {
    for (let s = 0; s < S; s++) {
      const a = r * stride + s;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      idx.push(a, b, c, b, d, c);
    }
  }
  return {
    pos: new Float32Array(p),
    norm: new Float32Array(n),
    uv: new Float32Array(uv),
    idx: new Uint16Array(idx),
  };
}

/** 构建抛物面卫星接收天线网格。 */
export function buildDishMesh(): MeshGeometry {
  const p: number[] = [];
  const n: number[] = [];
  const uv: number[] = [];
  const idx: number[] = [];
  const S = 28;
  const rings: [number, number, number, number][] = [
    [0.0, -0.18, 0, 1],
    [0.18, -0.14, 0.25, 0.96],
    [0.36, -0.02, 0.52, 0.85],
    [0.5, 0.16, 0.72, 0.69],
    [0.5, 0.21, 0.95, 0.3],
    [0.36, 0.04, 0.5, -0.86],
    [0.18, -0.08, 0.25, -0.96],
    [0.0, -0.12, 0, -1],
  ];
  for (let r = 0; r < rings.length; r++) {
    const [rad, y, nr, ny] = rings[r];
    for (let s = 0; s <= S; s++) {
      const a = (s / S) * Math.PI * 2;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      p.push(ca * rad, y, sa * rad);
      const nl = Math.hypot(ca * nr, ny, sa * nr) || 1;
      n.push((ca * nr) / nl, ny / nl, (sa * nr) / nl);
      uv.push(s / S, r / (rings.length - 1));
    }
  }
  const stride = S + 1;
  for (let r = 0; r < rings.length - 1; r++) {
    for (let s = 0; s < S; s++) {
      const a = r * stride + s;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      idx.push(a, c, b, b, c, d);
    }
  }
  return {
    pos: new Float32Array(p),
    norm: new Float32Array(n),
    uv: new Float32Array(uv),
    idx: new Uint16Array(idx),
  };
}

/** 构建面向 +Z 轴的单位平面矩形网格（用于全息玻璃屏、观察窗与监视器画面，UV 原点位于左上角匹配 Canvas2D）。 */
export function buildQuadMesh(): MeshGeometry {
  return {
    pos: new Float32Array([
      -0.5, -0.5, 0,
       0.5, -0.5, 0,
       0.5,  0.5, 0,
      -0.5,  0.5, 0,
    ]),
    norm: new Float32Array([
      0, 0, 1,
      0, 0, 1,
      0, 0, 1,
      0, 0, 1,
    ]),
    uv: new Float32Array([
      0, 1,
      1, 1,
      1, 0,
      0, 0,
    ]),
    idx: new Uint16Array([0, 1, 2, 0, 2, 3]),
  };
}

/** 共享 PBR 着色器管线：支持纯色金属/粗糙度材质、可选纹理贴图、大气边缘光与 ACES 色调映射。 */
export function createSharedPbrPipeline(gl: WebGLRenderingContext): SharedPbrPipeline {
  const vsSrc = `
    attribute vec3 aPos;
    attribute vec3 aNorm;
    attribute vec2 aUv;
    uniform mat4 uModel;
    uniform mat4 uVP;
    varying vec3 vWorldPos;
    varying vec3 vWorldNorm;
    varying vec2 vUv;
    void main() {
      vec4 wp = uModel * vec4(aPos, 1.0);
      vWorldPos = wp.xyz;
      vUv = aUv;
      vec3 col0 = uModel[0].xyz;
      vec3 col1 = uModel[1].xyz;
      vec3 col2 = uModel[2].xyz;
      vec3 invScale2 = vec3(
        1.0 / max(dot(col0, col0), 0.0001),
        1.0 / max(dot(col1, col1), 0.0001),
        1.0 / max(dot(col2, col2), 0.0001)
      );
      vec3 nCorr = mat3(col0 * invScale2.x, col1 * invScale2.y, col2 * invScale2.z) * aNorm;
      vWorldNorm = normalize(nCorr);
      gl_Position = uVP * wp;
    }
  `;

  const fsSrc = `
    precision highp float;
    varying vec3 vWorldPos;
    varying vec3 vWorldNorm;
    varying vec2 vUv;
    uniform vec3 uCamPos;
    uniform vec3 uAlbedo;
    uniform float uMetallic;
    uniform float uRoughness;
    uniform vec3 uEmissive;
    uniform vec3 uWarmLightPos;
    uniform vec3 uWarmLightColor;
    uniform float uIsFloor;
    uniform float uHasTex;
    uniform sampler2D uTex;
    uniform vec3 uRimColor;
    uniform float uRimStrength;
    uniform float uAlpha;
    uniform float uUnlit;

    vec3 sampleStudioEnv(vec3 dir, float rough) {
      float y = clamp(dir.y, -1.0, 1.0);
      vec3 env = mix(vec3(0.015, 0.03, 0.045), vec3(0.11, 0.16, 0.21), smoothstep(-0.25, 0.35, y));
      env = mix(env, vec3(0.78, 0.87, 0.94), smoothstep(0.42, 0.88, y));
      float sb1 = smoothstep(0.55 - rough * 0.25, 0.92, dot(dir, normalize(vec3(-0.35, 0.88, 0.32))));
      float sb2 = smoothstep(0.62 - rough * 0.22, 0.95, dot(dir, normalize(vec3(0.55, 0.72, -0.42))));
      env += vec3(0.95, 0.98, 1.0) * sb1 * (1.25 - rough * 0.6);
      env += vec3(0.32, 0.64, 0.78) * sb2 * (0.65 - rough * 0.3);
      float band = exp(-pow((y - 0.04) * 7.5, 2.0));
      env *= (1.0 - band * 0.58 * (1.0 - rough));
      return env;
    }

    float ggx(float ndh, float rough) {
      float a = rough * rough;
      float a2 = a * a;
      float d = ndh * ndh * (a2 - 1.0) + 1.0;
      return a2 / max(3.14159 * d * d, 0.0005);
    }

    void main() {
      vec3 N = normalize(vWorldNorm);
      vec3 V = normalize(uCamPos - vWorldPos);
      float ndv = max(dot(N, V), 0.001);
      vec3 R = reflect(-V, N);

      vec3 baseAlbedo = uAlbedo;
      if (uHasTex > 0.5) {
        vec3 texSample = texture2D(uTex, vUv).rgb;
        // 将 sRGB 贴图转至线性空间并与冷青调色调校准，保持与暗青玻璃背景融合
        float lum = dot(texSample, vec3(0.299, 0.587, 0.114));
        vec3 tinted = mix(vec3(lum) * vec3(0.76, 0.92, 1.0), texSample, 0.86);
        baseAlbedo = pow(clamp(tinted, 0.0, 1.0), vec3(2.2)) * uAlbedo;
      }

      vec3 F0 = mix(vec3(0.04), baseAlbedo, uMetallic);
      vec3 F = F0 + (1.0 - F0) * pow(1.0 - ndv, 4.5);

      vec3 envSpec = sampleStudioEnv(R, uRoughness);
      vec3 envDiff = sampleStudioEnv(N, 0.85) * baseAlbedo * (1.0 - uMetallic);

      vec3 L1 = normalize(vec3(-0.38, 0.86, 0.36));
      vec3 H1 = normalize(L1 + V);
      float ndl1 = max(dot(N, L1), 0.0);
      float spec1 = ggx(max(dot(N, H1), 0.0), max(uRoughness, 0.08));
      vec3 keyLight = (envDiff * 0.25 + F * spec1 * 0.42) * ndl1 * vec3(0.92, 0.97, 1.0);

      vec3 toWarm = uWarmLightPos - vWorldPos;
      float dist = length(toWarm);
      vec3 L2 = toWarm / max(dist, 0.001);
      vec3 H2 = normalize(L2 + V);
      float ndl2 = max(dot(N, L2), 0.0);
      float atten = 1.0 / (1.0 + 0.34 * dist + 0.28 * dist * dist);
      float spec2 = ggx(max(dot(N, H2), 0.0), max(uRoughness * 0.9, 0.09));
      vec3 warmBounce = (baseAlbedo * (1.0 - uMetallic) * 0.45 + F * spec2 * 1.15 + baseAlbedo * uMetallic * 0.38) * ndl2 * atten * uWarmLightColor * 3.1;

      float ao = uHasTex > 0.5
        ? 1.0
        : clamp(smoothstep(-0.98, 0.25, vWorldPos.y) * 0.72 + 0.28, 0.22, 1.0);

      vec3 rim = uRimColor * pow(1.0 - ndv, 2.8) * uRimStrength;
      vec3 color = (envDiff * 0.42 + envSpec * F * (0.95 - uRoughness * 0.45) + keyLight) * ao + warmBounce + uEmissive + rim;

      if (uIsFloor > 0.5) {
        float r = length(vWorldPos.xz * vec2(0.24, 0.44));
        float vig = smoothstep(1.25, 0.15, r);
        float beltAO = 1.0 - 0.62 * exp(-pow(vWorldPos.z * 1.65, 2.0)) * smoothstep(3.4, 2.5, abs(vWorldPos.x));
        color = color * beltAO * vig;
        float alpha = clamp(vig * 0.88, 0.0, 0.88);
        color = (color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14);
        color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));
        gl_FragColor = vec4(color, alpha);
        return;
      }

      if (uUnlit > 0.5) {
        vec4 texVal = uHasTex > 0.5 ? texture2D(uTex, vUv) : vec4(1.0);
        vec3 outCol = texVal.rgb * uAlbedo + uEmissive;
        gl_FragColor = vec4(clamp(outCol, 0.0, 1.0), clamp(texVal.a * uAlpha, 0.0, 1.0));
        return;
      }

      color = (color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14);
      color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));
      gl_FragColor = vec4(color, clamp(uAlpha, 0.0, 1.0));
    }
  `;

  const compile = (type: number, src: string): WebGLShader => {
    const s = gl.createShader(type);
    if (!s) throw new Error("无法创建 WebGL 着色器");
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      const info = gl.getShaderInfoLog(s) || "着色器编译失败";
      gl.deleteShader?.(s);
      throw new Error(info);
    }
    return s;
  };

  const vs = compile(gl.VERTEX_SHADER, vsSrc);
  const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  if (!prog) throw new Error("无法创建 WebGL 着色器程序");
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog) || "着色器链接失败";
    gl.deleteProgram?.(prog);
    gl.deleteShader?.(vs);
    gl.deleteShader?.(fs);
    throw new Error(info);
  }

  return {
    prog,
    vs,
    fs,
    aPos: gl.getAttribLocation(prog, "aPos"),
    aNorm: gl.getAttribLocation(prog, "aNorm"),
    aUv: gl.getAttribLocation(prog, "aUv"),
    uModel: gl.getUniformLocation(prog, "uModel"),
    uVP: gl.getUniformLocation(prog, "uVP"),
    uCamPos: gl.getUniformLocation(prog, "uCamPos"),
    uAlbedo: gl.getUniformLocation(prog, "uAlbedo"),
    uMetallic: gl.getUniformLocation(prog, "uMetallic"),
    uRoughness: gl.getUniformLocation(prog, "uRoughness"),
    uEmissive: gl.getUniformLocation(prog, "uEmissive"),
    uAlpha: gl.getUniformLocation(prog, "uAlpha"),
    uUnlit: gl.getUniformLocation(prog, "uUnlit"),
    uWarmLightPos: gl.getUniformLocation(prog, "uWarmLightPos"),
    uWarmLightColor: gl.getUniformLocation(prog, "uWarmLightColor"),
    uIsFloor: gl.getUniformLocation(prog, "uIsFloor"),
    uHasTex: gl.getUniformLocation(prog, "uHasTex"),
    uTex: gl.getUniformLocation(prog, "uTex"),
    uRimColor: gl.getUniformLocation(prog, "uRimColor"),
    uRimStrength: gl.getUniformLocation(prog, "uRimStrength"),
    meshes: [],
  };
}

/** 上传几何体顶点、法线、UV 与索引缓冲至 GPU 并登记到管线以便统一释放。 */
export function uploadPbrMesh(
  gl: WebGLRenderingContext,
  pipeline: SharedPbrPipeline,
  geom: MeshGeometry
): GpuMesh {
  const vb = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vb);
  gl.bufferData(gl.ARRAY_BUFFER, geom.pos, gl.STATIC_DRAW);

  const nb = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, nb);
  gl.bufferData(gl.ARRAY_BUFFER, geom.norm, gl.STATIC_DRAW);

  const uvb = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, uvb);
  gl.bufferData(gl.ARRAY_BUFFER, geom.uv, gl.STATIC_DRAW);

  const ib = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, geom.idx, gl.STATIC_DRAW);

  const mesh: GpuMesh = { vb, nb, uvb, ib, count: geom.idx.length };
  pipeline.meshes.push(mesh);
  return mesh;
}

/** 绑定网格顶点属性（仅在切换网格时调用）。 */
export function bindPbrMesh(
  gl: WebGLRenderingContext,
  pipeline: SharedPbrPipeline,
  mesh: GpuMesh
): void {
  if (pipeline.aPos >= 0) {
    gl.bindBuffer(gl.ARRAY_BUFFER, mesh.vb);
    gl.enableVertexAttribArray(pipeline.aPos);
    gl.vertexAttribPointer(pipeline.aPos, 3, gl.FLOAT, false, 0, 0);
  }
  if (pipeline.aNorm >= 0) {
    gl.bindBuffer(gl.ARRAY_BUFFER, mesh.nb);
    gl.enableVertexAttribArray(pipeline.aNorm);
    gl.vertexAttribPointer(pipeline.aNorm, 3, gl.FLOAT, false, 0, 0);
  }
  if (pipeline.aUv >= 0 && mesh.uvb) {
    gl.bindBuffer(gl.ARRAY_BUFFER, mesh.uvb);
    gl.enableVertexAttribArray(pipeline.aUv);
    gl.vertexAttribPointer(pipeline.aUv, 2, gl.FLOAT, false, 0, 0);
  }
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.ib);
}

/** 使用统一 PBR 管线绘制单个网格实例。 */
export function drawPbrMesh(
  gl: WebGLRenderingContext,
  pipeline: SharedPbrPipeline,
  mesh: GpuMesh,
  model: Float32Array,
  mat: PbrMaterialSpec
): void {
  gl.uniformMatrix4fv(pipeline.uModel, false, model);
  gl.uniform3fv(pipeline.uAlbedo, mat.a);
  gl.uniform1f(pipeline.uMetallic, mat.m);
  gl.uniform1f(pipeline.uRoughness, mat.r);
  const em = mat.e || [0, 0, 0];
  gl.uniform3f(pipeline.uEmissive, em[0], em[1], em[2]);
  if (pipeline.uAlpha) {
    gl.uniform1f(pipeline.uAlpha, mat.alpha ?? 1.0);
  }
  if (pipeline.uUnlit) {
    gl.uniform1f(pipeline.uUnlit, mat.unlit ? 1.0 : 0.0);
  }
  gl.uniform1f(pipeline.uIsFloor, mat.isFloor ? 1.0 : 0.0);

  const useTex = Boolean(mat.hasTex && mat.tex);
  if (pipeline.uHasTex) {
    gl.uniform1f(pipeline.uHasTex, useTex ? 1.0 : 0.0);
  }
  if (useTex && mat.tex && gl.activeTexture && gl.bindTexture) {
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, mat.tex);
    if (pipeline.uTex) gl.uniform1i?.(pipeline.uTex, 0);
  }

  const rimColor = mat.rimColor || [0, 0, 0];
  if (pipeline.uRimColor) {
    gl.uniform3f(pipeline.uRimColor, rimColor[0], rimColor[1], rimColor[2]);
  }
  if (pipeline.uRimStrength) {
    gl.uniform1f(pipeline.uRimStrength, mat.rimStrength ?? 0.0);
  }

  gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_SHORT, 0);
}

/** 释放共享 PBR 管线占用的所有 GPU 缓冲与着色器资源。 */
export function disposeSharedPbrPipeline(
  gl: WebGLRenderingContext | null,
  pipeline: SharedPbrPipeline | null
): void {
  if (!gl || !pipeline) return;
  for (const mesh of pipeline.meshes) {
    if (mesh.vb) gl.deleteBuffer?.(mesh.vb);
    if (mesh.nb) gl.deleteBuffer?.(mesh.nb);
    if (mesh.uvb) gl.deleteBuffer?.(mesh.uvb);
    if (mesh.ib) gl.deleteBuffer?.(mesh.ib);
  }
  pipeline.meshes.length = 0;
  gl.deleteProgram?.(pipeline.prog);
  gl.deleteShader?.(pipeline.vs);
  gl.deleteShader?.(pipeline.fs);
}

/** 为 3D 画布绑定统一的 Pointer Events 轨道拖拽旋转交互（桌面鼠标与移动端触控共用）。 */
export function attachOrbitPointerControls(
  canvas: HTMLCanvasElement,
  onDrag: (dx: number, dy: number) => void
): () => void {
  let dragPointerId: number | null = null;
  let lastX = 0;
  let lastY = 0;

  const onPointerDown = (e: PointerEvent): void => {
    dragPointerId = e.pointerId;
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture?.(e.pointerId);
    canvas.setAttribute("data-dragging", "");
  };

  const onPointerMove = (e: PointerEvent): void => {
    if (dragPointerId !== e.pointerId) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    onDrag(dx, dy);
  };

  const onPointerUp = (e: PointerEvent): void => {
    if (dragPointerId !== e.pointerId) return;
    dragPointerId = null;
    canvas.removeAttribute("data-dragging");
  };

  canvas.addEventListener("pointerdown", onPointerDown);
  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerup", onPointerUp);
  canvas.addEventListener("pointercancel", onPointerUp);

  return () => {
    canvas.removeAttribute("data-dragging");
    canvas.removeEventListener("pointerdown", onPointerDown);
    canvas.removeEventListener("pointermove", onPointerMove);
    canvas.removeEventListener("pointerup", onPointerUp);
    canvas.removeEventListener("pointercancel", onPointerUp);
  };
}
