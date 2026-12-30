import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(path.resolve('.tools/webgpu-bench/package.json'));
const { create, globals } = require('webgpu');
Object.assign(globalThis, globals);

// ============================================================================
// ULTRA-OPTIMIZED WGSL COMPUTE KERNELS FOR WHISTLE (CHROMIUM DAWN / RDNA 3.5)
//   - G1: 32x32 Register-Blocked LDS-Tiled FP16 GEMM (high occupancy on RDNA 3.5)
//   - G2: 32x32 DP4a Hardware INT8 GEMM (dot4I8Packed -> v_dot4_i32_i8)
//   - G3: Hardware WMMA 16x16x16 Matrix-Core GEMM (chromium_experimental_subgroup_matrix!)
//   - D1: Subgroup-Cooperative Packed CQ2 + CQ4 LM Head GEMV (6.8 MB/step, weight reuse J=1..7!)
//   - D2: Subgroup-Cooperative FP16 GEMV (32 MB/step, weight reuse J=1..7!)
//   - On-GPU Subgroup Argmax (4-byte readback!) + Hardware Timestamp Queries!
// ============================================================================

const WGSL_GEMM_F16 = /* wgsl */ `
enable f16;
struct Params { M: u32, N: u32, K: u32, w_off: u32, n_off: u32, x_off: u32, y_off: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> X: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> Y: array<f16>;
@group(0) @binding(3) var<uniform> P: Params;

var<workgroup> smA: array<vec4<f16>, 256>;
var<workgroup> smB: array<vec4<f16>, 256>;

@compute @workgroup_size(8, 8, 1)
fn gemm_f16_32x32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32
) {
  let row0 = wid.x * 32u;
  let col0 = wid.y * 32u;
  let k4 = P.K >> 2u;
  let wBase = P.w_off >> 2u;
  let xBase = P.x_off >> 2u;

  var c0 = vec4<f16>(0.0h); var c1 = vec4<f16>(0.0h); var c2 = vec4<f16>(0.0h); var c3 = vec4<f16>(0.0h);
  var c4 = vec4<f16>(0.0h); var c5 = vec4<f16>(0.0h); var c6 = vec4<f16>(0.0h); var c7 = vec4<f16>(0.0h);
  var c8 = vec4<f16>(0.0h); var c9 = vec4<f16>(0.0h); var c10 = vec4<f16>(0.0h); var c11 = vec4<f16>(0.0h);
  var c12 = vec4<f16>(0.0h); var c13 = vec4<f16>(0.0h); var c14 = vec4<f16>(0.0h); var c15 = vec4<f16>(0.0h);

  let lCol = tid & 7u;
  let lRow0 = tid >> 3u;
  let lr = lid.x * 4u;
  let lc = lid.y * 4u;

  for (var kt: u32 = 0u; kt < k4; kt += 8u) {
    for (var s: u32 = 0u; s < 32u; s += 8u) {
      let rA = row0 + lRow0 + s; let rB = col0 + lRow0 + s;
      let sA = min(rA, P.M - 1u); let sB = min(rB, P.N - 1u);
      smA[(lRow0 + s) * 8u + lCol] = select(vec4<f16>(0.0h), W[wBase + sA * k4 + kt + lCol], rA < P.M);
      smB[(lRow0 + s) * 8u + lCol] = select(vec4<f16>(0.0h), X[xBase + sB * k4 + kt + lCol], rB < P.N);
    }
    workgroupBarrier();
    for (var kk: u32 = 0u; kk < 8u; kk += 1u) {
      let a0 = smA[(lr + 0u) * 8u + kk]; let a1 = smA[(lr + 1u) * 8u + kk];
      let a2 = smA[(lr + 2u) * 8u + kk]; let a3 = smA[(lr + 3u) * 8u + kk];
      let b0 = smB[(lc + 0u) * 8u + kk]; let b1 = smB[(lc + 1u) * 8u + kk];
      let b2 = smB[(lc + 2u) * 8u + kk]; let b3 = smB[(lc + 3u) * 8u + kk];
      c0 = fma(a0, b0, c0); c1 = fma(a1, b0, c1); c2 = fma(a2, b0, c2); c3 = fma(a3, b0, c3);
      c4 = fma(a0, b1, c4); c5 = fma(a1, b1, c5); c6 = fma(a2, b1, c6); c7 = fma(a3, b1, c7);
      c8 = fma(a0, b2, c8); c9 = fma(a1, b2, c9); c10 = fma(a2, b2, c10); c11 = fma(a3, b2, c11);
      c12 = fma(a0, b3, c12); c13 = fma(a1, b3, c13); c14 = fma(a2, b3, c14); c15 = fma(a3, b3, c15);
    }
    workgroupBarrier();
  }
  let oRow = row0 + lr; let oCol = col0 + lc; let yBase = P.y_off;
  if (oCol + 0u < P.N) {
    let yb = yBase + (oCol + 0u) * P.M + oRow;
    if (oRow + 0u < P.M) { Y[yb + 0u] = c0.x + c0.y + c0.z + c0.w; }
    if (oRow + 1u < P.M) { Y[yb + 1u] = c1.x + c1.y + c1.z + c1.w; }
    if (oRow + 2u < P.M) { Y[yb + 2u] = c2.x + c2.y + c2.z + c2.w; }
    if (oRow + 3u < P.M) { Y[yb + 3u] = c3.x + c3.y + c3.z + c3.w; }
  }
  if (oCol + 1u < P.N) {
    let yb = yBase + (oCol + 1u) * P.M + oRow;
    if (oRow + 0u < P.M) { Y[yb + 0u] = c4.x + c4.y + c4.z + c4.w; }
    if (oRow + 1u < P.M) { Y[yb + 1u] = c5.x + c5.y + c5.z + c5.w; }
    if (oRow + 2u < P.M) { Y[yb + 2u] = c6.x + c6.y + c6.z + c6.w; }
    if (oRow + 3u < P.M) { Y[yb + 3u] = c7.x + c7.y + c7.z + c7.w; }
  }
  if (oCol + 2u < P.N) {
    let yb = yBase + (oCol + 2u) * P.M + oRow;
    if (oRow + 0u < P.M) { Y[yb + 0u] = c8.x + c8.y + c8.z + c8.w; }
    if (oRow + 1u < P.M) { Y[yb + 1u] = c9.x + c9.y + c9.z + c9.w; }
    if (oRow + 2u < P.M) { Y[yb + 2u] = c10.x + c10.y + c10.z + c10.w; }
    if (oRow + 3u < P.M) { Y[yb + 3u] = c11.x + c11.y + c11.z + c11.w; }
  }
  if (oCol + 3u < P.N) {
    let yb = yBase + (oCol + 3u) * P.M + oRow;
    if (oRow + 0u < P.M) { Y[yb + 0u] = c12.x + c12.y + c12.z + c12.w; }
    if (oRow + 1u < P.M) { Y[yb + 1u] = c13.x + c13.y + c13.z + c13.w; }
    if (oRow + 2u < P.M) { Y[yb + 2u] = c14.x + c14.y + c14.z + c14.w; }
    if (oRow + 3u < P.M) { Y[yb + 3u] = c15.x + c15.y + c15.z + c15.w; }
  }
}
`;

const WGSL_GEMM_DP4A = /* wgsl */ `
enable f16;
struct Params { M: u32, N: u32, K: u32, w_off: u32, n_off: u32, x_off: u32, y_off: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> W_i8: array<u32>;
@group(0) @binding(1) var<storage, read> X_i8: array<u32>;
@group(0) @binding(2) var<storage, read> ScW: array<f16>;
@group(0) @binding(3) var<storage, read> ScX: array<f16>;
@group(0) @binding(4) var<storage, read_write> Y: array<f16>;
@group(0) @binding(5) var<uniform> P: Params;

var<workgroup> smA: array<u32, 512>;
var<workgroup> smB: array<u32, 512>;

@compute @workgroup_size(8, 8, 1)
fn gemm_dp4a_32x32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32
) {
  let row0 = wid.x * 32u; let col0 = wid.y * 32u;
  let k4 = P.K >> 2u; let wBase = P.w_off >> 2u; let xBase = P.x_off >> 2u;
  var c0: i32 = 0; var c1: i32 = 0; var c2: i32 = 0; var c3: i32 = 0;
  var c4: i32 = 0; var c5: i32 = 0; var c6: i32 = 0; var c7: i32 = 0;
  var c8: i32 = 0; var c9: i32 = 0; var c10: i32 = 0; var c11: i32 = 0;
  var c12: i32 = 0; var c13: i32 = 0; var c14: i32 = 0; var c15: i32 = 0;
  let lCol = tid & 15u; let lRow0 = tid >> 4u;
  let lr = lid.x * 4u; let lc = lid.y * 4u;

  for (var kt: u32 = 0u; kt < k4; kt += 16u) {
    for (var s: u32 = 0u; s < 32u; s += 4u) {
      let rA = row0 + lRow0 + s; let rB = col0 + lRow0 + s;
      let sA = min(rA, P.M - 1u); let sB = min(rB, P.N - 1u);
      smA[(lRow0 + s) * 16u + lCol] = select(0u, W_i8[wBase + sA * k4 + kt + lCol], rA < P.M);
      smB[(lRow0 + s) * 16u + lCol] = select(0u, X_i8[xBase + sB * k4 + kt + lCol], rB < P.N);
    }
    workgroupBarrier();
    for (var kk: u32 = 0u; kk < 16u; kk += 1u) {
      let a0 = smA[(lr + 0u) * 16u + kk]; let a1 = smA[(lr + 1u) * 16u + kk];
      let a2 = smA[(lr + 2u) * 16u + kk]; let a3 = smA[(lr + 3u) * 16u + kk];
      let b0 = smB[(lc + 0u) * 16u + kk]; let b1 = smB[(lc + 1u) * 16u + kk];
      let b2 = smB[(lc + 2u) * 16u + kk]; let b3 = smB[(lc + 3u) * 16u + kk];
      c0 += dot4I8Packed(a0, b0); c1 += dot4I8Packed(a1, b0); c2 += dot4I8Packed(a2, b0); c3 += dot4I8Packed(a3, b0);
      c4 += dot4I8Packed(a0, b1); c5 += dot4I8Packed(a1, b1); c6 += dot4I8Packed(a2, b1); c7 += dot4I8Packed(a3, b1);
      c8 += dot4I8Packed(a0, b2); c9 += dot4I8Packed(a1, b2); c10 += dot4I8Packed(a2, b2); c11 += dot4I8Packed(a3, b2);
      c12 += dot4I8Packed(a0, b3); c13 += dot4I8Packed(a1, b3); c14 += dot4I8Packed(a2, b3); c15 += dot4I8Packed(a3, b3);
    }
    workgroupBarrier();
  }
  let oRow = row0 + lr; let oCol = col0 + lc; let yBase = P.y_off;
  let sw0 = f32(ScW[P.n_off + min(oRow + 0u, P.M - 1u)]);
  let sw1 = f32(ScW[P.n_off + min(oRow + 1u, P.M - 1u)]);
  let sw2 = f32(ScW[P.n_off + min(oRow + 2u, P.M - 1u)]);
  let sw3 = f32(ScW[P.n_off + min(oRow + 3u, P.M - 1u)]);
  if (oCol + 0u < P.N) {
    let sx = f32(ScX[oCol + 0u]); let yb = yBase + (oCol + 0u) * P.M + oRow;
    if (oRow + 0u < P.M) { Y[yb + 0u] = f16(f32(c0) * sw0 * sx); }
    if (oRow + 1u < P.M) { Y[yb + 1u] = f16(f32(c1) * sw1 * sx); }
    if (oRow + 2u < P.M) { Y[yb + 2u] = f16(f32(c2) * sw2 * sx); }
    if (oRow + 3u < P.M) { Y[yb + 3u] = f16(f32(c3) * sw3 * sx); }
  }
  if (oCol + 1u < P.N) {
    let sx = f32(ScX[oCol + 1u]); let yb = yBase + (oCol + 1u) * P.M + oRow;
    if (oRow + 0u < P.M) { Y[yb + 0u] = f16(f32(c4) * sw0 * sx); }
    if (oRow + 1u < P.M) { Y[yb + 1u] = f16(f32(c5) * sw1 * sx); }
    if (oRow + 2u < P.M) { Y[yb + 2u] = f16(f32(c6) * sw2 * sx); }
    if (oRow + 3u < P.M) { Y[yb + 3u] = f16(f32(c7) * sw3 * sx); }
  }
  if (oCol + 2u < P.N) {
    let sx = f32(ScX[oCol + 2u]); let yb = yBase + (oCol + 2u) * P.M + oRow;
    if (oRow + 0u < P.M) { Y[yb + 0u] = f16(f32(c8) * sw0 * sx); }
    if (oRow + 1u < P.M) { Y[yb + 1u] = f16(f32(c9) * sw1 * sx); }
    if (oRow + 2u < P.M) { Y[yb + 2u] = f16(f32(c10) * sw2 * sx); }
    if (oRow + 3u < P.M) { Y[yb + 3u] = f16(f32(c11) * sw3 * sx); }
  }
  if (oCol + 3u < P.N) {
    let sx = f32(ScX[oCol + 3u]); let yb = yBase + (oCol + 3u) * P.M + oRow;
    if (oRow + 0u < P.M) { Y[yb + 0u] = f16(f32(c12) * sw0 * sx); }
    if (oRow + 1u < P.M) { Y[yb + 1u] = f16(f32(c13) * sw1 * sx); }
    if (oRow + 2u < P.M) { Y[yb + 2u] = f16(f32(c14) * sw2 * sx); }
    if (oRow + 3u < P.M) { Y[yb + 3u] = f16(f32(c15) * sw3 * sx); }
  }
}
`;

const WGSL_GEMM_WMMA = /* wgsl */ `
enable f16;
enable subgroups;
enable chromium_experimental_subgroup_matrix;

struct Params { M: u32, N: u32, K: u32, w_off: u32, n_off: u32, x_off: u32, y_off: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<f16>;
@group(0) @binding(1) var<storage, read> X: array<f16>;
@group(0) @binding(2) var<storage, read_write> Y: array<f16>;
@group(0) @binding(3) var<uniform> P: Params;

@compute @workgroup_size(64, 1, 1)
fn gemm_wmma_16x16(@builtin(workgroup_id) wid: vec3<u32>) {
  let row0 = min(wid.x * 16u, P.M - 16u);
  let col0 = min(wid.y * 16u, P.N - 16u);
  var acc = subgroup_matrix_result<f16, 16, 16>();
  for (var k: u32 = 0u; k < P.K; k += 16u) {
    let mA = subgroupMatrixLoad<subgroup_matrix_left<f16, 16, 16>>(&W, P.w_off + row0 * P.K + k, false, P.K);
    let mB = subgroupMatrixLoad<subgroup_matrix_right<f16, 16, 16>>(&X, P.x_off + col0 * P.K + k, true, P.K);
    acc = subgroupMatrixMultiplyAccumulate(mA, mB, acc);
  }
  subgroupMatrixStore(&Y, P.y_off + col0 * P.M + row0, acc, true, P.M);
}
`;

const WGSL_DEC_SUBGROUP = /* wgsl */ `
enable f16;
enable subgroups;

struct Params { M: u32, J: u32, K: u32, w_off: u32, n_off: u32, x_off: u32, y_off: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> W_u32: array<u32>;
@group(0) @binding(1) var<storage, read> N_f16: array<f16>;
@group(0) @binding(2) var<storage, read> X_f16: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> Y_f16: array<f16>;
@group(0) @binding(4) var<uniform> P: Params;
@group(0) @binding(5) var<storage, read_write> ArgOut: array<u32>;

fn unpack_cb2(idx: u32) -> f16 {
  let lo = select(-1.5067h, -0.4514h, (idx & 1u) != 0u);
  let hi = select( 0.4529h,  1.5099h, (idx & 1u) != 0u);
  return select(lo, hi, (idx & 2u) != 0u);
}
fn unpack_cb2_4(b: u32) -> vec4<f16> {
  return vec4<f16>(unpack_cb2(b & 3u), unpack_cb2((b >> 2u) & 3u), unpack_cb2((b >> 4u) & 3u), unpack_cb2((b >> 6u) & 3u));
}
fn unpack_cb4(idx: u32) -> f16 {
  let b0 = (idx & 1u) != 0u; let b1 = (idx & 2u) != 0u;
  let b2 = (idx & 4u) != 0u; let b3 = (idx & 8u) != 0u;
  let q0 = select(select(-2.46h, -1.87h, b0), select(-1.48h, -1.16h, b0), b1);
  let q1 = select(select(-0.89h, -0.65h, b0), select(-0.42h, -0.21h, b0), b1);
  let q2 = select(select( 0.00h,  0.21h, b0), select( 0.42h,  0.65h, b0), b1);
  let q3 = select(select( 0.89h,  1.16h, b0), select( 1.48h,  1.87h, b0), b1);
  return select(select(q0, q1, b2), select(q2, q3, b2), b3);
}
fn unpack_cb4_4(b: u32) -> vec4<f16> {
  return vec4<f16>(unpack_cb4(b & 15u), unpack_cb4((b >> 4u) & 15u), unpack_cb4((b >> 8u) & 15u), unpack_cb4((b >> 12u) & 15u));
}

var<workgroup> xcache: array<vec4<f16>, 1024>;

@compute @workgroup_size(128, 1, 1)
fn gemv_cq2_sg(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_size) sgSize: u32
) {
  let k4 = P.K >> 2u; let k16 = P.K >> 4u; let ng = P.K >> 7u;
  let xBase = P.x_off >> 2u;
  let totX = P.J * k4;
  for (var i = tid; i < totX; i += 128u) { xcache[i] = X_f16[xBase + i]; }
  workgroupBarrier();

  let sgId = tid / sgSize;
  let rowsPerWg = 128u / sgSize;
  let row = wid.x * rowsPerWg + sgId;
  let valid = row < P.M;
  let safeRow = select(0u, row, valid);

  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
  var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0;
  for (var wIdx = lane; wIdx < k16; wIdx += sgSize) {
    let word = W_u32[P.w_off + safeRow * k16 + wIdx];
    let nm = f32(N_f16[P.n_off + safeRow * ng + (wIdx >> 3u)]);
    let k0 = wIdx * 4u;
    let w0 = unpack_cb2_4(word); let w1 = unpack_cb2_4(word >> 8u);
    let w2 = unpack_cb2_4(word >> 16u); let w3 = unpack_cb2_4(word >> 24u);
    let s0 = fma(w0, xcache[k0], fma(w1, xcache[k0+1u], fma(w2, xcache[k0+2u], w3 * xcache[k0+3u])));
    a0 += f32(s0.x + s0.y + s0.z + s0.w) * nm;
    if (P.J >= 4u) {
      let s1 = fma(w0, xcache[k4+k0], fma(w1, xcache[k4+k0+1u], fma(w2, xcache[k4+k0+2u], w3 * xcache[k4+k0+3u])));
      let s2 = fma(w0, xcache[2u*k4+k0], fma(w1, xcache[2u*k4+k0+1u], fma(w2, xcache[2u*k4+k0+2u], w3 * xcache[2u*k4+k0+3u])));
      let s3 = fma(w0, xcache[3u*k4+k0], fma(w1, xcache[3u*k4+k0+1u], fma(w2, xcache[3u*k4+k0+2u], w3 * xcache[3u*k4+k0+3u])));
      a1 += f32(s1.x + s1.y + s1.z + s1.w) * nm;
      a2 += f32(s2.x + s2.y + s2.z + s2.w) * nm;
      a3 += f32(s3.x + s3.y + s3.z + s3.w) * nm;
    }
    if (P.J >= 7u) {
      let s4 = fma(w0, xcache[4u*k4+k0], fma(w1, xcache[4u*k4+k0+1u], fma(w2, xcache[4u*k4+k0+2u], w3 * xcache[4u*k4+k0+3u])));
      let s5 = fma(w0, xcache[5u*k4+k0], fma(w1, xcache[5u*k4+k0+1u], fma(w2, xcache[5u*k4+k0+2u], w3 * xcache[5u*k4+k0+3u])));
      let s6 = fma(w0, xcache[6u*k4+k0], fma(w1, xcache[6u*k4+k0+1u], fma(w2, xcache[6u*k4+k0+2u], w3 * xcache[6u*k4+k0+3u])));
      a4 += f32(s4.x + s4.y + s4.z + s4.w) * nm;
      a5 += f32(s5.x + s5.y + s5.z + s5.w) * nm;
      a6 += f32(s6.x + s6.y + s6.z + s6.w) * nm;
    }
  }
  a0 = subgroupAdd(a0);
  if (lane == 0u && valid) { Y_f16[P.y_off + row] = f16(a0); }
  if (P.J >= 4u) {
    a1 = subgroupAdd(a1); a2 = subgroupAdd(a2); a3 = subgroupAdd(a3);
    if (lane == 0u && valid) {
      Y_f16[P.y_off + P.M + row] = f16(a1);
      Y_f16[P.y_off + 2u * P.M + row] = f16(a2);
      Y_f16[P.y_off + 3u * P.M + row] = f16(a3);
    }
  }
  if (P.J >= 7u) {
    a4 = subgroupAdd(a4); a5 = subgroupAdd(a5); a6 = subgroupAdd(a6);
    if (lane == 0u && valid) {
      Y_f16[P.y_off + 4u * P.M + row] = f16(a4);
      Y_f16[P.y_off + 5u * P.M + row] = f16(a5);
      Y_f16[P.y_off + 6u * P.M + row] = f16(a6);
    }
  }
}

@compute @workgroup_size(128, 1, 1)
fn gemv_cq4_sg(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_size) sgSize: u32
) {
  let k4 = P.K >> 2u; let k8 = P.K >> 3u; let ng = P.K >> 7u;
  let xBase = P.x_off >> 2u;
  let totX = P.J * k4;
  for (var i = tid; i < totX; i += 128u) { xcache[i] = X_f16[xBase + i]; }
  workgroupBarrier();

  let sgId = tid / sgSize;
  let rowsPerWg = 128u / sgSize;
  let row = wid.x * rowsPerWg + sgId;
  let valid = row < P.M;
  let safeRow = select(0u, row, valid);

  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
  var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0;
  for (var wIdx = lane; wIdx < k8; wIdx += sgSize) {
    let word = W_u32[P.w_off + safeRow * k8 + wIdx];
    let nm = f32(N_f16[P.n_off + safeRow * ng + (wIdx >> 4u)]);
    let k0 = wIdx * 2u;
    let w0 = unpack_cb4_4(word); let w1 = unpack_cb4_4(word >> 16u);
    let s0 = fma(w0, xcache[k0], w1 * xcache[k0+1u]);
    a0 += f32(s0.x + s0.y + s0.z + s0.w) * nm;
    if (P.J >= 4u) {
      let s1 = fma(w0, xcache[k4+k0], w1 * xcache[k4+k0+1u]);
      let s2 = fma(w0, xcache[2u*k4+k0], w1 * xcache[2u*k4+k0+1u]);
      let s3 = fma(w0, xcache[3u*k4+k0], w1 * xcache[3u*k4+k0+1u]);
      a1 += f32(s1.x + s1.y + s1.z + s1.w) * nm;
      a2 += f32(s2.x + s2.y + s2.z + s2.w) * nm;
      a3 += f32(s3.x + s3.y + s3.z + s3.w) * nm;
    }
    if (P.J >= 7u) {
      let s4 = fma(w0, xcache[4u*k4+k0], w1 * xcache[4u*k4+k0+1u]);
      let s5 = fma(w0, xcache[5u*k4+k0], w1 * xcache[5u*k4+k0+1u]);
      let s6 = fma(w0, xcache[6u*k4+k0], w1 * xcache[6u*k4+k0+1u]);
      a4 += f32(s4.x + s4.y + s4.z + s4.w) * nm;
      a5 += f32(s5.x + s5.y + s5.z + s5.w) * nm;
      a6 += f32(s6.x + s6.y + s6.z + s6.w) * nm;
    }
  }
  a0 = subgroupAdd(a0);
  if (lane == 0u && valid) { Y_f16[P.y_off + row] = f16(a0); }
  if (P.J >= 4u) {
    a1 = subgroupAdd(a1); a2 = subgroupAdd(a2); a3 = subgroupAdd(a3);
    if (lane == 0u && valid) {
      Y_f16[P.y_off + P.M + row] = f16(a1);
      Y_f16[P.y_off + 2u * P.M + row] = f16(a2);
      Y_f16[P.y_off + 3u * P.M + row] = f16(a3);
    }
  }
  if (P.J >= 7u) {
    a4 = subgroupAdd(a4); a5 = subgroupAdd(a5); a6 = subgroupAdd(a6);
    if (lane == 0u && valid) {
      Y_f16[P.y_off + 4u * P.M + row] = f16(a4);
      Y_f16[P.y_off + 5u * P.M + row] = f16(a5);
      Y_f16[P.y_off + 6u * P.M + row] = f16(a6);
    }
  }
}

@compute @workgroup_size(256, 1, 1)
fn argmax_sg(@builtin(local_invocation_index) tid: u32) {
  var bv: f32 = -1e30; var bi: u32 = 0u;
  for (var i = tid; i < P.M; i += 256u) {
    let v = f32(Y_f16[P.y_off + i]);
    if (v > bv) { bv = v; bi = i; }
  }
  let sgMax = subgroupMax(bv);
  let winner = subgroupMin(select(0xffffffffu, bi, bv == sgMax));
  if (tid == 0u) { ArgOut[P.pad] = winner; }
}
`;

const WGSL_DEC_F16_SG = /* wgsl */ `
enable f16;
enable subgroups;
struct Params { M: u32, J: u32, K: u32, w_off: u32, n_off: u32, x_off: u32, y_off: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> X: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> Y: array<f16>;
@group(0) @binding(3) var<uniform> P: Params;

var<workgroup> xcache: array<vec4<f16>, 1024>;

@compute @workgroup_size(128, 1, 1)
fn gemv_f16_sg(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
  @builtin(subgroup_invocation_id) lane: u32,
  @builtin(subgroup_size) sgSize: u32
) {
  let k4 = P.K >> 2u; let wBase = P.w_off >> 2u; let xBase = P.x_off >> 2u;
  let totX = P.J * k4;
  for (var i = tid; i < totX; i += 128u) { xcache[i] = X[xBase + i]; }
  workgroupBarrier();

  let sgId = tid / sgSize;
  let rowsPerWg = 128u / sgSize;
  let row = wid.x * rowsPerWg + sgId;
  let valid = row < P.M;
  let safeRow = select(0u, row, valid);

  let rb = wBase + safeRow * k4;
  var a0 = vec4<f16>(0.0h); var a1 = vec4<f16>(0.0h); var a2 = vec4<f16>(0.0h); var a3 = vec4<f16>(0.0h);
  var a4 = vec4<f16>(0.0h); var a5 = vec4<f16>(0.0h); var a6 = vec4<f16>(0.0h);
  for (var k = lane; k < k4; k += sgSize) {
    let w = W[rb + k];
    a0 = fma(w, xcache[k], a0);
    if (P.J >= 4u) { a1 = fma(w, xcache[k4+k], a1); a2 = fma(w, xcache[2u*k4+k], a2); a3 = fma(w, xcache[3u*k4+k], a3); }
    if (P.J >= 7u) { a4 = fma(w, xcache[4u*k4+k], a4); a5 = fma(w, xcache[5u*k4+k], a5); a6 = fma(w, xcache[6u*k4+k], a6); }
  }
  let r0 = subgroupAdd(f32(a0.x + a0.y + a0.z + a0.w));
  if (lane == 0u && valid) { Y[P.y_off + row] = f16(r0); }
  if (P.J >= 4u) {
    let r1 = subgroupAdd(f32(a1.x + a1.y + a1.z + a1.w));
    let r2 = subgroupAdd(f32(a2.x + a2.y + a2.z + a2.w));
    let r3 = subgroupAdd(f32(a3.x + a3.y + a3.z + a3.w));
    if (lane == 0u && valid) { Y[P.y_off + P.M + row] = f16(r1); Y[P.y_off + 2u*P.M + row] = f16(r2); Y[P.y_off + 3u*P.M + row] = f16(r3); }
  }
  if (P.J >= 7u) {
    let r4 = subgroupAdd(f32(a4.x + a4.y + a4.z + a4.w));
    let r5 = subgroupAdd(f32(a5.x + a5.y + a5.z + a5.w));
    let r6 = subgroupAdd(f32(a6.x + a6.y + a6.z + a6.w));
    if (lane == 0u && valid) { Y[P.y_off + 4u*P.M + row] = f16(r4); Y[P.y_off + 5u*P.M + row] = f16(r5); Y[P.y_off + 6u*P.M + row] = f16(r6); }
  }
}
`;

async function runSingleBench(kind, spec) {
  const gpu = create(['enable-dawn-features=allow_unsafe_apis']);
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  const feats = [...adapter.features];
  const reqFeat = ['shader-f16', 'subgroups', 'timestamp-query', 'chromium-experimental-subgroup-matrix'].filter((f) => feats.includes(f));
  const dev = await adapter.requestDevice({ requiredFeatures: reqFeat });
  const sgSize = adapter.info.subgroupMinSize || 32;

  const mkPipe = (code, ep) => dev.createComputePipeline({
    layout: 'auto',
    compute: { module: dev.createShaderModule({ code }), entryPoint: ep },
  });

  const W_F16_B = 40 * 1024 * 1024, W_I8_B = 20 * 1024 * 1024, W_CQ2_B = 10 * 1024 * 1024;
  const N_F16_B = 1 * 1024 * 1024, ACT_B = 8 * 1024 * 1024;
  const bufWF16 = dev.createBuffer({ size: W_F16_B, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const bufWI8  = dev.createBuffer({ size: W_I8_B,  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const bufWCQ2 = dev.createBuffer({ size: W_CQ2_B, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const bufNF16 = dev.createBuffer({ size: N_F16_B, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const bufXF16 = dev.createBuffer({ size: ACT_B,   usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const bufXI8  = dev.createBuffer({ size: ACT_B,   usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const bufY    = dev.createBuffer({ size: ACT_B,   usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const bufArg  = dev.createBuffer({ size: 256,     usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const bufRbSm = dev.createBuffer({ size: 256,     usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const bufRbKv = dev.createBuffer({ size: 8 * 320 * 896 * 2, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const qSet    = dev.createQuerySet({ type: 'timestamp', count: 2 });
  const qRes    = dev.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const qRead   = dev.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

  const u32Init = new Uint32Array(256 * 1024).fill(0x55AA33CC);
  const f16Init = new Uint16Array(256 * 1024).fill(0x2c00);
  const fillBuf = (buf, total, chunk) => {
    for (let off = 0; off < total; off += chunk.byteLength) {
      dev.queue.writeBuffer(buf, off, chunk, 0, Math.min(chunk.length, Math.floor((total - off) / chunk.BYTES_PER_ELEMENT)));
    }
  };
  fillBuf(bufWF16, W_F16_B, f16Init);
  fillBuf(bufWI8,  W_I8_B,  u32Init);
  fillBuf(bufWCQ2, W_CQ2_B, u32Init);
  fillBuf(bufNF16, N_F16_B, f16Init);
  fillBuf(bufXF16, ACT_B,   f16Init);
  fillBuf(bufXI8,  ACT_B,   u32Init);

  const keep = [];
  const makeU = (...vals) => {
    const b = dev.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(b, 0, new Uint32Array(vals));
    keep.push(b);
    return b;
  };

  let ops = [], totMacs = 0, rbTarget = bufRbSm, rbBytes = 4, chained = 1;

  if (kind === 'encoder') {
    const { T, mode, doReadback } = spec;
    const pipe = mode === 'wmma' ? mkPipe(WGSL_GEMM_WMMA, 'gemm_wmma_16x16')
      : (mode === 'dp4a' ? mkPipe(WGSL_GEMM_DP4A, 'gemm_dp4a_32x32') : mkPipe(WGSL_GEMM_F16, 'gemm_f16_32x32'));
    const encShapes = [];
    for (let l = 0; l < 8; l++) encShapes.push([1120, 512], [512, 512], [1024, 512], [512, 512]);
    for (let l = 0; l < 8; l++) encShapes.push([896, 512]);
    const T_eff = mode === 'wmma' ? ((T + 15) & ~15) : T;
    const tile = mode === 'wmma' ? 16 : 32;
    let wOff = 0, nOff = 0;
    for (const [M, K] of encShapes) {
      const u = makeU(M, T_eff, K, wOff, nOff, 0, 0, 0);
      const entries = mode === 'dp4a'
        ? [
            { binding: 0, resource: { buffer: bufWI8 } }, { binding: 1, resource: { buffer: bufXI8 } },
            { binding: 2, resource: { buffer: bufNF16 } }, { binding: 3, resource: { buffer: bufNF16 } },
            { binding: 4, resource: { buffer: bufY } }, { binding: 5, resource: { buffer: u } },
          ]
        : [
            { binding: 0, resource: { buffer: bufWF16 } }, { binding: 1, resource: { buffer: bufXF16 } },
            { binding: 2, resource: { buffer: bufY } }, { binding: 3, resource: { buffer: u } },
          ];
      ops.push({ pipe, bg: dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries }), gx: Math.ceil(M / tile), gy: Math.ceil(T_eff / tile) });
      wOff += M * K; nOff += M;
      totMacs += M * K * T;
    }
    if (doReadback) { rbTarget = bufRbKv; rbBytes = Math.min(8 * T * 896 * 2, ACT_B); }
  } else {
    const { numLayers, J, mode } = spec;
    chained = spec.chained || 1;
    const rowsPerWg = Math.floor(128 / sgSize);
    const pipe = mode === 'cq2' ? mkPipe(WGSL_DEC_SUBGROUP, 'gemv_cq2_sg') : mkPipe(WGSL_DEC_F16_SG, 'gemv_f16_sg');
    const lmPipe = mode === 'cq2' ? mkPipe(WGSL_DEC_SUBGROUP, 'gemv_cq4_sg') : pipe;
    const argPipe = mkPipe(WGSL_DEC_SUBGROUP, 'argmax_sg');
    const shapes = [];
    for (let l = 0; l < numLayers; l++) shapes.push([1120, 512], [512, 512], [896, 512], [512, 512]);
    shapes.push([1024, 512]);
    if (numLayers > 2) shapes.push([1024, 512]);
    let wOff = 0, nOff = 0;
    for (const [M, K] of shapes) {
      const u = makeU(M, J, K, wOff, nOff, 0, 0, 0);
      const entries = mode === 'cq2'
        ? [
            { binding: 0, resource: { buffer: bufWCQ2 } }, { binding: 1, resource: { buffer: bufNF16 } },
            { binding: 2, resource: { buffer: bufXF16 } }, { binding: 3, resource: { buffer: bufY } }, { binding: 4, resource: { buffer: u } },
          ]
        : [
            { binding: 0, resource: { buffer: bufWF16 } }, { binding: 1, resource: { buffer: bufXF16 } },
            { binding: 2, resource: { buffer: bufY } }, { binding: 3, resource: { buffer: u } },
          ];
      ops.push({ pipe, bg: dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries }), gx: Math.ceil(M / rowsPerWg), gy: 1 });
      wOff += mode === 'cq2' ? ((M * K) >> 4) : (M * K);
      nOff += M * (K >> 7);
      totMacs += M * K * J;
    }
    const uLm = makeU(8192, J, 512, wOff, nOff, 0, 0, 0);
    const lmEntries = mode === 'cq2'
      ? [
          { binding: 0, resource: { buffer: bufWCQ2 } }, { binding: 1, resource: { buffer: bufNF16 } },
          { binding: 2, resource: { buffer: bufXF16 } }, { binding: 3, resource: { buffer: bufY } }, { binding: 4, resource: { buffer: uLm } },
        ]
      : [
          { binding: 0, resource: { buffer: bufWF16 } }, { binding: 1, resource: { buffer: bufXF16 } },
          { binding: 2, resource: { buffer: bufY } }, { binding: 3, resource: { buffer: uLm } },
        ];
    ops.push({ pipe: lmPipe, bg: dev.createBindGroup({ layout: lmPipe.getBindGroupLayout(0), entries: lmEntries }), gx: Math.ceil(8192 / rowsPerWg), gy: 1 });
    totMacs += 8192 * 512 * J;
    const uArg = makeU(8192, 1, 512, 0, 0, 0, 0, 0);
    ops.push({
      pipe: argPipe,
      bg: dev.createBindGroup({
        layout: argPipe.getBindGroupLayout(0),
        entries: [
          { binding: 3, resource: { buffer: bufY } }, { binding: 4, resource: { buffer: uArg } }, { binding: 5, resource: { buffer: bufArg } },
        ],
      }),
      gx: 1, gy: 1,
    });
    rbTarget = bufRbSm; rbBytes = 4 * chained;
  }

  const runOnce = async (withTs) => {
    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass(withTs ? { timestampWrites: { querySet: qSet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {});
    for (let st = 0; st < chained; st++) {
      for (const op of ops) { pass.setPipeline(op.pipe); pass.setBindGroup(0, op.bg); pass.dispatchWorkgroups(op.gx, op.gy, 1); }
    }
    pass.end();
    if (withTs) {
      enc.resolveQuerySet(qSet, 0, 2, qRes, 0);
      enc.copyBufferToBuffer(qRes, 0, qRead, 0, 16);
    } else {
      enc.copyBufferToBuffer(kind === 'encoder' ? bufY : bufArg, 0, rbTarget, 0, rbBytes);
    }
    dev.queue.submit([enc.finish()]);
    const rb = withTs ? qRead : rbTarget;
    await rb.mapAsync(GPUMapMode.READ);
    let gpuMs = 0;
    if (withTs) {
      const tv = new BigUint64Array(rb.getMappedRange());
      gpuMs = Number(tv[1] - tv[0]) / 1e6;
    }
    rb.unmap();
    return gpuMs;
  };

  for (let i = 0; i < 3; i++) await runOnce(false);
  const wMs = [], gMs = [];
  for (let i = 0; i < 11; i++) {
    const t0 = performance.now();
    await runOnce(false);
    wMs.push((performance.now() - t0) / chained);
  }
  for (let i = 0; i < 5; i++) gMs.push((await runOnce(true)) / chained);
  wMs.sort((a, b) => a - b); gMs.sort((a, b) => a - b);
  const mw = wMs[5], mg = gMs[2];
  return {
    kind, ...spec,
    wall_ms: +mw.toFixed(3), gpu_ms: +mg.toFixed(3),
    wall_gmacs: +(totMacs / (mw * 1e6)).toFixed(0), gpu_gmacs: +(totMacs / (mg * 1e6)).toFixed(0),
    wall_tps: +(1000 / mw).toFixed(0), gpu_tps: +(1000 / mg).toFixed(0),
  };
}

// Worker subprocess mode (--case=JSON) avoids node-webgpu v0.6.2 / Node 26 futex teardown race between cases!
const caseArg = process.argv.find((a) => a.startsWith('--case='));
if (caseArg) {
  const { kind, spec } = JSON.parse(caseArg.slice(7));
  const r = await runSingleBench(kind, spec);
  process.stdout.write('RESULT:' + JSON.stringify(r) + '\n');
  process.exit(0);
}

// Parent orchestrator: runs every case cleanly in isolated Dawn context!
import { execFileSync } from 'node:child_process';

const CASES = [
  // Encoder (4.3s T=54, 8.5s T=108, 25.6s T=320) across FP16, DP4a INT8, and Hardware RDNA 3.5 WMMA!
  { kind: 'encoder', spec: { label: '8L Enc T= 54 (4.3s) F16  GPU_only', T: 54,  mode: 'f16',  doReadback: false } },
  { kind: 'encoder', spec: { label: '8L Enc T= 54 (4.3s) F16  +KV_rb  ', T: 54,  mode: 'f16',  doReadback: true  } },
  { kind: 'encoder', spec: { label: '8L Enc T= 54 (4.3s) DP4a GPU_only', T: 54,  mode: 'dp4a', doReadback: false } },
  { kind: 'encoder', spec: { label: '8L Enc T= 54 (4.3s) WMMA GPU_only', T: 54,  mode: 'wmma', doReadback: false } },
  { kind: 'encoder', spec: { label: '8L Enc T= 54 (4.3s) WMMA +KV_rb  ', T: 54,  mode: 'wmma', doReadback: true  } },
  { kind: 'encoder', spec: { label: '8L Enc T=108 (8.5s) F16  GPU_only', T: 108, mode: 'f16',  doReadback: false } },
  { kind: 'encoder', spec: { label: '8L Enc T=108 (8.5s) DP4a GPU_only', T: 108, mode: 'dp4a', doReadback: false } },
  { kind: 'encoder', spec: { label: '8L Enc T=108 (8.5s) WMMA GPU_only', T: 108, mode: 'wmma', doReadback: false } },
  { kind: 'encoder', spec: { label: '8L Enc T=108 (8.5s) WMMA +KV_rb  ', T: 108, mode: 'wmma', doReadback: true  } },
  { kind: 'encoder', spec: { label: '8L Enc T=320 (25.6s) F16 GPU_only', T: 320, mode: 'f16',  doReadback: false } },
  { kind: 'encoder', spec: { label: '8L Enc T=320 (25.6s) DP4a GPUonly', T: 320, mode: 'dp4a', doReadback: false } },
  { kind: 'encoder', spec: { label: '8L Enc T=320 (25.6s) WMMA GPUonly', T: 320, mode: 'wmma', doReadback: false } },
  { kind: 'encoder', spec: { label: '8L Enc T=320 (25.6s) WMMA +KV_rb ', T: 320, mode: 'wmma', doReadback: true  } },
  // Decoder (8L + Engrams + 8192 LM Head + On-GPU Argmax) across CQ2+CQ4 vs FP16, J=1/4/7, per-tok vs chained!
  { kind: 'decoder', spec: { label: '8L Dec J=1 (Greedy) CQ2+CQ4 sync ', numLayers: 8, J: 1, mode: 'cq2', chained: 1  } },
  { kind: 'decoder', spec: { label: '8L Dec J=1 (Greedy) FP16    sync ', numLayers: 8, J: 1, mode: 'f16', chained: 1  } },
  { kind: 'decoder', spec: { label: '8L Dec J=1 (Greedy) CQ2+CQ4 10ch ', numLayers: 8, J: 1, mode: 'cq2', chained: 10 } },
  { kind: 'decoder', spec: { label: '8L Dec J=1 (Greedy) FP16    10ch ', numLayers: 8, J: 1, mode: 'f16', chained: 10 } },
  { kind: 'decoder', spec: { label: '2L Draft J=1        CQ2+CQ4 sync ', numLayers: 2, J: 1, mode: 'cq2', chained: 1  } },
  { kind: 'decoder', spec: { label: '2L Draft J=1        CQ2+CQ4 6ch  ', numLayers: 2, J: 1, mode: 'cq2', chained: 6  } },
  { kind: 'decoder', spec: { label: '8L Dec J=4 (4-Beam) CQ2+CQ4 sync ', numLayers: 8, J: 4, mode: 'cq2', chained: 1  } },
  { kind: 'decoder', spec: { label: '8L Dec J=4 (4-Beam) FP16    sync ', numLayers: 8, J: 4, mode: 'f16', chained: 1  } },
  { kind: 'decoder', spec: { label: '8L Dec J=7 (SpecV)  CQ2+CQ4 sync ', numLayers: 8, J: 7, mode: 'cq2', chained: 1  } },
  { kind: 'decoder', spec: { label: '8L Dec J=7 (SpecV)  FP16    sync ', numLayers: 8, J: 7, mode: 'f16', chained: 1  } },
];

console.log('=== CHROMIUM DAWN WEBGPU BENCHMARK (AMD Radeon 890M RDNA 3.5 Vulkan RADV) ===\n');
const results = [];
for (const c of CASES) {
  try {
    const out = execFileSync(process.execPath, [new URL(import.meta.url).pathname, `--case=${JSON.stringify(c)}`], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
    const line = out.split('\n').find((l) => l.startsWith('RESULT:'));
    const r = JSON.parse(line.slice(7));
    results.push(r);
    if (r.kind === 'encoder') {
      console.log(`  ${r.label} | wall=${r.wall_ms.toFixed(2).padStart(6)}ms (${String(r.wall_gmacs).padStart(5)} GMAC/s) | gpu=${r.gpu_ms.toFixed(2).padStart(6)}ms (${String(r.gpu_gmacs).padStart(5)} GMAC/s)`);
    } else {
      console.log(`  ${r.label} | wall=${r.wall_ms.toFixed(3)}ms (${String(r.wall_tps).padStart(5)} st/s) | gpu=${r.gpu_ms.toFixed(3)}ms (${String(r.gpu_tps).padStart(5)} st/s) | gpu=${String(r.gpu_gmacs).padStart(4)} GMAC/s`);
    }
  } catch (e) {
    console.error(`  FAILED ${c.spec.label}:`, (e.stderr || e.message).split('\n').slice(0, 3).join(' '));
  }
}

fs.writeFileSync('bench/webgpu_results.json', JSON.stringify({
  adapter: 'AMD Radeon 890M Graphics (RADV GFX1150, Chromium Dawn Vulkan, Mesa 26.2.4)',
  features: ['shader-f16', 'subgroups', 'timestamp-query', 'chromium-experimental-subgroup-matrix'],
  results,
}, null, 2));
console.log('\nSaved bench/webgpu_results.json');
