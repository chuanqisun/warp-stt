import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const WAT2WASM = path.join(ROOT, '.tools/wabt-1.0.42/bin/wat2wasm');
const WASM_VALIDATE = path.join(ROOT, '.tools/wabt-1.0.42/bin/wasm-validate');

// 1. Assemble and compile microbench.wat via WABT!
fs.mkdirSync(path.join(ROOT, 'build'), { recursive: true });
execFileSync('node', [
  path.join(ROOT, 'scripts/wat-assemble.mjs'),
  path.join(ROOT, 'wat/kernels/microbench.wat'),
  '-o', path.join(ROOT, 'build/microbench.assembled.wat'),
]);
execFileSync(WAT2WASM, [
  '--enable-all',
  path.join(ROOT, 'build/microbench.assembled.wat'),
  '-o', path.join(ROOT, 'build/microbench.wasm'),
]);
execFileSync(WASM_VALIDATE, ['--enable-all', path.join(ROOT, 'build/microbench.wasm')]);
const wasmBytes = fs.readFileSync(path.join(ROOT, 'build/microbench.wasm'));
console.log(`Compiled microbench.wasm via WABT: ${wasmBytes.length} bytes (${(wasmBytes.length / 1024).toFixed(2)} KB)`);

const mem = new WebAssembly.Memory({ initial: 2048, maximum: 32768, shared: true }); // 128 MB shared
const mod = new WebAssembly.Module(wasmBytes);
const inst = new WebAssembly.Instance(mod, { env: { memory: mem } });
const E = inst.exports;
const buf = mem.buffer;

// Exact 128-pt normalized Walsh-Hadamard transform in JS for ground truth
function wht128Ref(x) {
  const out = Float32Array.from(x);
  for (let h = 1; h < 128; h <<= 1) {
    for (let i = 0; i < 128; i += h << 1) {
      for (let j = i; j < i + h; j++) {
        const u = out[j], v = out[j + h];
        out[j] = u + v;
        out[j + h] = u - v;
      }
    }
  }
  const s = 1 / Math.sqrt(128);
  for (let i = 0; i < 128; i++) out[i] *= s;
  return out;
}

// Parse REAL CQ2 and CQ4 tensors from whistle.cact so accuracy is tested on ACTUAL Whistle weights!
const cact = fs.readFileSync(path.join(ROOT, 'baseline/whistle.cact'));
const dv = new DataView(cact.buffer, cact.byteOffset, cact.byteLength);
const numTensors = dv.getUint32(4, true);
const cbLen = dv.getUint32(8, true);
const cb = new Float32Array(cbLen);
for (let i = 0; i < cbLen; i++) cb[i] = dv.getFloat32(196 + i * 4, true);
const cb2 = cb.subarray(0, 4);
const cb4 = cb.subarray(12, 28);
// Read tensor directory
let off = 196 + cbLen * 4;
const recs = [];
for (let i = 0; i < numTensors; i++) {
  const dtype = dv.getUint8(off);
  const ndim = dv.getUint8(off + 1);
  const shape = [];
  for (let d = 0; d < ndim; d++) shape.push(dv.getUint32(off + 4 + d * 4, true));
  const toff = Number(dv.getBigUint64(off + 20, true));
  const nbytes = Number(dv.getBigUint64(off + 28, true));
  const group = dv.getUint32(off + 36, true);
  const bits = dv.getUint32(off + 40, true);
  recs.push({ idx: i, dtype, shape, toff, nbytes, group, bits });
  off += 44; // <BBHIIIIQQII = 1+1+2+16+8+8+4+4 = 44 bytes!
}

function f16ToF32(h) {
  const s = (h >> 15) & 1, e = (h >> 10) & 31, f = h & 1023;
  if (e === 0) return (s ? -1 : 1) * (f / 1024) * 2 ** -14;
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * (1 + f / 1024) * 2 ** (e - 15);
}

// Extract raw CQ indices + norms + exact FP32 reconstructed matrix for a given tensor record
function loadCqTensor(rec, maxN = null) {
  const [Nfull, K] = rec.shape;
  const N = maxN ? Math.min(Nfull, maxN) : Nfull;
  const bits = rec.bits, g = rec.group;
  const ng = K / g;
  const rowBytes = (K * bits) / 8;
  const packedOff = rec.toff;
  const normsOff = rec.toff + Nfull * rowBytes;
  const idx = new Uint8Array(N * K);
  const norms = new Float32Array(N * ng);
  const mask = (1 << bits) - 1;
  for (let r = 0; r < N; r++) {
    const rb = packedOff + r * rowBytes;
    if (bits === 2) {
      for (let b = 0; b < rowBytes; b++) {
        const byte = cact[rb + b];
        idx[r * K + b * 4 + 0] = byte & 3;
        idx[r * K + b * 4 + 1] = (byte >> 2) & 3;
        idx[r * K + b * 4 + 2] = (byte >> 4) & 3;
        idx[r * K + b * 4 + 3] = (byte >> 6) & 3;
      }
    } else if (bits === 4) {
      for (let b = 0; b < rowBytes; b++) {
        const byte = cact[rb + b];
        idx[r * K + b * 2 + 0] = byte & 15;
        idx[r * K + b * 2 + 1] = (byte >> 4) & 15;
      }
    }
    for (let gi = 0; gi < ng; gi++) {
      norms[r * ng + gi] = f16ToF32(dv.getUint16(normsOff + (r * ng + gi) * 2, true));
    }
  }
  // Exact FP32 weight matrix in original basis: (cb[idx] * norm) @ H
  const cbt = bits === 2 ? cb2 : cb4;
  const Wf32 = new Float32Array(N * K);
  const tmp = new Float32Array(128);
  for (let r = 0; r < N; r++) {
    for (let gi = 0; gi < ng; gi++) {
      const nm = norms[r * ng + gi];
      const base = r * K + gi * 128;
      for (let k = 0; k < 128; k++) tmp[k] = cbt[idx[base + k]] * nm;
      const rot = wht128Ref(tmp);
      Wf32.set(rot, base);
    }
  }
  return { N, K, ng, bits, idx, norms, Wf32 };
}

// Packing helpers into WASM linear memory
function align64(x) { return (x + 63) & ~63; }

function packU7Panel4(Wf32, N, K, ptrW, ptrSw) {
  const outW = new Uint8Array(buf, ptrW, N * K);
  const outSw = new Float32Array(buf, ptrSw, N);
  const qRows = new Uint8Array(N * K);
  for (let r = 0; r < N; r++) {
    let mx = 1e-20;
    const base = r * K;
    for (let k = 0; k < K; k++) { const a = Math.abs(Wf32[base + k]); if (a > mx) mx = a; }
    const sc = mx / 63.0;
    outSw[r] = sc;
    const inv = 63.0 / mx;
    for (let k = 0; k < K; k++) {
      let q = Math.round(Wf32[base + k] * inv) + 64;
      if (q < 0) q = 0; if (q > 127) q = 127;
      qRows[base + k] = q;
    }
  }
  // Panel layout: [N/4, K/16, 4, 16]
  let p = 0;
  for (let o = 0; o < N; o += 4) {
    for (let k = 0; k < K; k += 16) {
      for (let r = 0; r < 4; r++) {
        for (let i = 0; i < 16; i++) outW[p++] = qRows[(o + r) * K + k + i];
      }
    }
  }
}

function packU7Panel8(Wf32, N, K, ptrW, ptrSw) {
  const outW = new Uint8Array(buf, ptrW, N * K);
  const outSw = new Float32Array(buf, ptrSw, N);
  const qRows = new Uint8Array(N * K);
  for (let r = 0; r < N; r++) {
    let mx = 1e-20;
    const base = r * K;
    for (let k = 0; k < K; k++) { const a = Math.abs(Wf32[base + k]); if (a > mx) mx = a; }
    outSw[r] = mx / 63.0;
    const inv = 63.0 / mx;
    for (let k = 0; k < K; k++) {
      let q = Math.round(Wf32[base + k] * inv) + 64;
      if (q < 0) q = 0; if (q > 127) q = 127;
      qRows[base + k] = q;
    }
  }
  let p = 0;
  for (let o = 0; o < N; o += 8) {
    for (let k = 0; k < K; k += 16) {
      for (let r = 0; r < 8; r++) {
        for (let i = 0; i < 16; i++) outW[p++] = qRows[(o + r) * K + k + i];
      }
    }
  }
}

// Pack CQ2 for K3: [N/4, K/128, 2_halves, 4_rows, 16_bytes]
// Each 16 bytes packs 64 2-bit indices: byte[i] = idx[i] | (idx[i+16]<<2) | (idx[i+32]<<4) | (idx[i+48]<<6)
function packCq2Swiz(idx, norms, N, K, ptrW, ptrNorms) {
  const ng = K / 128;
  const outW = new Uint8Array(buf, ptrW, (N * K) / 4);
  const outN = new Float32Array(buf, ptrNorms, N * ng);
  // cb2 = {-10,-3,+3,+10} * step -> step = (|cb2[0]| + |cb2[3]|) / 20
  const cb2Step = (Math.abs(cb2[0]) + Math.abs(cb2[3])) / 20.0;
  let pw = 0, pn = 0;
  for (let o = 0; o < N; o += 4) {
    for (let g = 0; g < ng; g++) {
      for (let h = 0; h < 2; h++) {
        for (let r = 0; r < 4; r++) {
          const base = (o + r) * K + g * 128 + h * 64;
          for (let i = 0; i < 16; i++) {
            outW[pw++] =
              (idx[base + i] & 3) |
              ((idx[base + i + 16] & 3) << 2) |
              ((idx[base + i + 32] & 3) << 4) |
              ((idx[base + i + 48] & 3) << 6);
          }
        }
      }
      for (let r = 0; r < 4; r++) outN[pn++] = norms[(o + r) * ng + g] * cb2Step;
    }
  }
}

// Pack CQ4 for K4: [N/4, K/128, 4_chunks, 4_rows, 16_bytes]
// Each 16 bytes packs 32 4-bit indices: byte[i] = idx[i] | (idx[i+16]<<4)
function packCq4Swiz(idx, norms, N, K, ptrW, ptrNorms) {
  const ng = K / 128;
  const outW = new Uint8Array(buf, ptrW, (N * K) / 2);
  const outN = new Float32Array(buf, ptrNorms, N * ng);
  const cb4Step = Math.max(Math.abs(cb4[0]), Math.abs(cb4[15])) / 63.0;
  let pw = 0, pn = 0;
  for (let o = 0; o < N; o += 4) {
    for (let g = 0; g < ng; g++) {
      for (let c = 0; c < 4; c++) {
        for (let r = 0; r < 4; r++) {
          const base = (o + r) * K + g * 128 + c * 32;
          for (let i = 0; i < 16; i++) {
            outW[pw++] = (idx[base + i] & 15) | ((idx[base + i + 16] & 15) << 4);
          }
        }
      }
      for (let r = 0; r < 4; r++) outN[pn++] = norms[(o + r) * ng + g] * cb4Step;
    }
  }
}

function compareVec(ref, got) {
  let dot = 0, nr = 0, ng = 0, maxErr = 0, sumSq = 0;
  for (let i = 0; i < ref.length; i++) {
    const a = ref[i], b = got[i];
    dot += a * b; nr += a * a; ng += b * b;
    const d = Math.abs(a - b);
    if (d > maxErr) maxErr = d;
    sumSq += d * d;
  }
  const cos = dot / (Math.sqrt(nr * ng) + 1e-12);
  const relL2 = Math.sqrt(sumSq / (nr + 1e-12));
  return { cos: +cos.toFixed(6), relL2: +(relL2 * 100).toFixed(3), maxErr: +maxErr.toFixed(5) };
}

function benchMs(fn, warmup = 10, iters = 50) {
  for (let i = 0; i < warmup; i++) fn();
  const times = [];
  for (let i = 0; i < iters; i++) {
    const t0 = performance.now();
    fn();
    times.push(performance.now() - t0);
  }
  times.sort((a, b) => a - b);
  return times[times.length >> 1]; // median ms
}

// Deterministic pseudo-random Gaussian-like activations
function randn(n, seed = 42) {
  const out = new Float32Array(n);
  let s = seed >>> 0;
  const next = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return (s + 0.5) / 4294967296; };
  for (let i = 0; i < n; i += 2) {
    const u1 = next(), u2 = next();
    const r = Math.sqrt(-2 * Math.log(u1));
    out[i] = r * Math.cos(2 * Math.PI * u2);
    if (i + 1 < n) out[i + 1] = r * Math.sin(2 * Math.PI * u2);
  }
  return out;
}

// Grab real tensors from whistle.cact:
// #333: CQ2 (1024, 512) encoder pw1
// #10:  CQ2 (512, 512) decoder gate_proj
// #0:   CQ4 (8199, 512) embedding / LM head (take 8192 and 4096 rows!)
const tEncPw1 = loadCqTensor(recs[333]); // (1024, 512) CQ2
const tDec512 = loadCqTensor(recs[10]);  // (512, 512) CQ2
const tEmb8k  = loadCqTensor(recs[0], 8192); // (8192, 512) CQ4
const tEmb4k  = loadCqTensor(recs[0], 4096); // (4096, 512) CQ4

function runSuite(name, tensor, J, iters) {
  const { N, K, ng, bits, idx, norms, Wf32 } = tensor;
  const X = randn(J * K, 1234 + J);

  // Allocate aligned regions inside shared WASM memory
  let p = 64;
  const pScratch = p; p = align64(p + 1024);
  const pX = p; p = align64(p + J * K * 4);
  const pXq = p; p = align64(p + J * K);
  const pSx = p; p = align64(p + J * ng * 4);
  const pSumx = p; p = align64(p + J * ng * 4);
  const pYref = p; p = align64(p + J * N * 4);
  const pY = p; p = align64(p + J * N * 4);
  const pWf32 = p; p = align64(p + N * K * 4);
  const pWu7_4 = p; p = align64(p + N * K);
  const pSw4 = p; p = align64(p + N * 4);
  const pWu7_8 = p; p = align64(p + N * K);
  const pSw8 = p; p = align64(p + N * 4);
  const pWcq = p; p = align64(p + (N * K * bits) / 8);
  const pNcq = p; p = align64(p + N * ng * 4);

  new Float32Array(buf, pX, J * K).set(X);
  new Float32Array(buf, pWf32, N * K).set(Wf32);
  packU7Panel4(Wf32, N, K, pWu7_4, pSw4);
  packU7Panel8(Wf32, N, K, pWu7_8, pSw8);
  if (bits === 2) packCq2Swiz(idx, norms, N, K, pWcq, pNcq);
  else packCq4Swiz(idx, norms, N, K, pWcq, pNcq);

  // Ground truth from K1 (exact FP32)
  E.k1_f32_4x2(pWf32, pX, pYref, N, J, K);
  const yRef = new Float32Array(buf, pYref, J * N).slice();
  const macs = J * N * K;

  const results = [];
  function measure(label, bytesRead, runFn, checkAcc = true) {
    new Float32Array(buf, pY, J * N).fill(0);
    runFn();
    const acc = checkAcc ? compareVec(yRef, new Float32Array(buf, pY, J * N)) : null;
    const ms = benchMs(runFn, 5, iters);
    const gmacs = (macs / (ms * 1e6));
    const gbps = (bytesRead / (ms * 1e6));
    results.push({ label, ms: +ms.toFixed(4), gmacs: +gmacs.toFixed(2), gbps: +gbps.toFixed(2), acc });
  }

  measure('K1: FP32 FMA 4x2 (4B/w)', N * K * 4, () => {
    E.k1_f32_4x2(pWf32, pX, pY, N, J, K);
  });

  measure('K2: U7 panel 4x2 + quant (1B/w)', N * K, () => {
    E.quant_rows(pX, pXq, pSx, pSumx, J, K);
    E.k2_u7_panel_4x2(pWu7_4, pXq, pSx, pSumx, pSw4, pY, N, J, K);
  });

  if (J === 1) {
    const sxView = new Float32Array(buf, pSx, 1);
    const sumxView = new Int32Array(buf, pSumx, 1);
    measure('K2v: U7 GEMV 8x1 + quant (1B/w)', N * K, () => {
      E.quant_rows(pX, pXq, pSx, pSumx, 1, K);
      E.k2_u7_gemv_8x1(pWu7_8, pXq, sxView[0], sumxView[0], pSw8, pY, N, K);
    });
  }

  if (bits === 2 && J === 1) {
    measure('K3: CQ2 swiz 4x1 + WHT (0.25B/w)', N * K / 4 + N * ng * 4, () => {
      E.wht128_quant_groups(pX, pScratch, pXq, pSx, pSumx, 1, K);
      E.k3_cq2_swiz_gemv_4x1(pWcq, pNcq, pXq, pSx, pSumx, pY, N, K);
    });
  }

  if (bits === 2 && J >= 2 && (J % 2 === 0)) {
    measure('K3m: CQ2 swiz 4x2 + WHT (0.25B/w)', N * K / 4 + N * ng * 4, () => {
      E.wht128_quant_groups(pX, pScratch, pXq, pSx, pSumx, J, K);
      E.k3_cq2_swiz_4x2(pWcq, pNcq, pXq, pSx, pSumx, pY, N, J, K);
    });
  }

  if (bits === 4 && J === 1) {
    measure('K4: CQ4 swiz 4x1 + WHT (0.50B/w)', N * K / 2 + N * ng * 4, () => {
      E.wht128_quant_groups(pX, pScratch, pXq, pSx, pSumx, 1, K);
      E.k4_cq4_swiz_gemv_4x1(pWcq, pNcq, pXq, pSx, pSumx, pY, N, K);
    });
  }

  // Also measure WHT+quant standalone cost
  const whtMs = benchMs(() => E.wht128_quant_groups(pX, pScratch, pXq, pSx, pSumx, J, K), 10, iters * 5);

  console.log(`\n=== ${name} [J=${J}, K=${K}, N=${N}, CQ${bits}] (${(macs/1e6).toFixed(2)}M MACs) | WHT+quant=${(whtMs*1000).toFixed(1)} us ===`);
  for (const r of results) {
    const accStr = r.acc ? `cos=${r.acc.cos} relL2=${r.acc.relL2}%` : '';
    console.log(`  ${r.label.padEnd(36)} ${String(r.ms).padStart(7)} ms | ${String(r.gmacs).padStart(6)} GMAC/s | ${String(r.gbps).padStart(5)} GB/s | ${accStr}`);
  }
}

runSuite('Encoder pw1 (8.5s audio)', tEncPw1, 108, 20);
runSuite('Encoder pw1 (4.3s audio)', tEncPw1, 54, 40);
runSuite('Decoder Small-Batch Verify (J=4)', tDec512, 4, 200);
runSuite('Decoder GEMV Greedy (J=1)', tDec512, 1, 500);
runSuite('LM Head Full 8192 (J=1)', tEmb8k, 1, 150);
runSuite('LM Head English-Pruned 4096 (J=1)', tEmb4k, 1, 200);

// === SCIENTIFIC COLD-CACHE TEST: Sweep across 32 distinct matrices (simulating 1 full 8L Decoder step!) ===
// 8 layers * 8 matrices (q,k,v,gate,out,xq,xgate,xout ≈ ~14M params) + LM head (4M or 2M params)
// Tests TRUE DRAM/L3 bandwidth behavior (K2v 1B/w = 18MB vs K3/K4 0.25-0.5B/w = 6MB)!
{
  const N = 512, K = 512, ng = 4, M_COUNT = 56; // 56 x (512x512) = 14.68M params (matches full 8L decoder!)
  const { idx, norms, Wf32 } = tDec512;
  const X = randn(K, 999);
  let p = 64;
  const pScratch = p; p = align64(p + 1024);
  const pX = p; p = align64(p + K * 4);
  const pXq = p; p = align64(p + K);
  const pSx = p; p = align64(p + ng * 4);
  const pSumx = p; p = align64(p + ng * 4);
  const pY = p; p = align64(p + N * 4);
  new Float32Array(buf, pX, K).set(X);

  const u7Base = p;
  const u7Stride = align64(N * K);
  const swBase = align64(u7Base + M_COUNT * u7Stride);
  const swStride = align64(N * 4);
  const cqBase = align64(swBase + M_COUNT * swStride);
  const cqStride = align64(N * K / 4);
  const nmBase = align64(cqBase + M_COUNT * cqStride);
  const nmStride = align64(N * ng * 4);

  // Pack matrix 0 once then copy across M_COUNT distinct memory regions so L2 cache (1MB/core) CANNOT hold all weights!
  packU7Panel8(Wf32, N, K, u7Base, swBase);
  packCq2Swiz(idx, norms, N, K, cqBase, nmBase);
  for (let m = 1; m < M_COUNT; m++) {
    new Uint8Array(buf, u7Base + m * u7Stride, N * K).set(new Uint8Array(buf, u7Base, N * K));
    new Float32Array(buf, swBase + m * swStride, N).set(new Float32Array(buf, swBase, N));
    new Uint8Array(buf, cqBase + m * cqStride, N * K / 4).set(new Uint8Array(buf, cqBase, N * K / 4));
    new Float32Array(buf, nmBase + m * nmStride, N * ng).set(new Float32Array(buf, nmBase, N * ng));
  }

  const totalMacs = M_COUNT * N * K;
  const sxView = new Float32Array(buf, pSx, 1);
  const sumxView = new Int32Array(buf, pSumx, 1);

  const msU7 = benchMs(() => {
    E.quant_rows(pX, pXq, pSx, pSumx, 1, K);
    const sx0 = sxView[0], sm0 = sumxView[0];
    for (let m = 0; m < M_COUNT; m++) {
      E.k2_u7_gemv_8x1(u7Base + m * u7Stride, pXq, sx0, sm0, swBase + m * swStride, pY, N, K);
    }
  }, 5, 30);

  const msCq2 = benchMs(() => {
    E.wht128_quant_groups(pX, pScratch, pXq, pSx, pSumx, 1, K);
    for (let m = 0; m < M_COUNT; m++) {
      E.k3_cq2_swiz_gemv_4x1(cqBase + m * cqStride, nmBase + m * nmStride, pXq, pSx, pSumx, pY, N, K);
    }
  }, 5, 30);

  console.log(`\n=== FULL 8L DECODER COLD-CACHE SWEEP (${M_COUNT} x 512x512 = ${(totalMacs/1e6).toFixed(2)}M MACs, J=1) ===`);
  console.log(`  K2v: U7 GEMV 8x1 (${(M_COUNT*N*K/1e6).toFixed(1)} MB)     ${msU7.toFixed(4).padStart(7)} ms | ${(totalMacs/(msU7*1e6)).toFixed(2).padStart(6)} GMAC/s | ${(M_COUNT*N*K/(msU7*1e6)).toFixed(2).padStart(5)} GB/s`);
  console.log(`  K3:  CQ2 swiz 4x1 (${(M_COUNT*(N*K/4+N*ng*4)/1e6).toFixed(1)} MB)     ${msCq2.toFixed(4).padStart(7)} ms | ${(totalMacs/(msCq2*1e6)).toFixed(2).padStart(6)} GMAC/s | ${(M_COUNT*(N*K/4+N*ng*4)/(msCq2*1e6)).toFixed(2).padStart(5)} GB/s`);
}
