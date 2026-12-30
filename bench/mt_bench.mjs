import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { Worker } from 'node:worker_threads';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const WAT2WASM = path.join(ROOT, '.tools/wabt-1.0.42/bin/wat2wasm');
const WASM_VALIDATE = path.join(ROOT, '.tools/wabt-1.0.42/bin/wasm-validate');

// Compile mt_bench.wat via WABT
// Wait: inside worker_spin_loop we called internal $k2_u7_tiled_mt etc., let's make sure funcs have internal names!
let src = fs.readFileSync(path.join(ROOT, 'wat/kernels/mt_bench.wat'), 'utf8');
src = src
  .replace('(func (export "k2_u7_tiled_mt")', '(func $k2_u7_tiled_mt (export "k2_u7_tiled_mt")')
  .replace('(func (export "k3u_hada_u7_tiled_mt")', '(func $k3u_hada_u7_tiled_mt (export "k3u_hada_u7_tiled_mt")')
  .replace('(func (export "k2_u7_gemv_8x1_mt")', '(func $k2_u7_gemv_8x1_mt (export "k2_u7_gemv_8x1_mt")');
fs.writeFileSync(path.join(ROOT, 'wat/kernels/mt_bench.wat'), src);

execFileSync('node', [
  path.join(ROOT, 'scripts/wat-assemble.mjs'),
  path.join(ROOT, 'wat/kernels/mt_bench.wat'),
  '-o', path.join(ROOT, 'build/mt_bench.assembled.wat'),
]);
execFileSync(WAT2WASM, ['--enable-all', path.join(ROOT, 'build/mt_bench.assembled.wat'), '-o', path.join(ROOT, 'build/mt_bench.wasm')]);
execFileSync(WASM_VALIDATE, ['--enable-all', path.join(ROOT, 'build/mt_bench.wasm')]);
const wasmBytes = fs.readFileSync(path.join(ROOT, 'build/mt_bench.wasm'));
console.log(`Compiled mt_bench.wasm via WABT: ${(wasmBytes.length/1024).toFixed(2)} KB`);

const mem = new WebAssembly.Memory({ initial: 2048, maximum: 32768, shared: true }); // 128 MB shared
const buf = mem.buffer;
const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), { env: { memory: mem } });
const E = inst.exports;
const align64 = (x) => (x + 63) & ~63;

// Allocate shared control block + matrices simulating EXACT 8L Whistle Encoder (62 x 512x512 = 16.25M weights)
// and 8L Whistle Decoder (56 x 512x512 + LM head = 16.78M weights)
const ctrl = 64;
const ctrlI32 = new Int32Array(buf, ctrl, 16);
let p = 256;
const pScratch = p; p = align64(p + 1024);
const MAX_J = 320, K = 512, N = 512, ng = 4, M_ENC = 62, M_DEC = 56;
const pX = p; p = align64(p + MAX_J * K * 4);
const pXq = p; p = align64(p + MAX_J * K);
const pSx = p; p = align64(p + MAX_J * ng * 4);
const pSumx = p; p = align64(p + MAX_J * ng * 4);
const pY = p; p = align64(p + MAX_J * N * 4);

const wStride = align64(N * K); // 262,144 B per matrix
const swStride = align64(N * 4);
const nmStride = align64(N * ng * 4);

const pW_u7 = p; p = align64(p + M_ENC * wStride);
const pSw = p; p = align64(p + M_ENC * swStride);
const pW_h7 = p; p = align64(p + M_ENC * wStride);
const pNm = p; p = align64(p + M_ENC * nmStride);

// Fill non-zero data so CPU touches real cache lines
new Float32Array(buf, pX, MAX_J * K).fill(0.123);
new Uint8Array(buf, pW_u7, M_ENC * wStride).fill(70);
new Float32Array(buf, pSw, M_ENC * swStride / 4).fill(0.01);
new Uint8Array(buf, pW_h7, M_ENC * wStride).fill(13);
new Float32Array(buf, pNm, M_ENC * nmStride / 4).fill(0.01);

let epoch = 0;

function runMT(workers, nt, op, W, S, J, M, ws, ss) {
  if (nt === 1) {
    if (op === 0) {
      E.quant_rows(pX, pXq, pSx, pSumx, J, K);
      for (let m = 0; m < M; m++) E.k2_u7_tiled_mt(W + m * ws, pXq, pSx, pSumx, S + m * ss, pY, N, J, K, 0, N);
    } else if (op === 1) {
      E.wht128_quant_groups(pX, pScratch, pXq, pSx, pSumx, J, K);
      for (let m = 0; m < M; m++) E.k3u_hada_u7_tiled_mt(W + m * ws, S + m * ss, pXq, pSx, pSumx, pY, N, J, K, 0, N);
    } else {
      E.quant_rows(pX, pXq, pSx, pSumx, 1, K);
      const sx0 = new Float32Array(buf, pSx, 1)[0];
      const sm0 = new Int32Array(buf, pSumx, 1)[0];
      for (let m = 0; m < M; m++) E.k2_u7_gemv_8x1_mt(W + m * ws, pXq, sx0, sm0, S + m * ss, pY, K, 0, N);
    }
    return;
  }
  // Prepare activations on main thread
  if (op === 1) E.wht128_quant_groups(pX, pScratch, pXq, pSx, pSumx, J, K);
  else E.quant_rows(pX, pXq, pSx, pSumx, J, K);

  // Dispatch to (nt - 1) workers + main thread does slice 0!
  ctrlI32[1] = 0;
  ctrlI32[2] = op;
  ctrlI32[3] = nt;
  ctrlI32[4] = W; ctrlI32[5] = S; ctrlI32[6] = pXq; ctrlI32[7] = pSx;
  ctrlI32[8] = pSumx; ctrlI32[9] = pY; ctrlI32[10] = N; ctrlI32[11] = J;
  ctrlI32[12] = K; ctrlI32[13] = M; ctrlI32[14] = ws; ctrlI32[15] = ss;
  epoch++;
  Atomics.store(ctrlI32, 0, epoch);

  // Main thread executes tid = 0 slice directly!
  const chunk = (Math.floor(N / nt) + 7) & ~7;
  const oe = Math.min(chunk, N);
  if (op === 0) {
    for (let m = 0; m < M; m++) E.k2_u7_tiled_mt(W + m * ws, pXq, pSx, pSumx, S + m * ss, pY, N, J, K, 0, oe);
  } else if (op === 1) {
    for (let m = 0; m < M; m++) E.k3u_hada_u7_tiled_mt(W + m * ws, S + m * ss, pXq, pSx, pSumx, pY, N, J, K, 0, oe);
  } else {
    const sx0 = new Float32Array(buf, pSx, 1)[0];
    const sm0 = new Int32Array(buf, pSumx, 1)[0];
    for (let m = 0; m < M; m++) E.k2_u7_gemv_8x1_mt(W + m * ws, pXq, sx0, sm0, S + m * ss, pY, K, 0, oe);
  }
  // Wait for nt - 1 workers
  while (Atomics.load(ctrlI32, 1) < nt - 1) {}
}

function bench(workers, nt, op, W, S, J, M, ws, ss, iters) {
  for (let i = 0; i < 4; i++) runMT(workers, nt, op, W, S, J, M, ws, ss);
  const ts = [];
  for (let i = 0; i < iters; i++) {
    const t0 = performance.now();
    runMT(workers, nt, op, W, S, J, M, ws, ss);
    ts.push(performance.now() - t0);
  }
  ts.sort((a, b) => a - b);
  return ts[ts.length >> 1];
}

async function main() {
  for (const nt of [1, 2, 4, 6, 8]) {
    const workers = [];
    ctrlI32[0] = 0;
    epoch = 0;
    for (let tid = 1; tid < nt; tid++) {
      workers.push(new Worker(path.join(ROOT, 'bench/mt_worker.mjs'), {
        workerData: { wasmBytes, mem, ctrl, tid },
      }));
    }
    // Give workers 40ms to spin up
    if (nt > 1) await new Promise((r) => setTimeout(r, 60));

    const enc54_k2  = bench(workers, nt, 0, pW_u7, pSw, 54, M_ENC, wStride, swStride, 15);
    const enc108_k2 = bench(workers, nt, 0, pW_u7, pSw, 108, M_ENC, wStride, swStride, 12);
    const enc320_k2 = bench(workers, nt, 0, pW_u7, pSw, 320, M_ENC, wStride, swStride, 7);
    const enc108_h7 = bench(workers, nt, 1, pW_h7, pNm, 108, M_ENC, wStride, nmStride, 12);
    const dec_k2    = bench(workers, nt, 2, pW_u7, pSw, 1, M_DEC, wStride, swStride, 30);

    const mac54 = M_ENC * 54 * N * K;
    const mac108 = M_ENC * 108 * N * K;
    const mac320 = M_ENC * 320 * N * K;
    const macDec = M_DEC * N * K;

    console.log(`\n=== THREADS = ${nt} ===`);
    console.log(`  8L Enc  4.3s (T=54)  K2_tiled : ${enc54_k2.toFixed(2).padStart(6)} ms  (${(mac54/(enc54_k2*1e6)).toFixed(1).padStart(5)} GMAC/s)`);
    console.log(`  8L Enc  8.5s (T=108) K2_tiled : ${enc108_k2.toFixed(2).padStart(6)} ms  (${(mac108/(enc108_k2*1e6)).toFixed(1).padStart(5)} GMAC/s)`);
    console.log(`  8L Enc  8.5s (T=108) K3u_Hada : ${enc108_h7.toFixed(2).padStart(6)} ms  (${(mac108/(enc108_h7*1e6)).toFixed(1).padStart(5)} GMAC/s)`);
    console.log(`  8L Enc 25.6s (T=320) K2_tiled : ${enc320_k2.toFixed(2).padStart(6)} ms  (${(mac320/(enc320_k2*1e6)).toFixed(1).padStart(5)} GMAC/s)`);
    console.log(`  8L Dec Step  (J=1)   K2v_8x1  : ${dec_k2.toFixed(3).padStart(6)} ms  (${(macDec/(dec_k2*1e6)).toFixed(1).padStart(5)} GMAC/s | ${(1000/dec_k2).toFixed(0)} tok/s ceiling)`);

    Atomics.store(ctrlI32, 0, -1);
    await Promise.all(workers.map((w) => new Promise((r) => w.once('exit', r))));
  }
}

main().catch(console.error);
