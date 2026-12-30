/**
 * WhistleEngine — Pure-WABT Relaxed-SIMD WebAssembly ASR Engine.
 * Zero DOM dependencies: runs identically in Browser Main Thread, Web Workers, and Node.js.
 *
 * Supports:
 * - Multi-threaded SharedArrayBuffer worker pool (`whistle_mt.wasm`, 259x RT on 4T)
 * - Automatic single-threaded non-shared fallback (`whistle_st.wasm`, 112x RT on 1T)
 * - Whole-audio `transcribe()` with `hybrid` (4.21% WER), `beam`, `speculative`, and `greedy` modes
 * - Real-time `onToken` streaming callbacks & Layer-4 Head-4 (`L4H4`) cross-attention word timestamps
 */

import { computeWhistleGain, WHISTLE_SAMPLE_RATE } from './audio-utils.js';
import {
  buildEnglishVocabIds,
  CB2_U7,
  CB4_U7,
  f16ToF32,
  LANG_TOKEN_BASE,
  parseCactModel,
  sigmoid,
  TOKEN_BOS,
  TOKEN_EOS,
  WHISTLE_LANGS,
  type CactTensorRecord,
  type WhistleTokenizer,
} from './cact-loader.js';
import { detectCapabilities, isNodeRuntime } from './capabilities.js';
import type {
  DecodeMode,
  EncodeStats,
  ModelFormat,
  TokenEvent,
  TranscribeOptions,
  TranscribeResult,
  WhistleEngineOptions,
  WhistleLoadOptions,
  WhistleModelInfo,
  WordTimestamp,
} from './types.js';

export const MAX_T_ENC = 384; // up to 30.72 s audio at 80 ms/frame
export const MAX_SEQ = 320;
const MAX_BEAMS = 6; // slots 0..4 for beam search, slot 5 for 2L draft
const align64 = (x: number) => (x + 63) & ~63;

interface WhistleWasmExports {
  compute_log_mel(
    ctrl: number, pcm: number, n: number, gain: number,
    fbSparse: number, fftTab: number, melOut: number, scratch: number,
  ): number;
  run_stem(
    ctrl: number, mel: number, tMel: number, stemDesc: number,
    stemOut: number, stemA: number, stemB: number,
    scratch: number, xq: number, sx: number, sumx: number,
  ): number;
  run_encoder(
    ctrl: number, stemOut: number, tEnc: number, encDesc: number,
    ws: number, encOut: number, ckAll: number, cvAll: number, decLayers: number,
  ): void;
  run_decoder_step(
    ctrl: number, tokensBase: number, beamSlots: number, isBeam: number,
    pos0: number, J: number, tEnc: number, decDesc: number, ws: number,
    ckAll: number, cvAll: number, layerList: number, numLayers: number,
    use2lMhc: number, logitsOut: number, xattnOut: number, lmMode: number,
  ): void;
  copy_beam_slot(
    decDesc: number, tokensBase: number, srcSlot: number, dstSlot: number,
    len: number, numLayers: number,
  ): void;
  argmax_f32(logitsPtr: number, n: number): number;
  logsoftmax_topk(
    logitsPtr: number, n: number, K: number, idsOut: number, lpsOut: number,
  ): number;
  whistle_worker_loop(ctrl: number, tid: number): void;
}

interface PoolWorkerHandle {
  terminate: () => Promise<void>;
}

const BROWSER_POOL_WORKER_CODE = `
self.onmessage = function(e) {
  var d = e.data;
  var mod = new WebAssembly.Module(d.wasmBytes);
  var inst = new WebAssembly.Instance(mod, { env: { memory: d.memory } });
  self.postMessage('ready');
  inst.exports.whistle_worker_loop(d.ctrl, d.tid);
};
`;

const NODE_POOL_WORKER_CODE = `
const { workerData, parentPort } = require('node:worker_threads');
const { wasmBytes, memory, ctrl, tid } = workerData;
const mod = new WebAssembly.Module(wasmBytes);
const inst = new WebAssembly.Instance(mod, { env: { memory } });
parentPort.postMessage('ready');
inst.exports.whistle_worker_loop(ctrl, tid);
`;

async function fetchWithProgress(
  url: string,
  phase: 'wasm' | 'model',
  onProgress?: WhistleLoadOptions['onProgress'],
): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${phase} (${url}): HTTP ${res.status}`);
  const total = Number(res.headers.get('content-length') ?? 0);
  if (!res.body || !onProgress) {
    const ab = await res.arrayBuffer();
    onProgress?.({ phase, loaded: ab.byteLength, total: total || ab.byteLength });
    return new Uint8Array(ab);
  }
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress({ phase, loaded, total });
  }
  const out = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}

/** Detect whether a compiled WASM binary declares a `shared` memory import. */
function wasmRequiresSharedMemory(wasmBytes: Uint8Array): boolean {
  // Scan Memory/Import section (section id 2) for memory import limit flag bit 0x02 (shared)
  let p = 8; // skip \0asm + version
  const n = wasmBytes.byteLength;
  const readVarU32 = () => {
    let val = 0;
    let shift = 0;
    while (p < n) {
      const b = wasmBytes[p++];
      val |= (b & 0x7f) << shift;
      if ((b & 0x80) === 0) break;
      shift += 7;
    }
    return val >>> 0;
  };
  while (p < n) {
    const secId = wasmBytes[p++];
    const secLen = readVarU32();
    const secEnd = p + secLen;
    if (secId === 2) {
      const count = readVarU32();
      for (let i = 0; i < count && p < secEnd; i++) {
        const modLen = readVarU32();
        p += modLen;
        const nameLen = readVarU32();
        p += nameLen;
        const kind = wasmBytes[p++];
        if (kind === 2) {
          // memory import: flags byte bit 1 (0x02) = shared
          const flags = wasmBytes[p++];
          return (flags & 0x02) !== 0;
        }
        break;
      }
      break;
    }
    p = secEnd;
  }
  return false;
}

export class WhistleEngine {
  readonly tokenizer: WhistleTokenizer;
  readonly modelFormat: ModelFormat;
  readonly decLayers: number;
  readonly engramCount: number;
  readonly vocabSize: number;
  readonly modelByteLength: number;
  readonly threads: number;
  readonly sharedMemory: boolean;
  readonly wasmByteLength: number;
  readonly totalMemBytes: number;
  readonly loadMs: number;

  get modelInfo(): WhistleModelInfo {
    return {
      format: this.modelFormat,
      decLayers: this.decLayers,
      engramCount: this.engramCount,
      vocabSize: this.vocabSize,
      modelByteLength: this.modelByteLength,
      totalMemBytes: this.totalMemBytes,
    };
  }

  private readonly wasmBytes: Uint8Array;
  private readonly mem: WebAssembly.Memory;
  private readonly buf: ArrayBufferLike;
  private readonly E: WhistleWasmExports;
  private readonly langEnId: number;
  private readonly draftEnabled: boolean;

  private readonly pCtrl: number;
  private readonly ctrlI32: Int32Array;
  private readonly pFftTab: number;
  private readonly pFbSparse: number;
  private readonly pStemDesc: number;
  private readonly pEncDesc: number;
  private readonly pDecDesc: number;
  private readonly pPcm: number;
  private readonly pMel: number;
  private readonly pStemOut: number;
  private readonly pEncOut: number;
  private readonly pWs: number;
  private readonly pStemA: number;
  private readonly pStemB: number;
  private readonly pCkAll: number;
  private readonly pCvAll: number;
  private readonly pScratch: number;
  private readonly pXq: number;
  private readonly pSx: number;
  private readonly pSumx: number;
  private readonly pTokens: number;
  private readonly pBeamSlots: number;
  private readonly pTopIds: number;
  private readonly pTopLps: number;
  private readonly topIdsView: Int32Array;
  private readonly topLpsView: Float32Array;
  private readonly pLogits: number;
  private readonly pXattn: number;
  private readonly pLayers8: number;
  private readonly pLayers2: number;

  private readonly vocabMap: Int32Array | null;
  private readonly vocabNOrig: number;
  private readonly vEff: number;

  private poolWorkers: PoolWorkerHandle[] = [];
  private workersStarted = false;
  private disposed = false;

  constructor(wasmBytes: Uint8Array, cactBytes: Uint8Array, options: WhistleEngineOptions = {}) {
    const t0 = performance.now();
    this.wasmBytes = wasmBytes;
    this.wasmByteLength = wasmBytes.byteLength;

    const caps = detectCapabilities();
    const wantsShared = wasmRequiresSharedMemory(wasmBytes);
    const reqThreads = options.threads ?? (wantsShared ? caps.recommendedThreads : 1);
    if (wantsShared && !caps.sharedArrayBuffer) {
      throw new Error(
        'whistle_mt.wasm requires SharedArrayBuffer (COOP/COEP headers). Load whistle_st.wasm for single-threaded fallback.',
      );
    }
    this.sharedMemory = wantsShared;
    this.threads = wantsShared ? Math.max(1, Math.min(8, reqThreads)) : 1;

    const parsed = parseCactModel(cactBytes);
    const { dv, recs, cb2, cb4, cb2Step, cb4Step, tokenizer, enManifest } = parsed;
    this.tokenizer = tokenizer;
    this.modelFormat = parsed.format;
    this.modelByteLength = cactBytes.byteLength;
    this.decLayers = enManifest ? enManifest.decLayers : 8;
    this.engramCount = enManifest ? enManifest.engramSiteLayers.length : 2;
    this.langEnId = enManifest ? enManifest.langEnLocalId : LANG_TOKEN_BASE;
    this.draftEnabled = this.decLayers >= 4;

    // Right-size linear memory pages based on actual decoder layers and packed Engram sub-tables!
    const totalEngramTabs = enManifest
      ? enManifest.engramSiteLayers.reduce((sum, _l, s) => {
          const m = enManifest.engramTabMasks?.[s] ?? 15;
          return sum + ((m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1));
        }, 0)
      : 8;
    const initPages = enManifest
      ? Math.max(1500, 1220 + this.decLayers * 105 + this.engramCount * 70 + totalEngramTabs * 14)
      : 2350;
    this.mem = new WebAssembly.Memory(
      wantsShared
        ? { initial: initPages, maximum: 4096, shared: true }
        : { initial: initPages, maximum: 4096 },
    );
    this.buf = this.mem.buffer;
    const mod = new WebAssembly.Module(wasmBytes as unknown as BufferSource);
    const inst = new WebAssembly.Instance(mod, { env: { memory: this.mem } });
    this.E = inst.exports as unknown as WhistleWasmExports;

    let ptr = 64;
    const alloc = (bytes: number): number => {
      const p = align64(ptr);
      ptr = align64(p + bytes);
      return p;
    };
    const writeF32 = (arr: Float32Array): number => {
      const p = alloc(arr.length * 4);
      new Float32Array(this.buf, p, arr.length).set(arr);
      return p;
    };
    const writeI32 = (arr: Int32Array): number => {
      const p = alloc(arr.length * 4);
      new Int32Array(this.buf, p, arr.length).set(arr);
      return p;
    };

    const readFp16AsF32 = (rec: CactTensorRecord, addOne = false): Float32Array => {
      const n = rec.nbytes >> 1;
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const v = f16ToF32(dv.getUint16(rec.toff + i * 2, true));
        out[i] = addOne ? v + 1.0 : v;
      }
      return out;
    };
    const readFp32 = (rec: CactTensorRecord): Float32Array => {
      const n = rec.nbytes >> 2;
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = dv.getFloat32(rec.toff + i * 4, true);
      return out;
    };

    const packCqAsHadaU7 = (
      rec: CactTensorRecord,
      rowList: Int32Array | null = null,
      rStart = 0,
      rCount: number | null = null,
    ) => {
      const [Nfull, K] = rec.shape;
      const Norig = rowList ? rowList.length : (rCount ?? Nfull);
      const Npad = (Norig + 3) & ~3;
      const ng = K >> 7;
      const bits = rec.bits;
      const rowBytes = (K * bits) >> 3;
      const packedOff = rec.toff;
      const normsOff = rec.toff + Nfull * rowBytes;
      const u7Lut = bits === 2 ? CB2_U7 : CB4_U7;
      const step = bits === 2 ? cb2Step : cb4Step;
      const zeroCode = bits === 2 ? 10 : 64;

      const pW = alloc(Npad * K);
      const pN = alloc(Npad * ng * 4);
      const outW = new Uint8Array(this.buf, pW, Npad * K);
      const outN = new Float32Array(this.buf, pN, Npad * ng);
      const rowTmp = new Uint8Array(4 * K);
      let pw = 0;
      let pn = 0;
      for (let o = 0; o < Npad; o += 4) {
        for (let r = 0; r < 4; r++) {
          const ri = o + r;
          const baseDst = r * K;
          if (ri >= Norig) {
            rowTmp.fill(zeroCode, baseDst, baseDst + K);
            continue;
          }
          const srcRow = rowList ? rowList[ri] : rStart + ri;
          const rb = packedOff + srcRow * rowBytes;
          if (bits === 2) {
            for (let b = 0; b < rowBytes; b++) {
              const byte = cactBytes[rb + b];
              rowTmp[baseDst + b * 4 + 0] = u7Lut[byte & 3];
              rowTmp[baseDst + b * 4 + 1] = u7Lut[(byte >> 2) & 3];
              rowTmp[baseDst + b * 4 + 2] = u7Lut[(byte >> 4) & 3];
              rowTmp[baseDst + b * 4 + 3] = u7Lut[(byte >> 6) & 3];
            }
          } else {
            for (let b = 0; b < rowBytes; b++) {
              const byte = cactBytes[rb + b];
              rowTmp[baseDst + b * 2 + 0] = u7Lut[byte & 15];
              rowTmp[baseDst + b * 2 + 1] = u7Lut[(byte >> 4) & 15];
            }
          }
        }
        for (let g = 0; g < ng; g++) {
          for (let s = 0; s < 8; s++) {
            const k0 = g * 128 + s * 16;
            for (let r = 0; r < 4; r++) {
              outW.set(rowTmp.subarray(r * K + k0, r * K + k0 + 16), pw);
              pw += 16;
            }
          }
          for (let r = 0; r < 4; r++) {
            const ri = o + r;
            if (ri >= Norig) {
              outN[pn++] = 0.0;
            } else {
              const srcRow = rowList ? rowList[ri] : rStart + ri;
              outN[pn++] = f16ToF32(dv.getUint16(normsOff + (srcRow * ng + g) * 2, true)) * step;
            }
          }
        }
      }
      return { pW, pN, Npad };
    };

    const packConcatHadaU7 = (specs: Array<{ rec: CactTensorRecord; rStart?: number; rCount?: number }>) => {
      const K = specs[0].rec.shape[1];
      const ng = K >> 7;
      let totalN = 0;
      for (const s of specs) totalN += s.rCount ?? s.rec.shape[0];
      const pW = alloc(totalN * K);
      const pN = alloc(totalN * ng * 4);
      const outW = new Uint8Array(this.buf, pW, totalN * K);
      const outN = new Float32Array(this.buf, pN, totalN * ng);
      const rowTmp = new Uint8Array(4 * K);
      let pw = 0;
      let pn = 0;
      for (const sp of specs) {
        const rec = sp.rec;
        const Norig = sp.rCount ?? rec.shape[0];
        const rStart = sp.rStart ?? 0;
        const bits = rec.bits;
        const rowBytes = (K * bits) >> 3;
        const packedOff = rec.toff;
        const normsOff = rec.toff + rec.shape[0] * rowBytes;
        const u7Lut = bits === 2 ? CB2_U7 : CB4_U7;
        const step = bits === 2 ? cb2Step : cb4Step;
        for (let o = 0; o < Norig; o += 4) {
          for (let r = 0; r < 4; r++) {
            const srcRow = rStart + o + r;
            const rb = packedOff + srcRow * rowBytes;
            const baseDst = r * K;
            if (bits === 2) {
              for (let b = 0; b < rowBytes; b++) {
                const byte = cactBytes[rb + b];
                rowTmp[baseDst + b * 4 + 0] = u7Lut[byte & 3];
                rowTmp[baseDst + b * 4 + 1] = u7Lut[(byte >> 2) & 3];
                rowTmp[baseDst + b * 4 + 2] = u7Lut[(byte >> 4) & 3];
                rowTmp[baseDst + b * 4 + 3] = u7Lut[(byte >> 6) & 3];
              }
            } else {
              for (let b = 0; b < rowBytes; b++) {
                const byte = cactBytes[rb + b];
                rowTmp[baseDst + b * 2 + 0] = u7Lut[byte & 15];
                rowTmp[baseDst + b * 2 + 1] = u7Lut[(byte >> 4) & 15];
              }
            }
          }
          for (let g = 0; g < ng; g++) {
            for (let s = 0; s < 8; s++) {
              const k0 = g * 128 + s * 16;
              for (let r = 0; r < 4; r++) {
                outW.set(rowTmp.subarray(r * K + k0, r * K + k0 + 16), pw);
                pw += 16;
              }
            }
            for (let r = 0; r < 4; r++) {
              const srcRow = rStart + o + r;
              outN[pn++] = f16ToF32(dv.getUint16(normsOff + (srcRow * ng + g) * 2, true)) * step;
            }
          }
        }
      }
      return { pW, pN, Npad: totalN };
    };

    const packHadaMLP = (idx0: number): number => {
      const hp = alloc(58368);
      const out = new Float32Array(this.buf, hp, 58368 / 4);
      const transposeInto = (src: Float32Array, R: number, C: number, dstOff: number) => {
        for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) out[dstOff + j * R + i] = src[i * C + j];
      };
      out.set(readFp16AsF32(recs[idx0 + 0]), 0);
      out.set(readFp16AsF32(recs[idx0 + 1]), 512);
      out.set(readFp16AsF32(recs[idx0 + 2]), 1024);
      out.set(readFp16AsF32(recs[idx0 + 3]), 1536);
      out.set(readFp16AsF32(recs[idx0 + 4]), 2048);
      transposeInto(readFp16AsF32(recs[idx0 + 5]), 16, 16, 2560);
      transposeInto(readFp16AsF32(recs[idx0 + 6]), 32, 32, 2816);
      transposeInto(readFp16AsF32(recs[idx0 + 7]), 16, 16, 3840);
      transposeInto(readFp16AsF32(recs[idx0 + 8]), 32, 32, 4096);
      transposeInto(readFp16AsF32(recs[idx0 + 9]), 16, 16, 5120);
      transposeInto(readFp16AsF32(recs[idx0 + 10]), 32, 32, 5376);
      transposeInto(readFp16AsF32(recs[idx0 + 11]), 512, 8, 6400);
      out.set(readFp16AsF32(recs[idx0 + 12]), 10496);
      return hp;
    };

    const packMhcLayer = (
      aPre: Float32Array, aPost: Float32Array, aRes: Float32Array,
      bPre: Float32Array, bPost: Float32Array, bRes: Float32Array,
      phiPreRec: CactTensorRecord, phiPostRec: CactTensorRecord, phiResRec: CactTensorRecord,
      l: number, laneIdx: number,
    ): number => {
      const md = alloc(32);
      const dvM = new DataView(this.buf, md, 32);
      const bp = new Float32Array(4);
      const bpo = new Float32Array(4);
      const br = new Float32Array(16);
      for (let n = 0; n < 4; n++) {
        const isLane = n === (laneIdx & 3) ? 1 : 0;
        bp[n] = bPre[l * 4 + n] + (8 * isLane - 4);
        bpo[n] = bPost[l * 4 + n] + -4 * (1 - isLane);
      }
      for (let i = 0; i < 16; i++) br[i] = bRes[l * 16 + i];
      const pAll = packConcatHadaU7([
        { rec: phiPreRec, rStart: l * 4, rCount: 4 },
        { rec: phiPostRec, rStart: l * 4, rCount: 4 },
        { rec: phiResRec, rStart: l * 16, rCount: 16 },
      ]);
      dvM.setFloat32(0, aPre[l], true);
      dvM.setFloat32(4, aPost[l], true);
      dvM.setFloat32(8, aRes[l], true);
      dvM.setInt32(12, writeF32(bp), true);
      dvM.setInt32(16, writeF32(bpo), true);
      dvM.setInt32(20, writeF32(br), true);
      dvM.setInt32(24, pAll.pW, true);
      dvM.setInt32(28, pAll.pN, true);
      return md;
    };

    // 1. Control block (128 bytes: cache line 0 = epoch/args, cache line 1 = done_cnt)
    this.pCtrl = alloc(128);
    this.ctrlI32 = new Int32Array(this.buf, this.pCtrl, 32);
    this.ctrlI32[0] = 0;
    this.ctrlI32[2] = this.threads;

    // 2. Shared tables (supports both multilingual v1 fixed indices and English-only v2 manifest!)
    const tIdx = enManifest?.tensorIndex;
    const encOff = enManifest ? enManifest.encStartTensorIdx - 318 : 0; // maps orig rec 318..679 -> v2 rec index!
    const recEnc = (origIdx: number) => recs[origIdx + encOff];

    const pCb2 = writeF32(cb2);
    const pCb4 = writeF32(cb4);
    const p1 = writeI32(Int32Array.from(readFp32(recs[tIdx ? tIdx['shared.p1'] : 226]), (x) => Math.round(x)));
    const p2 = writeI32(Int32Array.from(readFp32(recs[tIdx ? tIdx['shared.p2'] : 227]), (x) => Math.round(x)));

    const rCos = new Float32Array(MAX_T_ENC * 24);
    const rSin = new Float32Array(MAX_T_ENC * 24);
    for (let t = 0; t < MAX_T_ENC; t++) {
      for (let i = 0; i < 24; i++) {
        const freq = 1.0 / Math.pow(100000.0, (2 * i) / 48.0);
        rCos[t * 24 + i] = Math.cos(t * freq);
        rSin[t * 24 + i] = Math.sin(t * freq);
      }
    }
    const pRopeCos = writeF32(rCos);
    const pRopeSin = writeF32(rSin);

    const sinPe = new Float32Array(MAX_T_ENC * 512);
    const log10k = -Math.log(10000.0) / 255.0;
    for (let t = 0; t < MAX_T_ENC; t++) {
      for (let i = 0; i < 256; i++) {
        const ang = t * Math.exp(log10k * i);
        sinPe[t * 512 + i] = Math.sin(ang);
        sinPe[t * 512 + 256 + i] = Math.cos(ang);
      }
    }
    const pSinPe = writeF32(sinPe);

    this.pFftTab = alloc(5760);
    const brView = new Int32Array(this.buf, this.pFftTab, 512);
    for (let i = 0; i < 512; i++) {
      let r = 0;
      let x = i;
      for (let b = 0; b < 9; b++) {
        r = (r << 1) | (x & 1);
        x >>= 1;
      }
      brView[i] = r;
    }
    const cosView = new Float32Array(this.buf, this.pFftTab + 2048, 256);
    const sinView = new Float32Array(this.buf, this.pFftTab + 3072, 256);
    for (let k = 0; k < 256; k++) {
      const a = (-2 * Math.PI * k) / 512;
      cosView[k] = Math.cos(a);
      sinView[k] = Math.sin(a);
    }
    const hannView = new Float32Array(this.buf, this.pFftTab + 4096, 400);
    for (let i = 0; i < 400; i++) hannView[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / 399);

    const melRaw = readFp32(recEnc(679)); // [257, 80]
    const kStart = new Int32Array(80);
    const kEnd = new Int32Array(80);
    const wOff = new Int32Array(80);
    const sparseW: number[] = [];
    for (let m = 0; m < 80; m++) {
      let s = 257;
      let e = 0;
      for (let k = 0; k < 257; k++) {
        if (melRaw[k * 80 + m] > 0) {
          if (k < s) s = k;
          if (k + 1 > e) e = k + 1;
        }
      }
      if (s > e) { s = 0; e = 0; }
      kStart[m] = s;
      kEnd[m] = e;
      wOff[m] = 960 + sparseW.length * 4;
      for (let k = s; k < e; k++) sparseW.push(melRaw[k * 80 + m]);
    }
    this.pFbSparse = alloc(960 + sparseW.length * 4);
    new Int32Array(this.buf, this.pFbSparse, 80).set(kStart);
    new Int32Array(this.buf, this.pFbSparse + 320, 80).set(kEnd);
    new Int32Array(this.buf, this.pFbSparse + 640, 80).set(wOff);
    new Float32Array(this.buf, this.pFbSparse + 960, sparseW.length).set(sparseW);

    // 3. Stem descriptor
    this.pStemDesc = alloc(64);
    const sdI32 = new Int32Array(this.buf, this.pStemDesc, 16);
    const pw1S = packCqAsHadaU7(recEnc(675));
    const pw2S = packCqAsHadaU7(recEnc(677));
    const outS = packCqAsHadaU7(recEnc(678));
    sdI32[0] = writeF32(readFp16AsF32(recEnc(673)));
    sdI32[1] = writeF32(readFp16AsF32(recEnc(674)));
    sdI32[2] = pw1S.pW; sdI32[3] = pw1S.pN;
    sdI32[4] = writeF32(readFp16AsF32(recEnc(676)));
    sdI32[5] = pw2S.pW; sdI32[6] = pw2S.pN;
    sdI32[7] = outS.pW; sdI32[8] = outS.pN;

    // 4. Encoder 8 layers
    const encAPre = readFp16AsF32(recEnc(663));
    const encAPost = readFp16AsF32(recEnc(664));
    const encARes = readFp16AsF32(recEnc(665));
    const encBPre = readFp16AsF32(recEnc(666));
    const encBPost = readFp16AsF32(recEnc(667));
    const encBRes = readFp16AsF32(recEnc(668));
    this.pEncDesc = alloc(128);
    const edView = new DataView(this.buf, this.pEncDesc, 128);
    for (let l = 0; l < 8; l++) {
      const b = 319 + l * 43 + encOff;
      const ld = alloc(128);
      const ldv = new DataView(this.buf, ld, 128);
      const qkvgP = packConcatHadaU7([
        { rec: recs[b + 6] }, { rec: recs[b + 7] }, { rec: recs[b + 8] }, { rec: recs[b + 9] },
      ]);
      const oP = packCqAsHadaU7(recs[b + 10]);
      const pw1 = packCqAsHadaU7(recs[b + 14]);
      const pw2 = packCqAsHadaU7(recs[b + 15]);
      const mhcPtr = packMhcLayer(encAPre, encAPost, encARes, encBPre, encBPost, encBRes, recEnc(669), recEnc(670), recEnc(671), l, l);
      ldv.setInt32(0, writeF32(readFp16AsF32(recs[b + 0], true)), true);
      ldv.setInt32(4, packHadaMLP(b + 17), true);
      ldv.setInt32(8, writeF32(readFp16AsF32(recs[b + 1], true)), true);
      ldv.setInt32(12, qkvgP.pW, true); ldv.setInt32(16, qkvgP.pN, true);
      ldv.setInt32(44, oP.pW, true); ldv.setInt32(48, oP.pN, true);
      ldv.setInt32(52, writeF32(readFp16AsF32(recs[b + 11], true)), true);
      ldv.setInt32(56, writeF32(readFp16AsF32(recs[b + 12], true)), true);
      ldv.setInt32(60, writeF32(readFp16AsF32(recs[b + 2], true)), true);
      ldv.setFloat32(64, sigmoid(readFp16AsF32(recs[b + 13])[0]), true);
      ldv.setInt32(68, writeF32(readFp16AsF32(recs[b + 3], true)), true);
      ldv.setInt32(72, pw1.pW, true); ldv.setInt32(76, pw1.pN, true);
      ldv.setInt32(80, writeF32(readFp16AsF32(recs[b + 16])), true);
      ldv.setInt32(84, writeF32(readFp16AsF32(recs[b + 4], true)), true);
      ldv.setInt32(88, pw2.pW, true); ldv.setInt32(92, pw2.pN, true);
      ldv.setInt32(96, writeF32(readFp16AsF32(recs[b + 5], true)), true);
      ldv.setInt32(100, packHadaMLP(b + 30), true);
      ldv.setInt32(104, mhcPtr, true);
      edView.setInt32(l * 4, ld, true);
    }
    edView.setInt32(32, writeF32(readFp16AsF32(recEnc(672), true)), true);
    edView.setInt32(36, p1, true); edView.setInt32(40, p2, true);
    edView.setInt32(44, pRopeCos, true); edView.setInt32(48, pRopeSin, true);
    edView.setInt32(52, pSinPe, true);
    edView.setFloat32(56, sigmoid(readFp16AsF32(recEnc(318))[0]), true);

    // 5. Decoder layers (8L multilingual v1 OR variable decLayers English-only v2!) + 6 beam slots
    this.pDecDesc = alloc(128);
    const ddView = new DataView(this.buf, this.pDecDesc, 128);

    const pOrigTokMap = enManifest
      ? writeI32(Int32Array.from(enManifest.origTokenIds))
      : 0;

    const packEngram = (
      tabRec: CactTensorRecord,
      kRec: CactTensorRecord,
      vRec: CactTensorRecord,
      tapsRec: CactTensorRecord,
      tabMask: number = 15,
    ): number => {
      const ed = alloc(64);
      const dvE = new DataView(this.buf, ed, 64);
      const activeTabs = (tabMask & 1) + ((tabMask >> 1) & 1) + ((tabMask >> 2) & 1) + ((tabMask >> 3) & 1);
      const nRows = activeTabs * 18432;
      const packedBytes = nRows * 32;
      const normsBytes = nRows * 2;
      const pPacked = alloc(packedBytes);
      const pNorms = alloc(normsBytes);
      new Uint8Array(this.buf, pPacked, packedBytes).set(cactBytes.subarray(tabRec.toff, tabRec.toff + packedBytes));
      new Uint8Array(this.buf, pNorms, normsBytes).set(cactBytes.subarray(tabRec.toff + packedBytes, tabRec.toff + packedBytes + normsBytes));
      const kvP = packConcatHadaU7([{ rec: kRec }, { rec: vRec }]);
      const taps = writeF32(readFp16AsF32(tapsRec));
      const vHist = alloc(MAX_BEAMS * MAX_SEQ * 512 * 4);
      dvE.setInt32(0, pPacked, true); dvE.setInt32(4, pNorms, true);
      dvE.setInt32(8, kvP.pW, true); dvE.setInt32(12, kvP.pN, true);
      dvE.setInt32(24, taps, true); dvE.setInt32(28, vHist, true);
      dvE.setInt32(32, pOrigTokMap, true);
      dvE.setInt32(36, tabMask, true);
      dvE.setInt32(40, activeTabs * 128, true);
      return ed;
    };

    if (enManifest && tIdx) {
      const decAPre = readFp16AsF32(recs[tIdx['dec.mhc.a_pre']]);
      const decAPost = readFp16AsF32(recs[tIdx['dec.mhc.a_post']]);
      const decARes = readFp16AsF32(recs[tIdx['dec.mhc.a_res']]);
      const decBPre = readFp16AsF32(recs[tIdx['dec.mhc.b_pre']]);
      const decBPost = readFp16AsF32(recs[tIdx['dec.mhc.b_post']]);
      const decBRes = readFp16AsF32(recs[tIdx['dec.mhc.b_res']]);
      const phiPreRec = recs[tIdx['dec.mhc.phi_pre']];
      const phiPostRec = recs[tIdx['dec.mhc.phi_post']];
      const phiResRec = recs[tIdx['dec.mhc.phi_res']];

      // Map active Engram sites to WASM slot 0 (middle) / slot 1 (final layer, also used in 2L draft!)
      const siteToLayer = enManifest.engramSiteLayers;
      const layerToWasmSlot = new Map<number, number>();
      let pEg0 = 0;
      let pEg1 = 0;
      for (let s = 0; s < siteToLayer.length; s++) {
        const targetL = siteToLayer[s];
        const tabMask = enManifest.engramTabMasks?.[s] ?? 15;
        const egPtr = packEngram(
          recs[tIdx[`dec.engram${s}.table`]],
          recs[tIdx[`dec.engram${s}.key_proj`]],
          recs[tIdx[`dec.engram${s}.val_proj`]],
          recs[tIdx[`dec.engram${s}.taps`]],
          tabMask,
        );
        // Final layer's Engram goes into slot 1 (so 2L draft uses it automatically); any earlier site goes into slot 0!
        if (targetL === this.decLayers - 1 && pEg1 === 0) {
          pEg1 = egPtr;
          layerToWasmSlot.set(targetL, 1);
        } else if (pEg0 === 0) {
          pEg0 = egPtr;
          layerToWasmSlot.set(targetL, 0);
        } else {
          pEg1 = egPtr;
          layerToWasmSlot.set(targetL, 1);
        }
      }
      ddView.setInt32(80, pEg0, true);
      ddView.setInt32(84, pEg1, true);

      for (let l = 0; l < this.decLayers; l++) {
        const p = `dec.l${l}`;
        const cd = alloc(32);
        const cdv = new DataView(this.buf, cd, 32);
        const ckvP = packConcatHadaU7([{ rec: recs[tIdx[`${p}.ck`]] }, { rec: recs[tIdx[`${p}.cv`]] }]);
        cdv.setInt32(0, ckvP.pW, true); cdv.setInt32(4, ckvP.pN, true);
        cdv.setInt32(16, writeF32(readFp16AsF32(recs[tIdx[`${p}.cknorm`]], true)), true);
        edView.setInt32(60 + l * 4, cd, true);

        const ld = alloc(160);
        const ldv = new DataView(this.buf, ld, 160);
        const qkvgP = packConcatHadaU7([
          { rec: recs[tIdx[`${p}.sq`]] }, { rec: recs[tIdx[`${p}.sk`]] },
          { rec: recs[tIdx[`${p}.sv`]] }, { rec: recs[tIdx[`${p}.sg`]] },
        ]);
        const oP = packCqAsHadaU7(recs[tIdx[`${p}.so`]]);
        const cqgP = packConcatHadaU7([{ rec: recs[tIdx[`${p}.cq`]] }, { rec: recs[tIdx[`${p}.cg`]] }]);
        const coP = packCqAsHadaU7(recs[tIdx[`${p}.co`]]);
        const laneIdx = enManifest.decLaneIndices[l] ?? l;
        const mhcPtr = packMhcLayer(decAPre, decAPost, decARes, decBPre, decBPost, decBRes, phiPreRec, phiPostRec, phiResRec, l, laneIdx);

        const qHist = alloc(MAX_BEAMS * MAX_SEQ * 384 * 4);
        const kHist = alloc(MAX_BEAMS * MAX_SEQ * 96 * 4);
        const vHist = alloc(MAX_BEAMS * MAX_SEQ * 128 * 4);
        const selfKc = alloc(MAX_BEAMS * MAX_SEQ * 96 * 4);
        const selfVc = alloc(MAX_BEAMS * MAX_SEQ * 128 * 4);

        ldv.setInt32(0, writeF32(readFp16AsF32(recs[tIdx[`${p}.snorm`]], true)), true);
        ldv.setInt32(4, qkvgP.pW, true); ldv.setInt32(8, qkvgP.pN, true);
        ldv.setInt32(28, writeF32(readFp16AsF32(recs[tIdx[`${p}.qtaps`]])), true);
        ldv.setInt32(32, writeF32(readFp16AsF32(recs[tIdx[`${p}.ktaps`]])), true);
        ldv.setInt32(36, writeF32(readFp16AsF32(recs[tIdx[`${p}.vtaps`]])), true);
        ldv.setInt32(40, writeF32(readFp16AsF32(recs[tIdx[`${p}.qnorm`]], true)), true);
        ldv.setInt32(44, writeF32(readFp16AsF32(recs[tIdx[`${p}.knorm`]], true)), true);
        ldv.setInt32(56, oP.pW, true); ldv.setInt32(60, oP.pN, true);
        ldv.setInt32(64, writeF32(readFp16AsF32(recs[tIdx[`${p}.sonorm`]], true)), true);
        ldv.setFloat32(68, sigmoid(readFp16AsF32(recs[tIdx[`${p}.sgate`]])[0]), true);
        ldv.setInt32(72, writeF32(readFp16AsF32(recs[tIdx[`${p}.cnorm`]], true)), true);
        ldv.setInt32(76, cqgP.pW, true); ldv.setInt32(80, cqgP.pN, true);
        ldv.setInt32(84, writeF32(readFp16AsF32(recs[tIdx[`${p}.cqnorm`]], true)), true);
        ldv.setInt32(96, coP.pW, true); ldv.setInt32(100, coP.pN, true);
        ldv.setInt32(104, writeF32(readFp16AsF32(recs[tIdx[`${p}.conorm`]], true)), true);
        ldv.setFloat32(108, sigmoid(readFp16AsF32(recs[tIdx[`${p}.cgate`]])[0]), true);
        ldv.setInt32(112, writeF32(readFp16AsF32(recs[tIdx[`${p}.fnorm`]], true)), true);
        ldv.setInt32(116, packHadaMLP(tIdx[`${p}.hada.d1`]), true);
        ldv.setInt32(120, mhcPtr, true);
        ldv.setInt32(124, qHist, true); ldv.setInt32(128, kHist, true); ldv.setInt32(132, vHist, true);
        ldv.setInt32(136, selfKc, true); ldv.setInt32(140, selfVc, true);
        ldv.setInt32(144, layerToWasmSlot.get(l) ?? -1, true);
        ddView.setInt32(l * 4, ld, true);
      }

      const [d0, d1] = enManifest.draftLayers;
      ddView.setInt32(88, packMhcLayer(decAPre, decAPost, decARes, decBPre, decBPost, decBRes, phiPreRec, phiPostRec, phiResRec, d0, 0), true);
      ddView.setInt32(92, packMhcLayer(decAPre, decAPost, decARes, decBPre, decBPost, decBRes, phiPreRec, phiPostRec, phiResRec, d1, 1), true);
      ddView.setInt32(96, enManifest.alignLayerIdx, true);

      const embRec = recs[tIdx['dec.emb']];
      const nEmbRows = embRec.shape[0];
      const pEmbP = alloc(nEmbRows * 256);
      const pEmbN = alloc(nEmbRows * 8);
      new Uint8Array(this.buf, pEmbP, nEmbRows * 256).set(cactBytes.subarray(embRec.toff, embRec.toff + nEmbRows * 256));
      new Uint8Array(this.buf, pEmbN, nEmbRows * 8).set(cactBytes.subarray(embRec.toff + nEmbRows * 256, embRec.toff + nEmbRows * 264));

      this.vocabMap = null;
      this.vocabNOrig = enManifest.vocabSize;
      this.vocabSize = enManifest.vocabSize;
      const lmP = packCqAsHadaU7(embRec, null, 0, this.vocabNOrig);
      this.vEff = lmP.Npad;

      ddView.setInt32(32, writeF32(readFp16AsF32(recs[tIdx['dec.final_norm']], true)), true);
      ddView.setInt32(36, p1, true); ddView.setInt32(40, p2, true);
      ddView.setInt32(44, pRopeCos, true); ddView.setInt32(48, pRopeSin, true);
      ddView.setInt32(52, pEmbP, true); ddView.setInt32(56, pEmbN, true);
      ddView.setInt32(60, lmP.pW, true); ddView.setInt32(64, lmP.pN, true); ddView.setInt32(68, this.vEff, true);
      ddView.setInt32(72, pCb2, true); ddView.setInt32(76, pCb4, true);
    } else {
      const crossLayerRecs: number[] = [];
      for (let l = 0; l < 8; l++) {
        const b = 238 + l * 10;
        crossLayerRecs.push(b);
        const cd = alloc(32);
        const cdv = new DataView(this.buf, cd, 32);
        const ckvP = packConcatHadaU7([{ rec: recs[b + 2] }, { rec: recs[b + 3] }]);
        cdv.setInt32(0, ckvP.pW, true); cdv.setInt32(4, ckvP.pN, true);
        cdv.setInt32(16, writeF32(readFp16AsF32(recs[b + 7], true)), true);
        edView.setInt32(60 + l * 4, cd, true);
      }

      const decAPre = readFp16AsF32(recs[217]);
      const decAPost = readFp16AsF32(recs[218]);
      const decARes = readFp16AsF32(recs[219]);
      const decBPre = readFp16AsF32(recs[220]);
      const decBPost = readFp16AsF32(recs[221]);
      const decBRes = readFp16AsF32(recs[222]);

      for (let l = 0; l < 8; l++) {
        const b = 1 + l * 27;
        const cb0 = crossLayerRecs[l];
        const ld = alloc(160);
        const ldv = new DataView(this.buf, ld, 160);
        const qkvgP = packConcatHadaU7([
          { rec: recs[b + 1] }, { rec: recs[b + 2] }, { rec: recs[b + 3] }, { rec: recs[b + 9] },
        ]);
        const oP = packCqAsHadaU7(recs[b + 10]);
        const cqgP = packConcatHadaU7([{ rec: recs[cb0 + 1] }, { rec: recs[cb0 + 4] }]);
        const coP = packCqAsHadaU7(recs[cb0 + 5]);
        const mhcPtr = packMhcLayer(decAPre, decAPost, decARes, decBPre, decBPost, decBRes, recs[223], recs[224], recs[225], l, l);

        const qHist = alloc(MAX_BEAMS * MAX_SEQ * 384 * 4);
        const kHist = alloc(MAX_BEAMS * MAX_SEQ * 96 * 4);
        const vHist = alloc(MAX_BEAMS * MAX_SEQ * 128 * 4);
        const selfKc = alloc(MAX_BEAMS * MAX_SEQ * 96 * 4);
        const selfVc = alloc(MAX_BEAMS * MAX_SEQ * 128 * 4);

        ldv.setInt32(0, writeF32(readFp16AsF32(recs[b + 0], true)), true);
        ldv.setInt32(4, qkvgP.pW, true); ldv.setInt32(8, qkvgP.pN, true);
        ldv.setInt32(28, writeF32(readFp16AsF32(recs[b + 4])), true);
        ldv.setInt32(32, writeF32(readFp16AsF32(recs[b + 5])), true);
        ldv.setInt32(36, writeF32(readFp16AsF32(recs[b + 6])), true);
        ldv.setInt32(40, writeF32(readFp16AsF32(recs[b + 7], true)), true);
        ldv.setInt32(44, writeF32(readFp16AsF32(recs[b + 8], true)), true);
        ldv.setInt32(56, oP.pW, true); ldv.setInt32(60, oP.pN, true);
        ldv.setInt32(64, writeF32(readFp16AsF32(recs[b + 11], true)), true);
        ldv.setFloat32(68, sigmoid(readFp16AsF32(recs[b + 12])[0]), true);
        ldv.setInt32(72, writeF32(readFp16AsF32(recs[cb0 + 0], true)), true);
        ldv.setInt32(76, cqgP.pW, true); ldv.setInt32(80, cqgP.pN, true);
        ldv.setInt32(84, writeF32(readFp16AsF32(recs[cb0 + 6], true)), true);
        ldv.setInt32(96, coP.pW, true); ldv.setInt32(100, coP.pN, true);
        ldv.setInt32(104, writeF32(readFp16AsF32(recs[cb0 + 8], true)), true);
        ldv.setFloat32(108, sigmoid(readFp16AsF32(recs[cb0 + 9])[0]), true);
        ldv.setInt32(112, writeF32(readFp16AsF32(recs[b + 13], true)), true);
        ldv.setInt32(116, packHadaMLP(b + 14), true);
        ldv.setInt32(120, mhcPtr, true);
        ldv.setInt32(124, qHist, true); ldv.setInt32(128, kHist, true); ldv.setInt32(132, vHist, true);
        ldv.setInt32(136, selfKc, true); ldv.setInt32(140, selfVc, true);
        ldv.setInt32(144, l === 3 ? 0 : l === 7 ? 1 : -1, true);
        ddView.setInt32(l * 4, ld, true);
      }
      ddView.setInt32(88, packMhcLayer(decAPre, decAPost, decARes, decBPre, decBPost, decBRes, recs[223], recs[224], recs[225], 0, 0), true);
      ddView.setInt32(92, packMhcLayer(decAPre, decAPost, decARes, decBPre, decBPost, decBRes, recs[223], recs[224], recs[225], 7, 1), true);
      ddView.setInt32(96, 4, true); // AlignAtt layer = 4 (L4H4)
      ddView.setInt32(80, packEngram(recs[228], recs[229], recs[230], recs[231]), true);
      ddView.setInt32(84, packEngram(recs[232], recs[233], recs[234], recs[235]), true);

      const embRec = recs[0];
      const pEmbP = alloc(8199 * 256);
      const pEmbN = alloc(8199 * 8);
      new Uint8Array(this.buf, pEmbP, 8199 * 256).set(cactBytes.subarray(embRec.toff, embRec.toff + 8199 * 256));
      new Uint8Array(this.buf, pEmbN, 8199 * 8).set(cactBytes.subarray(embRec.toff + 8199 * 256, embRec.toff + 8199 * 264));

      const keepIds = options.englishVocabFilter === 'conservative' ? buildEnglishVocabIds(tokenizer) : null;
      this.vocabMap = keepIds ? Int32Array.from(keepIds) : null;
      this.vocabNOrig = keepIds ? keepIds.length : 8192;
      this.vocabSize = this.vocabNOrig;
      const lmP = packCqAsHadaU7(embRec, this.vocabMap, 0, this.vocabNOrig);
      this.vEff = lmP.Npad;

      ddView.setInt32(32, writeF32(readFp16AsF32(recs[236], true)), true);
      ddView.setInt32(36, p1, true); ddView.setInt32(40, p2, true);
      ddView.setInt32(44, pRopeCos, true); ddView.setInt32(48, pRopeSin, true);
      ddView.setInt32(52, pEmbP, true); ddView.setInt32(56, pEmbN, true);
      ddView.setInt32(60, lmP.pW, true); ddView.setInt32(64, lmP.pN, true); ddView.setInt32(68, this.vEff, true);
      ddView.setInt32(72, pCb2, true); ddView.setInt32(76, pCb4, true);
    }

    // 6. Workspaces (aliased 39 MB stem/encoder arena + compact Layer-4 xattn buffer!)
    this.pPcm = alloc(30 * WHISTLE_SAMPLE_RATE * 4);
    this.pMel = alloc(3008 * 80 * 4);
    this.pStemOut = alloc(MAX_T_ENC * 512 * 4);
    this.pEncOut = alloc(MAX_T_ENC * 512 * 4);
    this.pWs = alloc(96);
    const wsI32 = new Int32Array(this.buf, this.pWs, 24);
    const arenaStart = ptr;
    this.pStemA = arenaStart;
    this.pStemB = align64(this.pStemA + 1504 * 40 * 128 * 4);
    const stemEnd = align64(this.pStemB + 760 * 20 * 128 * 4);

    ptr = arenaStart;
    this.pCkAll = alloc(this.decLayers * MAX_T_ENC * 384 * 4);
    this.pCvAll = alloc(this.decLayers * MAX_T_ENC * 512 * 4);
    wsI32[0] = alloc(MAX_T_ENC * 4 * 512 * 4);
    wsI32[1] = alloc(MAX_T_ENC * 512 * 4);
    wsI32[2] = alloc(MAX_T_ENC * 512 * 4);
    wsI32[3] = alloc(MAX_T_ENC * 512 * 4);
    wsI32[4] = alloc(MAX_T_ENC * 384 * 4);
    wsI32[5] = alloc(MAX_T_ENC * 96 * 4);
    wsI32[6] = alloc(MAX_T_ENC * 128 * 4);
    wsI32[7] = alloc(MAX_T_ENC * 1024 * 4);
    wsI32[8] = alloc(MAX_T_ENC * 2048 * 4);
    wsI32[9] = alloc(MAX_T_ENC * 24 * 4);
    wsI32[10] = alloc(MAX_T_ENC * 4 * 4);
    wsI32[11] = alloc(MAX_T_ENC * 16 * 4);
    const encWsEnd = ptr;
    ptr = Math.max(stemEnd, encWsEnd);

    wsI32[12] = alloc(16 * 16384);
    wsI32[13] = alloc(16384 * 128);
    wsI32[14] = alloc(16384 * 4);
    wsI32[15] = alloc(16384 * 4);
    wsI32[16] = alloc(16 * 512 * 4);
    wsI32[17] = alloc(16 * 512 * 4);
    wsI32[18] = alloc(16 * 512 * 4);
    wsI32[19] = alloc(16 * 512 * 4);
    this.pScratch = wsI32[12];
    this.pXq = wsI32[13];
    this.pSx = wsI32[14];
    this.pSumx = wsI32[15];

    this.pTokens = alloc(MAX_BEAMS * MAX_SEQ * 4);
    this.pBeamSlots = alloc(64);
    this.pTopIds = alloc(64);
    this.pTopLps = alloc(64);
    this.topIdsView = new Int32Array(this.buf, this.pTopIds, 16);
    this.topLpsView = new Float32Array(this.buf, this.pTopLps, 16);
    this.pLogits = alloc(16 * Math.max(256, this.vEff + 16) * 4);
    // Compact alignment-layer cross-attention buffer: [J<=16, 8 heads, T_enc<=384] * 4 = 196 KB!
    this.pXattn = alloc(16 * 8 * MAX_T_ENC * 4);
    this.pLayers8 = writeI32(Int32Array.from({ length: this.decLayers }, (_, i) => i));
    this.pLayers2 = writeI32(new Int32Array(enManifest ? enManifest.draftLayers : [0, 7]));

    if (ptr > this.buf.byteLength) {
      throw new Error(`WASM linear memory overflow: need ${Math.ceil(ptr / 65536)} pages, have ${this.buf.byteLength / 65536}`);
    }
    this.totalMemBytes = ptr;
    this.loadMs = performance.now() - t0;
  }

  /**
   * Async factory that fetches WASM + `.cact` model weights, auto-selects MT vs ST WASM,
   * instantiates the engine, and starts its worker pool (when `threads > 1`).
   */
  static async create(options: WhistleLoadOptions): Promise<WhistleEngine> {
    const caps = detectCapabilities();
    const desiredThreads = options.threads ?? caps.recommendedThreads;
    const useMt = caps.sharedArrayBuffer && desiredThreads > 1 && !options.wasmBytes;

    let wasmBytes = options.wasmBytes;
    if (!wasmBytes) {
      const url = useMt
        ? (options.wasmMtUrl ?? './wasm/whistle_mt.wasm')
        : (options.wasmStUrl ?? options.wasmMtUrl ?? './wasm/whistle_st.wasm');
      wasmBytes = await fetchWithProgress(url, 'wasm', options.onProgress);
    }

    let modelBytes = options.modelBytes;
    if (!modelBytes) {
      if (!options.modelUrl) throw new Error('WhistleEngine.create requires `modelUrl` or `modelBytes`');
      modelBytes = await fetchWithProgress(options.modelUrl, 'model', options.onProgress);
    }

    options.onProgress?.({ phase: 'init', loaded: 0, total: 1 });
    const engine = new WhistleEngine(wasmBytes, modelBytes, {
      threads: desiredThreads,
      englishVocabFilter: options.englishVocabFilter,
    });
    await engine.startWorkers();
    options.onProgress?.({ phase: 'init', loaded: 1, total: 1 });
    return engine;
  }

  /** Start the multi-threaded WASM helper worker pool (`threads - 1` spin-workers). Safe to call multiple times. */
  async startWorkers(): Promise<void> {
    if (this.workersStarted || this.threads <= 1 || !this.sharedMemory) return;
    this.workersStarted = true;
    const nHelpers = this.threads - 1;

    if (isNodeRuntime()) {
      const modName = 'node:worker_threads';
      const wt = (await import(/* @vite-ignore */ modName)) as typeof import('node:worker_threads');
      const readyPromises: Array<Promise<void>> = [];
      for (let tid = 1; tid <= nHelpers; tid++) {
        const w = new wt.Worker(NODE_POOL_WORKER_CODE, {
          eval: true,
          workerData: {
            wasmBytes: this.wasmBytes,
            memory: this.mem,
            ctrl: this.pCtrl,
            tid,
          },
        });
        readyPromises.push(
          new Promise<void>((resolve, reject) => {
            w.once('message', () => resolve());
            w.once('error', reject);
          }),
        );
        this.poolWorkers.push({
          terminate: () => new Promise<void>((resolve) => {
            w.once('exit', () => resolve());
            setTimeout(() => { void w.terminate().then(() => resolve()); }, 200);
          }),
        });
      }
      await Promise.all(readyPromises);
      // Give workers a moment to enter the spin loop after posting 'ready'
      await new Promise((r) => setTimeout(r, 10));
      return;
    }

    // Browser Web Worker pool (works both from Main Thread and nested inside a Dedicated Worker!)
    const blob = new Blob([BROWSER_POOL_WORKER_CODE], { type: 'text/javascript' });
    const blobUrl = URL.createObjectURL(blob);
    const readyPromises: Array<Promise<void>> = [];
    try {
      for (let tid = 1; tid <= nHelpers; tid++) {
        const w = new Worker(blobUrl);
        readyPromises.push(
          new Promise<void>((resolve, reject) => {
            w.onmessage = () => resolve();
            w.onerror = (err) => reject(err);
          }),
        );
        w.postMessage({
          wasmBytes: this.wasmBytes,
          memory: this.mem,
          ctrl: this.pCtrl,
          tid,
        });
        this.poolWorkers.push({
          terminate: async () => { w.terminate(); },
        });
      }
      await Promise.all(readyPromises);
      await new Promise((r) => setTimeout(r, 5));
    } finally {
      URL.revokeObjectURL(blobUrl);
    }
  }

  /** Shut down worker threads and release resources. */
  async dispose(): Promise<void> {
    if (this.disposed) return;
    this.disposed = true;
    if (this.poolWorkers.length > 0 && this.sharedMemory) {
      Atomics.store(this.ctrlI32, 0, -1);
      await Promise.all(this.poolWorkers.map((w) => w.terminate()));
      this.poolWorkers = [];
    }
    this.workersStarted = false;
  }

  private get activeCtrl(): number {
    return this.workersStarted && this.threads > 1 && this.sharedMemory ? this.pCtrl : 0;
  }

  /** Run the log-mel frontend + Conv2D stem + 8-layer Conformer encoder on 16 kHz mono Float32 PCM (<= 30s). */
  encode(pcm: Float32Array, options: { decLayers?: number; applyGain?: boolean } = {}): EncodeStats {
    const decLayers = options.decLayers ?? this.decLayers;
    const applyGain = options.applyGain ?? true;
    const n = Math.min(pcm.length, 30 * WHISTLE_SAMPLE_RATE);
    const slice = n === pcm.length ? pcm : pcm.subarray(0, n);
    new Float32Array(this.buf, this.pPcm, n).set(slice);
    const gain = applyGain ? computeWhistleGain(slice) : 1.0;
    const ctrl = this.activeCtrl;

    const t0 = performance.now();
    const melFrames = this.E.compute_log_mel(ctrl, this.pPcm, n, gain, this.pFbSparse, this.pFftTab, this.pMel, this.pScratch);
    const t1 = performance.now();
    const encoderFrames = this.E.run_stem(ctrl, this.pMel, melFrames, this.pStemDesc, this.pStemOut, this.pStemA, this.pStemB, this.pScratch, this.pXq, this.pSx, this.pSumx);
    const t2 = performance.now();
    this.E.run_encoder(ctrl, this.pStemOut, encoderFrames, this.pEncDesc, this.pWs, this.pEncOut, this.pCkAll, this.pCvAll, decLayers);
    const t3 = performance.now();
    return {
      melFrames,
      encoderFrames,
      melMs: t1 - t0,
      stemMs: t2 - t1,
      encoderMs: t3 - t2,
      totalMs: t3 - t0,
    };
  }

  private argmax(logitsPtr: number): number {
    const idx = this.E.argmax_f32(logitsPtr, this.vocabNOrig);
    return this.vocabMap ? this.vocabMap[idx] : idx;
  }

  private logSoftmaxTopK(logitsPtr: number, K: number): { items: Array<{ id: number; lp: number }>; top1Prob: number } {
    const top1Prob = this.E.logsoftmax_topk(logitsPtr, this.vocabNOrig, K, this.pTopIds, this.pTopLps);
    const items = new Array<{ id: number; lp: number }>(K);
    const vm = this.vocabMap;
    for (let i = 0; i < K; i++) {
      const rawId = this.topIdsView[i];
      items[i] = { id: vm ? vm[rawId] : rawId, lp: this.topLpsView[i] };
    }
    return { items, top1Prob };
  }

  /** Extract argmax encoder frame from Layer-4 Head-4 (`L4H4`) cross-attention capture (head index 4 of Layer 4). */
  private extractL4H4Frame(j: number, J: number, tEnc: number): number {
    const xv = new Float32Array(this.buf, this.pXattn, J * 8 * tEnc);
    const off = (j * 8 + 4) * tEnc; // Head 4 of Layer 4 (100% monotonic, R2=0.985, 77% peak, 0.2% sink!)
    let bestT = 0;
    let bestV = -1;
    for (let t = 0; t < tEnc; t++) {
      const v = xv[off + t];
      if (v > bestV) {
        bestV = v;
        bestT = t;
      }
    }
    return bestT;
  }

  private buildWords(ids: readonly number[], tokenFrames: readonly number[]): WordTimestamp[] {
    return this.tokenizer.splitWordSpans(ids, tokenFrames).map((sp) => ({
      text: sp.text,
      startSec: +(sp.startFrame * 0.08).toFixed(3),
      endSec: +((sp.endFrame + 1) * 0.08).toFixed(3),
      startTokenIndex: sp.startIdx,
      endTokenIndex: sp.endIdx,
    }));
  }

  /**
   * Whole-audio transcription on 16 kHz mono Float32 PCM (<= 30 s per clip).
   * Supports `'hybrid'` (default, 4.21% WER @ 259x RT), `'beam'`, `'speculative'`, and `'greedy'`.
   */
  transcribe(pcm: Float32Array, options: TranscribeOptions = {}): TranscribeResult {
    const mode: DecodeMode = options.mode ?? 'hybrid';
    const language = options.language ?? 'en';
    const langIdx = WHISTLE_LANGS.indexOf(language as (typeof WHISTLE_LANGS)[number]);
    const langId = this.modelFormat === 'english-v2'
      ? this.langEnId
      : LANG_TOKEN_BASE + (langIdx >= 0 ? langIdx : 0);
    const applyGain = options.applyGain ?? true;
    const wantAlign = Boolean(options.timestamps);
    const onToken = options.onToken;

    const audioDurationSec = Math.min(pcm.length, 30 * WHISTLE_SAMPLE_RATE) / WHISTLE_SAMPLE_RATE;
    const t0 = performance.now();
    const enc = this.encode(pcm, { decLayers: this.decLayers, applyGain });

    if (mode === 'greedy') {
      return this.decodeGreedy(t0, audioDurationSec, enc, langId, options.prefixIds ?? [], wantAlign, onToken);
    }
    if (mode === 'speculative') {
      return this.decodeSpeculative(
        t0, audioDurationSec, enc, langId, options.speculativeK ?? 6, options.prefixIds ?? [], wantAlign, onToken,
      );
    }
    if (mode === 'beam') {
      return this.decodeHybrid(t0, audioDurationSec, enc, langId, {
        mode: 'beam',
        beamSize: options.beamSize ?? 5,
        probThresh: 1.01, // stay in full batched multi-beam search on every step!
        collapseMargin: 1e9,
        collapseStreak: 0,
        specK: 1,
        lenAlpha: options.lengthAlpha ?? 0.6,
        prefixIds: options.prefixIds ?? [],
        wantAlign,
        onToken,
      });
    }

    // Default: V4 Hybrid 2L->8L Speculative + Batched Beam Search (4.21% WER, 259x RT!)
    return this.decodeHybrid(t0, audioDurationSec, enc, langId, {
      mode: 'hybrid',
      beamSize: options.beamSize ?? 4,
      probThresh: options.probThresh ?? 0.80,
      collapseMargin: options.collapseMargin ?? 2.0,
      collapseStreak: options.collapseStreak ?? 2,
      specK: options.speculativeK ?? 6,
      lenAlpha: options.lengthAlpha ?? 0.6,
      prefixIds: options.prefixIds ?? [],
      wantAlign,
      onToken,
    });
  }

  private emitToken(onToken: ((ev: TokenEvent) => void) | undefined, ids: number[], tokenId: number, t0: number): void {
    if (!onToken) return;
    onToken({
      tokenId,
      piece: this.tokenizer.decodePiece(tokenId),
      text: this.tokenizer.decode(ids),
      index: ids.length - 1,
      elapsedMs: performance.now() - t0,
    });
  }

  private decodeGreedy(
    t0: number,
    audioDurationSec: number,
    enc: EncodeStats,
    langId: number,
    prefixIds: readonly number[],
    wantAlign: boolean,
    onToken?: (ev: TokenEvent) => void,
  ): TranscribeResult {
    const tok0 = new Int32Array(this.buf, this.pTokens, MAX_SEQ);
    const bSlots = new Int32Array(this.buf, this.pBeamSlots, 8);
    const ctrl = this.activeCtrl;
    const maxTok = Math.min(MAX_SEQ - 3, 16 + Math.ceil(enc.melFrames / 100) * 12);
    const P = Math.min(prefixIds.length, Math.max(0, maxTok - 4));
    const prefillLen = 2 + P;
    const xattnPtr = wantAlign ? this.pXattn : 0;
    const frames = wantAlign ? new Float32Array(MAX_SEQ) : null;

    tok0[0] = TOKEN_BOS;
    tok0[1] = langId;
    for (let i = 0; i < P; i++) tok0[2 + i] = prefixIds[i];
    bSlots[0] = 0;

    const tDec0 = performance.now();
    for (let p = 0; p < prefillLen; ) {
      const chunk = Math.min(16, prefillLen - p);
      const isLast = p + chunk >= prefillLen;
      this.E.run_decoder_step(
        ctrl, this.pTokens, this.pBeamSlots, 0, p, chunk, enc.encoderFrames,
        this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers8, this.decLayers, 0,
        isLast ? this.pLogits : 0, xattnPtr, isLast ? 2 : 0,
      );
      if (frames) {
        for (let j = 0; j < chunk; j++) frames[p + j] = this.extractL4H4Frame(j, chunk, enc.encoderFrames);
      }
      p += chunk;
    }

    let nextTok = this.argmax(this.pLogits);
    const ttftMs = performance.now() - t0;
    const ids = P > 0 ? Array.from(prefixIds.slice(0, P)) : [];
    let pos = prefillLen;

    while (nextTok !== TOKEN_EOS && ids.length < maxTok) {
      ids.push(nextTok);
      this.emitToken(onToken, ids, nextTok, t0);
      tok0[pos] = nextTok;
      this.E.run_decoder_step(
        ctrl, this.pTokens, this.pBeamSlots, 0, pos, 1, enc.encoderFrames,
        this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers8, this.decLayers, 0,
        this.pLogits, xattnPtr, 1,
      );
      if (frames) frames[pos] = this.extractL4H4Frame(0, 1, enc.encoderFrames);
      nextTok = this.argmax(this.pLogits);
      pos++;
    }

    const decMs = performance.now() - tDec0;
    const totalMs = performance.now() - t0;
    const tokenFrames = frames ? Array.from(frames.subarray(1, 1 + ids.length)) : undefined;
    return {
      text: this.tokenizer.decode(ids),
      tokenIds: ids,
      tokenFrames,
      words: tokenFrames ? this.buildWords(ids, tokenFrames) : undefined,
      ttftMs,
      decodeMs: decMs,
      totalMs,
      audioDurationSec,
      realtimeFactor: totalMs > 0 ? (audioDurationSec * 1000) / totalMs : 0,
      tokensPerSec: decMs > 0 ? (ids.length + 1) / (decMs / 1000) : 0,
      encode: enc,
      mode: 'greedy',
    };
  }

  private decodeSpeculative(
    t0: number,
    audioDurationSec: number,
    enc: EncodeStats,
    langId: number,
    K: number,
    prefixIds: readonly number[],
    wantAlign: boolean,
    onToken?: (ev: TokenEvent) => void,
  ): TranscribeResult {
    const tok8 = new Int32Array(this.buf, this.pTokens, MAX_SEQ);
    const tok2 = new Int32Array(this.buf, this.pTokens + 5 * 1280, MAX_SEQ);
    const bSlots = new Int32Array(this.buf, this.pBeamSlots, 8);
    const ctrl = this.activeCtrl;
    const maxTok = Math.min(MAX_SEQ - K - 3, 16 + Math.ceil(enc.melFrames / 100) * 12);
    const P = Math.min(prefixIds.length, Math.max(0, maxTok - 4));
    const prefillLen = 2 + P;
    const xattnPtr = wantAlign ? this.pXattn : 0;
    const frames = wantAlign ? new Float32Array(MAX_SEQ) : null;

    tok8[0] = TOKEN_BOS; tok8[1] = langId;
    tok2[0] = TOKEN_BOS; tok2[1] = langId;
    for (let i = 0; i < P; i++) {
      tok8[2 + i] = prefixIds[i];
      tok2[2 + i] = prefixIds[i];
    }

    const tDec0 = performance.now();
    bSlots[0] = 0;
    for (let p = 0; p < prefillLen; ) {
      const chunk = Math.min(16, prefillLen - p);
      const isLast = p + chunk >= prefillLen;
      this.E.run_decoder_step(
        ctrl, this.pTokens, this.pBeamSlots, 0, p, chunk, enc.encoderFrames,
        this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers8, this.decLayers, 0,
        isLast ? this.pLogits : 0, xattnPtr, isLast ? 2 : 0,
      );
      if (frames) {
        for (let j = 0; j < chunk; j++) frames[p + j] = this.extractL4H4Frame(j, chunk, enc.encoderFrames);
      }
      p += chunk;
    }
    let curTok = this.argmax(this.pLogits);
    const ttftMs = performance.now() - t0;

    bSlots[0] = 5;
    for (let p = 0; p < prefillLen; ) {
      const chunk = Math.min(16, prefillLen - p);
      this.E.run_decoder_step(
        ctrl, this.pTokens, this.pBeamSlots, 0, p, chunk, enc.encoderFrames,
        this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers2, 2, 1, 0, 0, 0,
      );
      p += chunk;
    }

    const ids = P > 0 ? Array.from(prefixIds.slice(0, P)) : [];
    let pos = prefillLen;

    while (curTok !== TOKEN_EOS && ids.length < maxTok) {
      ids.push(curTok);
      this.emitToken(onToken, ids, curTok, t0);
      const drafted: number[] = [];
      let dTok = curTok;
      bSlots[0] = 5;
      for (let k = 0; k < K && ids.length + k < maxTok; k++) {
        tok2[pos + k] = dTok;
        this.E.run_decoder_step(
          ctrl, this.pTokens, this.pBeamSlots, 1, pos + k, 1, enc.encoderFrames,
          this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers2, 2, 1, this.pLogits, 0, 1,
        );
        dTok = this.argmax(this.pLogits);
        drafted.push(dTok);
        if (dTok === TOKEN_EOS) break;
      }

      bSlots[0] = 0;
      tok8[pos] = curTok;
      for (let k = 0; k < drafted.length; k++) tok8[pos + 1 + k] = drafted[k];
      const J = 1 + drafted.length;
      this.E.run_decoder_step(
        ctrl, this.pTokens, this.pBeamSlots, 0, pos, J, enc.encoderFrames,
        this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers8, this.decLayers, 0, this.pLogits, xattnPtr, 1,
      );
      if (frames) {
        for (let k = 0; k < J; k++) frames[pos + k] = this.extractL4H4Frame(k, J, enc.encoderFrames);
      }

      let acc = 0;
      let nextTok = this.argmax(this.pLogits);
      for (let k = 0; k < drafted.length; k++) {
        if (nextTok === drafted[k]) {
          acc++;
          if (nextTok === TOKEN_EOS) { curTok = TOKEN_EOS; break; }
          ids.push(nextTok);
          this.emitToken(onToken, ids, nextTok, t0);
          nextTok = this.argmax(this.pLogits + (k + 1) * this.vEff * 4);
        } else {
          break;
        }
      }
      if (curTok !== TOKEN_EOS) curTok = nextTok;
      pos += 1 + acc;
    }

    const decMs = performance.now() - tDec0;
    const totalMs = performance.now() - t0;
    const tokenFrames = frames ? Array.from(frames.subarray(1, 1 + ids.length)) : undefined;
    return {
      text: this.tokenizer.decode(ids),
      tokenIds: ids,
      tokenFrames,
      words: tokenFrames ? this.buildWords(ids, tokenFrames) : undefined,
      ttftMs,
      decodeMs: decMs,
      totalMs,
      audioDurationSec,
      realtimeFactor: totalMs > 0 ? (audioDurationSec * 1000) / totalMs : 0,
      tokensPerSec: decMs > 0 ? (ids.length + 1) / (decMs / 1000) : 0,
      encode: enc,
      mode: 'speculative',
    };
  }

  private decodeHybrid(
    t0: number,
    audioDurationSec: number,
    enc: EncodeStats,
    langId: number,
    cfg: {
      mode: DecodeMode;
      beamSize: number;
      probThresh: number;
      collapseMargin: number;
      collapseStreak: number;
      specK: number;
      lenAlpha: number;
      prefixIds: readonly number[];
      wantAlign: boolean;
      onToken?: (ev: TokenEvent) => void;
    },
  ): TranscribeResult {
    const { beamSize, probThresh, collapseMargin, collapseStreak, specK, lenAlpha, prefixIds, wantAlign, onToken } = cfg;
    const bSlots = new Int32Array(this.buf, this.pBeamSlots, 8);
    const tok0 = new Int32Array(this.buf, this.pTokens, MAX_SEQ);
    const tok2 = new Int32Array(this.buf, this.pTokens + 5 * 1280, MAX_SEQ);
    const ctrl = this.activeCtrl;
    const maxTok = Math.min(MAX_SEQ - specK - 3, 16 + Math.ceil(enc.melFrames / 100) * 12);
    const normScore = (b: { score: number; ids: number[] }) => b.score / Math.pow((5 + b.ids.length) / 6, lenAlpha);
    const xattnPtr = wantAlign ? this.pXattn : 0;
    const slotFrames = wantAlign ? Array.from({ length: MAX_BEAMS }, () => new Float32Array(MAX_SEQ)) : null;
    const copySlot = (src: number, dst: number, len: number) => {
      this.E.copy_beam_slot(this.pDecDesc, this.pTokens, src, dst, len, this.decLayers);
      if (slotFrames && src !== dst) slotFrames[dst].set(slotFrames[src].subarray(0, len));
    };

    const tDec0 = performance.now();
    const P = Math.min(prefixIds.length, Math.max(0, maxTok - 4));
    const prefillLen = 2 + P;
    tok0[0] = TOKEN_BOS; tok0[1] = langId;
    tok2[0] = TOKEN_BOS; tok2[1] = langId;
    for (let i = 0; i < P; i++) {
      tok0[2 + i] = prefixIds[i];
      tok2[2 + i] = prefixIds[i];
    }

    bSlots[0] = 0;
    for (let p = 0; p < prefillLen; ) {
      const chunk = Math.min(16, prefillLen - p);
      const isLast = p + chunk >= prefillLen;
      this.E.run_decoder_step(
        ctrl, this.pTokens, this.pBeamSlots, 0, p, chunk, enc.encoderFrames,
        this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers8, this.decLayers, 0,
        isLast ? this.pLogits : 0, xattnPtr, isLast ? 2 : 0,
      );
      if (slotFrames) {
        for (let j = 0; j < chunk; j++) slotFrames[0][p + j] = this.extractL4H4Frame(j, chunk, enc.encoderFrames);
      }
      p += chunk;
    }
    const initTop = this.logSoftmaxTopK(this.pLogits, beamSize);
    const ttftMs = performance.now() - t0;

    // Only prefill 2L draft when hybrid speculative path can actually trigger
    const useDraft2L = this.draftEnabled && probThresh <= 1.0;
    let draftSyncedPos = prefillLen;
    if (useDraft2L) {
      bSlots[0] = 5;
      for (let p = 0; p < prefillLen; ) {
        const chunk = Math.min(16, prefillLen - p);
        this.E.run_decoder_step(
          ctrl, this.pTokens, this.pBeamSlots, 0, p, chunk, enc.encoderFrames,
          this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers2, 2, 1, 0, 0, 0,
        );
        p += chunk;
      }
    }

    const syncDraft2L = (srcSlot: number, upToPos: number) => {
      const srcTok = new Int32Array(this.buf, this.pTokens + srcSlot * 1280, MAX_SEQ);
      let firstDiff = prefillLen;
      while (firstDiff < draftSyncedPos && firstDiff < upToPos && tok2[firstDiff] === srcTok[firstDiff]) firstDiff++;
      if (firstDiff >= upToPos) { draftSyncedPos = upToPos; return; }
      for (let p = firstDiff; p < upToPos; p++) tok2[p] = srcTok[p];
      bSlots[0] = 5;
      let p = firstDiff;
      while (p < upToPos) {
        const chunk = Math.min(16, upToPos - p);
        this.E.run_decoder_step(
          ctrl, this.pTokens, this.pBeamSlots, 0, p, chunk, enc.encoderFrames,
          this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers2, 2, 1, 0, 0, 0,
        );
        p += chunk;
      }
      draftSyncedPos = upToPos;
    };

    const baseIds = P > 0 ? Array.from(prefixIds.slice(0, P)) : [];
    const snapshotFrames = (slot: number, nIds: number) =>
      slotFrames ? Array.from(slotFrames[slot].subarray(1, 1 + nIds)) : undefined;

    let active: Array<{ slot: number; ids: number[]; score: number }> = [];
    const finished: Array<{ ids: number[]; score: number; frames?: number[] }> = [];

    const initConf = initTop.top1Prob >= probThresh;
    const initK = initConf ? 1 : Math.min(beamSize, initTop.items.length);
    for (let k = 0; k < initK; k++) {
      const t = initTop.items[k];
      if (t.id === TOKEN_EOS) {
        finished.push({ ids: [...baseIds], score: t.lp, frames: snapshotFrames(0, baseIds.length) });
        continue;
      }
      const slot = active.length;
      if (slot > 0) copySlot(0, slot, prefillLen);
      new Int32Array(this.buf, this.pTokens + slot * 1280, MAX_SEQ)[prefillLen] = t.id;
      const nextIds = [...baseIds, t.id];
      active.push({ slot, ids: nextIds, score: t.lp });
      if (k === 0) this.emitToken(onToken, nextIds, t.id, t0);
    }

    let pos = prefillLen;
    let beamConfStreak = 0;

    while (active.length > 0 && pos < maxTok + 2) {
      if (active.length === 1 && useDraft2L) {
        beamConfStreak = 0;
        const b = active[0];
        if (b.slot !== 0) {
          copySlot(b.slot, 0, pos + 1);
          b.slot = 0;
        }
        syncDraft2L(0, pos);
        const curTok = tok0[pos];
        const drafted: number[] = [];
        let dTok = curTok;
        bSlots[0] = 5;
        for (let k = 0; k < specK && pos + k < maxTok + 1; k++) {
          tok2[pos + k] = dTok;
          this.E.run_decoder_step(
            ctrl, this.pTokens, this.pBeamSlots, 1, pos + k, 1, enc.encoderFrames,
            this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers2, 2, 1, this.pLogits, 0, 1,
          );
          dTok = this.argmax(this.pLogits);
          drafted.push(dTok);
          if (dTok === TOKEN_EOS) break;
        }
        draftSyncedPos = pos + drafted.length;
        bSlots[0] = 0;
        tok0[pos] = curTok;
        for (let k = 0; k < drafted.length; k++) tok0[pos + 1 + k] = drafted[k];
        const J = 1 + drafted.length;
        this.E.run_decoder_step(
          ctrl, this.pTokens, this.pBeamSlots, 0, pos, J, enc.encoderFrames,
          this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers8, this.decLayers, 0, this.pLogits, xattnPtr, 1,
        );
        if (slotFrames) {
          for (let k = 0; k < J; k++) slotFrames[0][pos + k] = this.extractL4H4Frame(k, J, enc.encoderFrames);
        }

        let branched = false;
        for (let k = 0; k < J; k++) {
          const top = this.logSoftmaxTopK(this.pLogits + k * this.vEff * 4, beamSize);
          if (top.top1Prob < probThresh) {
            const curPos = pos + k;
            const cands: Array<{ ids: number[]; score: number; tok: number }> = [];
            for (const t of top.items) {
              const sc = b.score + t.lp;
              if (t.id === TOKEN_EOS) {
                finished.push({ ids: [...b.ids], score: sc, frames: snapshotFrames(0, b.ids.length) });
              } else {
                cands.push({ ids: [...b.ids, t.id], score: sc, tok: t.id });
              }
            }
            cands.sort((a, b2) => normScore(b2) - normScore(a));
            const kept = cands.slice(0, beamSize);
            active = kept.map((c, i) => {
              if (i > 0) copySlot(0, i, curPos + 1);
              new Int32Array(this.buf, this.pTokens + i * 1280, MAX_SEQ)[curPos + 1] = c.tok;
              return { slot: i, ids: c.ids, score: c.score };
            });
            if (active.length > 0) this.emitToken(onToken, active[0].ids, kept[0].tok, t0);
            pos = curPos + 1;
            draftSyncedPos = Math.min(draftSyncedPos, curPos + 1);
            branched = true;
            break;
          }
          const tok = top.items[0].id;
          b.score += top.items[0].lp;
          if (tok === TOKEN_EOS) {
            finished.push({ ids: [...b.ids], score: b.score, frames: snapshotFrames(0, b.ids.length) });
            active = [];
            branched = true;
            break;
          }
          b.ids.push(tok);
          this.emitToken(onToken, b.ids, tok, t0);
          if (k < drafted.length && tok === drafted[k]) {
            continue;
          } else {
            tok0[pos + k + 1] = tok;
            draftSyncedPos = Math.min(draftSyncedPos, pos + k + 1);
            pos = pos + k + 1;
            branched = true;
            break;
          }
        }
        if (!branched) {
          pos += J;
        }
        continue;
      }

      // Batched multi-beam step (J = B beams evaluated in ONE call!)
      const B = active.length;
      const prevTopSlot = active[0].slot;
      for (let i = 0; i < B; i++) bSlots[i] = active[i].slot;
      this.E.run_decoder_step(
        ctrl, this.pTokens, this.pBeamSlots, 1, pos, B, enc.encoderFrames,
        this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers8, this.decLayers, 0, this.pLogits, xattnPtr, 1,
      );
      if (slotFrames) {
        for (let i = 0; i < B; i++) slotFrames[active[i].slot][pos] = this.extractL4H4Frame(i, B, enc.encoderFrames);
      }

      const cands: Array<{ parentSlot: number; ids: number[]; score: number; tok: number; stepProb: number }> = [];
      for (let i = 0; i < B; i++) {
        const b = active[i];
        const top = this.logSoftmaxTopK(this.pLogits + i * this.vEff * 4, beamSize);
        for (const t of top.items) {
          const sc = b.score + t.lp;
          if (t.id === TOKEN_EOS) {
            finished.push({ ids: b.ids, score: sc, frames: snapshotFrames(b.slot, b.ids.length) });
          } else {
            cands.push({ parentSlot: b.slot, ids: [...b.ids, t.id], score: sc, tok: t.id, stepProb: top.top1Prob });
          }
        }
      }
      cands.sort((a, b) => normScore(b) - normScore(a));
      let nextB = Math.min(beamSize, cands.length);
      if (useDraft2L && nextB >= 2) {
        const scoreGap = cands[0].score - cands[1].score;
        if (cands[0].parentSlot === prevTopSlot && cands[0].stepProb >= probThresh) {
          beamConfStreak++;
        } else {
          beamConfStreak = 0;
        }
        if (scoreGap > collapseMargin || (collapseStreak > 0 && beamConfStreak >= collapseStreak)) {
          nextB = 1;
        }
      }
      const kept = cands.slice(0, nextB);
      const usedSlots = new Set<number>();
      const assigned = new Array<number>(kept.length).fill(-1);
      for (let i = 0; i < kept.length; i++) {
        if (!usedSlots.has(kept[i].parentSlot)) {
          assigned[i] = kept[i].parentSlot;
          usedSlots.add(assigned[i]);
        }
      }
      const copies: Array<{ src: number; dst: number }> = [];
      for (let i = 0; i < kept.length; i++) {
        if (assigned[i] === -1) {
          let free = 0;
          while (usedSlots.has(free)) free++;
          assigned[i] = free;
          usedSlots.add(free);
          copies.push({ src: kept[i].parentSlot, dst: free });
        }
      }
      for (const cp of copies) copySlot(cp.src, cp.dst, pos + 1);
      active = kept.map((c, i) => {
        const slot = assigned[i];
        new Int32Array(this.buf, this.pTokens + slot * 1280, MAX_SEQ)[pos + 1] = c.tok;
        return { slot, ids: c.ids, score: c.score };
      });
      if (active.length > 0) this.emitToken(onToken, active[0].ids, kept[0].tok, t0);
      pos++;
      if (finished.length >= beamSize) {
        finished.sort((a, b) => normScore(b) - normScore(a));
        if (active.length === 0 || normScore(finished[0]) >= normScore(active[0])) break;
      }
    }

    const all = finished.length > 0
      ? finished
      : active.map((b) => ({ ids: b.ids, score: b.score, frames: snapshotFrames(b.slot, b.ids.length) }));
    all.sort((a, b) => normScore(b) - normScore(a));
    const best = all[0] ?? { ids: [], frames: undefined };
    const decMs = performance.now() - tDec0;
    const totalMs = performance.now() - t0;

    return {
      text: this.tokenizer.decode(best.ids),
      tokenIds: best.ids,
      tokenFrames: best.frames,
      words: best.frames ? this.buildWords(best.ids, best.frames) : undefined,
      ttftMs,
      decodeMs: decMs,
      totalMs,
      audioDurationSec,
      realtimeFactor: totalMs > 0 ? (audioDurationSec * 1000) / totalMs : 0,
      tokensPerSec: decMs > 0 ? (best.ids.length + 1) / (decMs / 1000) : 0,
      encode: enc,
      mode: cfg.mode,
    };
  }
}
