// SPDX-License-Identifier: Apache-2.0
// Pure-TypeScript `.cact` model archive parser, SentencePiece BPE tokenizer, and WASM U7 weight packer.
// Zero DOM or Web Audio dependencies.

import { STT_SAMPLE_RATE } from "./types.js";

export const CACT_MAGIC = 0x05e12a84;
export const TEXT_VOCAB_SIZE = 8192;
export const LANG_TOKEN_BASE = 8192;
export const TOKEN_EOS = 1;
export const TOKEN_BOS = 2;
export const MAX_T_ENC = 384; // up to 30.72 s @ 80 ms/frame
export const MAX_SEQ = 320;
export const MAX_BEAMS = 5;
export const DEC_LAYERS = 8;
export const ENGRAM_COUNT = 2;
export const WASM_MEMORY_PAGES = 2180; // ~136.3 MB linear memory (fits full 5-beam layout in ~135.4 MB)

const CB2_U7 = new Uint8Array([0, 7, 13, 20]);
const CB4_U7 = new Uint8Array([2, 17, 27, 36, 43, 49, 55, 61, 67, 73, 79, 86, 93, 102, 112, 127]);
const align64 = (x: number) => (x + 63) & ~63;

export function f16ToF32(h: number): number {
  const s = (h >> 15) & 1;
  const e = (h >> 10) & 31;
  const f = h & 1023;
  if (e === 0) return (s ? -1 : 1) * (f / 1024) * 2 ** -14;
  if (e === 31) return f ? NaN : s ? -Infinity : Infinity;
  return (s ? -1 : 1) * (1 + f / 1024) * 2 ** (e - 15);
}

const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x));

export interface CactTensorRecord {
  idx: number;
  dtype: number;
  shape: number[];
  toff: number;
  nbytes: number;
  group: number;
  bits: number;
}

export interface ParsedCactModel {
  dv: DataView;
  bytes: Uint8Array;
  recs: CactTensorRecord[];
  cb2: Float32Array;
  cb4: Float32Array;
  cb2Step: number;
  cb4Step: number;
  tokenizer: Tokenizer;
}

export interface WordSpan {
  text: string;
  startIdx: number;
  endIdx: number;
  startFrame: number;
  endFrame: number;
}

export class Tokenizer {
  readonly pad: number;
  readonly eos: number;
  readonly bos: number;
  readonly unk: number;
  readonly addDummy: boolean;
  readonly pieces: string[];
  readonly scores: Float32Array;
  readonly types: Uint8Array;
  readonly textVocabSize: number;
  private readonly dec = new TextDecoder();
  private readonly enc = new TextEncoder();

  constructor(blob: Uint8Array, textVocabSize: number = LANG_TOKEN_BASE) {
    const dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength);
    const n = dv.getUint32(0, true);
    this.textVocabSize = Math.min(textVocabSize, n);
    this.pad = dv.getUint32(4, true);
    this.eos = dv.getUint32(8, true);
    this.bos = dv.getUint32(12, true);
    this.unk = dv.getUint32(16, true);
    this.addDummy = Boolean(dv.getUint8(20));
    this.pieces = new Array<string>(n);
    this.scores = new Float32Array(n);
    this.types = new Uint8Array(n);
    let off = 24;
    for (let i = 0; i < n; i++) {
      this.scores[i] = dv.getFloat32(off, true);
      this.types[i] = dv.getUint8(off + 4);
      const ln = dv.getUint16(off + 5, true);
      off += 7;
      this.pieces[i] = this.dec.decode(blob.subarray(off, off + ln));
      off += ln;
    }
  }

  get vocabSize(): number {
    return this.pieces.length;
  }

  decodePiece(id: number): string {
    const t = this.types[id];
    const p = this.pieces[id] ?? "";
    if (t === 4) {
      const byte = parseInt(p.slice(3, 5), 16);
      return Number.isNaN(byte) ? "" : this.dec.decode(new Uint8Array([byte]));
    }
    return (t === 0 || t === 3) && id < this.textVocabSize ? p.replaceAll("▁", " ") : "";
  }

  decode(ids: readonly number[]): string {
    const bytes: number[] = [];
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i];
      const t = this.types[id];
      const p = this.pieces[id];
      if (t === 4) {
        bytes.push(parseInt(p.slice(3, 5), 16));
      } else if ((t === 0 || t === 3) && id < this.textVocabSize) {
        const encoded = this.enc.encode(p.replaceAll("▁", " "));
        for (let b = 0; b < encoded.length; b++) bytes.push(encoded[b]);
      }
    }
    let s = this.dec.decode(new Uint8Array(bytes));
    if (this.addDummy && s.startsWith(" ")) s = s.slice(1);
    return s.trim();
  }

  /** Split a token sequence (with optional aligned encoder frames) into word-aligned spans. */
  splitWordSpans(ids: readonly number[], tokenFrames?: readonly number[] | null): WordSpan[] {
    const spans: WordSpan[] = [];
    let curStart = 0;
    const pushSpan = (start: number, end: number) => {
      const text = this.decode(ids.slice(start, end)).trim();
      if (!text) return;
      let startFrame = 0;
      let endFrame = 0;
      if (tokenFrames) {
        startFrame = Infinity;
        endFrame = -Infinity;
        for (let k = start; k < end; k++) {
          const f = tokenFrames[k] ?? 0;
          if (f < startFrame) startFrame = f;
          if (f > endFrame) endFrame = f;
        }
      }
      spans.push({ text, startIdx: start, endIdx: end, startFrame, endFrame });
    };

    for (let i = 0; i < ids.length; i++) {
      const p = this.pieces[ids[i]] ?? "";
      if (i > curStart && (p.startsWith("▁") || p.startsWith(" "))) {
        pushSpan(curStart, i);
        curStart = i;
      }
    }
    if (curStart < ids.length) pushSpan(curStart, ids.length);
    return spans;
  }
}

/** Parse a multilingual `.cact` binary weight archive (`whistle.cact`). */
export function parseCactModel(cactBytes: Uint8Array): ParsedCactModel {
  const dv = new DataView(cactBytes.buffer, cactBytes.byteOffset, cactBytes.byteLength);
  if (cactBytes.byteLength < 256 || dv.getUint32(0, true) !== CACT_MAGIC) {
    throw new Error("Invalid .cact model archive (bad magic header or truncated buffer)");
  }
  const numTensors = dv.getUint32(4, true);
  const cbLen = dv.getUint32(8, true);
  const cb = new Float32Array(cbLen);
  for (let i = 0; i < cbLen; i++) cb[i] = dv.getFloat32(196 + i * 4, true);
  const cb2 = cb.subarray(0, 4);
  const cb4 = cb.subarray(12, 28);
  const cb2Step = (Math.abs(cb2[0]) + Math.abs(cb2[3])) / 20.0;
  const cb4Step = Math.max(Math.abs(cb4[0]), Math.abs(cb4[15])) / 63.0;

  let off = 196 + cbLen * 4;
  const recs: CactTensorRecord[] = [];
  for (let i = 0; i < numTensors; i++) {
    const dtype = dv.getUint8(off);
    const ndim = dv.getUint8(off + 1);
    const shape: number[] = [];
    for (let d = 0; d < ndim; d++) shape.push(dv.getUint32(off + 4 + d * 4, true));
    const toff = Number(dv.getBigUint64(off + 20, true));
    const nbytes = Number(dv.getBigUint64(off + 28, true));
    const group = dv.getUint32(off + 36, true);
    const bits = dv.getUint32(off + 40, true);
    recs.push({ idx: i, dtype, shape, toff, nbytes, group, bits });
    off += 44;
  }

  const tokRec = recs[recs.length - 1];
  const tokenizer = new Tokenizer(cactBytes.subarray(tokRec.toff, tokRec.toff + tokRec.nbytes));
  return { dv, bytes: cactBytes, recs, cb2, cb4, cb2Step, cb4Step, tokenizer };
}

export interface MemoryLayout {
  pCtrl: number;
  pFftTab: number;
  pFbSparse: number;
  pStemDesc: number;
  pEncDesc: number;
  pDecDesc: number;
  pPcm: number;
  pMel: number;
  pStemOut: number;
  pEncOut: number;
  pWs: number;
  pStemA: number;
  pStemB: number;
  pCkAll: number;
  pCvAll: number;
  pScratch: number;
  pXq: number;
  pSx: number;
  pSumx: number;
  pTokens: number;
  pBeamSlots: number;
  pTopIds: number;
  pTopLps: number;
  pLogits: number;
  pXattn: number;
  totalMemBytes: number;
}

/**
 * Unpack all Whistle `.cact` weights, Hadamard-U7 GEMM panels, lookup tables,
 * and aliased inference workspaces into WebAssembly linear memory.
 */
export function packModelIntoMemory(buf: ArrayBufferLike, parsed: ParsedCactModel, threads: number): MemoryLayout {
  const { dv, bytes: cactBytes, recs, cb2, cb4, cb2Step, cb4Step } = parsed;

  let ptr = 64;
  const alloc = (bytes: number): number => {
    const p = align64(ptr);
    ptr = align64(p + bytes);
    return p;
  };
  const writeF32 = (arr: Float32Array): number => {
    const p = alloc(arr.length * 4);
    new Float32Array(buf, p, arr.length).set(arr);
    return p;
  };
  const writeI32 = (arr: Int32Array): number => {
    const p = alloc(arr.length * 4);
    new Int32Array(buf, p, arr.length).set(arr);
    return p;
  };
  const readFp16 = (rec: CactTensorRecord, addOne = false): Float32Array => {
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

  // Unified Hadamard-U7 panel packer (handles single tensor or vertically concatenated projections)
  const packHadaU7 = (specs: Array<{ rec: CactTensorRecord; rStart?: number; rCount?: number }>) => {
    const K = specs[0].rec.shape[1];
    const ng = K >> 7;
    let totalOrig = 0;
    for (const s of specs) totalOrig += s.rCount ?? s.rec.shape[0];
    const totalPad = (totalOrig + 3) & ~3;
    const pW = alloc(totalPad * K);
    const pN = alloc(totalPad * ng * 4);
    const outW = new Uint8Array(buf, pW, totalPad * K);
    const outN = new Float32Array(buf, pN, totalPad * ng);
    const rowTmp = new Uint8Array(4 * K);
    let pw = 0;
    let pn = 0;

    for (const sp of specs) {
      const rec = sp.rec;
      const nOrig = sp.rCount ?? rec.shape[0];
      const nPad = (nOrig + 3) & ~3;
      const rStart = sp.rStart ?? 0;
      const bits = rec.bits;
      const rowBytes = (K * bits) >> 3;
      const normsOff = rec.toff + rec.shape[0] * rowBytes;
      const lut = bits === 2 ? CB2_U7 : CB4_U7;
      const step = bits === 2 ? cb2Step : cb4Step;
      const zeroCode = bits === 2 ? 10 : 64;

      for (let o = 0; o < nPad; o += 4) {
        for (let r = 0; r < 4; r++) {
          const ri = o + r;
          const dst = r * K;
          if (ri >= nOrig) {
            rowTmp.fill(zeroCode, dst, dst + K);
            continue;
          }
          const rb = rec.toff + (rStart + ri) * rowBytes;
          if (bits === 2) {
            for (let b = 0; b < rowBytes; b++) {
              const byte = cactBytes[rb + b];
              rowTmp[dst + b * 4 + 0] = lut[byte & 3];
              rowTmp[dst + b * 4 + 1] = lut[(byte >> 2) & 3];
              rowTmp[dst + b * 4 + 2] = lut[(byte >> 4) & 3];
              rowTmp[dst + b * 4 + 3] = lut[(byte >> 6) & 3];
            }
          } else {
            for (let b = 0; b < rowBytes; b++) {
              const byte = cactBytes[rb + b];
              rowTmp[dst + b * 2 + 0] = lut[byte & 15];
              rowTmp[dst + b * 2 + 1] = lut[(byte >> 4) & 15];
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
            outN[pn++] = ri >= nOrig ? 0.0 : f16ToF32(dv.getUint16(normsOff + ((rStart + ri) * ng + g) * 2, true)) * step;
          }
        }
      }
    }
    return { pW, pN };
  };

  const packOne = (rec: CactTensorRecord, rStart?: number, rCount?: number) => packHadaU7([{ rec, rStart, rCount }]);

  const packHadaMLP = (idx0: number): number => {
    const hp = alloc(58368);
    const out = new Float32Array(buf, hp, 58368 / 4);
    const transposeInto = (src: Float32Array, R: number, C: number, dstOff: number) => {
      for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) out[dstOff + j * R + i] = src[i * C + j];
    };
    for (let i = 0; i < 5; i++) out.set(readFp16(recs[idx0 + i]), i * 512);
    transposeInto(readFp16(recs[idx0 + 5]), 16, 16, 2560);
    transposeInto(readFp16(recs[idx0 + 6]), 32, 32, 2816);
    transposeInto(readFp16(recs[idx0 + 7]), 16, 16, 3840);
    transposeInto(readFp16(recs[idx0 + 8]), 32, 32, 4096);
    transposeInto(readFp16(recs[idx0 + 9]), 16, 16, 5120);
    transposeInto(readFp16(recs[idx0 + 10]), 32, 32, 5376);
    transposeInto(readFp16(recs[idx0 + 11]), 512, 8, 6400);
    out.set(readFp16(recs[idx0 + 12]), 10496);
    return hp;
  };

  const writeFp16 = (idx: number, addOne = false): number => writeF32(readFp16(recs[idx], addOne));
  const allocDesc = (size: number, i32s: ReadonlyArray<[number, number]>, f32s: ReadonlyArray<[number, number]> = []): number => {
    const p = alloc(size);
    const d = new DataView(buf, p, size);
    for (const [o, v] of i32s) d.setInt32(o, v, true);
    for (const [o, v] of f32s) d.setFloat32(o, v, true);
    return p;
  };

  const loadMhcStack = (baseIdx: number) => ({
    aPre: readFp16(recs[baseIdx]),
    aPost: readFp16(recs[baseIdx + 1]),
    aRes: readFp16(recs[baseIdx + 2]),
    bPre: readFp16(recs[baseIdx + 3]),
    bPost: readFp16(recs[baseIdx + 4]),
    bRes: readFp16(recs[baseIdx + 5]),
    phiPre: recs[baseIdx + 6],
    phiPost: recs[baseIdx + 7],
    phiRes: recs[baseIdx + 8],
  });

  const packMhcLayer = (st: ReturnType<typeof loadMhcStack>, l: number): number => {
    const bp = new Float32Array(4);
    const bpo = new Float32Array(4);
    for (let n = 0; n < 4; n++) {
      const isLane = n === (l & 3) ? 1 : 0;
      bp[n] = st.bPre[l * 4 + n] + (8 * isLane - 4);
      bpo[n] = st.bPost[l * 4 + n] + -4 * (1 - isLane);
    }
    const pAll = packHadaU7([
      { rec: st.phiPre, rStart: l * 4, rCount: 4 },
      { rec: st.phiPost, rStart: l * 4, rCount: 4 },
      { rec: st.phiRes, rStart: l * 16, rCount: 16 },
    ]);
    return allocDesc(
      32,
      [
        [12, writeF32(bp)],
        [16, writeF32(bpo)],
        [20, writeF32(st.bRes.subarray(l * 16, (l + 1) * 16))],
        [24, pAll.pW],
        [28, pAll.pN],
      ],
      [
        [0, st.aPre[l]],
        [4, st.aPost[l]],
        [8, st.aRes[l]],
      ],
    );
  };

  // 1. Control block (128 bytes: cache line 0 = epoch/args, cache line 1 = done_cnt)
  const pCtrl = alloc(128);
  new Int32Array(buf, pCtrl, 32)[2] = threads;

  // 2. Shared tables (codebooks, permutations, RoPE, sinusoidal PE, FFT, sparse mel filterbank)
  const pCb2 = writeF32(cb2);
  const pCb4 = writeF32(cb4);
  const p1 = writeI32(Int32Array.from(readFp32(recs[226]), Math.round));
  const p2 = writeI32(Int32Array.from(readFp32(recs[227]), Math.round));

  const rCos = new Float32Array(MAX_T_ENC * 24);
  const rSin = new Float32Array(MAX_T_ENC * 24);
  const sinPe = new Float32Array(MAX_T_ENC * 512);
  const log10k = -Math.log(10000.0) / 255.0;
  for (let t = 0; t < MAX_T_ENC; t++) {
    for (let i = 0; i < 24; i++) {
      const ang = t / Math.pow(100000.0, (2 * i) / 48.0);
      rCos[t * 24 + i] = Math.cos(ang);
      rSin[t * 24 + i] = Math.sin(ang);
    }
    for (let i = 0; i < 256; i++) {
      const ang = t * Math.exp(log10k * i);
      sinPe[t * 512 + i] = Math.sin(ang);
      sinPe[t * 512 + 256 + i] = Math.cos(ang);
    }
  }
  const pRopeCos = writeF32(rCos);
  const pRopeSin = writeF32(rSin);
  const pSinPe = writeF32(sinPe);

  const pFftTab = alloc(5760);
  const brView = new Int32Array(buf, pFftTab, 512);
  for (let i = 0; i < 512; i++) {
    let r = 0;
    for (let b = 0, x = i; b < 9; b++, x >>= 1) r = (r << 1) | (x & 1);
    brView[i] = r;
  }
  const cosView = new Float32Array(buf, pFftTab + 2048, 256);
  const sinView = new Float32Array(buf, pFftTab + 3072, 256);
  for (let k = 0; k < 256; k++) {
    const a = (-2 * Math.PI * k) / 512;
    cosView[k] = Math.cos(a);
    sinView[k] = Math.sin(a);
  }
  const hannView = new Float32Array(buf, pFftTab + 4096, 400);
  for (let i = 0; i < 400; i++) hannView[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / 399);

  const melRaw = readFp32(recs[679]);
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
    if (s > e) {
      s = 0;
      e = 0;
    }
    kStart[m] = s;
    kEnd[m] = e;
    wOff[m] = 960 + sparseW.length * 4;
    for (let k = s; k < e; k++) sparseW.push(melRaw[k * 80 + m]);
  }
  const pFbSparse = alloc(960 + sparseW.length * 4);
  new Int32Array(buf, pFbSparse, 80).set(kStart);
  new Int32Array(buf, pFbSparse + 320, 80).set(kEnd);
  new Int32Array(buf, pFbSparse + 640, 80).set(wOff);
  new Float32Array(buf, pFbSparse + 960, sparseW.length).set(sparseW);

  // 3. Conv2D Stem descriptor
  const pw1S = packOne(recs[675]);
  const pw2S = packOne(recs[677]);
  const outS = packOne(recs[678]);
  const pStemDesc = allocDesc(64, [
    [0, writeFp16(673)],
    [4, writeFp16(674)],
    [8, pw1S.pW],
    [12, pw1S.pN],
    [16, writeFp16(676)],
    [20, pw2S.pW],
    [24, pw2S.pN],
    [28, outS.pW],
    [32, outS.pN],
  ]);

  // 4. Conformer Encoder (8 layers + cross-KV projections)
  const encMhc = loadMhcStack(663);
  const encI32s: Array<[number, number]> = [
    [32, writeFp16(672, true)],
    [36, p1],
    [40, p2],
    [44, pRopeCos],
    [48, pRopeSin],
    [52, pSinPe],
  ];
  for (let l = 0; l < 8; l++) {
    const b = 319 + l * 43;
    const qkvgP = packHadaU7([{ rec: recs[b + 6] }, { rec: recs[b + 7] }, { rec: recs[b + 8] }, { rec: recs[b + 9] }]);
    const oP = packOne(recs[b + 10]);
    const pw1 = packOne(recs[b + 14]);
    const pw2 = packOne(recs[b + 15]);
    const ld = allocDesc(
      128,
      [
        [0, writeFp16(b, true)],
        [4, packHadaMLP(b + 17)],
        [8, writeFp16(b + 1, true)],
        [12, qkvgP.pW],
        [16, qkvgP.pN],
        [44, oP.pW],
        [48, oP.pN],
        [52, writeFp16(b + 11, true)],
        [56, writeFp16(b + 12, true)],
        [60, writeFp16(b + 2, true)],
        [68, writeFp16(b + 3, true)],
        [72, pw1.pW],
        [76, pw1.pN],
        [80, writeFp16(b + 16)],
        [84, writeFp16(b + 4, true)],
        [88, pw2.pW],
        [92, pw2.pN],
        [96, writeFp16(b + 5, true)],
        [100, packHadaMLP(b + 30)],
        [104, packMhcLayer(encMhc, l)],
      ],
      [[64, sigmoid(readFp16(recs[b + 13])[0])]],
    );
    encI32s.push([l * 4, ld]);
  }
  for (let l = 0; l < DEC_LAYERS; l++) {
    const cb0 = 238 + l * 10;
    const ckvP = packHadaU7([{ rec: recs[cb0 + 2] }, { rec: recs[cb0 + 3] }]);
    encI32s.push([
      60 + l * 4,
      allocDesc(32, [
        [0, ckvP.pW],
        [4, ckvP.pN],
        [16, writeFp16(cb0 + 7, true)],
      ]),
    ]);
  }
  const pEncDesc = allocDesc(128, encI32s, [[56, sigmoid(readFp16(recs[318])[0])]]);

  // 5. Decoder (8 layers + 2 full Engram sites + tied embedding/LM head)
  const decMhc = loadMhcStack(217);
  const packEngram = (baseIdx: number): number => {
    const tabRec = recs[baseIdx];
    const packedBytes = 4 * 18432 * 32;
    const normsBytes = 4 * 18432 * 2;
    const pPacked = alloc(packedBytes);
    const pNorms = alloc(normsBytes);
    new Uint8Array(buf, pPacked, packedBytes).set(cactBytes.subarray(tabRec.toff, tabRec.toff + packedBytes));
    new Uint8Array(buf, pNorms, normsBytes).set(cactBytes.subarray(tabRec.toff + packedBytes, tabRec.toff + packedBytes + normsBytes));
    const kvP = packHadaU7([{ rec: recs[baseIdx + 1] }, { rec: recs[baseIdx + 2] }]);
    return allocDesc(32, [
      [0, pPacked],
      [4, pNorms],
      [8, kvP.pW],
      [12, kvP.pN],
      [24, writeFp16(baseIdx + 3)],
      [28, alloc(MAX_BEAMS * MAX_SEQ * 512 * 4)],
    ]);
  };

  const decI32s: Array<[number, number]> = [];
  for (let l = 0; l < DEC_LAYERS; l++) {
    const b = 1 + l * 27;
    const cb0 = 238 + l * 10;
    const qkvgP = packHadaU7([{ rec: recs[b + 1] }, { rec: recs[b + 2] }, { rec: recs[b + 3] }, { rec: recs[b + 9] }]);
    const oP = packOne(recs[b + 10]);
    const cqgP = packHadaU7([{ rec: recs[cb0 + 1] }, { rec: recs[cb0 + 4] }]);
    const coP = packOne(recs[cb0 + 5]);
    const ld = allocDesc(
      160,
      [
        [0, writeFp16(b, true)],
        [4, qkvgP.pW],
        [8, qkvgP.pN],
        [28, writeFp16(b + 4)],
        [32, writeFp16(b + 5)],
        [36, writeFp16(b + 6)],
        [40, writeFp16(b + 7, true)],
        [44, writeFp16(b + 8, true)],
        [56, oP.pW],
        [60, oP.pN],
        [64, writeFp16(b + 11, true)],
        [72, writeFp16(cb0, true)],
        [76, cqgP.pW],
        [80, cqgP.pN],
        [84, writeFp16(cb0 + 6, true)],
        [96, coP.pW],
        [100, coP.pN],
        [104, writeFp16(cb0 + 8, true)],
        [112, writeFp16(b + 13, true)],
        [116, packHadaMLP(b + 14)],
        [120, packMhcLayer(decMhc, l)],
        [124, alloc(MAX_BEAMS * MAX_SEQ * 384 * 4)],
        [128, alloc(MAX_BEAMS * MAX_SEQ * 96 * 4)],
        [132, alloc(MAX_BEAMS * MAX_SEQ * 128 * 4)],
        [136, alloc(MAX_BEAMS * MAX_SEQ * 96 * 4)],
        [140, alloc(MAX_BEAMS * MAX_SEQ * 128 * 4)],
      ],
      [
        [68, sigmoid(readFp16(recs[b + 12])[0])],
        [108, sigmoid(readFp16(recs[cb0 + 9])[0])],
      ],
    );
    decI32s.push([l * 4, ld]);
  }

  const embRec = recs[0];
  const pEmbP = alloc(8199 * 256);
  const pEmbN = alloc(8199 * 8);
  new Uint8Array(buf, pEmbP, 8199 * 256).set(cactBytes.subarray(embRec.toff, embRec.toff + 8199 * 256));
  new Uint8Array(buf, pEmbN, 8199 * 8).set(cactBytes.subarray(embRec.toff + 8199 * 256, embRec.toff + 8199 * 264));
  const lmP = packOne(embRec, 0, TEXT_VOCAB_SIZE);

  decI32s.push(
    [32, writeFp16(236, true)],
    [36, p1],
    [40, p2],
    [44, pRopeCos],
    [48, pRopeSin],
    [52, pEmbP],
    [56, pEmbN],
    [60, lmP.pW],
    [64, lmP.pN],
    [68, TEXT_VOCAB_SIZE],
    [72, pCb2],
    [76, pCb4],
    [80, packEngram(228)],
    [84, packEngram(232)],
  );
  const pDecDesc = allocDesc(128, decI32s);

  // 6. Aliased stem/encoder workspaces + compact Layer-4 alignment capture
  const pPcm = alloc(30 * STT_SAMPLE_RATE * 4);
  const pMel = alloc(3008 * 80 * 4);
  const pStemOut = alloc(MAX_T_ENC * 512 * 4);
  const pEncOut = alloc(MAX_T_ENC * 512 * 4);
  const pWs = alloc(96);
  const wsI32 = new Int32Array(buf, pWs, 24);

  const arenaStart = ptr;
  const pStemA = arenaStart;
  const pStemB = align64(pStemA + 1504 * 40 * 128 * 4);
  const stemEnd = align64(pStemB + 760 * 20 * 128 * 4);

  ptr = arenaStart;
  const pCkAll = alloc(DEC_LAYERS * MAX_T_ENC * 384 * 4);
  const pCvAll = alloc(DEC_LAYERS * MAX_T_ENC * 512 * 4);
  const wsSizes = [
    MAX_T_ENC * 4 * 512 * 4,
    MAX_T_ENC * 512 * 4,
    MAX_T_ENC * 512 * 4,
    MAX_T_ENC * 512 * 4,
    MAX_T_ENC * 384 * 4,
    MAX_T_ENC * 96 * 4,
    MAX_T_ENC * 128 * 4,
    MAX_T_ENC * 1024 * 4,
    MAX_T_ENC * 2048 * 4,
    MAX_T_ENC * 24 * 4,
    MAX_T_ENC * 4 * 4,
    MAX_T_ENC * 16 * 4,
  ];
  for (let i = 0; i < wsSizes.length; i++) wsI32[i] = alloc(wsSizes[i]);
  ptr = Math.max(stemEnd, ptr);

  wsI32[12] = alloc(16 * 16384);
  wsI32[13] = alloc(16384 * 128);
  wsI32[14] = alloc(16384 * 4);
  wsI32[15] = alloc(16384 * 4);
  for (let i = 16; i < 20; i++) wsI32[i] = alloc(16 * 512 * 4);

  const pTokens = alloc(MAX_BEAMS * MAX_SEQ * 4);
  const pBeamSlots = alloc(64);
  const pTopIds = alloc(64);
  const pTopLps = alloc(64);
  const pLogits = alloc(MAX_BEAMS * TEXT_VOCAB_SIZE * 4);
  const pXattn = alloc(16 * 8 * MAX_T_ENC * 4);

  if (ptr > buf.byteLength) {
    throw new Error(`WASM linear memory overflow: need ${Math.ceil(ptr / 65536)} pages, have ${buf.byteLength / 65536}`);
  }

  return {
    pCtrl,
    pFftTab,
    pFbSparse,
    pStemDesc,
    pEncDesc,
    pDecDesc,
    pPcm,
    pMel,
    pStemOut,
    pEncOut,
    pWs,
    pStemA,
    pStemB,
    pCkAll,
    pCvAll,
    pScratch: wsI32[12],
    pXq: wsI32[13],
    pSx: wsI32[14],
    pSumx: wsI32[15],
    pTokens,
    pBeamSlots,
    pTopIds,
    pTopLps,
    pLogits,
    pXattn,
    totalMemBytes: ptr,
  };
}
