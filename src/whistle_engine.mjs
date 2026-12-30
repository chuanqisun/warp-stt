import path from 'node:path';
import { Worker } from 'node:worker_threads';

const MAX_T_ENC = 384; // up to 30.72 s audio
const MAX_SEQ = 320;
const MAX_BEAMS = 6;   // slots 0..4 for 5-beam, slot 5 for 2L draft!
const TEXT_VOCAB = 8192;
const LANG0 = 8192;
const BOS = 2;
const EOS = 1;
const LANGS = ['en', 'de', 'fr', 'es', 'it', 'nl', 'pl'];

const align64 = (x) => (x + 63) & ~63;

function f16ToF32(h) {
  const s = (h >> 15) & 1, e = (h >> 10) & 31, f = h & 1023;
  if (e === 0) return (s ? -1 : 1) * (f / 1024) * 2 ** -14;
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * (1 + f / 1024) * 2 ** (e - 15);
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const CB2_U7 = new Uint8Array([0, 7, 13, 20]);
const CB4_U7 = new Uint8Array([2, 17, 27, 36, 43, 49, 55, 61, 67, 73, 79, 86, 93, 102, 112, 127]);

export class Tokenizer {
  constructor(blob) {
    const dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength);
    const n = dv.getUint32(0, true);
    this.pad = dv.getUint32(4, true);
    this.eos = dv.getUint32(8, true);
    this.bos = dv.getUint32(12, true);
    this.unk = dv.getUint32(16, true);
    this.addDummy = !!dv.getUint8(20);
    this.pieces = new Array(n);
    this.scores = new Float32Array(n);
    this.types = new Uint8Array(n);
    const td = new TextDecoder();
    let off = 24;
    for (let i = 0; i < n; i++) {
      this.scores[i] = dv.getFloat32(off, true);
      this.types[i] = dv.getUint8(off + 4);
      const ln = dv.getUint16(off + 5, true);
      off += 7;
      this.pieces[i] = td.decode(blob.subarray(off, off + ln));
      off += ln;
    }
    this.dec = td;
  }

  decode(ids) {
    const bytes = [];
    const te = new TextEncoder();
    for (const id of ids) {
      const t = this.types[id];
      const p = this.pieces[id];
      if (t === 4) bytes.push(parseInt(p.slice(3, 5), 16));
      else if (t === 0 || t === 3) {
        if (id >= LANG0) continue;
        for (const b of te.encode(p.replaceAll('▁', ' '))) bytes.push(b);
      }
    }
    let s = this.dec.decode(new Uint8Array(bytes));
    if (this.addDummy && s.startsWith(' ')) s = s.slice(1);
    return s.trim();
  }
}

// Identify strictly non-English BPE tokens (diacritics + unmistakably non-English DE/NL/PL/FR/IT/ES stems)
// Keeps ALL control, byte-fallback, 1-2 char ASCII, numbers, punctuation, and English subwords!
const NON_EN_RE = /(?:sch[aeou]|lich|keit|heit|ung$|chen$|igen$|ische|ij|ijk|heid|aan|eer|oord|oor|uur|euw|ieuw|zie$|zione|mente$|ción|sión|cz|sz|rz|dz|ść|ów|ych$|ego$|ość|aux$|eux$|euse|oir$|eau$|ç|ñ|ß|ü|ö|ä|ł|ę|ą|ś|ź|ż|ć|ń|ó|é|è|ê|ë|à|â|î|ï|ô|û|ù)/i;
export function buildEnglishKeepIds(tokenizer, mode = 'conservative') {
  const keep = [];
  for (let i = 0; i < TEXT_VOCAB; i++) {
    const t = tokenizer.types[i];
    const p = tokenizer.pieces[i];
    if (t !== 0) { keep.push(i); continue; } // keep control, unk, user-defined, byte fallback
    const clean = p.replaceAll('▁', '');
    if (clean.length <= 2) { keep.push(i); continue; }
    // Drop non-ASCII diacritics
    if ([...clean].some((c) => c.charCodeAt(0) > 127)) continue;
    if (mode === 'aggressive' && clean.length >= 4 && NON_EN_RE.test(clean)) continue;
    keep.push(i);
  }
  return keep;
}

export class WhistleEngine {
  constructor(wasmBytes, cactBytes, { threads = 1, vocabKeepIds = null } = {}) {
    this.wasmBytes = wasmBytes;
    this.threads = threads;
    const t0 = performance.now();

    const dv = new DataView(cactBytes.buffer, cactBytes.byteOffset, cactBytes.byteLength);
    if (dv.getUint32(0, true) !== 0x05e12a84) throw new Error('Invalid .cact magic');
    const numTensors = dv.getUint32(4, true);
    const cbLen = dv.getUint32(8, true);
    const cb = new Float32Array(cbLen);
    for (let i = 0; i < cbLen; i++) cb[i] = dv.getFloat32(196 + i * 4, true);
    const cb2 = cb.subarray(0, 4);
    const cb4 = cb.subarray(12, 28);
    const cb2Step = (Math.abs(cb2[0]) + Math.abs(cb2[3])) / 20.0;
    const cb4Step = Math.max(Math.abs(cb4[0]), Math.abs(cb4[15])) / 63.0;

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
      off += 44;
    }

    const tokRec = recs[recs.length - 1];
    this.tokenizer = new Tokenizer(cactBytes.subarray(tokRec.toff, tokRec.toff + tokRec.nbytes));

    // Shared memory: 2048 pages = 128 MB (holds all weights + 6 beam KV slots + scratch cleanly!)
    this.mem = new WebAssembly.Memory({ initial: 2400, maximum: 4096, shared: true });
    this.buf = this.mem.buffer;
    this.inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), { env: { memory: this.mem } });
    this.E = this.inst.exports;

    let ptr = 64;
    const alloc = (bytes) => { const p = align64(ptr); ptr = align64(p + bytes); return p; };
    const writeF32 = (arr) => { const p = alloc(arr.length * 4); new Float32Array(this.buf, p, arr.length).set(arr); return p; };
    const writeI32 = (arr) => { const p = alloc(arr.length * 4); new Int32Array(this.buf, p, arr.length).set(arr); return p; };

    const readFp16AsF32 = (rec, addOne = false) => {
      const n = rec.nbytes >> 1;
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const v = f16ToF32(dv.getUint16(rec.toff + i * 2, true));
        out[i] = addOne ? v + 1.0 : v;
      }
      return out;
    };
    const readFp32 = (rec) => {
      const n = rec.nbytes >> 2;
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = dv.getFloat32(rec.toff + i * 4, true);
      return out;
    };

    const packCqAsHadaU7 = (rec, rowList = null, rStart = 0, rCount = null) => {
      const [Nfull, K] = rec.shape;
      const Norig = rowList ? rowList.length : (rCount ?? Nfull);
      const Npad = (Norig + 3) & ~3; // multiple of 4 for gemv4 & gemm!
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
      let pw = 0, pn = 0;
      for (let o = 0; o < Npad; o += 4) {
        for (let r = 0; r < 4; r++) {
          const ri = o + r;
          const baseDst = r * K;
          if (ri >= Norig) { rowTmp.fill(zeroCode, baseDst, baseDst + K); continue; }
          const srcRow = rowList ? rowList[ri] : (rStart + ri);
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
            if (ri >= Norig) outN[pn++] = 0.0;
            else {
              const srcRow = rowList ? rowList[ri] : (rStart + ri);
              outN[pn++] = f16ToF32(dv.getUint16(normsOff + (srcRow * ng + g) * 2, true)) * step;
            }
          }
        }
      }
      return { pW, pN, Npad };
    };

    const packConcatHadaU7 = (specs) => {
      // Concatenates multiple row-aligned (multiple of 4) CQ2/CQ4 matrices into ONE contiguous U7 panel matrix!
      const K = specs[0].rec.shape[1];
      const ng = K >> 7;
      let totalN = 0;
      for (const s of specs) totalN += (s.rCount ?? s.rec.shape[0]);
      const pW = alloc(totalN * K);
      const pN = alloc(totalN * ng * 4);
      const outW = new Uint8Array(this.buf, pW, totalN * K);
      const outN = new Float32Array(this.buf, pN, totalN * ng);
      const rowTmp = new Uint8Array(4 * K);
      let pw = 0, pn = 0;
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

    const packHadaMLP = (idx0) => {
      const hp = alloc(58368);
      const out = new Float32Array(this.buf, hp, 58368 / 4);
      const transposeInto = (src, R, C, dstOff) => {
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

    const packMhcLayer = (aPre, aPost, aRes, bPre, bPost, bRes, phiPreRec, phiPostRec, phiResRec, l, laneIdx) => {
      const md = alloc(32);
      const dvM = new DataView(this.buf, md, 32);
      const bp = new Float32Array(4), bpo = new Float32Array(4), br = new Float32Array(16);
      for (let n = 0; n < 4; n++) {
        const isLane = (n === (laneIdx & 3)) ? 1 : 0;
        bp[n]  = bPre[l * 4 + n]  + (8 * isLane - 4);
        bpo[n] = bPost[l * 4 + n] + (-4 * (1 - isLane));
      }
      for (let i = 0; i < 16; i++) br[i] = bRes[l * 16 + i];
      // FUSED [phi_pre(4); phi_post(4); phi_res(16)] -> N=24, K=2048!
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

    // 1. Control block (128 bytes: cache line 0 = epoch/args, cache line 1 = done_cnt -> ZERO false sharing!)
    this.pCtrl = alloc(128);
    this.ctrlI32 = new Int32Array(this.buf, this.pCtrl, 32);
    this.ctrlI32[0] = 0;
    this.ctrlI32[2] = threads;

    // 2. Shared tables
    const pCb2 = writeF32(cb2);
    const pCb4 = writeF32(cb4);
    const p1 = writeI32(Int32Array.from(readFp32(recs[226]), (x) => Math.round(x)));
    const p2 = writeI32(Int32Array.from(readFp32(recs[227]), (x) => Math.round(x)));

    const rCos = new Float32Array(MAX_T_ENC * 24), rSin = new Float32Array(MAX_T_ENC * 24);
    for (let t = 0; t < MAX_T_ENC; t++) {
      for (let i = 0; i < 24; i++) {
        const freq = 1.0 / Math.pow(100000.0, (2 * i) / 48.0);
        rCos[t * 24 + i] = Math.cos(t * freq);
        rSin[t * 24 + i] = Math.sin(t * freq);
      }
    }
    const pRopeCos = writeF32(rCos), pRopeSin = writeF32(rSin);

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
    for (let i = 0; i < 512; i++) { let r = 0, x = i; for (let b = 0; b < 9; b++) { r = (r << 1) | (x & 1); x >>= 1; } brView[i] = r; }
    const cosView = new Float32Array(this.buf, this.pFftTab + 2048, 256);
    const sinView = new Float32Array(this.buf, this.pFftTab + 3072, 256);
    for (let k = 0; k < 256; k++) { const a = (-2 * Math.PI * k) / 512; cosView[k] = Math.cos(a); sinView[k] = Math.sin(a); }
    const hannView = new Float32Array(this.buf, this.pFftTab + 4096, 400);
    for (let i = 0; i < 400; i++) hannView[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / 399);

    // Sparse Mel filterbank (only nonzero bins per mel filter -> ~15x fewer MACs!)
    const melRaw = readFp32(recs[679]); // [257, 80]
    const kStart = new Int32Array(80), kEnd = new Int32Array(80), wOff = new Int32Array(80);
    const sparseW = [];
    for (let m = 0; m < 80; m++) {
      let s = 257, e = 0;
      for (let k = 0; k < 257; k++) {
        if (melRaw[k * 80 + m] > 0) { if (k < s) s = k; if (k + 1 > e) e = k + 1; }
      }
      if (s > e) { s = 0; e = 0; }
      kStart[m] = s; kEnd[m] = e; wOff[m] = 960 + sparseW.length * 4;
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
    const pw1S = packCqAsHadaU7(recs[675]), pw2S = packCqAsHadaU7(recs[677]), outS = packCqAsHadaU7(recs[678]);
    sdI32[0] = writeF32(readFp16AsF32(recs[673]));
    sdI32[1] = writeF32(readFp16AsF32(recs[674]));
    sdI32[2] = pw1S.pW; sdI32[3] = pw1S.pN;
    sdI32[4] = writeF32(readFp16AsF32(recs[676]));
    sdI32[5] = pw2S.pW; sdI32[6] = pw2S.pN;
    sdI32[7] = outS.pW; sdI32[8] = outS.pN;

    // 4. Encoder 8 layers
    const encAPre = readFp16AsF32(recs[663]), encAPost = readFp16AsF32(recs[664]), encARes = readFp16AsF32(recs[665]);
    const encBPre = readFp16AsF32(recs[666]), encBPost = readFp16AsF32(recs[667]), encBRes = readFp16AsF32(recs[668]);
    this.pEncDesc = alloc(128);
    const edView = new DataView(this.buf, this.pEncDesc, 128);
    for (let l = 0; l < 8; l++) {
      const b = 319 + l * 43;
      const ld = alloc(128);
      const ldv = new DataView(this.buf, ld, 128);
      // FUSED [Q(384); K(96); V(128); G(512)] -> N=1120!
      const qkvgP = packConcatHadaU7([{ rec: recs[b + 6] }, { rec: recs[b + 7] }, { rec: recs[b + 8] }, { rec: recs[b + 9] }]);
      const oP = packCqAsHadaU7(recs[b + 10]);
      const pw1 = packCqAsHadaU7(recs[b + 14]), pw2 = packCqAsHadaU7(recs[b + 15]);
      const mhcPtr = packMhcLayer(encAPre, encAPost, encARes, encBPre, encBPost, encBRes, recs[669], recs[670], recs[671], l, l);
      ldv.setInt32(0,   writeF32(readFp16AsF32(recs[b + 0], true)), true);
      ldv.setInt32(4,   packHadaMLP(b + 17), true);
      ldv.setInt32(8,   writeF32(readFp16AsF32(recs[b + 1], true)), true);
      ldv.setInt32(12,  qkvgP.pW, true); ldv.setInt32(16, qkvgP.pN, true);
      ldv.setInt32(44,  oP.pW, true); ldv.setInt32(48, oP.pN, true);
      ldv.setInt32(52,  writeF32(readFp16AsF32(recs[b + 11], true)), true);
      ldv.setInt32(56,  writeF32(readFp16AsF32(recs[b + 12], true)), true);
      ldv.setInt32(60,  writeF32(readFp16AsF32(recs[b + 2], true)), true);
      ldv.setFloat32(64, sigmoid(readFp16AsF32(recs[b + 13])[0]), true);
      ldv.setInt32(68,  writeF32(readFp16AsF32(recs[b + 3], true)), true);
      ldv.setInt32(72,  pw1.pW, true); ldv.setInt32(76, pw1.pN, true);
      ldv.setInt32(80,  writeF32(readFp16AsF32(recs[b + 16])), true);
      ldv.setInt32(84,  writeF32(readFp16AsF32(recs[b + 4], true)), true);
      ldv.setInt32(88,  pw2.pW, true); ldv.setInt32(92, pw2.pN, true);
      ldv.setInt32(96,  writeF32(readFp16AsF32(recs[b + 5], true)), true);
      ldv.setInt32(100, packHadaMLP(b + 30), true);
      ldv.setInt32(104, mhcPtr, true);
      edView.setInt32(l * 4, ld, true);
    }
    edView.setInt32(32, writeF32(readFp16AsF32(recs[672], true)), true);
    edView.setInt32(36, p1, true); edView.setInt32(40, p2, true);
    edView.setInt32(44, pRopeCos, true); edView.setInt32(48, pRopeSin, true);
    edView.setInt32(52, pSinPe, true);
    edView.setFloat32(56, sigmoid(readFp16AsF32(recs[318])[0]), true);

    const crossLayerRecs = [];
    for (let l = 0; l < 8; l++) {
      const b = 238 + l * 10;
      crossLayerRecs.push(b);
      const cd = alloc(32);
      const cdv = new DataView(this.buf, cd, 32);
      // FUSED [CK(384); CV(512)] -> N=896!
      const ckvP = packConcatHadaU7([{ rec: recs[b + 2] }, { rec: recs[b + 3] }]);
      cdv.setInt32(0, ckvP.pW, true); cdv.setInt32(4, ckvP.pN, true);
      cdv.setInt32(16, writeF32(readFp16AsF32(recs[b + 7], true)), true);
      edView.setInt32(60 + l * 4, cd, true);
    }

    // 5. Decoder 8 layers with MAX_BEAMS=6 independent KV/hist slots per layer!
    const decAPre = readFp16AsF32(recs[217]), decAPost = readFp16AsF32(recs[218]), decARes = readFp16AsF32(recs[219]);
    const decBPre = readFp16AsF32(recs[220]), decBPost = readFp16AsF32(recs[221]), decBRes = readFp16AsF32(recs[222]);
    this.pDecDesc = alloc(128);
    const ddView = new DataView(this.buf, this.pDecDesc, 128);

    for (let l = 0; l < 8; l++) {
      const b = 1 + l * 27, cb0 = crossLayerRecs[l];
      const ld = alloc(160);
      const ldv = new DataView(this.buf, ld, 160);
      // FUSED Self [Q(384); K(96); V(128); G(512)] -> N=1120 & Cross [CQ(384); CG(512)] -> N=896!
      const qkvgP = packConcatHadaU7([{ rec: recs[b + 1] }, { rec: recs[b + 2] }, { rec: recs[b + 3] }, { rec: recs[b + 9] }]);
      const oP = packCqAsHadaU7(recs[b + 10]);
      const cqgP = packConcatHadaU7([{ rec: recs[cb0 + 1] }, { rec: recs[cb0 + 4] }]);
      const coP = packCqAsHadaU7(recs[cb0 + 5]);
      const mhcPtr = packMhcLayer(decAPre, decAPost, decARes, decBPre, decBPost, decBRes, recs[223], recs[224], recs[225], l, l);

      const qHist  = alloc(MAX_BEAMS * MAX_SEQ * 384 * 4);
      const kHist  = alloc(MAX_BEAMS * MAX_SEQ * 96 * 4);
      const vHist  = alloc(MAX_BEAMS * MAX_SEQ * 128 * 4);
      const selfKc = alloc(MAX_BEAMS * MAX_SEQ * 96 * 4);
      const selfVc = alloc(MAX_BEAMS * MAX_SEQ * 128 * 4);

      ldv.setInt32(0,   writeF32(readFp16AsF32(recs[b + 0], true)), true);
      ldv.setInt32(4,   qkvgP.pW, true); ldv.setInt32(8, qkvgP.pN, true);
      ldv.setInt32(28,  writeF32(readFp16AsF32(recs[b + 4])), true);
      ldv.setInt32(32,  writeF32(readFp16AsF32(recs[b + 5])), true);
      ldv.setInt32(36,  writeF32(readFp16AsF32(recs[b + 6])), true);
      ldv.setInt32(40,  writeF32(readFp16AsF32(recs[b + 7], true)), true);
      ldv.setInt32(44,  writeF32(readFp16AsF32(recs[b + 8], true)), true);
      ldv.setInt32(56,  oP.pW, true); ldv.setInt32(60, oP.pN, true);
      ldv.setInt32(64,  writeF32(readFp16AsF32(recs[b + 11], true)), true);
      ldv.setFloat32(68, sigmoid(readFp16AsF32(recs[b + 12])[0]), true);
      ldv.setInt32(72,  writeF32(readFp16AsF32(recs[cb0 + 0], true)), true);
      ldv.setInt32(76,  cqgP.pW, true); ldv.setInt32(80, cqgP.pN, true);
      ldv.setInt32(84,  writeF32(readFp16AsF32(recs[cb0 + 6], true)), true);
      ldv.setInt32(96,  coP.pW, true); ldv.setInt32(100, coP.pN, true);
      ldv.setInt32(104, writeF32(readFp16AsF32(recs[cb0 + 8], true)), true);
      ldv.setFloat32(108, sigmoid(readFp16AsF32(recs[cb0 + 9])[0]), true);
      ldv.setInt32(112, writeF32(readFp16AsF32(recs[b + 13], true)), true);
      ldv.setInt32(116, packHadaMLP(b + 14), true);
      ldv.setInt32(120, mhcPtr, true);
      ldv.setInt32(124, qHist, true); ldv.setInt32(128, kHist, true); ldv.setInt32(132, vHist, true);
      ldv.setInt32(136, selfKc, true); ldv.setInt32(140, selfVc, true);
      ldv.setInt32(144, l === 3 ? 0 : (l === 7 ? 1 : -1), true);
      ddView.setInt32(l * 4, ld, true);
    }
    ddView.setInt32(88, packMhcLayer(decAPre, decAPost, decARes, decBPre, decBPost, decBRes, recs[223], recs[224], recs[225], 0, 0), true);
    ddView.setInt32(92, packMhcLayer(decAPre, decAPost, decARes, decBPre, decBPost, decBRes, recs[223], recs[224], recs[225], 7, 1), true);

    const packEngram = (baseIdx) => {
      const ed = alloc(64);
      const dvE = new DataView(this.buf, ed, 64);
      const tabRec = recs[baseIdx];
      const packedBytes = 73728 * 32, normsBytes = 73728 * 2;
      const pPacked = alloc(packedBytes), pNorms = alloc(normsBytes);
      new Uint8Array(this.buf, pPacked, packedBytes).set(cactBytes.subarray(tabRec.toff, tabRec.toff + packedBytes));
      new Uint8Array(this.buf, pNorms, normsBytes).set(cactBytes.subarray(tabRec.toff + packedBytes, tabRec.toff + packedBytes + normsBytes));
      // FUSED [key_proj(512); value_proj(512)] -> N=1024!
      const kvP = packConcatHadaU7([{ rec: recs[baseIdx + 1] }, { rec: recs[baseIdx + 2] }]);
      const taps = writeF32(readFp16AsF32(recs[baseIdx + 3]));
      const vHist = alloc(MAX_BEAMS * MAX_SEQ * 512 * 4);
      dvE.setInt32(0, pPacked, true); dvE.setInt32(4, pNorms, true);
      dvE.setInt32(8, kvP.pW, true); dvE.setInt32(12, kvP.pN, true);
      dvE.setInt32(24, taps, true); dvE.setInt32(28, vHist, true);
      return ed;
    };
    ddView.setInt32(80, packEngram(228), true);
    ddView.setInt32(84, packEngram(232), true);

    const embRec = recs[0];
    const pEmbP = alloc(8199 * 256), pEmbN = alloc(8199 * 8);
    new Uint8Array(this.buf, pEmbP, 8199 * 256).set(cactBytes.subarray(embRec.toff, embRec.toff + 8199 * 256));
    new Uint8Array(this.buf, pEmbN, 8199 * 8).set(cactBytes.subarray(embRec.toff + 8199 * 256, embRec.toff + 8199 * 264));

    this.vocabMap = vocabKeepIds ? Int32Array.from(vocabKeepIds) : null;
    this.vocabNOrig = vocabKeepIds ? vocabKeepIds.length : 8192; // Only need text tokens [0..8191] for English-only LM head!
    const lmP = packCqAsHadaU7(embRec, this.vocabMap, 0, this.vocabNOrig);
    this.vEff = lmP.Npad;

    ddView.setInt32(32, writeF32(readFp16AsF32(recs[236], true)), true);
    ddView.setInt32(36, p1, true); ddView.setInt32(40, p2, true);
    ddView.setInt32(44, pRopeCos, true); ddView.setInt32(48, pRopeSin, true);
    ddView.setInt32(52, pEmbP, true); ddView.setInt32(56, pEmbN, true);
    ddView.setInt32(60, lmP.pW, true); ddView.setInt32(64, lmP.pN, true); ddView.setInt32(68, this.vEff, true);
    ddView.setInt32(72, pCb2, true); ddView.setInt32(76, pCb4, true);

    // 6. Workspaces (with ALIASED stem scratch & per-worker 16KB scratch!)
    this.pPcm = alloc(30 * 16000 * 4);
    this.pMel = alloc(3008 * 80 * 4);
    this.pStemOut = alloc(MAX_T_ENC * 512 * 4);
    this.pEncOut = alloc(MAX_T_ENC * 512 * 4);
    this.pWs = alloc(96); // Descriptor stays OUTSIDE the aliased arena!
    const wsI32 = new Int32Array(this.buf, this.pWs, 24);
    // Shared 39 MB arena: used as (pStemA + pStemB) during run_stem, then as (pCkAll + pCvAll + ws buffers) during encode/decode!
    const arenaStart = ptr;
    this.pStemA = arenaStart; // 30.8 MB (1504 * 40 * 128 * 4)
    this.pStemB = align64(this.pStemA + 1504 * 40 * 128 * 4); // 7.8 MB
    const stemEnd = align64(this.pStemB + 760 * 20 * 128 * 4);

    ptr = arenaStart;
    this.pCkAll = alloc(8 * MAX_T_ENC * 384 * 4); // 4.7 MB
    this.pCvAll = alloc(8 * MAX_T_ENC * 512 * 4); // 6.3 MB
    wsI32[0]  = alloc(MAX_T_ENC * 4 * 512 * 4);
    wsI32[1]  = alloc(MAX_T_ENC * 512 * 4);
    wsI32[2]  = alloc(MAX_T_ENC * 512 * 4);
    wsI32[3]  = alloc(MAX_T_ENC * 512 * 4);
    wsI32[4]  = alloc(MAX_T_ENC * 384 * 4);
    wsI32[5]  = alloc(MAX_T_ENC * 96 * 4);
    wsI32[6]  = alloc(MAX_T_ENC * 128 * 4);
    wsI32[7]  = alloc(MAX_T_ENC * 1024 * 4);
    wsI32[8]  = alloc(MAX_T_ENC * 2048 * 4);
    wsI32[9]  = alloc(MAX_T_ENC * 24 * 4); // fused hall_buf [J, 24]
    wsI32[10] = alloc(MAX_T_ENC * 4 * 4);
    wsI32[11] = alloc(MAX_T_ENC * 16 * 4);
    const encWsEnd = ptr;
    // Advance ptr past the larger of stemEnd and encWsEnd
    ptr = Math.max(stemEnd, encWsEnd);

    // Non-aliased scratch (used by BOTH stem and encoder/decoder + 8 workers!)
    wsI32[12] = alloc(16 * 16384);   // 16KB per worker (up to 16 threads)
    wsI32[13] = alloc(16384 * 128);  // xq
    wsI32[14] = alloc(16384 * 4);    // sx
    wsI32[15] = alloc(16384 * 4);    // sumx
    wsI32[16] = alloc(16 * 512 * 4); // ek0
    wsI32[17] = alloc(16 * 512 * 4); // ev0
    wsI32[18] = alloc(16 * 512 * 4); // ek1
    wsI32[19] = alloc(16 * 512 * 4); // ev1
    this.pScratch = wsI32[12]; this.pXq = wsI32[13]; this.pSx = wsI32[14]; this.pSumx = wsI32[15];

    this.pTokens = alloc(MAX_BEAMS * MAX_SEQ * 4); // 6 beam token buffers (stride 1280 B)
    this.pBeamSlots = alloc(64);
    this.pTopIds = alloc(64);
    this.pTopLps = alloc(64);
    this.topIdsView = new Int32Array(this.buf, this.pTopIds, 16);
    this.topLpsView = new Float32Array(this.buf, this.pTopLps, 16);
    this.pLogits = alloc(16 * 8200 * 4);
    this.pXattn = alloc(8 * 16 * 8 * MAX_T_ENC * 4); // cross-attention capture for up to J=16 across all 8 layers x 8 heads!
    this.pLayers8 = writeI32(new Int32Array([0, 1, 2, 3, 4, 5, 6, 7]));
    this.pLayers2 = writeI32(new Int32Array([0, 7]));

    if (ptr > this.buf.byteLength) {
      throw new Error(`Memory overflow: need ${Math.ceil(ptr/65536)} pages, have ${this.buf.byteLength/65536}`);
    }
    this.totalMemBytes = ptr;
    this.loadMs = performance.now() - t0;
    this.workers = [];
  }

  async startWorkers() {
    if (this.threads <= 1) return;
    const workerFile = path.join(path.dirname(new URL(import.meta.url).pathname), 'whistle_worker.mjs');
    for (let tid = 1; tid < this.threads; tid++) {
      this.workers.push(new Worker(workerFile, {
        workerData: { wasmBytes: this.wasmBytes, mem: this.mem, ctrl: this.pCtrl, tid },
      }));
    }
    await new Promise((r) => setTimeout(r, 60));
  }

  async close() {
    if (this.workers.length) {
      Atomics.store(this.ctrlI32, 0, -1);
      await Promise.all(this.workers.map((w) => new Promise((r) => w.once('exit', r))));
      this.workers = [];
    }
  }

  computeGain(pcm) {
    const nch = Math.floor(pcm.length / 320);
    if (nch <= 0) return 1.0;
    const r = new Float32Array(nch);
    for (let c = 0; c < nch; c++) {
      let s = 0; const base = c * 320;
      for (let i = 0; i < 320; i++) s += pcm[base + i] * pcm[base + i];
      r[c] = Math.sqrt(s / 320);
    }
    r.sort();
    const p99 = r[Math.floor((nch - 1) * 0.99)];
    return p99 > 1e-6 ? 0.1 / p99 : 1.0;
  }

  encode(pcm, { decLayers = 8, applyGain = true } = {}) {
    const n = Math.min(pcm.length, 30 * 16000);
    new Float32Array(this.buf, this.pPcm, n).set(pcm.subarray(0, n));
    const gain = applyGain ? this.computeGain(pcm.subarray(0, n)) : 1.0;
    const ctrl = this.threads > 1 ? this.pCtrl : 0;
    const t0 = performance.now();
    const tMel = this.E.compute_log_mel(ctrl, this.pPcm, n, gain, this.pFbSparse, this.pFftTab, this.pMel, this.pScratch);
    const t1 = performance.now();
    const tEnc = this.E.run_stem(ctrl, this.pMel, tMel, this.pStemDesc, this.pStemOut, this.pStemA, this.pStemB, this.pScratch, this.pXq, this.pSx, this.pSumx);
    const t2 = performance.now();
    this.E.run_encoder(ctrl, this.pStemOut, tEnc, this.pEncDesc, this.pWs, this.pEncOut, this.pCkAll, this.pCvAll, decLayers);
    const t3 = performance.now();
    return { tMel, tEnc, melMs: t1 - t0, stemMs: t2 - t1, encMs: t3 - t2, totalMs: t3 - t0 };
  }

  _argmax(logitsPtr) {
    const idx = this.E.argmax_f32(logitsPtr, this.vocabNOrig);
    return this.vocabMap ? this.vocabMap[idx] : idx;
  }

  _logSoftmaxTopK(logitsPtr, K) {
    const top1Prob = this.E.logsoftmax_topk(logitsPtr, this.vocabNOrig, K, this.pTopIds, this.pTopLps);
    const top = new Array(K);
    const vm = this.vocabMap;
    for (let i = 0; i < K; i++) {
      const rawId = this.topIdsView[i];
      top[i] = { id: vm ? vm[rawId] : rawId, lp: this.topLpsView[i] };
    }
    top.top1Prob = top1Prob;
    return top;
  }

  // 1. Fast Greedy (8L, zero-spill gemv4)
  transcribeGreedy(pcm, { language = 'en', onToken = null } = {}) {
    const t0 = performance.now();
    const enc = this.encode(pcm, { decLayers: 8 });
    const tok0 = new Int32Array(this.buf, this.pTokens, MAX_SEQ);
    const bSlots = new Int32Array(this.buf, this.pBeamSlots, 8);
    const ctrl = this.threads > 1 ? this.pCtrl : 0;
    tok0[0] = BOS; tok0[1] = LANG0 + LANGS.indexOf(language);
    bSlots[0] = 0;
    const tDec0 = performance.now();
    this.E.run_decoder_step(ctrl, this.pTokens, this.pBeamSlots, 0, 0, 2, enc.tEnc, this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers8, 8, 0, this.pLogits, 0, 2);
    let nextTok = this._argmax(this.pLogits);
    const ttftMs = performance.now() - t0;
    const ids = [];
    const maxTok = Math.min(MAX_SEQ - 3, 16 + Math.ceil(enc.tMel / 100) * 12);
    let pos = 2;
    while (nextTok !== EOS && ids.length < maxTok) {
      ids.push(nextTok);
      if (onToken) onToken(nextTok);
      tok0[pos] = nextTok;
      this.E.run_decoder_step(ctrl, this.pTokens, this.pBeamSlots, 0, pos, 1, enc.tEnc, this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers8, 8, 0, this.pLogits, 0, 1);
      nextTok = this._argmax(this.pLogits);
      pos++;
    }
    const decMs = performance.now() - tDec0;
    return { text: this.tokenizer.decode(ids), ids, ttftMs, decMs, totalMs: performance.now() - t0, decTps: (ids.length + 1) / (decMs / 1000), enc };
  }

  // 2. Zero-Copy 2L -> 8L Self-Speculative Decoding (Slot 0 = 8L, Slot 5 = 2L draft!)
  transcribeSpeculative(pcm, { language = 'en', K = 6, onToken = null } = {}) {
    const t0 = performance.now();
    const enc = this.encode(pcm, { decLayers: 8 });
    const tok8 = new Int32Array(this.buf, this.pTokens, MAX_SEQ);
    const tok2 = new Int32Array(this.buf, this.pTokens + 5 * 1280, MAX_SEQ);
    const bSlots = new Int32Array(this.buf, this.pBeamSlots, 8);
    const ctrl = this.threads > 1 ? this.pCtrl : 0;
    const langId = LANG0 + LANGS.indexOf(language);
    tok8[0] = BOS; tok8[1] = langId;
    tok2[0] = BOS; tok2[1] = langId;

    const tDec0 = performance.now();
    // Prefill 8L in slot 0 (lm_mode=2: last token only!)
    bSlots[0] = 0;
    this.E.run_decoder_step(ctrl, this.pTokens, this.pBeamSlots, 0, 0, 2, enc.tEnc, this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers8, 8, 0, this.pLogits, 0, 2);
    let curTok = this._argmax(this.pLogits);
    const ttftMs = performance.now() - t0;

    // Prefill 2L in slot 5 in ONE batched call with lm_mode=0 (skips LM head completely!)
    bSlots[0] = 5;
    this.E.run_decoder_step(ctrl, this.pTokens, this.pBeamSlots, 0, 0, 2, enc.tEnc, this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers2, 2, 1, 0, 0, 0);

    const ids = [];
    const maxTok = Math.min(MAX_SEQ - K - 3, 16 + Math.ceil(enc.tMel / 100) * 12);
    let pos = 2, draftTot = 0, draftAcc = 0, verifCalls = 0;

    while (curTok !== EOS && ids.length < maxTok) {
      ids.push(curTok);
      if (onToken) onToken(curTok);
      const drafted = [];
      let dTok = curTok;
      bSlots[0] = 5;
      for (let k = 0; k < K && ids.length + k < maxTok; k++) {
        tok2[pos + k] = dTok;
        this.E.run_decoder_step(ctrl, this.pTokens, this.pBeamSlots, 1, pos + k, 1, enc.tEnc, this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers2, 2, 1, this.pLogits, 0, 1);
        dTok = this._argmax(this.pLogits);
        drafted.push(dTok);
        if (dTok === EOS) break;
      }

      // Verify [curTok, ...drafted] in slot 0 with ONE parallel 8L call!
      bSlots[0] = 0;
      tok8[pos] = curTok;
      for (let k = 0; k < drafted.length; k++) tok8[pos + 1 + k] = drafted[k];
      const J = 1 + drafted.length;
      this.E.run_decoder_step(ctrl, this.pTokens, this.pBeamSlots, 0, pos, J, enc.tEnc, this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers8, 8, 0, this.pLogits, 0, 1);
      verifCalls++;

      let acc = 0;
      let nextTok = this._argmax(this.pLogits);
      for (let k = 0; k < drafted.length; k++) {
        draftTot++;
        if (nextTok === drafted[k]) {
          draftAcc++; acc++;
          if (nextTok === EOS) { curTok = EOS; break; }
          ids.push(nextTok);
          if (onToken) onToken(nextTok);
          nextTok = this._argmax(this.pLogits + (k + 1) * this.vEff * 4);
        } else break;
      }
      if (curTok !== EOS) curTok = nextTok;
      pos += 1 + acc;
    }
    const decMs = performance.now() - tDec0;
    return { text: this.tokenizer.decode(ids), ids, ttftMs, decMs, totalMs: performance.now() - t0, decTps: (ids.length + 1) / (decMs / 1000), draftTot, draftAcc, verifCalls, enc };
  }

  // 3. TRUE BATCHED MULTI-BEAM SEARCH IN WAT (B = 2..5 beams evaluated in ONE J=B call!)
  transcribeBeamBatched(pcm, { language = 'en', beamSize = 5, lenAlpha = 0.6, adaptiveThresh = 0, collapseMargin = 2.0, wantTimestamps = false } = {}) {
    const t0 = performance.now();
    const enc = this.encode(pcm, { decLayers: 8 });
    const bSlots = new Int32Array(this.buf, this.pBeamSlots, 8);
    const ctrl = this.threads > 1 ? this.pCtrl : 0;
    const langId = LANG0 + LANGS.indexOf(language);
    const maxTok = Math.min(MAX_SEQ - 3, 16 + Math.ceil(enc.tMel / 100) * 12);
    const normScore = (b) => b.score / Math.pow((5 + b.ids.length) / 6, lenAlpha);

    const tDec0 = performance.now();
    const tok0 = new Int32Array(this.buf, this.pTokens, MAX_SEQ);
    tok0[0] = BOS; tok0[1] = langId;
    bSlots[0] = 0;
    this.E.run_decoder_step(ctrl, this.pTokens, this.pBeamSlots, 0, 0, 2, enc.tEnc, this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers8, 8, 0, this.pLogits, 0, 2);
    const initTop = this._logSoftmaxTopK(this.pLogits, beamSize);
    const ttftMs = performance.now() - t0;

    const initK = (adaptiveThresh > 0 && initTop.top1Prob >= adaptiveThresh) ? 1 : Math.min(beamSize, initTop.length);
    let active = [];
    let finished = [];
    for (let k = 0; k < initK; k++) {
      const t = initTop[k];
      if (t.id === EOS) { finished.push({ ids: [], score: t.lp }); continue; }
      const slot = active.length;
      if (slot > 0) this.E.copy_beam_slot(this.pDecDesc, this.pTokens, 0, slot, 2, 8);
      new Int32Array(this.buf, this.pTokens + slot * 1280, MAX_SEQ)[2] = t.id;
      active.push({ slot, ids: [t.id], score: t.lp });
    }

    let batCalls = 1, totalBeamToks = 2;

    for (let step = 0; step < maxTok && active.length > 0; step++) {
      const pos = step + 2;
      const B = active.length;
      for (let i = 0; i < B; i++) bSlots[i] = active[i].slot;
      this.E.run_decoder_step(ctrl, this.pTokens, this.pBeamSlots, 1, pos, B, enc.tEnc, this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers8, 8, 0, this.pLogits, wantTimestamps && B === 1 ? this.pXattn : 0, 1);
      batCalls++; totalBeamToks += B;

      const cands = [];
      for (let i = 0; i < B; i++) {
        const b = active[i];
        const top = this._logSoftmaxTopK(this.pLogits + i * this.vEff * 4, beamSize);
        const expandK = (adaptiveThresh > 0 && B === 1 && top.top1Prob >= adaptiveThresh) ? 1 : beamSize;
        for (let k = 0; k < Math.min(expandK, top.length); k++) {
          const t = top[k];
          const sc = b.score + t.lp;
          if (t.id === EOS) finished.push({ ids: b.ids, score: sc });
          else cands.push({ parentSlot: b.slot, ids: [...b.ids, t.id], score: sc, tok: t.id });
        }
      }
      cands.sort((a, b) => normScore(b) - normScore(a));
      let nextB = Math.min(beamSize, cands.length);
      if (adaptiveThresh > 0 && nextB >= 2 && (cands[0].score - cands[1].score > collapseMargin)) {
        nextB = 1;
      }
      const kept = cands.slice(0, nextB);

      const usedSlots = new Set();
      const assigned = new Array(kept.length).fill(-1);
      for (let i = 0; i < kept.length; i++) {
        if (!usedSlots.has(kept[i].parentSlot)) { assigned[i] = kept[i].parentSlot; usedSlots.add(assigned[i]); }
      }
      const copies = [];
      for (let i = 0; i < kept.length; i++) {
        if (assigned[i] === -1) {
          let free = 0; while (usedSlots.has(free)) free++;
          assigned[i] = free; usedSlots.add(free);
          copies.push({ src: kept[i].parentSlot, dst: free });
        }
      }
      for (const cp of copies) this.E.copy_beam_slot(this.pDecDesc, this.pTokens, cp.src, cp.dst, pos + 1, 8);
      active = kept.map((c, i) => {
        const slot = assigned[i];
        new Int32Array(this.buf, this.pTokens + slot * 1280, MAX_SEQ)[pos + 1] = c.tok;
        return { slot, ids: c.ids, score: c.score };
      });

      if (finished.length >= beamSize) {
        finished.sort((a, b) => normScore(b) - normScore(a));
        if (!active.length || normScore(finished[0]) >= normScore(active[0])) break;
      }
    }

    const all = finished.length ? finished : active;
    all.sort((a, b) => normScore(b) - normScore(a));
    const best = all[0] || { ids: [] };
    const decMs = performance.now() - tDec0;
    return { text: this.tokenizer.decode(best.ids), ids: best.ids, ttftMs, decMs, totalMs: performance.now() - t0, decTps: (best.ids.length + 1) / (decMs / 1000), batCalls, totalBeamToks, enc };
  }

  _extractAlignFrame(j, J, T_enc, alignHeads) {
    const xv = new Float32Array(this.buf, this.pXattn, 8 * J * 8 * T_enc);
    const nH = alignHeads.length;
    if (nH === 1) {
      const [l, h] = alignHeads[0];
      const off = ((l * J * 8) + (j * 8 + h)) * T_enc;
      let bt = 0, bv = -1;
      for (let t = 0; t < T_enc; t++) {
        const v = xv[off + t];
        if (v > bv) { bv = v; bt = t; }
      }
      return bt;
    }
    const frames = new Float32Array(nH);
    for (let hi = 0; hi < nH; hi++) {
      const [l, h] = alignHeads[hi];
      const off = ((l * J * 8) + (j * 8 + h)) * T_enc;
      let bt = 0, bv = -1;
      for (let t = 0; t < T_enc; t++) {
        const v = xv[off + t];
        if (v > bv) { bv = v; bt = t; }
      }
      frames[hi] = bt;
    }
    frames.sort();
    return nH & 1 ? frames[nH >> 1] : 0.5 * (frames[(nH >> 1) - 1] + frames[nH >> 1]);
  }

  // 4. ULTIMATE HYBRID V4: 2L->8L Speculative Decoding on Confident Spans + Batched Beam Search on Uncertain Spans!
  //    Supports `prefixIds` for ultra-fast batched Prefix-Forced Streaming + optional zero-overhead AlignAtt `wantAlignment`!
  transcribeHybridSpecBeam(pcm, { language = 'en', beamSize = 5, probThresh = 0.80, collapseMargin = 2.5, collapseStreak = 3, specK = 6, lenAlpha = 0.6, prefixIds = [], wantAlignment = false, alignHeads = [[4, 4]], onToken = null } = {}) {
    const t0 = performance.now();
    const enc = this.encode(pcm, { decLayers: 8 });
    const bSlots = new Int32Array(this.buf, this.pBeamSlots, 8);
    const tok0 = new Int32Array(this.buf, this.pTokens, MAX_SEQ);
    const tok2 = new Int32Array(this.buf, this.pTokens + 5 * 1280, MAX_SEQ);
    const ctrl = this.threads > 1 ? this.pCtrl : 0;
    const langId = LANG0 + LANGS.indexOf(language);
    const maxTok = Math.min(MAX_SEQ - specK - 3, 16 + Math.ceil(enc.tMel / 100) * 12);
    const normScore = (b) => b.score / Math.pow((5 + b.ids.length) / 6, lenAlpha);
    const xattnPtr = wantAlignment ? this.pXattn : 0;
    const slotFrames = wantAlignment ? Array.from({ length: MAX_BEAMS }, () => new Float32Array(MAX_SEQ)) : null;
    const copySlot = (src, dst, len) => {
      this.E.copy_beam_slot(this.pDecDesc, this.pTokens, src, dst, len, 8);
      if (slotFrames && src !== dst) slotFrames[dst].set(slotFrames[src].subarray(0, len));
    };

    const tDec0 = performance.now();
    const P = Math.min(prefixIds.length, Math.max(0, maxTok - 4));
    const prefillLen = 2 + P;
    tok0[0] = BOS; tok0[1] = langId;
    tok2[0] = BOS; tok2[1] = langId;
    for (let i = 0; i < P; i++) { tok0[2 + i] = prefixIds[i]; tok2[2 + i] = prefixIds[i]; }

    // Batched 8L prefill in slot 0 (chunks <= 16, lm_mode=0 except last chunk lm_mode=2!)
    bSlots[0] = 0;
    for (let p = 0; p < prefillLen; ) {
      const chunk = Math.min(16, prefillLen - p);
      const isLast = (p + chunk >= prefillLen);
      this.E.run_decoder_step(ctrl, this.pTokens, this.pBeamSlots, 0, p, chunk, enc.tEnc, this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers8, 8, 0, isLast ? this.pLogits : 0, xattnPtr, isLast ? 2 : 0);
      if (slotFrames) {
        for (let j = 0; j < chunk; j++) slotFrames[0][p + j] = this._extractAlignFrame(j, chunk, enc.tEnc, alignHeads);
      }
      p += chunk;
    }
    const initTop = this._logSoftmaxTopK(this.pLogits, beamSize);
    const ttftMs = performance.now() - t0;

    // Batched 2L prefill in slot 5 (lm_mode=0 -> ZERO LM head!)
    let draftSyncedPos = prefillLen;
    bSlots[0] = 5;
    for (let p = 0; p < prefillLen; ) {
      const chunk = Math.min(16, prefillLen - p);
      this.E.run_decoder_step(ctrl, this.pTokens, this.pBeamSlots, 0, p, chunk, enc.tEnc, this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers2, 2, 1, 0, 0, 0);
      p += chunk;
    }

    const syncDraft2L = (srcSlot, upToPos) => {
      const srcTok = new Int32Array(this.buf, this.pTokens + srcSlot * 1280, MAX_SEQ);
      let firstDiff = prefillLen;
      while (firstDiff < draftSyncedPos && firstDiff < upToPos && tok2[firstDiff] === srcTok[firstDiff]) firstDiff++;
      if (firstDiff >= upToPos) { draftSyncedPos = upToPos; return; }
      for (let p = firstDiff; p < upToPos; p++) tok2[p] = srcTok[p];
      bSlots[0] = 5;
      let p = firstDiff;
      while (p < upToPos) {
        const chunk = Math.min(16, upToPos - p);
        this.E.run_decoder_step(ctrl, this.pTokens, this.pBeamSlots, 0, p, chunk, enc.tEnc, this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers2, 2, 1, 0, 0, 0);
        p += chunk;
      }
      draftSyncedPos = upToPos;
    };

    const baseIds = P > 0 ? prefixIds.slice(0, P) : [];
    let active = [];
    let finished = [];
    const snapshotFrames = (slot, nIds) => (slotFrames ? Array.from(slotFrames[slot].subarray(1, 1 + nIds)) : null);
    const initConf = initTop.top1Prob >= probThresh;
    const initK = initConf ? 1 : Math.min(beamSize, initTop.length);
    for (let k = 0; k < initK; k++) {
      const t = initTop[k];
      if (t.id === EOS) { finished.push({ ids: [...baseIds], score: t.lp, frames: snapshotFrames(0, baseIds.length) }); continue; }
      const slot = active.length;
      if (slot > 0) copySlot(0, slot, prefillLen);
      new Int32Array(this.buf, this.pTokens + slot * 1280, MAX_SEQ)[prefillLen] = t.id;
      active.push({ slot, ids: [...baseIds, t.id], score: t.lp });
    }

    let pos = prefillLen, specSteps = 0, beamSteps = 0, beamConfStreak = 0;
    while (active.length > 0 && pos < maxTok + 2) {
      if (active.length === 1) {
        beamConfStreak = 0;
        const b = active[0];
        if (b.slot !== 0) {
          copySlot(b.slot, 0, pos + 1);
          b.slot = 0;
        }
        syncDraft2L(0, pos);
        const curTok = tok0[pos];
        const drafted = [];
        let dTok = curTok;
        bSlots[0] = 5;
        for (let k = 0; k < specK && pos + k < maxTok + 1; k++) {
          tok2[pos + k] = dTok;
          this.E.run_decoder_step(ctrl, this.pTokens, this.pBeamSlots, 1, pos + k, 1, enc.tEnc, this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers2, 2, 1, this.pLogits, 0, 1);
          dTok = this._argmax(this.pLogits);
          drafted.push(dTok);
          if (dTok === EOS) break;
        }
        bSlots[0] = 0;
        tok0[pos] = curTok;
        for (let k = 0; k < drafted.length; k++) tok0[pos + 1 + k] = drafted[k];
        const J = 1 + drafted.length;
        this.E.run_decoder_step(ctrl, this.pTokens, this.pBeamSlots, 0, pos, J, enc.tEnc, this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers8, 8, 0, this.pLogits, xattnPtr, 1);
        if (slotFrames) {
          for (let k = 0; k < J; k++) slotFrames[0][pos + k] = this._extractAlignFrame(k, J, enc.tEnc, alignHeads);
        }
        specSteps++;

        let branched = false;
        for (let k = 0; k < J; k++) {
          const top = this._logSoftmaxTopK(this.pLogits + k * this.vEff * 4, beamSize);
          if (top.top1Prob < probThresh) {
            const curPos = pos + k;
            const cands = [];
            for (const t of top) {
              const sc = b.score + t.lp;
              if (t.id === EOS) finished.push({ ids: [...b.ids], score: sc, frames: snapshotFrames(0, b.ids.length) });
              else cands.push({ ids: [...b.ids, t.id], score: sc, tok: t.id });
            }
            cands.sort((a, b2) => normScore(b2) - normScore(a));
            const kept = cands.slice(0, beamSize);
            active = kept.map((c, i) => {
              if (i > 0) copySlot(0, i, curPos + 1);
              new Int32Array(this.buf, this.pTokens + i * 1280, MAX_SEQ)[curPos + 1] = c.tok;
              return { slot: i, ids: c.ids, score: c.score };
            });
            pos = curPos + 1;
            draftSyncedPos = Math.min(draftSyncedPos, pos);
            branched = true;
            break;
          }
          const tok = top[0].id;
          b.score += top[0].lp;
          if (tok === EOS) {
            finished.push({ ids: [...b.ids], score: b.score, frames: snapshotFrames(0, b.ids.length) });
            active = [];
            branched = true;
            break;
          }
          b.ids.push(tok);
          if (onToken) onToken(tok);
          if (k < drafted.length && tok === drafted[k]) {
            continue;
          } else {
            tok0[pos + k + 1] = tok;
            pos = pos + k + 1;
            draftSyncedPos = pos;
            branched = true;
            break;
          }
        }
        if (!branched) {
          pos += J;
          draftSyncedPos = pos;
        }
        continue;
      }

      // BEAM PATH: B > 1 beams evaluated in ONE batched J=B WAT call!
      const B = active.length;
      const prevTopSlot = active[0].slot;
      for (let i = 0; i < B; i++) bSlots[i] = active[i].slot;
      this.E.run_decoder_step(ctrl, this.pTokens, this.pBeamSlots, 1, pos, B, enc.tEnc, this.pDecDesc, this.pWs, this.pCkAll, this.pCvAll, this.pLayers8, 8, 0, this.pLogits, xattnPtr, 1);
      if (slotFrames) {
        for (let i = 0; i < B; i++) slotFrames[active[i].slot][pos] = this._extractAlignFrame(i, B, enc.tEnc, alignHeads);
      }
      beamSteps++;

      const cands = [];
      for (let i = 0; i < B; i++) {
        const b = active[i];
        const top = this._logSoftmaxTopK(this.pLogits + i * this.vEff * 4, beamSize);
        for (const t of top) {
          const sc = b.score + t.lp;
          if (t.id === EOS) finished.push({ ids: b.ids, score: sc, frames: snapshotFrames(b.slot, b.ids.length) });
          else cands.push({ parentSlot: b.slot, ids: [...b.ids, t.id], score: sc, tok: t.id, stepProb: top.top1Prob });
        }
      }
      cands.sort((a, b) => normScore(b) - normScore(a));
      let nextB = Math.min(beamSize, cands.length);
      if (nextB >= 2) {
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
      const usedSlots = new Set();
      const assigned = new Array(kept.length).fill(-1);
      for (let i = 0; i < kept.length; i++) {
        if (!usedSlots.has(kept[i].parentSlot)) { assigned[i] = kept[i].parentSlot; usedSlots.add(assigned[i]); }
      }
      const copies = [];
      for (let i = 0; i < kept.length; i++) {
        if (assigned[i] === -1) {
          let free = 0; while (usedSlots.has(free)) free++;
          assigned[i] = free; usedSlots.add(free);
          copies.push({ src: kept[i].parentSlot, dst: free });
        }
      }
      for (const cp of copies) copySlot(cp.src, cp.dst, pos + 1);
      active = kept.map((c, i) => {
        const slot = assigned[i];
        new Int32Array(this.buf, this.pTokens + slot * 1280, MAX_SEQ)[pos + 1] = c.tok;
        return { slot, ids: c.ids, score: c.score };
      });
      pos++;
      if (finished.length >= beamSize) {
        finished.sort((a, b) => normScore(b) - normScore(a));
        if (!active.length || normScore(finished[0]) >= normScore(active[0])) break;
      }
    }

    const all = finished.length ? finished : active.map((b) => ({ ...b, frames: snapshotFrames(b.slot, b.ids.length) }));
    all.sort((a, b) => normScore(b) - normScore(a));
    const best = all[0] || { ids: [], frames: null };
    const decMs = performance.now() - tDec0;
    return { text: this.tokenizer.decode(best.ids), ids: best.ids, tokenFrames: best.frames, ttftMs, decMs, totalMs: performance.now() - t0, decTps: (best.ids.length + 1) / (decMs / 1000), specSteps, beamSteps, enc };
  }
}
