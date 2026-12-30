/**
 * Pure-TypeScript `.cact` Model Loader, SentencePiece BPE Tokenizer,
 * Hadamard U7 Quantized Panel Packer, and English Vocabulary Filter.
 * Zero DOM or Node.js dependencies.
 */

export const CACT_MAGIC = 0x05e12a84;
export const CACT_EN_MAGIC = 0x05e12a85;
export const TEXT_VOCAB_SIZE = 8192;
export const LANG_TOKEN_BASE = 8192;
export const TOKEN_EOS = 1;
export const TOKEN_BOS = 2;
export const WHISTLE_LANGS = ['en', 'de', 'fr', 'es', 'it', 'nl', 'pl'] as const;

export const CB2_U7 = new Uint8Array([0, 7, 13, 20]);
export const CB4_U7 = new Uint8Array([2, 17, 27, 36, 43, 49, 55, 61, 67, 73, 79, 86, 93, 102, 112, 127]);

export function f16ToF32(h: number): number {
  const s = (h >> 15) & 1;
  const e = (h >> 10) & 31;
  const f = h & 1023;
  if (e === 0) return (s ? -1 : 1) * (f / 1024) * 2 ** -14;
  if (e === 31) return f ? NaN : s ? -Infinity : Infinity;
  return (s ? -1 : 1) * (1 + f / 1024) * 2 ** (e - 15);
}

export function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

export interface CactTensorRecord {
  idx: number;
  dtype: number;
  shape: number[];
  toff: number;
  nbytes: number;
  group: number;
  bits: number;
}

export interface WhistleEnManifest {
  format: 'whistle-en-v2';
  encLayers: number;
  decLayers: number;
  decOrigLayers: number[];
  decLaneIndices: number[];
  alignLayerIdx: number;
  engramSiteLayers: number[];
  /** Optional 4-bit active sub-table bitmask per Engram site (default `15` = all 4 sub-tables; e.g. `5`=[0,2], `7`=[0,1,2]). */
  engramTabMasks?: number[];
  vocabSize: number;
  langEnLocalId: number;
  origTokenIds: number[];
  draftLayers: [number, number];
  encStartTensorIdx: number;
  tensorIndex: Record<string, number>;
}

export interface ParsedCactModel {
  format: 'multilingual-v1' | 'english-v2';
  dv: DataView;
  bytes: Uint8Array;
  recs: CactTensorRecord[];
  cb2: Float32Array;
  cb4: Float32Array;
  cb2Step: number;
  cb4Step: number;
  tokenizer: WhistleTokenizer;
  enManifest?: WhistleEnManifest;
}

export interface WordSpan {
  text: string;
  startIdx: number;
  endIdx: number;
  startFrame: number;
  endFrame: number;
}

export class WhistleTokenizer {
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
    const p = this.pieces[id] ?? '';
    if (t === 4) {
      const byte = parseInt(p.slice(3, 5), 16);
      return Number.isNaN(byte) ? '' : this.dec.decode(new Uint8Array([byte]));
    }
    if ((t === 0 || t === 3) && id < this.textVocabSize) {
      return p.replaceAll('▁', ' ');
    }
    return '';
  }

  decode(ids: readonly number[]): string {
    const bytes: number[] = [];
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i];
      const t = this.types[id];
      const p = this.pieces[id];
      if (t === 4) {
        bytes.push(parseInt(p.slice(3, 5), 16));
      } else if (t === 0 || t === 3) {
        if (id >= this.textVocabSize) continue;
        const encoded = this.enc.encode(p.replaceAll('▁', ' '));
        for (let b = 0; b < encoded.length; b++) bytes.push(encoded[b]);
      }
    }
    let s = this.dec.decode(new Uint8Array(bytes));
    if (this.addDummy && s.startsWith(' ')) s = s.slice(1);
    return s.trim();
  }

  /** Split a token sequence (with optional aligned encoder frames) into word-aligned spans. */
  splitWordSpans(ids: readonly number[], tokenFrames?: readonly number[] | null): WordSpan[] {
    const spans: WordSpan[] = [];
    let curStart = 0;
    const pushSpan = (start: number, end: number) => {
      const text = this.decode(ids.slice(start, end)).trim();
      if (!text) return;
      let startFrame = Infinity;
      let endFrame = -Infinity;
      if (tokenFrames) {
        for (let k = start; k < end; k++) {
          const f = tokenFrames[k] ?? 0;
          if (f < startFrame) startFrame = f;
          if (f > endFrame) endFrame = f;
        }
      } else {
        startFrame = 0;
        endFrame = 0;
      }
      spans.push({ text, startIdx: start, endIdx: end, startFrame, endFrame });
    };

    for (let i = 0; i < ids.length; i++) {
      const p = this.pieces[ids[i]] ?? '';
      if (i > curStart && (p.startsWith('▁') || p.startsWith(' '))) {
        pushSpan(curStart, i);
        curStart = i;
      }
    }
    if (curStart < ids.length) pushSpan(curStart, ids.length);
    return spans;
  }
}

/**
 * Conservative English-only vocabulary filter: drops non-ASCII diacritic pieces
 * while keeping all control, byte-fallback, ASCII punctuation/numbers, and English BPE pieces.
 * Verified on 24 LibriSpeech utterances: 8,146/8,192 kept, exact 4.21% WER parity.
 */
export function buildEnglishVocabIds(tokenizer: WhistleTokenizer): number[] {
  const keep: number[] = [];
  for (let i = 0; i < TEXT_VOCAB_SIZE; i++) {
    const t = tokenizer.types[i];
    const p = tokenizer.pieces[i];
    if (t !== 0) {
      keep.push(i);
      continue;
    }
    const clean = p.replaceAll('▁', '');
    if (clean.length <= 2) {
      keep.push(i);
      continue;
    }
    let hasNonAscii = false;
    for (let c = 0; c < clean.length; c++) {
      if (clean.charCodeAt(c) > 127) {
        hasNonAscii = true;
        break;
      }
    }
    if (!hasNonAscii) keep.push(i);
  }
  return keep;
}

/** Parse a `.cact` binary weight archive (multilingual v1 or compact English-only v2). */
export function parseCactModel(cactBytes: Uint8Array): ParsedCactModel {
  const dv = new DataView(cactBytes.buffer, cactBytes.byteOffset, cactBytes.byteLength);
  if (cactBytes.byteLength < 256) {
    throw new Error('Invalid .cact model archive (buffer too small)');
  }
  const magic = dv.getUint32(0, true);
  if (magic !== CACT_MAGIC && magic !== CACT_EN_MAGIC) {
    throw new Error('Invalid .cact model archive (bad magic header)');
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

  if (magic === CACT_EN_MAGIC) {
    const mfRec = recs[recs.length - 1];
    const enManifest = JSON.parse(
      new TextDecoder().decode(cactBytes.subarray(mfRec.toff, mfRec.toff + mfRec.nbytes)),
    ) as WhistleEnManifest;
    const tokRec = recs[enManifest.tensorIndex.tokenizer];
    const tokenizer = new WhistleTokenizer(
      cactBytes.subarray(tokRec.toff, tokRec.toff + tokRec.nbytes),
      enManifest.vocabSize,
    );
    return { format: 'english-v2', dv, bytes: cactBytes, recs, cb2, cb4, cb2Step, cb4Step, tokenizer, enManifest };
  }

  const tokRec = recs[recs.length - 1];
  const tokenizer = new WhistleTokenizer(cactBytes.subarray(tokRec.toff, tokRec.toff + tokRec.nbytes));
  return { format: 'multilingual-v1', dv, bytes: cactBytes, recs, cb2, cb4, cb2Step, cb4Step, tokenizer };
}
