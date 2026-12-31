// SPDX-License-Identifier: Apache-2.0
// Pure WebAssembly Relaxed-SIMD Speech Recognition Engine (`warp-stt/engine`).
// Zero DOM / Web Audio coupling: runs identically in Browsers, Web Workers, esm.sh, and Node.js.

import { MODEL_BYTE_LENGTH, resolveDefaultModelUrl, resolveDefaultWasmUrl, type WasmBinaryName } from "./assets.js";
import {
  DEC_LAYERS,
  ENGRAM_COUNT,
  LANG_TOKEN_BASE,
  MAX_BEAMS,
  MAX_SEQ,
  packModelIntoMemory,
  parseCactModel,
  TEXT_VOCAB_SIZE,
  TOKEN_BOS,
  TOKEN_EOS,
  WASM_MEMORY_PAGES,
  type MemoryLayout,
  type Tokenizer,
} from "./cact.js";
import { detectCapabilities, isNodeRuntime } from "./capabilities.js";
import { TranscriptionSession } from "./session.js";
import {
  SAMPLE_RATE,
  SUPPORTED_LANGUAGES,
  type EncodeStats,
  type EngineOptions,
  type ModelInfo,
  type ProgressEvent,
  type RuntimeCapabilities,
  type SessionOptions,
  type SpeechRecognizer,
  type TokenEvent,
  type TranscribeOptions,
  type TranscribeResult,
  type WordTiming,
} from "./types.js";

interface SttWasmExports {
  compute_log_mel(ctrl: number, pcm: number, n: number, gain: number, fbSparse: number, fftTab: number, melOut: number, scratch: number): number;
  run_stem(
    ctrl: number,
    mel: number,
    tMel: number,
    stemDesc: number,
    stemOut: number,
    stemA: number,
    stemB: number,
    scratch: number,
    xq: number,
    sx: number,
    sumx: number,
  ): number;
  run_encoder(ctrl: number, stemOut: number, tEnc: number, encDesc: number, ws: number, encOut: number, ckAll: number, cvAll: number): void;
  run_decoder_step(
    ctrl: number,
    tokensBase: number,
    beamSlots: number,
    isBeam: number,
    pos0: number,
    J: number,
    tEnc: number,
    decDesc: number,
    ws: number,
    ckAll: number,
    cvAll: number,
    logitsOut: number,
    xattnOut: number,
    lmMode: number,
  ): void;
  copy_beam_slot(decDesc: number, tokensBase: number, srcSlot: number, dstSlot: number, len: number): void;
  logsoftmax_topk(logitsPtr: number, n: number, K: number, idsOut: number, lpsOut: number): number;
  worker_loop(ctrl: number, tid: number): void;
}

const BROWSER_POOL_WORKER_CODE = `self.onmessage=function(e){var d=e.data;var i=new WebAssembly.Instance(new WebAssembly.Module(d.wasmBytes),{env:{memory:d.memory}});self.postMessage('ready');i.exports.worker_loop(d.ctrl,d.tid);};`;
const NODE_POOL_WORKER_URL =
  "data:text/javascript," +
  encodeURIComponent(
    `import { workerData, parentPort } from 'node:worker_threads';` +
      `const { wasmBytes, memory, ctrl, tid } = workerData;` +
      `const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), { env: { memory } });` +
      `parentPort.postMessage('ready');` +
      `inst.exports.worker_loop(ctrl, tid);`,
  );

const nowMs = (): number => (typeof performance !== "undefined" ? performance.now() : Date.now());

/** Whistle's p99 20 ms-block RMS normalization gain (`target = 0.1 / p99`). */
export function computeWhistleGain(pcm: Float32Array): number {
  const nch = Math.floor(pcm.length / 320);
  if (nch <= 0) return 1.0;
  const r = new Float32Array(nch);
  for (let c = 0; c < nch; c++) {
    let s = 0;
    const base = c * 320;
    for (let i = 0; i < 320; i++) {
      const v = pcm[base + i];
      s += v * v;
    }
    r[c] = Math.sqrt(s / 320);
  }
  r.sort();
  const p99 = r[Math.floor((nch - 1) * 0.99)];
  return p99 > 1e-6 ? 0.1 / p99 : 1.0;
}

/** Select the optimal bundled WASM binary for the detected runtime capabilities (Relaxed SIMD vs standard SIMD, MT vs ST). */
export function selectWasmBinary(caps: Pick<RuntimeCapabilities, "simd" | "relaxedSimd" | "sharedArrayBuffer">, desiredThreads: number): WasmBinaryName {
  if (!caps.simd) {
    throw new Error("warp-stt requires WebAssembly SIMD support (Chrome 91+, Firefox 89+, Safari 16.4+).");
  }
  const useMt = caps.sharedArrayBuffer && desiredThreads > 1;
  if (caps.relaxedSimd) return useMt ? "warp_stt_mt.wasm" : "warp_stt_st.wasm";
  return useMt ? "warp_stt_mt_simd.wasm" : "warp_stt_st_simd.wasm";
}

function resolveWasmUrl(filename: WasmBinaryName, baseUrl?: string | URL): URL {
  if (baseUrl instanceof URL) {
    const norm = baseUrl.href.endsWith("/") ? baseUrl : new URL(`${baseUrl.href}/`);
    return new URL(filename, norm);
  }
  if (typeof baseUrl === "string") {
    const norm = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
    if (/^[a-zA-Z][a-zA-Z\d+\-.]*:/.test(norm)) return new URL(filename, norm);
    const origin = (typeof document !== "undefined" && document.baseURI) || (typeof location !== "undefined" && location.href) || import.meta.url;
    return new URL(`${norm}${filename}`, origin);
  }
  return resolveDefaultWasmUrl(filename);
}

function defaultModelUrl(): URL {
  return resolveDefaultModelUrl();
}

async function fetchBinary(url: string | URL, phase: "wasm" | "model", onProgress?: (ev: ProgressEvent) => void): Promise<Uint8Array> {
  const href = url instanceof URL ? url.href : url;
  if (href.startsWith("file://") && isNodeRuntime()) {
    const fsSpec = "node:fs/promises";
    const urlSpec = "node:url";
    const [{ readFile }, { fileURLToPath }] = (await Promise.all([import(/* @vite-ignore */ fsSpec), import(/* @vite-ignore */ urlSpec)])) as [
      { readFile(p: string): Promise<Uint8Array> },
      { fileURLToPath(u: string): string },
    ];
    const buf = await readFile(fileURLToPath(href));
    const out = new Uint8Array(buf.byteLength);
    out.set(buf);
    onProgress?.({ phase, loaded: out.byteLength, total: out.byteLength });
    return out;
  }

  const res = await fetch(href);
  if (!res.ok) throw new Error(`Failed to fetch ${phase} (${href}): HTTP ${res.status}`);
  const headerTotal = Number(res.headers.get("content-length")) || 0;
  const total = headerTotal || (phase === "model" ? MODEL_BYTE_LENGTH : 0);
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
    onProgress({ phase, loaded, total: total ? Math.max(total, loaded) : 0 });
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
  let p = 8;
  const n = wasmBytes.byteLength;
  const readVarU32 = () => {
    let val = 0;
    for (let shift = 0; p < n; shift += 7) {
      const b = wasmBytes[p++];
      val |= (b & 0x7f) << shift;
      if ((b & 0x80) === 0) break;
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
        if (wasmBytes[p++] === 2) return (wasmBytes[p++] & 0x02) !== 0;
        break;
      }
      break;
    }
    p = secEnd;
  }
  return false;
}

export class SpeechEngine implements SpeechRecognizer {
  readonly tokenizer: Tokenizer;
  readonly threads: number;
  readonly sharedMemory: boolean;
  readonly wasmByteLength: number;
  readonly initMs: number;
  readonly sampleRate = SAMPLE_RATE;
  readonly modelInfo: ModelInfo;

  private readonly wasmBytes: Uint8Array;
  private readonly mem: WebAssembly.Memory;
  private readonly buf: ArrayBufferLike;
  private readonly E: SttWasmExports;
  private readonly L: MemoryLayout;
  private readonly ctrlI32: Int32Array;
  private readonly topIdsView: Int32Array;
  private readonly topLpsView: Float32Array;

  private poolWorkers: Array<{ terminate: () => Promise<void> }> = [];
  private workersStarted = false;
  private disposed = false;

  constructor(wasmBytes: Uint8Array, cactBytes: Uint8Array, options: Pick<EngineOptions, "threads"> = {}) {
    const t0 = nowMs();
    this.wasmBytes = wasmBytes;
    this.wasmByteLength = wasmBytes.byteLength;

    const caps = detectCapabilities();
    if (!caps.simd) {
      throw new Error("warp-stt requires WebAssembly SIMD support (Chrome 91+, Firefox 89+, Safari 16.4+).");
    }
    const wantsShared = wasmRequiresSharedMemory(wasmBytes);
    const reqThreads = options.threads ?? (wantsShared ? caps.recommendedThreads : 1);
    if (wantsShared && !caps.sharedArrayBuffer) {
      throw new Error("Multi-threaded WASM requires SharedArrayBuffer (COOP/COEP headers). Load warp_stt_st.wasm or warp_stt_st_simd.wasm instead.");
    }
    this.sharedMemory = wantsShared;
    this.threads = wantsShared ? Math.max(1, Math.min(8, reqThreads)) : 1;

    const parsed = parseCactModel(cactBytes);
    this.tokenizer = parsed.tokenizer;

    this.mem = new WebAssembly.Memory(
      wantsShared ? { initial: WASM_MEMORY_PAGES, maximum: 4096, shared: true } : { initial: WASM_MEMORY_PAGES, maximum: 4096 },
    );
    this.buf = this.mem.buffer;
    const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes as unknown as BufferSource), { env: { memory: this.mem } });
    this.E = inst.exports as unknown as SttWasmExports;
    this.L = packModelIntoMemory(this.buf, parsed, this.threads);
    this.ctrlI32 = new Int32Array(this.buf, this.L.pCtrl, 32);
    this.topIdsView = new Int32Array(this.buf, this.L.pTopIds, 16);
    this.topLpsView = new Float32Array(this.buf, this.L.pTopLps, 16);

    this.modelInfo = {
      decLayers: DEC_LAYERS,
      engramCount: ENGRAM_COUNT,
      vocabSize: TEXT_VOCAB_SIZE,
      languages: SUPPORTED_LANGUAGES,
      modelByteLength: cactBytes.byteLength,
      totalMemBytes: this.L.totalMemBytes,
    };
    this.initMs = nowMs() - t0;
  }

  /**
   * Async factory: fetches WASM (auto-selecting MT vs ST from runtime capabilities) + `.cact` weights,
   * instantiates the engine, and starts its worker pool when `threads > 1`.
   * Works out-of-the-box with zero config on `esm.sh`, CDNs, Vite, and Node.js.
   */
  static async create(options: EngineOptions = {}): Promise<SpeechEngine> {
    const caps = detectCapabilities();
    const desiredThreads = options.threads ?? caps.recommendedThreads;

    let wasmBytes = options.wasmBytes;
    if (!wasmBytes) {
      const filename = selectWasmBinary(caps, desiredThreads);
      const explicitUrl =
        filename === "warp_stt_mt.wasm"
          ? options.wasmMtUrl
          : filename === "warp_stt_st.wasm"
            ? (options.wasmStUrl ?? options.wasmMtUrl)
            : filename === "warp_stt_mt_simd.wasm"
              ? options.wasmMtSimdUrl
              : (options.wasmStSimdUrl ?? options.wasmMtSimdUrl);
      if (explicitUrl) {
        wasmBytes = await fetchBinary(explicitUrl, "wasm", options.onProgress);
      } else if (options.loadWasm) {
        const raw = await options.loadWasm(filename);
        wasmBytes = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
        options.onProgress?.({ phase: "wasm", loaded: wasmBytes.byteLength, total: wasmBytes.byteLength });
      } else {
        wasmBytes = await fetchBinary(resolveWasmUrl(filename, options.wasmBaseUrl), "wasm", options.onProgress);
      }
    }

    const modelBytes = options.modelBytes ?? (await fetchBinary(options.modelUrl ?? defaultModelUrl(), "model", options.onProgress));

    options.onProgress?.({ phase: "init", loaded: 0, total: 1 });
    const engine = new SpeechEngine(wasmBytes, modelBytes, { threads: desiredThreads });
    await engine.startWorkers();
    options.onProgress?.({ phase: "init", loaded: 1, total: 1 });
    return engine;
  }

  /** Start the SharedArrayBuffer helper thread pool (`threads - 1` workers). Safe to call repeatedly. */
  async startWorkers(): Promise<void> {
    if (this.workersStarted || this.threads <= 1 || !this.sharedMemory) return;
    this.workersStarted = true;
    const nHelpers = this.threads - 1;

    if (isNodeRuntime()) {
      const wtSpec = "node:worker_threads";
      const wt = (await import(/* @vite-ignore */ wtSpec)) as {
        Worker: new (
          url: URL,
          opts: { workerData: unknown },
        ) => {
          once(event: string, listener: (err?: unknown) => void): void;
          terminate(): Promise<number>;
        };
      };
      const url = new URL(NODE_POOL_WORKER_URL);
      const ready: Array<Promise<void>> = [];
      for (let tid = 1; tid <= nHelpers; tid++) {
        const w = new wt.Worker(url, {
          workerData: { wasmBytes: this.wasmBytes, memory: this.mem, ctrl: this.L.pCtrl, tid },
        });
        ready.push(
          new Promise((res, rej) => {
            w.once("message", () => res());
            w.once("error", rej);
          }),
        );
        this.poolWorkers.push({
          terminate: () =>
            new Promise<void>((res) => {
              w.once("exit", () => res());
              setTimeout(() => {
                void w.terminate().then(() => res());
              }, 200);
            }),
        });
      }
      await Promise.all(ready);
      await new Promise((r) => setTimeout(r, 10));
      return;
    }

    const blobUrl = URL.createObjectURL(new Blob([BROWSER_POOL_WORKER_CODE], { type: "text/javascript" }));
    try {
      const ready: Array<Promise<void>> = [];
      for (let tid = 1; tid <= nHelpers; tid++) {
        const w = new Worker(blobUrl);
        ready.push(
          new Promise((res, rej) => {
            w.onmessage = () => res();
            w.onerror = (e) => rej(e);
          }),
        );
        w.postMessage({ wasmBytes: this.wasmBytes, memory: this.mem, ctrl: this.L.pCtrl, tid });
        this.poolWorkers.push({
          terminate: async () => {
            w.terminate();
          },
        });
      }
      await Promise.all(ready);
      await new Promise((r) => setTimeout(r, 5));
    } finally {
      URL.revokeObjectURL(blobUrl);
    }
  }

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

  /** Create a `'full-duplex'` or `'half-duplex'` streaming transcription session. */
  createSession(options: SessionOptions = {}): TranscriptionSession {
    return new TranscriptionSession(this, options);
  }

  private get activeCtrl(): number {
    return this.workersStarted && this.threads > 1 && this.sharedMemory ? this.L.pCtrl : 0;
  }

  /** Run log-mel frontend + Conv2D stem + 8-layer Conformer encoder on 16 kHz mono Float32 PCM (`<= 30 s`). */
  encode(pcm: Float32Array, options: { applyGain?: boolean } = {}): EncodeStats {
    const n = Math.min(pcm.length, 30 * SAMPLE_RATE);
    const slice = n === pcm.length ? pcm : pcm.subarray(0, n);
    new Float32Array(this.buf, this.L.pPcm, n).set(slice);
    const gain = (options.applyGain ?? true) ? computeWhistleGain(slice) : 1.0;
    const ctrl = this.activeCtrl;

    const t0 = nowMs();
    const melFrames = this.E.compute_log_mel(ctrl, this.L.pPcm, n, gain, this.L.pFbSparse, this.L.pFftTab, this.L.pMel, this.L.pScratch);
    const t1 = nowMs();
    const encoderFrames = this.E.run_stem(
      ctrl,
      this.L.pMel,
      melFrames,
      this.L.pStemDesc,
      this.L.pStemOut,
      this.L.pStemA,
      this.L.pStemB,
      this.L.pScratch,
      this.L.pXq,
      this.L.pSx,
      this.L.pSumx,
    );
    const t2 = nowMs();
    this.E.run_encoder(ctrl, this.L.pStemOut, encoderFrames, this.L.pEncDesc, this.L.pWs, this.L.pEncOut, this.L.pCkAll, this.L.pCvAll);
    const t3 = nowMs();
    return { melFrames, encoderFrames, melMs: t1 - t0, stemMs: t2 - t1, encoderMs: t3 - t2, totalMs: t3 - t0 };
  }

  /**
   * Batch mode: transcribe complete 16 kHz mono Float32 PCM of **any length**.
   * - `<= 30 s`: single direct 5-beam pass (exact parity with official Whistle).
   * - `> 30 s`: automatic `StreamAtt` attention-guided windowing (no silent 30 s truncation).
   */
  transcribe(pcm: Float32Array, options: TranscribeOptions = {}): TranscribeResult {
    if (pcm.length > 30 * SAMPLE_RATE && !(options.prefixIds && options.prefixIds.length > 0)) {
      return this.transcribeLongBatch(pcm, options);
    }
    return this.transcribeWindow(pcm, options);
  }

  private transcribeLongBatch(pcm: Float32Array, options: TranscribeOptions): TranscribeResult {
    const t0 = nowMs();
    const session = new TranscriptionSession(this, {
      mode: "half-duplex",
      language: options.language,
      beamSize: options.beamSize,
    });
    session.push(pcm);
    const fin = session.finalize();
    const totalMs = nowMs() - t0;
    const audioSec = pcm.length / SAMPLE_RATE;
    return {
      text: fin.text,
      tokenIds: [],
      words: options.timestamps ? fin.words : undefined,
      ttftMs: fin.stats.lastTtftMs,
      decodeMs: totalMs,
      totalMs,
      audioSec,
      xRealtime: totalMs > 0 ? (audioSec * 1000) / totalMs : 0,
      tokensPerSec: fin.stats.tokensPerSec,
      encode: { melFrames: 0, encoderFrames: 0, melMs: 0, stemMs: 0, encoderMs: 0, totalMs: 0 },
      beamSize: Math.max(1, Math.min(MAX_BEAMS, Math.round(options.beamSize ?? MAX_BEAMS))),
    };
  }

  private extractL4H4Frame(j: number, J: number, tEnc: number): number {
    const xv = new Float32Array(this.buf, this.L.pXattn, J * 8 * tEnc);
    const off = (j * 8 + 4) * tEnc;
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

  private logSoftmaxTopK(logitsPtr: number, K: number): Array<{ id: number; lp: number }> {
    this.E.logsoftmax_topk(logitsPtr, TEXT_VOCAB_SIZE, K, this.L.pTopIds, this.L.pTopLps);
    const items = new Array<{ id: number; lp: number }>(K);
    for (let i = 0; i < K; i++) items[i] = { id: this.topIdsView[i], lp: this.topLpsView[i] };
    return items;
  }

  private emitToken(onToken: ((ev: TokenEvent) => void) | undefined, ids: number[], tokenId: number, t0: number): void {
    if (!onToken) return;
    onToken({
      tokenId,
      piece: this.tokenizer.decodePiece(tokenId),
      text: this.tokenizer.decode(ids),
      index: ids.length - 1,
      elapsedMs: nowMs() - t0,
    });
  }

  private transcribeWindow(pcm: Float32Array, options: TranscribeOptions): TranscribeResult {
    const langIdx = SUPPORTED_LANGUAGES.indexOf((options.language ?? "en") as (typeof SUPPORTED_LANGUAGES)[number]);
    const langId = LANG_TOKEN_BASE + (langIdx >= 0 ? langIdx : 0);
    const beamSize = Math.max(1, Math.min(MAX_BEAMS, Math.round(options.beamSize ?? MAX_BEAMS)));
    const lenAlpha = options.lengthAlpha ?? 1.0;
    const prefixIds = options.prefixIds ?? [];
    const wantAlign = Boolean(options.timestamps);
    const onToken = options.onToken;

    const audioSec = Math.min(pcm.length, 30 * SAMPLE_RATE) / SAMPLE_RATE;
    const t0 = nowMs();
    const enc = this.encode(pcm, { applyGain: options.applyGain ?? true });

    const bSlots = new Int32Array(this.buf, this.L.pBeamSlots, 8);
    const tok0 = new Int32Array(this.buf, this.L.pTokens, MAX_SEQ);
    const ctrl = this.activeCtrl;
    const maxTok = Math.min(MAX_SEQ - 4, 16 + Math.ceil(enc.melFrames / 100) * 12);
    const normScore = (b: { score: number; ids: number[] }) => {
      const n = Math.max(1, b.ids.length);
      return lenAlpha === 1.0 ? b.score / n : lenAlpha === 0.0 ? b.score : b.score / Math.pow(n, lenAlpha);
    };

    const xattnPtr = wantAlign ? this.L.pXattn : 0;
    const slotFrames = wantAlign ? Array.from({ length: MAX_BEAMS }, () => new Float32Array(MAX_SEQ)) : null;
    const copySlot = (src: number, dst: number, len: number) => {
      this.E.copy_beam_slot(this.L.pDecDesc, this.L.pTokens, src, dst, len);
      if (slotFrames && src !== dst) slotFrames[dst].set(slotFrames[src].subarray(0, len));
    };

    const tDec0 = nowMs();
    const P = Math.min(prefixIds.length, Math.max(0, maxTok - 4));
    const prefillLen = 2 + P;
    tok0[0] = TOKEN_BOS;
    tok0[1] = langId;
    for (let i = 0; i < P; i++) tok0[2 + i] = prefixIds[i];

    bSlots[0] = 0;
    for (let p = 0; p < prefillLen;) {
      const chunk = Math.min(16, prefillLen - p);
      const isLast = p + chunk >= prefillLen;
      this.E.run_decoder_step(
        ctrl,
        this.L.pTokens,
        this.L.pBeamSlots,
        0,
        p,
        chunk,
        enc.encoderFrames,
        this.L.pDecDesc,
        this.L.pWs,
        this.L.pCkAll,
        this.L.pCvAll,
        isLast ? this.L.pLogits : 0,
        xattnPtr,
        isLast ? 2 : 0,
      );
      if (slotFrames) {
        for (let j = 0; j < chunk; j++) slotFrames[0][p + j] = this.extractL4H4Frame(j, chunk, enc.encoderFrames);
      }
      p += chunk;
    }

    const initTop = this.logSoftmaxTopK(this.L.pLogits, beamSize);
    const ttftMs = nowMs() - t0;
    const baseIds = P > 0 ? Array.from(prefixIds.slice(0, P)) : [];
    const snapFrames = (slot: number, nIds: number) => (slotFrames ? Array.from(slotFrames[slot].subarray(1, 1 + nIds)) : undefined);

    let active: Array<{ slot: number; ids: number[]; score: number }> = [];
    const finished: Array<{ ids: number[]; score: number; frames?: number[] }> = [];

    for (let k = 0; k < initTop.length; k++) {
      const t = initTop[k];
      if (t.id === TOKEN_EOS) {
        finished.push({ ids: [...baseIds], score: t.lp, frames: snapFrames(0, baseIds.length) });
        continue;
      }
      const slot = active.length;
      if (slot > 0) copySlot(0, slot, prefillLen);
      new Int32Array(this.buf, this.L.pTokens + slot * 1280, MAX_SEQ)[prefillLen] = t.id;
      const nextIds = [...baseIds, t.id];
      active.push({ slot, ids: nextIds, score: t.lp });
      if (k === 0) this.emitToken(onToken, nextIds, t.id, t0);
    }

    let pos = prefillLen;
    while (active.length > 0 && pos < maxTok + 2) {
      const B = active.length;
      for (let i = 0; i < B; i++) bSlots[i] = active[i].slot;
      this.E.run_decoder_step(
        ctrl,
        this.L.pTokens,
        this.L.pBeamSlots,
        1,
        pos,
        B,
        enc.encoderFrames,
        this.L.pDecDesc,
        this.L.pWs,
        this.L.pCkAll,
        this.L.pCvAll,
        this.L.pLogits,
        xattnPtr,
        1,
      );
      if (slotFrames) {
        for (let i = 0; i < B; i++) slotFrames[active[i].slot][pos] = this.extractL4H4Frame(i, B, enc.encoderFrames);
      }

      type Cand = { isEos: boolean; parentSlot: number; ids: number[]; score: number; tok: number };
      const allCands: Cand[] = [];
      for (let i = 0; i < B; i++) {
        const b = active[i];
        for (const t of this.logSoftmaxTopK(this.L.pLogits + i * TEXT_VOCAB_SIZE * 4, beamSize)) {
          const sc = b.score + t.lp;
          allCands.push(
            t.id === TOKEN_EOS
              ? { isEos: true, parentSlot: b.slot, ids: b.ids, score: sc, tok: TOKEN_EOS }
              : { isEos: false, parentSlot: b.slot, ids: [...b.ids, t.id], score: sc, tok: t.id },
          );
        }
      }

      allCands.sort((a, b) => b.score - a.score);
      const nextActive: Cand[] = [];
      for (const c of allCands) {
        if (nextActive.length >= beamSize) break;
        if (c.isEos) {
          finished.push({ ids: c.ids, score: c.score, frames: snapFrames(c.parentSlot, c.ids.length) });
          if (finished.length >= beamSize) break;
        } else {
          nextActive.push(c);
        }
      }

      if (finished.length >= beamSize) {
        finished.sort((a, b) => normScore(b) - normScore(a));
        if (nextActive.length === 0 || normScore(finished[0]) >= normScore(nextActive[0])) break;
      }

      const used = new Set<number>();
      const assigned = new Array<number>(nextActive.length).fill(-1);
      for (let i = 0; i < nextActive.length; i++) {
        if (!used.has(nextActive[i].parentSlot)) {
          assigned[i] = nextActive[i].parentSlot;
          used.add(assigned[i]);
        }
      }
      for (let i = 0; i < nextActive.length; i++) {
        if (assigned[i] !== -1) continue;
        let free = 0;
        while (used.has(free)) free++;
        assigned[i] = free;
        used.add(free);
        copySlot(nextActive[i].parentSlot, free, pos + 1);
      }

      active = nextActive.map((c, i) => {
        const slot = assigned[i];
        new Int32Array(this.buf, this.L.pTokens + slot * 1280, MAX_SEQ)[pos + 1] = c.tok;
        return { slot, ids: c.ids, score: c.score };
      });
      if (active.length > 0) this.emitToken(onToken, active[0].ids, nextActive[0].tok, t0);
      pos++;
      if (finished.length >= beamSize) break;
    }

    const all = finished.length > 0 ? finished : active.map((b) => ({ ids: b.ids, score: b.score, frames: snapFrames(b.slot, b.ids.length) }));
    all.sort((a, b) => normScore(b) - normScore(a));
    const best = all[0] ?? { ids: [], frames: undefined };
    const decodeMs = nowMs() - tDec0;
    const totalMs = nowMs() - t0;

    const words: WordTiming[] | undefined = best.frames
      ? this.tokenizer.splitWordSpans(best.ids, best.frames).map((sp) => ({
          text: sp.text,
          startSec: +(sp.startFrame * 0.08).toFixed(3),
          endSec: +((sp.endFrame + 1) * 0.08).toFixed(3),
          startTokenIndex: sp.startIdx,
          endTokenIndex: sp.endIdx,
        }))
      : undefined;

    return {
      text: this.tokenizer.decode(best.ids),
      tokenIds: best.ids,
      tokenFrames: best.frames,
      words,
      ttftMs,
      decodeMs,
      totalMs,
      audioSec,
      xRealtime: totalMs > 0 ? (audioSec * 1000) / totalMs : 0,
      tokensPerSec: decodeMs > 0 ? (best.ids.length + 1) / (decodeMs / 1000) : 0,
      encode: enc,
      beamSize,
    };
  }
}
