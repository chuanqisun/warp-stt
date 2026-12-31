// SPDX-License-Identifier: Apache-2.0
// Core speech recognition types and constants for `warp-stt/engine` (zero DOM / Web Audio dependencies).

export const STT_SAMPLE_RATE = 16_000 as const;

export const SUPPORTED_LANGUAGES = ["en", "de", "fr", "es", "it", "nl", "pl"] as const;
export type SupportedLanguage = (typeof SUPPORTED_LANGUAGES)[number];

/** High-level transcription modes supported by `warp-stt`. */
export type TranscriptionMode = "batch" | "half-duplex" | "full-duplex";

/** Streaming session modes (chunked audio input via `createSession()` or `stream()`). */
export type StreamMode = "half-duplex" | "full-duplex";

/** 3-position latency-vs-accuracy preference for full-duplex streaming (`balanced` default). */
export type LatencyPreset = "speed" | "balanced" | "quality";

/** Streaming 16 kHz mono Float32 PCM input accepted by `stream()`. */
export type AudioInput = AsyncIterable<Float32Array> | ReadableStream<Float32Array>;

export interface SttCapabilities {
  simd: boolean;
  relaxedSimd: boolean;
  sharedArrayBuffer: boolean;
  crossOriginIsolated: boolean;
  workers: boolean;
  audioWorklet: boolean;
  hardwareConcurrency: number;
  recommendedThreads: number;
}

export interface ModelInfo {
  decLayers: number;
  engramCount: number;
  vocabSize: number;
  languages: readonly SupportedLanguage[];
  modelByteLength: number;
  totalMemBytes: number;
}

export interface ProgressEvent {
  phase: "wasm" | "model" | "init";
  loaded: number;
  total: number;
}

export type WasmLoader = (filename: string) => Promise<ArrayBuffer | Uint8Array<ArrayBuffer>>;

export interface TranscriberOptions {
  /** Number of WASM worker threads (`1` = single-threaded, `2..8` = shared-memory pool; default: auto). */
  threads?: number;
  /** Override `.cact` weights by URL or pre-loaded `Uint8Array` (defaults to bundled `models/whistle.cact`). */
  model?: string | URL | Uint8Array;
  /** Override base directory URL containing `warp_stt_{mt,st}{,_simd}.wasm` (defaults to bundled `dist-wasm/`). */
  wasmBaseUrl?: string | URL;
  /** Pre-loaded WASM bytes (overrides URL auto-selection). */
  wasmBytes?: Uint8Array;
  /** Custom WASM binary loader overriding default `fetch` / Node `fs` resolution. */
  loadWasm?: WasmLoader;
  /** Progress callback during asset fetch and initialization. */
  onProgress?: (event: ProgressEvent) => void;
}

export interface TokenEvent {
  tokenId: number;
  piece: string;
  text: string;
  index: number;
  elapsedMs: number;
}

export interface TranscriptWord {
  text: string;
  startSec: number;
  endSec: number;
  startTokenIndex: number;
  endTokenIndex: number;
}

export interface EncodeStats {
  melFrames: number;
  encoderFrames: number;
  melMs: number;
  stemMs: number;
  encoderMs: number;
  totalMs: number;
}

/** Options for batch whole-audio `transcribe(pcm, options)`. */
export interface TranscribeOptions {
  /** Language code (`'en' | 'de' | 'fr' | 'es' | 'it' | 'nl' | 'pl'`; default `'en'`). */
  language?: SupportedLanguage | string;
  /** Beam width (`1..5`; default `5`). */
  beamSize?: number;
  /** Length normalization exponent `alpha` in `score / max(1, len)^alpha` (default `1.0`). */
  lengthAlpha?: number;
  /** Optional prefix token IDs to force-prefill before decoding. */
  prefixIds?: readonly number[];
  /** Extract word timestamps from calibrated Layer-4 Head-4 cross-attention (default `false`). */
  timestamps?: boolean;
  /** Apply Whistle p99 RMS gain normalization (default `true`). */
  applyGain?: boolean;
  /** Optional token callback emitted during decoding (single-window clips `<= 30 s`). */
  onToken?: (event: TokenEvent) => void;
}

/** Result of batch whole-audio transcription (`transcribe()`). */
export interface TranscribeResult {
  text: string;
  tokenIds: number[];
  tokenFrames?: number[];
  words?: TranscriptWord[];
  ttftMs: number;
  decodeMs: number;
  totalMs: number;
  audioSec: number;
  xRealtime: number;
  tokensPerSec: number;
  encode: EncodeStats;
  beamSize: number;
}

/** Low-level SimulAlign & StreamAtt tuning overrides for `createSession()` / `stream()`. */
export interface SessionTuning {
  /** Full-duplex inference hop cadence in ms (default `250`). */
  hopMs?: number;
  /** Full-duplex `AlignAtt` acoustic right-context lag in ms. */
  commitLagMs?: number;
  /** Full-duplex `StabilitySpan` hypothesis agreement duration in ms (`0` = pure AlignAtt). */
  stabilitySpanMs?: number;
  /** Full-duplex trailing-word guard count. */
  tailGuardWords?: number;
  /** Full-duplex extra acoustic frames (`80 ms/frame`) required on guarded tail words. */
  tailPadFrames?: number;
  /** Full-duplex minimum audio duration in ms before the very first commit. */
  minStartMs?: number;
  /** Bounded-window ceiling in ms (default `14000` full-duplex, `24000` half-duplex). */
  maxWindowMs?: number;
  /** Retained acoustic + prefix context after `StreamAtt` trim in ms (default `3500` full-duplex, `4000` half-duplex). */
  keepContextMs?: number;
  /** RMS threshold below which audio counts as silence (default `0.008`). */
  silenceRmsThreshold?: number;
}

/** Configuration for `createSession()` and `stream()` in `'full-duplex'` or `'half-duplex'` mode. */
export interface SessionOptions {
  /**
   * `'full-duplex'` (default): stream audio in, emit committed + pending text live (`SimulAlign` + `StreamAtt`).
   * `'half-duplex'`: stream audio in, front-load `StreamAtt` windows silently with zero quality loss, hold text until `finalize()`.
   */
  mode?: StreamMode;
  /** Calibrated latency preset for `'full-duplex'` mode (default `'balanced'`). */
  preset?: LatencyPreset;
  /** Language code (default `'en'`). */
  language?: SupportedLanguage | string;
  /** Beam width per inference pass (`1..5`; default `5`). */
  beamSize?: number;
  /** Optional conversational silence endpointing in ms (`0` = disabled). */
  endpointSilenceMs?: number;
  /** Live update callback (invoked on passes in `'full-duplex'`, and only on `finalize()` in `'half-duplex'`). */
  onUpdate?: (update: TranscriptUpdate) => void;
  /** Optional low-level SimulAlign / StreamAtt overrides. */
  tuning?: SessionTuning;
}

export interface SessionStats {
  passes: number;
  frontloadedPasses: number;
  frontloadedMs: number;
  finalizeMs: number;
  lastPassMs: number;
  lastTtftMs: number;
  avgWordLatencyMs: number;
  tokensPerSec: number;
  totalTokens: number;
  meanPassMs: number;
  maxPassMs: number;
  activeWindowSec: number;
  totalAudioSec: number;
  trimCount: number;
  cpuPercent: number;
  realtimeMisses: number;
}

export interface TranscriptUpdate {
  mode: StreamMode;
  /** Permanently committed (strictly append-only) transcript. */
  committed: string;
  /** Newly committed text delta added on this update. */
  committedDelta: string;
  /** Tentative live text after `committed` (always `''` in `'half-duplex'` and on `isFinal`). */
  pending: string;
  /** Combined transcript (`committed` + `pending`). */
  text: string;
  /** Committed words with absolute stream timestamps. */
  words: TranscriptWord[];
  /** `true` on the final flush returned by `finalize()`. */
  isFinal: boolean;
  stats: SessionStats;
}

/**
 * Common session handle returned symmetrically by both `Transcriber.createSession()`
 * and `WorkerTranscriber.createSession()`.
 */
export interface RecognitionSession {
  readonly mode: StreamMode;
  /** Feed a 16 kHz mono Float32 PCM chunk. Returns live update in `'full-duplex'`, or `null` in `'half-duplex'`. */
  push(pcmChunk: Float32Array, forcePass?: boolean): TranscriptUpdate | null | Promise<TranscriptUpdate | null>;
  /** Update language, preset, or tuning options mid-stream. */
  update(options: Partial<SessionOptions>): void | Promise<void>;
  /** Signal end of audio input, flush remaining audio, and return the final transcript. */
  finalize(): TranscriptUpdate | Promise<TranscriptUpdate>;
  /** Reset session state for reuse. */
  reset(): void | Promise<void>;
  /** Release session buffers (frees worker memory on `WorkerTranscriber`). */
  dispose(): void | Promise<void>;
}

/**
 * Common speech transcription interface implemented symmetrically by both `Transcriber`
 * (in-process) and `WorkerTranscriber` (dedicated Web Worker).
 */
export interface SpeechTranscriber {
  readonly threads: number;
  readonly sharedMemory: boolean;
  readonly wasmByteLength: number;
  readonly initMs: number;
  readonly sampleRate: typeof STT_SAMPLE_RATE;
  readonly modelInfo: ModelInfo;
  /** Batch mode: full 16 kHz mono Float32 PCM (any length) -> complete transcript. */
  transcribe(pcm: Float32Array, options?: TranscribeOptions): TranscribeResult | Promise<TranscribeResult>;
  /** Streaming pipeline: consume 16 kHz mono PCM chunks (`AsyncIterable` or `ReadableStream`) and yield `TranscriptUpdate`s. */
  stream(input: AudioInput, options?: SessionOptions): AsyncGenerator<TranscriptUpdate, void, void>;
  /** Interactive session: `'half-duplex'` or `'full-duplex'`. */
  createSession(options?: SessionOptions): RecognitionSession;
  dispose(): Promise<void>;
}
