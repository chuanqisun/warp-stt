/**
 * Whistle WASM — Public Type Definitions
 * Pure-WABT Relaxed-SIMD English ASR Engine (Whole-Audio & SOTA Streaming)
 */

/** Decoding strategy for both whole-audio and streaming passes. */
export type DecodeMode = 'hybrid' | 'beam' | 'speculative' | 'greedy';

/** Calibrated streaming presets on the measured SimulAlign latency-quality Pareto frontier. */
export type LatencyPreset = 'fast' | 'balanced' | 'accurate' | 'ultra';

/** On-disk `.cact` model binary format (`multilingual-v1` or compact English-only `english-v2`). */
export type ModelFormat = 'multilingual-v1' | 'english-v2';

/** High-level model build variant selectable in apps and demos. */
export type ModelVariant = 'english' | 'multilingual';

/** Loaded model architecture and footprint summary. */
export interface WhistleModelInfo {
  /** Binary model format (`'english-v2'` or `'multilingual-v1'`). */
  format: ModelFormat;
  /** Number of active decoder layers (`8`). */
  decLayers: number;
  /** Number of active Engram memory sites (`2`). */
  engramCount: number;
  /** Active output vocabulary size (`6,684` English-only or `8,192` multilingual). */
  vocabSize: number;
  /** Raw `.cact` model byte size on disk/network. */
  modelByteLength: number;
  /** Total WebAssembly linear memory footprint in bytes. */
  totalMemBytes: number;
}

/** Runtime WebAssembly & browser capability flags. */
export interface RuntimeCapabilities {
  /** Standard WebAssembly SIMD128 (`v128`). */
  simd: boolean;
  /** WebAssembly Relaxed SIMD (`f32x4.relaxed_madd`, `i32x4.relaxed_dot_i8x16_i7x16_add_s`). */
  relaxedSimd: boolean;
  /** SharedArrayBuffer + cross-origin isolation available for multi-threaded WASM workers. */
  sharedArrayBuffer: boolean;
  /** Whether `globalThis.crossOriginIsolated` is true (browsers) or running in Node.js. */
  crossOriginIsolated: boolean;
  /** Web Workers / worker_threads available. */
  workers: boolean;
  /** Browser AudioWorklet microphone capture available. */
  audioWorklet: boolean;
  /** Reported hardware CPU concurrency. */
  hardwareConcurrency: number;
  /** Recommended thread count (`4` when MT supported, else `1`). */
  recommendedThreads: number;
}

/** Options when instantiating a `WhistleEngine` directly from raw WASM + `.cact` bytes. */
export interface WhistleEngineOptions {
  /** Number of WASM worker threads (`1` = single-threaded, `2..8` = shared-memory pool; default: auto `4` or `1`). */
  threads?: number;
  /**
   * Optional English-only vocabulary filter mode:
   * - `'none'` (default): full 8,192 BPE vocabulary (exact parity, 4.21% WER).
   * - `'conservative'`: drops 46 non-ASCII diacritic pieces (8,146 kept, exact 4.21% WER).
   */
  englishVocabFilter?: 'none' | 'conservative';
}

/** Options for URL-based factory `WhistleEngine.create(...)` or `WhistleWorkerClient.create(...)`. */
export interface WhistleLoadOptions extends WhistleEngineOptions {
  /**
   * URL of the `.cact` model weights:
   * - English-only compact build (`whistle-en.cact`, `14.56 MB`, `english-v2` — faster & lower EN WER)
   * - Full multilingual build (`whistle.cact`, `16.92 MB`, `multilingual-v1` — 7 languages)
   */
  modelUrl?: string;
  /** Pre-loaded `.cact` model bytes (alternative to `modelUrl`). */
  modelBytes?: Uint8Array;
  /** URL of the multi-threaded WASM binary (`whistle_mt.wasm`). */
  wasmMtUrl?: string;
  /** URL of the single-threaded fallback WASM binary (`whistle_st.wasm`). */
  wasmStUrl?: string;
  /** Pre-loaded WASM bytes (overrides URL auto-selection). */
  wasmBytes?: Uint8Array;
  /** Progress callback during asset fetch (`0..1`). */
  onProgress?: (info: { phase: 'wasm' | 'model' | 'init'; loaded: number; total: number }) => void;
}

/** Token-level streaming callback payload emitted during whole-audio decoding. */
export interface TokenEvent {
  /** SentencePiece token ID. */
  tokenId: number;
  /** Decoded text piece for this token. */
  piece: string;
  /** Full decoded text accumulated so far. */
  text: string;
  /** Zero-based token index in the sequence. */
  index: number;
  /** Elapsed time from `transcribe()` start in ms. */
  elapsedMs: number;
}

/** Word with cross-attention aligned timestamps (seconds, from calibrated `L4H4` head). */
export interface WordTimestamp {
  /** Surface word text. */
  text: string;
  /** Estimated acoustic start time in seconds (relative to clip/stream start). */
  startSec: number;
  /** Estimated acoustic end time in seconds (relative to clip/stream start). */
  endSec: number;
  /** Token start index (inclusive). */
  startTokenIndex: number;
  /** Token end index (exclusive). */
  endTokenIndex: number;
}

/** Encoder timing breakdown. */
export interface EncodeStats {
  /** Mel spectrogram frames (`10 ms/frame`). */
  melFrames: number;
  /** Conformer encoder frames (`80 ms/frame`). */
  encoderFrames: number;
  melMs: number;
  stemMs: number;
  encoderMs: number;
  totalMs: number;
}

/** Options for whole-audio `transcribe(pcm, options)`. */
export interface TranscribeOptions {
  /** Decode mode (default: `'hybrid'` — 4.21% WER at 259x RT on 4T). */
  mode?: DecodeMode;
  /** Language code (default: `'en'`). */
  language?: string;
  /** Beam width for `'hybrid'` (default: `4`) or `'beam'` (default: `5`). */
  beamSize?: number;
  /** Confidence threshold to stay in 2L->8L speculative mode during `'hybrid'` decoding (default: `0.80`). */
  probThresh?: number;
  /** Score gap margin to collapse beams back to speculative mode (default: `2.0`). */
  collapseMargin?: number;
  /** Consecutive confident steps before collapsing beams (default: `2`). */
  collapseStreak?: number;
  /** Draft lookahead tokens `K` for 2L->8L speculative decoding (default: `6`). */
  speculativeK?: number;
  /** Length normalization exponent `alpha` (default: `0.6`). */
  lengthAlpha?: number;
  /** Optional prefix token IDs to force-prefill before decoding. */
  prefixIds?: readonly number[];
  /** Extract word-level timestamps from Layer-4 Head-4 cross-attention (default: `false`). */
  timestamps?: boolean;
  /** Apply Whistle's p99 RMS gain normalization (default: `true`). */
  applyGain?: boolean;
  /** Streaming callback invoked as tokens are produced during decoding. */
  onToken?: (event: TokenEvent) => void;
}

/** Result of whole-audio transcription (`transcribe()`). */
export interface TranscribeResult {
  /** Final decoded English transcript. */
  text: string;
  /** Decoded SentencePiece token IDs. */
  tokenIds: number[];
  /** Per-token aligned encoder frame indices (present when `timestamps: true`). */
  tokenFrames?: number[];
  /** Word-level acoustic timestamps (present when `timestamps: true`). */
  words?: WordTimestamp[];
  /** Time to first token in milliseconds. */
  ttftMs: number;
  /** Decoder wall time in milliseconds. */
  decodeMs: number;
  /** Total end-to-end wall time (encode + decode) in milliseconds. */
  totalMs: number;
  /** Input audio duration in seconds. */
  audioDurationSec: number;
  /** Real-time speedup factor (`audioDurationSec * 1000 / totalMs`, higher is faster). */
  realtimeFactor: number;
  /** Effective decoder throughput in tokens/second. */
  tokensPerSec: number;
  /** Encoder timing breakdown. */
  encode: EncodeStats;
  /** Decode mode used. */
  mode: DecodeMode;
}

/** Configuration for `StreamingSession` (`SimulAlign` + `StreamAtt`). */
export interface StreamOptions {
  /**
   * Calibrated preset on the SimulAlign Pareto frontier (default: `'balanced'`).
   * Individual parameters below override preset defaults when specified.
   */
  preset?: LatencyPreset;
  /** Language code (default: `'en'`). */
  language?: string;
  /** Decode mode per streaming pass (default: `'hybrid'`). */
  decodeMode?: DecodeMode;
  /** Streaming hop cadence in milliseconds (default: `250`). */
  hopMs?: number;
  /**
   * `AlignAtt` acoustic right-context lag in milliseconds (`frames = round(commitLagMs / 80)`).
   * Higher = better WER (more Conformer lookahead), lower = faster word commits.
   */
  commitLagMs?: number;
  /**
   * `StabilitySpan` hypothesis agreement duration in milliseconds.
   * Candidate words must remain unchanged across passes separated by `>= stabilitySpanMs`.
   * Set to `0` for pure `AlignAtt`.
   */
  stabilitySpanMs?: number;
  /** Number of trailing hypothesis words that require extra acoustic silence padding before commit. */
  tailGuardWords?: number;
  /** Extra acoustic silence frames (`80 ms/frame`) required on guarded trailing words. */
  tailPadFrames?: number;
  /** Minimum utterance audio duration in ms before the very first commit (stabilizes mel norm). */
  minStartMs?: number;
  /**
   * `StreamAtt` bounded-window ceiling in ms (default: `14000`).
   * When active buffer reaches `maxWindowMs`, audio & tokens before an aligned word/sentence
   * boundary are trimmed cleanly while preserving `keepContextMs` of active acoustic context.
   */
  maxWindowMs?: number;
  /** Retained committed acoustic context after a `StreamAtt` trim in ms (default: `3500`). */
  keepContextMs?: number;
  /**
   * Optional conversational pause endpointing in ms (default: `0` = disabled during streaming;
   * set e.g. `1800` to automatically reset silent buffer windows after trailing silence).
   */
  endpointSilenceMs?: number;
  /** RMS threshold below which a chunk counts as silence for endpointing (default: `0.008`). */
  silenceRmsThreshold?: number;
  /** Callback invoked on every processed streaming pass. */
  onUpdate?: (update: StreamUpdate) => void;
}

/** Live statistics for a `StreamingSession` update. */
export interface StreamStats {
  /** Number of inference passes executed so far. */
  passes: number;
  /** Duration of the latest inference pass in ms. */
  lastPassMs: number;
  /** Running mean pass duration in ms. */
  meanPassMs: number;
  /** Peak pass duration in ms. */
  maxPassMs: number;
  /** Current active encoder audio buffer length in seconds. */
  activeWindowSec: number;
  /** Total audio ingested in this session in seconds. */
  totalAudioSec: number;
  /** Number of `StreamAtt` attention-guided window trims performed. */
  trimCount: number;
  /** Estimated CPU utilization (`totalComputeMs / totalAudioMs * 100`). */
  cpuPercent: number;
  /** Number of passes that exceeded `hopMs`. */
  realtimeMisses: number;
}

/** Output emitted by `StreamingSession.pushAudio()` and `StreamingSession.finalize()`. */
export interface StreamUpdate {
  /** Permanently committed (strictly append-only, immutable) transcript so far. */
  committed: string;
  /** Newly committed text delta added on this update (empty string if none). */
  committedDelta: string;
  /** Live tentative text after `committed` (may refine as right-context arrives). */
  pending: string;
  /** Convenience concatenation of `committed` and `pending`. */
  text: string;
  /** Permanently committed words with absolute stream timestamps. */
  committedWords: WordTimestamp[];
  /** Whether this update is the final flush from `finalize()`. */
  isFinal: boolean;
  /** Live streaming telemetry. */
  stats: StreamStats;
}

/** High-level async interface shared by both main-thread `WhistleEngine` wrappers and `WhistleWorkerClient`. */
export interface WhistleTranscriber {
  readonly ready: boolean;
  readonly threads: number;
  readonly wasmByteLength: number;
  readonly loadMs: number;
  readonly modelFormat: ModelFormat;
  readonly decLayers: number;
  readonly engramCount: number;
  readonly vocabSize: number;
  readonly modelByteLength: number;
  readonly modelInfo: WhistleModelInfo;
  transcribe(pcm: Float32Array, options?: TranscribeOptions): Promise<TranscribeResult>;
  startStream(options?: StreamOptions): Promise<void>;
  pushStreamAudio(pcmChunk: Float32Array): Promise<StreamUpdate | null>;
  updateStreamOptions(options: Partial<StreamOptions>): Promise<void>;
  finalizeStream(): Promise<StreamUpdate>;
  dispose(): Promise<void>;
}
