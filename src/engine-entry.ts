// SPDX-License-Identifier: Apache-2.0
// Subpath entry `warp-stt/engine`: Pure WebAssembly Relaxed-SIMD Speech Recognition (zero DOM / Web Audio).

export {
  DEFAULT_MODEL_URL,
  SAMPLE_RATE,
  SUPPORTED_LANGUAGES,
  type BinaryLoader,
  type EncodeStats,
  type EngineOptions,
  type LatencyPreset,
  type ModelInfo,
  type ProgressEvent,
  type RecognitionSession,
  type RuntimeCapabilities,
  type SessionOptions,
  type SessionStats,
  type SpeechRecognizer,
  type StreamMode,
  type SupportedLanguage,
  type TokenEvent,
  type TranscribeOptions,
  type TranscribeResult,
  type TranscriptionMode,
  type TranscriptUpdate,
  type WordTiming,
} from "./types.js";

export {
  MODEL_BYTE_LENGTH,
  MODEL_CACHE_NAME,
  deleteCachedModel,
  downloadModel,
  hasCachedModel,
  loadCachedModel,
  normalizeCdnAssetUrl,
  resolveDefaultModelUrl,
  resolveDefaultWasmUrl,
  type DownloadModelOptions,
  type WasmBinaryName,
} from "./assets.js";
export { detectCapabilities, isNodeRuntime } from "./capabilities.js";
export {
  CACT_MAGIC,
  MAX_SEQ,
  MAX_T_ENC,
  TEXT_VOCAB_SIZE,
  Tokenizer,
  parseCactModel,
  type CactTensorRecord,
  type ParsedCactModel,
  type WordSpan,
} from "./cact.js";
export { SpeechEngine, computeWhistleGain, selectWasmBinary } from "./engine.js";
export { LATENCY_PRESETS, TranscriptionSession, resolveSessionConfig, type ResolvedSessionConfig } from "./session.js";
