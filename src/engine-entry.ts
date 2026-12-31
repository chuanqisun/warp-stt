// SPDX-License-Identifier: Apache-2.0
// Subpath entry `warp-stt/engine`: Pure WebAssembly Relaxed-SIMD Speech Transcription (zero DOM / Web Audio).

export {
  STT_SAMPLE_RATE,
  SUPPORTED_LANGUAGES,
  type AudioInput,
  type EncodeStats,
  type LatencyPreset,
  type ModelInfo,
  type ProgressEvent,
  type RecognitionSession,
  type SessionOptions,
  type SessionStats,
  type SessionTuning,
  type SpeechTranscriber,
  type StreamMode,
  type SttCapabilities,
  type SupportedLanguage,
  type TokenEvent,
  type TranscribeOptions,
  type TranscribeResult,
  type TranscriberOptions,
  type TranscriptionMode,
  type TranscriptUpdate,
  type TranscriptWord,
  type WasmLoader,
} from "./types.js";

export { modelCache, type ModelDownloadOptions } from "./assets.js";
export { getSttCapabilities } from "./capabilities.js";
export { Transcriber } from "./engine.js";
export { TranscriptionSession } from "./session.js";
