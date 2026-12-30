/**
 * `whistle-wasm` — Main Library Entrypoint.
 * Re-exports the pure-WABT WASM ASR engine, SOTA SimulAlign+StreamAtt streaming pipeline,
 * Web Worker RPC client, browser microphone capture/recorder, and runtime capability helpers.
 */

export * from './engine-entry.js';
export { WhistleWorkerClient, type WorkerClientInitResult } from './worker-client.js';
export {
  MicrophoneCapture,
  AudioRecorder,
  decodeAudioFile,
  type MicrophoneCaptureOptions,
  type RecordedAudio,
} from './audio-capture.js';
