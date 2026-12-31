// SPDX-License-Identifier: Apache-2.0
// Dedicated Web Worker Host for `warp-stt` (`warp-stt/worker-host`).
// Runs `SpeechEngine` (plus nested SharedArrayBuffer thread pool) and `TranscriptionSession` off the main thread.

import { SpeechEngine } from './engine.js';
import type { TranscriptionSession } from './session.js';
import type {
  EngineOptions,
  ModelInfo,
  ProgressEvent,
  SessionOptions,
  TokenEvent,
  TranscribeOptions,
  TranscribeResult,
  TranscriptUpdate,
} from './types.js';

export type WorkerInitOptions = Omit<EngineOptions, 'loadWasm' | 'onProgress' | 'wasmBaseUrl' | 'modelUrl'> & {
  modelUrl?: string;
  wasmBaseUrl?: string;
};

export type WorkerRequest =
  | { id: number; type: 'init'; options: WorkerInitOptions }
  | { id: number; type: 'transcribe'; pcm: Float32Array; options?: Omit<TranscribeOptions, 'onToken'>; streamTokens?: boolean }
  | { id: number; type: 'sessionStart'; sessionId: number; options?: Omit<SessionOptions, 'onUpdate'> }
  | { id: number; type: 'sessionPush'; sessionId: number; pcm: Float32Array; forcePass?: boolean }
  | { id: number; type: 'sessionUpdate'; sessionId: number; options: Partial<Omit<SessionOptions, 'onUpdate'>> }
  | { id: number; type: 'sessionFinalize'; sessionId: number }
  | { id: number; type: 'sessionReset'; sessionId: number }
  | { id: number; type: 'dispose' };

export type WorkerInitPayload = {
  threads: number;
  sharedMemory: boolean;
  wasmByteLength: number;
  initMs: number;
  modelInfo: ModelInfo;
};

export type WorkerResponse =
  | { id: number; type: 'ok'; data?: unknown }
  | { id: number; type: 'error'; message: string }
  | { id: number; type: 'progress'; event: ProgressEvent }
  | { id: number; type: 'token'; event: TokenEvent };

let engine: SpeechEngine | null = null;
const sessions = new Map<number, TranscriptionSession>();

const post = (msg: WorkerResponse): void => {
  (self as unknown as DedicatedWorkerGlobalScope).postMessage(msg);
};

self.onmessage = async (e: MessageEvent<WorkerRequest>) => {
  const req = e.data;
  try {
    switch (req.type) {
      case 'init': {
        sessions.clear();
        if (engine) {
          await engine.dispose();
          engine = null;
        }
        engine = await SpeechEngine.create({
          ...req.options,
          onProgress: (event) => post({ id: req.id, type: 'progress', event }),
        });
        const data: WorkerInitPayload = {
          threads: engine.threads,
          sharedMemory: engine.sharedMemory,
          wasmByteLength: engine.wasmByteLength,
          initMs: engine.initMs,
          modelInfo: engine.modelInfo,
        };
        post({ id: req.id, type: 'ok', data });
        break;
      }

      case 'transcribe': {
        if (!engine) throw new Error('warp-stt worker not initialized');
        const result: TranscribeResult = engine.transcribe(req.pcm, {
          ...req.options,
          onToken: req.streamTokens ? (event) => post({ id: req.id, type: 'token', event }) : undefined,
        });
        post({ id: req.id, type: 'ok', data: result });
        break;
      }

      case 'sessionStart': {
        if (!engine) throw new Error('warp-stt worker not initialized');
        sessions.set(req.sessionId, engine.createSession(req.options ?? {}));
        post({ id: req.id, type: 'ok' });
        break;
      }

      case 'sessionPush': {
        const s = sessions.get(req.sessionId);
        if (!s) throw new Error(`Session ${req.sessionId} not active`);
        const update: TranscriptUpdate | null = s.push(req.pcm, req.forcePass);
        post({ id: req.id, type: 'ok', data: update });
        break;
      }

      case 'sessionUpdate': {
        const s = sessions.get(req.sessionId);
        if (!s) throw new Error(`Session ${req.sessionId} not active`);
        s.updateOptions(req.options);
        post({ id: req.id, type: 'ok' });
        break;
      }

      case 'sessionFinalize': {
        const s = sessions.get(req.sessionId);
        if (!s) throw new Error(`Session ${req.sessionId} not active`);
        const finalUpdate: TranscriptUpdate = s.finalize();
        post({ id: req.id, type: 'ok', data: finalUpdate });
        break;
      }

      case 'sessionReset': {
        sessions.get(req.sessionId)?.reset();
        post({ id: req.id, type: 'ok' });
        break;
      }

      case 'dispose': {
        sessions.clear();
        if (engine) {
          await engine.dispose();
          engine = null;
        }
        post({ id: req.id, type: 'ok' });
        break;
      }
    }
  } catch (err) {
    post({ id: req.id, type: 'error', message: err instanceof Error ? err.message : String(err) });
  }
};
