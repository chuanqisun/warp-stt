/**
 * Dedicated Web Worker Host for Whistle WASM (`whistle-wasm/worker`).
 * Runs `WhistleEngine` (plus its nested SharedArrayBuffer thread pool when available)
 * and `StreamingSession` completely off the main browser UI thread.
 */

import { WhistleEngine } from './engine.js';
import { StreamingSession } from './streaming.js';
import type { StreamOptions, StreamUpdate, TokenEvent, TranscribeOptions, TranscribeResult } from './types.js';

export type WorkerRequest =
  | {
      id: number;
      type: 'init';
      options: {
        modelUrl?: string;
        modelBytes?: Uint8Array;
        wasmMtUrl?: string;
        wasmStUrl?: string;
        wasmBytes?: Uint8Array;
        threads?: number;
        englishVocabFilter?: 'none' | 'conservative';
      };
    }
  | { id: number; type: 'transcribe'; pcm: Float32Array; options?: Omit<TranscribeOptions, 'onToken'>; streamTokens?: boolean }
  | { id: number; type: 'streamStart'; options?: Omit<StreamOptions, 'onUpdate'> }
  | { id: number; type: 'streamPush'; pcm: Float32Array; forcePass?: boolean }
  | { id: number; type: 'streamUpdateOptions'; options: Partial<Omit<StreamOptions, 'onUpdate'>> }
  | { id: number; type: 'streamFinalize' }
  | { id: number; type: 'dispose' };

export type WorkerResponse =
  | { id: number; type: 'ok'; data?: unknown }
  | { id: number; type: 'error'; message: string }
  | { id: number; type: 'progress'; phase: 'wasm' | 'model' | 'init'; loaded: number; total: number }
  | { id: number; type: 'token'; event: TokenEvent };

let engine: WhistleEngine | null = null;
let session: StreamingSession | null = null;

function post(msg: WorkerResponse): void {
  (self as unknown as DedicatedWorkerGlobalScope).postMessage(msg);
}

self.onmessage = async (e: MessageEvent<WorkerRequest>) => {
  const req = e.data;
  try {
    switch (req.type) {
      case 'init': {
        if (engine) {
          await engine.dispose();
          engine = null;
          session = null;
        }
        engine = await WhistleEngine.create({
          ...req.options,
          onProgress: (info) => post({ id: req.id, type: 'progress', ...info }),
        });
        post({
          id: req.id,
          type: 'ok',
          data: {
            threads: engine.threads,
            sharedMemory: engine.sharedMemory,
            wasmByteLength: engine.wasmByteLength,
            totalMemBytes: engine.totalMemBytes,
            loadMs: engine.loadMs,
            modelFormat: engine.modelFormat,
            decLayers: engine.decLayers,
            engramCount: engine.engramCount,
            vocabSize: engine.vocabSize,
            modelByteLength: engine.modelByteLength,
          },
        });
        break;
      }

      case 'transcribe': {
        if (!engine) throw new Error('Whistle worker not initialized');
        const result: TranscribeResult = engine.transcribe(req.pcm, {
          ...req.options,
          onToken: req.streamTokens
            ? (ev) => post({ id: req.id, type: 'token', event: ev })
            : undefined,
        });
        post({ id: req.id, type: 'ok', data: result });
        break;
      }

      case 'streamStart': {
        if (!engine) throw new Error('Whistle worker not initialized');
        session = new StreamingSession(engine, req.options ?? {});
        post({ id: req.id, type: 'ok', data: session.currentConfig });
        break;
      }

      case 'streamPush': {
        if (!session) throw new Error('Streaming session not started');
        const update: StreamUpdate | null = session.pushAudio(req.pcm, req.forcePass);
        post({ id: req.id, type: 'ok', data: update });
        break;
      }

      case 'streamUpdateOptions': {
        if (!session) throw new Error('Streaming session not started');
        session.updateOptions(req.options);
        post({ id: req.id, type: 'ok', data: session.currentConfig });
        break;
      }

      case 'streamFinalize': {
        if (!session) throw new Error('Streaming session not started');
        const finalUpdate: StreamUpdate = session.finalize();
        post({ id: req.id, type: 'ok', data: finalUpdate });
        break;
      }

      case 'dispose': {
        session = null;
        if (engine) {
          await engine.dispose();
          engine = null;
        }
        post({ id: req.id, type: 'ok' });
        break;
      }
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    post({ id: req.id, type: 'error', message });
  }
};
