// SPDX-License-Identifier: Apache-2.0
// Dedicated Web Worker Host for `warp-stt` (`warp-stt/worker-host`).
// Runs `Transcriber` (plus nested SharedArrayBuffer thread pool) and `TranscriptionSession` off the main thread.

import { Transcriber } from "./engine.js";
import type { TranscriptionSession } from "./session.js";
import type {
  ModelInfo,
  ProgressEvent,
  SessionOptions,
  TokenEvent,
  TranscribeOptions,
  TranscribeResult,
  TranscriberOptions,
  TranscriptUpdate,
} from "./types.js";

export type WorkerInitOptions = Omit<TranscriberOptions, "loadWasm" | "onProgress" | "wasmBaseUrl" | "model"> & {
  model?: string | Uint8Array;
  wasmBaseUrl?: string;
};

export type WorkerRequest =
  | { id: number; type: "init"; options: WorkerInitOptions }
  | { id: number; type: "transcribe"; pcm: Float32Array; options?: Omit<TranscribeOptions, "onToken">; streamTokens?: boolean }
  | { id: number; type: "sessionStart"; sessionId: number; options?: Omit<SessionOptions, "onUpdate"> }
  | { id: number; type: "sessionPush"; sessionId: number; pcm: Float32Array; forcePass?: boolean }
  | { id: number; type: "sessionUpdate"; sessionId: number; options: Partial<Omit<SessionOptions, "onUpdate">> }
  | { id: number; type: "sessionFinalize"; sessionId: number }
  | { id: number; type: "sessionReset"; sessionId: number }
  | { id: number; type: "sessionDispose"; sessionId: number }
  | { id: number; type: "dispose" };

export type WorkerInitPayload = {
  threads: number;
  sharedMemory: boolean;
  wasmByteLength: number;
  initMs: number;
  modelInfo: ModelInfo;
};

export type WorkerResponse =
  | { id: number; type: "ok"; data?: unknown }
  | { id: number; type: "error"; message: string }
  | { id: number; type: "progress"; event: ProgressEvent }
  | { id: number; type: "token"; event: TokenEvent };

let engine: Transcriber | null = null;
const sessions = new Map<number, TranscriptionSession>();

const post = (msg: WorkerResponse): void => {
  (self as unknown as DedicatedWorkerGlobalScope).postMessage(msg);
};

const requireEngine = (): Transcriber => {
  if (!engine) throw new Error("warp-stt worker not initialized");
  return engine;
};

const requireSession = (id: number): TranscriptionSession => {
  const s = sessions.get(id);
  if (!s) throw new Error(`Session ${id} not active`);
  return s;
};

const clearSessions = (): void => {
  for (const s of sessions.values()) s.dispose();
  sessions.clear();
};

self.onmessage = async (e: MessageEvent<WorkerRequest>) => {
  const req = e.data;
  try {
    switch (req.type) {
      case "init": {
        clearSessions();
        if (engine) {
          await engine.dispose();
          engine = null;
        }
        engine = await Transcriber.create({
          ...req.options,
          onProgress: (event) => post({ id: req.id, type: "progress", event }),
        });
        const data: WorkerInitPayload = {
          threads: engine.threads,
          sharedMemory: engine.sharedMemory,
          wasmByteLength: engine.wasmByteLength,
          initMs: engine.initMs,
          modelInfo: engine.modelInfo,
        };
        post({ id: req.id, type: "ok", data });
        break;
      }

      case "transcribe": {
        const result: TranscribeResult = requireEngine().transcribe(req.pcm, {
          ...req.options,
          onToken: req.streamTokens ? (event) => post({ id: req.id, type: "token", event }) : undefined,
        });
        post({ id: req.id, type: "ok", data: result });
        break;
      }

      case "sessionStart":
        sessions.set(req.sessionId, requireEngine().createSession(req.options ?? {}));
        post({ id: req.id, type: "ok" });
        break;

      case "sessionPush": {
        const update: TranscriptUpdate | null = requireSession(req.sessionId).push(req.pcm, req.forcePass);
        post({ id: req.id, type: "ok", data: update });
        break;
      }

      case "sessionUpdate":
        requireSession(req.sessionId).update(req.options);
        post({ id: req.id, type: "ok" });
        break;

      case "sessionFinalize":
        post({ id: req.id, type: "ok", data: requireSession(req.sessionId).finalize() });
        break;

      case "sessionReset":
        sessions.get(req.sessionId)?.reset();
        post({ id: req.id, type: "ok" });
        break;

      case "sessionDispose":
        sessions.get(req.sessionId)?.dispose();
        sessions.delete(req.sessionId);
        post({ id: req.id, type: "ok" });
        break;

      case "dispose":
        clearSessions();
        if (engine) {
          await engine.dispose();
          engine = null;
        }
        post({ id: req.id, type: "ok" });
        break;
    }
  } catch (err) {
    post({ id: req.id, type: "error", message: err instanceof Error ? err.message : String(err) });
  }
};
