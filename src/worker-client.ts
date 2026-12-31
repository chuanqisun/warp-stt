// SPDX-License-Identifier: Apache-2.0
// Subpath entry `warp-stt/worker`: Off-Main-Thread Dedicated Web Worker Transcriber.
// Implements `SpeechTranscriber` symmetrically with `Transcriber`.

import { resolveUrlString } from "./assets.js";
import { streamAudio } from "./session.js";
import {
  STT_SAMPLE_RATE,
  type AudioInput,
  type ModelInfo,
  type ProgressEvent,
  type RecognitionSession,
  type SessionOptions,
  type SpeechTranscriber,
  type StreamMode,
  type TokenEvent,
  type TranscribeOptions,
  type TranscribeResult,
  type TranscriberOptions,
  type TranscriptUpdate,
} from "./types.js";
import type { WorkerInitOptions, WorkerInitPayload, WorkerRequest, WorkerResponse } from "./worker.js";

export interface WorkerTranscriberOptions extends Omit<TranscriberOptions, "loadWasm"> {
  /** Pre-created `Worker` or factory (e.g. `() => new SttWorker()` from `warp-stt/worker-host?worker`). */
  worker?: Worker | (() => Worker);
}

type RpcPayload = WorkerRequest extends infer U ? (U extends { id: number } ? Omit<U, "id"> : never) : never;

interface PendingCall {
  resolve: (val: unknown) => void;
  reject: (err: Error) => void;
  onProgress?: (ev: ProgressEvent) => void;
  onToken?: (ev: TokenEvent) => void;
}

function resolveWorker(opt?: Worker | (() => Worker)): { worker: Worker; blobUrl: string | null } {
  if (opt) return { worker: typeof opt === "function" ? opt() : opt, blobUrl: null };
  const raw = new URL(/* @vite-ignore */ "./worker.js", import.meta.url);
  const url = raw.hostname === "esm.sh" ? new URL(/* @vite-ignore */ "./worker-host.mjs", import.meta.url) : raw;
  try {
    return { worker: new Worker(url, { type: "module" }), blobUrl: null };
  } catch {
    const blobUrl = URL.createObjectURL(new Blob([`import ${JSON.stringify(url.href)};`], { type: "application/javascript" }));
    return { worker: new Worker(blobUrl, { type: "module" }), blobUrl };
  }
}

export class WorkerTranscriber implements SpeechTranscriber {
  readonly threads: number;
  readonly sharedMemory: boolean;
  readonly wasmByteLength: number;
  readonly initMs: number;
  readonly sampleRate = STT_SAMPLE_RATE;
  readonly modelInfo: ModelInfo;

  private readonly worker: Worker;
  private readonly blobUrl: string | null;
  private readonly pending = new Map<number, PendingCall>();
  private nextId = 1;
  private nextSessionId = 1;
  private disposed = false;

  private constructor(worker: Worker, blobUrl: string | null, init: WorkerInitPayload) {
    this.worker = worker;
    this.blobUrl = blobUrl;
    this.threads = init.threads;
    this.sharedMemory = init.sharedMemory;
    this.wasmByteLength = init.wasmByteLength;
    this.initMs = init.initMs;
    this.modelInfo = init.modelInfo;
    this.worker.addEventListener("message", this.onMessage);
    this.worker.addEventListener("error", this.onError);
  }

  /** Spawn a dedicated Web Worker (auto-spawning with `esm.sh` Blob shim fallback) and initialize `Transcriber` inside it. */
  static async create(options: WorkerTranscriberOptions = {}): Promise<WorkerTranscriber> {
    const { worker: workerOpt, onProgress, wasmBaseUrl, model, ...rest } = options;
    const { worker, blobUrl } = resolveWorker(workerOpt);

    const initOpts: WorkerInitOptions = {
      ...rest,
      model: model instanceof Uint8Array ? model : resolveUrlString(model),
      wasmBaseUrl: resolveUrlString(wasmBaseUrl),
    };

    try {
      const init = await new Promise<WorkerInitPayload>((resolve, reject) => {
        const cleanup = () => {
          worker.removeEventListener("message", onMsg);
          worker.removeEventListener("error", onErr);
        };
        const onMsg = (e: MessageEvent<WorkerResponse>) => {
          const msg = e.data;
          if (msg.id !== 0) return;
          if (msg.type === "progress") {
            onProgress?.(msg.event);
            return;
          }
          cleanup();
          if (msg.type === "error") reject(new Error(msg.message));
          else if (msg.type === "ok") resolve(msg.data as WorkerInitPayload);
        };
        const onErr = (err: ErrorEvent) => {
          cleanup();
          reject(new Error(err.message || "warp-stt worker failed to initialize"));
        };
        worker.addEventListener("message", onMsg);
        worker.addEventListener("error", onErr);
        worker.postMessage({ id: 0, type: "init", options: initOpts } satisfies WorkerRequest);
      });

      return new WorkerTranscriber(worker, blobUrl, init);
    } catch (err) {
      worker.terminate();
      if (blobUrl) URL.revokeObjectURL(blobUrl);
      throw err;
    }
  }

  private readonly onMessage = (e: MessageEvent<WorkerResponse>): void => {
    const msg = e.data;
    const call = this.pending.get(msg.id);
    if (!call) return;
    if (msg.type === "progress") return call.onProgress?.(msg.event);
    if (msg.type === "token") return call.onToken?.(msg.event);
    this.pending.delete(msg.id);
    if (msg.type === "error") call.reject(new Error(msg.message));
    else call.resolve(msg.data);
  };

  private readonly onError = (err: ErrorEvent): void => {
    const error = new Error(err.message || "warp-stt worker crashed");
    for (const call of this.pending.values()) call.reject(error);
    this.pending.clear();
  };

  private rpc<T>(payload: RpcPayload, transfer: Transferable[] = [], onToken?: (ev: TokenEvent) => void): Promise<T> {
    if (this.disposed) return Promise.reject(new Error("warp-stt WorkerTranscriber has been disposed"));
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as (v: unknown) => void, reject, onToken });
      this.worker.postMessage({ ...payload, id }, transfer);
    });
  }

  async transcribe(pcm: Float32Array, options: TranscribeOptions = {}): Promise<TranscribeResult> {
    const { onToken, ...rest } = options;
    const copy = new Float32Array(pcm);
    return this.rpc<TranscribeResult>({ type: "transcribe", pcm: copy, options: rest, streamTokens: Boolean(onToken) }, [copy.buffer], onToken);
  }

  stream(input: AudioInput, options?: SessionOptions): AsyncGenerator<TranscriptUpdate, void, void> {
    return streamAudio(this, input, options);
  }

  createSession(options: SessionOptions = {}): RecognitionSession {
    const sessionId = this.nextSessionId++;
    const mode: StreamMode = options.mode ?? "full-duplex";
    let onUpdate = options.onUpdate;
    const { onUpdate: _ignored, ...initOpts } = options;
    let chain: Promise<unknown> = this.rpc<void>({ type: "sessionStart", sessionId, options: initOpts });
    let disposed = false;

    const enqueue = <T>(fn: () => Promise<T>): Promise<T> => {
      const next = chain.then(fn, fn);
      chain = next.catch(() => {});
      return next;
    };

    return {
      mode,
      push: (pcmChunk, forcePass = false) => {
        if (disposed) return Promise.resolve(null);
        const copy = new Float32Array(pcmChunk);
        return enqueue(async () => {
          const update = await this.rpc<TranscriptUpdate | null>({ type: "sessionPush", sessionId, pcm: copy, forcePass }, [copy.buffer]);
          if (update && !disposed) onUpdate?.(update);
          return update;
        });
      },
      update: (opts) => {
        if (disposed) return Promise.resolve();
        if (opts.onUpdate !== undefined) onUpdate = opts.onUpdate;
        const { onUpdate: _cb, ...rest } = opts;
        return enqueue(() => this.rpc<void>({ type: "sessionUpdate", sessionId, options: rest }));
      },
      finalize: () =>
        enqueue(async () => {
          const fin = await this.rpc<TranscriptUpdate>({ type: "sessionFinalize", sessionId });
          if (!disposed) onUpdate?.(fin);
          return fin;
        }),
      reset: () => (disposed ? Promise.resolve() : enqueue(() => this.rpc<void>({ type: "sessionReset", sessionId }))),
      dispose: () => {
        if (disposed) return Promise.resolve();
        disposed = true;
        onUpdate = undefined;
        return enqueue(() => (this.disposed ? Promise.resolve() : this.rpc<void>({ type: "sessionDispose", sessionId }).catch(() => {})));
      },
    };
  }

  async dispose(): Promise<void> {
    if (this.disposed) return;
    try {
      await Promise.race([this.rpc<void>({ type: "dispose" }).catch(() => {}), new Promise<void>((resolve) => setTimeout(resolve, 250))]);
    } finally {
      this.disposed = true;
      this.worker.removeEventListener("message", this.onMessage);
      this.worker.removeEventListener("error", this.onError);
      const err = new Error("warp-stt WorkerTranscriber disposed");
      for (const call of this.pending.values()) call.reject(err);
      this.pending.clear();
      this.worker.terminate();
      if (this.blobUrl) URL.revokeObjectURL(this.blobUrl);
    }
  }
}
