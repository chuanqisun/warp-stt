// SPDX-License-Identifier: Apache-2.0
// Subpath entry `warp-stt/worker`: Off-Main-Thread Dedicated Web Worker Client.
// Implements the full `SpeechRecognizer` contract symmetrically with `SpeechEngine`.

import {
  SAMPLE_RATE,
  type EngineOptions,
  type ModelInfo,
  type ProgressEvent,
  type RecognitionSession,
  type SessionOptions,
  type SpeechRecognizer,
  type StreamMode,
  type TokenEvent,
  type TranscribeOptions,
  type TranscribeResult,
  type TranscriptUpdate,
} from "./types.js";
import type { WorkerInitOptions, WorkerInitPayload, WorkerRequest, WorkerResponse } from "./worker.js";

export interface WorkerClientOptions extends Omit<EngineOptions, "loadWasm"> {
  /** Optional custom factory for bundler-created module Workers (e.g. Vite `?worker`). */
  createWorker?: () => Worker;
}

type RpcPayload = WorkerRequest extends infer U ? (U extends { id: number } ? Omit<U, "id"> : never) : never;

interface PendingCall {
  resolve: (val: unknown) => void;
  reject: (err: Error) => void;
  onProgress?: (ev: ProgressEvent) => void;
  onToken?: (ev: TokenEvent) => void;
}

function resolveUrlForWorker(url?: string | URL): string | undefined {
  if (!url) return undefined;
  if (url instanceof URL) return url.href;
  const base = (typeof document !== "undefined" && document.baseURI) || (typeof location !== "undefined" && location.href) || undefined;
  if (!base) return url;
  try {
    return new URL(url, base).href;
  } catch {
    return url;
  }
}

function createDefaultModuleWorker(): { worker: Worker; blobUrl: string | null } {
  const raw = new URL(/* @vite-ignore */ "./worker.js", import.meta.url);
  // esm.sh exposes the worker host export at `./worker-host.mjs` rather than `./worker.js`
  const url = raw.hostname === "esm.sh" ? new URL(/* @vite-ignore */ "./worker-host.mjs", import.meta.url) : raw;
  try {
    return { worker: new Worker(url, { type: "module" }), blobUrl: null };
  } catch {
    // Cross-origin CDN fallback (e.g. esm.sh) via minimal module Blob shim
    const blobUrl = URL.createObjectURL(new Blob([`import ${JSON.stringify(url.href)};`], { type: "application/javascript" }));
    return { worker: new Worker(blobUrl, { type: "module" }), blobUrl };
  }
}

export class WorkerClient implements SpeechRecognizer {
  readonly threads: number;
  readonly sharedMemory: boolean;
  readonly wasmByteLength: number;
  readonly initMs: number;
  readonly sampleRate = SAMPLE_RATE;
  readonly modelInfo: ModelInfo;

  private readonly worker: Worker;
  private readonly blobUrl: string | null;
  private readonly pending = new Map<number, PendingCall>();
  private nextId = 1;
  private nextSessionId = 1;

  private constructor(worker: Worker, blobUrl: string | null, init: WorkerInitPayload) {
    this.worker = worker;
    this.blobUrl = blobUrl;
    this.threads = init.threads;
    this.sharedMemory = init.sharedMemory;
    this.wasmByteLength = init.wasmByteLength;
    this.initMs = init.initMs;
    this.modelInfo = init.modelInfo;
    this.bindHandlers();
  }

  /**
   * Spawn a dedicated Web Worker (using `createWorker` if provided, or auto-spawning with
   * `esm.sh` cross-origin Blob shim fallback) and initialize the WASM ASR engine inside it.
   */
  static async create(options: WorkerClientOptions = {}): Promise<WorkerClient> {
    const { createWorker, onProgress, wasmBaseUrl, ...rest } = options;
    const { worker, blobUrl } = createWorker ? { worker: createWorker(), blobUrl: null } : createDefaultModuleWorker();

    const initOpts: WorkerInitOptions = {
      ...rest,
      modelUrl: resolveUrlForWorker(rest.modelUrl),
      wasmBaseUrl: resolveUrlForWorker(wasmBaseUrl),
      wasmMtUrl: resolveUrlForWorker(rest.wasmMtUrl),
      wasmStUrl: resolveUrlForWorker(rest.wasmStUrl),
      wasmMtSimdUrl: resolveUrlForWorker(rest.wasmMtSimdUrl),
      wasmStSimdUrl: resolveUrlForWorker(rest.wasmStSimdUrl),
    };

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

    return new WorkerClient(worker, blobUrl, init);
  }

  private bindHandlers(): void {
    this.worker.addEventListener("message", (e: MessageEvent<WorkerResponse>) => {
      const msg = e.data;
      const call = this.pending.get(msg.id);
      if (!call) return;
      if (msg.type === "progress") {
        call.onProgress?.(msg.event);
        return;
      }
      if (msg.type === "token") {
        call.onToken?.(msg.event);
        return;
      }
      this.pending.delete(msg.id);
      if (msg.type === "error") call.reject(new Error(msg.message));
      else call.resolve(msg.data);
    });
    this.worker.addEventListener("error", (err) => {
      const error = new Error(err.message || "warp-stt worker crashed");
      for (const call of this.pending.values()) call.reject(error);
      this.pending.clear();
    });
  }

  private rpc<T>(payload: RpcPayload, transfer: Transferable[] = [], onToken?: (ev: TokenEvent) => void): Promise<T> {
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as (v: unknown) => void, reject, onToken });
      this.worker.postMessage({ ...payload, id }, transfer);
    });
  }

  /** Batch mode: transcribe complete 16 kHz mono Float32 PCM off the main thread. */
  async transcribe(pcm: Float32Array, options: TranscribeOptions = {}): Promise<TranscribeResult> {
    const { onToken, ...rest } = options;
    const copy = new Float32Array(pcm);
    return this.rpc<TranscribeResult>({ type: "transcribe", pcm: copy, options: rest, streamTokens: Boolean(onToken) }, [copy.buffer], onToken);
  }

  /** Create an off-main-thread `'full-duplex'` or `'half-duplex'` recognition session. */
  createSession(options: SessionOptions = {}): RecognitionSession {
    const sessionId = this.nextSessionId++;
    const mode: StreamMode = options.mode ?? "full-duplex";
    let onUpdate = options.onUpdate;
    const { onUpdate: _ignored, ...initOpts } = options;
    const ready = this.rpc<void>({ type: "sessionStart", sessionId, options: initOpts });

    return {
      mode,
      push: async (pcmChunk: Float32Array, forcePass = false) => {
        await ready;
        const copy = new Float32Array(pcmChunk);
        const update = await this.rpc<TranscriptUpdate | null>({ type: "sessionPush", sessionId, pcm: copy, forcePass }, [copy.buffer]);
        if (update) onUpdate?.(update);
        return update;
      },
      updateOptions: async (opts: Partial<SessionOptions>) => {
        await ready;
        if (opts.onUpdate !== undefined) onUpdate = opts.onUpdate;
        const { onUpdate: _cb, ...rest } = opts;
        await this.rpc<void>({ type: "sessionUpdate", sessionId, options: rest });
      },
      finalize: async () => {
        await ready;
        const fin = await this.rpc<TranscriptUpdate>({ type: "sessionFinalize", sessionId });
        onUpdate?.(fin);
        return fin;
      },
      reset: async () => {
        await ready;
        await this.rpc<void>({ type: "sessionReset", sessionId });
      },
    };
  }

  async dispose(): Promise<void> {
    try {
      await this.rpc<void>({ type: "dispose" });
    } finally {
      this.worker.terminate();
      if (this.blobUrl) URL.revokeObjectURL(this.blobUrl);
    }
  }
}
