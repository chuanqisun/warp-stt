/**
 * WhistleWorkerClient — Main-thread async RPC client for the Whistle Web Worker.
 * Implements `WhistleTranscriber` so UI code stays completely responsive during
 * model loading, whole-audio transcription, and live streaming!
 */

import type {
  ModelFormat,
  StreamOptions,
  StreamUpdate,
  TokenEvent,
  TranscribeOptions,
  TranscribeResult,
  WhistleLoadOptions,
  WhistleModelInfo,
  WhistleTranscriber,
} from './types.js';
import type { WorkerRequest, WorkerResponse } from './worker.js';

type WorkerRequestPayload = WorkerRequest extends infer U
  ? U extends { id: number }
    ? Omit<U, 'id'>
    : never
  : never;

export interface WorkerClientInitResult {
  threads: number;
  sharedMemory: boolean;
  wasmByteLength: number;
  totalMemBytes: number;
  loadMs: number;
  modelFormat: ModelFormat;
  decLayers: number;
  engramCount: number;
  vocabSize: number;
  modelByteLength: number;
}

interface PendingCall {
  resolve: (val: unknown) => void;
  reject: (err: Error) => void;
  onProgress?: WhistleLoadOptions['onProgress'];
  onToken?: (event: TokenEvent) => void;
}

function resolveUrlForWorker(url?: string): string | undefined {
  if (!url) return url;
  const base =
    (typeof document !== 'undefined' && document.baseURI) ||
    (typeof location !== 'undefined' && location.href) ||
    undefined;
  if (!base) return url;
  try {
    return new URL(url, base).href;
  } catch {
    return url;
  }
}

export class WhistleWorkerClient implements WhistleTranscriber {
  private readonly worker: Worker;
  private nextId = 1;
  private pending = new Map<number, PendingCall>();
  private streamOnUpdate?: (update: StreamUpdate) => void;

  private _ready = false;
  private _threads = 1;
  private _sharedMemory = false;
  private _wasmByteLength = 0;
  private _totalMemBytes = 0;
  private _loadMs = 0;
  private _modelFormat: ModelFormat = 'multilingual-v1';
  private _decLayers = 0;
  private _engramCount = 0;
  private _vocabSize = 0;
  private _modelByteLength = 0;

  constructor(worker: Worker) {
    this.worker = worker;
    this.worker.onmessage = (e: MessageEvent<WorkerResponse>) => {
      const msg = e.data;
      const call = this.pending.get(msg.id);
      if (!call) return;
      if (msg.type === 'progress') {
        call.onProgress?.({ phase: msg.phase, loaded: msg.loaded, total: msg.total });
        return;
      }
      if (msg.type === 'token') {
        call.onToken?.(msg.event);
        return;
      }
      this.pending.delete(msg.id);
      if (msg.type === 'error') {
        call.reject(new Error(msg.message));
      } else {
        call.resolve(msg.data);
      }
    };
    this.worker.onerror = (err) => {
      const error = new Error(err.message || 'Whistle worker crashed');
      for (const call of this.pending.values()) call.reject(error);
      this.pending.clear();
    };
  }

  /**
   * Create a `WhistleWorkerClient` backed by a caller-supplied Worker instance
   * (e.g. `new Worker(new URL('whistle-wasm/worker', import.meta.url), { type: 'module' })`)
   * and initialize the engine inside the worker.
   */
  static async create(worker: Worker, options: WhistleLoadOptions): Promise<WhistleWorkerClient> {
    const client = new WhistleWorkerClient(worker);
    await client.init(options);
    return client;
  }

  get ready(): boolean { return this._ready; }
  get threads(): number { return this._threads; }
  get sharedMemory(): boolean { return this._sharedMemory; }
  get wasmByteLength(): number { return this._wasmByteLength; }
  get totalMemBytes(): number { return this._totalMemBytes; }
  get loadMs(): number { return this._loadMs; }
  get modelFormat(): ModelFormat { return this._modelFormat; }
  get decLayers(): number { return this._decLayers; }
  get engramCount(): number { return this._engramCount; }
  get vocabSize(): number { return this._vocabSize; }
  get modelByteLength(): number { return this._modelByteLength; }
  get modelInfo(): WhistleModelInfo {
    return {
      format: this._modelFormat,
      decLayers: this._decLayers,
      engramCount: this._engramCount,
      vocabSize: this._vocabSize,
      modelByteLength: this._modelByteLength,
      totalMemBytes: this._totalMemBytes,
    };
  }

  private rpc<T>(
    payload: WorkerRequestPayload,
    transfer: Transferable[] = [],
    hooks?: { onProgress?: WhistleLoadOptions['onProgress']; onToken?: (ev: TokenEvent) => void },
  ): Promise<T> {
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (v: unknown) => void,
        reject,
        onProgress: hooks?.onProgress,
        onToken: hooks?.onToken,
      });
      this.worker.postMessage({ ...payload, id }, transfer);
    });
  }

  async init(options: WhistleLoadOptions): Promise<WorkerClientInitResult> {
    const { onProgress, ...rest } = options;
    const resolvedOptions = {
      ...rest,
      modelUrl: resolveUrlForWorker(rest.modelUrl),
      wasmMtUrl: resolveUrlForWorker(rest.wasmMtUrl),
      wasmStUrl: resolveUrlForWorker(rest.wasmStUrl),
    };
    const res = await this.rpc<WorkerClientInitResult>(
      { type: 'init', options: resolvedOptions },
      [],
      { onProgress },
    );
    this._ready = true;
    this._threads = res.threads;
    this._sharedMemory = res.sharedMemory;
    this._wasmByteLength = res.wasmByteLength;
    this._totalMemBytes = res.totalMemBytes;
    this._loadMs = res.loadMs;
    this._modelFormat = res.modelFormat;
    this._decLayers = res.decLayers;
    this._engramCount = res.engramCount;
    this._vocabSize = res.vocabSize;
    this._modelByteLength = res.modelByteLength;
    return res;
  }

  async transcribe(pcm: Float32Array, options: TranscribeOptions = {}): Promise<TranscribeResult> {
    const { onToken, ...rest } = options;
    // Clone PCM slice so caller's buffer remains usable even after transfer
    const copy = new Float32Array(pcm);
    return this.rpc<TranscribeResult>(
      { type: 'transcribe', pcm: copy, options: rest, streamTokens: Boolean(onToken) },
      [copy.buffer],
      { onToken },
    );
  }

  async startStream(options: StreamOptions = {}): Promise<void> {
    const { onUpdate, ...rest } = options;
    this.streamOnUpdate = onUpdate;
    await this.rpc({ type: 'streamStart', options: rest });
  }

  async pushStreamAudio(pcmChunk: Float32Array, forcePass = false): Promise<StreamUpdate | null> {
    const copy = new Float32Array(pcmChunk);
    const update = await this.rpc<StreamUpdate | null>(
      { type: 'streamPush', pcm: copy, forcePass },
      [copy.buffer],
    );
    if (update && this.streamOnUpdate) this.streamOnUpdate(update);
    return update;
  }

  async updateStreamOptions(options: Partial<StreamOptions>): Promise<void> {
    const { onUpdate, ...rest } = options;
    if (onUpdate !== undefined) this.streamOnUpdate = onUpdate;
    await this.rpc({ type: 'streamUpdateOptions', options: rest });
  }

  async finalizeStream(): Promise<StreamUpdate> {
    const update = await this.rpc<StreamUpdate>({ type: 'streamFinalize' });
    if (this.streamOnUpdate) this.streamOnUpdate(update);
    return update;
  }

  async dispose(): Promise<void> {
    try {
      await this.rpc({ type: 'dispose' });
    } finally {
      this._ready = false;
      this.worker.terminate();
    }
  }
}
