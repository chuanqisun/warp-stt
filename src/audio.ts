// SPDX-License-Identifier: Apache-2.0
// Subpath entry `warp-stt/audio`: Decoupled PCM/WAV utilities and browser `Microphone` / `Recorder`.
// Zero dependency on `warp-stt/engine` or WASM; composes symmetrically with `warp-tts/audio` (`Speaker`).

import { STT_SAMPLE_RATE } from "./types.js";
import { WORKLET_PROCESSOR_CODE, WORKLET_PROCESSOR_NAME } from "./worklet-processor.js";

export { STT_SAMPLE_RATE };

export function computeRms(pcm: Float32Array): number {
  if (pcm.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < pcm.length; i++) sum += pcm[i] * pcm[i];
  return Math.sqrt(sum / pcm.length);
}

/** Hann-windowed sinc anti-aliased resampler from `srcRate` to `dstRate` (default `16000` Hz). */
export function resamplePcm(input: Float32Array, srcRate: number, dstRate: number = STT_SAMPLE_RATE): Float32Array {
  if (input.length === 0 || srcRate === dstRate) return srcRate === dstRate ? input : new Float32Array(0);
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(outLen);
  const cutoff = Math.min(1.0, dstRate / srcRate) * 0.92;
  const halfTaps = ratio > 1 ? Math.min(16, Math.ceil(4 * ratio)) : 6;

  for (let i = 0; i < outLen; i++) {
    const center = i * ratio;
    const cInt = Math.floor(center);
    let acc = 0;
    let wSum = 0;
    const kStart = Math.max(0, cInt - halfTaps);
    const kEnd = Math.min(input.length - 1, cInt + halfTaps);
    for (let k = kStart; k <= kEnd; k++) {
      const x = k - center;
      const arg = x * cutoff;
      const sinc = Math.abs(arg) < 1e-7 ? 1.0 : Math.sin(Math.PI * arg) / (Math.PI * arg);
      const w = sinc * 0.5 * (1 + Math.cos((Math.PI * x) / (halfTaps + 1)));
      acc += input[k] * w;
      wSum += w;
    }
    out[i] = wSum > 1e-9 ? acc / wSum : 0;
  }
  return out;
}

export function downmixToMono(channels: readonly Float32Array[]): Float32Array {
  if (channels.length === 0) return new Float32Array(0);
  if (channels.length === 1) return channels[0];
  const n = channels[0].length;
  const mono = new Float32Array(n);
  const inv = 1 / channels.length;
  for (let c = 0; c < channels.length; c++) {
    const ch = channels[c];
    for (let i = 0; i < n; i++) mono[i] += ch[i] * inv;
  }
  return mono;
}

/** Encode mono Float32 PCM (`[-1, 1]`) as a 16-bit PCM RIFF WAVE file. */
export function encodeWav(pcm: Float32Array, sampleRate: number = STT_SAMPLE_RATE): Uint8Array {
  const dataBytes = pcm.length * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const dv = new DataView(buf);
  const str = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i));
  };
  str(0, "RIFF");
  dv.setUint32(4, 36 + dataBytes, true);
  str(8, "WAVE");
  str(12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  str(36, "data");
  dv.setUint32(40, dataBytes, true);

  for (let i = 0, off = 44; i < pcm.length; i++, off += 2) {
    const v = Math.max(-1, Math.min(1, pcm[i]));
    dv.setInt16(off, Math.round(v * (v < 0 ? 32768 : 32767)), true);
  }
  return new Uint8Array(buf);
}

/** Decode RIFF WAVE (8/16/24/32-bit PCM or 32-bit IEEE float, mono or multi-channel) to mono Float32 PCM. */
export function decodeWav(wavBytes: Uint8Array): { pcm: Float32Array; sampleRate: number; channels: number } {
  const dv = new DataView(wavBytes.buffer, wavBytes.byteOffset, wavBytes.byteLength);
  if (wavBytes.byteLength < 44) throw new Error("WAV buffer too short");
  const tag = (o: number) => String.fromCharCode(dv.getUint8(o), dv.getUint8(o + 1), dv.getUint8(o + 2), dv.getUint8(o + 3));
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("Invalid RIFF/WAVE header");

  let format = 1;
  let channels = 1;
  let sampleRate: number = STT_SAMPLE_RATE;
  let bits = 16;
  let dataOff = -1;
  let dataSize = 0;

  for (let off = 12; off + 8 <= wavBytes.byteLength;) {
    const id = tag(off);
    const size = dv.getUint32(off + 4, true);
    const body = off + 8;
    if (id === "fmt ") {
      format = dv.getUint16(body, true);
      channels = dv.getUint16(body + 2, true);
      sampleRate = dv.getUint32(body + 4, true);
      bits = dv.getUint16(body + 14, true);
    } else if (id === "data") {
      dataOff = body;
      dataSize = Math.min(size, wavBytes.byteLength - body);
      break;
    }
    off = body + size + (size & 1);
  }
  if (dataOff < 0) throw new Error("WAV file missing data chunk");

  const bps = bits >> 3;
  const frameBytes = bps * channels;
  const numFrames = Math.floor(dataSize / frameBytes);
  const pcm = new Float32Array(numFrames);

  for (let f = 0; f < numFrames; f++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) {
      const p = dataOff + f * frameBytes + c * bps;
      if (format === 3 && bits === 32) sum += dv.getFloat32(p, true);
      else if (bits === 16) sum += dv.getInt16(p, true) / 32768;
      else if (bits === 24) sum += ((dv.getInt8(p + 2) << 16) | (dv.getUint8(p + 1) << 8) | dv.getUint8(p)) / 8388608;
      else if (bits === 32) sum += dv.getInt32(p, true) / 2147483648;
      else if (bits === 8) sum += (dv.getUint8(p) - 128) / 128;
      else throw new Error(`Unsupported WAV format=${format} bits=${bits}`);
    }
    pcm[f] = sum / channels;
  }
  return { pcm, sampleRate, channels };
}

/** Decode any browser-supported audio file (WAV fast path, or MP3/OGG/FLAC/WebM via AudioContext) to 16 kHz mono PCM. */
export async function decodeAudio(input: File | Blob | ArrayBuffer): Promise<{
  pcm: Float32Array;
  durationSec: number;
  originalSampleRate: number;
}> {
  const ab = input instanceof ArrayBuffer ? input : await input.arrayBuffer();
  const bytes = new Uint8Array(ab);

  if (bytes.byteLength >= 44 && bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46) {
    const decoded = decodeWav(bytes);
    const pcm = decoded.sampleRate === STT_SAMPLE_RATE ? decoded.pcm : resamplePcm(decoded.pcm, decoded.sampleRate);
    return { pcm, durationSec: pcm.length / STT_SAMPLE_RATE, originalSampleRate: decoded.sampleRate };
  }

  if (typeof AudioContext === "undefined") {
    throw new Error("Non-WAV audio decoding requires browser AudioContext.decodeAudioData");
  }
  const ctx = new AudioContext();
  try {
    const audioBuf = await ctx.decodeAudioData(ab.slice(0));
    const channels = Array.from({ length: audioBuf.numberOfChannels }, (_, c) => audioBuf.getChannelData(c));
    const pcm = resamplePcm(downmixToMono(channels), audioBuf.sampleRate);
    return { pcm, durationSec: pcm.length / STT_SAMPLE_RATE, originalSampleRate: audioBuf.sampleRate };
  } finally {
    await ctx.close();
  }
}

// ---- iOS 17+ AudioSession Guard & Worklet Registration Cache ----

interface BrowserAudioSession {
  type: string;
}

let promotedCaptureCount = 0;
let savedAudioSessionType: string | null = null;

function getBrowserAudioSession(): BrowserAudioSession | null {
  if (typeof navigator === "undefined") return null;
  const session = (navigator as Navigator & { audioSession?: BrowserAudioSession }).audioSession;
  return session && typeof session.type === "string" ? session : null;
}

/**
 * Guard against iOS 17+ WebKit's `InvalidStateError` when `getUserMedia()` runs under an output-only
 * `navigator.audioSession.type` (`"playback"`, `"ambient"`, `"transient"`, `"transient-solo"`).
 * Never mutates `"auto"` or `"play-and-record"`.
 */
function acquireAudioSessionForCapture(): boolean {
  const session = getBrowserAudioSession();
  if (!session || session.type === "auto") return false;
  if (session.type === "play-and-record") {
    if (promotedCaptureCount > 0) {
      promotedCaptureCount++;
      return true;
    }
    return false;
  }
  const prev = session.type;
  try {
    session.type = "play-and-record";
  } catch {
    return false;
  }
  savedAudioSessionType = prev;
  promotedCaptureCount++;
  return true;
}

function releaseAudioSessionForCapture(): void {
  if (promotedCaptureCount <= 0 || --promotedCaptureCount > 0) return;
  const restore = savedAudioSessionType;
  savedAudioSessionType = null;
  const session = getBrowserAudioSession();
  if (!restore || !session || session.type !== "play-and-record") return;
  try {
    session.type = restore;
  } catch {
    // Ignore read-only audioSession
  }
}

const registeredWorkletContexts = new WeakSet<AudioContext>();
const pendingWorkletLoads = new WeakMap<AudioContext, Promise<void>>();

async function ensureWorkletModule(ctx: AudioContext): Promise<void> {
  if (registeredWorkletContexts.has(ctx)) return;
  let load = pendingWorkletLoads.get(ctx);
  if (!load) {
    load = (async () => {
      const blobUrl = URL.createObjectURL(new Blob([WORKLET_PROCESSOR_CODE], { type: "application/javascript" }));
      try {
        await ctx.audioWorklet.addModule(blobUrl);
      } catch {
        await ctx.audioWorklet.addModule(`data:text/javascript;charset=utf-8,${encodeURIComponent(WORKLET_PROCESSOR_CODE)}`);
      } finally {
        URL.revokeObjectURL(blobUrl);
      }
      registeredWorkletContexts.add(ctx);
    })().finally(() => {
      pendingWorkletLoads.delete(ctx);
    });
    pendingWorkletLoads.set(ctx, load);
  }
  await load;
}

export interface MicrophoneOptions {
  /** Reuse an existing `AudioContext` (for example, shared with `warp-tts`'s `Speaker`). */
  audioContext?: AudioContext;
  /** Capture from an existing `MediaStream` instead of calling `getUserMedia()` (tracks are never stopped on `stop()`). */
  stream?: MediaStream;
  /** Tap an existing Web Audio `AudioNode` instead of calling `getUserMedia()` (only disconnected from capture worklet). */
  source?: AudioNode;
}

export interface CaptureOptions extends MicrophoneOptions {
  /** Invoked on each captured 16 kHz mono Float32 PCM chunk (~80 ms). Optional when iterating `for await (const pcm of mic)` or `stt.stream(mic)`. */
  onChunk?: (pcm16k: Float32Array) => void;
  /** Optional RMS audio level callback (`0..1`). */
  onLevel?: (rms: number) => void;
  constraints?: MediaTrackConstraints;
}

interface ChunkSubscriber {
  queue: Float32Array[];
  notify: (() => void) | null;
  done: boolean;
}

interface ActiveCapture {
  ctx: AudioContext;
  ownsCtx: boolean;
  stream: MediaStream | null;
  ownsStream: boolean;
  source: AudioNode | null;
  ownsSource: boolean;
  node: AudioWorkletNode | null;
  silentGain: GainNode | null;
  promotedAudioSession: boolean;
  onStateChange: (() => void) | null;
  onVisibilityChange: (() => void) | null;
}

/** Browser AudioWorklet microphone input streaming 16 kHz mono Float32 PCM (supports callbacks and `AsyncIterable<Float32Array>`). */
export class Microphone implements AsyncIterable<Float32Array> {
  private readonly defaults: MicrophoneOptions;
  private readonly subscribers = new Set<ChunkSubscriber>();
  private state: ActiveCapture | null = null;
  private starting = false;
  private running = false;
  private _muted = false;

  constructor(options: MicrophoneOptions = {}) {
    this.defaults = options;
  }

  get active(): boolean {
    return this.running;
  }

  get context(): AudioContext | null {
    return this.state?.ctx ?? null;
  }

  /** Soft mute gate: when `true`, silences capture without stopping `MediaStream`, `AudioContext`, or iOS audio routing. */
  get muted(): boolean {
    return this._muted;
  }

  set muted(value: boolean) {
    this._muted = Boolean(value);
  }

  /** Toggle soft mute without tearing down `getUserMedia` or `AudioContext` (resets to `false` on `stop()`). */
  setMuted(muted: boolean): void {
    this._muted = Boolean(muted);
  }

  /** Resume a suspended or interrupted `AudioContext` (call inside a user gesture if iOS requires one). */
  async resume(): Promise<void> {
    const ctx = this.state?.ctx;
    if (ctx && ctx.state !== "running" && ctx.state !== "closed") await ctx.resume();
  }

  async start(options: CaptureOptions = {}): Promise<{ nativeSampleRate: number }> {
    if (this.running || this.starting) throw new Error("Microphone is already active");

    const externalSource = options.source ?? (options.stream ? undefined : this.defaults.source);
    const externalStream = externalSource ? undefined : (options.stream ?? this.defaults.stream);
    const externalCtx = options.audioContext ?? this.defaults.audioContext ?? (externalSource?.context as AudioContext | undefined);
    const needsMic = !externalSource && !externalStream;

    if (needsMic && (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia)) {
      throw new Error("Microphone capture requires navigator.mediaDevices.getUserMedia over HTTPS");
    }

    let AudioCtx: typeof AudioContext | undefined;
    if (!externalCtx) {
      AudioCtx = typeof AudioContext !== "undefined" ? AudioContext : (globalThis as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) throw new Error("Web Audio API (AudioContext) is not available in this browser");
    }

    this.starting = true;
    const promoted = needsMic ? acquireAudioSessionForCapture() : false;
    try {
      const ctx = externalCtx ?? new AudioCtx!();
      const s: ActiveCapture = {
        ctx,
        ownsCtx: !externalCtx,
        stream: externalStream ?? null,
        ownsStream: false,
        source: null,
        ownsSource: false,
        node: null,
        silentGain: null,
        promotedAudioSession: promoted,
        onStateChange: null,
        onVisibilityChange: null,
      };
      this.state = s;
      if (ctx.state !== "running" && ctx.state !== "closed") void ctx.resume().catch(() => {});

      if (needsMic) {
        s.stream = await navigator.mediaDevices.getUserMedia({
          audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: false, ...options.constraints },
          video: false,
        });
        s.ownsStream = true;
      }

      if (ctx.state === "suspended") await ctx.resume();
      if (!ctx.audioWorklet) throw new Error("AudioWorklet is unavailable (requires a secure HTTPS context)");
      await ensureWorkletModule(ctx);

      const source = externalSource ?? ctx.createMediaStreamSource(s.stream!);
      const node = new AudioWorkletNode(ctx, WORKLET_PROCESSOR_NAME);
      node.port.onmessage = (e: MessageEvent<{ type?: string; pcm?: Float32Array }>) => {
        if (!this.running || this._muted || e.data?.type !== "chunk" || !e.data.pcm) return;
        const pcm = e.data.pcm;
        if (options.onLevel) options.onLevel(computeRms(pcm));
        options.onChunk?.(pcm);
        for (const sub of this.subscribers) {
          sub.queue.push(pcm);
          const notify = sub.notify;
          sub.notify = null;
          notify?.();
        }
      };

      const silentGain = ctx.createGain();
      silentGain.gain.value = 0;
      s.node = node;
      s.silentGain = silentGain;
      source.connect(node);
      s.source = source;
      s.ownsSource = !externalSource;
      node.connect(silentGain);
      silentGain.connect(ctx.destination);

      if (typeof ctx.addEventListener === "function") {
        s.onStateChange = () => {
          if (this.running && this.state === s && ctx.state === "suspended") void ctx.resume().catch(() => {});
        };
        ctx.addEventListener("statechange", s.onStateChange);
      }
      if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
        s.onVisibilityChange = () => {
          if (this.running && this.state === s && document.visibilityState === "visible" && ctx.state !== "running" && ctx.state !== "closed") {
            void ctx.resume().catch(() => {});
          }
        };
        document.addEventListener("visibilitychange", s.onVisibilityChange);
      }

      this.running = true;
      this.starting = false;
      return { nativeSampleRate: ctx.sampleRate };
    } catch (err) {
      if (!this.state && promoted) releaseAudioSessionForCapture();
      await this.teardown();
      throw err;
    }
  }

  /** Async-iterate captured 16 kHz mono PCM chunks until `stop()` (pipes directly into `stt.stream(mic)`). */
  async *[Symbol.asyncIterator](): AsyncGenerator<Float32Array, void, void> {
    if (!this.running && !this.starting) return;
    const sub: ChunkSubscriber = { queue: [], notify: null, done: false };
    this.subscribers.add(sub);
    try {
      for (;;) {
        while (sub.queue.length > 0) yield sub.queue.shift()!;
        if (sub.done || (!this.running && !this.starting)) return;
        await new Promise<void>((r) => {
          sub.notify = r;
        });
      }
    } finally {
      this.subscribers.delete(sub);
    }
  }

  async stop(): Promise<void> {
    if (!this.running) return;
    this._muted = false;
    await this.teardown();
  }

  async dispose(): Promise<void> {
    await this.stop();
  }

  private async teardown(): Promise<void> {
    this.running = false;
    this.starting = false;
    for (const sub of this.subscribers) {
      sub.done = true;
      const notify = sub.notify;
      sub.notify = null;
      notify?.();
    }
    this.subscribers.clear();

    const s = this.state;
    this.state = null;
    if (!s) return;

    const safe = (fn: () => void) => {
      try {
        fn();
      } catch {
        // ignore teardown errors
      }
    };
    if (s.onStateChange && typeof s.ctx.removeEventListener === "function") safe(() => s.ctx.removeEventListener("statechange", s.onStateChange!));
    if (s.onVisibilityChange && typeof document !== "undefined" && typeof document.removeEventListener === "function") {
      safe(() => document.removeEventListener("visibilitychange", s.onVisibilityChange!));
    }
    if (s.node) {
      safe(() => {
        s.node!.port.onmessage = null;
        s.node!.port.postMessage({ type: "stop" });
      });
    }
    if (s.source) safe(() => (s.ownsSource ? s.source!.disconnect() : s.node && s.source!.disconnect(s.node)));
    safe(() => s.node?.disconnect());
    safe(() => s.silentGain?.disconnect());

    if (s.stream && s.ownsStream) s.stream.getTracks().forEach((t) => t.stop());
    if (s.ownsCtx && s.ctx.state !== "closed") await s.ctx.close().catch(() => {});
    if (s.promotedAudioSession) releaseAudioSessionForCapture();
  }
}

export interface RecordedAudio {
  pcm: Float32Array;
  sampleRate: typeof STT_SAMPLE_RATE;
  durationSec: number;
  toWavBlob(): Blob;
}

/** Whole-clip microphone recorder producing 16 kHz mono Float32 PCM (for Batch mode). */
export class Recorder {
  private readonly mic: Microphone;
  private chunks: Float32Array[] = [];
  private totalSamples = 0;

  constructor(options: MicrophoneOptions = {}) {
    this.mic = new Microphone(options);
  }

  get active(): boolean {
    return this.mic.active;
  }

  get context(): AudioContext | null {
    return this.mic.context;
  }

  get durationSec(): number {
    return this.totalSamples / STT_SAMPLE_RATE;
  }

  async start(
    options: { onLevel?: (rms: number) => void; onProgress?: (durationSec: number) => void; constraints?: MediaTrackConstraints } = {},
  ): Promise<void> {
    this.chunks = [];
    this.totalSamples = 0;
    await this.mic.start({
      constraints: options.constraints,
      onLevel: options.onLevel,
      onChunk: (pcm16k) => {
        this.chunks.push(pcm16k);
        this.totalSamples += pcm16k.length;
        options.onProgress?.(this.totalSamples / STT_SAMPLE_RATE);
      },
    });
  }

  async stop(): Promise<RecordedAudio> {
    await this.mic.stop();
    const pcm = new Float32Array(this.totalSamples);
    for (let i = 0, off = 0; i < this.chunks.length; off += this.chunks[i++].length) pcm.set(this.chunks[i], off);
    this.chunks = [];
    return {
      pcm,
      sampleRate: STT_SAMPLE_RATE,
      durationSec: pcm.length / STT_SAMPLE_RATE,
      toWavBlob: () => new Blob([encodeWav(pcm) as unknown as BlobPart], { type: "audio/wav" }),
    };
  }

  async dispose(): Promise<void> {
    await this.mic.dispose();
    this.chunks = [];
    this.totalSamples = 0;
  }
}
