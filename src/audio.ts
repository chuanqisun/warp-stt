// SPDX-License-Identifier: Apache-2.0
// Subpath entry `warp-stt/audio`: Decoupled PCM/WAV utilities & browser microphone capture.
// Completely independent of `warp-stt/engine` — bring your own audio pipeline whenever preferred.

import { SAMPLE_RATE } from "./types.js";
import { WORKLET_PROCESSOR_CODE, WORKLET_PROCESSOR_NAME } from "./worklet-processor.js";

export { SAMPLE_RATE };

export function computeRms(pcm: Float32Array): number {
  if (pcm.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < pcm.length; i++) sum += pcm[i] * pcm[i];
  return Math.sqrt(sum / pcm.length);
}

/** Hann-windowed sinc anti-aliased resampler from `srcRate` to `dstRate` (default `16000` Hz). */
export function resampleTo16k(input: Float32Array, srcRate: number, dstRate: number = SAMPLE_RATE): Float32Array {
  if (input.length === 0 || srcRate === dstRate) {
    return srcRate === dstRate ? input : new Float32Array(0);
  }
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
      const win = 0.5 * (1 + Math.cos((Math.PI * x) / (halfTaps + 1)));
      const w = sinc * win;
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
export function encodeWav(pcm: Float32Array, sampleRate: number = SAMPLE_RATE): Uint8Array {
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
  let sampleRate: number = SAMPLE_RATE;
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
export async function decodeAudioFile(input: File | Blob | ArrayBuffer): Promise<{
  pcm: Float32Array;
  durationSec: number;
  originalSampleRate: number;
}> {
  const ab = input instanceof ArrayBuffer ? input : await input.arrayBuffer();
  const bytes = new Uint8Array(ab);

  if (bytes.byteLength >= 44 && bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46) {
    const decoded = decodeWav(bytes);
    const pcm = decoded.sampleRate === SAMPLE_RATE ? decoded.pcm : resampleTo16k(decoded.pcm, decoded.sampleRate);
    return { pcm, durationSec: pcm.length / SAMPLE_RATE, originalSampleRate: decoded.sampleRate };
  }

  if (typeof AudioContext === "undefined") {
    throw new Error("Non-WAV audio decoding requires browser AudioContext.decodeAudioData");
  }
  const ctx = new AudioContext();
  try {
    const audioBuf = await ctx.decodeAudioData(ab.slice(0));
    const channels: Float32Array[] = [];
    for (let c = 0; c < audioBuf.numberOfChannels; c++) channels.push(audioBuf.getChannelData(c));
    const mono = downmixToMono(channels);
    const pcm = audioBuf.sampleRate === SAMPLE_RATE ? mono : resampleTo16k(mono, audioBuf.sampleRate);
    return { pcm, durationSec: pcm.length / SAMPLE_RATE, originalSampleRate: audioBuf.sampleRate };
  } finally {
    await ctx.close();
  }
}

export interface MicrophoneCaptureOptions {
  /** Invoked on each captured 16 kHz mono Float32 PCM chunk (~80 ms). */
  onChunk: (pcm16k: Float32Array) => void;
  /** Optional RMS audio level callback (`0..1`). */
  onLevel?: (rms: number) => void;
  constraints?: MediaTrackConstraints;
}

/** Browser AudioWorklet microphone capture streaming 16 kHz mono Float32 PCM chunks. */
export class MicrophoneCapture {
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private node: AudioWorkletNode | null = null;
  private running = false;

  get isRunning(): boolean {
    return this.running;
  }

  async start(options: MicrophoneCaptureOptions): Promise<{ nativeSampleRate: number }> {
    if (this.running) throw new Error("MicrophoneCapture is already running");
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      throw new Error("Microphone capture requires navigator.mediaDevices.getUserMedia over HTTPS");
    }

    const AudioCtx = typeof AudioContext !== "undefined" ? AudioContext : (globalThis as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) {
      throw new Error("Web Audio API (AudioContext) is not available in this browser");
    }

    // Create and prime AudioContext synchronously inside the user-gesture turn (required on iOS Safari).
    const ctx = new AudioCtx();
    this.ctx = ctx;
    if (ctx.state === "suspended") void ctx.resume().catch(() => {});

    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: false, ...options.constraints },
        video: false,
      });
      if (ctx.state === "suspended") await ctx.resume();

      if (!ctx.audioWorklet) {
        throw new Error("AudioWorklet is unavailable (requires a secure HTTPS context)");
      }

      const blobUrl = URL.createObjectURL(new Blob([WORKLET_PROCESSOR_CODE], { type: "application/javascript" }));
      try {
        await ctx.audioWorklet.addModule(blobUrl);
      } catch {
        // Fallback for iOS Safari / WebKit contexts where Blob URLs fail in AudioWorklet.addModule
        const dataUrl = `data:text/javascript;charset=utf-8,${encodeURIComponent(WORKLET_PROCESSOR_CODE)}`;
        await ctx.audioWorklet.addModule(dataUrl);
      } finally {
        URL.revokeObjectURL(blobUrl);
      }

      this.source = ctx.createMediaStreamSource(this.stream);
      this.node = new AudioWorkletNode(ctx, WORKLET_PROCESSOR_NAME);
      this.node.port.onmessage = (e: MessageEvent<{ type?: string; pcm?: Float32Array }>) => {
        if (!this.running || e.data?.type !== "chunk" || !e.data.pcm) return;
        if (options.onLevel) options.onLevel(computeRms(e.data.pcm));
        options.onChunk(e.data.pcm);
      };

      const silentGain = ctx.createGain();
      silentGain.gain.value = 0;
      this.source.connect(this.node);
      this.node.connect(silentGain);
      silentGain.connect(ctx.destination);

      this.running = true;
      return { nativeSampleRate: ctx.sampleRate };
    } catch (err) {
      this.stream?.getTracks().forEach((t) => t.stop());
      if (ctx.state !== "closed") await ctx.close().catch(() => {});
      this.node = null;
      this.source = null;
      this.stream = null;
      this.ctx = null;
      throw err;
    }
  }

  async stop(): Promise<void> {
    if (!this.running) return;
    this.running = false;
    try {
      this.node?.port.postMessage({ type: "stop" });
      this.node?.disconnect();
      this.source?.disconnect();
    } catch {
      // ignore teardown errors
    }
    this.stream?.getTracks().forEach((t) => t.stop());
    if (this.ctx && this.ctx.state !== "closed") await this.ctx.close();
    this.node = null;
    this.source = null;
    this.stream = null;
    this.ctx = null;
  }
}

export interface RecordedAudio {
  pcm: Float32Array;
  sampleRate: typeof SAMPLE_RATE;
  durationSec: number;
  toWavBlob(): Blob;
}

/** Whole-clip microphone recorder producing 16 kHz mono Float32 PCM (for Batch mode). */
export class AudioRecorder {
  private capture = new MicrophoneCapture();
  private chunks: Float32Array[] = [];
  private totalSamples = 0;

  get isRecording(): boolean {
    return this.capture.isRunning;
  }

  get durationSec(): number {
    return this.totalSamples / SAMPLE_RATE;
  }

  async start(options: { onLevel?: (rms: number) => void; onProgress?: (durationSec: number) => void } = {}): Promise<void> {
    this.chunks = [];
    this.totalSamples = 0;
    await this.capture.start({
      onLevel: options.onLevel,
      onChunk: (pcm16k) => {
        this.chunks.push(pcm16k);
        this.totalSamples += pcm16k.length;
        options.onProgress?.(this.totalSamples / SAMPLE_RATE);
      },
    });
  }

  async stop(): Promise<RecordedAudio> {
    await this.capture.stop();
    const pcm = new Float32Array(this.totalSamples);
    for (let i = 0, off = 0; i < this.chunks.length; i++) {
      pcm.set(this.chunks[i], off);
      off += this.chunks[i].length;
    }
    this.chunks = [];
    return {
      pcm,
      sampleRate: SAMPLE_RATE,
      durationSec: pcm.length / SAMPLE_RATE,
      toWavBlob: () => new Blob([encodeWav(pcm) as unknown as BlobPart], { type: "audio/wav" }),
    };
  }
}
