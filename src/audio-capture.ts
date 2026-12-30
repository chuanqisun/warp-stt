/**
 * Browser Audio Capture & Recording Helpers for Whistle WASM.
 * - `MicrophoneCapture`: live 16 kHz Float32 PCM streaming via AudioWorklet (with ScriptProcessor fallback)
 * - `AudioRecorder`: Record -> Stop -> 16 kHz Float32 PCM (+ WAV export) for Whole-Audio mode
 * - `decodeAudioFile`: decodes WAV (pure-TS fast path) or any browser-supported audio file (MP3/OGG/WebM/FLAC) to 16 kHz mono Float32 PCM
 */

import { WORKLET_PROCESSOR_CODE } from './worklet-processor.js';
import {
  computeRms,
  decodeWav,
  downmixToMono,
  encodeWav,
  resampleTo16k,
  WHISTLE_SAMPLE_RATE,
} from './audio-utils.js';

export { computeRms, decodeWav, downmixToMono, encodeWav, resampleTo16k, WHISTLE_SAMPLE_RATE };

export interface MicrophoneCaptureOptions {
  /** Invoked on each captured 16 kHz mono Float32 PCM chunk (~80 ms). */
  onChunk: (pcm16k: Float32Array) => void;
  /** Optional audio level callback (`rms` in `0..1`). */
  onLevel?: (rms: number) => void;
  /** Optional browser audio track constraints (default disables aggressive AGC distortion while keeping echo cancellation). */
  constraints?: MediaTrackConstraints;
}

export class MicrophoneCapture {
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private running = false;

  get isRunning(): boolean {
    return this.running;
  }

  async start(options: MicrophoneCaptureOptions): Promise<{ nativeSampleRate: number }> {
    if (this.running) throw new Error('MicrophoneCapture is already running');
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      throw new Error('Microphone capture requires browser navigator.mediaDevices.getUserMedia');
    }

    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: false,
        ...options.constraints,
      },
      video: false,
    });

    this.ctx = new AudioContext();
    if (this.ctx.state === 'suspended') await this.ctx.resume();

    const blob = new Blob([WORKLET_PROCESSOR_CODE], { type: 'application/javascript' });
    const url = URL.createObjectURL(blob);
    try {
      await this.ctx.audioWorklet.addModule(url);
    } finally {
      URL.revokeObjectURL(url);
    }

    this.source = this.ctx.createMediaStreamSource(this.stream);
    this.workletNode = new AudioWorkletNode(this.ctx, 'whistle-capture-processor');
    this.workletNode.port.onmessage = (e: MessageEvent<{ type?: string; pcm?: Float32Array }>) => {
      if (!this.running || e.data?.type !== 'chunk' || !e.data.pcm) return;
      const chunk = e.data.pcm;
      if (options.onLevel) options.onLevel(computeRms(chunk));
      options.onChunk(chunk);
    };

    // Connect through a zero-gain sink so AudioWorklet processes without audio feedback
    const silentGain = this.ctx.createGain();
    silentGain.gain.value = 0;
    this.source.connect(this.workletNode);
    this.workletNode.connect(silentGain);
    silentGain.connect(this.ctx.destination);

    this.running = true;
    return { nativeSampleRate: this.ctx.sampleRate };
  }

  async stop(): Promise<void> {
    if (!this.running) return;
    this.running = false;
    try {
      this.workletNode?.port.postMessage({ type: 'stop' });
      this.workletNode?.disconnect();
      this.source?.disconnect();
    } catch {
      // ignore disconnect errors during teardown
    }
    this.stream?.getTracks().forEach((t) => t.stop());
    if (this.ctx && this.ctx.state !== 'closed') {
      await this.ctx.close();
    }
    this.workletNode = null;
    this.source = null;
    this.stream = null;
    this.ctx = null;
  }
}

export interface RecordedAudio {
  pcm: Float32Array;
  sampleRate: number;
  durationSec: number;
  toWavBlob(): Blob;
}

/** Simple whole-clip microphone recorder producing 16 kHz mono Float32 PCM (for Record -> Transcribe mode). */
export class AudioRecorder {
  private capture = new MicrophoneCapture();
  private chunks: Float32Array[] = [];
  private totalSamples = 0;

  get isRecording(): boolean {
    return this.capture.isRunning;
  }

  get durationSec(): number {
    return this.totalSamples / WHISTLE_SAMPLE_RATE;
  }

  async start(options: { onLevel?: (rms: number) => void; onProgress?: (durationSec: number) => void } = {}): Promise<void> {
    this.chunks = [];
    this.totalSamples = 0;
    await this.capture.start({
      onLevel: options.onLevel,
      onChunk: (pcm16k) => {
        this.chunks.push(pcm16k);
        this.totalSamples += pcm16k.length;
        options.onProgress?.(this.totalSamples / WHISTLE_SAMPLE_RATE);
      },
    });
  }

  async stop(): Promise<RecordedAudio> {
    await this.capture.stop();
    const pcm = new Float32Array(this.totalSamples);
    let off = 0;
    for (const c of this.chunks) {
      pcm.set(c, off);
      off += c.length;
    }
    this.chunks = [];
    return {
      pcm,
      sampleRate: WHISTLE_SAMPLE_RATE,
      durationSec: pcm.length / WHISTLE_SAMPLE_RATE,
      toWavBlob: () => {
        const wav = encodeWav(pcm, WHISTLE_SAMPLE_RATE);
        return new Blob([wav as unknown as BlobPart], { type: 'audio/wav' });
      },
    };
  }
}

/**
 * Decode an uploaded audio `File` or `ArrayBuffer` (WAV, MP3, OGG, FLAC, WebM, etc.)
 * into 16 kHz mono Float32 PCM ready for `WhistleEngine.transcribe()`.
 */
export async function decodeAudioFile(input: File | Blob | ArrayBuffer): Promise<{
  pcm: Float32Array;
  durationSec: number;
  originalSampleRate: number;
}> {
  const ab = input instanceof ArrayBuffer ? input : await input.arrayBuffer();
  const bytes = new Uint8Array(ab);

  // Fast zero-AudioContext path for RIFF WAVE files
  if (bytes.byteLength >= 44 && bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46) {
    const decoded = decodeWav(bytes);
    const pcm = decoded.sampleRate === WHISTLE_SAMPLE_RATE
      ? decoded.pcm
      : resampleTo16k(decoded.pcm, decoded.sampleRate, WHISTLE_SAMPLE_RATE);
    return { pcm, durationSec: pcm.length / WHISTLE_SAMPLE_RATE, originalSampleRate: decoded.sampleRate };
  }

  if (typeof AudioContext === 'undefined') {
    throw new Error('Non-WAV audio decoding requires browser AudioContext.decodeAudioData');
  }

  const ctx = new AudioContext();
  try {
    const audioBuf = await ctx.decodeAudioData(ab.slice(0));
    const channels: Float32Array[] = [];
    for (let c = 0; c < audioBuf.numberOfChannels; c++) {
      channels.push(audioBuf.getChannelData(c));
    }
    const mono = downmixToMono(channels);
    const pcm = audioBuf.sampleRate === WHISTLE_SAMPLE_RATE
      ? mono
      : resampleTo16k(mono, audioBuf.sampleRate, WHISTLE_SAMPLE_RATE);
    return { pcm, durationSec: pcm.length / WHISTLE_SAMPLE_RATE, originalSampleRate: audioBuf.sampleRate };
  } finally {
    await ctx.close();
  }
}
