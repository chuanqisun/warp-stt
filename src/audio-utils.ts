/**
 * Pure-TypeScript Audio Utilities (zero DOM dependencies — works in Node, Workers, and Browsers).
 * - Resample arbitrary sample rate (e.g. 48 kHz / 44.1 kHz) -> 16 kHz mono Float32 PCM with anti-aliasing
 * - Encode / decode 16-bit PCM WAV buffers
 * - Compute Whistle p99 RMS gain & chunk RMS energy
 */

export const WHISTLE_SAMPLE_RATE = 16_000;

/** Compute root-mean-square amplitude of a Float32 PCM buffer. */
export function computeRms(pcm: Float32Array): number {
  if (pcm.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i];
    sum += v * v;
  }
  return Math.sqrt(sum / pcm.length);
}

/** Compute Whistle's p99 20ms-chunk RMS normalization gain (`target = 0.1 / p99`). */
export function computeWhistleGain(pcm: Float32Array): number {
  const nch = Math.floor(pcm.length / 320);
  if (nch <= 0) return 1.0;
  const r = new Float32Array(nch);
  for (let c = 0; c < nch; c++) {
    let s = 0;
    const base = c * 320;
    for (let i = 0; i < 320; i++) {
      const v = pcm[base + i];
      s += v * v;
    }
    r[c] = Math.sqrt(s / 320);
  }
  r.sort();
  const p99 = r[Math.floor((nch - 1) * 0.99)];
  return p99 > 1e-6 ? 0.1 / p99 : 1.0;
}

/**
 * High-quality windowed-sinc low-pass resampler from `srcRate` to `dstRate` (default `16000` Hz).
 * Fast-paths exact 16 kHz input and integer decimation factors (e.g. 48 kHz -> 16 kHz = 3:1).
 */
export function resampleTo16k(
  input: Float32Array,
  srcRate: number,
  dstRate: number = WHISTLE_SAMPLE_RATE,
): Float32Array {
  if (input.length === 0 || srcRate === dstRate) {
    return srcRate === dstRate ? input : new Float32Array(0);
  }
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(outLen);

  // Windowed-sinc FIR filter with cutoff matched to Nyquist of lower rate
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
      // Hann-windowed sinc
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

/** Downmix multi-channel planar Float32 arrays to mono Float32Array. */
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

/** Encode mono Float32 PCM (`[-1, 1]`) as a standard 16-bit PCM RIFF WAVE file. */
export function encodeWav(pcm: Float32Array, sampleRate: number = WHISTLE_SAMPLE_RATE): Uint8Array {
  const numSamples = pcm.length;
  const dataBytes = numSamples * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const dv = new DataView(buf);
  const writeStr = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  dv.setUint32(4, 36 + dataBytes, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  dv.setUint32(16, 16, true); // PCM chunk size
  dv.setUint16(20, 1, true);  // PCM format
  dv.setUint16(22, 1, true);  // mono
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  writeStr(36, 'data');
  dv.setUint32(40, dataBytes, true);

  let off = 44;
  for (let i = 0; i < numSamples; i++) {
    const clamped = Math.max(-1, Math.min(1, pcm[i]));
    dv.setInt16(off, clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767), true);
    off += 2;
  }
  return new Uint8Array(buf);
}

/** Decode a RIFF WAVE buffer (8/16/24/32-bit PCM or 32-bit IEEE float, mono or stereo) into mono Float32 PCM + sampleRate. */
export function decodeWav(wavBytes: Uint8Array): { pcm: Float32Array; sampleRate: number; channels: number } {
  const dv = new DataView(wavBytes.buffer, wavBytes.byteOffset, wavBytes.byteLength);
  if (wavBytes.byteLength < 44) throw new Error('WAV buffer too short');
  const riff = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  const wave = String.fromCharCode(dv.getUint8(8), dv.getUint8(9), dv.getUint8(10), dv.getUint8(11));
  if (riff !== 'RIFF' || wave !== 'WAVE') throw new Error('Invalid RIFF/WAVE header');

  let format = 1;
  let channels = 1;
  let sampleRate = WHISTLE_SAMPLE_RATE;
  let bitsPerSample = 16;
  let dataOff = -1;
  let dataSize = 0;

  let off = 12;
  while (off + 8 <= wavBytes.byteLength) {
    const id = String.fromCharCode(dv.getUint8(off), dv.getUint8(off + 1), dv.getUint8(off + 2), dv.getUint8(off + 3));
    const size = dv.getUint32(off + 4, true);
    const body = off + 8;
    if (id === 'fmt ') {
      format = dv.getUint16(body, true);
      channels = dv.getUint16(body + 2, true);
      sampleRate = dv.getUint32(body + 4, true);
      bitsPerSample = dv.getUint16(body + 14, true);
    } else if (id === 'data') {
      dataOff = body;
      dataSize = Math.min(size, wavBytes.byteLength - body);
      break;
    }
    off = body + size + (size & 1);
  }
  if (dataOff < 0) throw new Error('WAV file missing data chunk');

  const bytesPerSample = bitsPerSample >> 3;
  const frameBytes = bytesPerSample * channels;
  const numFrames = Math.floor(dataSize / frameBytes);
  const pcm = new Float32Array(numFrames);

  for (let f = 0; f < numFrames; f++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) {
      const p = dataOff + f * frameBytes + c * bytesPerSample;
      if (format === 3 && bitsPerSample === 32) {
        sum += dv.getFloat32(p, true);
      } else if (bitsPerSample === 16) {
        sum += dv.getInt16(p, true) / 32768;
      } else if (bitsPerSample === 24) {
        const b0 = dv.getUint8(p);
        const b1 = dv.getUint8(p + 1);
        const b2 = dv.getInt8(p + 2);
        sum += ((b2 << 16) | (b1 << 8) | b0) / 8388608;
      } else if (bitsPerSample === 32) {
        sum += dv.getInt32(p, true) / 2147483648;
      } else if (bitsPerSample === 8) {
        sum += (dv.getUint8(p) - 128) / 128;
      } else {
        throw new Error(`Unsupported WAV format=${format} bits=${bitsPerSample}`);
      }
    }
    pcm[f] = sum / channels;
  }
  return { pcm, sampleRate, channels };
}
