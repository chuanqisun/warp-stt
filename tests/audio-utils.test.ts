import { describe, expect, it } from 'vitest';
import {
  computeRms,
  computeWhistleGain,
  decodeWav,
  downmixToMono,
  encodeWav,
  resampleTo16k,
  WHISTLE_SAMPLE_RATE,
} from '../src/audio-utils.js';

describe('audio-utils', () => {
  it('roundtrips 16-bit PCM WAV accurately', () => {
    const n = 1600;
    const pcm = new Float32Array(n);
    for (let i = 0; i < n; i++) pcm[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / WHISTLE_SAMPLE_RATE);

    const wav = encodeWav(pcm, WHISTLE_SAMPLE_RATE);
    expect(wav.byteLength).toBe(44 + n * 2);

    const decoded = decodeWav(wav);
    expect(decoded.sampleRate).toBe(WHISTLE_SAMPLE_RATE);
    expect(decoded.channels).toBe(1);
    expect(decoded.pcm.length).toBe(n);

    let maxErr = 0;
    for (let i = 0; i < n; i++) maxErr = Math.max(maxErr, Math.abs(decoded.pcm[i] - pcm[i]));
    expect(maxErr).toBeLessThan(1e-4);
  });

  it('resamples 48 kHz sine wave to 16 kHz preserving frequency and amplitude', () => {
    const srcRate = 48_000;
    const dur = 0.2;
    const n = Math.round(srcRate * dur);
    const freq = 500;
    const src = new Float32Array(n);
    for (let i = 0; i < n; i++) src[i] = 0.8 * Math.sin((2 * Math.PI * freq * i) / srcRate);

    const dst = resampleTo16k(src, srcRate, WHISTLE_SAMPLE_RATE);
    expect(dst.length).toBe(Math.round(WHISTLE_SAMPLE_RATE * dur));

    // Check interior region (avoid filter edge transients) matches exact 500 Hz sine at 16 kHz
    let maxErr = 0;
    for (let i = 100; i < dst.length - 100; i++) {
      const expected = 0.8 * Math.sin((2 * Math.PI * freq * i) / WHISTLE_SAMPLE_RATE);
      maxErr = Math.max(maxErr, Math.abs(dst[i] - expected));
    }
    expect(maxErr).toBeLessThan(0.02);
  });

  it('downmixes stereo channels to mono and computes RMS & Whistle p99 gain', () => {
    const l = new Float32Array(1600).fill(0.4);
    const r = new Float32Array(1600).fill(0.0);
    const mono = downmixToMono([l, r]);
    expect(computeRms(mono)).toBeCloseTo(0.2, 4);
    expect(computeWhistleGain(mono)).toBeCloseTo(0.5, 4);
  });
});
