import { describe, expect, it } from "vitest";
import { computeRms, decodeWav, downmixToMono, encodeWav, resampleTo16k, SAMPLE_RATE } from "../src/audio.js";
import { computeWhistleGain } from "../src/engine.js";

describe("warp-stt/audio", () => {
  it("roundtrips 16-bit PCM WAV accurately", () => {
    const n = 1600;
    const pcm = new Float32Array(n);
    for (let i = 0; i < n; i++) pcm[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / SAMPLE_RATE);

    const wav = encodeWav(pcm, SAMPLE_RATE);
    expect(wav.byteLength).toBe(44 + n * 2);

    const decoded = decodeWav(wav);
    expect(decoded.sampleRate).toBe(SAMPLE_RATE);
    expect(decoded.channels).toBe(1);
    expect(decoded.pcm.length).toBe(n);

    let maxErr = 0;
    for (let i = 0; i < n; i++) maxErr = Math.max(maxErr, Math.abs(decoded.pcm[i] - pcm[i]));
    expect(maxErr).toBeLessThan(1e-4);
  });

  it("resamples 48 kHz sine wave to 16 kHz preserving frequency and amplitude", () => {
    const srcRate = 48_000;
    const dur = 0.2;
    const src = new Float32Array(Math.round(srcRate * dur));
    for (let i = 0; i < src.length; i++) src[i] = 0.8 * Math.sin((2 * Math.PI * 500 * i) / srcRate);

    const dst = resampleTo16k(src, srcRate, SAMPLE_RATE);
    expect(dst.length).toBe(Math.round(SAMPLE_RATE * dur));

    let maxErr = 0;
    for (let i = 100; i < dst.length - 100; i++) {
      maxErr = Math.max(maxErr, Math.abs(dst[i] - 0.8 * Math.sin((2 * Math.PI * 500 * i) / SAMPLE_RATE)));
    }
    expect(maxErr).toBeLessThan(0.02);
  });

  it("downmixes stereo channels to mono and computes RMS & Whistle p99 gain", () => {
    const mono = downmixToMono([new Float32Array(1600).fill(0.4), new Float32Array(1600).fill(0.0)]);
    expect(computeRms(mono)).toBeCloseTo(0.2, 4);
    expect(computeWhistleGain(mono)).toBeCloseTo(0.5, 4);
  });
});
