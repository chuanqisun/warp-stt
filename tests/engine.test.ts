import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { decodeWav } from '../src/audio-utils.js';
import { detectCapabilities } from '../src/capabilities.js';
import { WhistleEngine } from '../src/engine.js';
import { loadManifest, wordEdits } from '../bench/metrics.mjs';

const ROOT = resolve(import.meta.dirname, '..');
const mtWasm = new Uint8Array(readFileSync(resolve(ROOT, 'dist-wasm/whistle_mt.wasm')));
const stWasm = new Uint8Array(readFileSync(resolve(ROOT, 'dist-wasm/whistle_st.wasm')));
const cactBytes = new Uint8Array(readFileSync(resolve(ROOT, 'baseline/whistle.cact')));
const clips = loadManifest(ROOT) as Array<{ id: string; split: string; text: string; dur: number; pcm: Float32Array }>;

describe('WhistleEngine (pure-WABT Relaxed-SIMD whole-audio ASR)', () => {
  let mtEngine: WhistleEngine;
  let stEngine: WhistleEngine;

  beforeAll(async () => {
    mtEngine = new WhistleEngine(mtWasm, cactBytes, { threads: 4 });
    await mtEngine.startWorkers();
    stEngine = new WhistleEngine(stWasm, cactBytes, { threads: 1 });
  });

  afterAll(async () => {
    await mtEngine.dispose();
    await stEngine.dispose();
  });

  it('detects runtime SIMD, Relaxed SIMD, and SharedArrayBuffer capabilities', () => {
    const caps = detectCapabilities();
    expect(caps.simd).toBe(true);
    expect(caps.relaxedSimd).toBe(true);
    expect(caps.sharedArrayBuffer).toBe(true);
    expect(caps.recommendedThreads).toBeGreaterThanOrEqual(2);
  });

  it('matches exact transcript between 4T MT WASM and 1T ST fallback WASM', () => {
    const clip = clips[0];
    const rMt = mtEngine.transcribe(clip.pcm, { mode: 'hybrid' });
    const rSt = stEngine.transcribe(clip.pcm, { mode: 'hybrid' });

    expect(rMt.text).toBe(rSt.text);
    expect(wordEdits(clip.text, rMt.text).edits).toBe(0);
    expect(rMt.realtimeFactor).toBeGreaterThan(20);
    expect(rSt.realtimeFactor).toBeGreaterThan(10);
  });

  it('supports all 4 decode modes (hybrid, beam, speculative, greedy) and onToken callbacks', () => {
    const clip = clips[0];
    const tokens: string[] = [];
    const rHyb = mtEngine.transcribe(clip.pcm, {
      mode: 'hybrid',
      onToken: (ev) => tokens.push(ev.piece),
    });
    const rBeam = mtEngine.transcribe(clip.pcm, { mode: 'beam' });
    const rSpec = mtEngine.transcribe(clip.pcm, { mode: 'speculative' });
    const rGreedy = mtEngine.transcribe(clip.pcm, { mode: 'greedy' });

    expect(tokens.length).toBeGreaterThan(5);
    expect(wordEdits(clip.text, rHyb.text).edits).toBe(0);
    expect(wordEdits(clip.text, rBeam.text).edits).toBe(0);
    expect(wordEdits(clip.text, rSpec.text).edits).toBeLessThanOrEqual(1);
    expect(rGreedy.text).toBe(rSpec.text); // 2L->8L speculative is exact lossless greedy!
  });

  it('extracts monotonic word timestamps from Layer-4 Head-4 cross-attention', () => {
    const clip = clips[0];
    const res = mtEngine.transcribe(clip.pcm, { mode: 'hybrid', timestamps: true });
    expect(res.words).toBeDefined();
    expect(res.words!.length).toBeGreaterThanOrEqual(7);
    for (let i = 0; i < res.words!.length; i++) {
      const w = res.words![i];
      expect(w.startSec).toBeGreaterThanOrEqual(0);
      expect(w.endSec).toBeGreaterThan(w.startSec);
      expect(w.endSec).toBeLessThanOrEqual(clip.dur + 0.25);
      if (i > 0) {
        expect(w.endSec).toBeGreaterThanOrEqual(res.words![i - 1].startSec);
      }
    }
  });

  it('matches <= 4.21% WER across all 24 LibriSpeech utterances (158.1s, 475 words) in hybrid 4T mode', () => {
    let totalEdits = 0;
    let totalWords = 0;
    let totalMs = 0;
    let totalAudioSec = 0;

    for (const c of clips) {
      const r = mtEngine.transcribe(c.pcm, { mode: 'hybrid' });
      const m = wordEdits(c.text, r.text);
      totalEdits += m.edits;
      totalWords += m.words;
      totalMs += r.totalMs;
      totalAudioSec += c.dur;
    }

    const wer = (totalEdits / totalWords) * 100;
    const rtf = (totalAudioSec * 1000) / totalMs;
    expect(wer).toBeLessThanOrEqual(4.25); // 20/475 = 4.21% exact parity with cactus.wasm!
    expect(rtf).toBeGreaterThan(100);      // >100x real-time on 4T!
  });

  it('decodes raw WAV files from disk and transcribes with conservative English vocab filter', async () => {
    const wavPath = resolve(ROOT, 'data/librispeech/clean_00.wav');
    const decoded = decodeWav(new Uint8Array(readFileSync(wavPath)));
    const enEngine = new WhistleEngine(stWasm, cactBytes, { threads: 1, englishVocabFilter: 'conservative' });
    try {
      const r = enEngine.transcribe(decoded.pcm, { mode: 'hybrid' });
      expect(r.text.length).toBeGreaterThan(10);
      expect(wordEdits(clips[0].text, r.text).edits).toBe(0);
    } finally {
      await enEngine.dispose();
    }
  });
});
