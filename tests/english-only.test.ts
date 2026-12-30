import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { WHISTLE_SAMPLE_RATE } from '../src/audio-utils.js';
import { WhistleEngine } from '../src/engine.js';
import { StreamingSession } from '../src/streaming.js';
import { loadManifest, wordEdits } from '../bench/metrics.mjs';

const ROOT = resolve(import.meta.dirname, '..');
const mtWasm = new Uint8Array(readFileSync(resolve(ROOT, 'dist-wasm/whistle_mt.wasm')));
const stWasm = new Uint8Array(readFileSync(resolve(ROOT, 'dist-wasm/whistle_st.wasm')));
const enCactBytes = new Uint8Array(readFileSync(resolve(ROOT, 'models/whistle-en.cact')));
const multiCactBytes = new Uint8Array(readFileSync(resolve(ROOT, 'baseline/whistle.cact')));
const clips = loadManifest(ROOT) as Array<{ id: string; split: string; text: string; dur: number; pcm: Float32Array }>;

describe('WhistleEngine English-Only Compact Build (whistle-en.cact / english-v2)', () => {
  let mtEngine: WhistleEngine;
  let stEngine: WhistleEngine;
  let multiEngine: WhistleEngine;

  beforeAll(async () => {
    mtEngine = new WhistleEngine(mtWasm, enCactBytes, { threads: 4 });
    await mtEngine.startWorkers();
    stEngine = new WhistleEngine(stWasm, enCactBytes, { threads: 1 });
    multiEngine = new WhistleEngine(stWasm, multiCactBytes, { threads: 1 });
  });

  afterAll(async () => {
    await mtEngine.dispose();
    await stEngine.dispose();
    await multiEngine.dispose();
  });

  it('reports compact english-v2 metadata with smaller disk and RAM footprint than multilingual', () => {
    const enInfo = mtEngine.modelInfo;
    const multiInfo = multiEngine.modelInfo;

    expect(enInfo.format).toBe('english-v2');
    expect(multiInfo.format).toBe('multilingual-v1');
    expect(enInfo.decLayers).toBe(8);
    expect(enInfo.engramCount).toBe(2);
    expect(enInfo.vocabSize).toBe(6684);
    expect(multiInfo.vocabSize).toBe(8192);
    expect(enInfo.modelByteLength).toBeLessThan(15_000_000);
    expect(enInfo.modelByteLength).toBeLessThan(multiInfo.modelByteLength);
    expect(enInfo.totalMemBytes).toBeLessThan(multiInfo.totalMemBytes);
  });

  it('produces bit-exact identical output between 4T MT WASM and 1T ST fallback WASM', () => {
    const clip = clips[0];
    const rMt = mtEngine.transcribe(clip.pcm, { mode: 'hybrid' });
    const rSt = stEngine.transcribe(clip.pcm, { mode: 'hybrid' });

    expect(rMt.text).toBe(rSt.text);
    expect(rMt.tokenIds).toEqual(rSt.tokenIds);
    expect(wordEdits(clip.text, rMt.text).edits).toBe(0);
    expect(rMt.realtimeFactor).toBeGreaterThan(20);
    expect(rSt.realtimeFactor).toBeGreaterThan(10);
  });

  it('supports all 4 decode modes (hybrid, beam, speculative, greedy), onToken callbacks, and L4H4 word timestamps', () => {
    const clip = clips[0];
    const streamedPieces: string[] = [];

    const rHyb = mtEngine.transcribe(clip.pcm, {
      mode: 'hybrid',
      timestamps: true,
      onToken: (ev) => streamedPieces.push(ev.piece),
    });
    const rBeam = mtEngine.transcribe(clip.pcm, { mode: 'beam' });
    const rSpec = mtEngine.transcribe(clip.pcm, { mode: 'speculative' });
    const rGreedy = mtEngine.transcribe(clip.pcm, { mode: 'greedy' });

    expect(streamedPieces.length).toBeGreaterThan(5);
    expect(wordEdits(clip.text, rHyb.text).edits).toBe(0);
    expect(wordEdits(clip.text, rBeam.text).edits).toBe(0);
    expect(rGreedy.text).toBe(rSpec.text); // 2L->8L speculative is exact lossless greedy!
    expect(rHyb.words).toBeDefined();
    expect(rHyb.words!.length).toBeGreaterThanOrEqual(7);
    for (let i = 0; i < rHyb.words!.length; i++) {
      const w = rHyb.words![i];
      expect(w.startSec).toBeGreaterThanOrEqual(0);
      expect(w.endSec).toBeGreaterThan(w.startSec);
      expect(w.endSec).toBeLessThanOrEqual(clip.dur + 0.25);
    }
  });

  it('runs SimulAlign + StreamAtt live streaming with strictly immutable prefix and bounded memory', () => {
    const subset = clips.slice(0, 6);
    const gapSamples = Math.round(0.35 * WHISTLE_SAMPLE_RATE);
    const totalLen = subset.reduce((s, c) => s + c.pcm.length + gapSamples, 0);
    const continuous = new Float32Array(totalLen);
    let pos = 0;
    for (const c of subset) {
      continuous.set(c.pcm, pos);
      pos += c.pcm.length + gapSamples;
    }
    const refText = subset.map((c) => c.text).join(' ');

    const session = new StreamingSession(mtEngine, {
      preset: 'balanced',
      maxWindowMs: 14_000,
      keepContextMs: 3_500,
    });

    const chunkSamples = Math.round(WHISTLE_SAMPLE_RATE * 0.25);
    let prevCommitted = '';
    for (let off = 0; off < continuous.length; off += chunkSamples) {
      const u = session.pushAudio(continuous.subarray(off, Math.min(continuous.length, off + chunkSamples)));
      if (u) {
        if (prevCommitted.length > 0) expect(u.committed.startsWith(prevCommitted)).toBe(true);
        expect(u.stats.activeWindowSec).toBeLessThanOrEqual(14.5);
        prevCommitted = u.committed;
      }
    }

    const fin = session.finalize();
    const m = wordEdits(refText, fin.committed);
    const wer = (m.edits / m.words) * 100;

    expect(fin.isFinal).toBe(true);
    expect(fin.pending).toBe('');
    expect(fin.committed.startsWith(prevCommitted)).toBe(true);
    expect(fin.stats.trimCount).toBeGreaterThanOrEqual(4);
    expect(fin.stats.realtimeMisses).toBe(0);
    expect(wer).toBeLessThan(2.5);
  });
});
