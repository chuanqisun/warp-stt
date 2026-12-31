import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { SAMPLE_RATE } from '../src/audio.js';
import { SpeechEngine } from '../src/engine.js';
import { LATENCY_PRESETS, resolveSessionConfig } from '../src/session.js';
import { concatClips, loadLibriSpeechClips, wordEdits } from './helpers.js';

const ROOT = resolve(import.meta.dirname, '..');
const mtWasm = new Uint8Array(readFileSync(resolve(ROOT, 'dist-wasm/warp_stt_mt.wasm')));
const cactBytes = new Uint8Array(readFileSync(resolve(ROOT, 'models/whistle.cact')));
const clips = loadLibriSpeechClips(ROOT);

describe('TranscriptionSession (Half-Duplex & Full-Duplex)', () => {
  let engine: SpeechEngine;

  beforeAll(async () => {
    engine = new SpeechEngine(mtWasm, cactBytes, { threads: 4 });
    await engine.startWorkers();
    engine.transcribe(clips[0].pcm, { timestamps: true });
  });

  afterAll(async () => {
    await engine.dispose();
  });

  it('resolves 3-stop full-duplex tradeoff (speed / balanced / quality) and half-duplex defaults cleanly', () => {
    const speed = resolveSessionConfig({ mode: 'full-duplex', preset: 'speed' });
    const balanced = resolveSessionConfig({ mode: 'full-duplex', preset: 'balanced' });
    const quality = resolveSessionConfig({ mode: 'full-duplex', preset: 'quality' });
    const half = resolveSessionConfig({ mode: 'half-duplex' });

    expect(Object.keys(LATENCY_PRESETS)).toEqual(['speed', 'balanced', 'quality']);
    expect(speed.commitLagMs).toBeLessThan(balanced.commitLagMs);
    expect(balanced.commitLagMs).toBeLessThan(quality.commitLagMs);
    expect(half.mode).toBe('half-duplex');
    expect(half.maxWindowMs).toBe(24_000);
  });

  it('Half-Duplex: holds text during push(), matches bit-exact Batch quality on <= 24s clips, and front-loads > 24s streams', () => {
    // 1. <= 24s utterance: bit-exact parity with Batch and ZERO updates emitted before finalize()
    const clip = clips[3]; // 23.3s clean utterance
    const batchRes = engine.transcribe(clip.pcm);
    const updates: unknown[] = [];
    const hdShort = engine.createSession({ mode: 'half-duplex', onUpdate: (u) => updates.push(u) });
    const chunk = Math.round(0.25 * SAMPLE_RATE);

    for (let off = 0; off < clip.pcm.length; off += chunk) {
      const u = hdShort.push(clip.pcm.subarray(off, Math.min(clip.pcm.length, off + chunk)));
      expect(u).toBeNull();
    }
    expect(updates).toHaveLength(0);
    const finShort = hdShort.finalize();
    expect(updates).toHaveLength(1);
    expect(finShort.isFinal).toBe(true);
    expect(finShort.pending).toBe('');
    expect(finShort.text).toBe(batchRes.text); // 100% bit-exact zero-loss parity!

    // 2. > 50s continuous utterance: front-loads earlier windows silently while audio streams in
    const { pcm: cont, ref } = concatClips(clips.slice(0, 6));

    const hdLong = engine.createSession({ mode: 'half-duplex' });
    for (let off = 0; off < cont.length; off += chunk) {
      expect(hdLong.push(cont.subarray(off, Math.min(cont.length, off + chunk)))).toBeNull();
    }
    const finLong = hdLong.finalize();
    expect(finLong.stats.frontloadedPasses).toBeGreaterThanOrEqual(2);
    expect(finLong.stats.frontloadedMs).toBeGreaterThan(50);
    expect(finLong.stats.finalizeMs).toBeLessThan(finLong.stats.frontloadedMs);
    expect((wordEdits(ref, finLong.text).edits / wordEdits(ref, finLong.text).words) * 100).toBeLessThan(3.0);
  });

  it('Full-Duplex: guarantees strictly immutable committed text and real speed-vs-quality latency tradeoff', () => {
    const clip = clips[5]; // 13.2s utterance
    const chunk = Math.round(0.25 * SAMPLE_RATE);

    const run = (preset: 'speed' | 'quality') => {
      const s = engine.createSession({ mode: 'full-duplex', preset });
      let prevCommitted = '';
      let firstCommitMs = Infinity;
      for (let off = 0; off < clip.pcm.length; off += chunk) {
        const u = s.push(clip.pcm.subarray(off, Math.min(clip.pcm.length, off + chunk)));
        if (!u) continue;
        if (prevCommitted.length > 0) expect(u.committed.startsWith(prevCommitted)).toBe(true);
        if (firstCommitMs === Infinity && u.committed.length > 0) {
          firstCommitMs = ((off + chunk) / SAMPLE_RATE) * 1000;
        }
        prevCommitted = u.committed;
      }
      const fin = s.finalize();
      expect(fin.committed.startsWith(prevCommitted)).toBe(true);
      expect(fin.stats.lastTtftMs).toBeGreaterThan(0);
      expect(fin.stats.tokensPerSec).toBeGreaterThan(100);
      return { firstCommitMs, fin };
    };

    const speedRes = run('speed');
    const qualityRes = run('quality');
    expect(speedRes.firstCommitMs).toBeLessThan(qualityRes.firstCommitMs);
    expect(speedRes.fin.stats.avgWordLatencyMs).toBeGreaterThan(200);
    expect(speedRes.fin.stats.avgWordLatencyMs).toBeLessThan(qualityRes.fin.stats.avgWordLatencyMs);
    expect(qualityRes.fin.stats.realtimeMisses).toBe(0);
    expect(wordEdits(clip.text, qualityRes.fin.committed).edits).toBeLessThanOrEqual(1);
  });

  it('Full-Duplex: sustains continuous > 50s unbounded streaming via StreamAtt trimming', () => {
    const { pcm: cont, ref } = concatClips(clips.slice(0, 6));

    const session = engine.createSession({ mode: 'full-duplex', preset: 'quality', maxWindowMs: 14_000, keepContextMs: 3_500 });
    const chunk = Math.round(0.25 * SAMPLE_RATE);
    let prev = '';
    for (let off = 0; off < cont.length; off += chunk) {
      const u = session.push(cont.subarray(off, Math.min(cont.length, off + chunk)));
      if (!u) continue;
      if (prev.length > 0) expect(u.committed.startsWith(prev)).toBe(true);
      expect(u.stats.activeWindowSec).toBeLessThanOrEqual(14.5);
      prev = u.committed;
    }
    const fin = session.finalize();
    const m = wordEdits(ref, fin.committed);
    expect(fin.stats.trimCount).toBeGreaterThanOrEqual(4);
    expect(fin.stats.maxPassMs).toBeLessThan(120);
    expect(fin.stats.realtimeMisses).toBe(0);
    expect((m.edits / m.words) * 100).toBeLessThan(2.5);
  });
});
