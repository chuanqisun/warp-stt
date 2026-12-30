import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { WHISTLE_SAMPLE_RATE } from '../src/audio-utils.js';
import { WhistleEngine } from '../src/engine.js';
import { LATENCY_PRESETS, resolveStreamConfig, StreamingSession } from '../src/streaming.js';
import { loadManifest, wordEdits } from '../bench/metrics.mjs';

const ROOT = resolve(import.meta.dirname, '..');
const mtWasm = new Uint8Array(readFileSync(resolve(ROOT, 'dist-wasm/whistle_mt.wasm')));
const cactBytes = new Uint8Array(readFileSync(resolve(ROOT, 'baseline/whistle.cact')));
const clips = loadManifest(ROOT) as Array<{ id: string; split: string; text: string; dur: number; pcm: Float32Array }>;

describe('StreamingSession (SimulAlign + StreamAtt)', () => {
  let engine: WhistleEngine;

  beforeAll(async () => {
    engine = new WhistleEngine(mtWasm, cactBytes, { threads: 4 });
    await engine.startWorkers();
    // Warmup JIT
    engine.transcribe(clips[0].pcm, { mode: 'hybrid', timestamps: true });
  });

  afterAll(async () => {
    await engine.dispose();
  });

  it('resolves calibrated latency presets and allows live parameter overrides', () => {
    const fast = resolveStreamConfig({ preset: 'fast' });
    const balanced = resolveStreamConfig({ preset: 'balanced' });
    const accurate = resolveStreamConfig({ preset: 'accurate' });
    const ultra = resolveStreamConfig({ preset: 'ultra' });

    expect(fast.commitLagMs).toBeLessThan(balanced.commitLagMs);
    expect(balanced.commitLagMs).toBeLessThan(accurate.commitLagMs);
    expect(accurate.commitLagMs).toBeLessThan(ultra.commitLagMs);
    expect(Object.keys(LATENCY_PRESETS)).toEqual(['fast', 'balanced', 'accurate', 'ultra']);

    const custom = resolveStreamConfig({ preset: 'balanced', commitLagMs: 800, hopMs: 200 });
    expect(custom.commitLagMs).toBe(800);
    expect(custom.hopMs).toBe(200);
  });

  it('guarantees strictly append-only (immutable) committed text across every streaming hop', () => {
    const clip = clips[3]; // 23.3s clean LibriSpeech utterance
    const session = new StreamingSession(engine, { preset: 'accurate' });
    const chunkSamples = Math.round(WHISTLE_SAMPLE_RATE * 0.25);

    let prevCommitted = '';
    let firstCommitSec: number | null = null;
    for (let off = 0; off < clip.pcm.length; off += chunkSamples) {
      const update = session.pushAudio(clip.pcm.subarray(off, Math.min(clip.pcm.length, off + chunkSamples)));
      if (!update) continue;
      // Strict append-only immutability invariant: committed text NEVER mutates or retracts!
      if (prevCommitted.length > 0) {
        expect(update.committed.startsWith(prevCommitted)).toBe(true);
      }
      if (firstCommitSec === null && update.committed.length > 0) {
        firstCommitSec = (off + chunkSamples) / WHISTLE_SAMPLE_RATE;
      }
      prevCommitted = update.committed;
    }

    const fin = session.finalize();
    expect(fin.isFinal).toBe(true);
    expect(fin.pending).toBe('');
    expect(fin.committed.startsWith(prevCommitted)).toBe(true);
    expect(firstCommitSec).not.toBeNull();
    expect(firstCommitSec!).toBeLessThan(4.0);
    expect(fin.stats.realtimeMisses).toBe(0);
    expect(wordEdits(clip.text, fin.committed).edits).toBeLessThanOrEqual(2);
  });

  it('exposes real latency-quality tradeoff: fast preset commits earlier than accurate preset', () => {
    const clip = clips[5]; // 13.2s utterance
    const chunkSamples = Math.round(WHISTLE_SAMPLE_RATE * 0.25);

    const run = (preset: 'fast' | 'accurate') => {
      const s = new StreamingSession(engine, { preset });
      let firstCommitMs = Infinity;
      for (let off = 0; off < clip.pcm.length; off += chunkSamples) {
        const u = s.pushAudio(clip.pcm.subarray(off, Math.min(clip.pcm.length, off + chunkSamples)));
        if (u && u.committed.length > 0 && firstCommitMs === Infinity) {
          firstCommitMs = ((off + chunkSamples) / WHISTLE_SAMPLE_RATE) * 1000;
        }
      }
      const fin = s.finalize();
      return { firstCommitMs, fin };
    };

    const fastRes = run('fast');
    const accRes = run('accurate');
    expect(fastRes.firstCommitMs).toBeLessThan(accRes.firstCommitMs);
    expect(wordEdits(clip.text, accRes.fin.committed).edits).toBeLessThanOrEqual(1);
  });

  it('handles continuous multi-utterance >50s infinite stream via StreamAtt bounded-window trimming', () => {
    // Concatenate 6 utterances (~55s continuous speech with 0.35s gaps, ZERO utterance boundary hints!)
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

    const session = new StreamingSession(engine, {
      preset: 'accurate',
      maxWindowMs: 14_000,
      keepContextMs: 3_500,
    });

    const chunkSamples = Math.round(WHISTLE_SAMPLE_RATE * 0.25);
    let prevCommitted = '';
    for (let off = 0; off < continuous.length; off += chunkSamples) {
      const u = session.pushAudio(continuous.subarray(off, Math.min(continuous.length, off + chunkSamples)));
      if (u) {
        if (prevCommitted.length > 0) expect(u.committed.startsWith(prevCommitted)).toBe(true);
        // Active buffer must remain strictly bounded below the 30s encoder ceiling!
        expect(u.stats.activeWindowSec).toBeLessThanOrEqual(14.5);
        prevCommitted = u.committed;
      }
    }

    const fin = session.finalize();
    const m = wordEdits(refText, fin.committed);
    const wer = (m.edits / m.words) * 100;

    expect(fin.stats.trimCount).toBeGreaterThanOrEqual(4);
    expect(fin.stats.maxPassMs).toBeLessThan(120);
    expect(fin.stats.realtimeMisses).toBe(0);
    expect(wer).toBeLessThan(2.5); // ~0.8% measured on 95s stream!
  });
});
