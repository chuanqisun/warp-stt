import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { STT_SAMPLE_RATE } from "../src/audio.js";
import { Transcriber } from "../src/engine.js";
import { LATENCY_PRESETS, TranscriptionSession, resolveSessionConfig } from "../src/session.js";
import { WorkerTranscriber } from "../src/worker-client.js";
import type { WorkerRequest, WorkerResponse } from "../src/worker.js";
import { concatClips, loadLibriSpeechClips, wordEdits } from "./helpers.js";

const ROOT = resolve(import.meta.dirname, "..");
const mtWasm = new Uint8Array(readFileSync(resolve(ROOT, "dist-wasm/warp_stt_mt.wasm")));
const cactBytes = new Uint8Array(readFileSync(resolve(ROOT, "models/whistle.cact")));
const clips = loadLibriSpeechClips(ROOT);

describe("TranscriptionSession (Half-Duplex & Full-Duplex)", () => {
  let engine: Transcriber;

  beforeAll(async () => {
    engine = new Transcriber(mtWasm, cactBytes, { threads: 4 });
    await engine.startWorkers();
    engine.transcribe(clips[0].pcm, { timestamps: true });
  });

  afterAll(async () => {
    await engine.dispose();
  });

  it("resolves 3-stop full-duplex tradeoff (speed / balanced / quality) and half-duplex defaults cleanly", () => {
    const speed = resolveSessionConfig({ mode: "full-duplex", preset: "speed" });
    const balanced = resolveSessionConfig({ mode: "full-duplex", preset: "balanced" });
    const quality = resolveSessionConfig({ mode: "full-duplex", preset: "quality" });
    const half = resolveSessionConfig({ mode: "half-duplex" });

    expect(Object.keys(LATENCY_PRESETS)).toEqual(["speed", "balanced", "quality"]);
    expect(speed.commitLagMs).toBeLessThan(balanced.commitLagMs);
    expect(balanced.commitLagMs).toBeLessThan(quality.commitLagMs);
    expect(half.mode).toBe("half-duplex");
    expect(half.maxWindowMs).toBe(24_000);
  });

  it("Half-Duplex: holds text during push(), matches bit-exact Batch quality on <= 24s clips, and front-loads > 24s streams", () => {
    // 1. <= 24s utterance: bit-exact parity with Batch and ZERO updates emitted before finalize()
    const clip = clips[3]; // 23.3s clean utterance
    const batchRes = engine.transcribe(clip.pcm);
    const updates: unknown[] = [];
    const hdShort = engine.createSession({ mode: "half-duplex", onUpdate: (u) => updates.push(u) });
    const chunk = Math.round(0.25 * STT_SAMPLE_RATE);

    for (let off = 0; off < clip.pcm.length; off += chunk) {
      const u = hdShort.push(clip.pcm.subarray(off, Math.min(clip.pcm.length, off + chunk)));
      expect(u).toBeNull();
    }
    expect(updates).toHaveLength(0);
    const finShort = hdShort.finalize();
    expect(updates).toHaveLength(1);
    expect(finShort.isFinal).toBe(true);
    expect(finShort.pending).toBe("");
    expect(finShort.text).toBe(batchRes.text); // 100% bit-exact zero-loss parity!

    // 2. > 50s continuous utterance: front-loads earlier windows silently while audio streams in
    const { pcm: cont, ref } = concatClips(clips.slice(0, 6));

    const hdLong = engine.createSession({ mode: "half-duplex" });
    for (let off = 0; off < cont.length; off += chunk) {
      expect(hdLong.push(cont.subarray(off, Math.min(cont.length, off + chunk)))).toBeNull();
    }
    const finLong = hdLong.finalize();
    expect(finLong.stats.frontloadedPasses).toBeGreaterThanOrEqual(2);
    expect(finLong.stats.frontloadedMs).toBeGreaterThan(50);
    expect(finLong.stats.finalizeMs).toBeLessThan(finLong.stats.frontloadedMs);
    expect((wordEdits(ref, finLong.text).edits / wordEdits(ref, finLong.text).words) * 100).toBeLessThan(3.0);
  });

  it("Full-Duplex: guarantees strictly immutable committed text and real speed-vs-quality latency tradeoff", () => {
    const clip = clips[5]; // 13.2s utterance
    const chunk = Math.round(0.25 * STT_SAMPLE_RATE);

    const run = (preset: "speed" | "quality") => {
      const s = engine.createSession({ mode: "full-duplex", preset });
      let prevCommitted = "";
      let firstCommitMs = Infinity;
      for (let off = 0; off < clip.pcm.length; off += chunk) {
        const u = s.push(clip.pcm.subarray(off, Math.min(clip.pcm.length, off + chunk)));
        if (!u) continue;
        if (prevCommitted.length > 0) expect(u.committed.startsWith(prevCommitted)).toBe(true);
        if (firstCommitMs === Infinity && u.committed.length > 0) {
          firstCommitMs = ((off + chunk) / STT_SAMPLE_RATE) * 1000;
        }
        prevCommitted = u.committed;
      }
      const fin = s.finalize();
      expect(fin.committed.startsWith(prevCommitted)).toBe(true);
      expect(fin.stats.lastTtftMs).toBeGreaterThan(0);
      expect(fin.stats.tokensPerSec).toBeGreaterThan(100);
      return { firstCommitMs, fin };
    };

    const speedRes = run("speed");
    const qualityRes = run("quality");
    expect(speedRes.firstCommitMs).toBeLessThan(qualityRes.firstCommitMs);
    expect(speedRes.fin.stats.avgWordLatencyMs).toBeGreaterThan(200);
    expect(speedRes.fin.stats.avgWordLatencyMs).toBeLessThan(qualityRes.fin.stats.avgWordLatencyMs);
    expect(qualityRes.fin.stats.realtimeMisses).toBe(0);
    expect(wordEdits(clip.text, qualityRes.fin.committed).edits).toBeLessThanOrEqual(1);
  });

  it("Full-Duplex: sustains continuous > 50s unbounded streaming via StreamAtt trimming", () => {
    const { pcm: cont, ref } = concatClips(clips.slice(0, 6));

    const session = engine.createSession({ mode: "full-duplex", preset: "quality", tuning: { maxWindowMs: 14_000, keepContextMs: 3_500 } });
    const chunk = Math.round(0.25 * STT_SAMPLE_RATE);
    let prev = "";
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

  it("Full-Duplex: streams quiet raw-mic speech despite leading silence, gates clicks/silence, and trims > 30s silence without stalling", () => {
    // 1. Quiet raw iPhone-level speech (~0.002 RMS, e.g. echoCancellation: false) after 3 s of leading silence
    const clip = clips[0];
    let sumSq = 0;
    for (let i = 0; i < clip.pcm.length; i++) sumSq += clip.pcm[i] * clip.pcm[i];
    const scale = 0.002 / Math.sqrt(sumSq / clip.pcm.length);
    const leadSamples = 3 * STT_SAMPLE_RATE;
    const quiet = new Float32Array(leadSamples + clip.pcm.length);
    for (let i = 0; i < clip.pcm.length; i++) quiet[leadSamples + i] = clip.pcm[i] * scale;

    const quietSession = engine.createSession({ mode: "full-duplex", preset: "speed", language: "en" });
    const chunk = Math.round(0.25 * STT_SAMPLE_RATE);
    let liveUpdatesWithText = 0;
    let liveCommittedDeltas = 0;
    for (let off = 0; off < quiet.length; off += chunk) {
      const u = quietSession.push(quiet.subarray(off, Math.min(quiet.length, off + chunk)));
      if (!u) continue;
      if (u.committed || u.pending) liveUpdatesWithText++;
      if (u.committedDelta) liveCommittedDeltas++;
    }
    const quietFin = quietSession.finalize();
    quietSession.dispose();

    expect(liveUpdatesWithText).toBeGreaterThan(2);
    expect(liveCommittedDeltas).toBeGreaterThan(0);
    expect(wordEdits(clip.text, quietFin.committed).edits).toBeLessThanOrEqual(2);

    // 2. Pure silence + 40 ms loud click stays gated (0 hallucinations) and sustains > 32 s without overflowing pcmBuf
    const silentSession = engine.createSession({ mode: "full-duplex", preset: "speed", language: "en" });
    const clickChunk = new Float32Array(chunk);
    clickChunk.fill(0.5, 0, 640); // 40 ms transient click (2 x 20 ms blocks)
    const zeroChunk = new Float32Array(chunk);

    let lastSilent = silentSession.push(clickChunk);
    expect(lastSilent?.text ?? "").toBe("");
    for (let i = 0; i < 130; i++) {
      // 32.5 s of silence (> 30 s pcmBuf capacity)
      lastSilent = silentSession.push(zeroChunk);
      expect(lastSilent?.text ?? "").toBe("");
    }
    expect(lastSilent?.stats.passes).toBe(0);
    expect(lastSilent?.stats.activeWindowSec).toBeLessThanOrEqual(12.5);
    silentSession.dispose();

    // 3. 1-word real clip + long pause crossing maxWindowMs trims cleanly without stalling
    const oneWordClip = clips[0].pcm.subarray(0, Math.round(1.2 * STT_SAMPLE_RATE));
    const trimSession = engine.createSession({
      mode: "full-duplex",
      preset: "speed",
      language: "en",
      tuning: { maxWindowMs: 6_000, keepContextMs: 2_000 },
    });
    let prevText = "";
    for (let off = 0; off < oneWordClip.length; off += chunk) {
      const u = trimSession.push(oneWordClip.subarray(off, Math.min(oneWordClip.length, off + chunk)));
      if (u?.committed) prevText = u.committed;
    }
    let lastTrim = null;
    for (let i = 0; i < 56; i++) {
      lastTrim = trimSession.push(zeroChunk);
      if (lastTrim && prevText) expect(lastTrim.committed.startsWith(prevText)).toBe(true);
      if (lastTrim?.committed) prevText = lastTrim.committed;
    }
    expect(lastTrim?.stats.trimCount).toBeGreaterThanOrEqual(1);
    expect(lastTrim?.stats.activeWindowSec).toBeLessThanOrEqual(6.5);
    const trimFin = trimSession.finalize();
    expect(trimFin.committed.startsWith(prevText)).toBe(true);
    trimSession.dispose();

    // 4. Deterministic regression for commSpans.length === 2 with bestW === -1 (old Math.floor(2/2) -> commSpans[2].startFrame TypeError)
    const twoWordIds: number[] = [];
    for (let id = 10; id < 2000 && twoWordIds.length < 2; id++) {
      const p = engine.tokenizer.pieces[id];
      if (engine.tokenizer.types[id] === 0 && p && p.startsWith("▁") && /^[a-z]+$/i.test(p.slice(1))) twoWordIds.push(id);
    }
    let committedBoth = false;
    const mockTwoWordEngine = {
      tokenizer: engine.tokenizer,
      transcribe(slice: Float32Array, opts?: { prefixIds?: readonly number[] }) {
        const tEnc = Math.max(1, Math.floor(slice.length / 1280));
        if (opts?.prefixIds && opts.prefixIds.length >= 2) committedBoth = true;
        const ids = committedBoth ? (opts?.prefixIds?.slice() ?? []) : twoWordIds.slice();
        return {
          text: engine.tokenizer.decode(ids),
          tokenIds: ids,
          tokenFrames: ids.map((_, idx) => 4 + idx * 4), // frames 4 and 8 (< 20), forcing bestW === -1
          ttftMs: 1,
          decodeMs: 1,
          totalMs: 2,
          audioSec: slice.length / STT_SAMPLE_RATE,
          xRealtime: 100,
          tokensPerSec: 200,
          encode: { encoderFrames: tEnc, melMs: 0.5, stemMs: 0.5, encMs: 0.5 },
          beamSize: 5,
        };
      },
    } as unknown as Transcriber;

    const twoWordSession = new TranscriptionSession(mockTwoWordEngine, {
      mode: "full-duplex",
      preset: "speed",
      tuning: { maxWindowMs: 6_000, keepContextMs: 2_000 },
    });
    const loudHop = new Float32Array(chunk).fill(0.05);
    let lastTwo = null;
    for (let i = 0; i < 60; i++) lastTwo = twoWordSession.push(loudHop);
    const finTwo = twoWordSession.finalize();
    expect(finTwo.committed).toBe(engine.tokenizer.decode(twoWordIds)); // zero crash, zero duplicate ghost text
    expect(lastTwo?.stats.trimCount).toBeGreaterThanOrEqual(2);
    expect(finTwo.stats.activeWindowSec).toBeLessThanOrEqual(6.5);
    twoWordSession.dispose();
  });

  it("stream() consumes AsyncIterable & ReadableStream PCM chunks, yields updates, and finalizes + disposes cleanly", async () => {
    const clip = clips[0];
    const chunkSize = Math.round(0.25 * STT_SAMPLE_RATE);

    async function* pcmAsync(): AsyncGenerator<Float32Array> {
      for (let off = 0; off < clip.pcm.length; off += chunkSize) {
        yield clip.pcm.subarray(off, Math.min(clip.pcm.length, off + chunkSize));
      }
    }

    const fdUpdates = [];
    for await (const u of engine.stream(pcmAsync(), { mode: "full-duplex", preset: "balanced" })) {
      fdUpdates.push(u);
    }
    expect(fdUpdates.length).toBeGreaterThan(1);
    const fdLast = fdUpdates[fdUpdates.length - 1];
    expect(fdLast.isFinal).toBe(true);
    expect(wordEdits(clip.text, fdLast.committed).edits).toBeLessThanOrEqual(1);

    const readable = new ReadableStream<Float32Array>({
      start(controller) {
        for (let off = 0; off < clip.pcm.length; off += chunkSize) {
          controller.enqueue(clip.pcm.subarray(off, Math.min(clip.pcm.length, off + chunkSize)));
        }
        controller.close();
      },
    });
    const hdUpdates = [];
    for await (const u of engine.stream(readable, { mode: "half-duplex" })) {
      hdUpdates.push(u);
    }
    expect(hdUpdates).toHaveLength(1);
    expect(hdUpdates[0].isFinal).toBe(true);
    expect(wordEdits(clip.text, hdUpdates[0].text).edits).toBe(0);
  });

  it("WorkerTranscriber cleans up worker on init failure, serializes session RPCs, and disposes sessions without leaking", async () => {
    const makeMockWorker = (behavior: { failInit?: boolean; hangDispose?: boolean } = {}) => {
      const listeners = new Map<string, Set<(ev: unknown) => void>>();
      const posted: WorkerRequest[] = [];
      let terminated = false;
      const emit = (type: string, ev: unknown) => {
        for (const fn of [...(listeners.get(type) ?? [])]) fn(ev);
      };
      const worker = {
        addEventListener: (type: string, fn: (ev: unknown) => void) => {
          let set = listeners.get(type);
          if (!set) listeners.set(type, (set = new Set()));
          set.add(fn);
        },
        removeEventListener: (type: string, fn: (ev: unknown) => void) => {
          listeners.get(type)?.delete(fn);
        },
        postMessage: (msg: WorkerRequest) => {
          posted.push(msg);
          queueMicrotask(() => {
            if (msg.type === "init") {
              if (behavior.failInit) {
                emit("message", { data: { id: msg.id, type: "error", message: "init boom" } satisfies WorkerResponse });
                return;
              }
              emit("message", {
                data: {
                  id: msg.id,
                  type: "ok",
                  data: { threads: 1, sharedMemory: false, wasmByteLength: 32, initMs: 1, modelInfo: engine.modelInfo },
                } satisfies WorkerResponse,
              });
            } else if (msg.type === "sessionStart" || msg.type === "sessionUpdate" || msg.type === "sessionReset" || msg.type === "sessionDispose") {
              emit("message", { data: { id: msg.id, type: "ok" } satisfies WorkerResponse });
            } else if (msg.type === "sessionPush") {
              emit("message", { data: { id: msg.id, type: "ok", data: null } satisfies WorkerResponse });
            } else if (msg.type === "sessionFinalize") {
              emit("message", {
                data: {
                  id: msg.id,
                  type: "ok",
                  data: { mode: "full-duplex", committed: "ok", committedDelta: "ok", pending: "", text: "ok", words: [], isFinal: true, stats: {} },
                } satisfies WorkerResponse,
              });
            } else if (msg.type === "dispose" && !behavior.hangDispose) {
              emit("message", { data: { id: msg.id, type: "ok" } satisfies WorkerResponse });
            }
          });
        },
        terminate: () => {
          terminated = true;
        },
      } as unknown as Worker;
      return { worker, posted, isTerminated: () => terminated };
    };

    const failing = makeMockWorker({ failInit: true });
    await expect(WorkerTranscriber.create({ worker: () => failing.worker })).rejects.toThrow("init boom");
    expect(failing.isTerminated()).toBe(true);

    const ok = makeMockWorker({ hangDispose: true });
    const client = await WorkerTranscriber.create({ worker: ok.worker });
    const session = client.createSession({ mode: "full-duplex" });
    const p1 = session.push(new Float32Array(160));
    const p2 = session.push(new Float32Array(160));
    const fin = session.finalize();
    const disp = session.dispose();
    await Promise.all([p1, p2, fin, disp]);
    expect(ok.posted.map((m) => m.type)).toEqual(["init", "sessionStart", "sessionPush", "sessionPush", "sessionFinalize", "sessionDispose"]);

    // 3. WorkerTranscriber.dispose() does not deadlock even if worker hangs on dispose
    await client.dispose();
    expect(ok.isTerminated()).toBe(true);
  });
});
