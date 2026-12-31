import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { detectCapabilities } from "../src/capabilities.js";
import { SpeechEngine, selectWasmBinary } from "../src/engine.js";
import { concatClips, loadLibriSpeechClips, wordEdits } from "./helpers.js";

const ROOT = resolve(import.meta.dirname, "..");
const mtWasm = new Uint8Array(readFileSync(resolve(ROOT, "dist-wasm/warp_stt_mt.wasm")));
const stWasm = new Uint8Array(readFileSync(resolve(ROOT, "dist-wasm/warp_stt_st.wasm")));
const mtSimdWasm = new Uint8Array(readFileSync(resolve(ROOT, "dist-wasm/warp_stt_mt_simd.wasm")));
const stSimdWasm = new Uint8Array(readFileSync(resolve(ROOT, "dist-wasm/warp_stt_st_simd.wasm")));
const cactBytes = new Uint8Array(readFileSync(resolve(ROOT, "models/whistle.cact")));
const clips = loadLibriSpeechClips(ROOT);

describe("SpeechEngine (Batch Mode — Pure-WABT Relaxed-SIMD 5-Beam)", () => {
  let mtEngine: SpeechEngine;
  let stEngine: SpeechEngine;
  let mtSimdEngine: SpeechEngine;
  let stSimdEngine: SpeechEngine;

  beforeAll(async () => {
    mtEngine = new SpeechEngine(mtWasm, cactBytes, { threads: 4 });
    await mtEngine.startWorkers();
    stEngine = new SpeechEngine(stWasm, cactBytes, { threads: 1 });
    mtSimdEngine = new SpeechEngine(mtSimdWasm, cactBytes, { threads: 4 });
    await mtSimdEngine.startWorkers();
    stSimdEngine = new SpeechEngine(stSimdWasm, cactBytes, { threads: 1 });
  });

  afterAll(async () => {
    await mtEngine.dispose();
    await stEngine.dispose();
    await mtSimdEngine.dispose();
    await stSimdEngine.dispose();
  });

  it("detects SIMD, Relaxed SIMD, and SharedArrayBuffer capabilities", () => {
    const caps = detectCapabilities();
    expect(caps.simd).toBe(true);
    expect(caps.relaxedSimd).toBe(true);
    expect(caps.sharedArrayBuffer).toBe(true);
    expect(caps.recommendedThreads).toBeGreaterThanOrEqual(2);
  });

  it("selects the optimal WASM binary across Relaxed-SIMD and Safari standard-SIMD runtimes", () => {
    expect(selectWasmBinary({ simd: true, relaxedSimd: true, sharedArrayBuffer: true }, 4)).toBe("warp_stt_mt.wasm");
    expect(selectWasmBinary({ simd: true, relaxedSimd: true, sharedArrayBuffer: false }, 4)).toBe("warp_stt_st.wasm");
    expect(selectWasmBinary({ simd: true, relaxedSimd: true, sharedArrayBuffer: true }, 1)).toBe("warp_stt_st.wasm");
    expect(selectWasmBinary({ simd: true, relaxedSimd: false, sharedArrayBuffer: true }, 4)).toBe("warp_stt_mt_simd.wasm");
    expect(selectWasmBinary({ simd: true, relaxedSimd: false, sharedArrayBuffer: false }, 4)).toBe("warp_stt_st_simd.wasm");
    expect(selectWasmBinary({ simd: true, relaxedSimd: false, sharedArrayBuffer: true }, 1)).toBe("warp_stt_st_simd.wasm");
    expect(() => selectWasmBinary({ simd: false, relaxedSimd: false, sharedArrayBuffer: false }, 1)).toThrow(/WebAssembly SIMD/);
  });

  it("matches bit-exact transcript between Relaxed-SIMD (MT/ST) and standard-SIMD Safari fallback (MT/ST)", () => {
    const clip = clips[0];
    const rMt = mtEngine.transcribe(clip.pcm);
    const rSt = stEngine.transcribe(clip.pcm);
    const rMtSimd = mtSimdEngine.transcribe(clip.pcm);
    const rStSimd = stSimdEngine.transcribe(clip.pcm);
    expect(rMt.text).toBe(rSt.text);
    expect(rMtSimd.text).toBe(rMt.text);
    expect(rStSimd.text).toBe(rMt.text);
    expect(rMt.beamSize).toBe(5);
    expect(wordEdits(clip.text, rMt.text).edits).toBe(0);
    expect(rMt.xRealtime).toBeGreaterThan(20);
    expect(rSt.xRealtime).toBeGreaterThan(10);
    expect(rMtSimd.xRealtime).toBeGreaterThan(10);
    expect(rStSimd.xRealtime).toBeGreaterThan(5);
  });

  it("emits onToken callbacks and monotonic L4H4 word timestamps", () => {
    const clip = clips[0];
    const pieces: string[] = [];
    const res = mtEngine.transcribe(clip.pcm, {
      timestamps: true,
      onToken: (ev) => pieces.push(ev.piece),
    });
    expect(pieces.length).toBeGreaterThan(5);
    expect(res.words).toBeDefined();
    expect(res.words!.length).toBeGreaterThanOrEqual(7);
    for (let i = 0; i < res.words!.length; i++) {
      const w = res.words![i];
      expect(w.startSec).toBeGreaterThanOrEqual(0);
      expect(w.endSec).toBeGreaterThan(w.startSec);
      expect(w.endSec).toBeLessThanOrEqual(clip.dur + 0.25);
      if (i > 0) expect(w.endSec).toBeGreaterThanOrEqual(res.words![i - 1].startSec);
    }
  });

  it("achieves <= 3.60% WER across all 24 LibriSpeech clips (475 words) in 4T batch mode", () => {
    let edits = 0;
    let words = 0;
    let ms = 0;
    let sec = 0;
    for (const c of clips) {
      const r = mtEngine.transcribe(c.pcm);
      const m = wordEdits(c.text, r.text);
      edits += m.edits;
      words += m.words;
      ms += r.totalMs;
      sec += c.dur;
    }
    expect((edits / words) * 100).toBeLessThanOrEqual(3.6); // 17/475 = 3.58%
    expect((sec * 1000) / ms).toBeGreaterThan(40);
  });

  it("handles > 30s batch audio automatically without 30s truncation", () => {
    const { pcm: longPcm, ref } = concatClips(clips.slice(0, 6));
    const res = mtEngine.transcribe(longPcm, { timestamps: true });
    const m = wordEdits(ref, res.text);
    expect(res.audioSec).toBeGreaterThan(50);
    expect((m.edits / m.words) * 100).toBeLessThan(3.0);
    expect(res.words!.length).toBeGreaterThan(100);
  });

  it("supports zero-config SpeechEngine.create() auto-loading baked-in WASM and model via import.meta.url", async () => {
    const eng = await SpeechEngine.create({ threads: 1 });
    try {
      const r = eng.transcribe(clips[0].pcm);
      expect(wordEdits(clips[0].text, r.text).edits).toBe(0);
    } finally {
      await eng.dispose();
    }
  });
});
