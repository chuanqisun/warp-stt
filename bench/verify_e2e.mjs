import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { WhistleEngine } from '../src/whistle_engine.mjs';
import { loadManifest, wordEdits } from './metrics.mjs';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');

async function main() {
  const wasmBytes = fs.readFileSync(path.join(ROOT, 'build/whistle.wasm'));
  const cactBytes = fs.readFileSync(path.join(ROOT, 'baseline/whistle.cact'));
  const clips = loadManifest(ROOT);

  // 1. Verify our WAT Encoder frame-by-frame against official cactus_embed()!
  const jsText = fs.readFileSync(path.join(ROOT, 'baseline/cactus.js'), 'utf8');
  const cactusWasm = new Uint8Array(fs.readFileSync(path.join(ROOT, 'baseline/cactus.wasm')));
  const req = createRequire(import.meta.url);
  const createCactus = new Function('require', '__dirname', '__filename', jsText + '\nreturn createCactus;')(req, path.join(ROOT, 'baseline'), path.join(ROOT, 'baseline/cactus.js'));
  const cmod = await createCactus({ wasmBinary: cactusWasm });
  const mp = cmod._malloc(cactBytes.length);
  cmod.HEAPU8.set(cactBytes, mp);
  cmod._cactus_load(mp, BigInt(cactBytes.length));

  const engine = new WhistleEngine(wasmBytes, cactBytes, { threads: 1 });
  console.log(`WAT WhistleEngine loaded in ${engine.loadMs.toFixed(1)} ms | wasm=${(wasmBytes.length/1024).toFixed(2)} KB | linear mem used=${(engine.totalMemBytes/1048576).toFixed(1)} MB`);

  for (const idx of [0, 2]) {
    const c = clips[idx];
    const p = cmod._malloc(c.pcm.byteLength);
    cmod.HEAPU8.set(new Uint8Array(c.pcm.buffer), p);
    const esz = cmod._cactus_embed(0, p, c.pcm.length, 0, 0);
    const eo = cmod._malloc(esz * 4);
    cmod._cactus_embed(0, p, c.pcm.length, eo, esz);
    const refEnc = new Float32Array(cmod.HEAPU8.buffer, eo, esz).slice();
    cmod._free(eo); cmod._free(p);

    for (const applyGain of [true, false]) {
      const got = engine.encode(c.pcm, { decLayers: 0, applyGain });
      const len = Math.min(refEnc.length, got.encOut.length);
      let dot = 0, nr = 0, ng = 0, maxD = 0;
      for (let i = 0; i < len; i++) {
        const a = refEnc[i], b = got.encOut[i];
        dot += a * b; nr += a * a; ng += b * b;
        const d = Math.abs(a - b); if (d > maxD) maxD = d;
      }
      const cos = dot / (Math.sqrt(nr * ng) + 1e-12);
      console.log(`Encoder parity ${c.id} (gain=${applyGain}): refFrames=${refEnc.length/512} watFrames=${got.tEnc} | cos=${cos.toFixed(6)} maxDiff=${maxD.toFixed(4)} | mel=${got.melMs.toFixed(1)}ms stem=${got.stemMs.toFixed(1)}ms enc=${got.encMs.toFixed(1)}ms`);
    }
  }

  // 2. Run FULL 24-clip English WER + speed benchmark (1T greedy, 8L)!
  // Warmup
  engine.transcribeGreedy(clips[0].pcm);

  let cleanEd = 0, cleanW = 0, otherEd = 0, otherW = 0;
  let totalDur = 0, totalWall = 0, totalMel = 0, totalStem = 0, totalEnc = 0, totalDec = 0, totalTtft = 0, sumTps = 0;
  for (const c of clips) {
    const r = engine.transcribeGreedy(c.pcm, { language: 'en', numLayers: 8, applyGain: true });
    const { edits, words } = wordEdits(c.text, r.text);
    if (c.split === 'clean') { cleanEd += edits; cleanW += words; }
    else { otherEd += edits; otherW += words; }
    totalDur += c.dur; totalWall += r.totalMs;
    totalMel += r.enc.melMs; totalStem += r.enc.stemMs; totalEnc += r.enc.encMs;
    totalDec += r.decMs; totalTtft += r.ttftMs; sumTps += r.decTps;
    if (c.id === 'clean_00' || c.id === 'clean_02' || c.id === 'other_00') {
      console.log(`  [${c.id} ${c.dur}s] wall=${r.totalMs.toFixed(1)}ms (mel=${r.enc.melMs.toFixed(1)} stem=${r.enc.stemMs.toFixed(1)} enc=${r.enc.encMs.toFixed(1)} dec=${r.decMs.toFixed(1)} @ ${r.decTps.toFixed(0)} tok/s) WER=${(100*edits/words).toFixed(1)}%`);
      console.log(`    REF: ${c.text}`);
      console.log(`    HYP: ${r.text}`);
    }
  }
  const cleanWer = 100 * cleanEd / cleanW;
  const otherWer = 100 * otherEd / otherW;
  const allWer = 100 * (cleanEd + otherEd) / (cleanW + otherW);
  console.log(`\n=== PURE-WAT 1-THREAD GREEDY 8L (26.6 KB WASM!) ===`);
  console.log(`  WER: clean=${cleanWer.toFixed(2)}% | other=${otherWer.toFixed(2)}% | ALL=${allWer.toFixed(2)}%  (Baseline cactus.wasm 5-beam: 1.12% / 8.17% / 4.21%)`);
  console.log(`  Total wall: ${totalWall.toFixed(1)} ms for ${totalDur.toFixed(1)}s audio (RTF=${(totalWall/1000/totalDur).toFixed(4)}, ${(totalDur*1000/totalWall).toFixed(1)}x RT)  vs Baseline 13,726 ms (${(13726/totalWall).toFixed(2)}x FASTER!)`);
  console.log(`  Profile: mel=${totalMel.toFixed(0)}ms (${(100*totalMel/totalWall).toFixed(1)}%) | stem=${totalStem.toFixed(0)}ms (${(100*totalStem/totalWall).toFixed(1)}%) | enc=${totalEnc.toFixed(0)}ms (${(100*totalEnc/totalWall).toFixed(1)}%) | dec=${totalDec.toFixed(0)}ms (${(100*totalDec/totalWall).toFixed(1)}%)`);
  console.log(`  Mean TTFT: ${(totalTtft/clips.length).toFixed(1)} ms (vs Baseline 215.9 ms) | Mean decode: ${(sumTps/clips.length).toFixed(0)} tok/s (vs Baseline 89.9 tok/s)`);
}

main().catch((e) => { console.error(e); process.exit(1); });
