import fs from 'node:fs';
import { WhistleEngine } from '../src/whistle_engine.mjs';
import { loadManifest, wordEdits, normalizeText } from './metrics.mjs';

const clips = loadManifest(process.cwd());
const baseline = JSON.parse(fs.readFileSync('bench/baseline_results.json', 'utf8'));
const wasmBytes = fs.readFileSync('build/whistle.wasm');
const cactBytes = fs.readFileSync('baseline/whistle.cact');

const e4 = new WhistleEngine(wasmBytes, cactBytes, { threads: 4 });
await e4.startWorkers();

console.log('=== PER-CLIP ERROR COMPARISON: cactus.wasm vs V3 4T 5-Beam ===');
let baseEd = 0, v3Ed = 0, totW = 0;
for (let i = 0; i < clips.length; i++) {
  const c = clips[i];
  const br = baseline.clip_en.rows[i];
  const r = e4.transcribeBeamBatched(c.pcm, { beamSize: 5 });
  const m = wordEdits(c.text, r.text);
  baseEd += br.edits; v3Ed += m.edits; totW += m.words;
  if (br.edits !== m.edits || m.edits > 0) {
    console.log(`[${c.id} ${c.dur.toFixed(1)}s] base=${br.edits}/${m.words} v3=${m.edits}/${m.words} (enc=${r.enc.totalMs.toFixed(1)}ms dec=${r.decMs.toFixed(1)}ms)`);
    console.log(`  REF:  ${normalizeText(c.text)}`);
    console.log(`  BASE: ${normalizeText(br.hyp)}`);
    console.log(`  V3:   ${normalizeText(r.text)}`);
  }
}
console.log(`\nTotal edits: base=${baseEd}/${totW} (${(baseEd/totW*100).toFixed(2)}%) | v3=${v3Ed}/${totW} (${(v3Ed/totW*100).toFixed(2)}%)`);

// Test lenAlpha sweep + non-ASCII suppression + exact CQ4 check
console.log('\n=== LEN_ALPHA SWEEP (V3 4T 5-Beam) ===');
for (const alpha of [0.0, 0.3, 0.6, 0.8, 1.0, 1.2]) {
  let ed = 0, edC = 0, edO = 0, wC = 0, wO = 0;
  for (const c of clips) {
    const r = e4.transcribeBeamBatched(c.pcm, { beamSize: 5, lenAlpha: alpha });
    const m = wordEdits(c.text, r.text);
    ed += m.edits;
    if (c.split === 'clean') { edC += m.edits; wC += m.words; } else { edO += m.edits; wO += m.words; }
  }
  console.log(`  alpha=${alpha.toFixed(1)} -> ALL=${(ed/totW*100).toFixed(2)}% (${ed}/${totW}) | clean=${(edC/wC*100).toFixed(2)}% (${edC}) | other=${(edO/wO*100).toFixed(2)}% (${edO})`);
}

// Check thread scaling 1, 2, 3, 4, 6, 8
await e4.close();
console.log('\n=== THREAD SCALING (V3 Hybrid B=4 p=0.80 m=2.0 s=2 & Spec 2L->8L) ===');
for (const th of [1, 2, 3, 4, 6, 8]) {
  const e = new WhistleEngine(wasmBytes, cactBytes, { threads: th });
  await e.startWorkers();
  e.transcribeHybridSpecBeam(clips[0].pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 });
  let wallH = 0, encH = 0, decH = 0, stemH = 0, melH = 0;
  for (const c of clips) {
    const r = e.transcribeHybridSpecBeam(c.pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 });
    wallH += r.totalMs; melH += r.enc.melMs; stemH += r.enc.stemMs; encH += r.enc.encMs; decH += r.decMs;
  }
  let wallS = 0, decS = 0;
  for (const c of clips) {
    const r = e.transcribeSpeculative(c.pcm, { K: 6 });
    wallS += r.totalMs; decS += r.decMs;
  }
  console.log(`  ${th}T | Hyb(4.21%): wall=${wallH.toFixed(0).padStart(4)}ms (mel=${melH.toFixed(0)} stem=${stemH.toFixed(0)} enc=${encH.toFixed(0)} dec=${decH.toFixed(0)}) | Spec(5.68%): wall=${wallS.toFixed(0).padStart(4)}ms (dec=${decS.toFixed(0)})`);
  await e.close();
}
