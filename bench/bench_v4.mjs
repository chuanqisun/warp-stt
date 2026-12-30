import fs from 'node:fs';
import { WhistleEngine } from '../src/whistle_engine.mjs';
import { loadManifest, wordEdits } from './metrics.mjs';

const clips = loadManifest(process.cwd());
const totalAudioS = clips.reduce((s, c) => s + c.dur, 0);
const corpusWER = (rows) => {
  let e = 0, w = 0;
  for (const r of rows) { const m = wordEdits(r.ref, r.hyp); e += m.edits; w += m.words; }
  return { edits: e, words: w, wer: w ? e / w : 0 };
};
const baseline = JSON.parse(fs.readFileSync('bench/baseline_results.json', 'utf8'));
const baseWall = baseline.clip_en.total_wall_ms;
const wasmBytes = fs.readFileSync('build/whistle.wasm');
const cactBytes = fs.readFileSync('baseline/whistle.cact');

console.log(`=== WHISTLE PURE-WAT V4 BENCHMARK (${clips.length} clips, ${totalAudioS.toFixed(1)}s audio, WASM=${(wasmBytes.length/1024).toFixed(2)} KB) ===`);
console.log(`Baseline cactus.wasm (1T 5-beam): wall=${baseWall.toFixed(1)} ms (${(totalAudioS*1000/baseWall).toFixed(1)}x RT) | TTFT=${baseline.clip_en.mean_ttft_ms.toFixed(1)} ms | WER=${baseline.clip_en.total_wer.toFixed(2)}% (clean=${baseline.clip_en.clean_wer.toFixed(2)}% other=${baseline.clip_en.other_wer.toFixed(2)}%)`);
console.log('');

async function runSuite(label, fn) {
  fn(clips[0].pcm); // warmup
  let wall = 0, mel = 0, stem = 0, enc = 0, dec = 0, ttft = 0, toks = 0, specS = 0, beamS = 0;
  const rows = [];
  for (const c of clips) {
    const r = fn(c.pcm);
    wall += r.totalMs; mel += r.enc.melMs; stem += r.enc.stemMs; enc += r.enc.encMs; dec += r.decMs;
    ttft += r.ttftMs; toks += r.ids.length + 1;
    if (r.specSteps !== undefined) { specS += r.specSteps; beamS += r.beamSteps; }
    rows.push({ split: c.split, ref: c.text, hyp: r.text });
  }
  const clean = corpusWER(rows.filter((r) => r.split === 'clean'));
  const other = corpusWER(rows.filter((r) => r.split === 'other'));
  const all = corpusWER(rows);
  const rtfX = (totalAudioS * 1000) / wall;
  const spdup = baseWall / wall;
  const extra = (specS + beamS > 0) ? ` [spec=${specS} beam=${beamS}]` : '';
  console.log(
    `${label.padEnd(36)} | wall=${wall.toFixed(0).padStart(5)}ms (${spdup.toFixed(1).padStart(4)}x, ${rtfX.toFixed(0).padStart(3)}xRT) | TTFT=${(ttft/clips.length).toFixed(1).padStart(5)}ms | dec=${(toks/(dec/1000)).toFixed(0).padStart(4)}t/s | mel=${mel.toFixed(0)} stem=${stem.toFixed(0)} enc=${enc.toFixed(0)} dec=${dec.toFixed(0)} | WER=${(all.wer*100).toFixed(2)}% (c=${(clean.wer*100).toFixed(2)}% o=${(other.wer*100).toFixed(2)}%)${extra}`
  );
  return { label, wall, spdup, rtfX, ttft: ttft / clips.length, decTps: toks / (dec / 1000), mel, stem, enc, dec, specS, beamS, clean: clean.wer, other: other.wer, all: all.wer };
}

const results = [];

for (const th of [1, 4, 8]) {
  const e = new WhistleEngine(wasmBytes, cactBytes, { threads: th });
  await e.startWorkers();
  results.push(await runSuite(`V4 ${th}T Greedy (8L)`, (p) => e.transcribeGreedy(p)));
  results.push(await runSuite(`V4 ${th}T Spec 2L->8L (K=6)`, (p) => e.transcribeSpeculative(p, { K: 6 })));
  results.push(await runSuite(`V4 ${th}T Batched 5-Beam`, (p) => e.transcribeBeamBatched(p, { beamSize: 5 })));
  results.push(await runSuite(`V4 ${th}T Hyb (B=5 p=0.80 m=2.5 s=3)`, (p) => e.transcribeHybridSpecBeam(p, { beamSize: 5, probThresh: 0.80, collapseMargin: 2.5, collapseStreak: 3, specK: 6 })));
  results.push(await runSuite(`V4 ${th}T Hyb (B=4 p=0.80 m=2.0 s=2)`, (p) => e.transcribeHybridSpecBeam(p, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 })));
  results.push(await runSuite(`V4 ${th}T Hyb (B=5 p=0.75 m=2.0 s=2)`, (p) => e.transcribeHybridSpecBeam(p, { beamSize: 5, probThresh: 0.75, collapseMargin: 2.0, collapseStreak: 2, specK: 6 })));
  await e.close();
}

fs.writeFileSync('bench/v4_results.json', JSON.stringify(results, null, 2));
console.log('\nSaved bench/v4_results.json');
