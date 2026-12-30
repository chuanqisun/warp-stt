import fs from 'node:fs';
import { WhistleEngine, buildEnglishKeepIds } from '../src/whistle_engine.mjs';
import { loadManifest, wordEdits } from './metrics.mjs';

const wasmBytes = fs.readFileSync('./build/whistle.wasm');
const cactBytes = fs.readFileSync('./baseline/whistle.cact');
const clips = loadManifest('.');

async function evalRun(label, eng, fn) {
  fn(clips[0]); // warmup
  let cleanEd = 0, cleanW = 0, otherEd = 0, otherW = 0;
  let wall = 0, mel = 0, stem = 0, enc = 0, dec = 0, ttft = 0, toks = 0, extra1 = 0, extra2 = 0;
  for (const c of clips) {
    const r = fn(c);
    const { edits, words } = wordEdits(c.text, r.text);
    if (c.split === 'clean') { cleanEd += edits; cleanW += words; }
    else { otherEd += edits; otherW += words; }
    wall += r.totalMs; mel += r.enc.melMs; stem += r.enc.stemMs; enc += r.enc.encMs;
    dec += r.decMs; ttft += r.ttftMs; toks += r.ids.length + 1;
    if (r.specSteps !== undefined) { extra1 += r.specSteps; extra2 += r.beamSteps; }
    else if (r.draftAcc !== undefined) { extra1 += r.draftAcc; extra2 += r.draftTot; }
  }
  const cW = (100 * cleanEd / cleanW).toFixed(2);
  const oW = (100 * otherEd / otherW).toFixed(2);
  const aW = (100 * (cleanEd + otherEd) / (cleanW + otherW)).toFixed(2);
  const speedup = (13726.1 / wall).toFixed(1);
  const xrt = (158100 / wall).toFixed(0);
  const decTps = (toks / (dec / 1000)).toFixed(0);
  let info = '';
  if (extra2 > 0) info = label.includes('Spec2L') ? ` | acc=${(100*extra1/extra2).toFixed(1)}%` : ` | spec=${extra1} beam=${extra2}`;
  console.log(
    `${label.padEnd(36)} | WER ${cW.padStart(4)}/${oW.padStart(5)}/${aW.padStart(4)}% | ` +
    `wall=${wall.toFixed(0).padStart(4)}ms (${speedup.padStart(4)}x, ${xrt.padStart(3)}xRT) | ` +
    `TTFT=${(ttft/clips.length).toFixed(1).padStart(4)}ms | mel=${mel.toFixed(0)} stem=${stem.toFixed(0)} enc=${enc.toFixed(0)} dec=${dec.toFixed(0)} (${decTps}t/s)${info}`
  );
  return { label, cleanWer: +cW, otherWer: +oW, allWer: +aW, wallMs: +wall.toFixed(1), speedup: +speedup, ttftMs: +(ttft/clips.length).toFixed(1), melMs: +mel.toFixed(0), stemMs: +stem.toFixed(0), encMs: +enc.toFixed(0), decMs: +dec.toFixed(0), decTps: +decTps };
}

async function main() {
  const results = [];
  console.log(`V2 Pure-WABT whistle.wasm: ${(wasmBytes.length/1024).toFixed(2)} KB (Baseline cactus.wasm: 1376.4 KB = 48.8x larger)`);
  console.log(`Baseline cactus.wasm 5-beam (1T):    | WER 1.12/ 8.17/4.21% | wall=13726ms ( 1.0x,  12xRT) | TTFT=215.9ms | enc=4277 dec=9449 (90t/s)\n`);

  // 1. Thread scaling & decoding algorithms on Full English text vocab (8192)
  for (const threads of [1, 2, 4, 8]) {
    const eng = new WhistleEngine(wasmBytes, cactBytes, { threads });
    await eng.startWorkers();
    if (threads === 1) console.log(`Engine RAM: ${(eng.totalMemBytes/1048576).toFixed(1)} MB | load=${eng.loadMs.toFixed(1)} ms`);
    results.push(await evalRun(`V2 ${threads}T Greedy 8L`, eng, (c) => eng.transcribeGreedy(c.pcm)));
    results.push(await evalRun(`V2 ${threads}T Spec2L->8L (K=6)`, eng, (c) => eng.transcribeSpeculative(c.pcm, { K: 6 })));
    results.push(await evalRun(`V2 ${threads}T Batched 5-Beam`, eng, (c) => eng.transcribeBeamBatched(c.pcm, { beamSize: 5 })));
    results.push(await evalRun(`V2 ${threads}T Hybrid Spec+5Beam`, eng, (c) => eng.transcribeHybridSpecBeam(c.pcm, { beamSize: 5, probThresh: 0.85, collapseMargin: 1.8, specK: 5 })));
    await eng.close();
  }

  // 2. Test English-Only Vocab Pruning (Conservative vs Aggressive) at 4T!
  console.log('\n--- English-Only Vocab Pruning Experiments (4T) ---');
  const tmpEng = new WhistleEngine(wasmBytes, cactBytes, { threads: 1 });
  for (const mode of ['conservative', 'aggressive']) {
    const keep = buildEnglishKeepIds(tmpEng.tokenizer, mode);
    const eng = new WhistleEngine(wasmBytes, cactBytes, { threads: 4, vocabKeepIds: keep });
    await eng.startWorkers();
    results.push(await evalRun(`V2 4T Pruned(${mode} ${keep.length}) 5B`, eng, (c) => eng.transcribeBeamBatched(c.pcm, { beamSize: 5 })));
    results.push(await evalRun(`V2 4T Pruned(${mode} ${keep.length}) Hyb`, eng, (c) => eng.transcribeHybridSpecBeam(c.pcm, { beamSize: 5, probThresh: 0.85, collapseMargin: 1.8, specK: 5 })));
    await eng.close();
  }

  fs.writeFileSync('./bench/v2_results.json', JSON.stringify(results, null, 2));
}

main().catch((e) => { console.error(e); process.exit(1); });
