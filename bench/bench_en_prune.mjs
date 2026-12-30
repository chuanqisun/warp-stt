import fs from 'node:fs';
import zlib from 'node:zlib';
import { WhistleEngine } from '../src/whistle_engine.mjs';
import { loadManifest, wordEdits, normalizeText } from './metrics.mjs';

const clips = loadManifest(process.cwd());
const wasmBytes = fs.readFileSync('build/whistle.wasm');
const cactBytes = fs.readFileSync('baseline/whistle.cact');

// 1. Inspect compressed delivery sizes
console.log('=== BROWSER DELIVERY SIZE ===');
console.log(`whistle.wasm : raw=${(wasmBytes.length/1024).toFixed(2)} KB | gzip=${(zlib.gzipSync(wasmBytes,{level:9}).length/1024).toFixed(2)} KB | brotli=${(zlib.brotliCompressSync(wasmBytes).length/1024).toFixed(2)} KB`);
const cactusWasm = fs.readFileSync('baseline/cactus.wasm');
console.log(`cactus.wasm  : raw=${(cactusWasm.length/1024).toFixed(2)} KB | gzip=${(zlib.gzipSync(cactusWasm,{level:9}).length/1024).toFixed(2)} KB | brotli=${(zlib.brotliCompressSync(cactusWasm).length/1024).toFixed(2)} KB`);
console.log(`whistle.cact : raw=${(cactBytes.length/1048576).toFixed(2)} MB | gzip=${(zlib.gzipSync(cactBytes,{level:6}).length/1048576).toFixed(2)} MB`);

// 2. Inspect vocabulary composition
const tmp = new WhistleEngine(wasmBytes, cactBytes, { threads: 1 });
const pieces = tmp.tokenizer.pieces;
let nAscii = 0, nLatinExt = 0, nCyrillic = 0, nPunct = 0, nSpecial = 0, nOther = 0;
const keepNoCyrillic = [], keepEnglishStrict = [], keepEnglishSmart = [];
const smartPunct = new Set(['’', '‘', '“', '”', '—', '–', '…', 'é', 'è', 'ê', 'ë', 'á', 'à', 'â', 'ä', 'í', 'î', 'ï', 'ó', 'ô', 'ö', 'ú', 'û', 'ü', 'ñ', 'ç']);

for (let i = 0; i < 8192; i++) {
  const s = pieces[i] || '';
  const hasCyr = /[\u0400-\u04FF]/.test(s);
  const isPureAscii = /^[\x00-\x7F▁]*$/.test(s);
  const isSmartEn = [...s].every((ch) => ch.charCodeAt(0) < 128 || ch === '▁' || smartPunct.has(ch));
  if (i < 4) nSpecial++;
  else if (hasCyr) nCyrillic++;
  else if (isPureAscii) nAscii++;
  else if (/[À-ÿ]/.test(s)) nLatinExt++;
  else nOther++;

  if (!hasCyr) keepNoCyrillic.push(i);
  if (i < 4 || isPureAscii) keepEnglishStrict.push(i);
  if (i < 4 || isSmartEn) keepEnglishSmart.push(i);
}
console.log('\n=== VOCAB COMPOSITION (8192 text tokens + 7 lang tokens) ===');
console.log(`Special(0..3)=${nSpecial} | Pure ASCII=${nAscii} | Latin-Ext(accents)=${nLatinExt} | Cyrillic=${nCyrillic} | Other=${nOther}`);
console.log(`Keep sets: Full=8192 | NoCyrillic=${keepNoCyrillic.length} | SmartEn=${keepEnglishSmart.length} | StrictAscii=${keepEnglishStrict.length}`);
await tmp.close();

async function evalVocab(label, keepIds) {
  const e = new WhistleEngine(wasmBytes, cactBytes, { threads: 4, vocabKeepIds: keepIds });
  await e.startWorkers();
  e.transcribeHybridSpecBeam(clips[0].pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 });
  let wall = 0, dec = 0, ed = 0, edC = 0, edO = 0, wC = 0, wO = 0;
  const diffs = [];
  for (const c of clips) {
    const r = e.transcribeHybridSpecBeam(c.pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 });
    wall += r.totalMs; dec += r.decMs;
    const m = wordEdits(c.text, r.text);
    ed += m.edits;
    if (c.split === 'clean') { edC += m.edits; wC += m.words; } else { edO += m.edits; wO += m.words; }
    diffs.push({ id: c.id, edits: m.edits, hyp: normalizeText(r.text), ref: normalizeText(c.text) });
  }
  await e.close();
  const totW = wC + wO;
  console.log(`${label.padEnd(28)} | V=${String(keepIds ? keepIds.length : 8192).padStart(4)} | wall=${wall.toFixed(0).padStart(4)}ms dec=${dec.toFixed(0).padStart(3)}ms | WER=${(ed/totW*100).toFixed(2)}% (${ed}/${totW}, c=${(edC/wC*100).toFixed(2)}% o=${(edO/wO*100).toFixed(2)}%)`);
  return diffs;
}

console.log('\n=== H7: ENGLISH VOCAB PRUNING ABLATION (V4 4T Hybrid B=4) ===');
const dFull = await evalVocab('Full 8192 (no lang tok)', null);
await evalVocab('No-Cyrillic', keepNoCyrillic);
const dSmart = await evalVocab('Smart-English (ASCII+loan)', keepEnglishSmart);
const dStrict = await evalVocab('Strict-ASCII only', keepEnglishStrict);

// Show exact clip diffs between Full and Strict-ASCII
console.log('\nDiffs Full vs Strict-ASCII:');
for (let i = 0; i < clips.length; i++) {
  if (dFull[i].hyp !== dStrict[i].hyp) {
    console.log(`  [${dFull[i].id}] full=${dFull[i].edits} strict=${dStrict[i].edits}`);
    console.log(`    FULL:   ${dFull[i].hyp}`);
    console.log(`    STRICT: ${dStrict[i].hyp}`);
  }
}

// 3. H8: ENGRAM ABLATION (zero out Engram 0, Engram 1, or BOTH in memory -> measure exact English WER impact!)
console.log('\n=== H8: ENGRAM ABLATION (5.30 MB = 31.3% of model!) ===');
for (const mode of ['Both Engrams (full)', 'Drop Engram 0 (-2.65 MB)', 'Drop Engram 1 (-2.65 MB)', 'Drop BOTH Engrams (-5.30 MB)']) {
  const e = new WhistleEngine(wasmBytes, cactBytes, { threads: 4 });
  await e.startWorkers();
  // Patch engram site flag in decoder layer descriptors (offset 144 of layer 3 and layer 7)
  const ddView = new DataView(e.buf, e.pDecDesc, 128);
  const ld3 = ddView.getInt32(3 * 4, true);
  const ld7 = ddView.getInt32(7 * 4, true);
  if (mode.includes('Engram 0') || mode.includes('BOTH')) new DataView(e.buf, ld3, 160).setInt32(144, -1, true);
  if (mode.includes('Engram 1') || mode.includes('BOTH')) new DataView(e.buf, ld7, 160).setInt32(144, -1, true);

  let ed = 0, edC = 0, edO = 0, wC = 0, wO = 0, edG = 0;
  for (const c of clips) {
    const r = e.transcribeBeamBatched(c.pcm, { beamSize: 5 });
    const m = wordEdits(c.text, r.text);
    ed += m.edits;
    if (c.split === 'clean') { edC += m.edits; wC += m.words; } else { edO += m.edits; wO += m.words; }
    const rg = e.transcribeGreedy(c.pcm);
    edG += wordEdits(c.text, rg.text).edits;
  }
  await e.close();
  const totW = wC + wO;
  console.log(`${mode.padEnd(32)} | 5-Beam WER=${(ed/totW*100).toFixed(2)}% (${ed}/${totW}, c=${(edC/wC*100).toFixed(2)}% o=${(edO/wO*100).toFixed(2)}%) | Greedy WER=${(edG/totW*100).toFixed(2)}% (${edG})`);
}
