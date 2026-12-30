import fs from 'node:fs';
import { parseCactModel, f16ToF32 } from '../dist/engine-entry.js';
import { WhistleEngine as ProtoEngine } from '../src/whistle_engine.mjs';
import { loadDiverseSuite, wordEditsEn } from './eval_en_diverse.mjs';

const mtWasm = new Uint8Array(fs.readFileSync('dist-wasm/whistle_mt.wasm'));
const origCact = new Uint8Array(fs.readFileSync('baseline/whistle.cact'));
const model = parseCactModel(origCact);
const tok = model.tokenizer;
const devSuite = loadDiverseSuite('dev');

// --- 1. Build ultra-clean English-only vocab (keeps ALL English punctuation like `,"`, drops ONLY provably non-English/JSON/tool tokens!) ---
const dictWords = new Set();
for (const p of ['/usr/share/dict/american-english', '/usr/share/dict/british-english']) {
  if (!fs.existsSync(p)) continue;
  for (const line of fs.readFileSync(p, 'utf8').split('\n')) {
    const w = line.trim();
    if (!w || /[^a-zA-Z'-]/.test(w)) continue;
    dictWords.add(w.toLowerCase());
  }
}
const enNgrams4 = new Set();
for (const w of dictWords) for (let i = 0; i + 4 <= w.length; i++) enNgrams4.add(w.slice(i, i + 4));

// Unmistakably non-English 3-letter standalone words (with leading ▁) from NL/DE/FR/ES/IT/PL that are NOT English words!
const FOREIGN_3 = new Set([
  'het', 'een', 'bij', 'tot', 'uit', 'als', 'van', 'dat', 'ook', 'nog', 'wel', 'wat', 'wie', 'hoe', 'zal', 'kun',
  'der', 'das', 'und', 'ist', 'mit', 'von', 'auf', 'aus', 'bei', 'nur', 'zum', 'zur', 'ich', 'sie', 'wir', 'ihr',
  'les', 'des', 'une', 'est', 'que', 'qui', 'par', 'sur', 'pas', 'aux', 'ces', 'ses', 'nos', 'vos', 'ils', 'ont',
  'los', 'las', 'del', 'con', 'por', 'una', 'muy', 'mas', 'sin', 'son', 'fue', 'ser', 'hay', 'eso', 'esa',
  'che', 'gli', 'nel', 'sul', 'dal', 'tra', 'fra', 'non', 'piu', 'poi', 'qui', 'suo', 'sua',
  'nie', 'jak', 'tak', 'czy', 'lub', 'ale', 'bez', 'pod', 'nad', 'dla', 'juz', 'ten', 'tej', 'tym',
]);

function buildCleanEnglishVocab(dropForeign3 = true) {
  const keep = [];
  for (let i = 0; i < 8192; i++) {
    const t = tok.types[i];
    const p = tok.pieces[i];
    if (i <= 3) { keep.push(i); continue; }
    if (t === 3) continue; // LLM tool tags (<think>, <tools>, <image>, etc.)
    if (t === 4) {
      const b = parseInt(p.slice(3, 5), 16);
      if (b >= 0x20 && b <= 0x7e) keep.push(i); // printable ASCII bytes
      continue;
    }
    const clean = p.replaceAll('▁', '');
    // Drop non-ASCII diacritics
    if ([...clean].some((c) => c.charCodeAt(0) > 127)) continue;
    // Drop JSON / code syntax junk ONLY (preserve normal English quote+punct like ," ." ?" !" ,' etc.!)
    if (/[{}\[\]\\<>|`~^_=]/.test(clean)) continue;
    if (/":|:"|","|'.","|":\[|\]"|->/.test(clean)) continue;
    // Drop pure non-English 3-letter standalone words (only when space-prefixed AND not in English dict!)
    const low = clean.toLowerCase();
    if (dropForeign3 && p.startsWith('▁') && clean.length === 3 && FOREIGN_3.has(low) && !dictWords.has(low)) continue;
    // Drop >=4-char alphabetic pieces that never appear as a word/prefix/substring in 104K US+UK English dictionary
    if (/^[a-zA-Z]+$/.test(clean) && clean.length >= 4 && !dictWords.has(low)) {
      let isSub = false;
      if (enNgrams4.has(low.slice(0, 4))) {
        for (const w of dictWords) {
          if (p.startsWith('▁') ? w.startsWith(low) : w.includes(low)) { isSub = true; break; }
        }
      }
      if (!isSub) continue;
    }
    keep.push(i);
  }
  return keep;
}

// Helper: evaluate Hybrid-B4 on ALL 100 DEV clips (supporting custom decoder layer list!)
async function evalDev(label, { cactBuf = origCact, vocabKeepIds = null, decLayers = [0, 1, 2, 3, 4, 5, 6, 7], beamSize = 4, probThresh = 0.80, collapseMargin = 2.0, collapseStreak = 2, specK = 6 } = {}) {
  const e = new ProtoEngine(mtWasm, cactBuf, { threads: 4, vocabKeepIds });
  await e.startWorkers();
  // Patch pLayers8 if using custom decoder layers
  const nL = decLayers.length;
  const layView = new Int32Array(e.buf, e.pLayers8, 8);
  for (let i = 0; i < nL; i++) layView[i] = decLayers[i];

  // Override run_decoder_step wrapper cleanly if nL !== 8
  const origStep = e.E.run_decoder_step;
  if (nL !== 8) {
    e.E = {
      ...e.E,
      run_decoder_step(ctrl, tok, bs, isB, pos, J, tEnc, dd, ws, ck, cv, lList, numL, u2l, log, xa, lm) {
        return origStep(ctrl, tok, bs, isB, pos, J, tEnc, dd, ws, ck, cv, lList, numL === 8 ? nL : numL, u2l, log, xa, lm);
      },
    };
  }

  // Warmup
  e.transcribeHybridSpecBeam(devSuite[0].pcm, { beamSize, probThresh, collapseMargin, collapseStreak, specK });

  let totEd = 0, totW = 0, totMs = 0, totEnc = 0, totDec = 0, totAudio = 0, totToks = 0;
  const perDom = {};
  for (const c of devSuite) {
    const r = e.transcribeHybridSpecBeam(c.pcm, { beamSize, probThresh, collapseMargin, collapseStreak, specK });
    const m = wordEditsEn(c.text, r.text);
    const d = (perDom[c.domain] ??= { e: 0, w: 0 });
    d.e += m.edits; d.w += m.words;
    totEd += m.edits; totW += m.words; totMs += r.totalMs; totEnc += r.enc.totalMs; totDec += r.decMs;
    totAudio += c.dur; totToks += r.ids.length + 1;
  }
  await e.close();
  const wer = totEd / totW * 100;
  const rtf = totAudio * 1000 / totMs;
  const tps = totToks / (totDec / 1000);
  const domStr = Object.entries(perDom).map(([k, v]) => `${k.replace('ls_dev_', 'ls_').replace('_dev', '')}=${(v.e/v.w*100).toFixed(1)}%`).join(' ');
  console.log(`${label.padEnd(44)} | WER=${wer.toFixed(2)}% (${String(totEd).padStart(3)}/${totW}) | ${String(Math.round(totMs)).padStart(4)}ms (enc=${String(Math.round(totEnc)).padStart(4)} dec=${String(Math.round(totDec)).padStart(4)}) | ${rtf.toFixed(1).padStart(5)}x RT | ${String(Math.round(tps)).padStart(4)} tok/s | ${domStr}`);
  return { label, wer: +wer.toFixed(2), edits: totEd, words: totW, totalMs: Math.round(totMs), encMs: Math.round(totEnc), decMs: Math.round(totDec), rtf: +rtf.toFixed(1), tps: Math.round(tps), perDom };
}

console.log('=== PART 1: CLEAN ENGLISH VOCAB PRUNING (100-clip 5-domain DEV, Hybrid-B4) ===');
await evalDev('0. Baseline Multilingual (V=8192)', {});
const cleanKeepNo3 = buildCleanEnglishVocab(false);
const cleanKeepWith3 = buildCleanEnglishVocab(true);
await evalDev(`1a. CleanEnVocab V=${cleanKeepNo3.length} (keep 3-char)`, { vocabKeepIds: cleanKeepNo3 });
await evalDev(`1b. CleanEnVocab V=${cleanKeepWith3.length} (drop foreign 3c)`, { vocabKeepIds: cleanKeepWith3 });

console.log('\n=== PART 2: DECODER DEPTH ABLATION (Full Hybrid-B4 on ALL 100 DEV clips!) ===');
for (const skip of [[1], [2], [3], [4], [5], [6], [1, 2], [2, 6], [1, 6], [2, 4]]) {
  const decLayers = [0, 1, 2, 3, 4, 5, 6, 7].filter((l) => !skip.includes(l));
  const savedMB = (skip.length * 0.60 + (skip.includes(3) ? 2.65 : 0)).toFixed(2);
  await evalDev(`2. Dec ${decLayers.length}L skip L${skip.join(',')} (-${savedMB}MB)`, { decLayers, vocabKeepIds: cleanKeepWith3 });
}

console.log('\n=== PART 3: FAST HYBRID TUNING WITH CLEAN ENGLISH VOCAB ===');
await evalDev(`3a. CleanEn V=${cleanKeepWith3.length} Hyb B=3 p=0.75`, { vocabKeepIds: cleanKeepWith3, beamSize: 3, probThresh: 0.75, collapseMargin: 1.8, collapseStreak: 2, specK: 6 });
await evalDev(`3b. CleanEn V=${cleanKeepWith3.length} Hyb B=4 p=0.75`, { vocabKeepIds: cleanKeepWith3, beamSize: 4, probThresh: 0.75, collapseMargin: 1.8, collapseStreak: 2, specK: 6 });
await evalDev(`3c. CleanEn V=${cleanKeepWith3.length} Hyb B=4 p=0.80 K=8`, { vocabKeepIds: cleanKeepWith3, beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 8 });
