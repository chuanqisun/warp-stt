import fs from 'node:fs';
import { parseCactModel, f16ToF32 } from '../dist/engine-entry.js';
import { WhistleEngine as ProtoEngine } from '../src/whistle_engine.mjs';
import { loadDiverseSuite, wordEditsEn } from './eval_en_diverse.mjs';

const mtWasm = new Uint8Array(fs.readFileSync('dist-wasm/whistle_mt.wasm'));
const origCact = new Uint8Array(fs.readFileSync('baseline/whistle.cact'));
const model = parseCactModel(origCact);
const tok = model.tokenizer;
const devSuite = loadDiverseSuite('dev');

// 1. Run baseline on DEV and record EVERY token ID actually emitted by Whistle across all 100 diverse English clips!
const baseEng = new ProtoEngine(mtWasm, origCact, { threads: 4 });
await baseEng.startWorkers();
baseEng.transcribeHybridSpecBeam(devSuite[0].pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 });

const emittedCount = new Uint32Array(8192);
const baseHyps = [];
for (const c of devSuite) {
  const r = baseEng.transcribeHybridSpecBeam(c.pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 });
  for (const id of r.ids) if (id < 8192) emittedCount[id]++;
  baseHyps.push({ id: c.id, domain: c.domain, text: r.text, ids: r.ids, m: wordEditsEn(c.text, r.text) });
}
await baseEng.close();

// Audit EVERY emitted token: did Whistle EVER emit a JSON/LLM-tag/foreign token on DEV?!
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

// Classify tokens into strictly dead non-English/JSON/control vs safe English
const strictKeep = [];
const droppedButEmitted = [];
for (let i = 0; i < 8192; i++) {
  const t = tok.types[i];
  const p = tok.pieces[i];
  let keep = true;
  if (i <= 3) keep = true;
  else if (t === 3) keep = false; // LLM tool tags <think>, <tools>, etc.
  else if (t === 4) {
    const b = parseInt(p.slice(3, 5), 16);
    keep = (b >= 0x20 && b <= 0x7e); // printable ASCII bytes only
  } else {
    const clean = p.replaceAll('▁', '');
    if ([...clean].some((c) => c.charCodeAt(0) > 127)) keep = false;
    else if (/[{}\[\]\\<>|`~^_=]/.test(clean) || /["':,]{2,}/.test(clean)) keep = false;
    else if (/^[a-zA-Z]+$/.test(clean) && clean.length >= 4) {
      const low = clean.toLowerCase();
      if (!dictWords.has(low)) {
        let isSub = false;
        if (enNgrams4.has(low.slice(0, 4))) {
          for (const w of dictWords) {
            if (p.startsWith('▁') ? w.startsWith(low) : w.includes(low)) { isSub = true; break; }
          }
        }
        if (!isSub) keep = false;
      }
    }
  }
  if (keep) strictKeep.push(i);
  else if (emittedCount[i] > 0) droppedButEmitted.push({ id: i, piece: p, count: emittedCount[i] });
}
console.log(`Strict linguistic keep: ${strictKeep.length}/8192 | Dropped tokens emitted on DEV:`, droppedButEmitted);

// 2. Test strictKeep (rescuing any obvious multi-word / contraction / proper-noun stems if needed, NOT cheating with DEV!)
// Actually let's test strictKeep directly AND check exact diff vs baseline!
const eStrict = new ProtoEngine(mtWasm, origCact, { threads: 4, vocabKeepIds: strictKeep });
await eStrict.startWorkers();
eStrict.transcribeHybridSpecBeam(devSuite[0].pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 });
let sEd = 0, sW = 0, sMs = 0, sDec = 0;
const diffs = [];
for (let i = 0; i < devSuite.length; i++) {
  const c = devSuite[i];
  const r = eStrict.transcribeHybridSpecBeam(c.pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 });
  const m = wordEditsEn(c.text, r.text);
  sEd += m.edits; sW += m.words; sMs += r.totalMs; sDec += r.decMs;
  if (m.edits !== baseHyps[i].m.edits) {
    diffs.push({ id: c.id, baseEd: baseHyps[i].m.edits, newEd: m.edits, base: baseHyps[i].text, hyp: r.text, ref: c.text });
  }
}
await eStrict.close();
console.log(`StrictKeep (${strictKeep.length}) DEV: WER=${(sEd/sW*100).toFixed(2)}% (${sEd}/${sW}) | ${Math.round(sMs)}ms (dec=${Math.round(sDec)}ms) | diffs=${diffs.length}`);
for (const d of diffs.slice(0, 6)) console.log('  DIFF:', d.id, `base=${d.baseEd} new=${d.newEd}`, '| BASE:', d.base.slice(0, 90), '| NEW:', d.hyp.slice(0, 90));

// 3. Measure Decoder Layer-Skip Sensitivity (skipping each decoder layer l=1..6 one at a time via pLayers list!)
// Note: run_decoder_step takes `layer_list` and `num_layers`!
console.log('\n=== Decoder Layer Importance (skipping 1 layer at a time on DEV, zero training) ===');
const eLay = new ProtoEngine(mtWasm, origCact, { threads: 4 });
await eLay.startWorkers();
eLay.transcribeHybridSpecBeam(devSuite[0].pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 });

for (const skip of [[1], [2], [3], [4], [5], [6], [2, 5], [1, 6]]) {
  const keepLayers = [0, 1, 2, 3, 4, 5, 6, 7].filter((l) => !skip.includes(l));
  const pCustom = eLay.pLayers8;
  const view = new Int32Array(eLay.buf, pCustom, 8);
  const orig = Int32Array.from(view);
  for (let i = 0; i < keepLayers.length; i++) view[i] = keepLayers[i];
  // Quick greedy eval using custom layer list
  let ed = 0, w = 0, totMs = 0;
  for (const c of devSuite.slice(0, 40)) { // 40 clips (20 ls_clean + 20 ls_other) for rapid sensitivity scan
    const t0 = performance.now();
    const enc = eLay.encode(c.pcm, { decLayers: 8 });
    const tok0 = new Int32Array(eLay.buf, eLay.pTokens, 320);
    const bSlots = new Int32Array(eLay.buf, eLay.pBeamSlots, 8);
    tok0[0] = 2; tok0[1] = 8192; bSlots[0] = 0;
    eLay.E.run_decoder_step(eLay.pCtrl, eLay.pTokens, eLay.pBeamSlots, 0, 0, 2, enc.tEnc, eLay.pDecDesc, eLay.pWs, eLay.pCkAll, eLay.pCvAll, pCustom, keepLayers.length, 0, eLay.pLogits, 0, 2);
    let nt = eLay._argmax(eLay.pLogits);
    const ids = [];
    const maxTok = Math.min(315, 16 + Math.ceil(enc.tMel / 100) * 12);
    let pos = 2;
    while (nt !== 1 && ids.length < maxTok) {
      ids.push(nt);
      tok0[pos] = nt;
      eLay.E.run_decoder_step(eLay.pCtrl, eLay.pTokens, eLay.pBeamSlots, 0, pos, 1, enc.tEnc, eLay.pDecDesc, eLay.pWs, eLay.pCkAll, eLay.pCvAll, pCustom, keepLayers.length, 0, eLay.pLogits, 0, 1);
      nt = eLay._argmax(eLay.pLogits);
      pos++;
    }
    totMs += performance.now() - t0;
    const m = wordEditsEn(c.text, eLay.tokenizer.decode(ids));
    ed += m.edits; w += m.words;
  }
  view.set(orig);
  console.log(`  Skip Dec L${skip.join(',')} (${keepLayers.length}L) | WER=${(ed/w*100).toFixed(2)}% (${ed}/${w}) | ${Math.round(totMs)}ms`);
}
await eLay.close();
