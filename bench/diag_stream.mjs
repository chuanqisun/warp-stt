import fs from 'node:fs';
import { WhistleEngine } from '../src/whistle_engine.mjs';
import { loadManifest, wordEdits, normalizeText } from './metrics.mjs';

const clips = loadManifest(process.cwd());
const e4 = new WhistleEngine(fs.readFileSync('build/whistle.wasm'), fs.readFileSync('baseline/whistle.cact'), { threads: 4 });
await e4.startWorkers();

function splitWordSpans(tokenizer, ids) {
  const spans = [];
  let curStart = 0;
  for (let i = 0; i < ids.length; i++) {
    const p = tokenizer.pieces[ids[i]] || '';
    if (i > curStart && (p.startsWith('▁') || p.startsWith(' '))) {
      const text = tokenizer.decode(ids.slice(curStart, i)).trim();
      if (text) spans.push({ text, startIdx: curStart, endIdx: i });
      curStart = i;
    }
  }
  if (curStart < ids.length) {
    const text = tokenizer.decode(ids.slice(curStart)).trim();
    if (text) spans.push({ text, startIdx: curStart, endIdx: ids.length });
  }
  return spans;
}

const hopSamples = Math.round(16000 * 0.32);
console.log('=== 1. DIFFS ON hop=320 span=960 g=2 (Prefix-Forced) ===');
for (const c of clips) {
  const clipR = e4.transcribeHybridSpecBeam(c.pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 });
  let committedIds = [], passHist = [];
  let cursor = 0;
  while (cursor < c.pcm.length) {
    cursor = Math.min(c.pcm.length, cursor + hopSamples);
    const isFinal = cursor >= c.pcm.length;
    const tMs = cursor / 16;
    const r = e4.transcribeHybridSpecBeam(c.pcm.subarray(0, cursor), { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6, prefixIds: committedIds });
    if (isFinal) { committedIds = r.ids; break; }
    const spans = splitWordSpans(e4.tokenizer, r.ids);
    passHist.push({ tMs, spans });
    let refPass = null;
    for (let i = passHist.length - 2; i >= 0; i--) if (tMs - passHist[i].tMs >= 960) { refPass = passHist[i]; break; }
    if (refPass) {
      const minLen = Math.min(refPass.spans.length, spans.length) - 2;
      let agreeW = 0;
      while (agreeW < minLen && refPass.spans[agreeW].text.toLowerCase() === spans[agreeW].text.toLowerCase()) agreeW++;
      if (agreeW > 0) {
        const ne = spans[agreeW - 1].endIdx;
        if (ne > committedIds.length) committedIds = r.ids.slice(0, ne);
      }
    }
  }
  const m1 = wordEdits(c.text, clipR.text);
  const m2 = wordEdits(c.text, e4.tokenizer.decode(committedIds));
  if (m1.edits !== m2.edits) {
    console.log(`DIFF ${c.id}: clip=${m1.edits} stream=${m2.edits}`);
    console.log(`  REF:    ${normalizeText(c.text)}`);
    console.log(`  CLIP:   ${clipR.text}`);
    console.log(`  STREAM: ${e4.tokenizer.decode(committedIds)}`);
  }
}

// 2. Test EXACT-TOKEN LocalAgreement (no mid-sentence punctuation lock-in) AND No-Prefix-Force Immutable Alignment!
console.log('\n=== 2. EXACT-TOKEN + PUNCTUATION-SAFE + CONFIDENCE-GATED IMMUTABLE STREAMING ===');
function testExactTokenStream({ hopMs, agreeSpanMs, guardWords, usePrefixForce, requireExactTok, blockEndPunct }) {
  const hs = Math.round(16000 * hopMs / 1000);
  let totP = 0, totMs = 0, maxMs = 0, fpSum = 0, fcSum = 0, ed = 0, edC = 0, edO = 0, wC = 0, wO = 0;
  for (const c of clips) {
    const N = c.pcm.length;
    let committedIds = [], passHist = [], fp = null, fc = null;
    let cursor = 0;
    while (cursor < N) {
      cursor = Math.min(N, cursor + hs);
      const isFinal = cursor >= N;
      const tMs = cursor / 16;
      const r = e4.transcribeHybridSpecBeam(c.pcm.subarray(0, cursor), {
        beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6,
        prefixIds: (usePrefixForce || isFinal) ? committedIds : [],
      });
      totP++; totMs += r.totalMs; if (r.totalMs > maxMs) maxMs = r.totalMs;
      if (fp === null && r.text.trim()) fp = tMs + r.ttftMs;
      if (isFinal) { committedIds = r.ids; if (fc === null) fc = tMs + r.totalMs; break; }
      const spans = splitWordSpans(e4.tokenizer, r.ids);
      passHist.push({ tMs, spans, ids: r.ids });
      let refPass = null;
      for (let i = passHist.length - 2; i >= 0; i--) if (tMs - passHist[i].tMs >= agreeSpanMs) { refPass = passHist[i]; break; }
      if (refPass) {
        let newEnd = committedIds.length;
        if (requireExactTok) {
          // Exact token prefix agreement between refPass and current pass, trimmed back to word boundary with guardWords!
          let tokAgree = 0;
          const maxT = Math.min(refPass.ids.length, r.ids.length);
          while (tokAgree < maxT && refPass.ids[tokAgree] === r.ids[tokAgree]) tokAgree++;
          // Find highest word span whose endIdx <= tokAgree and leaves >= guardWords trailing words
          const maxWordIdx = spans.length - 1 - guardWords;
          for (let w = 0; w <= maxWordIdx; w++) {
            if (spans[w].endIdx <= tokAgree) {
              if (blockEndPunct && /[.!?]$/.test(spans[w].text) && w === maxWordIdx) break;
              newEnd = spans[w].endIdx;
            } else break;
          }
        } else {
          const minLen = Math.min(refPass.spans.length, spans.length) - guardWords;
          let agreeW = 0;
          while (agreeW < minLen && refPass.spans[agreeW].text === spans[agreeW].text) agreeW++;
          if (agreeW > 0) newEnd = spans[agreeW - 1].endIdx;
        }
        if (newEnd > committedIds.length) {
          let ok = true;
          for (let k = 0; k < committedIds.length; k++) if (r.ids[k] !== committedIds[k]) { ok = false; break; }
          if (ok) {
            committedIds = r.ids.slice(0, newEnd);
            if (fc === null) fc = tMs + r.totalMs;
          }
        }
      }
    }
    if (fp === null) fp = c.dur * 1000;
    if (fc === null) fc = c.dur * 1000;
    fpSum += fp; fcSum += fc;
    const m = wordEdits(c.text, e4.tokenizer.decode(committedIds));
    ed += m.edits;
    if (c.split === 'clean') { edC += m.edits; wC += m.words; } else { edO += m.edits; wO += m.words; }
  }
  const totW = wC + wO;
  console.log(`hop=${String(hopMs).padStart(4)} span=${String(agreeSpanMs).padStart(4)} g=${guardWords} pref=${usePrefixForce?1:0} exTok=${requireExactTok?1:0} | WER=${(ed/totW*100).toFixed(2)}% (${ed}/${totW} c=${(edC/wC*100).toFixed(2)}% o=${(edO/wO*100).toFixed(2)}%) | pass=${(totMs/totP).toFixed(1)}ms max=${maxMs.toFixed(1)}ms comp=${totMs.toFixed(0)}ms | 1stP=${(fpSum/clips.length).toFixed(0)}ms 1stC=${(fcSum/clips.length).toFixed(0)}ms`);
}

testExactTokenStream({ hopMs: 320, agreeSpanMs: 960,  guardWords: 2, usePrefixForce: true,  requireExactTok: true,  blockEndPunct: true });
testExactTokenStream({ hopMs: 320, agreeSpanMs: 960,  guardWords: 2, usePrefixForce: false, requireExactTok: true,  blockEndPunct: true });
testExactTokenStream({ hopMs: 250, agreeSpanMs: 1000, guardWords: 2, usePrefixForce: false, requireExactTok: true,  blockEndPunct: true });
testExactTokenStream({ hopMs: 400, agreeSpanMs: 800,  guardWords: 2, usePrefixForce: false, requireExactTok: true,  blockEndPunct: true });
testExactTokenStream({ hopMs: 500, agreeSpanMs: 1000, guardWords: 2, usePrefixForce: false, requireExactTok: true,  blockEndPunct: true });
testExactTokenStream({ hopMs: 1000,agreeSpanMs: 1000, guardWords: 2, usePrefixForce: false, requireExactTok: true,  blockEndPunct: true });

await e4.close();
