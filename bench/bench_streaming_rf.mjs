import fs from 'node:fs';
import { WhistleEngine } from '../src/whistle_engine.mjs';
import { loadManifest, wordEdits } from './metrics.mjs';

const clips = loadManifest(process.cwd());
const totalAudioS = clips.reduce((s, c) => s + c.dur, 0);
const wasmBytes = fs.readFileSync('build/whistle.wasm');
const cactBytes = fs.readFileSync('baseline/whistle.cact');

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

const e4 = new WhistleEngine(wasmBytes, cactBytes, { threads: 4 });
await e4.startWorkers();
const hyb4 = { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 };
e4.transcribeHybridSpecBeam(clips[0].pcm, hyb4);

function testRF({ label, hopMs, agreeSpanMs, guardWords, usePrefixForce }) {
  const hs = Math.round(16000 * hopMs / 1000);
  let totP = 0, totMs = 0, maxMs = 0, rtMisses = 0, fpSum = 0, fcSum = 0;
  let ed = 0, edC = 0, edO = 0, wC = 0, wO = 0;
  for (const c of clips) {
    const N = c.pcm.length;
    let committedIds = [], passHist = [], fp = null, fc = null;
    let cursor = 0;
    while (cursor < N) {
      cursor = Math.min(N, cursor + hs);
      const isFinal = cursor >= N;
      const tMs = cursor / 16;
      const r = e4.transcribeHybridSpecBeam(c.pcm.subarray(0, cursor), {
        ...hyb4, prefixIds: (usePrefixForce || isFinal) ? committedIds : [],
      });
      totP++; totMs += r.totalMs;
      if (r.totalMs > maxMs) maxMs = r.totalMs;
      if (!isFinal && r.totalMs > hopMs) rtMisses++;
      if (fp === null && r.text.trim()) fp = tMs + r.ttftMs;
      if (isFinal) { committedIds = r.ids; if (fc === null) fc = tMs + r.totalMs; break; }

      const spans = splitWordSpans(e4.tokenizer, r.ids);
      passHist.push({ tMs, spans, ids: r.ids });
      // Check ALL passes in the last `agreeSpanMs` window: require agreement with BOTH `t - agreeSpanMs` AND `t - agreeSpanMs/2` (3-point stability!)
      let refOld = null, refMid = null;
      for (let i = passHist.length - 2; i >= 0; i--) {
        const dt = tMs - passHist[i].tMs;
        if (!refMid && dt >= agreeSpanMs * 0.5) refMid = passHist[i];
        if (!refOld && dt >= agreeSpanMs) { refOld = passHist[i]; break; }
      }
      if (refOld && refMid) {
        let tokAgree = 0;
        const maxT = Math.min(refOld.ids.length, refMid.ids.length, r.ids.length);
        while (tokAgree < maxT && refOld.ids[tokAgree] === r.ids[tokAgree] && refMid.ids[tokAgree] === r.ids[tokAgree]) tokAgree++;
        const maxWordIdx = spans.length - 1 - guardWords;
        let newEnd = committedIds.length;
        for (let w = 0; w <= maxWordIdx; w++) {
          if (spans[w].endIdx <= tokAgree) {
            if (/[.!?]$/.test(spans[w].text) && w === maxWordIdx) break;
            newEnd = spans[w].endIdx;
          } else break;
        }
        if (newEnd > committedIds.length) {
          let ok = true;
          for (let k = 0; k < committedIds.length; k++) if (r.ids[k] !== committedIds[k]) { ok = false; break; }
          if (ok) { committedIds = r.ids.slice(0, newEnd); if (fc === null) fc = tMs + r.totalMs; }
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
  console.log(`${label.padEnd(34)} | WER=${(ed/totW*100).toFixed(2)}% (${ed}/${totW} c=${(edC/wC*100).toFixed(2)}% o=${(edO/wO*100).toFixed(2)}%) | pass=${(totMs/totP).toFixed(1).padStart(4)}ms max=${maxMs.toFixed(1).padStart(4)}ms miss=${rtMisses} | comp=${totMs.toFixed(0).padStart(5)}ms (${(totMs/(totalAudioS*1000)*100).toFixed(1)}%) | 1stP=${(fpSum/clips.length).toFixed(0).padStart(4)}ms 1stC=${(fcSum/clips.length).toFixed(0).padStart(4)}ms`);
  return { label, werAll: +(ed/totW*100).toFixed(2), werClean: +(edC/wC*100).toFixed(2), werOther: +(edO/wO*100).toFixed(2), edits: ed, meanPassMs: +(totMs/totP).toFixed(1), maxPassMs: +maxMs.toFixed(1), rtMisses, totalComputeMs: +totMs.toFixed(0), cpuPct: +(totMs/(totalAudioS*1000)*100).toFixed(1), meanFirstPendingMs: +(fpSum/clips.length).toFixed(0), meanFirstCommitMs: +(fcSum/clips.length).toFixed(0) };
}

console.log('=== H5b: RECEPTIVE-FIELD-MATCHED 3-POINT IMMUTABLE STREAMING (V4 4T Hyb-B4) ===');
const res = [];
res.push(testRF({ label: 'hop=320 span=1280 g=3 pref=0', hopMs: 320, agreeSpanMs: 1280, guardWords: 3, usePrefixForce: false }));
res.push(testRF({ label: 'hop=320 span=1600 g=3 pref=0', hopMs: 320, agreeSpanMs: 1600, guardWords: 3, usePrefixForce: false }));
res.push(testRF({ label: 'hop=320 span=1920 g=3 pref=0', hopMs: 320, agreeSpanMs: 1920, guardWords: 3, usePrefixForce: false }));
res.push(testRF({ label: 'hop=250 span=1500 g=3 pref=0', hopMs: 250, agreeSpanMs: 1500, guardWords: 3, usePrefixForce: false }));
res.push(testRF({ label: 'hop=250 span=2000 g=3 pref=0', hopMs: 250, agreeSpanMs: 2000, guardWords: 3, usePrefixForce: false }));
res.push(testRF({ label: 'hop=320 span=1600 g=3 pref=1', hopMs: 320, agreeSpanMs: 1600, guardWords: 3, usePrefixForce: true }));
res.push(testRF({ label: 'hop=320 span=1920 g=4 pref=1', hopMs: 320, agreeSpanMs: 1920, guardWords: 4, usePrefixForce: true }));
await e4.close();

fs.writeFileSync('bench/streaming_rf_results.json', JSON.stringify(res, null, 2));
