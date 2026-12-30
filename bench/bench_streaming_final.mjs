import fs from 'node:fs';
import { WhistleEngine } from '../src/whistle_engine.mjs';
import { loadManifest, wordEdits } from './metrics.mjs';

const clips = loadManifest(process.cwd());
const totalAudioS = clips.reduce((s, c) => s + c.dur, 0);
const baseline = JSON.parse(fs.readFileSync('bench/baseline_results.json', 'utf8'));
const baseStr = baseline.stream_en;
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

// Strictly immutable time-gated exact-token LocalAgreement streaming!
// Once committed, tokens are NEVER overwritten (even on isFinal, where prefixIds=committedIds is enforced!).
function runFinalStream(eng, { label, hopMs, agreeSpanMs, guardWords, usePrefixForce, decodeMode, decodeOpts }) {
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
      const slice = c.pcm.subarray(0, cursor);
      const pref = (usePrefixForce || isFinal) ? committedIds : [];
      const r = (decodeMode === 'beam5')
        ? (pref.length === 0 ? eng.transcribeBeamBatched(slice, decodeOpts) : eng.transcribeHybridSpecBeam(slice, { ...decodeOpts, probThresh: 0.99, collapseMargin: 99, collapseStreak: 0, prefixIds: pref }))
        : eng.transcribeHybridSpecBeam(slice, { ...decodeOpts, prefixIds: pref });

      totP++; totMs += r.totalMs;
      if (r.totalMs > maxMs) maxMs = r.totalMs;
      if (!isFinal && r.totalMs > hopMs) rtMisses++;
      if (fp === null && r.text.trim()) fp = tMs + r.ttftMs;
      if (isFinal) { committedIds = r.ids; if (fc === null) fc = tMs + r.totalMs; break; }

      const spans = splitWordSpans(eng.tokenizer, r.ids);
      passHist.push({ tMs, spans, ids: r.ids });
      let refPass = null;
      for (let i = passHist.length - 2; i >= 0; i--) {
        if (tMs - passHist[i].tMs >= agreeSpanMs) { refPass = passHist[i]; break; }
      }
      if (refPass) {
        let tokAgree = 0;
        const maxT = Math.min(refPass.ids.length, r.ids.length);
        while (tokAgree < maxT && refPass.ids[tokAgree] === r.ids[tokAgree]) tokAgree++;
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
    const m = wordEdits(c.text, eng.tokenizer.decode(committedIds));
    ed += m.edits;
    if (c.split === 'clean') { edC += m.edits; wC += m.words; } else { edO += m.edits; wO += m.words; }
  }
  const totW = wC + wO;
  const res = {
    label, hopMs, agreeSpanMs, guardWords, usePrefixForce,
    werAll: +(ed / totW * 100).toFixed(2), werClean: +(edC / wC * 100).toFixed(2), werOther: +(edO / wO * 100).toFixed(2),
    edits: ed, words: totW, totalPasses: totP,
    meanPassMs: +(totMs / totP).toFixed(1), maxPassMs: +maxMs.toFixed(1), rtMisses,
    totalComputeMs: +totMs.toFixed(0), cpuPct: +(totMs / (totalAudioS * 1000) * 100).toFixed(1),
    meanFirstPendingMs: +(fpSum / clips.length).toFixed(0),
    meanFirstCommitMs: +(fcSum / clips.length).toFixed(0),
  };
  console.log(`${label.padEnd(36)} | WER=${res.werAll.toFixed(2)}% (${ed}/${totW} c=${res.werClean.toFixed(2)}% o=${res.werOther.toFixed(2)}%) | pass=${res.meanPassMs.toFixed(1).padStart(5)}ms max=${res.maxPassMs.toFixed(1).padStart(5)}ms miss=${rtMisses} | comp=${String(res.totalComputeMs).padStart(5)}ms (${res.cpuPct.toFixed(1).padStart(4)}%) | 1stP=${String(res.meanFirstPendingMs).padStart(4)}ms 1stC=${String(res.meanFirstCommitMs).padStart(4)}ms`);
  return res;
}

console.log(`=== FINAL STRICTLY IMMUTABLE STREAMING BENCHMARK (24 clips, ${totalAudioS.toFixed(1)}s audio) ===`);
console.log(`Baseline cactus.wasm (1s, 5-beam)    | WER=${baseStr.total_wer.toFixed(2)}% (20/475 c=${baseStr.clean_wer.toFixed(2)}% o=${baseStr.other_wer.toFixed(2)}%) | pass=${baseStr.mean_pass_ms.toFixed(1)}ms max=${baseStr.max_pass_ms.toFixed(1)}ms miss=21 | comp=${baseStr.total_compute_ms.toFixed(0)}ms (56.9%) | 1stP=${baseStr.mean_first_pending_ms}ms 1stC=${baseStr.mean_first_commit_ms}ms\n`);

const e4 = new WhistleEngine(wasmBytes, cactBytes, { threads: 4 });
await e4.startWorkers();
e4.transcribeHybridSpecBeam(clips[0].pcm, { beamSize: 5, probThresh: 0.80, collapseMargin: 2.5, collapseStreak: 3, specK: 6 });

const out = [];
out.push(runFinalStream(e4, { label: 'V4 4T Hyb-B5 hop=320 span=1280 g=2', hopMs: 320, agreeSpanMs: 1280, guardWords: 2, usePrefixForce: false, decodeMode: 'hyb', decodeOpts: { beamSize: 5, probThresh: 0.80, collapseMargin: 2.5, collapseStreak: 3, specK: 6 } }));
out.push(runFinalStream(e4, { label: 'V4 4T Hyb-B5 hop=250 span=1250 g=2', hopMs: 250, agreeSpanMs: 1250, guardWords: 2, usePrefixForce: false, decodeMode: 'hyb', decodeOpts: { beamSize: 5, probThresh: 0.80, collapseMargin: 2.5, collapseStreak: 3, specK: 6 } }));
out.push(runFinalStream(e4, { label: 'V4 4T Hyb-B5 hop=320 span= 960 g=2', hopMs: 320, agreeSpanMs: 960,  guardWords: 2, usePrefixForce: false, decodeMode: 'hyb', decodeOpts: { beamSize: 5, probThresh: 0.80, collapseMargin: 2.5, collapseStreak: 3, specK: 6 } }));
out.push(runFinalStream(e4, { label: 'V4 4T Hyb-B5 hop=500 span=1500 g=2', hopMs: 500, agreeSpanMs: 1500, guardWords: 2, usePrefixForce: false, decodeMode: 'hyb', decodeOpts: { beamSize: 5, probThresh: 0.80, collapseMargin: 2.5, collapseStreak: 3, specK: 6 } }));
out.push(runFinalStream(e4, { label: 'V4 4T Hyb-B5 hop=1000 span=1000 g=2',hopMs: 1000,agreeSpanMs: 1000, guardWords: 2, usePrefixForce: false, decodeMode: 'hyb', decodeOpts: { beamSize: 5, probThresh: 0.80, collapseMargin: 2.5, collapseStreak: 3, specK: 6 } }));
out.push(runFinalStream(e4, { label: 'V4 4T Beam5  hop=320 span=1280 g=2', hopMs: 320, agreeSpanMs: 1280, guardWords: 2, usePrefixForce: false, decodeMode: 'beam5', decodeOpts: { beamSize: 5 } }));
out.push(runFinalStream(e4, { label: 'V4 4T Beam5  hop=500 span=1000 g=2', hopMs: 500, agreeSpanMs: 1000, guardWords: 2, usePrefixForce: false, decodeMode: 'beam5', decodeOpts: { beamSize: 5 } }));
out.push(runFinalStream(e4, { label: 'V4 4T Beam5  hop=1000 span=1000 g=2',hopMs: 1000,agreeSpanMs: 1000, guardWords: 2, usePrefixForce: false, decodeMode: 'beam5', decodeOpts: { beamSize: 5 } }));
await e4.close();

// 1T fallback with winning config!
const e1 = new WhistleEngine(wasmBytes, cactBytes, { threads: 1 });
e1.transcribeHybridSpecBeam(clips[0].pcm, { beamSize: 5, probThresh: 0.80, collapseMargin: 2.5, collapseStreak: 3, specK: 6 });
out.push(runFinalStream(e1, { label: 'V4 1T Hyb-B5 hop=320 span=1280 g=2', hopMs: 320, agreeSpanMs: 1280, guardWords: 2, usePrefixForce: false, decodeMode: 'hyb', decodeOpts: { beamSize: 5, probThresh: 0.80, collapseMargin: 2.5, collapseStreak: 3, specK: 6 } }));
out.push(runFinalStream(e1, { label: 'V4 1T Hyb-B5 hop=1000 span=1000 g=2',hopMs: 1000,agreeSpanMs: 1000, guardWords: 2, usePrefixForce: false, decodeMode: 'hyb', decodeOpts: { beamSize: 5, probThresh: 0.80, collapseMargin: 2.5, collapseStreak: 3, specK: 6 } }));
await e1.close();

fs.writeFileSync('bench/streaming_final_results.json', JSON.stringify(out, null, 2));
console.log('\nSaved bench/streaming_final_results.json');
