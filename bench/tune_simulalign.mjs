import fs from 'node:fs';
import { WhistleEngine } from '../src/whistle_engine.mjs';
import { loadManifest, wordEdits, normalizeText } from './metrics.mjs';

const clips = loadManifest(process.cwd());
const totalAudioS = clips.reduce((s, c) => s + c.dur, 0);
const wasmBytes = fs.readFileSync('build/whistle.wasm');
const cactBytes = fs.readFileSync('baseline/whistle.cact');

const e4 = new WhistleEngine(wasmBytes, cactBytes, { threads: 4 });
await e4.startWorkers();
const HYB_B4 = { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 };

function splitWordSpans(tokenizer, ids, tokenFrames = null) {
  const spans = [];
  let curStart = 0;
  for (let i = 0; i < ids.length; i++) {
    const p = tokenizer.pieces[ids[i]] || '';
    if (i > curStart && (p.startsWith('▁') || p.startsWith(' '))) {
      const text = tokenizer.decode(ids.slice(curStart, i)).trim();
      if (text) {
        let startFr = Infinity, endFr = -Infinity;
        if (tokenFrames) {
          for (let k = curStart; k < i; k++) {
            const f = tokenFrames[k] ?? 0;
            if (f < startFr) startFr = f;
            if (f > endFr) endFr = f;
          }
        }
        spans.push({ text, startIdx: curStart, endIdx: i, startFr, endFr });
      }
      curStart = i;
    }
  }
  if (curStart < ids.length) {
    const text = tokenizer.decode(ids.slice(curStart)).trim();
    if (text) {
      let startFr = Infinity, endFr = -Infinity;
      if (tokenFrames) {
        for (let k = curStart; k < ids.length; k++) {
          const f = tokenFrames[k] ?? 0;
          if (f < startFr) startFr = f;
          if (f > endFr) endFr = f;
        }
      }
      spans.push({ text, startIdx: curStart, endIdx: ids.length, startFr, endFr });
    }
  }
  return spans;
}

// Oracle word acoustic end times via full-clip L4H4 alignment
e4.transcribeHybridSpecBeam(clips[0].pcm, { ...HYB_B4, wantAlignment: true });
const oracleAlign = clips.map((c) => {
  const r = e4.transcribeHybridSpecBeam(c.pcm, { ...HYB_B4, wantAlignment: true, alignHeads: [[4, 4]] });
  const spans = splitWordSpans(e4.tokenizer, r.ids, r.tokenFrames);
  const normWords = [];
  for (const sp of spans) {
    for (const w of normalizeText(sp.text).split(' ').filter(Boolean)) {
      normWords.push({ word: w, endMs: (sp.endFr + 1) * 80 });
    }
  }
  return normWords;
});

// Unified SimulAlign v2:
//   Commit word w when ALL of:
//     1. Acoustic right-context (AlignAtt via L4H4): (T_enc - 1 - w.endFr) >= effLag
//        where effLag = lagFrames + (wordsAfter < tailGuardWords ? tailPadFrames : 0)
//     2. Hypothesis stability (LocalAgreement span): tokens <= w.endIdx match refPass (>= agreeSpanMs ago)
//     3. Utterance mel-norm warmup: tMs >= minStartMs (only for the very first commit)
function evalSimulAlignV2(eng, cfg) {
  const {
    label,
    hopMs = 250,
    lagFrames = 8,
    agreeSpanMs = 500,
    tailGuardWords = 1,
    tailPadFrames = 6,
    minStartMs = 0,
    decodeOpts = HYB_B4,
  } = cfg;

  const hs = Math.round(16000 * hopMs / 1000);
  let totP = 0, totMs = 0, maxMs = 0, rtMisses = 0, fpSum = 0, fcSum = 0;
  let ed = 0, edC = 0, edO = 0, wC = 0, wO = 0;
  const allLags = [], midLags = [];
  let pendShown = 0, pendErased = 0;

  for (let ci = 0; ci < clips.length; ci++) {
    const c = clips[ci];
    const N = c.pcm.length;
    let committedIds = [], commitEvents = [], passHist = [];
    let prevCommNormLen = 0, fp = null, fc = null;
    let cursor = 0;

    while (cursor < N) {
      cursor = Math.min(N, cursor + hs);
      const isFinal = cursor >= N;
      const tMs = cursor / 16;
      const slice = c.pcm.subarray(0, cursor);
      const r = eng.transcribeHybridSpecBeam(slice, {
        ...decodeOpts,
        prefixIds: committedIds,
        wantAlignment: !isFinal,
        alignHeads: [[4, 4]],
      });

      totP++; totMs += r.totalMs;
      if (r.totalMs > maxMs) maxMs = r.totalMs;
      if (!isFinal && r.totalMs > hopMs) rtMisses++;
      if (fp === null && r.text.trim()) fp = tMs + r.ttftMs;

      if (isFinal) {
        const addedWords = normalizeText(eng.tokenizer.decode(r.ids.slice(committedIds.length))).split(' ').filter(Boolean);
        for (const w of addedWords) commitEvents.push({ word: w, commitTimeMs: tMs + r.totalMs, isFinalFlush: true });
        committedIds = r.ids;
        if (fc === null) fc = tMs + r.totalMs;
        break;
      }

      const curWords = normalizeText(r.text).split(' ').filter(Boolean);
      if (passHist.length >= 1) {
        const prevWords = passHist[passHist.length - 1].normWords;
        const pTail = prevWords.slice(prevCommNormLen);
        const cTail = curWords.slice(prevCommNormLen);
        if (pTail.length > 0) {
          let lcp = 0;
          while (lcp < pTail.length && lcp < cTail.length && pTail[lcp] === cTail[lcp]) lcp++;
          pendShown += pTail.length;
          pendErased += (pTail.length - lcp);
        }
      }

      const spans = splitWordSpans(eng.tokenizer, r.ids, r.tokenFrames);
      passHist.push({ tMs, ids: r.ids, normWords: curWords });

      if (tMs >= minStartMs || committedIds.length > 0) {
        let agreeLimit = r.ids.length;
        if (agreeSpanMs > 0) {
          let refPass = null;
          for (let i = passHist.length - 2; i >= 0; i--) {
            if (tMs - passHist[i].tMs >= agreeSpanMs) { refPass = passHist[i]; break; }
          }
          if (!refPass) {
            agreeLimit = committedIds.length;
          } else {
            let k = 0;
            const maxT = Math.min(refPass.ids.length, r.ids.length);
            while (k < maxT && refPass.ids[k] === r.ids[k]) k++;
            agreeLimit = k;
          }
        }

        const T = r.enc.tEnc;
        let newCommitEnd = committedIds.length;
        for (let w = 0; w < spans.length; w++) {
          const sp = spans[w];
          if (sp.endIdx <= committedIds.length) continue;
          if (sp.endIdx > agreeLimit) break;
          const wordsAfter = spans.length - 1 - w;
          const punctExtra = (/[.!?]$/.test(sp.text) && wordsAfter === 0) ? 4 : 0;
          const effLag = lagFrames + (wordsAfter < tailGuardWords ? tailPadFrames : 0) + punctExtra;
          if ((T - 1 - sp.endFr) >= effLag) {
            newCommitEnd = sp.endIdx;
          } else {
            break;
          }
        }

        if (newCommitEnd > committedIds.length) {
          const addedWords = normalizeText(eng.tokenizer.decode(r.ids.slice(committedIds.length, newCommitEnd))).split(' ').filter(Boolean);
          for (const w of addedWords) commitEvents.push({ word: w, commitTimeMs: tMs + r.totalMs, isFinalFlush: false });
          committedIds = r.ids.slice(0, newCommitEnd);
          if (fc === null) fc = tMs + r.totalMs;
        }
      }
      prevCommNormLen = normalizeText(eng.tokenizer.decode(committedIds)).split(' ').filter(Boolean).length;
    }

    if (fp === null) fp = c.dur * 1000;
    if (fc === null) fc = c.dur * 1000;
    fpSum += fp; fcSum += fc;
    const ow = oracleAlign[ci];
    const n = Math.min(commitEvents.length, ow.length);
    for (let i = 0; i < n; i++) {
      const lag = Math.max(0, commitEvents[i].commitTimeMs - ow[i].endMs);
      allLags.push(lag);
      if (!commitEvents[i].isFinalFlush) midLags.push(lag);
    }
    const m = wordEdits(c.text, eng.tokenizer.decode(committedIds));
    ed += m.edits;
    if (c.split === 'clean') { edC += m.edits; wC += m.words; } else { edO += m.edits; wO += m.words; }
  }

  allLags.sort((a, b) => a - b);
  midLags.sort((a, b) => a - b);
  const meanLag = allLags.reduce((a, b) => a + b, 0) / allLags.length;
  const p90Lag = allLags[Math.floor(allLags.length * 0.90)];
  const meanMidLag = midLags.length ? midLags.reduce((a, b) => a + b, 0) / midLags.length : 0;
  const flickerPct = pendShown > 0 ? (pendErased / pendShown) * 100 : 0;
  const totW = wC + wO;
  const res = {
    label, hopMs, lagFrames, lagMs: lagFrames * 80, agreeSpanMs, tailGuardWords, tailPadFrames, minStartMs,
    werAll: +(ed / totW * 100).toFixed(2), werClean: +(edC / wC * 100).toFixed(2), werOther: +(edO / wO * 100).toFixed(2),
    edits: ed, words: totW,
    meanWordLagMs: +meanLag.toFixed(0), midWordLagMs: +meanMidLag.toFixed(0), p90WordLagMs: +p90Lag.toFixed(0),
    meanFirstPendingMs: +(fpSum / clips.length).toFixed(0), meanFirstCommitMs: +(fcSum / clips.length).toFixed(0),
    flickerPct: +flickerPct.toFixed(1),
    meanPassMs: +(totMs / totP).toFixed(1), maxPassMs: +maxMs.toFixed(1), rtMisses,
    cpuPct: +(totMs / (totalAudioS * 1000) * 100).toFixed(1),
  };
  console.log(
    `${label.padEnd(44)} | WER=${res.werAll.toFixed(2)}% (${String(ed).padStart(2)}/${totW} c=${res.werClean.toFixed(2)}% o=${res.werOther.toFixed(2)}%) | Lag=${String(res.meanWordLagMs).padStart(4)}ms (mid=${String(res.midWordLagMs).padStart(4)} p90=${String(res.p90WordLagMs).padStart(4)}) | 1stP=${String(res.meanFirstPendingMs).padStart(4)} 1stC=${String(res.meanFirstCommitMs).padStart(4)} | Flk=${res.flickerPct.toFixed(1).padStart(4)}% | pass=${res.meanPassMs.toFixed(1)}/${res.maxPassMs.toFixed(1)}ms`
  );
  return res;
}

console.log('=== SIMULALIGN V2 PARETO FRONTIER TUNING (24 clips, 158.1s, 475 words, STRICTLY IMMUTABLE) ===\n');
const configs = [
  // Ultra-fast / Low-latency regime (~500-850 ms lag)
  { label: 'SA2 f= 5 span= 250 tg=1 pad=6 start=1000', lagFrames: 5,  agreeSpanMs: 250,  tailGuardWords: 1, tailPadFrames: 6, minStartMs: 1000 },
  { label: 'SA2 f= 6 span= 250 tg=1 pad=6 start=1250', lagFrames: 6,  agreeSpanMs: 250,  tailGuardWords: 1, tailPadFrames: 6, minStartMs: 1250 },
  { label: 'SA2 f= 6 span= 500 tg=1 pad=6 start=1250', lagFrames: 6,  agreeSpanMs: 500,  tailGuardWords: 1, tailPadFrames: 6, minStartMs: 1250 },
  { label: 'SA2 f= 8 span= 500 tg=1 pad=6 start=1250', lagFrames: 8,  agreeSpanMs: 500,  tailGuardWords: 1, tailPadFrames: 6, minStartMs: 1250 },
  // Balanced sweet-spot regime (~850-1200 ms lag)
  { label: 'SA2 f= 8 span= 750 tg=1 pad=6 start=1500', lagFrames: 8,  agreeSpanMs: 750,  tailGuardWords: 1, tailPadFrames: 6, minStartMs: 1500 },
  { label: 'SA2 f=10 span= 500 tg=1 pad=6 start=1500', lagFrames: 10, agreeSpanMs: 500,  tailGuardWords: 1, tailPadFrames: 6, minStartMs: 1500 },
  { label: 'SA2 f=10 span= 750 tg=1 pad=6 start=1500', lagFrames: 10, agreeSpanMs: 750,  tailGuardWords: 1, tailPadFrames: 6, minStartMs: 1500 },
  { label: 'SA2 f=10 span= 750 tg=2 pad=6 start=1500', lagFrames: 10, agreeSpanMs: 750,  tailGuardWords: 2, tailPadFrames: 6, minStartMs: 1500 },
  { label: 'SA2 f=12 span= 750 tg=1 pad=6 start=1500', lagFrames: 12, agreeSpanMs: 750,  tailGuardWords: 1, tailPadFrames: 6, minStartMs: 1500 },
  { label: 'SA2 f=12 span= 750 tg=2 pad=6 start=1500', lagFrames: 12, agreeSpanMs: 750,  tailGuardWords: 2, tailPadFrames: 6, minStartMs: 1500 },
  // High-accuracy regime (~1200-1600 ms lag -> targeting <= 4.21% WER!)
  { label: 'SA2 f=12 span=1000 tg=2 pad=6 start=1500', lagFrames: 12, agreeSpanMs: 1000, tailGuardWords: 2, tailPadFrames: 6, minStartMs: 1500 },
  { label: 'SA2 f=14 span=1000 tg=2 pad=6 start=1500', lagFrames: 14, agreeSpanMs: 1000, tailGuardWords: 2, tailPadFrames: 6, minStartMs: 1500 },
  { label: 'SA2 f=16 span=1000 tg=2 pad=6 start=1500', lagFrames: 16, agreeSpanMs: 1000, tailGuardWords: 2, tailPadFrames: 6, minStartMs: 1500 },
  { label: 'SA2 f=16 span=1000 tg=2 pad=8 start=1750', lagFrames: 16, agreeSpanMs: 1000, tailGuardWords: 2, tailPadFrames: 8, minStartMs: 1750 },
  { label: 'SA2 f=18 span=1000 tg=2 pad=8 start=1750', lagFrames: 18, agreeSpanMs: 1000, tailGuardWords: 2, tailPadFrames: 8, minStartMs: 1750 },
];

const out = [];
for (const c of configs) out.push(evalSimulAlignV2(e4, c));
await e4.close();

fs.writeFileSync('bench/simulalign_v2_results.json', JSON.stringify(out, null, 2));
console.log('\nSaved bench/simulalign_v2_results.json');
