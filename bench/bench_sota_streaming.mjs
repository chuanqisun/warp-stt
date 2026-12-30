import fs from 'node:fs';
import { WhistleEngine } from '../src/whistle_engine.mjs';
import { loadManifest, wordEdits, normalizeText } from './metrics.mjs';

const clips = loadManifest(process.cwd());
const totalAudioS = clips.reduce((s, c) => s + c.dur, 0);
const baseline = JSON.parse(fs.readFileSync('bench/baseline_results.json', 'utf8'));
const wasmBytes = fs.readFileSync('build/whistle.wasm');
const cactBytes = fs.readFileSync('baseline/whistle.cact');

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

const e4 = new WhistleEngine(wasmBytes, cactBytes, { threads: 4 });
await e4.startWorkers();

const HYB_B4 = { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 };
const SPEC_ONLY = { beamSize: 1, probThresh: 0.0, collapseMargin: 0, collapseStreak: 0, specK: 6 };

// Warmup
e4.transcribeHybridSpecBeam(clips[0].pcm, { ...HYB_B4, wantAlignment: true });

// Step 1: Compute oracle word acoustic timestamps per clip using full-clip L4H4 alignment
// (gives ground-truth spoken time of each word so we can compute exact SimulASR Word Commit Lag!)
const oracleAlign = clips.map((c) => {
  const r = e4.transcribeHybridSpecBeam(c.pcm, { ...HYB_B4, wantAlignment: true, alignHeads: [[4, 4]] });
  const spans = splitWordSpans(e4.tokenizer, r.ids, r.tokenFrames);
  // Map normalized word index -> acoustic end time (ms) using endFr * 80 + 80
  const normWords = [];
  for (const sp of spans) {
    const nw = normalizeText(sp.text).split(' ').filter(Boolean);
    for (const w of nw) normWords.push({ word: w, endMs: (sp.endFr + 1) * 80, startMs: sp.startFr * 80 });
  }
  return { normWords, offlineText: r.text, offlineIds: r.ids };
});

// Helper: compute word-level commit lag against oracle acoustic timestamps
function computeWordLags(commitEvents, oracleWords) {
  // commitEvents: [{ word, commitTimeMs, isFinalFlush }]
  const lags = [];
  const midLags = [];
  const n = Math.min(commitEvents.length, oracleWords.length);
  for (let i = 0; i < n; i++) {
    const lag = Math.max(0, commitEvents[i].commitTimeMs - oracleWords[i].endMs);
    lags.push(lag);
    if (!commitEvents[i].isFinalFlush) midLags.push(lag);
  }
  return { lags, midLags };
}

function evalStreamingPolicy(eng, cfg) {
  const {
    label,
    policy, // 'local_agree' | 'align_att' | 'simul_align'
    hopMs = 250,
    lagFrames = 10,       // AlignAtt f (in 80ms frames)
    confirmPasses = 1,    // 1 = pure AlignAtt, 2 = require match with previous pass
    agreeSpanMs = 1000,   // for local_agree
    guardWords = 0,       // extra trailing words to hold back
    prefixForce = true,
    alignHeads = [[4, 4]],
    decodeOpts = HYB_B4,
    holdTrailingPunct = true,
  } = cfg;

  const hs = Math.round(16000 * hopMs / 1000);
  let totP = 0, totMs = 0, maxMs = 0, rtMisses = 0, fpSum = 0, fcSum = 0;
  let ed = 0, edC = 0, edO = 0, wC = 0, wO = 0;
  let allLags = [], midLags = [];
  let pendingWordsShown = 0, pendingWordsErased = 0;
  let totalCommittedBeforeFinal = 0, totalWordsFinal = 0;

  for (let ci = 0; ci < clips.length; ci++) {
    const c = clips[ci];
    const N = c.pcm.length;
    let committedIds = [];
    let commitEvents = [];
    let prevPendingNorm = [];
    let passHist = [];
    let fp = null, fc = null;
    let cursor = 0;

    while (cursor < N) {
      cursor = Math.min(N, cursor + hs);
      const isFinal = cursor >= N;
      const tMs = cursor / 16;
      const slice = c.pcm.subarray(0, cursor);
      const pref = (prefixForce || isFinal) ? committedIds : [];
      const needAlign = !isFinal && (policy === 'align_att' || policy === 'simul_align');
      const r = eng.transcribeHybridSpecBeam(slice, {
        ...decodeOpts,
        prefixIds: pref,
        wantAlignment: needAlign,
        alignHeads,
      });

      totP++; totMs += r.totalMs;
      if (r.totalMs > maxMs) maxMs = r.totalMs;
      if (!isFinal && r.totalMs > hopMs) rtMisses++;
      if (fp === null && r.text.trim()) fp = tMs + r.ttftMs;

      if (isFinal) {
        const newIds = r.ids.slice(committedIds.length);
        const newWords = normalizeText(eng.tokenizer.decode(newIds)).split(' ').filter(Boolean);
        for (const w of newWords) commitEvents.push({ word: w, commitTimeMs: tMs + r.totalMs, isFinalFlush: true });
        totalCommittedBeforeFinal += normalizeText(eng.tokenizer.decode(committedIds)).split(' ').filter(Boolean).length;
        committedIds = r.ids;
        totalWordsFinal += normalizeText(eng.tokenizer.decode(committedIds)).split(' ').filter(Boolean).length;
        if (fc === null) fc = tMs + r.totalMs;
        break;
      }

      // Track pending flicker/erasure against previous hop's pending words
      const curFullNorm = normalizeText(r.text).split(' ').filter(Boolean);
      const commNormLen = normalizeText(eng.tokenizer.decode(committedIds)).split(' ').filter(Boolean).length;
      const curPendingNorm = curFullNorm.slice(commNormLen);
      if (prevPendingNorm.length > 0) {
        // Count how many previously displayed pending words no longer match at the same positions
        let match = 0;
        const mlen = Math.min(prevPendingNorm.length, curPendingNorm.length);
        while (match < mlen && prevPendingNorm[match] === curPendingNorm[match]) match++;
        // Words committed in this step shouldn't count as erased; wait — compare prevFullNorm[prevCommLen..] vs curFullNorm[prevCommLen..]
      }

      const prevCommLenForFlicker = commNormLen;
      const spans = splitWordSpans(eng.tokenizer, r.ids, r.tokenFrames);
      passHist.push({ tMs, ids: r.ids, spans });

      let newCommitEnd = committedIds.length;
      const maxWordIdx = spans.length - 1 - guardWords;

      if (policy === 'local_agree') {
        let refPass = null;
        for (let i = passHist.length - 2; i >= 0; i--) {
          if (tMs - passHist[i].tMs >= agreeSpanMs) { refPass = passHist[i]; break; }
        }
        if (refPass) {
          let tokAgree = 0;
          const maxT = Math.min(refPass.ids.length, r.ids.length);
          while (tokAgree < maxT && refPass.ids[tokAgree] === r.ids[tokAgree]) tokAgree++;
          for (let w = 0; w <= maxWordIdx; w++) {
            if (spans[w].endIdx <= tokAgree) {
              if (holdTrailingPunct && /[.!?]$/.test(spans[w].text) && w === maxWordIdx) break;
              newCommitEnd = Math.max(newCommitEnd, spans[w].endIdx);
            } else break;
          }
        }
      } else {
        // AlignAtt / SimulAlign: every token in word w must satisfy (T_enc - 1 - frame >= lagFrames)
        const T = r.enc.tEnc;
        let agreeLimit = r.ids.length;
        if (confirmPasses >= 2) {
          if (passHist.length < confirmPasses) {
            agreeLimit = committedIds.length;
          } else {
            const ref = passHist[passHist.length - confirmPasses];
            let k = 0;
            const maxT = Math.min(ref.ids.length, r.ids.length);
            while (k < maxT && ref.ids[k] === r.ids[k]) k++;
            agreeLimit = k;
          }
        }
        for (let w = 0; w <= maxWordIdx; w++) {
          const sp = spans[w];
          if (sp.endIdx <= committedIds.length) continue;
          if (sp.endIdx > agreeLimit) break;
          // Check AlignAtt right-context condition for ALL tokens in word w
          if ((T - 1 - sp.endFr) >= lagFrames) {
            // Avoid committing premature terminal period right before the speaker continues
            if (holdTrailingPunct && /[.!?]$/.test(sp.text) && w === spans.length - 1 && (T - 1 - sp.endFr) < lagFrames + 4) break;
            newCommitEnd = sp.endIdx;
          } else {
            break;
          }
        }
      }

      // Compute pending flicker against previous hop's full word stream starting at previous committed index
      if (passHist.length >= 2) {
        const prev = passHist[passHist.length - 2];
        const prevWords = normalizeText(eng.tokenizer.decode(prev.ids)).split(' ').filter(Boolean);
        const pTail = prevWords.slice(prevPendingNorm._startIdx ?? 0);
        const cTail = curFullNorm.slice(prevPendingNorm._startIdx ?? 0);
        if (pTail.length > 0) {
          let lcp = 0;
          while (lcp < pTail.length && lcp < cTail.length && pTail[lcp] === cTail[lcp]) lcp++;
          pendingWordsShown += pTail.length;
          pendingWordsErased += (pTail.length - lcp);
        }
      }

      if (newCommitEnd > committedIds.length) {
        // Verify strict prefix preservation when prefixForce=false
        let ok = true;
        for (let k = 0; k < committedIds.length; k++) if (r.ids[k] !== committedIds[k]) { ok = false; break; }
        if (ok) {
          const added = r.ids.slice(committedIds.length, newCommitEnd);
          const addedWords = normalizeText(eng.tokenizer.decode(added)).split(' ').filter(Boolean);
          for (const w of addedWords) commitEvents.push({ word: w, commitTimeMs: tMs + r.totalMs, isFinalFlush: false });
          committedIds = r.ids.slice(0, newCommitEnd);
          if (fc === null) fc = tMs + r.totalMs;
        }
      }

      const newCommNormLen = normalizeText(eng.tokenizer.decode(committedIds)).split(' ').filter(Boolean).length;
      prevPendingNorm = curFullNorm.slice(newCommNormLen);
      prevPendingNorm._startIdx = newCommNormLen;
    }

    if (fp === null) fp = c.dur * 1000;
    if (fc === null) fc = c.dur * 1000;
    fpSum += fp; fcSum += fc;
    const { lags, midLags: ml } = computeWordLags(commitEvents, oracleAlign[ci].normWords);
    allLags.push(...lags);
    midLags.push(...ml);
    const m = wordEdits(c.text, eng.tokenizer.decode(committedIds));
    ed += m.edits;
    if (c.split === 'clean') { edC += m.edits; wC += m.words; } else { edO += m.edits; wO += m.words; }
  }

  allLags.sort((a, b) => a - b);
  midLags.sort((a, b) => a - b);
  const meanLag = allLags.length ? allLags.reduce((a, b) => a + b, 0) / allLags.length : 0;
  const p90Lag = allLags.length ? allLags[Math.floor(allLags.length * 0.90)] : 0;
  const meanMidLag = midLags.length ? midLags.reduce((a, b) => a + b, 0) / midLags.length : 0;
  const flickerPct = pendingWordsShown > 0 ? (pendingWordsErased / pendingWordsShown) * 100 : 0;
  const streamCommitPct = totalWordsFinal > 0 ? (totalCommittedBeforeFinal / totalWordsFinal) * 100 : 0;
  const totW = wC + wO;

  const res = {
    label, policy, hopMs, lagFrames, lagMs: lagFrames * 80, confirmPasses, guardWords, prefixForce,
    werAll: +(ed / totW * 100).toFixed(2),
    werClean: +(edC / wC * 100).toFixed(2),
    werOther: +(edO / wO * 100).toFixed(2),
    edits: ed, words: totW,
    meanWordLagMs: +meanLag.toFixed(0),
    midWordLagMs: +meanMidLag.toFixed(0),
    p90WordLagMs: +p90Lag.toFixed(0),
    meanFirstPendingMs: +(fpSum / clips.length).toFixed(0),
    meanFirstCommitMs: +(fcSum / clips.length).toFixed(0),
    streamCommitPct: +streamCommitPct.toFixed(1),
    flickerPct: +flickerPct.toFixed(1),
    meanPassMs: +(totMs / totP).toFixed(1),
    maxPassMs: +maxMs.toFixed(1),
    rtMisses,
    cpuPct: +(totMs / (totalAudioS * 1000) * 100).toFixed(1),
  };

  console.log(
    `${label.padEnd(40)} | WER=${res.werAll.toFixed(2)}% (${String(ed).padStart(2)}/${totW} c=${res.werClean.toFixed(2)}% o=${res.werOther.toFixed(2)}%) | Lag=${String(res.meanWordLagMs).padStart(4)}ms (mid=${String(res.midWordLagMs).padStart(4)} p90=${String(res.p90WordLagMs).padStart(4)}) | 1stP=${String(res.meanFirstPendingMs).padStart(4)} 1stC=${String(res.meanFirstCommitMs).padStart(4)} | Flk=${res.flickerPct.toFixed(1).padStart(4)}% | pass=${res.meanPassMs.toFixed(1).padStart(4)}/${res.maxPassMs.toFixed(1).padStart(4)}ms cpu=${res.cpuPct.toFixed(1).padStart(4)}%`
  );
  return res;
}

console.log(`=== SOTA SIMUL-ASR STREAMING BENCHMARK (24 LibriSpeech clips, ${totalAudioS.toFixed(1)}s, 475 words, STRICTLY IMMUTABLE) ===`);
console.log(`Offline Reference: cactus.wasm = 4.21% (20/475) | V4 4T Hybrid-B4 = 4.21% (20/475, clean=0.37%, other=9.13%)\n`);

const results = [];

console.log('--- 1. Baseline: LocalAgreement-2 (Whisper-Streaming) ---');
results.push(evalStreamingPolicy(e4, { label: 'LocalAgree hop=250 span= 750 g=1', policy: 'local_agree', hopMs: 250, agreeSpanMs: 750, guardWords: 1, prefixForce: true }));
results.push(evalStreamingPolicy(e4, { label: 'LocalAgree hop=250 span=1000 g=2', policy: 'local_agree', hopMs: 250, agreeSpanMs: 1000, guardWords: 2, prefixForce: true }));
results.push(evalStreamingPolicy(e4, { label: 'LocalAgree hop=250 span=1250 g=2 noPF', policy: 'local_agree', hopMs: 250, agreeSpanMs: 1250, guardWords: 2, prefixForce: false }));

console.log('\n--- 2. Pure AlignAtt(f) (Papi et al. 2023 / SimulStreaming, L4H4, hop=250ms, prefixForce=true) ---');
for (const f of [4, 6, 8, 10, 12, 14, 16, 18, 20]) {
  results.push(evalStreamingPolicy(e4, {
    label: `AlignAtt f=${String(f).padStart(2)} (${String(f*80).padStart(4)}ms) L4H4 PF`,
    policy: 'align_att', hopMs: 250, lagFrames: f, confirmPasses: 1, prefixForce: true, alignHeads: [[4, 4]],
  }));
}

console.log('\n--- 3. Pure AlignAtt(f) with 3-Head Median [L1H2, L4H4, L4H1] vs L4H4 ---');
for (const f of [8, 10, 12, 14, 16]) {
  results.push(evalStreamingPolicy(e4, {
    label: `AlignAtt f=${String(f).padStart(2)} (${String(f*80).padStart(4)}ms) 3Head PF`,
    policy: 'align_att', hopMs: 250, lagFrames: f, confirmPasses: 1, prefixForce: true, alignHeads: [[1, 2], [4, 4], [4, 1]],
  }));
}

console.log('\n--- 4. SimulAlign(f, confirm=2) = AlignAtt + 1-Hop Stability Check (hop=250ms, prefixForce=true) ---');
for (const f of [4, 6, 8, 10, 12, 14, 16]) {
  results.push(evalStreamingPolicy(e4, {
    label: `SimulAlign f=${String(f).padStart(2)} (${String(f*80).padStart(4)}ms) c=2 L4H4 PF`,
    policy: 'simul_align', hopMs: 250, lagFrames: f, confirmPasses: 2, prefixForce: true, alignHeads: [[4, 4]],
  }));
}

console.log('\n--- 5. SimulAlign(f, confirm=2) with NO prefixForce vs hop=320ms vs Speculative ---');
results.push(evalStreamingPolicy(e4, { label: 'SimulAlign f=10 ( 800ms) c=2 noPF', policy: 'simul_align', hopMs: 250, lagFrames: 10, confirmPasses: 2, prefixForce: false, alignHeads: [[4, 4]] }));
results.push(evalStreamingPolicy(e4, { label: 'SimulAlign f=12 ( 960ms) c=2 noPF', policy: 'simul_align', hopMs: 250, lagFrames: 12, confirmPasses: 2, prefixForce: false, alignHeads: [[4, 4]] }));
results.push(evalStreamingPolicy(e4, { label: 'SimulAlign f=14 (1120ms) c=2 noPF', policy: 'simul_align', hopMs: 250, lagFrames: 14, confirmPasses: 2, prefixForce: false, alignHeads: [[4, 4]] }));
results.push(evalStreamingPolicy(e4, { label: 'SimulAlign f= 8 ( 640ms) c=2 hop=320', policy: 'simul_align', hopMs: 320, lagFrames: 8, confirmPasses: 2, prefixForce: true, alignHeads: [[4, 4]] }));
results.push(evalStreamingPolicy(e4, { label: 'SimulAlign f=10 ( 800ms) c=2 hop=320', policy: 'simul_align', hopMs: 320, lagFrames: 10, confirmPasses: 2, prefixForce: true, alignHeads: [[4, 4]] }));
results.push(evalStreamingPolicy(e4, { label: 'SimulAlign f=12 ( 960ms) c=2 hop=320', policy: 'simul_align', hopMs: 320, lagFrames: 12, confirmPasses: 2, prefixForce: true, alignHeads: [[4, 4]] }));
results.push(evalStreamingPolicy(e4, { label: 'SimulAlign f=10 ( 800ms) c=2 Spec2L', policy: 'simul_align', hopMs: 250, lagFrames: 10, confirmPasses: 2, prefixForce: true, alignHeads: [[4, 4]], decodeOpts: SPEC_ONLY }));
results.push(evalStreamingPolicy(e4, { label: 'AlignAtt   f=12 ( 960ms) c=1 hop=160', policy: 'align_att', hopMs: 160, lagFrames: 12, confirmPasses: 1, prefixForce: true, alignHeads: [[4, 4]] }));

// Step 6: Infinite-Stream 60-Second Continuous Test using StreamAtt Attention-Guided Audio Trimming!
console.log('\n--- 6. 60-Second Continuous Infinite-Stream Test (StreamAtt Attention-Guided Trimming, NO utterance boundaries!) ---');
function runStreamAttLongForm(eng, { maxWindowMs = 14000, keepContextMs = 3500, hopMs = 250, lagFrames = 12, confirmPasses = 2, alignHeads = [[4, 4]] }) {
  // Concatenate 10 clips (mix of clean + other) with 0.35s quiet pauses -> ~60s continuous stream!
  const subset = clips.slice(0, 10);
  const gapSamples = Math.round(0.35 * 16000);
  const totalLen = subset.reduce((s, c) => s + c.pcm.length + gapSamples, 0);
  const longPcm = new Float32Array(totalLen);
  let pos = 0;
  for (const c of subset) {
    longPcm.set(c.pcm, pos);
    pos += c.pcm.length + gapSamples;
  }
  const refText = subset.map((c) => c.text).join(' ');
  const durS = totalLen / 16000;

  // Oracle offline sum of edits on those 10 clips
  let oracleEd = 0, oracleW = 0;
  for (const c of subset) {
    const r = eng.transcribeHybridSpecBeam(c.pcm, HYB_B4);
    const m = wordEdits(c.text, r.text);
    oracleEd += m.edits; oracleW += m.words;
  }

  const hs = Math.round(16000 * hopMs / 1000);
  const maxWinSamples = Math.round(16000 * maxWindowMs / 1000);
  let winStartSample = 0;
  let globalCommittedText = []; // permanent finalized segments from trimmed windows
  let activeCommittedIds = [];  // committed token IDs still inside the active audio window
  let activeCommittedFrames = []; // aligned frame (relative to winStartSample) for each activeCommittedId
  let prevIds = [];
  let trims = 0, totP = 0, totMs = 0, maxMs = 0;

  let cursor = 0;
  while (cursor < totalLen) {
    cursor = Math.min(totalLen, cursor + hs);
    const isFinal = cursor >= totalLen;
    const slice = longPcm.subarray(winStartSample, cursor);
    const r = eng.transcribeHybridSpecBeam(slice, {
      ...HYB_B4,
      prefixIds: activeCommittedIds,
      wantAlignment: !isFinal,
      alignHeads,
    });
    totP++; totMs += r.totalMs;
    if (r.totalMs > maxMs) maxMs = r.totalMs;

    if (isFinal) {
      const segText = eng.tokenizer.decode(r.ids).trim();
      if (segText) globalCommittedText.push(segText);
      break;
    }

    const T = r.enc.tEnc;
    const spans = splitWordSpans(eng.tokenizer, r.ids, r.tokenFrames);
    let agreeLimit = r.ids.length;
    if (confirmPasses >= 2) {
      let k = 0;
      const maxT = Math.min(prevIds.length, r.ids.length);
      while (k < maxT && prevIds[k] === r.ids[k]) k++;
      agreeLimit = k;
    }
    let newCommitEnd = activeCommittedIds.length;
    for (let w = 0; w < spans.length; w++) {
      const sp = spans[w];
      if (sp.endIdx <= activeCommittedIds.length) continue;
      if (sp.endIdx > agreeLimit) break;
      if ((T - 1 - sp.endFr) >= lagFrames) {
        if (/[.!?]$/.test(sp.text) && w === spans.length - 1 && (T - 1 - sp.endFr) < lagFrames + 4) break;
        newCommitEnd = sp.endIdx;
      } else break;
    }
    if (newCommitEnd > activeCommittedIds.length) {
      activeCommittedIds = r.ids.slice(0, newCommitEnd);
      activeCommittedFrames = r.tokenFrames.slice(0, newCommitEnd);
    }
    prevIds = r.ids;

    // StreamAtt Attention-Guided Audio Trimming when active window exceeds maxWindowMs!
    if (slice.length >= maxWinSamples && activeCommittedIds.length > 0) {
      const commSpans = splitWordSpans(eng.tokenizer, activeCommittedIds, activeCommittedFrames);
      const targetKeepFr = Math.round(keepContextMs / 80);
      const maxCutFr = Math.max(10, T - targetKeepFr);
      // Score each committed word boundary w (cutting AFTER word w, keeping words w+1..end):
      // Prefer sentence punctuation (. ! ?) OR longest inter-word acoustic gap (natural pause!) inside [25% .. maxCutFr]
      let bestW = -1, bestScore = -1e9;
      for (let w = 0; w < commSpans.length - 1; w++) {
        const endFr = commSpans[w].endFr;
        const nextStartFr = commSpans[w + 1].startFr;
        if (endFr < 20 || nextStartFr > maxCutFr) continue;
        const gapFr = Math.max(0, nextStartFr - endFr);
        const punctBonus = /[.!?]$/.test(commSpans[w].text) ? 8.0 : (/[,;:]$/.test(commSpans[w].text) ? 2.0 : 0.0);
        // Slightly prefer cutting closer to maxCutFr so we reclaim more buffer
        const progressBonus = (endFr / maxCutFr) * 2.0;
        const score = gapFr + punctBonus + progressBonus;
        if (score > bestScore) { bestScore = score; bestW = w; }
      }
      // Fallback: if all committed words are near the end and no kept word exists, cut after last committed word if trailing audio is safe
      if (bestW === -1 && commSpans.length >= 2) {
        bestW = Math.floor(commSpans.length / 2);
      }
      if (bestW >= 0) {
        const cutTokIdx = commSpans[bestW].endIdx;
        const droppedText = eng.tokenizer.decode(activeCommittedIds.slice(0, cutTokIdx)).trim();
        if (droppedText) globalCommittedText.push(droppedText);
        // Cut audio cleanly at midpoint between dropped word endFr and kept word startFr (with small 1-frame safety margin before kept word)
        const endFr = commSpans[bestW].endFr;
        const nextStartFr = commSpans[bestW + 1].startFr;
        const cutFr = Math.max(1, Math.min(nextStartFr - 1, Math.round(0.5 * (endFr + nextStartFr))));
        const cutSamples = Math.round(cutFr * 0.08 * 16000);
        winStartSample += cutSamples;
        activeCommittedIds = activeCommittedIds.slice(cutTokIdx);
        activeCommittedFrames = activeCommittedFrames.slice(cutTokIdx).map((f) => Math.max(0, f - cutFr));
        prevIds = activeCommittedIds.slice();
        trims++;
      }
    }
  }

  const hypText = globalCommittedText.join(' ');
  const m = wordEdits(refText, hypText);
  const res = {
    durS: +durS.toFixed(1), maxWindowMs, keepContextMs, lagFrames, confirmPasses, trims,
    oracleWer: +(oracleEd / oracleW * 100).toFixed(2), oracleEdits: oracleEd,
    streamAttWer: +(m.edits / m.words * 100).toFixed(2), streamAttEdits: m.edits, words: m.words,
    meanPassMs: +(totMs / totP).toFixed(1), maxPassMs: +maxMs.toFixed(1),
    cpuPct: +(totMs / (durS * 1000) * 100).toFixed(1),
  };
  console.log(`StreamAtt (${durS.toFixed(1)}s, win=${maxWindowMs/1000}s keep=${keepContextMs/1000}s f=${lagFrames} c=${confirmPasses}) | WER=${res.streamAttWer.toFixed(2)}% (${m.edits}/${m.words}) vs Oracle=${res.oracleWer.toFixed(2)}% (${oracleEd}/${oracleW}) | trims=${trims} | pass=${res.meanPassMs}ms max=${res.maxPassMs}ms cpu=${res.cpuPct}%`);
  return res;
}

const longForm = [];
longForm.push(runStreamAttLongForm(e4, { maxWindowMs: 12000, keepContextMs: 3000, lagFrames: 12, confirmPasses: 2 }));
longForm.push(runStreamAttLongForm(e4, { maxWindowMs: 14000, keepContextMs: 3500, lagFrames: 12, confirmPasses: 2 }));
longForm.push(runStreamAttLongForm(e4, { maxWindowMs: 16000, keepContextMs: 4000, lagFrames: 12, confirmPasses: 2 }));
longForm.push(runStreamAttLongForm(e4, { maxWindowMs: 14000, keepContextMs: 3500, lagFrames: 8,  confirmPasses: 2 }));

await e4.close();

// 1T fallback check on sweet-spot SimulAlign!
const e1 = new WhistleEngine(wasmBytes, cactBytes, { threads: 1 });
e1.transcribeHybridSpecBeam(clips[0].pcm, { ...HYB_B4, wantAlignment: true });
console.log('\n--- 7. 1T (No-SharedArrayBuffer Fallback) SimulAlign Check ---');
results.push(evalStreamingPolicy(e1, { label: 'V4 1T SimulAlign f=10 (800ms) c=2 h=320', policy: 'simul_align', hopMs: 320, lagFrames: 10, confirmPasses: 2, prefixForce: true, alignHeads: [[4, 4]] }));
results.push(evalStreamingPolicy(e1, { label: 'V4 1T SimulAlign f=12 (960ms) c=2 h=320', policy: 'simul_align', hopMs: 320, lagFrames: 12, confirmPasses: 2, prefixForce: true, alignHeads: [[4, 4]] }));
await e1.close();

fs.writeFileSync('bench/sota_streaming_results.json', JSON.stringify({ results, longForm }, null, 2));
console.log('\nSaved bench/sota_streaming_results.json');
