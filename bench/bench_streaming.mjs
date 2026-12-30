import fs from 'node:fs';
import { WhistleEngine } from '../src/whistle_engine.mjs';
import { loadManifest, wordEdits } from './metrics.mjs';

const clips = loadManifest(process.cwd());
const totalAudioS = clips.reduce((s, c) => s + c.dur, 0);
const baseline = JSON.parse(fs.readFileSync('bench/baseline_results.json', 'utf8'));
const baseStr = baseline.stream_en;
const wasmBytes = fs.readFileSync('build/whistle.wasm');
const cactBytes = fs.readFileSync('baseline/whistle.cact');

const corpusWER = (rows) => {
  let e = 0, w = 0;
  for (const r of rows) { const m = wordEdits(r.ref, r.hyp); e += m.edits; w += m.words; }
  return { edits: e, words: w, wer: w ? e / w : 0 };
};

// Token-level word boundary detector for Whistle SentencePiece pieces (word starts with '▁' or space)
function splitWordSpans(tokenizer, ids) {
  // Returns array of { wordText, endTokIdx } (endTokIdx exclusive)
  const spans = [];
  let curStart = 0;
  for (let i = 0; i < ids.length; i++) {
    const p = tokenizer.pieces[ids[i]] || '';
    if (i > curStart && (p.startsWith('▁') || p.startsWith(' '))) {
      const text = tokenizer.decode(ids.slice(curStart, i)).trim();
      if (text) spans.push({ text, endIdx: i });
      curStart = i;
    }
  }
  if (curStart < ids.length) {
    const text = tokenizer.decode(ids.slice(curStart)).trim();
    if (text) spans.push({ text, endIdx: ids.length });
  }
  return spans;
}

// LocalAgreement-N Streaming Simulator with optional Prefix-Forced Decoding & Word Guard!
function runStreamingSim(eng, {
  hopMs = 400,
  agreeN = 2,
  guardWords = 1,
  usePrefixForce = true,
  minAudioMs = 400,
  hybridOpts = { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 },
} = {}) {
  const hopSamples = Math.round(16000 * hopMs / 1000);
  const minSamples = Math.round(16000 * minAudioMs / 1000);

  let totalPasses = 0, totalComputeMs = 0, maxPassMs = 0, rtMisses = 0;
  let firstPendingSum = 0, firstCommitSum = 0, pendingN = 0, commitN = 0;
  let totalFlickers = 0;
  const rows = [];

  for (const c of clips) {
    const pcm = c.pcm;
    const N = pcm.length;
    let committedIds = [];
    let history = []; // recent word-span lists for LocalAgreement-N
    let prevPendingText = '';
    let firstPendingMs = null, firstCommitMs = null;

    // Stream chunks arriving every `hopMs` (plus final EOS flush!)
    let cursor = 0;
    while (cursor < N) {
      cursor = Math.min(N, cursor + hopSamples);
      const isFinal = (cursor >= N);
      if (!isFinal && cursor < minSamples) continue;

      const audioTimeMs = (cursor / 16000) * 1000;
      const slice = pcm.subarray(0, cursor);
      const r = eng.transcribeHybridSpecBeam(slice, {
        ...hybridOpts,
        prefixIds: usePrefixForce ? committedIds : [],
      });
      totalPasses++;
      totalComputeMs += r.totalMs;
      if (r.totalMs > maxPassMs) maxPassMs = r.totalMs;
      if (!isFinal && r.totalMs > hopMs) rtMisses++;

      const curText = r.text.trim();
      if (firstPendingMs === null && curText.length > 0) {
        firstPendingMs = audioTimeMs + r.ttftMs;
      }

      if (isFinal) {
        committedIds = r.ids;
        if (firstCommitMs === null && curText.length > 0) {
          firstCommitMs = audioTimeMs + r.totalMs;
        }
        break;
      }

      // Compute pending flicker (whether non-committed display text changed earlier words)
      if (prevPendingText && curText && !curText.startsWith(prevPendingText.slice(0, Math.max(0, prevPendingText.length - 8)))) {
        totalFlickers++;
      }
      prevPendingText = curText;

      // LocalAgreement-N across the last `agreeN` passes, holding back `guardWords` trailing words!
      const spans = splitWordSpans(eng.tokenizer, r.ids);
      history.push(spans);
      if (history.length > agreeN) history.shift();

      if (history.length === agreeN) {
        const minLen = Math.min(...history.map((h) => h.length)) - guardWords;
        let agreeWords = 0;
        while (agreeWords < minLen) {
          const w0 = history[0][agreeWords].text.toLowerCase();
          let ok = true;
          for (let h = 1; h < agreeN; h++) {
            if (history[h][agreeWords].text.toLowerCase() !== w0) { ok = false; break; }
          }
          if (!ok) break;
          agreeWords++;
        }
        if (agreeWords > 0) {
          const newCommitEnd = history[agreeN - 1][agreeWords - 1].endIdx;
          if (newCommitEnd > committedIds.length) {
            committedIds = r.ids.slice(0, newCommitEnd);
            if (firstCommitMs === null) {
              firstCommitMs = audioTimeMs + r.totalMs;
            }
          }
        }
      }
    }

    if (firstPendingMs !== null) { firstPendingSum += firstPendingMs; pendingN++; }
    if (firstCommitMs !== null) { firstCommitSum += firstCommitMs; commitN++; }
    rows.push({ split: c.split, ref: c.text, hyp: eng.tokenizer.decode(committedIds) });
  }

  const clean = corpusWER(rows.filter((r) => r.split === 'clean'));
  const other = corpusWER(rows.filter((r) => r.split === 'other'));
  const all = corpusWER(rows);
  return {
    hopMs, agreeN, guardWords, usePrefixForce,
    werAll: all.wer * 100, werClean: clean.wer * 100, werOther: other.wer * 100,
    edits: all.edits, words: all.words,
    totalPasses, meanPassMs: totalComputeMs / totalPasses, maxPassMs, rtMisses,
    totalComputeMs, cpuPct: (totalComputeMs / (totalAudioS * 1000)) * 100,
    meanFirstPendingMs: firstPendingSum / Math.max(1, pendingN),
    meanFirstCommitMs: firstCommitSum / Math.max(1, commitN),
    totalFlickers,
  };
}

console.log(`=== WHISTLE PURE-WAT V4 STREAMING BENCHMARK (${clips.length} clips, ${totalAudioS.toFixed(1)}s audio) ===`);
console.log(`Baseline cactus.wasm (1s chunks): WER=${baseStr.total_wer.toFixed(2)}% (c=${baseStr.clean_wer.toFixed(2)}% o=${baseStr.other_wer.toFixed(2)}%) | meanPass=${baseStr.mean_pass_ms.toFixed(1)}ms maxPass=${baseStr.max_pass_ms.toFixed(1)}ms | compute=${baseStr.total_compute_ms.toFixed(0)}ms (${(baseStr.total_compute_ms/(totalAudioS*1000)*100).toFixed(1)}% CPU) | 1stPend=${baseStr.mean_first_pending_ms.toFixed(0)}ms 1stComm=${baseStr.mean_first_commit_ms.toFixed(0)}ms`);
console.log('');

const e4 = new WhistleEngine(wasmBytes, cactBytes, { threads: 4 });
await e4.startWorkers();
e4.transcribeHybridSpecBeam(clips[0].pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 }); // warmup

const configs = [
  { label: 'V4 4T 1000ms (No-Prefix, apples)', hopMs: 1000, agreeN: 2, guardWords: 1, usePrefixForce: false, minAudioMs: 1000 },
  { label: 'V4 4T 1000ms (Prefix-Forced)',    hopMs: 1000, agreeN: 2, guardWords: 1, usePrefixForce: true,  minAudioMs: 1000 },
  { label: 'V4 4T  500ms (Prefix, g=1, A=2)', hopMs: 500,  agreeN: 2, guardWords: 1, usePrefixForce: true,  minAudioMs: 500 },
  { label: 'V4 4T  400ms (Prefix, g=1, A=2)', hopMs: 400,  agreeN: 2, guardWords: 1, usePrefixForce: true,  minAudioMs: 400 },
  { label: 'V4 4T  320ms (Prefix, g=1, A=2)', hopMs: 320,  agreeN: 2, guardWords: 1, usePrefixForce: true,  minAudioMs: 320 },
  { label: 'V4 4T  320ms (Prefix, g=2, A=2)', hopMs: 320,  agreeN: 2, guardWords: 2, usePrefixForce: true,  minAudioMs: 320 },
  { label: 'V4 4T  320ms (Prefix, g=1, A=3)', hopMs: 320,  agreeN: 3, guardWords: 1, usePrefixForce: true,  minAudioMs: 320 },
  { label: 'V4 4T  250ms (Prefix, g=2, A=3)', hopMs: 250,  agreeN: 3, guardWords: 2, usePrefixForce: true,  minAudioMs: 250 },
  { label: 'V4 4T  250ms (No-Pref, g=2, A=3)',hopMs: 250,  agreeN: 3, guardWords: 2, usePrefixForce: false, minAudioMs: 250 },
  // Also test 400ms without prefix-forcing (full context revision until final) vs prefix-forced
  { label: 'V4 4T  400ms (No-Pref, g=1, A=2)',hopMs: 400,  agreeN: 2, guardWords: 1, usePrefixForce: false, minAudioMs: 400 },
];

const out = [];
for (const cfg of configs) {
  const res = runStreamingSim(e4, cfg);
  out.push({ label: cfg.label, ...res });
  console.log(
    `${cfg.label.padEnd(32)} | WER=${res.werAll.toFixed(2)}% (c=${res.werClean.toFixed(2)}% o=${res.werOther.toFixed(2)}%) | pass=${res.meanPassMs.toFixed(1).padStart(5)}ms max=${res.maxPassMs.toFixed(1).padStart(5)}ms miss=${res.rtMisses} | comp=${res.totalComputeMs.toFixed(0).padStart(5)}ms (${res.cpuPct.toFixed(1).padStart(4)}%) | 1stP=${res.meanFirstPendingMs.toFixed(0).padStart(4)}ms 1stC=${res.meanFirstCommitMs.toFixed(0).padStart(4)}ms`
  );
}
await e4.close();

// Also benchmark 1T streaming at 400ms & 1000ms (fallback when SharedArrayBuffer is unavailable!)
const e1 = new WhistleEngine(wasmBytes, cactBytes, { threads: 1 });
e1.transcribeHybridSpecBeam(clips[0].pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 });
for (const cfg of [
  { label: 'V4 1T 1000ms (Prefix, g=1, A=2)', hopMs: 1000, agreeN: 2, guardWords: 1, usePrefixForce: true, minAudioMs: 1000 },
  { label: 'V4 1T  400ms (Prefix, g=1, A=2)', hopMs: 400,  agreeN: 2, guardWords: 1, usePrefixForce: true, minAudioMs: 400 },
]) {
  const res = runStreamingSim(e1, cfg);
  out.push({ label: cfg.label, ...res });
  console.log(
    `${cfg.label.padEnd(32)} | WER=${res.werAll.toFixed(2)}% (c=${res.werClean.toFixed(2)}% o=${res.werOther.toFixed(2)}%) | pass=${res.meanPassMs.toFixed(1).padStart(5)}ms max=${res.maxPassMs.toFixed(1).padStart(5)}ms miss=${res.rtMisses} | comp=${res.totalComputeMs.toFixed(0).padStart(5)}ms (${res.cpuPct.toFixed(1).padStart(4)}%) | 1stP=${res.meanFirstPendingMs.toFixed(0).padStart(4)}ms 1stC=${res.meanFirstCommitMs.toFixed(0).padStart(4)}ms`
  );
}
await e1.close();

fs.writeFileSync('bench/streaming_results.json', JSON.stringify(out, null, 2));
console.log('\nSaved bench/streaming_results.json');
