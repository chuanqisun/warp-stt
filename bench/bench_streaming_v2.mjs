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

function splitWordSpans(tokenizer, ids) {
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

// STRICTLY IMMUTABLE Time-Gated LocalAgreement Streaming Simulator
// Identical semantics to cactus.wasm: once tokens are committed, they are PERMANENT and NEVER overwritten on isFinal!
// A word is committed ONLY when it matches between the current pass at `t_now` and an earlier pass at `t_prev <= t_now - agreeSpanMs`
// AND has at least `guardWords` trailing words after it (guaranteeing right-hand acoustic lookahead for non-causal Whistle encoder!).
function runImmutableStream(eng, {
  hopMs = 320,
  agreeSpanMs = 1000,
  guardWords = 2,
  usePrefixForce = true,
  minAudioMs = 320,
  hybridOpts = { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 },
} = {}) {
  const hopSamples = Math.round(16000 * hopMs / 1000);
  const minSamples = Math.round(16000 * minAudioMs / 1000);

  let totalPasses = 0, totalComputeMs = 0, maxPassMs = 0, rtMisses = 0;
  let firstPendingSum = 0, firstCommitSum = 0;
  const rows = [];

  for (const c of clips) {
    const pcm = c.pcm;
    const N = pcm.length;
    let committedIds = [];
    const passHist = []; // { timeMs, spans, ids }
    let firstPendingMs = null, firstCommitMs = null;

    let cursor = 0;
    while (cursor < N) {
      cursor = Math.min(N, cursor + hopSamples);
      const isFinal = (cursor >= N);
      if (!isFinal && cursor < minSamples) continue;

      const audioTimeMs = (cursor / 16000) * 1000;
      const slice = pcm.subarray(0, cursor);
      // Always force committedIds on final (and optionally during streaming) so committed text is 100% IMMUTABLE!
      const r = eng.transcribeHybridSpecBeam(slice, {
        ...hybridOpts,
        prefixIds: (usePrefixForce || isFinal) ? committedIds : [],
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
        // Because prefixIds = committedIds was passed, r.ids is GUARANTEED to start with committedIds!
        committedIds = r.ids;
        if (firstCommitMs === null) firstCommitMs = audioTimeMs + r.totalMs;
        break;
      }

      const curSpans = splitWordSpans(eng.tokenizer, r.ids);
      passHist.push({ timeMs: audioTimeMs, spans: curSpans });

      // Find the MOST RECENT historical pass that is at least `agreeSpanMs` older than `audioTimeMs`!
      let refPass = null;
      for (let i = passHist.length - 2; i >= 0; i--) {
        if (audioTimeMs - passHist[i].timeMs >= agreeSpanMs) {
          refPass = passHist[i];
          break;
        }
      }
      if (refPass) {
        const minLen = Math.min(refPass.spans.length, curSpans.length) - guardWords;
        let agreeW = 0;
        while (agreeW < minLen && refPass.spans[agreeW].text.toLowerCase() === curSpans[agreeW].text.toLowerCase()) {
          agreeW++;
        }
        if (agreeW > 0) {
          const newEnd = curSpans[agreeW - 1].endIdx;
          if (newEnd > committedIds.length) {
            // Double check that r.ids actually matches committedIds prefix (always true if usePrefixForce=true)
            let prefixOk = true;
            for (let k = 0; k < committedIds.length; k++) {
              if (r.ids[k] !== committedIds[k]) { prefixOk = false; break; }
            }
            if (prefixOk) {
              committedIds = r.ids.slice(0, newEnd);
              if (firstCommitMs === null) firstCommitMs = audioTimeMs + r.totalMs;
            }
          }
        }
      }
    }

    if (firstPendingMs === null) firstPendingMs = c.dur * 1000;
    if (firstCommitMs === null) firstCommitMs = c.dur * 1000;
    firstPendingSum += firstPendingMs;
    firstCommitSum += firstCommitMs;
    rows.push({ split: c.split, ref: c.text, hyp: eng.tokenizer.decode(committedIds) });
  }

  const clean = corpusWER(rows.filter((r) => r.split === 'clean'));
  const other = corpusWER(rows.filter((r) => r.split === 'other'));
  const all = corpusWER(rows);
  return {
    hopMs, agreeSpanMs, guardWords, usePrefixForce,
    werAll: all.wer * 100, werClean: clean.wer * 100, werOther: other.wer * 100,
    edits: all.edits, words: all.words,
    totalPasses, meanPassMs: totalComputeMs / totalPasses, maxPassMs, rtMisses,
    totalComputeMs, cpuPct: (totalComputeMs / (totalAudioS * 1000)) * 100,
    meanFirstPendingMs: firstPendingSum / clips.length,
    meanFirstCommitMs: firstCommitSum / clips.length,
  };
}

console.log(`=== STRICTLY IMMUTABLE TIME-GATED STREAMING BENCHMARK (24 clips, ${totalAudioS.toFixed(1)}s audio) ===`);
console.log(`Baseline cactus.wasm (1s): WER=${baseStr.total_wer.toFixed(2)}% (c=${baseStr.clean_wer.toFixed(2)}% o=${baseStr.other_wer.toFixed(2)}%) | pass=${baseStr.mean_pass_ms.toFixed(1)}ms max=${baseStr.max_pass_ms.toFixed(1)}ms | comp=${baseStr.total_compute_ms.toFixed(0)}ms (56.9%) | 1stP=${baseStr.mean_first_pending_ms}ms 1stC=${baseStr.mean_first_commit_ms}ms\n`);

const e4 = new WhistleEngine(wasmBytes, cactBytes, { threads: 4 });
await e4.startWorkers();
e4.transcribeHybridSpecBeam(clips[0].pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 });

const configs = [
  { label: 'V4 4T hop=1000 span=1000 g=2', hopMs: 1000, agreeSpanMs: 1000, guardWords: 2, usePrefixForce: true, minAudioMs: 1000 },
  { label: 'V4 4T hop= 500 span=1000 g=2', hopMs: 500,  agreeSpanMs: 1000, guardWords: 2, usePrefixForce: true, minAudioMs: 500 },
  { label: 'V4 4T hop= 320 span= 960 g=2', hopMs: 320,  agreeSpanMs: 960,  guardWords: 2, usePrefixForce: true, minAudioMs: 320 },
  { label: 'V4 4T hop= 320 span=1280 g=2', hopMs: 320,  agreeSpanMs: 1280, guardWords: 2, usePrefixForce: true, minAudioMs: 320 },
  { label: 'V4 4T hop= 320 span=1280 g=3', hopMs: 320,  agreeSpanMs: 1280, guardWords: 3, usePrefixForce: true, minAudioMs: 320 },
  { label: 'V4 4T hop= 250 span=1000 g=2', hopMs: 250,  agreeSpanMs: 1000, guardWords: 2, usePrefixForce: true, minAudioMs: 250 },
  { label: 'V4 4T hop= 250 span=1250 g=3', hopMs: 250,  agreeSpanMs: 1250, guardWords: 3, usePrefixForce: true, minAudioMs: 250 },
  { label: 'V4 4T hop= 250 span=1500 g=3', hopMs: 250,  agreeSpanMs: 1500, guardWords: 3, usePrefixForce: true, minAudioMs: 250 },
  { label: 'V4 4T hop= 320 span=1600 g=2', hopMs: 320,  agreeSpanMs: 1600, guardWords: 2, usePrefixForce: true, minAudioMs: 320 },
];

const results = [];
for (const cfg of configs) {
  const res = runImmutableStream(e4, cfg);
  results.push({ label: cfg.label, ...res });
  console.log(
    `${cfg.label.padEnd(30)} | WER=${res.werAll.toFixed(2)}% (c=${res.werClean.toFixed(2)}% o=${res.werOther.toFixed(2)}%) | pass=${res.meanPassMs.toFixed(1).padStart(4)}ms max=${res.maxPassMs.toFixed(1).padStart(4)}ms miss=${res.rtMisses} | comp=${res.totalComputeMs.toFixed(0).padStart(5)}ms (${res.cpuPct.toFixed(1).padStart(4)}%) | 1stP=${res.meanFirstPendingMs.toFixed(0).padStart(4)}ms 1stC=${res.meanFirstCommitMs.toFixed(0).padStart(4)}ms`
  );
}
await e4.close();

// Also run 1T with the best config!
const e1 = new WhistleEngine(wasmBytes, cactBytes, { threads: 1 });
e1.transcribeHybridSpecBeam(clips[0].pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 });
for (const cfg of [
  { label: 'V4 1T hop= 320 span=1280 g=3', hopMs: 320, agreeSpanMs: 1280, guardWords: 3, usePrefixForce: true, minAudioMs: 320 },
  { label: 'V4 1T hop=1000 span=1000 g=2', hopMs: 1000, agreeSpanMs: 1000, guardWords: 2, usePrefixForce: true, minAudioMs: 1000 },
]) {
  const res = runImmutableStream(e1, cfg);
  results.push({ label: cfg.label, ...res });
  console.log(
    `${cfg.label.padEnd(30)} | WER=${res.werAll.toFixed(2)}% (c=${res.werClean.toFixed(2)}% o=${res.werOther.toFixed(2)}%) | pass=${res.meanPassMs.toFixed(1).padStart(4)}ms max=${res.maxPassMs.toFixed(1).padStart(4)}ms miss=${res.rtMisses} | comp=${res.totalComputeMs.toFixed(0).padStart(5)}ms (${res.cpuPct.toFixed(1).padStart(4)}%) | 1stP=${res.meanFirstPendingMs.toFixed(0).padStart(4)}ms 1stC=${res.meanFirstCommitMs.toFixed(0).padStart(4)}ms`
  );
}
await e1.close();

fs.writeFileSync('bench/streaming_immutable_results.json', JSON.stringify(results, null, 2));
console.log('\nSaved bench/streaming_immutable_results.json');
