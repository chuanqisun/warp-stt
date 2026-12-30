import fs from 'node:fs';
import { WhistleEngine } from '../src/whistle_engine.mjs';
import { loadManifest, wordEdits } from './metrics.mjs';

const clips = loadManifest(process.cwd());
const totalAudioS = clips.reduce((s, c) => s + c.dur, 0);
const wasmBytes = fs.readFileSync('build/whistle.wasm');
const cactBytes = fs.readFileSync('baseline/whistle.cact');

// Simple energy-based silence detector (10ms frames) to find clean natural pause trim points!
function findPauseTrimSample(pcm, minSamples, silenceMs = 260, rmsThresh = 0.012) {
  const win = 160; // 10 ms
  const needFrames = Math.ceil(silenceMs / 10);
  const totalFrames = Math.floor(pcm.length / win);
  // Compute adaptive threshold relative to 90th-percentile energy in this buffer
  let peak = 0;
  for (let i = 0; i < pcm.length; i += 8) { const a = Math.abs(pcm[i]); if (a > peak) peak = a; }
  const thr = Math.max(rmsThresh, peak * 0.045);

  let run = 0;
  // Check if the TAIL of the current buffer has >= silenceMs of silence (natural clause boundary!)
  for (let f = totalFrames - 1; f >= Math.floor(minSamples / win); f--) {
    let s = 0; const base = f * win;
    for (let i = 0; i < win; i++) s += pcm[base + i] * pcm[base + i];
    const rms = Math.sqrt(s / win);
    if (rms < thr) {
      run++;
      if (run >= needFrames) return (f + Math.floor(run / 2)) * win;
    } else break;
  }
  return -1;
}

const e4 = new WhistleEngine(wasmBytes, cactBytes, { threads: 4 });
await e4.startWorkers();
const hyb4 = { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 };
e4.transcribeHybridSpecBeam(clips[0].pcm, hyb4);

function runVadTrimStream({ label, hopMs = 320, minSegS = 2.0, silMs = 260 }) {
  const hs = Math.round(16000 * hopMs / 1000);
  const minSeg = Math.round(16000 * minSegS);
  let totP = 0, totMs = 0, maxMs = 0, rtMisses = 0, fpSum = 0, fcSum = 0, trims = 0;
  let ed = 0, edC = 0, edO = 0, wC = 0, wO = 0;

  for (const c of clips) {
    const N = c.pcm.length;
    const committedSegments = [];
    let segStart = 0, cursor = 0, fp = null, fc = null;
    while (cursor < N) {
      cursor = Math.min(N, cursor + hs);
      const isFinal = cursor >= N;
      const tMs = cursor / 16;
      const segPcm = c.pcm.subarray(segStart, cursor);
      if (segPcm.length < 1600 && !isFinal) continue;

      const trimOff = (!isFinal && segPcm.length >= minSeg) ? findPauseTrimSample(segPcm, minSeg, silMs) : -1;
      const r = e4.transcribeHybridSpecBeam(segPcm, hyb4);
      totP++; totMs += r.totalMs;
      if (r.totalMs > maxMs) maxMs = r.totalMs;
      if (!isFinal && r.totalMs > hopMs) rtMisses++;
      if (fp === null && r.text.trim()) fp = tMs + r.ttftMs;

      if (isFinal) {
        if (r.text.trim()) committedSegments.push(r.text.trim());
        if (fc === null) fc = tMs + r.totalMs;
        break;
      }
      if (trimOff > 0 && r.text.trim()) {
        // Natural acoustic pause! Lock immutable segment & reset audio buffer for infinite streaming!
        committedSegments.push(r.text.trim());
        if (fc === null) fc = tMs + r.totalMs;
        segStart += trimOff;
        trims++;
      }
    }
    if (fp === null) fp = c.dur * 1000;
    if (fc === null) fc = c.dur * 1000;
    fpSum += fp; fcSum += fc;
    const m = wordEdits(c.text, committedSegments.join(' '));
    ed += m.edits;
    if (c.split === 'clean') { edC += m.edits; wC += m.words; } else { edO += m.edits; wO += m.words; }
  }
  const totW = wC + wO;
  const res = {
    label, werAll: +(ed/totW*100).toFixed(2), werClean: +(edC/wC*100).toFixed(2), werOther: +(edO/wO*100).toFixed(2),
    edits: ed, words: totW, trims, totalPasses: totP,
    meanPassMs: +(totMs/totP).toFixed(1), maxPassMs: +maxMs.toFixed(1), rtMisses,
    totalComputeMs: +totMs.toFixed(0), cpuPct: +(totMs/(totalAudioS*1000)*100).toFixed(1),
    meanFirstPendingMs: +(fpSum/clips.length).toFixed(0), meanFirstCommitMs: +(fcSum/clips.length).toFixed(0),
  };
  console.log(`${label.padEnd(36)} | WER=${res.werAll.toFixed(2)}% (${ed}/${totW} c=${res.werClean.toFixed(2)}% o=${res.werOther.toFixed(2)}%) | pass=${res.meanPassMs.toFixed(1).padStart(4)}ms max=${res.maxPassMs.toFixed(1).padStart(4)}ms trims=${trims} | comp=${String(res.totalComputeMs).padStart(5)}ms (${res.cpuPct.toFixed(1)}%) | 1stP=${res.meanFirstPendingMs}ms 1stC=${res.meanFirstCommitMs}ms`);
  return res;
}

console.log('=== H5c: PAUSE-TRIMMED INFINITE STREAMING (V4 4T Hyb-B4) ===');
const out = [];
out.push(runVadTrimStream({ label: 'V4 4T VAD-Trim hop=250 sil=260ms', hopMs: 250, minSegS: 2.0, silMs: 260 }));
out.push(runVadTrimStream({ label: 'V4 4T VAD-Trim hop=320 sil=260ms', hopMs: 320, minSegS: 2.0, silMs: 260 }));
out.push(runVadTrimStream({ label: 'V4 4T VAD-Trim hop=320 sil=320ms', hopMs: 320, minSegS: 2.5, silMs: 320 }));
out.push(runVadTrimStream({ label: 'V4 4T VAD-Trim hop=400 sil=260ms', hopMs: 400, minSegS: 2.0, silMs: 260 }));
await e4.close();

fs.writeFileSync('bench/streaming_vad_results.json', JSON.stringify(out, null, 2));
