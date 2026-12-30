import fs from 'node:fs';
import { WhistleEngine } from '../src/whistle_engine.mjs';
import { loadManifest } from './metrics.mjs';

const clips = loadManifest(process.cwd());
const wasmBytes = fs.readFileSync('build/whistle.wasm');
const cactBytes = fs.readFileSync('baseline/whistle.cact');

const eng = new WhistleEngine(wasmBytes, cactBytes, { threads: 4 });
await eng.startWorkers();

const BOS = 2, LANG_EN = 8192;

function spearman(xs, ys) {
  const n = xs.length;
  if (n < 3) return 0;
  const rank = (arr) => {
    const idx = arr.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
    const r = new Float64Array(n);
    for (let i = 0; i < n; ) {
      let j = i + 1;
      while (j < n && idx[j][0] === idx[i][0]) j++;
      const avg = (i + j - 1) / 2;
      for (let k = i; k < j; k++) r[idx[k][1]] = avg;
      i = j;
    }
    return r;
  };
  const rx = rank(xs), ry = rank(ys);
  let mx = 0, my = 0;
  for (let i = 0; i < n; i++) { mx += rx[i]; my += ry[i]; }
  mx /= n; my /= n;
  let num = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) {
    const a = rx[i] - mx, b = ry[i] - my;
    num += a * b; dx += a * a; dy += b * b;
  }
  return dx > 0 && dy > 0 ? num / Math.sqrt(dx * dy) : 0;
}

function pearsonR2(xs, ys) {
  const n = xs.length;
  if (n < 3) return 0;
  let mx = 0, my = 0;
  for (let i = 0; i < n; i++) { mx += xs[i]; my += ys[i]; }
  mx /= n; my /= n;
  let num = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) {
    const a = xs[i] - mx, b = ys[i] - my;
    num += a * b; dx += a * a; dy += b * b;
  }
  if (dx <= 0 || dy <= 0) return 0;
  const r = num / Math.sqrt(dx * dy);
  return r > 0 ? r * r : -r * r;
}

// Stats accumulator for both alignment modes: 'predicting' (pos = 1 + i) and 'consuming' (pos = 2 + i)
const makeStats = () => Array.from({ length: 64 }, (_, idx) => ({
  l: idx >> 3, h: idx & 7,
  rhoSum: 0, r2Sum: 0, monoSum: 0, peakSum: 0, stdSum: 0,
  sink0Sum: 0, sinkEndSum: 0, startFracSum: 0, endFracSum: 0,
  count: 0,
}));

const statsPred = makeStats();
const statsCons = makeStats();

// Also capture detailed token-level attention for clip 0 for inspection
let sampleClip = null;

for (let ci = 0; ci < clips.length; ci++) {
  const c = clips[ci];
  const res = eng.transcribeHybridSpecBeam(c.pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 });
  const ids = res.ids;
  if (ids.length < 4) continue;

  const enc = eng.encode(c.pcm, { decLayers: 8 });
  const T = enc.tEnc;
  const seq = [BOS, LANG_EN, ...ids, 1]; // include EOS at end!
  const L = seq.length;
  const tok0 = new Int32Array(eng.buf, eng.pTokens, 320);
  const bSlots = new Int32Array(eng.buf, eng.pBeamSlots, 8);
  for (let i = 0; i < L; i++) tok0[i] = seq[i];
  bSlots[0] = 0;

  // Run batched forward pass with xattn capture for all 8 layers x 8 heads
  const allAttn = new Float32Array(64 * L * T);
  const ctrl = eng.pCtrl;
  for (let p = 0; p < L; ) {
    const J = Math.min(16, L - p);
    eng.E.run_decoder_step(ctrl, eng.pTokens, eng.pBeamSlots, 0, p, J, T, eng.pDecDesc, eng.pWs, eng.pCkAll, eng.pCvAll, eng.pLayers8, 8, 0, 0, eng.pXattn, 0);
    const xview = new Float32Array(eng.buf, eng.pXattn, 8 * J * 8 * T);
    for (let l = 0; l < 8; l++) {
      for (let j = 0; j < J; j++) {
        for (let h = 0; h < 8; h++) {
          const srcOff = ((l * J * 8) + (j * 8 + h)) * T;
          const dstOff = ((l * 8 + h) * L + (p + j)) * T;
          allAttn.set(xview.subarray(srcOff, srcOff + T), dstOff);
        }
      }
    }
    p += J;
  }

  if (ci === 0) sampleClip = { c, ids, T, L, allAttn };

  const evalMode = (stats, startPos, countTok) => {
    const xs = Array.from({ length: countTok }, (_, i) => i);
    for (let lh = 0; lh < 64; lh++) {
      const argmaxes = new Float64Array(countTok);
      const means = new Float64Array(countTok);
      let peakSum = 0, stdSum = 0, sink0 = 0, sinkEnd = 0;
      for (let i = 0; i < countTok; i++) {
        const off = (lh * L + (startPos + i)) * T;
        let bestT = 0, bestV = -1, mean = 0;
        for (let t = 0; t < T; t++) {
          const v = allAttn[off + t];
          if (v > bestV) { bestV = v; bestT = t; }
          mean += v * t;
        }
        let varT = 0;
        for (let t = 0; t < T; t++) {
          const d = t - mean;
          varT += allAttn[off + t] * d * d;
        }
        argmaxes[i] = bestT;
        means[i] = mean;
        peakSum += bestV;
        stdSum += Math.sqrt(varT);
        if (bestT <= 1) sink0++;
        if (bestT >= T - 2) sinkEnd++;
      }
      let monoOk = 0;
      for (let i = 0; i < countTok - 1; i++) {
        const diff = argmaxes[i + 1] - argmaxes[i];
        if (diff >= -1 && diff <= 12) monoOk++;
      }
      const st = stats[lh];
      st.rhoSum += spearman(xs, argmaxes);
      st.r2Sum += pearsonR2(xs, means);
      st.monoSum += monoOk / (countTok - 1);
      st.peakSum += peakSum / countTok;
      st.stdSum += stdSum / countTok;
      st.sink0Sum += sink0 / countTok;
      st.sinkEndSum += sinkEnd / countTok;
      st.startFracSum += argmaxes[0] / T;
      st.endFracSum += argmaxes[countTok - 1] / T;
      st.count++;
    }
  };

  evalMode(statsPred, 1, ids.length); // pos 1..ids.length (predicting y_0..y_{N-1})
  evalMode(statsCons, 2, ids.length); // pos 2..ids.length+1 (consuming y_0..y_{N-1})
}

const scoreHead = (s) => {
  const rho = s.rhoSum / s.count;
  const r2 = s.r2Sum / s.count;
  const mono = s.monoSum / s.count;
  const peak = s.peakSum / s.count;
  const std = s.stdSum / s.count;
  const sink = (s.sink0Sum + s.sinkEndSum) / s.count;
  const span = (s.endFracSum - s.startFracSum) / s.count;
  // Composite alignment quality score: high monotonicity + diagonal linearity + sharpness + full span - sink penalty
  const score = 0.35 * rho + 0.30 * r2 + 0.20 * mono + 0.15 * Math.min(1, peak * 1.5) + 0.10 * Math.max(0, span) - 0.5 * sink - 0.02 * std;
  return { l: s.l, h: s.h, rho, r2, mono, peak, std, sink, startFrac: s.startFracSum / s.count, endFrac: s.endFracSum / s.count, score };
};

const printTop = (title, stats) => {
  const ranked = stats.map(scoreHead).sort((a, b) => b.score - a.score);
  console.log(`\n=== ${title} (Top 15 of 64 heads across 24 clips) ===`);
  console.log('Rank |  L,H  | Score |  Rho  |   R2  | Mono% | Peak  | StdFr | Sink% | Start->End');
  for (let i = 0; i < 15; i++) {
    const r = ranked[i];
    console.log(
      `${String(i + 1).padStart(4)} | L${r.l},H${r.h} | ${r.score.toFixed(3)} | ${r.rho.toFixed(3)} | ${r.r2.toFixed(3)} | ${(r.mono * 100).toFixed(1).padStart(5)} | ${r.peak.toFixed(3)} | ${r.std.toFixed(2).padStart(5)} | ${(r.sink * 100).toFixed(1).padStart(5)} | ${(r.startFrac * 100).toFixed(0).padStart(3)}% -> ${(r.endFrac * 100).toFixed(0).padStart(3)}%`
    );
  }
  return ranked;
};

const topPred = printTop('PREDICTING y_i (step pos = 1 + i, AlignAtt standard)', statsPred);
const topCons = printTop('CONSUMING  y_i (step pos = 2 + i)', statsCons);

// Print per-token alignment on Clip 0 using top 4 heads from PREDICTING mode!
if (sampleClip) {
  const { c, ids, T, L, allAttn } = sampleClip;
  const topHeads = topPred.slice(0, 6);
  console.log(`\n=== Clip 0 Token Alignment Check (T_enc=${T}, dur=${c.dur.toFixed(2)}s, "${c.text}") ===`);
  console.log(`Top 6 heads (PRED): ${topHeads.map((x) => `L${x.l}H${x.h}`).join(', ')}`);
  console.log('Idx | Piece        | PredFrame (ms) | ConsFrame (ms) | Top1Head(Pred) | AvgPeak');
  for (let i = 0; i < ids.length; i++) {
    const piece = eng.tokenizer.pieces[ids[i]];
    const avgAttn = (pos, heads) => {
      const a = new Float64Array(T);
      for (const hd of heads) {
        const off = ((hd.l * 8 + hd.h) * L + pos) * T;
        for (let t = 0; t < T; t++) a[t] += allAttn[off + t] / heads.length;
      }
      let bt = 0, bv = -1;
      for (let t = 0; t < T; t++) if (a[t] > bv) { bv = a[t]; bt = t; }
      return { bt, bv };
    };
    const pr = avgAttn(1 + i, topHeads);
    const co = avgAttn(2 + i, topCons.slice(0, 6));
    const t1 = avgAttn(1 + i, [topHeads[0]]);
    console.log(
      `${String(i).padStart(3)} | ${piece.padEnd(12)} | ${String(pr.bt).padStart(3)} (${String(pr.bt * 80).padStart(4)}ms) | ${String(co.bt).padStart(3)} (${String(co.bt * 80).padStart(4)}ms) | ${String(t1.bt).padStart(3)} (${(t1.bv * 100).toFixed(0).padStart(2)}%)       | ${(pr.bv * 100).toFixed(1)}%`
    );
  }
}

await eng.close();
