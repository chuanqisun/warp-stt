import fs from 'node:fs';
import { WhistleEngine } from '../src/whistle_engine.mjs';
import { loadManifest, wordEdits } from './metrics.mjs';

const wasmBytes = fs.readFileSync('./build/whistle.wasm');
const cactBytes = fs.readFileSync('./baseline/whistle.cact');
const clips = loadManifest('.');

// Helper: snapshot & restore decoder KV + 3-tap + engram v_hist caches for clean beam search
function createBeamState(eng) {
  const snap = () => {
    const layers = eng.decLayerCaches.map((c) => ({
      qh: new Uint8Array(eng.buf, c.qHist, 320 * 384 * 4),
      kh: new Uint8Array(eng.buf, c.kHist, 320 * 96 * 4),
      vh: new Uint8Array(eng.buf, c.vHist, 320 * 128 * 4),
      kc: new Uint8Array(eng.buf, c.selfKc, 320 * 96 * 4),
      vc: new Uint8Array(eng.buf, c.selfVc, 320 * 128 * 4),
    }));
    const dd = new DataView(eng.buf, eng.pDecDesc, 128);
    const e0 = new DataView(eng.buf, dd.getInt32(80, true), 64).getInt32(28, true);
    const e1 = new DataView(eng.buf, dd.getInt32(84, true), 64).getInt32(28, true);
    const ev = [new Uint8Array(eng.buf, e0, 320 * 512 * 4), new Uint8Array(eng.buf, e1, 320 * 512 * 4)];
    return { layers, ev };
  };
  return snap();
}

function saveBeamPos(cacheViews, pos) {
  // Save only up to pos+1 (compact!)
  const n = pos + 1;
  return {
    layers: cacheViews.layers.map((l) => ({
      qh: l.qh.slice(0, n * 384 * 4),
      kh: l.kh.slice(0, n * 96 * 4),
      vh: l.vh.slice(0, n * 128 * 4),
      kc: l.kc.slice(0, n * 96 * 4),
      vc: l.vc.slice(0, n * 128 * 4),
    })),
    ev: cacheViews.ev.map((e) => e.slice(0, n * 512 * 4)),
  };
}

function restoreBeamPos(cacheViews, saved) {
  for (let i = 0; i < 8; i++) {
    cacheViews.layers[i].qh.set(saved.layers[i].qh);
    cacheViews.layers[i].kh.set(saved.layers[i].kh);
    cacheViews.layers[i].vh.set(saved.layers[i].vh);
    cacheViews.layers[i].kc.set(saved.layers[i].kc);
    cacheViews.layers[i].vc.set(saved.layers[i].vc);
  }
  cacheViews.ev[0].set(saved.ev[0]);
  cacheViews.ev[1].set(saved.ev[1]);
}

function logSoftmaxTopK(logits, vocabMap, K, allowedMask = null) {
  const N = vocabMap ? vocabMap.length : 8192;
  let mx = -1e30;
  for (let i = 0; i < N; i++) {
    const id = vocabMap ? vocabMap[i] : i;
    if (id >= 8192) continue;
    if (allowedMask && !allowedMask[id]) continue;
    if (logits[i] > mx) mx = logits[i];
  }
  let sum = 0;
  for (let i = 0; i < N; i++) {
    const id = vocabMap ? vocabMap[i] : i;
    if (id >= 8192) continue;
    if (allowedMask && !allowedMask[id]) continue;
    sum += Math.exp(logits[i] - mx);
  }
  const lse = mx + Math.log(sum);
  // Find top-K
  const top = [];
  for (let i = 0; i < N; i++) {
    const id = vocabMap ? vocabMap[i] : i;
    if (id >= 8192) continue;
    if (allowedMask && !allowedMask[id]) continue;
    const lp = logits[i] - lse;
    if (top.length < K || lp > top[top.length - 1].lp) {
      top.push({ id, lp });
      top.sort((a, b) => b.lp - a.lp);
      if (top.length > K) top.pop();
    }
  }
  return top;
}

function runBeamSearch(eng, cacheViews, pcm, { beamSize = 3, lenAlpha = 0.6, allowedMask = null, adaptiveThresh = 0 } = {}) {
  const t0 = performance.now();
  const enc = eng.encode(pcm, { decLayers: 8, applyGain: true });
  const tokView = new Int32Array(eng.buf, eng.pTokens, 320);
  const ctrl = eng.threads > 1 ? eng.pCtrl : 0;
  const maxTok = Math.min(315, 16 + Math.ceil(enc.tMel / 100) * 12);

  // Prefill [BOS=2, <|en|>=8192]
  tokView[0] = 2; tokView[1] = 8192;
  eng.E.run_decoder_step(ctrl, eng.pTokens, 0, 2, enc.tEnc, eng.pDecDesc, eng.pWs, eng.pCkAll, eng.pCvAll, eng.pLayers8, 8, 0, eng.pLogits, 0);
  const initLogits = new Float32Array(eng.buf, eng.pLogits + eng.vEff * 4, eng.vocabNOrig);
  const initTop = logSoftmaxTopK(initLogits, eng.vocabMap, beamSize, allowedMask);
  const baseCache = saveBeamPos(cacheViews, 1);

  const normScore = (b) => b.score / Math.pow((5 + b.ids.length) / 6, lenAlpha);

  let active = [];
  let finished = [];
  for (const t of initTop) {
    if (t.id === 1) finished.push({ ids: [], score: t.lp });
    else active.push({ ids: [t.id], score: t.lp, cache: baseCache });
  }
  let decSteps = 1;

  // If adaptiveThresh > 0: only expand to beamSize when top-1 prob < adaptiveThresh!
  for (let step = 0; step < maxTok && active.length > 0; step++) {
    const pos = step + 2;
    const candidates = [];
    // When adaptive: if we have 1 beam and top-1 prob is very high, stay 1 beam!
    for (const b of active) {
      restoreBeamPos(cacheViews, b.cache);
      tokView[0] = 2; tokView[1] = 8192;
      for (let i = 0; i < b.ids.length; i++) tokView[2 + i] = b.ids[i];
      eng.E.run_decoder_step(ctrl, eng.pTokens, pos, 1, enc.tEnc, eng.pDecDesc, eng.pWs, eng.pCkAll, eng.pCvAll, eng.pLayers8, 8, 0, eng.pLogits, 0);
      decSteps++;
      const lg = new Float32Array(eng.buf, eng.pLogits, eng.vocabNOrig);
      const top = logSoftmaxTopK(lg, eng.vocabMap, beamSize, allowedMask);
      const nextCache = saveBeamPos(cacheViews, pos);
      const top1Prob = Math.exp(top[0].lp);
      const expandK = (adaptiveThresh > 0 && active.length === 1 && top1Prob >= adaptiveThresh) ? 1 : beamSize;
      for (let k = 0; k < Math.min(expandK, top.length); k++) {
        const cand = top[k];
        const newScore = b.score + cand.lp;
        if (cand.id === 1) {
          finished.push({ ids: b.ids, score: newScore });
        } else {
          candidates.push({ ids: [...b.ids, cand.id], score: newScore, cache: nextCache });
        }
      }
    }
    candidates.sort((a, b) => normScore(b) - normScore(a));
    // Collapse back to 1 beam if best candidate dominates second by large margin (adaptive)
    if (adaptiveThresh > 0 && candidates.length >= 2) {
      const margin = normScore(candidates[0]) - normScore(candidates[1]);
      if (margin > 3.5) {
        active = [candidates[0]];
      } else {
        active = candidates.slice(0, beamSize);
      }
    } else {
      active = candidates.slice(0, beamSize);
    }
    if (finished.length >= beamSize) {
      finished.sort((a, b) => normScore(b) - normScore(a));
      if (!active.length || normScore(finished[0]) >= normScore(active[0])) break;
    }
  }
  const all = finished.length ? finished : active;
  all.sort((a, b) => normScore(b) - normScore(a));
  const best = all[0] || { ids: [] };
  return { text: eng.tokenizer.decode(best.ids), ids: best.ids, totalMs: performance.now() - t0, decSteps };
}

// Test 2L -> 8L Self-Speculative Ladder Decoding (exact greedy 8L output!)
function runSpeculative2L8L(eng, pcm, K = 4) {
  const t0 = performance.now();
  const enc = eng.encode(pcm, { decLayers: 8, applyGain: true });
  const tokView = new Int32Array(eng.buf, eng.pTokens, 320);
  const ctrl = eng.threads > 1 ? eng.pCtrl : 0;
  const maxTok = Math.min(312, 16 + Math.ceil(enc.tMel / 100) * 12);

  // Separate 2L draft KV cache vs 8L verify KV cache?
  // WAIT: in our shared engine, layer 0 and layer 7 share caches!
  // For clean scientific measurement of 2L acceptance rate, we keep a tiny snapshot of layer 0 & 7 caches!
  const l0 = eng.decLayerCaches[0], l7 = eng.decLayerCaches[7];
  const dd = new DataView(eng.buf, eng.pDecDesc, 128);
  const e1Ptr = new DataView(eng.buf, dd.getInt32(84, true), 64).getInt32(28, true);
  const save07 = (n) => ({
    l0: { qh: new Uint8Array(eng.buf, l0.qHist, n*384*4).slice(), kh: new Uint8Array(eng.buf, l0.kHist, n*96*4).slice(), vh: new Uint8Array(eng.buf, l0.vHist, n*128*4).slice(), kc: new Uint8Array(eng.buf, l0.selfKc, n*96*4).slice(), vc: new Uint8Array(eng.buf, l0.selfVc, n*128*4).slice() },
    l7: { qh: new Uint8Array(eng.buf, l7.qHist, n*384*4).slice(), kh: new Uint8Array(eng.buf, l7.kHist, n*96*4).slice(), vh: new Uint8Array(eng.buf, l7.vHist, n*128*4).slice(), kc: new Uint8Array(eng.buf, l7.selfKc, n*96*4).slice(), vc: new Uint8Array(eng.buf, l7.selfVc, n*128*4).slice() },
    e1: new Uint8Array(eng.buf, e1Ptr, n*512*4).slice(),
  });
  const load07 = (s) => {
    new Uint8Array(eng.buf, l0.qHist, s.l0.qh.length).set(s.l0.qh);
    new Uint8Array(eng.buf, l0.kHist, s.l0.kh.length).set(s.l0.kh);
    new Uint8Array(eng.buf, l0.vHist, s.l0.vh.length).set(s.l0.vh);
    new Uint8Array(eng.buf, l0.selfKc, s.l0.kc.length).set(s.l0.kc);
    new Uint8Array(eng.buf, l0.selfVc, s.l0.vc.length).set(s.l0.vc);
    new Uint8Array(eng.buf, l7.qHist, s.l7.qh.length).set(s.l7.qh);
    new Uint8Array(eng.buf, l7.kHist, s.l7.kh.length).set(s.l7.kh);
    new Uint8Array(eng.buf, l7.vHist, s.l7.vh.length).set(s.l7.vh);
    new Uint8Array(eng.buf, l7.selfKc, s.l7.kc.length).set(s.l7.kc);
    new Uint8Array(eng.buf, l7.selfVc, s.l7.vc.length).set(s.l7.vc);
    new Uint8Array(eng.buf, e1Ptr, s.e1.length).set(s.e1);
  };

  tokView[0] = 2; tokView[1] = 8192;
  // Prefill 8L on [0, 1]
  eng.E.run_decoder_step(ctrl, eng.pTokens, 0, 2, enc.tEnc, eng.pDecDesc, eng.pWs, eng.pCkAll, eng.pCvAll, eng.pLayers8, 8, 0, eng.pLogits, 0);
  let curTok = eng._argmaxText(eng.pLogits + eng.vEff * 4);
  const s8Init = save07(2);

  // Prefill 2L draft on [0, 1]
  eng.E.run_decoder_step(ctrl, eng.pTokens, 0, 2, enc.tEnc, eng.pDecDesc, eng.pWs, eng.pCkAll, eng.pCvAll, eng.pLayers2, 2, 1, eng.pLogits, 0);
  let s2State = save07(2);
  let s8State = s8Init;

  const ids = [];
  let pos = 2, draftTotal = 0, draftAccepted = 0, verifyCalls = 0;

  while (curTok !== 1 && ids.length < maxTok) {
    ids.push(curTok);
    tokView[pos] = curTok;

    // 1. Draft K tokens with 2L!
    load07(s2State);
    const drafted = [];
    let dPos = pos;
    let dTok = curTok;
    for (let k = 0; k < K && ids.length + k < maxTok; k++) {
      tokView[dPos] = dTok;
      eng.E.run_decoder_step(ctrl, eng.pTokens, dPos, 1, enc.tEnc, eng.pDecDesc, eng.pWs, eng.pCkAll, eng.pCvAll, eng.pLayers2, 2, 1, eng.pLogits, 0);
      dTok = eng._argmaxText(eng.pLogits);
      drafted.push(dTok);
      dPos++;
      if (dTok === 1) break;
    }
    const s2AfterDraft = save07(dPos);

    // 2. Verify [curTok, ...drafted] (J = 1 + drafted.length) in ONE parallel 8L call!
    load07(s8State);
    tokView[pos] = curTok;
    for (let k = 0; k < drafted.length; k++) tokView[pos + 1 + k] = drafted[k];
    const J = 1 + drafted.length;
    eng.E.run_decoder_step(ctrl, eng.pTokens, pos, J, enc.tEnc, eng.pDecDesc, eng.pWs, eng.pCkAll, eng.pCvAll, eng.pLayers8, 8, 0, eng.pLogits, 0);
    verifyCalls++;

    let acc = 0;
    let nextTok = eng._argmaxText(eng.pLogits); // 8L prediction after curTok
    for (let k = 0; k < drafted.length; k++) {
      draftTotal++;
      if (nextTok === drafted[k]) {
        draftAccepted++;
        acc++;
        if (nextTok === 1) { curTok = 1; break; }
        ids.push(nextTok);
        nextTok = eng._argmaxText(eng.pLogits + (k + 1) * eng.vEff * 4);
      } else {
        break;
      }
    }
    if (curTok !== 1) curTok = nextTok;
    pos += 1 + acc;
    s8State = save07(pos);
    // Sync 2L state to `pos` (only need to rewind if rejected, already valid up to pos!)
    s2State = {
      l0: { qh: s2AfterDraft.l0.qh.slice(0, pos*384*4), kh: s2AfterDraft.l0.kh.slice(0, pos*96*4), vh: s2AfterDraft.l0.vh.slice(0, pos*128*4), kc: s2AfterDraft.l0.kc.slice(0, pos*96*4), vc: s2AfterDraft.l0.vc.slice(0, pos*128*4) },
      l7: { qh: s2AfterDraft.l7.qh.slice(0, pos*384*4), kh: s2AfterDraft.l7.kh.slice(0, pos*96*4), vh: s2AfterDraft.l7.vh.slice(0, pos*128*4), kc: s2AfterDraft.l7.kc.slice(0, pos*96*4), vc: s2AfterDraft.l7.vc.slice(0, pos*128*4) },
      e1: s2AfterDraft.e1.slice(0, pos*512*4),
    };
  }
  return { text: eng.tokenizer.decode(ids), ids, totalMs: performance.now() - t0, draftTotal, draftAccepted, verifyCalls };
}

async function main() {
  const eng = new WhistleEngine(wasmBytes, cactBytes, { threads: 1 });
  const cacheViews = createBeamState(eng);

  // Build non-ASCII English mask (rejects diacritic pieces) to test pure masking effect
  const asciiMask = new Uint8Array(8192).fill(1);
  let maskedCnt = 0;
  for (let i = 0; i < 8192; i++) {
    const p = eng.tokenizer.pieces[i];
    if (eng.tokenizer.types[i] === 0 && [...p].some((ch) => ch.charCodeAt(0) > 127 && ch !== '▁')) {
      asciiMask[i] = 0; maskedCnt++;
    }
  }

  // Test matrix of decoding configs on ALL 24 LibriSpeech clips!
  const configs = [
    { name: '1-Beam Greedy (8L)', fn: (c) => eng.transcribeGreedy(c.pcm, { numLayers: 8 }) },
    { name: '1-Beam Greedy (4L ladder)', fn: (c) => eng.transcribeGreedy(c.pcm, { numLayers: 4 }) },
    { name: '1-Beam Greedy (2L ladder)', fn: (c) => eng.transcribeGreedy(c.pcm, { numLayers: 2 }) },
    { name: '2L->8L Speculative (K=4)', fn: (c) => runSpeculative2L8L(eng, c.pcm, 4) },
    { name: 'Adaptive Beam (B=3, p<0.85)', fn: (c) => runBeamSearch(eng, cacheViews, c.pcm, { beamSize: 3, adaptiveThresh: 0.85 }) },
    { name: 'Adaptive Beam (B=5, p<0.85)', fn: (c) => runBeamSearch(eng, cacheViews, c.pcm, { beamSize: 5, adaptiveThresh: 0.85 }) },
    { name: 'Full 2-Beam (8L)', fn: (c) => runBeamSearch(eng, cacheViews, c.pcm, { beamSize: 2 }) },
    { name: 'Full 3-Beam (8L)', fn: (c) => runBeamSearch(eng, cacheViews, c.pcm, { beamSize: 3 }) },
    { name: 'Full 5-Beam (8L, cactus parity)', fn: (c) => runBeamSearch(eng, cacheViews, c.pcm, { beamSize: 5 }) },
  ];

  // Warmup
  eng.transcribeGreedy(clips[0].pcm);

  for (const cfg of configs) {
    let cleanEd = 0, cleanW = 0, otherEd = 0, otherW = 0, totalMs = 0;
    let dTot = 0, dAcc = 0, vCalls = 0, steps = 0;
    for (const c of clips) {
      const r = cfg.fn(c);
      const { edits, words } = wordEdits(c.text, r.text);
      if (c.split === 'clean') { cleanEd += edits; cleanW += words; }
      else { otherEd += edits; otherW += words; }
      totalMs += r.totalMs;
      if (r.draftTotal) { dTot += r.draftTotal; dAcc += r.draftAccepted; vCalls += r.verifyCalls; }
      if (r.decSteps) steps += r.decSteps;
    }
    const cW = (100 * cleanEd / cleanW).toFixed(2);
    const oW = (100 * otherEd / otherW).toFixed(2);
    const aW = (100 * (cleanEd + otherEd) / (cleanW + otherW)).toFixed(2);
    let extra = '';
    if (dTot) extra = ` | accept=${(100*dAcc/dTot).toFixed(1)}% (${dAcc}/${dTot}), verif=${vCalls}`;
    if (steps) extra = ` | decSteps=${steps}`;
    console.log(`${cfg.name.padEnd(32)} | WER: clean=${cW.padStart(5)}% other=${oW.padStart(5)}% ALL=${aW.padStart(5)}% | wall=${totalMs.toFixed(0).padStart(5)}ms (${(13726/totalMs).toFixed(1)}x vs cactus)${extra}`);
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
