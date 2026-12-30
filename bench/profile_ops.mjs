import fs from 'node:fs';
import { WhistleEngine } from '../src/whistle_engine.mjs';
import { loadManifest } from './metrics.mjs';

// Export exact sub-op timings by checking where the 0.89ms (DEC) and 15ms (ENC) go!
// Wait: we can time key hypotheses cleanly by testing:
//   - T_enc=1 vs T_enc=63 vs T_enc=292 on DEC step (isolates dec_cross_attn cost!)
//   - pos0=1 vs pos0=100 on DEC step (isolates dec_self_gqa cost!)
//   - 2L vs 4L vs 8L on DEC step (isolates per-layer cost vs LM-head/engram!)
//   - decLayers=0 vs decLayers=8 on ENC (isolates Cross-KV cost!)
const wasmBytes = fs.readFileSync('./build/whistle.wasm');
const cactBytes = fs.readFileSync('./baseline/whistle.cact');
const clips = loadManifest('.');
const eng = new WhistleEngine(wasmBytes, cactBytes, { threads: 1 });
const E = eng.E;

const timeUs = (fn, iters = 80) => {
  for (let i = 0; i < 8; i++) fn();
  const ts = [];
  for (let i = 0; i < iters; i++) { const t0 = performance.now(); fn(); ts.push((performance.now() - t0) * 1000); }
  ts.sort((a, b) => a - b);
  return ts[ts.length >> 1];
};

// 1. Encoder breakdown on T=63 (5.0s) and T=178 (14.2s)
for (const idx of [2, 1]) {
  const c = clips[idx];
  const r0 = eng.encode(c.pcm, { decLayers: 0 });
  const tMel = timeUs(() => E.compute_log_mel(eng.pPcm, c.pcm.length, 1.0, eng.pFbT, eng.pFftTab, eng.pMel, eng.pScratch), 20);
  const tStem = timeUs(() => E.run_stem(eng.pMel, r0.tMel, eng.pStemDesc, eng.pStemOut, eng.pStemA, eng.pStemB, eng.pScratch, eng.pXq, eng.pSx, eng.pSumx), 20);
  const tEnc0 = timeUs(() => E.run_encoder(0, eng.pStemOut, r0.tEnc, eng.pEncDesc, eng.pWs, eng.pEncOut, eng.pCkAll, eng.pCvAll, 0), 20);
  const tEnc8 = timeUs(() => E.run_encoder(0, eng.pStemOut, r0.tEnc, eng.pEncDesc, eng.pWs, eng.pEncOut, eng.pCkAll, eng.pCvAll, 8), 20);
  console.log(`ENC ${c.id} (${c.dur}s, T=${r0.tEnc}): mel=${(tMel/1e3).toFixed(2)}ms | stem=${(tStem/1e3).toFixed(2)}ms | enc8L=${(tEnc0/1e3).toFixed(2)}ms | crossKV=${((tEnc8-tEnc0)/1e3).toFixed(2)}ms | total=${((tMel+tStem+tEnc8)/1e3).toFixed(2)}ms`);
}

// 2. Decoder breakdown: vary T_enc and pos0 and numLayers!
console.log('\n=== DECODER STEP BREAKDOWN (1 thread, J=1) ===');
eng.encode(clips[1].pcm, { decLayers: 8 }); // T=178
for (const T_enc of [1, 44, 100, 178, 292]) {
  const us = timeUs(() => E.run_decoder_step(0, eng.pTokens, 10, 1, T_enc, eng.pDecDesc, eng.pWs, eng.pCkAll, eng.pCvAll, eng.pLayers8, 8, 0, eng.pLogits, 0), 60);
  console.log(`  8L J=1 pos=10  T_enc=${String(T_enc).padStart(3)}: ${(us/1000).toFixed(3)} ms  (delta from T=1: ${((us - 0)/1000).toFixed(3)} ms)`);
}
for (const pos of [2, 30, 100]) {
  const us = timeUs(() => E.run_decoder_step(0, eng.pTokens, pos, 1, 63, eng.pDecDesc, eng.pWs, eng.pCkAll, eng.pCvAll, eng.pLayers8, 8, 0, eng.pLogits, 0), 60);
  console.log(`  8L J=1 T_enc=63 pos=${String(pos).padStart(3)}: ${(us/1000).toFixed(3)} ms`);
}
for (const nl of [2, 4, 8]) {
  const lp = nl === 2 ? eng.pLayers2 : (nl === 4 ? eng.pLayers4 : eng.pLayers8);
  const us = timeUs(() => E.run_decoder_step(0, eng.pTokens, 10, 1, 63, eng.pDecDesc, eng.pWs, eng.pCkAll, eng.pCvAll, lp, nl, nl===2?1:0, eng.pLogits, 0), 60);
  console.log(`  ${nl}L J=1 T_enc=63 pos=10: ${(us/1000).toFixed(3)} ms (${(1e6/us).toFixed(0)} tok/s)`);
}
// Check why 8L took 0.89ms vs 2L 0.126ms: check cold vs warm, AND check J=1,2,3,4,5!
console.log('\n=== DECODER MULTI-TOKEN SCALING (8L, T_enc=63, pos=10, 1T) ===');
for (const J of [1, 2, 3, 4, 5, 6]) {
  const us = timeUs(() => E.run_decoder_step(0, eng.pTokens, 10, J, 63, eng.pDecDesc, eng.pWs, eng.pCkAll, eng.pCvAll, eng.pLayers8, 8, 0, eng.pLogits, 0), 50);
  console.log(`  8L J=${J}: ${(us/1000).toFixed(3)} ms total | ${(us/J/1000).toFixed(3)} ms/tok (${(J*1e6/us).toFixed(0)} tok/s effective)`);
}
