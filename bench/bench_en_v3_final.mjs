import { readFileSync, writeFileSync } from 'node:fs';
import { brotliCompressSync, constants } from 'node:zlib';
import { StreamingSession, WHISTLE_SAMPLE_RATE, WhistleEngine } from '../dist/engine-entry.js';
import { evalEngineOnSuite, loadDiverseSuite, wordEditsEn } from './eval_en_diverse.mjs';
import { loadManifest, wordEdits } from './metrics.mjs';

const mtWasm = new Uint8Array(readFileSync('dist-wasm/whistle_mt.wasm'));
const stWasm = new Uint8Array(readFileSync('dist-wasm/whistle_st.wasm'));
const testSuite = loadDiverseSuite('test');
const ls24 = loadManifest('.');

// Continuous 95s stream (10 clean LibriSpeech clips concatenated with 0.35s silence gaps, matching bench_sota_streaming)
const clean10 = ls24.filter((c) => c.split === 'clean').slice(0, 10);
const gap = Math.round(0.35 * WHISTLE_SAMPLE_RATE);
const totLen = clean10.reduce((s, c) => s + c.pcm.length + gap, 0);
const contPcm = new Float32Array(totLen);
let pos = 0;
for (const c of clean10) {
  contPcm.set(c.pcm, pos);
  pos += c.pcm.length + gap;
}
const contRef = clean10.map((c) => c.text).join(' ');

function evalLs24(eng, mode = 'hybrid') {
  eng.transcribe(ls24[0].pcm, { mode });
  let edits = 0, words = 0, totalMs = 0, audioSec = 0;
  for (const c of ls24) {
    const r = eng.transcribe(c.pcm, { mode });
    const m = wordEdits(c.text, r.text);
    edits += m.edits;
    words += m.words;
    totalMs += r.totalMs;
    audioSec += c.dur;
  }
  return {
    wer: +((edits / words) * 100).toFixed(2),
    edits: `${edits}/${words}`,
    rtf: +((audioSec * 1000) / totalMs).toFixed(1),
    totalMs: Math.round(totalMs),
  };
}

function evalStream95s(eng, preset = 'balanced') {
  eng.transcribe(clean10[0].pcm, { mode: 'hybrid', timestamps: true });
  const s = new StreamingSession(eng, { preset });
  const hop = Math.round(0.25 * WHISTLE_SAMPLE_RATE);
  for (let off = 0; off < contPcm.length; off += hop) {
    s.pushAudio(contPcm.subarray(off, Math.min(contPcm.length, off + hop)));
  }
  const fin = s.finalize();
  const m = wordEditsEn(contRef, fin.committed);
  return {
    wer: +((m.edits / m.words) * 100).toFixed(2),
    edits: `${m.edits}/${m.words}`,
    trims: fin.stats.trimCount,
    meanPassMs: +fin.stats.meanPassMs.toFixed(1),
    maxPassMs: +fin.stats.maxPassMs.toFixed(1),
    cpuPercent: +fin.stats.cpuPercent.toFixed(1),
    realtimeMisses: fin.stats.realtimeMisses,
  };
}

const results = {
  wasm: {
    mtBytes: mtWasm.byteLength,
    stBytes: stWasm.byteLength,
    mtBrotliBytes: brotliCompressSync(mtWasm, { params: { [constants.BROTLI_PARAM_QUALITY]: 11 } }).byteLength,
    stBrotliBytes: brotliCompressSync(stWasm, { params: { [constants.BROTLI_PARAM_QUALITY]: 11 } }).byteLength,
  },
  models: {},
};

for (const [key, label, modelPath] of [
  ['multilingual', 'Multilingual 8L+2Eg (16.92 MB)', 'baseline/whistle.cact'],
  ['english', 'English-Only 2+3 (14.56 MB)', 'models/whistle-en.cact'],
]) {
  const bytes = new Uint8Array(readFileSync(modelPath));
  const br6 = brotliCompressSync(bytes, { params: { [constants.BROTLI_PARAM_QUALITY]: 6 } });

  const mt = new WhistleEngine(mtWasm, bytes, { threads: 4 });
  await mt.startWorkers();
  for (let i = 0; i < 3; i++) mt.transcribe(testSuite[i].pcm, { mode: 'hybrid' });

  const test4tHybrid = evalEngineOnSuite(mt, testSuite, { mode: 'hybrid', label }).summary;
  const test4tSpec = evalEngineOnSuite(mt, testSuite, { mode: 'speculative', label }).summary;
  const test4tGreedy = evalEngineOnSuite(mt, testSuite, { mode: 'greedy', label }).summary;
  const ls24Hybrid = evalLs24(mt, 'hybrid');
  const stream95sBalanced = evalStream95s(mt, 'balanced');
  const stream95sAccurate = evalStream95s(mt, 'accurate');

  const meta = {
    label,
    format: mt.modelFormat,
    vocabSize: mt.vocabSize,
    decLayers: mt.decLayers,
    engramCount: mt.engramCount,
    rawBytes: bytes.byteLength,
    rawMb: +(bytes.byteLength / 1e6).toFixed(2),
    br6Mb: +(br6.byteLength / 1e6).toFixed(2),
    ramMb: +(mt.totalMemBytes / 1048576).toFixed(1),
  };
  await mt.dispose();

  const st = new WhistleEngine(stWasm, bytes, { threads: 1 });
  for (let i = 0; i < 3; i++) st.transcribe(testSuite[i].pcm, { mode: 'hybrid' });
  const test1tHybrid = evalEngineOnSuite(st, testSuite, { mode: 'hybrid', label }).summary;
  await st.dispose();

  results.models[key] = {
    meta,
    test4tHybrid,
    test4tSpec,
    test4tGreedy,
    test1tHybrid,
    ls24Hybrid,
    stream95sBalanced,
    stream95sAccurate,
  };

  console.log(`\n=== ${label} ===`);
  console.log(`Size: ${meta.rawMb} MB raw | ${meta.br6Mb} MB brotli-6 | ${meta.ramMb} MB RAM | vocab=${meta.vocabSize}`);
  console.log(`4T Hybrid-B4 : ${test4tHybrid.werAll}% (${test4tHybrid.edits}/${test4tHybrid.words}) @ ${test4tHybrid.rtf}x RT | enc=${test4tHybrid.encMs}ms dec=${test4tHybrid.decMs}ms (${test4tHybrid.decTps} tok/s) TTFT=${test4tHybrid.meanTtftMs}ms`);
  console.log(`4T Spec      : ${test4tSpec.werAll}% (${test4tSpec.edits}/${test4tSpec.words}) @ ${test4tSpec.rtf}x RT | enc=${test4tSpec.encMs}ms dec=${test4tSpec.decMs}ms (${test4tSpec.decTps} tok/s)`);
  console.log(`4T Greedy    : ${test4tGreedy.werAll}% (${test4tGreedy.edits}/${test4tGreedy.words}) @ ${test4tGreedy.rtf}x RT | enc=${test4tGreedy.encMs}ms dec=${test4tGreedy.decMs}ms (${test4tGreedy.decTps} tok/s)`);
  console.log(`1T Hybrid-B4 : ${test1tHybrid.werAll}% (${test1tHybrid.edits}/${test1tHybrid.words}) @ ${test1tHybrid.rtf}x RT | enc=${test1tHybrid.encMs}ms dec=${test1tHybrid.decMs}ms (${test1tHybrid.decTps} tok/s) TTFT=${test1tHybrid.meanTtftMs}ms`);
  console.log(`LS-24 Hybrid : ${ls24Hybrid.wer}% (${ls24Hybrid.edits}) @ ${ls24Hybrid.rtf}x RT (${ls24Hybrid.totalMs}ms)`);
  console.log(`95s Stream B : ${stream95sBalanced.wer}% (${stream95sBalanced.edits}) trims=${stream95sBalanced.trims} mean=${stream95sBalanced.meanPassMs}ms max=${stream95sBalanced.maxPassMs}ms CPU=${stream95sBalanced.cpuPercent}%`);
  console.log(`95s Stream A : ${stream95sAccurate.wer}% (${stream95sAccurate.edits}) trims=${stream95sAccurate.trims} mean=${stream95sAccurate.meanPassMs}ms max=${stream95sAccurate.maxPassMs}ms CPU=${stream95sAccurate.cpuPercent}%`);
}

writeFileSync('bench/en_v3_final.json', JSON.stringify(results, null, 2));
console.log('\nSaved bench/en_v3_final.json');
