import fs from 'node:fs';
import path from 'node:path';
import { decodeWav, WhistleEngine } from '../dist/engine-entry.js';

/**
 * Standard Open-ASR-Leaderboard style English text normalization for fair multi-domain WER
 * (handles uppercase LibriSpeech/AMI, mixed-case/punctuated Earnings-22/Dialects, contractions, hyphens).
 */
export function normalizeEnAsr(s) {
  let out = String(s || '')
    .toLowerCase()
    .replace(/[\u2018\u2019`]/g, "'")
    .replace(/[\u201c\u201d]/g, '"')
    .replace(/(\w)-(\w)/g, '$1 $2')
    .replace(/[^a-z0-9'\s]/g, ' ')
    .replace(/\s+'/g, ' ')
    .replace(/'\s+/g, ' ')
    .replace(/^'+|'+$/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  // Common filler/contraction normalization where transcripts vary across datasets
  out = out
    .replace(/\buh\b|\bum\b|\bmm\b|\bhm\b|\buhm\b/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  return out;
}

export function wordEditsEn(ref, hyp) {
  const r = normalizeEnAsr(ref).split(' ').filter(Boolean);
  const h = normalizeEnAsr(hyp).split(' ').filter(Boolean);
  const n = r.length;
  const m = h.length;
  if (n === 0) return { edits: m, words: 0 };
  let prev = new Int32Array(m + 1);
  let curr = new Int32Array(m + 1);
  for (let j = 0; j <= m; j++) prev[j] = j;
  for (let i = 1; i <= n; i++) {
    curr[0] = i;
    const ri = r[i - 1];
    for (let j = 1; j <= m; j++) {
      const cost = ri === h[j - 1] ? 0 : 1;
      let v = prev[j] + 1;
      if (curr[j - 1] + 1 < v) v = curr[j - 1] + 1;
      if (prev[j - 1] + cost < v) v = prev[j - 1] + cost;
      curr[j] = v;
    }
    const tmp = prev; prev = curr; curr = tmp;
  }
  return { edits: prev[m], words: n };
}

export function loadDiverseSuite(split = 'test') {
  const baseDir = path.resolve('data/en_diverse');
  const mf = JSON.parse(fs.readFileSync(path.join(baseDir, split === 'dev' ? 'dev_manifest.json' : 'manifest.json'), 'utf8'));
  return mf.map((item) => {
    const wavBytes = new Uint8Array(fs.readFileSync(path.join(baseDir, item.file)));
    const { pcm } = decodeWav(wavBytes);
    return { ...item, pcm };
  });
}

export function evalEngineOnSuite(engine, suite, { mode = 'hybrid', beamSize, label = '' } = {}) {
  const perDomain = {};
  let totEd = 0, totW = 0, totMs = 0, totEncMs = 0, totDecMs = 0, totTtft = 0, totAudioS = 0, totToks = 0;
  const perClip = [];

  for (const c of suite) {
    const r = engine.transcribe(c.pcm, { mode, language: 'en', ...(beamSize ? { beamSize } : {}) });
    const m = wordEditsEn(c.text, r.text);
    const d = (perDomain[c.domain] ??= { clips: 0, edits: 0, words: 0, ms: 0, audioS: 0 });
    d.clips++; d.edits += m.edits; d.words += m.words; d.ms += r.totalMs; d.audioS += c.dur;
    totEd += m.edits; totW += m.words;
    totMs += r.totalMs; totEncMs += r.encode.totalMs; totDecMs += r.decodeMs; totTtft += r.ttftMs;
    totAudioS += c.dur; totToks += r.tokenIds.length + 1;
    perClip.push({ id: c.id, domain: c.domain, edits: m.edits, words: m.words, ref: c.text, hyp: r.text, ms: +r.totalMs.toFixed(1) });
  }

  const domainSummary = {};
  for (const [k, d] of Object.entries(perDomain)) {
    domainSummary[k] = {
      clips: d.clips,
      wer: +(d.edits / d.words * 100).toFixed(2),
      edits: d.edits,
      words: d.words,
      rtf: +(d.audioS * 1000 / d.ms).toFixed(1),
    };
  }
  const summary = {
    label,
    clips: suite.length,
    audioSec: +totAudioS.toFixed(1),
    werAll: +(totEd / totW * 100).toFixed(2),
    edits: totEd,
    words: totW,
    totalMs: +totMs.toFixed(0),
    encMs: +totEncMs.toFixed(0),
    decMs: +totDecMs.toFixed(0),
    meanTtftMs: +(totTtft / suite.length).toFixed(1),
    rtf: +(totAudioS * 1000 / totMs).toFixed(1),
    decTps: +(totToks / (totDecMs / 1000)).toFixed(0),
    domains: domainSummary,
  };
  return { summary, perClip };
}

// CLI entrypoint: run multilingual baseline on both DEV and TEST suites!
if (import.meta.url === `file://${process.argv[1]}`) {
  const mtWasm = new Uint8Array(fs.readFileSync('dist-wasm/whistle_mt.wasm'));
  const stWasm = new Uint8Array(fs.readFileSync('dist-wasm/whistle_st.wasm'));
  const cactBytes = new Uint8Array(fs.readFileSync('baseline/whistle.cact'));

  const devSuite = loadDiverseSuite('dev');
  const testSuite = loadDiverseSuite('test');
  console.log(`Loaded DEV=${devSuite.length} clips (${devSuite.reduce((s,c)=>s+c.dur,0).toFixed(1)}s) | TEST=${testSuite.length} clips (${testSuite.reduce((s,c)=>s+c.dur,0).toFixed(1)}s)`);

  const eng4 = new WhistleEngine(mtWasm, cactBytes, { threads: 4 });
  await eng4.startWorkers();
  eng4.transcribe(devSuite[0].pcm, { mode: 'hybrid' }); // warmup

  const out = {};
  for (const [splitName, suite] of [['dev', devSuite], ['test', testSuite]]) {
    console.log(`\n=== MULTILINGUAL BASELINE (lang=en, 16.92 MB) on ${splitName.toUpperCase()} (${suite.length} clips) ===`);
    for (const cfg of [
      { label: 'Multilingual 4T Hybrid-B4', mode: 'hybrid', beamSize: 4 },
      { label: 'Multilingual 4T Beam-5',    mode: 'beam',   beamSize: 5 },
      { label: 'Multilingual 4T Greedy/Spec', mode: 'speculative' },
    ]) {
      const { summary } = evalEngineOnSuite(eng4, suite, cfg);
      out[`${splitName}_${cfg.mode}`] = summary;
      const domStr = Object.entries(summary.domains).map(([k, v]) => `${k.replace('librispeech_', 'ls_').replace('peoples_', 'ps_').replace('english_', '')}=${v.wer.toFixed(1)}%`).join(' ');
      console.log(`${cfg.label.padEnd(28)} | WER=${summary.werAll.toFixed(2)}% (${summary.edits}/${summary.words}) | ${summary.totalMs}ms (enc=${summary.encMs} dec=${summary.decMs}) | ${summary.rtf}x RT | ${summary.decTps} tok/s | TTFT=${summary.meanTtftMs}ms`);
      console.log(`  Domains: ${domStr}`);
    }
  }
  await eng4.dispose();

  const eng1 = new WhistleEngine(stWasm, cactBytes, { threads: 1 });
  eng1.transcribe(devSuite[0].pcm, { mode: 'hybrid' });
  const { summary: s1 } = evalEngineOnSuite(eng1, testSuite, { label: 'Multilingual 1T Hybrid-B4', mode: 'hybrid', beamSize: 4 });
  out.test_hybrid_1t = s1;
  console.log(`\nMultilingual 1T Hybrid-B4    | WER=${s1.werAll.toFixed(2)}% (${s1.edits}/${s1.words}) | ${s1.totalMs}ms | ${s1.rtf}x RT | ${s1.decTps} tok/s | TTFT=${s1.meanTtftMs}ms`);
  await eng1.dispose();

  fs.writeFileSync('bench/en_diverse_baseline.json', JSON.stringify(out, null, 2));
  console.log('\nSaved bench/en_diverse_baseline.json');
}
