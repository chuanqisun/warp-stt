import fs from 'node:fs';
import { WhistleEngine } from '../dist/engine-entry.js';
import { evalEngineOnSuite, loadDiverseSuite } from './eval_en_diverse.mjs';

const args = process.argv.slice(2);
const split = args.includes('--test') ? 'test' : 'dev';
const models = args.filter((a) => !a.startsWith('--'));
if (models.length === 0) {
  console.error('Usage: node bench/eval_model_dev.mjs [--test] <model1.cact> [model2.cact ...]');
  process.exit(1);
}

const mtWasm = new Uint8Array(fs.readFileSync('dist-wasm/whistle_mt.wasm'));
const suite = loadDiverseSuite(split);

for (const modelPath of models) {
  const cactBytes = new Uint8Array(fs.readFileSync(modelPath));
  const mb = (cactBytes.byteLength / 1e6).toFixed(2);
  const eng = new WhistleEngine(mtWasm, cactBytes, { threads: 4 });
  await eng.startWorkers();
  eng.transcribe(suite[0].pcm, { mode: 'hybrid' }); // warmup

  console.log(`\n=== ${modelPath} (${mb} MB, RAM=${(eng.totalMemBytes / 1048576).toFixed(1)} MB) on ${split.toUpperCase()} (${suite.length} clips) ===`);
  for (const cfg of [
    { label: '4T Hybrid-B4', mode: 'hybrid', beamSize: 4 },
    { label: '4T Beam-5', mode: 'beam', beamSize: 5 },
    { label: '4T Greedy', mode: 'greedy' },
  ]) {
    const { summary } = evalEngineOnSuite(eng, suite, cfg);
    const domStr = Object.entries(summary.domains)
      .map(([k, v]) => `${k.replace('librispeech_', 'ls_').replace('peoples_', 'ps_').replace('english_', '')}=${v.wer.toFixed(1)}%`)
      .join(' ');
    console.log(
      `${cfg.label.padEnd(16)} | WER=${summary.werAll.toFixed(2)}% (${summary.edits}/${summary.words}) | ` +
      `${summary.totalMs}ms (enc=${summary.encMs} dec=${summary.decMs}) | ${summary.rtf}x RT | ${summary.decTps} tok/s | TTFT=${summary.meanTtftMs}ms`,
    );
    console.log(`  Domains: ${domStr}`);
  }
  await eng.dispose();
}
