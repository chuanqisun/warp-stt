import fs from 'node:fs';
import { WhistleEngine } from '../src/whistle_engine.mjs';
import { loadManifest } from './metrics.mjs';

const wasmBytes = fs.readFileSync('./build/whistle.wasm');
const cactBytes = fs.readFileSync('./baseline/whistle.cact');
const clips = loadManifest('.');

for (const threads of [1, 2, 4, 8]) {
  const eng = new WhistleEngine(wasmBytes, cactBytes, { threads });
  await eng.startWorkers();
  eng.transcribeGreedy(clips[0].pcm); // warmup
  let wall = 0, mel = 0, stem = 0, enc = 0, dec = 0, ttft = 0, toks = 0;
  for (const c of clips) {
    const r = eng.transcribeGreedy(c.pcm, { language: 'en', numLayers: 8 });
    wall += r.totalMs; mel += r.enc.melMs; stem += r.enc.stemMs; enc += r.enc.encMs;
    dec += r.decMs; ttft += r.ttftMs; toks += r.ids.length + 1;
  }
  console.log(`T=${threads} | wall=${wall.toFixed(1).padStart(6)}ms (${(13726/wall).toFixed(1)}x vs cactus, ${(158100/wall).toFixed(0)}x RT) | mel=${mel.toFixed(0)}ms stem=${stem.toFixed(0)}ms enc=${enc.toFixed(0)}ms dec=${dec.toFixed(0)}ms (${(toks/(dec/1000)).toFixed(0)} tok/s) | meanTTFT=${(ttft/clips.length).toFixed(1)}ms`);
  await eng.close();
}

console.log('\n=== MICRO-PROFILE OF INDIVIDUAL WAT OPS (T=63 frames = 5.0s clip, 1 thread) ===');
const eng1 = new WhistleEngine(wasmBytes, cactBytes, { threads: 1 });
const E = eng1.E;
const c = clips[2];
eng1.encode(c.pcm);
const timeUs = (fn, iters = 200) => {
  for (let i = 0; i < 10; i++) fn();
  const ts = [];
  for (let i = 0; i < iters; i++) { const t0 = performance.now(); fn(); ts.push((performance.now() - t0) * 1000); }
  ts.sort((a, b) => a - b);
  return ts[ts.length >> 1];
};
const ws = new Int32Array(eng1.buf, eng1.pWs, 24);
const ed = new DataView(eng1.buf, eng1.pEncDesc, 128);
const ld0 = ed.getInt32(0, true);
const ld0v = new DataView(eng1.buf, ld0, 128);
const dd = new DataView(eng1.buf, eng1.pDecDesc, 128);
const dld0 = dd.getInt32(0, true);
const dld0v = new DataView(eng1.buf, dld0, 160);

const tHadaEnc = timeUs(() => E.hadamard_mlp_add(ws[3], ld0v.getInt32(4, true), ed.getInt32(36, true), ed.getInt32(40, true), ws[2], ws[12], 63, 0.5), 40);
const tNormEnc = timeUs(() => E.zcrmsnorm_rows(ws[2], ld0v.getInt32(0, true), ws[3], 63, 512), 100);
const tWhtEnc  = timeUs(() => E.wht128_quant_groups(ws[3], ws[12], ws[13], ws[14], ws[15], 63, 512), 100);
const tGemmEnc = timeUs(() => E.hada_u7_gemm_mt(ld0v.getInt32(72, true), ld0v.getInt32(76, true), ws[13], ws[14], ws[15], ws[7], 1024, 63, 512, 10, 0, 1024), 40);
const tHadaDec = timeUs(() => E.hadamard_mlp_add(ws[3], dld0v.getInt32(116, true), dd.getInt32(36, true), dd.getInt32(40, true), ws[2], ws[12], 1, 1.0), 500);
const tLmDec   = timeUs(() => { E.wht128_quant_groups(ws[2], ws[12], ws[13], ws[14], ws[15], 1, 512); E.hada_u7_gemv8_mt(dd.getInt32(60, true), dd.getInt32(64, true), ws[13], ws[14], ws[15], eng1.pLogits, 512, 64, 0, eng1.vEff); }, 100);
const tDecFull = timeUs(() => E.run_decoder_step(0, eng1.pTokens, 10, 1, 63, eng1.pDecDesc, eng1.pWs, eng1.pCkAll, eng1.pCvAll, eng1.pLayers8, 8, 0, eng1.pLogits, 0), 100);
const tDec2L   = timeUs(() => E.run_decoder_step(0, eng1.pTokens, 10, 1, 63, eng1.pDecDesc, eng1.pWs, eng1.pCkAll, eng1.pCvAll, eng1.pLayers2, 2, 1, eng1.pLogits, 0), 100);
const tDecJ4   = timeUs(() => E.run_decoder_step(0, eng1.pTokens, 10, 4, 63, eng1.pDecDesc, eng1.pWs, eng1.pCkAll, eng1.pCvAll, eng1.pLayers8, 8, 0, eng1.pLogits, 0), 60);

console.log(`  ENC (T=63): 16x HadaMLP=${(16*tHadaEnc/1000).toFixed(2)}ms | 48x ZCRMSNorm=${(48*tNormEnc/1000).toFixed(2)}ms | 40x WHT=${(40*tWhtEnc/1000).toFixed(2)}ms | 1x pw1(1024x512)=${(tGemmEnc/1000).toFixed(2)}ms`);
console.log(`  DEC (J=1, T=63): full 8L step=${(tDecFull/1000).toFixed(3)}ms (${(1e6/tDecFull).toFixed(0)} tok/s) | 8x HadaMLP=${(8*tHadaDec/1000).toFixed(3)}ms | LM Head(8200)=${(tLmDec/1000).toFixed(3)}ms`);
console.log(`  DEC 2L draft (J=1): ${(tDec2L/1000).toFixed(3)}ms (${(1e6/tDec2L).toFixed(0)} tok/s, ${(tDecFull/tDec2L).toFixed(2)}x faster than 8L!)`);
console.log(`  DEC 8L verify (J=4): ${(tDecJ4/1000).toFixed(3)}ms (${(tDecJ4/tDecFull).toFixed(2)}x of J=1 for 4 tokens = ${(4e6/tDecJ4).toFixed(0)} tok/s!)`);
