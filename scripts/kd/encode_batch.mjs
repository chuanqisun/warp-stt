/**
 * High-speed WASM batch encoder & teacher transcript generator for English KD cache!
 * Reads newline-delimited JSON `{ id, domain, wavPath, text }` from stdin,
 * runs Whistle 8L Conformer Encoder (4T Pure-WABT WASM @ ~3ms/clip!) + greedy teacher IDs,
 * and writes compact FP16 `enc_out` ([T_enc, 512]) + metadata JSON to output directory.
 */
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { decodeWav } from '../../dist/engine-entry.js';
import { WhistleEngine as ProtoEngine } from '../../src/whistle_engine.mjs';

const outDir = path.resolve(process.argv[2] || 'build/kd_cache');
fs.mkdirSync(outDir, { recursive: true });

const wasmBytes = new Uint8Array(fs.readFileSync('dist-wasm/whistle_mt.wasm'));
const cactBytes = new Uint8Array(fs.readFileSync('baseline/whistle.cact'));
const eng = new ProtoEngine(wasmBytes, cactBytes, { threads: 4 });
await eng.startWorkers();

// Helper: Float32Array -> Uint16Array (IEEE FP16)
const f32Tmp = new Float32Array(1);
const u32Tmp = new Uint32Array(f32Tmp.buffer);
function f32ToF16Array(src) {
  const dst = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) {
    f32Tmp[0] = src[i];
    const u = u32Tmp[0];
    const s = (u >> 16) & 0x8000;
    const e = ((u >> 23) & 0xff) - 112;
    const m = u & 0x7fffff;
    if (e <= 0) {
      dst[i] = e < -10 ? s : s | (((m | 0x800000) >> (1 - e)) + 0x1000) >> 13;
    } else if (e >= 31) {
      dst[i] = s | 0x7c00;
    } else {
      dst[i] = s | (e << 10) | ((m + 0x1000) >> 13);
    }
  }
  return dst;
}

const encBinPath = path.join(outDir, 'enc_fp16.bin');
const metaPath = path.join(outDir, 'meta.jsonl');
const encFd = fs.openSync(encBinPath, 'w');
const metaFd = fs.openSync(metaPath, 'w');

let byteOff = 0;
let count = 0;
const tStart = performance.now();

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of rl) {
  if (!line.trim()) continue;
  const item = JSON.parse(line);
  try {
    const wavBytes = new Uint8Array(fs.readFileSync(item.wavPath));
    const { pcm } = decodeWav(wavBytes);
    // Run Hybrid-B4 (which also populates pEncOut with the exact 8L Conformer encoder output!)
    const r = eng.transcribeHybridSpecBeam(pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 });
    const tEnc = r.enc.tEnc;
    const encF32 = new Float32Array(eng.buf, eng.pEncOut, tEnc * 512);
    const encF16 = f32ToF16Array(encF32);
    const buf = Buffer.from(encF16.buffer, encF16.byteOffset, encF16.byteLength);
    fs.writeSync(encFd, buf);

    const rec = {
      id: item.id,
      domain: item.domain,
      dur: +(pcm.length / 16000).toFixed(3),
      tEnc,
      encOffset: byteOff,
      text: item.text,
      teacherText: r.text,
      teacherIds: r.ids,
    };
    fs.writeSync(metaFd, JSON.stringify(rec) + '\n');
    byteOff += buf.byteLength;
    count++;
    if (count % 250 === 0) {
      console.error(`  [encode_batch] ${count} clips encoded (${(byteOff / 1e6).toFixed(1)} MB FP16) in ${((performance.now() - tStart) / 1000).toFixed(1)}s`);
    }
  } catch (err) {
    console.error(`  [warn] failed ${item.id}: ${err.message}`);
  }
}

fs.closeSync(encFd);
fs.closeSync(metaFd);
await eng.close();
console.error(`DONE encode_batch: ${count} clips, ${(byteOff / 1e6).toFixed(1)} MB in ${((performance.now() - tStart) / 1000).toFixed(1)}s`);
