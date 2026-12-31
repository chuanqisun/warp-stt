// SPDX-License-Identifier: Apache-2.0
// Reproducible end-to-end benchmark for `warp-stt`:
// Benchmarks Batch, Half-Duplex (zero-loss front-loading), and Full-Duplex (SimulAlign + StreamAtt)
// across LibriSpeech-24, 95-second continuous stream, and (when downloaded) the 280-clip 7-domain suite.

import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { brotliCompressSync, constants } from "node:zlib";
import { Transcriber, STT_SAMPLE_RATE } from "../dist/engine-entry.js";
import { decodeWav } from "../dist/audio.js";

const ROOT = resolve(import.meta.dirname, "..");

const LS_CONTRACTIONS = [
  [/\bwon't\b/g, "will not"],
  [/\bcan't\b/g, "cannot"],
  [/\bshan't\b/g, "shall not"],
  [/n't\b/g, " not"],
  [/'re\b/g, " are"],
  [/'ve\b/g, " have"],
  [/'ll\b/g, " will"],
  [/'m\b/g, " am"],
  [/\bhe's\b/g, "he is"],
  [/\bshe's\b/g, "she is"],
  [/\bit's\b/g, "it is"],
  [/\bthat's\b/g, "that is"],
  [/\bthere's\b/g, "there is"],
  [/\bwhat's\b/g, "what is"],
  [/\bmr\./g, "mister"],
  [/\bmrs\./g, "missus"],
  [/\bdr\./g, "doctor"],
  [/\bst\./g, "saint"],
];

function normalize(s, expandContractions = false) {
  let out = String(s || "")
    .toLowerCase()
    .replace(/[\u2018\u2019`]/g, "'")
    .replace(/(\w)-(\w)/g, "$1 $2");
  if (expandContractions) {
    for (const [re, rep] of LS_CONTRACTIONS) out = out.replace(re, rep);
  }
  return out
    .replace(/[^a-z0-9'\s]/g, " ")
    .replace(/\s+'|'\s+|^'+|'+$/g, " ")
    .replace(/\b(uh|um|mm|hm|uhm)\b/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function wordEdits(ref, hyp, expandContractions = false) {
  const r = normalize(ref, expandContractions).split(" ").filter(Boolean);
  const h = normalize(hyp, expandContractions).split(" ").filter(Boolean);
  const n = r.length;
  const m = h.length;
  let prev = new Int32Array(m + 1);
  let curr = new Int32Array(m + 1);
  for (let j = 0; j <= m; j++) prev[j] = j;
  for (let i = 1; i <= n; i++) {
    curr[0] = i;
    for (let j = 1; j <= m; j++) {
      let v = Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (r[i - 1] === h[j - 1] ? 0 : 1));
      curr[j] = v;
    }
    [prev, curr] = [curr, prev];
  }
  return { edits: prev[m], words: n };
}

function loadClips(manifestPath, baseDir) {
  const items = JSON.parse(readFileSync(manifestPath, "utf8"));
  return items.map((c) => {
    const file = c.file || `${c.id}.wav`;
    const { pcm } = decodeWav(new Uint8Array(readFileSync(resolve(baseDir, file))));
    return { ...c, pcm, dur: c.dur ?? pcm.length / STT_SAMPLE_RATE };
  });
}

const mtWasm = new Uint8Array(readFileSync(resolve(ROOT, "dist-wasm/warp_stt_mt.wasm")));
const stWasm = new Uint8Array(readFileSync(resolve(ROOT, "dist-wasm/warp_stt_st.wasm")));
const modelBytes = new Uint8Array(readFileSync(resolve(ROOT, "models/whistle.cact")));

const br11 = (b) => brotliCompressSync(b, { params: { [constants.BROTLI_PARAM_QUALITY]: 11 } }).byteLength;
console.log(
  `WASM MT: ${(mtWasm.byteLength / 1024).toFixed(2)} KB (${(br11(mtWasm) / 1024).toFixed(2)} KB br11) | ` +
    `ST: ${(stWasm.byteLength / 1024).toFixed(2)} KB (${(br11(stWasm) / 1024).toFixed(2)} KB br11)`,
);

const ls24 = loadClips(resolve(ROOT, "data/librispeech/manifest.json"), resolve(ROOT, "data/librispeech"));
const clean10 = ls24.filter((c) => c.split === "clean").slice(0, 10);
const gap = Math.round(0.35 * STT_SAMPLE_RATE);
const cont95 = new Float32Array(clean10.reduce((s, c) => s + c.pcm.length + gap, 0));
for (let i = 0, off = 0; i < clean10.length; i++) {
  cont95.set(clean10[i].pcm, off);
  off += clean10[i].pcm.length + gap;
}
const cont95Ref = clean10.map((c) => c.text).join(" ");

const diverseManifest = resolve(ROOT, "data/en_diverse/manifest.json");
const test280 = existsSync(diverseManifest) ? loadClips(diverseManifest, resolve(ROOT, "data/en_diverse")) : null;

async function runProfile(label, wasmBytes, threads) {
  const engine = new Transcriber(wasmBytes, modelBytes, { threads });
  await engine.startWorkers();
  engine.transcribe(ls24[0].pcm, { timestamps: true }); // warmup

  // 1. Batch LS-24
  let ed24 = 0,
    w24 = 0,
    ms24 = 0,
    sec24 = 0;
  for (const c of ls24) {
    const r = engine.transcribe(c.pcm);
    const m = wordEdits(c.text, r.text, true);
    ed24 += m.edits;
    w24 += m.words;
    ms24 += r.totalMs;
    sec24 += c.dur;
  }

  // 2. Half-Duplex LS-24 (verifying 0.00% WER regression) & 95s continuous stream (verifying front-loading)
  let hdEd24 = 0,
    hdW24 = 0;
  const chunk = Math.round(0.25 * STT_SAMPLE_RATE);
  for (const c of ls24) {
    const s = engine.createSession({ mode: "half-duplex" });
    for (let off = 0; off < c.pcm.length; off += chunk) s.push(c.pcm.subarray(off, Math.min(c.pcm.length, off + chunk)));
    const fin = s.finalize();
    const m = wordEdits(c.text, fin.text, true);
    hdEd24 += m.edits;
    hdW24 += m.words;
  }

  const batch95 = engine.transcribe(cont95);
  const batch95W = wordEdits(cont95Ref, batch95.text);

  const hd95 = engine.createSession({ mode: "half-duplex" });
  for (let off = 0; off < cont95.length; off += chunk) hd95.push(cont95.subarray(off, Math.min(cont95.length, off + chunk)));
  const hd95Fin = hd95.finalize();
  const hd95W = wordEdits(cont95Ref, hd95Fin.text);

  // 3. Full-Duplex 95s continuous stream (balanced preset)
  const fd95 = engine.createSession({ mode: "full-duplex", preset: "balanced" });
  for (let off = 0; off < cont95.length; off += chunk) fd95.push(cont95.subarray(off, Math.min(cont95.length, off + chunk)));
  const fd95Fin = fd95.finalize();
  const fd95W = wordEdits(cont95Ref, fd95Fin.committed);

  console.log(`\n=== ${label} (RAM ${(engine.modelInfo.totalMemBytes / 1048576).toFixed(1)} MB) ===`);
  console.log(`Batch LS-24      : ${((ed24 / w24) * 100).toFixed(2)}% (${ed24}/${w24}) @ ${((sec24 * 1000) / ms24).toFixed(1)}x RT (${ms24.toFixed(0)} ms)`);
  console.log(`Half-Duplex LS-24: ${((hdEd24 / hdW24) * 100).toFixed(2)}% (${hdEd24}/${hdW24}) [zero-loss parity]`);
  console.log(
    `Batch 95s (>30s) : ${((batch95W.edits / batch95W.words) * 100).toFixed(2)}% (${batch95W.edits}/${batch95W.words}) | total=${batch95.totalMs.toFixed(1)} ms`,
  );
  console.log(
    `Half-Duplex 95s  : ${((hd95W.edits / hd95W.words) * 100).toFixed(2)}% (${hd95W.edits}/${hd95W.words}) | finalize=${hd95Fin.stats.finalizeMs} ms (frontloaded ${hd95Fin.stats.frontloadedPasses} passes / ${hd95Fin.stats.frontloadedMs} ms)`,
  );
  console.log(
    `Full-Duplex 95s  : ${((fd95W.edits / fd95W.words) * 100).toFixed(2)}% (${fd95W.edits}/${fd95W.words}) | mean=${fd95Fin.stats.meanPassMs} ms max=${fd95Fin.stats.maxPassMs} ms trims=${fd95Fin.stats.trimCount} CPU=${fd95Fin.stats.cpuPercent}% misses=${fd95Fin.stats.realtimeMisses}`,
  );

  if (test280) {
    let ed280 = 0,
      w280 = 0,
      ms280 = 0,
      dec280 = 0,
      ttft280 = 0,
      sec280 = 0,
      toks280 = 0;
    for (const c of test280) {
      const r = engine.transcribe(c.pcm);
      const m = wordEdits(c.text, r.text, false);
      ed280 += m.edits;
      w280 += m.words;
      ms280 += r.totalMs;
      dec280 += r.decodeMs;
      ttft280 += r.ttftMs;
      sec280 += c.dur;
      toks280 += r.tokenIds.length + 1;
    }
    console.log(
      `Batch 280-clip 7D: ${((ed280 / w280) * 100).toFixed(2)}% (${ed280}/${w280}) @ ${((sec280 * 1000) / ms280).toFixed(1)}x RT | ` +
        `${Math.round((toks280 * 1000) / dec280)} tok/s | TTFT ${(ttft280 / test280.length).toFixed(1)} ms`,
    );
  }

  await engine.dispose();
}

await runProfile("4T MT (warp_stt_mt.wasm)", mtWasm, 4);
await runProfile("1T ST (warp_stt_st.wasm)", stWasm, 1);
