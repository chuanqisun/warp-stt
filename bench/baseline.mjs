import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { loadManifest, wordEdits } from './metrics.mjs';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');

async function main() {
  const jsText = fs.readFileSync(path.join(ROOT, 'baseline/cactus.js'), 'utf8');
  const wasmBuf = new Uint8Array(fs.readFileSync(path.join(ROOT, 'baseline/cactus.wasm')));
  const modelBuf = new Uint8Array(fs.readFileSync(path.join(ROOT, 'baseline/whistle.cact')));

  const req = createRequire(import.meta.url);
  const createCactus = new Function('require', '__dirname', '__filename', jsText + '\nreturn createCactus;')(req, path.join(ROOT, 'baseline'), path.join(ROOT, 'baseline/cactus.js'));
  const t0 = performance.now();
  const mod = await createCactus({ wasmBinary: wasmBuf });
  const initMs = performance.now() - t0;

  const t1 = performance.now();
  const mptr = mod._malloc(modelBuf.length);
  mod.HEAPU8.set(modelBuf, mptr);
  const rc = mod._cactus_load(mptr, BigInt(modelBuf.length));
  const loadMs = performance.now() - t1;
  if (rc < 0) throw new Error('cactus_load failed');

  const outCap = 1 << 18;
  const outPtr = mod._malloc(outCap);
  const enBytes = new TextEncoder().encode('en\0');
  const enPtr = mod._malloc(enBytes.length);
  mod.HEAPU8.set(enBytes, enPtr);

  const clips = loadManifest(ROOT);

  // Warmup on clip 0
  {
    const pcm = clips[0].pcm;
    const p = mod._malloc(pcm.byteLength);
    mod.HEAPU8.set(new Uint8Array(pcm.buffer), p);
    mod._cactus_transcribe(p, pcm.length, enPtr, 0, 0, outPtr, outCap);
    mod._free(p);
  }

  function runClipMode(langPtr, label) {
    let cleanEd = 0, cleanW = 0, otherEd = 0, otherW = 0;
    let totalDur = 0, totalWall = 0, totalEnc = 0, totalTtft = 0, sumTps = 0, wrongLang = 0;
    const rows = [];
    for (const c of clips) {
      const p = mod._malloc(c.pcm.byteLength);
      mod.HEAPU8.set(new Uint8Array(c.pcm.buffer), p);

      const esz = mod._cactus_embed(0, p, c.pcm.length, 0, 0);
      const eo = mod._malloc(esz * 4);
      const te = performance.now();
      mod._cactus_embed(0, p, c.pcm.length, eo, esz);
      const encMs = performance.now() - te;
      mod._free(eo);

      const ts = performance.now();
      mod._cactus_transcribe(p, c.pcm.length, langPtr, 0, 0, outPtr, outCap);
      const wallMs = performance.now() - ts;
      mod._free(p);

      const res = JSON.parse(mod.UTF8ToString(outPtr));
      const { edits, words } = wordEdits(c.text, res.text);
      if (c.split === 'clean') { cleanEd += edits; cleanW += words; }
      else { otherEd += edits; otherW += words; }
      if (res.language !== 'en') wrongLang++;

      totalDur += c.dur;
      totalWall += wallMs;
      totalEnc += encMs;
      totalTtft += res.ttft_ms;
      sumTps += res.decode_tps;
      rows.push({
        id: c.id, split: c.split, dur: c.dur, enc_ms: +encMs.toFixed(1),
        ttft_ms: +res.ttft_ms.toFixed(1), dec_tps: +res.decode_tps.toFixed(1),
        wall_ms: +wallMs.toFixed(1), lang: res.language, edits, words,
        wer: +(100 * edits / words).toFixed(2), ref: c.text, hyp: res.text,
      });
    }
    const summary = {
      label,
      clean_wer: +(100 * cleanEd / cleanW).toFixed(2),
      other_wer: +(100 * otherEd / otherW).toFixed(2),
      total_wer: +(100 * (cleanEd + otherEd) / (cleanW + otherW)).toFixed(2),
      wrong_lang: wrongLang,
      total_dur_s: +totalDur.toFixed(1),
      total_wall_ms: +totalWall.toFixed(1),
      total_enc_ms: +totalEnc.toFixed(1),
      mean_ttft_ms: +(totalTtft / clips.length).toFixed(1),
      mean_dec_tps: +(sumTps / clips.length).toFixed(1),
      rtf: +(totalWall / 1000 / totalDur).toFixed(4),
      rows,
    };
    console.log(`\n=== ${label} ===`);
    console.log(`  WER: clean=${summary.clean_wer}% | other=${summary.other_wer}% | ALL=${summary.total_wer}% (wrong_lang=${wrongLang})`);
    console.log(`  Speed: wall=${summary.total_wall_ms}ms for ${summary.total_dur_s}s audio (RTF=${summary.rtf}, ${(1/summary.rtf).toFixed(1)}x RT)`);
    console.log(`  Breakdown: enc=${summary.total_enc_ms}ms (${(100*totalEnc/totalWall).toFixed(1)}%) | mean TTFT=${summary.mean_ttft_ms}ms | mean decode=${summary.mean_dec_tps} tok/s`);
    return summary;
  }

  function runStreamMode(langPtr, label) {
    let cleanEd = 0, cleanW = 0, otherEd = 0, otherW = 0;
    let maxPass = 0, sumPass = 0, nPass = 0, sumFirstPending = 0, sumFirstCommit = 0;
    const rows = [];
    for (const c of clips) {
      let committed = [];
      let firstPendingMs = null, firstCommitMs = null;
      const chunkSz = 16000; // 1.0s chunks, identical to browser demo
      for (let off = 0; off < c.pcm.length; off += chunkSz) {
        const ch = c.pcm.subarray(off, Math.min(off + chunkSz, c.pcm.length));
        const cp = mod._malloc(ch.byteLength);
        mod.HEAPU8.set(new Uint8Array(ch.buffer, ch.byteOffset, ch.byteLength), cp);
        const ts = performance.now();
        mod._cactus_stream_transcribe_process(cp, ch.length, langPtr, 0, outPtr, outCap);
        const ms = performance.now() - ts;
        mod._free(cp);
        const res = JSON.parse(mod.UTF8ToString(outPtr));
        if (res.text && res.text.trim()) committed.push(res.text.trim());
        const audioPosMs = ((off + ch.length) / 16000) * 1000;
        if (firstPendingMs === null && ((res.pending && res.pending.trim()) || (res.text && res.text.trim()))) {
          firstPendingMs = audioPosMs + ms;
        }
        if (firstCommitMs === null && res.text && res.text.trim()) {
          firstCommitMs = audioPosMs + ms;
        }
        sumPass += ms; nPass++;
        if (ms > maxPass) maxPass = ms;
      }
      mod._cactus_stream_transcribe_stop(outPtr, outCap);
      const tail = JSON.parse(mod.UTF8ToString(outPtr));
      if (tail.text && tail.text.trim()) committed.push(tail.text.trim());
      if (firstCommitMs === null) firstCommitMs = c.dur * 1000;
      if (firstPendingMs === null) firstPendingMs = c.dur * 1000;
      sumFirstPending += firstPendingMs;
      sumFirstCommit += firstCommitMs;

      const hyp = committed.join(' ');
      const { edits, words } = wordEdits(c.text, hyp);
      if (c.split === 'clean') { cleanEd += edits; cleanW += words; }
      else { otherEd += edits; otherW += words; }
      rows.push({ id: c.id, dur: c.dur, edits, words, firstPendingMs: Math.round(firstPendingMs), firstCommitMs: Math.round(firstCommitMs), hyp });
    }
    const summary = {
      label,
      clean_wer: +(100 * cleanEd / cleanW).toFixed(2),
      other_wer: +(100 * otherEd / otherW).toFixed(2),
      total_wer: +(100 * (cleanEd + otherEd) / (cleanW + otherW)).toFixed(2),
      mean_pass_ms: +(sumPass / nPass).toFixed(1),
      max_pass_ms: +maxPass.toFixed(1),
      total_passes: nPass,
      total_compute_ms: +sumPass.toFixed(1),
      mean_first_pending_ms: +(sumFirstPending / clips.length).toFixed(0),
      mean_first_commit_ms: +(sumFirstCommit / clips.length).toFixed(0),
      rows,
    };
    console.log(`\n=== ${label} ===`);
    console.log(`  WER: clean=${summary.clean_wer}% | other=${summary.other_wer}% | ALL=${summary.total_wer}%`);
    console.log(`  Pass latency: mean=${summary.mean_pass_ms}ms | max=${summary.max_pass_ms}ms (${nPass} passes, total compute=${summary.total_compute_ms}ms)`);
    console.log(`  Time to 1st output (audio+compute): pending=${summary.mean_first_pending_ms}ms | commit=${summary.mean_first_commit_ms}ms`);
    return summary;
  }

  console.log(`Baseline cactus.wasm v4.2.2 (${(wasmBuf.length/1024).toFixed(1)} KB) + whistle.cact (${(modelBuf.length/1e6).toFixed(2)} MB)`);
  console.log(`Init=${initMs.toFixed(1)}ms, Load=${loadMs.toFixed(1)}ms, Clips=${clips.length}`);

  const autoRes = runClipMode(0, 'Clip mode: auto-detect (demo default)');
  const enRes = runClipMode(enPtr, 'Clip mode: forced language="en"');
  const streamRes = runStreamMode(enPtr, 'Stream mode: 1s chunks, language="en"');

  const out = {
    meta: { wasm_bytes: wasmBuf.length, model_bytes: modelBuf.length, init_ms: +initMs.toFixed(1), load_ms: +loadMs.toFixed(1), heap_mb: +(mod.HEAPU8.byteLength/1048576).toFixed(1) },
    clip_auto: autoRes,
    clip_en: enRes,
    stream_en: streamRes,
  };
  fs.writeFileSync(path.join(ROOT, 'bench/baseline_results.json'), JSON.stringify(out, null, 2));
  console.log(`\nPeak WASM heap: ${out.meta.heap_mb} MB. Saved bench/baseline_results.json`);
}

main().catch((e) => { console.error(e); process.exit(1); });
