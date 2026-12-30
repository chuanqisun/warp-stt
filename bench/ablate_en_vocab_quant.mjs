import fs from 'node:fs';
import {
  parseCactModel,
  f16ToF32,
  WhistleEngine,
} from '../dist/engine-entry.js';
import { loadDiverseSuite, evalEngineOnSuite } from './eval_en_diverse.mjs';

const mtWasm = new Uint8Array(fs.readFileSync('dist-wasm/whistle_mt.wasm'));
const origCact = new Uint8Array(fs.readFileSync('baseline/whistle.cact'));
const model = parseCactModel(origCact);
const tok = model.tokenizer;
const devSuite = loadDiverseSuite('dev');
console.log(`Loaded DEV suite: ${devSuite.length} clips (${devSuite.reduce((s,c)=>s+c.dur,0).toFixed(1)}s)`);

// --- Build exact BPE encoder for disjoint English corpus scoring ---
const pieceToId = new Map();
for (let i = 0; i < 8192; i++) if (tok.types[i] === 0) pieceToId.set(tok.pieces[i], i);
const byteToId = new Int32Array(256);
for (let i = 0; i < 8192; i++) {
  if (tok.types[i] === 4) byteToId[parseInt(tok.pieces[i].slice(3, 5), 16)] = i;
}
const te = new TextEncoder();
function encodeBpe(text) {
  const norm = (tok.addDummy ? '▁' : '') + text.replace(/ /g, '▁');
  const syms = [];
  for (const ch of norm) {
    if (pieceToId.has(ch)) syms.push(ch);
    else for (const b of te.encode(ch)) syms.push(tok.pieces[byteToId[b]]);
  }
  while (syms.length > 1) {
    let bestScore = -Infinity, bestIdx = -1, bestMerged = '';
    for (let i = 0; i < syms.length - 1; i++) {
      const merged = syms[i] + syms[i + 1];
      const id = pieceToId.get(merged);
      if (id !== undefined && tok.scores[id] > bestScore) {
        bestScore = tok.scores[id]; bestIdx = i; bestMerged = merged;
      }
    }
    if (bestIdx === -1) break;
    syms.splice(bestIdx, 2, bestMerged);
  }
  return syms.map((s) => pieceToId.get(s) ?? (s.startsWith('<0x') ? byteToId[parseInt(s.slice(3, 5), 16)] : tok.unk));
}

// Load disjoint US + UK dictionaries + 15,635 disjoint English calibration sentences!
const dictWords = new Set();
for (const p of ['/usr/share/dict/american-english', '/usr/share/dict/british-english']) {
  if (!fs.existsSync(p)) continue;
  for (const line of fs.readFileSync(p, 'utf8').split('\n')) {
    const w = line.trim();
    if (!w || /[^a-zA-Z'-]/.test(w)) continue;
    dictWords.add(w.toLowerCase());
  }
}
const corpusLines = fs.readFileSync('data/en_diverse/en_corpus.txt', 'utf8').split('\n').filter(Boolean);
console.log(`Scoring 8,192 vocab & Engrams on ${corpusLines.length} disjoint English sentences + ${dictWords.size} dict words...`);

const corpusCounts = new Float64Array(8192);
const dictExact = new Uint8Array(8192);
const dictSub = new Uint8Array(8192);
const engHits = [new Float64Array(18432), new Float64Array(18432), new Float64Array(18432), new Float64Array(18432)];

for (const line of corpusLines) {
  const ids = [2, 8192, ...encodeBpe(line)];
  for (let i = 2; i < ids.length; i++) corpusCounts[ids[i]]++;
  // Also count lowercase version since LibriSpeech/AMI are UPPERCASE!
  if (line === line.toUpperCase()) {
    const lowIds = encodeBpe(line.toLowerCase());
    for (const id of lowIds) corpusCounts[id] += 1.0;
    const seq2 = [2, 8192, ...lowIds];
    for (let t = 0; t < seq2.length; t++) {
      let tab = 0;
      for (let oi = 0; oi < 2; oi++) {
        const ord = oi + 2;
        for (let h = 0; h < 2; h++) {
          if (t >= ord - 1) {
            let acc = Math.imul(0x9E3779B9, tab + 1) >>> 0;
            for (let k = 0; k < ord; k++) acc = Math.imul((acc ^ seq2[t - k]) >>> 0, 0x01000193) >>> 0;
            acc = (acc ^ (acc >>> 15)) >>> 0;
            engHits[tab][acc % 18432]++;
          }
          tab++;
        }
      }
    }
  } else {
    for (let t = 0; t < ids.length; t++) {
      let tab = 0;
      for (let oi = 0; oi < 2; oi++) {
        const ord = oi + 2;
        for (let h = 0; h < 2; h++) {
          if (t >= ord - 1) {
            let acc = Math.imul(0x9E3779B9, tab + 1) >>> 0;
            for (let k = 0; k < ord; k++) acc = Math.imul((acc ^ ids[t - k]) >>> 0, 0x01000193) >>> 0;
            acc = (acc ^ (acc >>> 15)) >>> 0;
            engHits[tab][acc % 18432]++;
          }
          tab++;
        }
      }
    }
  }
}

// Fast dictionary membership & prefix/substring flags
const enNgrams4 = new Set();
for (const w of dictWords) {
  for (let i = 0; i + 4 <= w.length; i++) enNgrams4.add(w.slice(i, i + 4));
}
for (let i = 284; i < 8192; i++) {
  const p = tok.pieces[i];
  const clean = p.replaceAll('▁', '');
  const low = clean.toLowerCase();
  if (/^[a-z'-]+$/.test(low)) {
    if (dictWords.has(low)) { dictExact[i] = 1; dictSub[i] = 1; }
    else if (low.length <= 3) dictSub[i] = 1;
    else if (enNgrams4.has(low.slice(0, 4))) {
      for (const w of dictWords) {
        if (p.startsWith('▁') ? w.startsWith(low) : w.includes(low)) { dictSub[i] = 1; break; }
      }
    }
  }
}

// Score every token [0..8191] for English ASR keep-priority!
function buildRankedEnglishVocab(targetV) {
  const mustKeep = new Set([0, 1, 2, 3]); // pad, eos, bos, unk
  const scored = [];
  for (let i = 4; i < 8192; i++) {
    const t = tok.types[i];
    const p = tok.pieces[i];
    if (t === 3) continue; // drop LLM tool tags (<think>, <tools>, etc.)
    if (t === 4) {
      const b = parseInt(p.slice(3, 5), 16);
      // Keep printable ASCII byte fallbacks (0x20..0x7e) so ANY unseen char can still be spelled!
      if (b >= 0x20 && b <= 0x7e) mustKeep.add(i);
      continue;
    }
    const clean = p.replaceAll('▁', '');
    // Drop non-ASCII diacritics
    if ([...clean].some((c) => c.charCodeAt(0) > 127)) continue;
    // Drop JSON / code syntax junk
    if (/[{}\[\]\\<>|`~^_=]/.test(clean) || /["':,]{2,}/.test(clean) || (clean.length > 1 && /^["'.,:;!?()-]+$/.test(clean) && !['...','--'].includes(clean))) continue;
    // Must-keep single ASCII characters, digits, and standard speech punctuation
    if (clean.length <= 1 || /^▁?[a-zA-Z0-9]$/.test(p) || /^▁?[.,?!;:'"%-]$/.test(p)) {
      mustKeep.add(i);
      continue;
    }
    // Composite English relevance score: corpus frequency + dictionary exact/substring bonus!
    const c = corpusCounts[i];
    let score = Math.log1p(c) * 10.0;
    if (dictExact[i]) score += 15.0;
    else if (dictSub[i]) score += 4.0;
    else if (/^\d+$/.test(clean)) score += 8.0; // numbers (10, 20, 1990, etc.)
    else if (c === 0) score -= 50.0; // pure foreign word with 0 English hits!
    scored.push({ id: i, score, c, piece: p });
  }
  scored.sort((a, b) => b.score - a.score);
  const keep = Array.from(mustKeep);
  for (const item of scored) {
    if (keep.length >= targetV) break;
    if (targetV === 9999 && item.score < 0) continue; // natural linguistic cutoff
    keep.push(item.id);
  }
  keep.sort((a, b) => a - b);
  return keep;
}

// Helper to test any custom vocabKeepIds using a fast subclass/patched WhistleEngine or prototype whistle_engine.mjs
// Remember prototype src/whistle_engine.mjs already accepts `vocabKeepIds` directly!
import { WhistleEngine as ProtoEngine } from '../src/whistle_engine.mjs';

async function evalCustom(label, cactBuf, vocabKeepIds = null) {
  const e = new ProtoEngine(mtWasm, cactBuf, { threads: 4, vocabKeepIds });
  await e.startWorkers();
  e.transcribeHybridSpecBeam(devSuite[0].pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 });
  let totEd = 0, totW = 0, totMs = 0, totDec = 0, totEnc = 0, totAudio = 0, totToks = 0;
  const perDom = {};
  for (const c of devSuite) {
    const r = e.transcribeHybridSpecBeam(c.pcm, { beamSize: 4, probThresh: 0.80, collapseMargin: 2.0, collapseStreak: 2, specK: 6 });
    const { wordEditsEn } = await import('./eval_en_diverse.mjs');
    const m = wordEditsEn(c.text, r.text);
    const d = (perDom[c.domain] ??= { e: 0, w: 0 });
    d.e += m.edits; d.w += m.words;
    totEd += m.edits; totW += m.words; totMs += r.totalMs; totDec += r.decMs; totEnc += r.enc.totalMs; totAudio += c.dur; totToks += r.ids.length + 1;
  }
  await e.close();
  const wer = totEd / totW * 100;
  const rtf = totAudio * 1000 / totMs;
  const tps = totToks / (totDec / 1000);
  const domStr = Object.entries(perDom).map(([k, v]) => `${k.replace('ls_dev_', 'ls_').replace('_dev', '')}=${(v.e/v.w*100).toFixed(1)}%`).join(' ');
  console.log(`${label.padEnd(42)} | WER=${wer.toFixed(2)}% (${String(totEd).padStart(3)}/${totW}) | ${String(Math.round(totMs)).padStart(4)}ms (enc=${String(Math.round(totEnc)).padStart(4)} dec=${String(Math.round(totDec)).padStart(4)}) | ${rtf.toFixed(1).padStart(5)}x RT | ${String(Math.round(tps)).padStart(4)} tok/s | ${domStr}`);
  return { label, wer: +wer.toFixed(2), edits: totEd, words: totW, totalMs: Math.round(totMs), encMs: Math.round(totEnc), decMs: Math.round(totDec), rtf: +rtf.toFixed(1), tps: Math.round(tps), perDom };
}

// Helper: float32 -> fp16 uint16
function f32ToF16(val) {
  const f32 = new Float32Array([val]);
  const u32 = new Uint32Array(f32.buffer)[0];
  const s = (u32 >> 16) & 0x8000;
  let e = ((u32 >> 23) & 0xff) - 112;
  let m = u32 & 0x7fffff;
  if (e <= 0) {
    if (e < -10) return s;
    m = (m | 0x800000) >> (1 - e);
    return s | ((m + 0x1000) >> 13);
  }
  if (e >= 31) return s | 0x7c00;
  return s | (e << 10) | ((m + 0x1000) >> 13);
}

// --- Mutators to create test .cact buffers in memory! ---
function mutateCact(fn) {
  const copy = new Uint8Array(origCact);
  const dv = new DataView(copy.buffer, copy.byteOffset, copy.byteLength);
  fn(copy, dv);
  return copy;
}

// 1-bit sign projection on an Engram CQ2 table (maps code 0,1 -> cb2[0] or cb2[1] equivalent sign? Wait:
// In WASM, dequant_cq2_group128 multiplies norm * cb2[code]!
// To simulate EXACT 1-bit {-1, +1} * opt_scale WITHOUT changing WASM yet:
// Note cb2 = [-1.5105, -0.4528, +0.4528, +1.5105] (symmetric!).
// Mapping codes {0,1} -> code 1 (-0.4528) and {2,3} -> code 2 (+0.4528) makes EVERY weight STRICTLY ±1 * (0.4528 * new_norm)!!
// Optimal scale `new_norm` minimizes ||orig - new_norm * (±0.4528)||^2 -> new_norm = orig_norm * (mean(|cb2[code]|) / 0.4528)!
function apply1BitEngram(copy, dv, siteIndices, tabs) {
  const cb2 = model.cb2;
  const cPos = cb2[2]; // +0.4528
  for (const recIdx of siteIndices) {
    const r = model.recs[recIdx];
    const pOff = r.toff;
    const nOff = r.toff + 73728 * 32;
    for (const tab of tabs) {
      for (let s = 0; s < 18432; s++) {
        const row = tab * 18432 + s;
        const rb = pOff + row * 32;
        const origNorm = f16ToF32(dv.getUint16(nOff + row * 2, true));
        let absSum = 0;
        for (let b = 0; b < 32; b++) {
          const byte = copy[rb + b];
          let outB = 0;
          for (let k = 0; k < 4; k++) {
            const code = (byte >> (k * 2)) & 3;
            absSum += Math.abs(cb2[code]);
            const binCode = code >= 2 ? 2 : 1; // strictly ±cPos (1 bit/weight!)
            outB |= binCode << (k * 2);
          }
          copy[rb + b] = outB;
        }
        const optNorm = origNorm * ((absSum / 128) / cPos);
        dv.setUint16(nOff + row * 2, f32ToF16(optNorm), true);
      }
    }
  }
}

// Zero out specific Engram sub-tables
function zeroEngramTabs(copy, dv, siteIndices, tabs) {
  for (const recIdx of siteIndices) {
    const r = model.recs[recIdx];
    const nOff = r.toff + 73728 * 32;
    for (const tab of tabs) {
      for (let s = 0; s < 18432; s++) {
        dv.setUint16(nOff + (tab * 18432 + s) * 2, 0, true);
      }
    }
  }
}

// Closed-form English-frequency-weighted Engram shrinking: 18432 -> M (exact divisor of 18432!)
// Each merged bucket b in [0..M-1] is the English-frequency-weighted average of teacher buckets {b, b+M, b+2M, ...}, re-quantized to CQ2 (or 1-bit)!
function shrinkEngramFreqWeighted(copy, dv, M, use1Bit = false) {
  const cb2 = model.cb2;
  const cPos = cb2[2];
  for (const recIdx of [228, 232]) {
    const r = model.recs[recIdx];
    const pOff = r.toff;
    const nOff = r.toff + 73728 * 32;
    const folds = 18432 / M;
    const avg = new Float64Array(128);
    for (let tab = 0; tab < 4; tab++) {
      for (let b0 = 0; b0 < M; b0++) {
        avg.fill(0);
        let wSum = 0;
        for (let f = 0; f < folds; f++) {
          const slot = b0 + f * M;
          const w = engHits[tab][slot] + 1e-4; // small tie-breaker if none hit
          wSum += w;
          const row = tab * 18432 + slot;
          const nm = f16ToF32(dv.getUint16(nOff + row * 2, true));
          const rb = pOff + row * 32;
          for (let byteIdx = 0; byteIdx < 32; byteIdx++) {
            const byte = origCact[rb + byteIdx];
            avg[byteIdx * 4 + 0] += w * nm * cb2[byte & 3];
            avg[byteIdx * 4 + 1] += w * nm * cb2[(byte >> 2) & 3];
            avg[byteIdx * 4 + 2] += w * nm * cb2[(byte >> 4) & 3];
            avg[byteIdx * 4 + 3] += w * nm * cb2[(byte >> 6) & 3];
          }
        }
        // Normalize average vector and compute L2 norm / optimal quantization
        let sq = 0, absS = 0;
        for (let d = 0; d < 128; d++) {
          avg[d] /= wSum;
          sq += avg[d] * avg[d];
          absS += Math.abs(avg[d]);
        }
        const rms = Math.sqrt(sq / 128) || 1e-6;
        const packedRow = new Uint8Array(32);
        let outNorm = rms;
        if (use1Bit) {
          outNorm = (absS / 128) / cPos;
          for (let byteIdx = 0; byteIdx < 32; byteIdx++) {
            let outB = 0;
            for (let k = 0; k < 4; k++) {
              const code = avg[byteIdx * 4 + k] >= 0 ? 2 : 1;
              outB |= code << (k * 2);
            }
            packedRow[byteIdx] = outB;
          }
        } else {
          // Lloyd-Max CQ2 quantization matching cb2 centroids
          let num = 0, den = 0;
          const codes = new Uint8Array(128);
          for (let d = 0; d < 128; d++) {
            const x = avg[d] / rms;
            const c = x < -0.9816 ? 0 : x < 0 ? 1 : x < 0.9816 ? 2 : 3;
            codes[d] = c;
            num += avg[d] * cb2[c];
            den += cb2[c] * cb2[c];
          }
          outNorm = den > 0 ? num / den : rms;
          for (let byteIdx = 0; byteIdx < 32; byteIdx++) {
            packedRow[byteIdx] = codes[byteIdx * 4] | (codes[byteIdx * 4 + 1] << 2) | (codes[byteIdx * 4 + 2] << 4) | (codes[byteIdx * 4 + 3] << 6);
          }
        }
        const normF16 = f32ToF16(outNorm);
        // Replicate into all folded slots so acc % 18432 === (acc % M) identically!
        for (let f = 0; f < folds; f++) {
          const row = tab * 18432 + b0 + f * M;
          copy.set(packedRow, pOff + row * 32);
          dv.setUint16(nOff + row * 2, normF16, true);
        }
      }
    }
  }
}

// Simulate CQ4 -> CQ2 on Embedding/LM-head (maps each 4-bit centroid to nearest 2-bit-like subset of 4 centroids!)
function quantizeEmbTo2Bit(copy, dv) {
  const emb = model.recs[0];
  const cb4 = model.cb4;
  // Pick 4 symmetric CQ4 centroids matching Lloyd-Max 2-bit levels: indices {1, 5, 10, 14}
  // Check actual cb4 values: cb4[1]~-1.5, cb4[5]~-0.45, cb4[10]~+0.45, cb4[14]~+1.5
  const c4 = [1, 5, 10, 14];
  const map4to2 = new Uint8Array(16);
  for (let i = 0; i < 16; i++) {
    let best = c4[0], bd = Infinity;
    for (const c of c4) {
      const d = Math.abs(cb4[i] - cb4[c]);
      if (d < bd) { bd = d; best = c; }
    }
    map4to2[i] = best;
  }
  const pOff = emb.toff;
  for (let b = 0; b < 8199 * 256; b++) {
    const byte = copy[pOff + b];
    copy[pOff + b] = map4to2[byte & 15] | (map4to2[byte >> 4] << 4);
  }
}

// Simulate FP16 -> INT8 on all 24 HadaMLP blocks (0.70 MB -> 0.35 MB)
function quantizeHadaMlpInt8(copy, dv) {
  const hadaIdxs = [];
  for (let l = 0; l < 8; l++) {
    const db = 1 + l * 27;
    for (let k = 14; k <= 26; k++) hadaIdxs.push(db + k);
    const eb = 319 + l * 43;
    for (let k = 17; k <= 42; k++) hadaIdxs.push(eb + k);
  }
  for (const idx of hadaIdxs) {
    const r = model.recs[idx];
    const n = r.nbytes >> 1;
    let amax = 0;
    for (let i = 0; i < n; i++) amax = Math.max(amax, Math.abs(f16ToF32(dv.getUint16(r.toff + i * 2, true))));
    const sc = amax / 127.0 || 1e-6;
    for (let i = 0; i < n; i++) {
      const v = f16ToF32(dv.getUint16(r.toff + i * 2, true));
      const q = Math.round(v / sc) * sc;
      dv.setUint16(r.toff + i * 2, f32ToF16(q), true);
    }
  }
}

const results = [];
console.log('\n=== AXIS 0: BASELINE (100-clip 5-domain DEV suite, 16.92 MB) ===');
results.push(await evalCustom('0. Baseline Multilingual (V=8192, 16.9MB)', origCact, null));

console.log('\n=== AXIS 1: ENGLISH-ONLY VOCAB & LM-HEAD PRUNING ===');
for (const targetV of [6720, 5632, 4864, 4096, 3584, 3072, 2560]) {
  const keep = buildRankedEnglishVocab(targetV);
  const embSavedMB = ((8192 - keep.length) * 264) / 1e6;
  results.push(await evalCustom(`1. Vocab V=${keep.length} (-${embSavedMB.toFixed(2)}MB emb)`, origCact, keep));
}

console.log('\n=== AXIS 1b: EMBEDDING/LM-HEAD CQ4 -> CQ2 ===');
results.push(await evalCustom('1b. Emb CQ4->CQ2 (V=8192, -1.05MB)', mutateCact(quantizeEmbTo2Bit), null));
results.push(await evalCustom('1b. Emb CQ4->CQ2 + V=4096 (-1.62MB)', mutateCact(quantizeEmbTo2Bit), buildRankedEnglishVocab(4096)));

console.log('\n=== AXIS 2: ENGRAM COMPRESSION & ENGLISH DISTILLATION (5.014 MB target!) ===');
results.push(await evalCustom('2a. Drop 3-gram tabs 2,3 (-2.51MB)', mutateCact((c, d) => zeroEngramTabs(c, d, [228, 232], [2, 3]))));
results.push(await evalCustom('2a. Drop 2nd hash head 1,3 (-2.51MB)', mutateCact((c, d) => zeroEngramTabs(c, d, [228, 232], [1, 3]))));
results.push(await evalCustom('2a. Drop Site 0 L3 only (-2.51MB)', mutateCact((c, d) => zeroEngramTabs(c, d, [228], [0, 1, 2, 3]))));
results.push(await evalCustom('2a. Drop Site 0 3-gram only (-1.25MB)', mutateCact((c, d) => zeroEngramTabs(c, d, [228], [2, 3]))));
results.push(await evalCustom('2b. 1-bit Engram ALL 8 tabs (-2.51MB)', mutateCact((c, d) => apply1BitEngram(c, d, [228, 232], [0, 1, 2, 3]))));
results.push(await evalCustom('2b. 1-bit Engram 3-gram only (-1.25MB)', mutateCact((c, d) => apply1BitEngram(c, d, [228, 232], [2, 3]))));
results.push(await evalCustom('2c. ReHash M=9216 CQ2 (-2.51MB)', mutateCact((c, d) => shrinkEngramFreqWeighted(c, d, 9216, false))));
results.push(await evalCustom('2c. ReHash M=6144 CQ2 (-3.34MB)', mutateCact((c, d) => shrinkEngramFreqWeighted(c, d, 6144, false))));
results.push(await evalCustom('2c. ReHash M=4608 CQ2 (-3.76MB)', mutateCact((c, d) => shrinkEngramFreqWeighted(c, d, 4608, false))));
results.push(await evalCustom('2c. ReHash M=9216 1-bit (-3.76MB)', mutateCact((c, d) => shrinkEngramFreqWeighted(c, d, 9216, true))));

console.log('\n=== AXIS 3: HADAMLP FP16 -> INT8 (-0.35MB) ===');
results.push(await evalCustom('3. HadaMLP FP16->INT8 (-0.35MB)', mutateCact(quantizeHadaMlpInt8)));

fs.writeFileSync('bench/en_ablation_dev_results.json', JSON.stringify(results, null, 2));
console.log('\nSaved bench/en_ablation_dev_results.json');
