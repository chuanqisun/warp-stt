import fs from 'node:fs';
import { parseCactModel, f16ToF32 } from '../dist/engine-entry.js';

const cactBytes = new Uint8Array(fs.readFileSync('baseline/whistle.cact'));
const m = parseCactModel(cactBytes);
const { dv, recs, cb2, cb4 } = m;

// 1. Analyze all 8 Engram sub-tables (2 sites x 4 sub-tables x 18,432 rows x 128 dims)
console.log('=== 1. Engram Sub-Table Energy & 1-Bit Quantization Cosine Similarity ===');
for (const [siteIdx, recIdx] of [[0, 228], [1, 232]]) {
  const r = recs[recIdx];
  const packedOff = r.toff;
  const normsOff = r.toff + 73728 * 32;
  for (let tab = 0; tab < 4; tab++) {
    let normSum = 0, normSqSum = 0;
    let cos1BitSum = 0;
    const sampleN = 2048;
    const stride = Math.floor(18432 / sampleN);
    for (let s = 0; s < sampleN; s++) {
      const row = tab * 18432 + s * stride;
      const nm = f16ToF32(dv.getUint16(normsOff + row * 2, true));
      normSum += nm;
      normSqSum += nm * nm;
      // Compute cosine similarity between exact CQ2 vector and its 1-bit sign projection!
      let dot = 0, nOrig = 0, nBin = 0;
      const rb = packedOff + row * 32;
      for (let b = 0; b < 32; b++) {
        const byte = cactBytes[rb + b];
        for (let k = 0; k < 4; k++) {
          const code = (byte >> (k * 2)) & 3;
          const v = cb2[code]; // {-1.51, -0.45, +0.45, +1.51}
          const sgn = code >= 2 ? 1.0 : -1.0;
          dot += v * sgn;
          nOrig += v * v;
          nBin += 1.0;
        }
      }
      cos1BitSum += dot / Math.sqrt(nOrig * nBin);
    }
    const meanNm = normSum / sampleN;
    const stdNm = Math.sqrt(normSqSum / sampleN - meanNm * meanNm);
    console.log(
      `  Site ${siteIdx} (L${siteIdx === 0 ? 3 : 7}) tab=${tab} (${tab < 2 ? '2-gram' : '3-gram'} h${tab & 1}) | meanNorm=${meanNm.toFixed(2)} std=${stdNm.toFixed(2)} | 1-bit cos=${(cos1BitSum / sampleN).toFixed(4)}`
    );
  }
}

// 2. Analyze Embedding CQ4 -> CQ2 cosine similarity
{
  const emb = recs[0];
  const packedOff = emb.toff;
  const normsOff = emb.toff + 8199 * 256;
  let cosCq2Sum = 0;
  for (let row = 284; row < 2284; row++) {
    let dot = 0, nOrig = 0, nQ = 0;
    for (let g = 0; g < 4; g++) {
      const nm = f16ToF32(dv.getUint16(normsOff + (row * 4 + g) * 2, true));
      // Best CQ2 code for each CQ4 value: map 0..15 -> 0..3 using thresholds
      for (let b = 0; b < 64; b++) {
        const byte = cactBytes[packedOff + row * 256 + g * 64 + b];
        for (const q4 of [byte & 15, byte >> 4]) {
          const v = cb4[q4] * nm;
          // Nearest cb2 centroid
          let bestV = cb2[0], bestD = Math.abs(cb4[q4] - cb2[0]);
          for (let c = 1; c < 4; c++) {
            const d = Math.abs(cb4[q4] - cb2[c]);
            if (d < bestD) { bestD = d; bestV = cb2[c]; }
          }
          const vq = bestV * nm;
          dot += v * vq; nOrig += v * v; nQ += vq * vq;
        }
      }
    }
    cosCq2Sum += dot / Math.sqrt(nOrig * nQ);
  }
  console.log(`\n=== 2. Embedding/LM-Head CQ4 -> CQ2 Cosine Similarity (2000 rows) ===`);
  console.log(`  Mean cosine sim (CQ4 -> CQ2): ${(cosCq2Sum / 2000).toFixed(4)} (halves emb size from 2.16 MB -> 1.11 MB before vocab pruning!)`);
}

// 3. Detailed Vocabulary Audit using American + British Dictionaries
const dictLower = new Set();
for (const p of ['/usr/share/dict/american-english', '/usr/share/dict/british-english']) {
  if (!fs.existsSync(p)) continue;
  for (const line of fs.readFileSync(p, 'utf8').split('\n')) {
    const w = line.trim();
    if (!w || /[^a-zA-Z'-]/.test(w)) continue;
    dictLower.add(w.toLowerCase());
  }
}

// Build fast substring index of all 3..5-char English n-grams from the 106K dictionary!
const enNgrams3 = new Set();
const enNgrams4 = new Set();
for (const w of dictLower) {
  for (let i = 0; i + 3 <= w.length; i++) enNgrams3.add(w.slice(i, i + 3));
  for (let i = 0; i + 4 <= w.length; i++) enNgrams4.add(w.slice(i, i + 4));
}

const tok = m.tokenizer;
const cats = { ctrlKeep: 0, ctrlDrop: 0, byteAscii: 0, byteNonAscii: 0, nonAsciiPiece: 0, jsonJunk: 0, enExactWord: 0, enShortOrSubstr: 0, likelyForeign: 0 };
const foreignSamples = [];
const jsonSamples = [];

for (let i = 0; i < 8192; i++) {
  const t = tok.types[i];
  const p = tok.pieces[i];
  if (i <= 3) { cats.ctrlKeep++; continue; }
  if (t === 3) { cats.ctrlDrop++; continue; } // LLM tool tags <think>, <tools>, etc.
  if (t === 4) {
    const byte = parseInt(p.slice(3, 5), 16);
    if (byte >= 0x20 && byte <= 0x7e) cats.byteAscii++; else cats.byteNonAscii++;
    continue;
  }
  const clean = p.replaceAll('▁', '');
  if ([...clean].some((c) => c.charCodeAt(0) > 127)) { cats.nonAsciiPiece++; continue; }
  // Check JSON / code / multi-symbol junk (brackets, quotes+colon, backslash, arrows, etc.)
  if (/[{}\[\]\\<>|`~^_=]/.test(clean) || /["':,]{2,}/.test(clean) || /^["'][^a-zA-Z]*$/.test(clean) && clean.length > 1) {
    cats.jsonJunk++;
    if (jsonSamples.length < 30) jsonSamples.push(`${i}:${p}`);
    continue;
  }
  const low = clean.toLowerCase();
  if (clean.length <= 2 || /^\d+$/.test(clean)) { cats.enShortOrSubstr++; continue; }
  if (dictLower.has(low)) { cats.enExactWord++; continue; }
  // Check if a whole space-prefixed word (e.g. "▁voor", "▁niet", "▁ondersteunen") is NOT in English dictionary!
  if (p.startsWith('▁') && /^[a-z]+$/.test(low) && low.length >= 4) {
    // Could be a valid English word stem (e.g. "▁specif", "▁communic") — check if ANY English dict word starts with `low`!
    let isPrefix = false;
    for (const w of dictLower) {
      if (w.startsWith(low)) { isPrefix = true; break; }
    }
    if (isPrefix) cats.enShortOrSubstr++;
    else { cats.likelyForeign++; if (foreignSamples.length < 50) foreignSamples.push(`${i}:${p}`); }
  } else if (/^[a-z]+$/.test(low) && low.length >= 4) {
    // Mid-word subword: check if `low` appears inside ANY English dict word!
    let isSub = false;
    if (enNgrams4.has(low.slice(0, 4))) {
      for (const w of dictLower) {
        if (w.includes(low)) { isSub = true; break; }
      }
    }
    if (isSub) cats.enShortOrSubstr++;
    else { cats.likelyForeign++; if (foreignSamples.length < 50) foreignSamples.push(`${i}:${p}`); }
  } else {
    cats.enShortOrSubstr++;
  }
}

console.log('\n=== 3. Exact Linguistic Audit of All 8,192 Whistle Tokens ===');
console.log(cats);
const totalKeep = cats.ctrlKeep + cats.byteAscii + cats.enExactWord + cats.enShortOrSubstr;
const totalDrop = 8192 - totalKeep;
console.log(`Strict English Keep: ${totalKeep} / 8192 (${(totalKeep/8192*100).toFixed(1)}%) | Drop: ${totalDrop} (${(totalDrop/8192*100).toFixed(1)}%)`);
console.log('Sample JSON/code junk dropped:', jsonSamples.join(' | '));
console.log('Sample Foreign words dropped:', foreignSamples.join(' | '));
