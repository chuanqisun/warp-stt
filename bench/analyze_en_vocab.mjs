import fs from 'node:fs';
import { parseCactModel, f16ToF32 } from '../dist/engine-entry.js';

const cactBytes = new Uint8Array(fs.readFileSync('baseline/whistle.cact'));
const model = parseCactModel(cactBytes);
const tok = model.tokenizer;

// Build exact SentencePiece BPE encoder (merge priority = highest score = lowest merge rank)
const pieceToId = new Map();
for (let i = 0; i < 8192; i++) {
  if (tok.types[i] === 0) pieceToId.set(tok.pieces[i], i);
}
const byteToId = new Int32Array(256);
for (let i = 0; i < 8192; i++) {
  if (tok.types[i] === 4) {
    const b = parseInt(tok.pieces[i].slice(3, 5), 16);
    byteToId[b] = i;
  }
}
const te = new TextEncoder();

function encodeBpe(text) {
  const norm = (tok.addDummy ? '▁' : '') + text.replace(/ /g, '▁');
  // Initial symbol list: chars if in vocab, else UTF-8 byte fallbacks
  const syms = [];
  for (const ch of norm) {
    if (pieceToId.has(ch)) {
      syms.push(ch);
    } else {
      for (const b of te.encode(ch)) syms.push(tok.pieces[byteToId[b]]);
    }
  }
  while (syms.length > 1) {
    let bestScore = -Infinity, bestIdx = -1, bestMerged = '';
    for (let i = 0; i < syms.length - 1; i++) {
      const merged = syms[i] + syms[i + 1];
      const id = pieceToId.get(merged);
      if (id !== undefined && tok.scores[id] > bestScore) {
        bestScore = tok.scores[id];
        bestIdx = i;
        bestMerged = merged;
      }
    }
    if (bestIdx === -1) break;
    syms.splice(bestIdx, 2, bestMerged);
  }
  return syms.map((s) => pieceToId.get(s) ?? (s.startsWith('<0x') ? byteToId[parseInt(s.slice(3, 5), 16)] : tok.unk));
}

// Sanity check roundtrip!
const testSent = "Congratulations were poured in upon the princess everywhere during her journey. It's 1960s and $42.50!";
const encIds = encodeBpe(testSent);
console.log('BPE roundtrip check:', JSON.stringify(tok.decode(encIds)) === JSON.stringify(testSent), '| tokens:', encIds.length);

// 1. Load American + British English dictionaries (~130K unique words)
const dictWords = new Set();
for (const p of ['/usr/share/dict/american-english', '/usr/share/dict/british-english']) {
  if (!fs.existsSync(p)) continue;
  for (const line of fs.readFileSync(p, 'utf8').split('\n')) {
    const w = line.trim();
    if (!w || /[^a-zA-Z'-]/.test(w)) continue;
    dictWords.add(w);
  }
}
console.log(`Loaded ${dictWords.size} pure-ASCII American + British English dictionary words`);

// 2. Fetch FLEURS en_us train.tsv (disjoint Wikipedia English sentences) + dev.tsv
let fleursSents = [];
for (const split of ['train', 'dev']) {
  try {
    const r = await fetch(`https://huggingface.co/datasets/google/fleurs/resolve/main/data/en_us/${split}.tsv`, { signal: AbortSignal.timeout(10000) });
    if (r.ok) {
      const txt = await r.text();
      for (const line of txt.split('\n')) {
        const cols = line.split('\t');
        if (cols[2]) fleursSents.push(cols[2].trim());
      }
    }
  } catch {}
}
console.log(`Fetched ${fleursSents.length} FLEURS en_us train+dev Wikipedia English sentences`);

// Count token usage across dictionary (both start-of-word lowercase & Title-case & mid-sentence) + FLEURS prose + numbers/punct
const dictCounts = new Uint32Array(8192);
const proseCounts = new Uint32Array(8192);

for (const w of dictWords) {
  for (const id of encodeBpe(w)) dictCounts[id]++;
  const lower = w.toLowerCase();
  if (lower !== w) for (const id of encodeBpe(lower)) dictCounts[id]++;
  const cap = lower[0].toUpperCase() + lower.slice(1);
  if (cap !== w && cap !== lower) for (const id of encodeBpe(cap)) dictCounts[id]++;
}
// Common contractions, numbers, punctuation
const extras = [
  "don't doesn't didn't won't wouldn't can't couldn't shouldn't isn't aren't wasn't weren't haven't hasn't hadn't I'm I've I'll I'd you're you've you'll you'd we're we've we'll we'd they're they've they'll they'd it's that's there's what's who's let's",
  '0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 30 40 50 60 70 80 90 100 1000 1990 2020 2025 2026 $100 50% 3.14 1st 2nd 3rd 4th',
  '. , ? ! : ; - -- " \' ( ) / & % $ # @ + = *',
];
for (const s of extras) for (const id of encodeBpe(s)) proseCounts[id]++;

// Also compute Engram hash bucket coverage on FLEURS English prose!
const engHits = [new Uint32Array(18432), new Uint32Array(18432), new Uint32Array(18432), new Uint32Array(18432)];
let totalProseToks = 0;
for (const s of fleursSents) {
  const ids = [2, 8192, ...encodeBpe(s)];
  totalProseToks += ids.length - 2;
  for (let i = 2; i < ids.length; i++) proseCounts[ids[i]]++;
  for (let t = 0; t < ids.length; t++) {
    let tab = 0;
    for (let oi = 0; oi < 2; oi++) {
      const ord = oi + 2;
      for (let h = 0; h < 2; h++) {
        if (t >= ord - 1) {
          let acc = Math.imul(0x9E3779B9, tab + 1) >>> 0;
          for (let k = 0; k < ord; k++) {
            acc = Math.imul((acc ^ ids[t - k]) >>> 0, 0x01000193) >>> 0;
          }
          acc = (acc ^ (acc >>> 15)) >>> 0;
          const slot = acc % 18432;
          engHits[tab][slot]++;
        }
        tab++;
      }
    }
  }
}

let usedDict = 0, usedProse = 0, usedEither = 0, neverUsed = 0;
const unusedList = [];
for (let i = 284; i < 8192; i++) {
  if (dictCounts[i] > 0) usedDict++;
  if (proseCounts[i] > 0) usedProse++;
  if (dictCounts[i] > 0 || proseCounts[i] > 0) usedEither++;
  else { neverUsed++; unusedList.push({ id: i, piece: tok.pieces[i] }); }
}

console.log(`\n=== BPE Token Coverage on English (${totalProseToks} prose tokens + ${dictWords.size} dict words) ===`);
console.log(`Normal BPE tokens (284..8191): 7908`);
console.log(`  Used in English dict:        ${usedDict} (${(usedDict/7908*100).toFixed(1)}%)`);
console.log(`  Used in FLEURS prose:        ${usedProse} (${(usedProse/7908*100).toFixed(1)}%)`);
console.log(`  Used in EITHER:              ${usedEither} (${(usedEither/7908*100).toFixed(1)}%)`);
console.log(`  ZERO hits in English:        ${neverUsed} (${(neverUsed/7908*100).toFixed(1)}%)`);
console.log(`\nSample ZERO-hit (foreign/junk) tokens (first 80):`);
console.log(unusedList.slice(0, 80).map((x) => `${x.id}:${x.piece}`).join(' | '));
console.log(`\nSample ZERO-hit tokens (middle 80):`);
console.log(unusedList.slice(Math.floor(unusedList.length/2), Math.floor(unusedList.length/2) + 80).map((x) => `${x.id}:${x.piece}`).join(' | '));

console.log('\n=== Engram Hash Bucket Coverage on FLEURS English Prose ===');
for (let tab = 0; tab < 4; tab++) {
  let nz = 0;
  for (let s = 0; s < 18432; s++) if (engHits[tab][s] > 0) nz++;
  console.log(`  Subtable ${tab} (${tab < 2 ? '2-gram' : '3-gram'} h${tab & 1}): ${nz}/18432 buckets hit (${(nz/18432*100).toFixed(1)}%)`);
}
