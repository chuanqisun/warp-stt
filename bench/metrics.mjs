import fs from 'node:fs';
import path from 'node:path';

export function readWav16k(filePath) {
  const buf = fs.readFileSync(filePath);
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let off = 12, dataOff = 0, dataLen = 0, sr = 16000, ch = 1, bps = 16;
  while (off + 8 <= buf.byteLength) {
    const id = String.fromCharCode(dv.getUint8(off), dv.getUint8(off + 1), dv.getUint8(off + 2), dv.getUint8(off + 3));
    const sz = dv.getUint32(off + 4, true);
    if (id === 'fmt ') {
      ch = dv.getUint16(off + 10, true);
      sr = dv.getUint32(off + 12, true);
      bps = dv.getUint16(off + 22, true);
    } else if (id === 'data') {
      dataOff = off + 8;
      dataLen = sz;
      break;
    }
    off += 8 + sz + (sz & 1);
  }
  if (sr !== 16000 || ch !== 1 || bps !== 16) {
    throw new Error(`Expected 16kHz mono 16-bit WAV, got ${sr}Hz ${ch}ch ${bps}bit: ${filePath}`);
  }
  const n = dataLen >> 1;
  const pcm = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    pcm[i] = dv.getInt16(dataOff + i * 2, true) / 32768.0;
  }
  return pcm;
}

// Standard English ASR normalizer for fair LibriSpeech WER evaluation
const CONTRACTIONS = [
  [/\bwon't\b/g, 'will not'], [/\bcan't\b/g, 'cannot'], [/\bshan't\b/g, 'shall not'],
  [/n't\b/g, ' not'], [/'re\b/g, ' are'], [/'ve\b/g, ' have'], [/'ll\b/g, ' will'],
  [/'m\b/g, ' am'], [/\bhe's\b/g, 'he is'], [/\bshe's\b/g, 'she is'], [/\bit's\b/g, 'it is'],
  [/\bthat's\b/g, 'that is'], [/\bthere's\b/g, 'there is'], [/\bwhat's\b/g, 'what is'],
  [/\bmr\./g, 'mister'], [/\bmrs\./g, 'missus'], [/\bdr\./g, 'doctor'], [/\bst\./g, 'saint'],
];

export function normalizeText(s) {
  let t = (s || '').toLowerCase()
    .replace(/[’‘`]/g, "'")
    .replace(/[“”]/g, '"')
    .replace(/-/g, ' ');
  for (const [re, rep] of CONTRACTIONS) t = t.replace(re, rep);
  t = t.replace(/[^a-z0-9'\s]/g, ' ').replace(/\s+/g, ' ').trim();
  return t;
}

export function wordEdits(refStr, hypStr) {
  const ref = normalizeText(refStr).split(' ').filter(Boolean);
  const hyp = normalizeText(hypStr).split(' ').filter(Boolean);
  const R = ref.length, H = hyp.length;
  const dp = new Int32Array((R + 1) * (H + 1));
  for (let i = 0; i <= R; i++) dp[i * (H + 1)] = i;
  for (let j = 0; j <= H; j++) dp[j] = j;
  for (let i = 1; i <= R; i++) {
    for (let j = 1; j <= H; j++) {
      const cost = ref[i - 1] === hyp[j - 1] ? 0 : 1;
      const a = dp[(i - 1) * (H + 1) + j] + 1;
      const b = dp[i * (H + 1) + (j - 1)] + 1;
      const c = dp[(i - 1) * (H + 1) + (j - 1)] + cost;
      dp[i * (H + 1) + j] = a < b ? (a < c ? a : c) : (b < c ? b : c);
    }
  }
  return { edits: dp[R * (H + 1) + H], words: R };
}

export function loadManifest(rootDir) {
  const dir = path.join(rootDir, 'data', 'librispeech');
  const items = JSON.parse(fs.readFileSync(path.join(dir, 'manifest.json'), 'utf8'));
  return items.map((m) => ({ ...m, pcm: readWav16k(path.join(dir, m.file)) }));
}
