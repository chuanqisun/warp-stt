import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const OUT_DIR = path.resolve('data/en_diverse');
const TEST_WAV_DIR = path.join(OUT_DIR, 'test_wavs');
const DEV_WAV_DIR = path.join(OUT_DIR, 'dev_wavs');
fs.mkdirSync(TEST_WAV_DIR, { recursive: true });
fs.mkdirSync(DEV_WAV_DIR, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function fetchJson(url) {
  for (let attempt = 0; attempt < 5; attempt++) {
    try {
      const r = await fetch(url, { signal: AbortSignal.timeout(20000) });
      if (r.status === 429 || r.status >= 500) {
        await sleep(2000 * (attempt + 1));
        continue;
      }
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return await r.json();
    } catch (err) {
      if (attempt === 4) throw err;
      await sleep(1500 * (attempt + 1));
    }
  }
  throw new Error(`Failed after retries: ${url}`);
}

async function downloadTo16kWav(audioUrl, outWavPath) {
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const r = await fetch(audioUrl, { signal: AbortSignal.timeout(25000) });
      if (r.status === 429 || r.status >= 500) { await sleep(1500 * (attempt + 1)); continue; }
      if (!r.ok) throw new Error(`Audio HTTP ${r.status}`);
      const raw = Buffer.from(await r.arrayBuffer());
      const tmp = outWavPath + '.tmp';
      fs.writeFileSync(tmp, raw);
      try {
        execFileSync('ffmpeg', [
          '-y', '-loglevel', 'error', '-i', tmp,
          '-ac', '1', '-ar', '16000', '-sample_fmt', 's16', outWavPath,
        ]);
      } finally {
        if (fs.existsSync(tmp)) fs.unlinkSync(tmp);
      }
      const st = fs.statSync(outWavPath);
      return Math.max(0, (st.size - 44) / 32000);
    } catch (err) {
      if (attempt === 2) throw err;
      await sleep(1000 * (attempt + 1));
    }
  }
  return 0;
}

/**
 * Fetches `length=100` rows per API call (minimal API calls -> zero 429 rate-limits!),
 * spreads selection evenly across the returned rows for high speaker/topic diversity.
 */
async function collectDomain({ dataset, config, split, offsets, textField, targetCount, domain, wavDir, idPrefix, extraMeta = {} }) {
  const candidates = [];
  for (const off of offsets) {
    const url = `https://datasets-server.huggingface.co/rows?dataset=${encodeURIComponent(dataset)}&config=${encodeURIComponent(config)}&split=${encodeURIComponent(split)}&offset=${off}&length=100`;
    try {
      const j = await fetchJson(url);
      const rows = j.rows ?? [];
      // Spread picks evenly across the 100 rows so we cover many speakers/chapters!
      const stride = Math.max(1, Math.floor(rows.length / Math.ceil(targetCount / offsets.length + 4)));
      for (let i = 0; i < rows.length; i += stride) {
        const row = rows[i].row;
        const text = String(row[textField] ?? '').trim();
        const src = row.audio?.[0]?.src;
        if (!src || !text || text.split(/\s+/).length < 4) continue;
        if (/<[^>]+>|\[[^\]]+\]/.test(text)) continue;
        candidates.push({ text, src });
      }
      // Also add remaining rows as fallback in case some fail duration filter
      for (let i = 1; i < rows.length; i++) {
        if (i % stride === 0) continue;
        const row = rows[i].row;
        const text = String(row[textField] ?? '').trim();
        const src = row.audio?.[0]?.src;
        if (!src || !text || text.split(/\s+/).length < 4) continue;
        if (/<[^>]+>|\[[^\]]+\]/.test(text)) continue;
        candidates.push({ text, src });
      }
    } catch (e) {
      console.warn(`  [warn ${domain} off=${off}]`, e.message);
    }
    await sleep(300);
  }

  const collected = [];
  let idx = 0;
  // Process in small concurrent batches of 4
  for (let i = 0; i < candidates.length && collected.length < targetCount; i += 4) {
    const batch = candidates.slice(i, i + 4);
    const res = await Promise.all(batch.map(async (cand) => {
      const myIdx = idx++;
      const fname = `${idPrefix}_${String(myIdx).padStart(2, '0')}.wav`;
      const wavPath = path.join(wavDir, fname);
      try {
        const dur = await downloadTo16kWav(cand.src, wavPath);
        if (dur < 1.5 || dur > 24.0) {
          if (fs.existsSync(wavPath)) fs.unlinkSync(wavPath);
          return null;
        }
        return { fname, wavPath, dur: +dur.toFixed(3), text: cand.text };
      } catch {
        if (fs.existsSync(wavPath)) fs.unlinkSync(wavPath);
        return null;
      }
    }));
    for (const item of res) {
      if (!item || collected.length >= targetCount) {
        if (item && fs.existsSync(item.wavPath)) fs.unlinkSync(item.wavPath);
        continue;
      }
      collected.push({
        id: `${idPrefix}_${String(collected.length).padStart(2, '0')}`,
        domain,
        file: path.relative(OUT_DIR, item.wavPath),
        dur: item.dur,
        text: item.text,
        ...extraMeta,
      });
    }
  }
  console.log(`  [${domain}${extraMeta.subdialect ? ':' + extraMeta.subdialect : ''}] ${collected.length}/${targetCount} clips (${collected.reduce((s, c) => s + c.dur, 0).toFixed(1)}s)`);
  return collected;
}

// Clean old partial wavs from cancelled run
for (const d of [TEST_WAV_DIR, DEV_WAV_DIR]) {
  for (const f of fs.readdirSync(d)) fs.unlinkSync(path.join(d, f));
}

console.log('=== Fetching 6-Domain Diverse English Test Suite (240 clips, rate-limit friendly) ===');
const testManifest = [];

testManifest.push(...await collectDomain({
  dataset: 'openslr/librispeech_asr', config: 'clean', split: 'test',
  offsets: [100, 900, 1700, 2300], textField: 'text', targetCount: 40,
  domain: 'librispeech_clean', wavDir: TEST_WAV_DIR, idPrefix: 'ls_clean',
}));

testManifest.push(...await collectDomain({
  dataset: 'openslr/librispeech_asr', config: 'other', split: 'test',
  offsets: [100, 900, 1800, 2600], textField: 'text', targetCount: 40,
  domain: 'librispeech_other', wavDir: TEST_WAV_DIR, idPrefix: 'ls_other',
}));

testManifest.push(...await collectDomain({
  dataset: 'distil-whisper/earnings22', config: 'chunked', split: 'test',
  offsets: [2000, 15000, 32000, 48000], textField: 'transcription', targetCount: 40,
  domain: 'earnings22', wavDir: TEST_WAV_DIR, idPrefix: 'earn22',
}));

testManifest.push(...await collectDomain({
  dataset: 'MLCommons/peoples_speech', config: 'clean', split: 'test',
  offsets: [500, 8000, 18000, 28000], textField: 'text', targetCount: 40,
  domain: 'peoples_clean', wavDir: TEST_WAV_DIR, idPrefix: 'ps_clean',
}));

testManifest.push(...await collectDomain({
  dataset: 'MLCommons/peoples_speech', config: 'dirty', split: 'test',
  offsets: [500, 8000, 18000, 28000], textField: 'text', targetCount: 40,
  domain: 'peoples_dirty', wavDir: TEST_WAV_DIR, idPrefix: 'ps_dirty',
}));

const dialectConfigs = [
  'irish_male', 'scottish_male', 'scottish_female', 'welsh_male', 'welsh_female',
  'northern_male', 'northern_female', 'midlands_male', 'midlands_female', 'southern_male',
];
for (const cfg of dialectConfigs) {
  testManifest.push(...await collectDomain({
    dataset: 'ylacombe/english_dialects', config: cfg, split: 'train',
    offsets: [50], textField: 'text', targetCount: 4,
    domain: 'english_dialects', wavDir: TEST_WAV_DIR, idPrefix: `dial_${cfg.slice(0, 6)}`,
    extraMeta: { subdialect: cfg },
  }));
}

fs.writeFileSync(path.join(OUT_DIR, 'manifest.json'), JSON.stringify(testManifest, null, 2));
const totalTestS = testManifest.reduce((s, c) => s + c.dur, 0);
const totalTestW = testManifest.reduce((s, c) => s + c.text.split(/\s+/).length, 0);
console.log(`\nTEST SUITE SAVED: ${testManifest.length} clips, ${(totalTestS / 60).toFixed(1)} min, ~${totalTestW} words`);

console.log('\n=== Fetching Disjoint Calibration/Dev Suite (60 clips) ===');
const devManifest = [];
devManifest.push(...await collectDomain({
  dataset: 'openslr/librispeech_asr', config: 'clean', split: 'validation',
  offsets: [200, 1400], textField: 'text', targetCount: 15,
  domain: 'ls_dev_clean', wavDir: DEV_WAV_DIR, idPrefix: 'dev_lsc',
}));
devManifest.push(...await collectDomain({
  dataset: 'openslr/librispeech_asr', config: 'other', split: 'validation',
  offsets: [200, 1400], textField: 'text', targetCount: 15,
  domain: 'ls_dev_other', wavDir: DEV_WAV_DIR, idPrefix: 'dev_lso',
}));
devManifest.push(...await collectDomain({
  dataset: 'MLCommons/peoples_speech', config: 'clean', split: 'validation',
  offsets: [200, 6000], textField: 'text', targetCount: 15,
  domain: 'ps_dev_clean', wavDir: DEV_WAV_DIR, idPrefix: 'dev_psc',
}));
devManifest.push(...await collectDomain({
  dataset: 'MLCommons/peoples_speech', config: 'dirty', split: 'validation',
  offsets: [200, 6000], textField: 'text', targetCount: 15,
  domain: 'ps_dev_dirty', wavDir: DEV_WAV_DIR, idPrefix: 'dev_psd',
}));
fs.writeFileSync(path.join(OUT_DIR, 'dev_manifest.json'), JSON.stringify(devManifest, null, 2));
console.log(`DEV SUITE SAVED: ${devManifest.length} clips, ${(devManifest.reduce((s, c) => s + c.dur, 0) / 60).toFixed(1)} min`);
