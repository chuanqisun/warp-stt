import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { decodeWav, STT_SAMPLE_RATE } from "../src/audio.js";

export interface TestClip {
  id: string;
  split: string;
  text: string;
  dur: number;
  pcm: Float32Array;
}

const CONTRACTIONS: ReadonlyArray<[RegExp, string]> = [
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

export function wordEdits(ref: string, hyp: string): { edits: number; words: number } {
  const norm = (s: string) => {
    let t = s
      .toLowerCase()
      .replace(/[\u2018\u2019`]/g, "'")
      .replace(/-/g, " ");
    for (const [re, rep] of CONTRACTIONS) t = t.replace(re, rep);
    return t
      .replace(/[^a-z0-9'\s]/g, " ")
      .replace(/\s+/g, " ")
      .trim()
      .split(" ")
      .filter(Boolean);
  };
  const r = norm(ref);
  const h = norm(hyp);
  let prev = Array.from({ length: h.length + 1 }, (_, j) => j);
  let curr = new Array<number>(h.length + 1);
  for (let i = 1; i <= r.length; i++) {
    curr[0] = i;
    for (let j = 1; j <= h.length; j++) {
      curr[j] = Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (r[i - 1] === h[j - 1] ? 0 : 1));
    }
    [prev, curr] = [curr, prev];
  }
  return { edits: prev[h.length], words: r.length };
}

export function loadLibriSpeechClips(rootDir: string): TestClip[] {
  const dir = resolve(rootDir, "data/librispeech");
  const items = JSON.parse(readFileSync(resolve(dir, "manifest.json"), "utf8")) as Array<{
    id: string;
    split: string;
    text: string;
    file?: string;
    dur?: number;
  }>;
  return items.map((c) => {
    const { pcm } = decodeWav(new Uint8Array(readFileSync(resolve(dir, c.file ?? `${c.id}.wav`))));
    return { id: c.id, split: c.split, text: c.text, dur: c.dur ?? pcm.length / STT_SAMPLE_RATE, pcm };
  });
}

export function concatClips(clips: readonly TestClip[], gapSec = 0.35): { pcm: Float32Array; ref: string } {
  const gap = Math.round(gapSec * STT_SAMPLE_RATE);
  const pcm = new Float32Array(clips.reduce((s, c) => s + c.pcm.length + gap, 0));
  for (let i = 0, off = 0; i < clips.length; i++) {
    pcm.set(clips[i].pcm, off);
    off += clips[i].pcm.length + gap;
  }
  return { pcm, ref: clips.map((c) => c.text).join(" ") };
}
