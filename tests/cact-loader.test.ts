import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  buildEnglishVocabIds,
  CACT_MAGIC,
  parseCactModel,
  TEXT_VOCAB_SIZE,
} from '../src/cact-loader.js';

const ROOT = resolve(import.meta.dirname, '..');
const MODEL_PATH = resolve(ROOT, 'baseline/whistle.cact');

describe('cact-loader & SentencePiece tokenizer', () => {
  const cactBytes = new Uint8Array(readFileSync(MODEL_PATH));

  it('parses valid .cact archive header, tensors, codebooks, and tokenizer', () => {
    const parsed = parseCactModel(cactBytes);
    expect(parsed.dv.getUint32(0, true)).toBe(CACT_MAGIC);
    expect(parsed.recs.length).toBeGreaterThan(680);
    expect(parsed.cb2.length).toBe(4);
    expect(parsed.cb4.length).toBe(16);
    expect(parsed.cb2Step).toBeGreaterThan(0);
    expect(parsed.cb4Step).toBeGreaterThan(0);
    expect(parsed.tokenizer.vocabSize).toBeGreaterThanOrEqual(TEXT_VOCAB_SIZE);
  });

  it('rejects corrupt buffers with clear error', () => {
    expect(() => parseCactModel(new Uint8Array(64))).toThrow(/Invalid .cact/);
  });

  it('builds conservative English vocabulary filter preserving all control/ASCII tokens', () => {
    const { tokenizer } = parseCactModel(cactBytes);
    const keep = buildEnglishVocabIds(tokenizer);
    expect(keep.length).toBeGreaterThan(8100);
    expect(keep.length).toBeLessThan(TEXT_VOCAB_SIZE);
    // Essential control tokens must remain intact
    expect(keep).toContain(tokenizer.pad);
    expect(keep).toContain(tokenizer.eos);
    expect(keep).toContain(tokenizer.bos);
    expect(keep).toContain(tokenizer.unk);
  });

  it('splits token sequences into word spans with min/max alignment frames', () => {
    const { tokenizer } = parseCactModel(cactBytes);
    const findPiece = (p: string) => tokenizer.pieces.indexOf(p);
    const ids = [findPiece('▁the'), findPiece('▁world')].filter((i) => i >= 0);
    expect(ids.length).toBe(2);
    const spans = tokenizer.splitWordSpans(ids, [4, 10]);
    expect(spans).toHaveLength(2);
    expect(spans[0].text).toBe('the');
    expect(spans[0].startFrame).toBe(4);
    expect(spans[1].text).toBe('world');
    expect(spans[1].endFrame).toBe(10);
  });
});
