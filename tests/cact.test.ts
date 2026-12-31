import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { MODEL_BYTE_LENGTH, normalizeCdnAssetUrl } from '../src/assets.js';
import { CACT_MAGIC, parseCactModel, TEXT_VOCAB_SIZE } from '../src/cact.js';
import { SUPPORTED_LANGUAGES } from '../src/types.js';

const ROOT = resolve(import.meta.dirname, '..');
const cactBytes = new Uint8Array(readFileSync(resolve(ROOT, 'models/whistle.cact')));

describe('cact parser & SentencePiece tokenizer', () => {
  it('parses valid multilingual .cact archive header, tensors, codebooks, and tokenizer', () => {
    const parsed = parseCactModel(cactBytes);
    expect(parsed.dv.getUint32(0, true)).toBe(CACT_MAGIC);
    expect(parsed.recs.length).toBeGreaterThan(680);
    expect(parsed.cb2.length).toBe(4);
    expect(parsed.cb4.length).toBe(16);
    expect(parsed.cb2Step).toBeGreaterThan(0);
    expect(parsed.cb4Step).toBeGreaterThan(0);
    expect(parsed.tokenizer.vocabSize).toBe(TEXT_VOCAB_SIZE + SUPPORTED_LANGUAGES.length);
  });

  it('rejects corrupt or unsupported buffers with clear error', () => {
    expect(() => parseCactModel(new Uint8Array(64))).toThrow(/Invalid .cact/);
    const bad = new Uint8Array(256);
    new DataView(bad.buffer).setUint32(0, 0x05e12a85, true);
    expect(() => parseCactModel(bad)).toThrow(/Invalid .cact/);
  });

  it('splits token sequences into word spans with min/max alignment frames', () => {
    const { tokenizer } = parseCactModel(cactBytes);
    const ids = ['▁the', '▁world'].map((p) => tokenizer.pieces.indexOf(p)).filter((i) => i >= 0);
    expect(ids).toHaveLength(2);
    const spans = tokenizer.splitWordSpans(ids, [4, 10]);
    expect(spans).toHaveLength(2);
    expect(spans[0].text).toBe('the');
    expect(spans[0].startFrame).toBe(4);
    expect(spans[1].text).toBe('world');
    expect(spans[1].endFrame).toBe(10);
  });

  it('matches bundled MODEL_BYTE_LENGTH and normalizes esm.sh asset URLs cleanly', () => {
    expect(cactBytes.byteLength).toBe(MODEL_BYTE_LENGTH);

    // esm.sh strips .cact on tarball unpack -> routes models/ to jsDelivr for exact published version
    expect(
      normalizeCdnAssetUrl(new URL('https://esm.sh/warp-stt@0.1.0/es2022/models/whistle.cact')).href,
    ).toBe('https://cdn.jsdelivr.net/npm/warp-stt@0.1.0/models/whistle.cact');
    expect(
      normalizeCdnAssetUrl(new URL('https://esm.sh/v135/@scope/warp-stt@1.2.3/esnext/dist/models/whistle.cact')).href,
    ).toBe('https://cdn.jsdelivr.net/npm/@scope/warp-stt@1.2.3/models/whistle.cact');

    // esm.sh serves .wasm natively -> strips /es2022/ depth prefix while staying on esm.sh
    expect(
      normalizeCdnAssetUrl(new URL('https://esm.sh/warp-stt@0.1.0/es2022/dist-wasm/warp_stt_st.wasm')).href,
    ).toBe('https://esm.sh/warp-stt@0.1.0/dist-wasm/warp_stt_st.wasm');

    // Non-esm.sh URLs (Vite assets, local Node file://) remain untouched
    expect(
      normalizeCdnAssetUrl(new URL('https://chuanqisun.github.io/warp-stt/assets/whistle-abc.cact')).href,
    ).toBe('https://chuanqisun.github.io/warp-stt/assets/whistle-abc.cact');
    expect(
      normalizeCdnAssetUrl(new URL('file:///repo/models/whistle.cact')).href,
    ).toBe('file:///repo/models/whistle.cact');
  });
});
