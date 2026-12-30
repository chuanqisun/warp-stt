import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { assembleWat } from '../scripts/wat-assemble.mjs';

const ROOT = resolve(import.meta.dirname, '..');

describe('WAT macro assembler & compiled WASM binaries', () => {
  it('expands MT WAT manifest with shared memory and atomic worker loop', () => {
    const wat = assembleWat(resolve(ROOT, 'wat/whistle.wat'), { SHARED_MEM: 1 });
    expect(wat).toContain('(memory 1 32768 shared)');
    expect(wat).toContain('i32.atomic.store');
    expect(wat).toContain('(export "run_encoder")');
    expect(wat).toContain('(export "run_decoder_step")');
    expect(wat).not.toContain(';;@include');
    expect(wat).not.toContain(';;@repeat');
    expect(wat).not.toContain(';;@expand');
  });

  it('expands ST fallback WAT manifest with zero shared memory and zero atomic ops', () => {
    const wat = assembleWat(resolve(ROOT, 'wat/whistle_st.wat'), { SHARED_MEM: 0 });
    expect(wat).toContain('(memory 1 32768)');
    expect(wat).not.toContain('shared)');
    expect(wat).not.toContain('i32.atomic.');
  });

  it('validates compiled dist-wasm/whistle_mt.wasm and dist-wasm/whistle_st.wasm (< 35 KB each)', () => {
    const mt = readFileSync(resolve(ROOT, 'dist-wasm/whistle_mt.wasm'));
    const st = readFileSync(resolve(ROOT, 'dist-wasm/whistle_st.wasm'));
    expect(mt.byteLength).toBeGreaterThan(20_000);
    expect(mt.byteLength).toBeLessThan(35_000);
    expect(st.byteLength).toBeGreaterThan(20_000);
    expect(st.byteLength).toBeLessThan(35_000);
    expect(WebAssembly.validate(mt)).toBe(true);
    expect(WebAssembly.validate(st)).toBe(true);
  });
});
