import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { assembleWat } from "../scripts/wat-assemble.mjs";

const ROOT = resolve(import.meta.dirname, "..");

describe("WAT macro assembler & compiled warp-stt WASM binaries", () => {
  it("expands MT WAT manifest with shared memory and atomic worker loop", () => {
    const wat = assembleWat(resolve(ROOT, "native/wat-engine/mt.wat"), { SHARED_MEM: 1 });
    expect(wat).toContain("(memory 1 32768 shared)");
    expect(wat).toContain("i32.atomic.store");
    expect(wat).toContain('(export "run_encoder")');
    expect(wat).toContain('(export "run_decoder_step")');
    expect(wat).toContain('(export "worker_loop")');
    expect(wat).not.toContain(";;@include");
    expect(wat).not.toContain(";;@repeat");
    expect(wat).not.toContain(";;@expand");
  });

  it("expands ST fallback WAT manifest with zero shared memory and zero atomic ops", () => {
    const wat = assembleWat(resolve(ROOT, "native/wat-engine/st.wat"), { SHARED_MEM: 0 });
    expect(wat).toContain("(memory 1 32768)");
    expect(wat).not.toContain("shared)");
    expect(wat).not.toContain("i32.atomic.");
  });

  it("expands standard-SIMD (RELAXED_SIMD=0) WAT manifests with zero relaxed instructions", () => {
    const mtSimd = assembleWat(resolve(ROOT, "native/wat-engine/mt.wat"), { SHARED_MEM: 1, RELAXED_SIMD: 0 });
    const stSimd = assembleWat(resolve(ROOT, "native/wat-engine/st.wat"), { SHARED_MEM: 0, RELAXED_SIMD: 0 });
    expect(mtSimd).toContain("(memory 1 32768 shared)");
    expect(mtSimd).toContain("i16x8.extmul_low_i8x16_s");
    expect(mtSimd.replace(/;;[^\n]*/g, "")).not.toMatch(/relaxed_/);
    expect(stSimd).toContain("(memory 1 32768)");
    expect(stSimd).not.toContain("shared)");
    expect(stSimd).not.toContain("i32.atomic.");
    expect(stSimd.replace(/;;[^\n]*/g, "")).not.toMatch(/relaxed_/);
  });

  it("validates compiled dist-wasm/warp_stt_{mt,st}{,_simd}.wasm binaries", () => {
    const mt = readFileSync(resolve(ROOT, "dist-wasm/warp_stt_mt.wasm"));
    const st = readFileSync(resolve(ROOT, "dist-wasm/warp_stt_st.wasm"));
    const mtSimd = readFileSync(resolve(ROOT, "dist-wasm/warp_stt_mt_simd.wasm"));
    const stSimd = readFileSync(resolve(ROOT, "dist-wasm/warp_stt_st_simd.wasm"));
    expect(mt.byteLength).toBeGreaterThan(20_000);
    expect(mt.byteLength).toBeLessThan(34_000);
    expect(st.byteLength).toBeGreaterThan(20_000);
    expect(st.byteLength).toBeLessThan(34_000);
    expect(mtSimd.byteLength).toBeGreaterThan(20_000);
    expect(mtSimd.byteLength).toBeLessThan(40_000);
    expect(stSimd.byteLength).toBeGreaterThan(20_000);
    expect(stSimd.byteLength).toBeLessThan(40_000);
    expect(WebAssembly.validate(mt)).toBe(true);
    expect(WebAssembly.validate(st)).toBe(true);
    expect(WebAssembly.validate(mtSimd)).toBe(true);
    expect(WebAssembly.validate(stSimd)).toBe(true);
  });
});
