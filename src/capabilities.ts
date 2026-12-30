import type { RuntimeCapabilities } from './types.js';

// Minimal valid WASM module containing a single SIMD128 `v128.const` instruction
const WASM_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x16, 0x01, 0x14, 0x00, 0xfd, 0x0c,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0b,
]);

// Minimal valid WASM module using Relaxed SIMD `f32x4.relaxed_madd` (0xfd 0x85 0x02)
const WASM_RELAXED_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x3d, 0x01, 0x3b, 0x00,
  0xfd, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0xfd, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0xfd, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0xfd, 0x85, 0x02, 0x0b,
]);

export function isNodeRuntime(): boolean {
  const g = globalThis as { process?: { versions?: { node?: string } } };
  return typeof g.process !== 'undefined' && typeof g.process.versions?.node === 'string';
}

export function detectCapabilities(): RuntimeCapabilities {
  const simd = typeof WebAssembly !== 'undefined' && WebAssembly.validate(WASM_SIMD_PROBE);
  const relaxedSimd = typeof WebAssembly !== 'undefined' && WebAssembly.validate(WASM_RELAXED_SIMD_PROBE);

  const isNode = isNodeRuntime();
  const coi = isNode ? true : Boolean((globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated);
  let sab = false;
  if (coi && typeof SharedArrayBuffer !== 'undefined' && typeof Atomics !== 'undefined') {
    try {
      const m = new WebAssembly.Memory({ initial: 1, maximum: 2, shared: true });
      sab = m.buffer instanceof SharedArrayBuffer;
    } catch {
      sab = false;
    }
  }

  const workers = isNode || typeof Worker !== 'undefined';
  const audioWorklet =
    typeof AudioContext !== 'undefined' &&
    typeof AudioWorkletNode !== 'undefined' &&
    typeof navigator !== 'undefined' &&
    Boolean(navigator.mediaDevices?.getUserMedia);

  const hw =
    typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
      ? navigator.hardwareConcurrency
      : 4;

  // Whistle V4 peaks at 4 threads (zero barrier saturation, ~259x RT)
  const recommendedThreads = sab && workers ? Math.min(4, Math.max(1, hw)) : 1;

  return {
    simd,
    relaxedSimd,
    sharedArrayBuffer: sab,
    crossOriginIsolated: coi,
    workers,
    audioWorklet,
    hardwareConcurrency: hw,
    recommendedThreads,
  };
}
