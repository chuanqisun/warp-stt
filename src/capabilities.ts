// SPDX-License-Identifier: Apache-2.0
// Runtime feature detection for WebAssembly SIMD, Relaxed SIMD, SharedArrayBuffer, and Web Audio.

import type { RuntimeCapabilities } from './types.js';

const WASM_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x16, 0x01, 0x14, 0x00, 0xfd, 0x0c,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x0b,
]);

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
  let sharedArrayBuffer = false;
  if (coi && typeof SharedArrayBuffer !== 'undefined' && typeof Atomics !== 'undefined') {
    try {
      sharedArrayBuffer = new WebAssembly.Memory({ initial: 1, maximum: 2, shared: true }).buffer instanceof SharedArrayBuffer;
    } catch {
      sharedArrayBuffer = false;
    }
  }

  const workers = isNode || typeof Worker !== 'undefined';
  const audioWorklet =
    typeof AudioContext !== 'undefined' &&
    typeof AudioWorkletNode !== 'undefined' &&
    typeof navigator !== 'undefined' &&
    Boolean(navigator.mediaDevices?.getUserMedia);

  const hardwareConcurrency =
    typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
      ? navigator.hardwareConcurrency
      : 4;

  const recommendedThreads = sharedArrayBuffer && workers ? Math.min(4, Math.max(1, hardwareConcurrency)) : 1;

  return {
    simd,
    relaxedSimd,
    sharedArrayBuffer,
    crossOriginIsolated: coi,
    workers,
    audioWorklet,
    hardwareConcurrency,
    recommendedThreads,
  };
}
