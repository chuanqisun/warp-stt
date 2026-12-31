// SPDX-License-Identifier: Apache-2.0
// Runtime feature detection for WebAssembly SIMD, Relaxed SIMD, SharedArrayBuffer, Workers, and AudioWorklet.

import type { SttCapabilities } from "./types.js";

const WASM_SIMD_PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 22, 1, 20, 0, 253, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 11,
]);

/** Probes Relaxed SIMD instructions used by the kernels (`i32x4.relaxed_dot_i8x16_i7x16_add_s`, `f32x4.relaxed_madd`, etc.). */
const WASM_RELAXED_SIMD_PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 8, 1, 96, 3, 123, 123, 123, 1, 123, 3, 2, 1, 0, 10, 30, 1, 28, 0, 32, 0, 32, 1, 32, 2, 253, 147, 2, 32, 0, 32, 1, 32, 2, 253,
  133, 2, 253, 129, 2, 32, 2, 253, 139, 2, 11,
]);

let cachedCapabilities: SttCapabilities | null = null;

function validateWasm(bytes: Uint8Array<ArrayBuffer>): boolean {
  try {
    return typeof WebAssembly !== "undefined" && WebAssembly.validate(bytes);
  } catch {
    return false;
  }
}

export function isNodeRuntime(): boolean {
  const g = globalThis as { process?: { versions?: { node?: string } } };
  return typeof g.process !== "undefined" && typeof g.process.versions?.node === "string";
}

export function nowMs(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

export function getSttCapabilities(): SttCapabilities {
  if (cachedCapabilities) return cachedCapabilities;

  const simd = validateWasm(WASM_SIMD_PROBE);
  const relaxedSimd = simd && validateWasm(WASM_RELAXED_SIMD_PROBE);
  const isNode = isNodeRuntime();
  const coi = isNode ? true : Boolean((globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated);
  let sharedArrayBuffer = false;
  if (coi && typeof SharedArrayBuffer !== "undefined" && typeof Atomics !== "undefined") {
    try {
      sharedArrayBuffer = new WebAssembly.Memory({ initial: 1, maximum: 2, shared: true }).buffer instanceof SharedArrayBuffer;
    } catch {
      sharedArrayBuffer = false;
    }
  }

  const workers = isNode || typeof Worker === "function";
  const audioWorklet = typeof globalThis !== "undefined" && typeof (globalThis as { AudioWorkletNode?: unknown }).AudioWorkletNode === "function";
  const hardwareConcurrency = typeof navigator !== "undefined" && typeof navigator.hardwareConcurrency === "number" ? navigator.hardwareConcurrency : 4;
  const recommendedThreads = sharedArrayBuffer && workers ? Math.min(4, Math.max(1, hardwareConcurrency)) : 1;

  cachedCapabilities = {
    simd,
    relaxedSimd,
    sharedArrayBuffer,
    crossOriginIsolated: coi,
    workers,
    audioWorklet,
    hardwareConcurrency,
    recommendedThreads,
  };
  return cachedCapabilities;
}
