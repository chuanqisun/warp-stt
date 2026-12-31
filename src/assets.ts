// SPDX-License-Identifier: Apache-2.0
// Zero-dependency asset resolution and optional browser Cache Storage helpers for `warp-stt`.
// Kept separate from `engine.ts` so UI shells can check/download/delete the model without pulling engine code onto the main thread.

import type { ProgressEvent } from "./types.js";

/** Exact byte length of the bundled multilingual `models/whistle.cact` weights (`16.92 MB`). */
export const MODEL_BYTE_LENGTH = 16_919_407 as const;

/** Browser Cache Storage bucket used by `hasCachedModel` / `downloadModel` / `deleteCachedModel`. */
export const MODEL_CACHE_NAME = "warp-stt-models-v1";

const ESM_SH_ASSET_RE = /^(?:\/v\d+)?\/((?:@[^/]+\/)?[^/]+@[^/]+)\/(?:(?:es\d{4}|esnext|denonext|node)\/)?(?:.*\/)?(dist-wasm|models)\/(.+)$/;

/**
 * Normalize package asset URLs when served from `esm.sh`.
 * `esm.sh` strips non-allowlisted binary extensions (including `.cact`) when unpacking npm tarballs,
 * while serving `.wasm` natively. Routing `.cact` weights on `esm.sh` to `cdn.jsdelivr.net/npm/<pkg>@<ver>/...`
 * serves the exact same published npm file with CORS, CORP (`cross-origin`), and `Content-Length` headers.
 */
export function normalizeCdnAssetUrl(url: URL): URL {
  if (url.hostname !== "esm.sh") return url;
  const match = url.pathname.match(ESM_SH_ASSET_RE);
  if (!match) return url;
  const [, pkgWithVersion, dir, file] = match;
  if (dir === "models") {
    return new URL(`https://cdn.jsdelivr.net/npm/${pkgWithVersion}/models/${file}`);
  }
  return new URL(`/${pkgWithVersion}/dist-wasm/${file}`, url.origin);
}

export type WasmBinaryName = "warp_stt_mt.wasm" | "warp_stt_st.wasm" | "warp_stt_mt_simd.wasm" | "warp_stt_st_simd.wasm";

/** Resolve the default bundled WASM binary URL via static `new URL(..., import.meta.url)`. */
export function resolveDefaultWasmUrl(filename: WasmBinaryName): URL {
  let url: URL;
  switch (filename) {
    case "warp_stt_mt.wasm":
      url = new URL("../dist-wasm/warp_stt_mt.wasm", import.meta.url);
      break;
    case "warp_stt_st.wasm":
      url = new URL("../dist-wasm/warp_stt_st.wasm", import.meta.url);
      break;
    case "warp_stt_mt_simd.wasm":
      url = new URL("../dist-wasm/warp_stt_mt_simd.wasm", import.meta.url);
      break;
    case "warp_stt_st_simd.wasm":
      url = new URL("../dist-wasm/warp_stt_st_simd.wasm", import.meta.url);
      break;
  }
  return normalizeCdnAssetUrl(url);
}

/** Resolve the default bundled multilingual Whistle model URL via static `new URL(..., import.meta.url)`. */
export function resolveDefaultModelUrl(): URL {
  return normalizeCdnAssetUrl(new URL("../models/whistle.cact", import.meta.url));
}

function toUrlString(url?: string | URL): string {
  const target = url ?? resolveDefaultModelUrl();
  if (target instanceof URL) return target.href;
  const base = (typeof document !== "undefined" && document.baseURI) || (typeof location !== "undefined" && location.href) || import.meta.url;
  return new URL(target, base).href;
}

async function openModelCache(): Promise<Cache | null> {
  if (typeof caches === "undefined") return null;
  try {
    return await caches.open(MODEL_CACHE_NAME);
  } catch {
    return null;
  }
}

/** Returns `true` when the model weights are already stored in browser Cache Storage. */
export async function hasCachedModel(modelUrl?: string | URL): Promise<boolean> {
  const cache = await openModelCache();
  if (!cache) return false;
  return Boolean(await cache.match(toUrlString(modelUrl)));
}

/** Read model weights from browser Cache Storage without triggering any network request. */
export async function loadCachedModel(modelUrl?: string | URL): Promise<Uint8Array | null> {
  const cache = await openModelCache();
  if (!cache) return null;
  const match = await cache.match(toUrlString(modelUrl));
  if (!match) return null;
  return new Uint8Array(await match.arrayBuffer());
}

export interface DownloadModelOptions {
  modelUrl?: string | URL;
  /** Persist downloaded weights in browser Cache Storage (default `true`). */
  cache?: boolean;
  /** Abort controller signal to cancel an in-flight download. */
  signal?: AbortSignal;
  onProgress?: (event: ProgressEvent) => void;
}

/**
 * Load model weights from browser Cache Storage if present, or fetch them with streaming progress
 * and store them in Cache Storage for offline reuse.
 */
export async function downloadModel(options: DownloadModelOptions = {}): Promise<Uint8Array> {
  const href = toUrlString(options.modelUrl);
  const useCache = options.cache ?? true;

  if (useCache) {
    const cached = await loadCachedModel(href);
    if (cached) {
      options.onProgress?.({ phase: "model", loaded: cached.byteLength, total: cached.byteLength });
      return cached;
    }
  }

  const res = await fetch(href, { signal: options.signal });
  if (!res.ok) throw new Error(`Failed to download model (${res.status} ${res.statusText}): ${href}`);
  const headerTotal = Number(res.headers.get("content-length")) || 0;
  const total = headerTotal || MODEL_BYTE_LENGTH;

  let bytes: Uint8Array;
  if (!res.body || !options.onProgress) {
    bytes = new Uint8Array(await res.arrayBuffer());
    options.onProgress?.({ phase: "model", loaded: bytes.byteLength, total: bytes.byteLength });
  } else {
    const reader = res.body.getReader();
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      options.onProgress({ phase: "model", loaded, total: Math.max(total, loaded) });
    }
    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
    options.onProgress({ phase: "model", loaded: bytes.byteLength, total: bytes.byteLength });
  }

  if (useCache) {
    const cache = await openModelCache();
    if (cache) {
      try {
        await cache.put(
          href,
          new Response(bytes.slice().buffer, {
            headers: {
              "Content-Type": "application/octet-stream",
              "Content-Length": String(bytes.byteLength),
            },
          }),
        );
      } catch {
        // Ignore quota / private-browsing Cache Storage failures; model still runs in memory
      }
    }
  }

  return bytes;
}

/** Delete all locally cached `warp-stt` model weights from browser Cache Storage. */
export async function deleteCachedModel(): Promise<boolean> {
  if (typeof caches === "undefined") return false;
  try {
    return await caches.delete(MODEL_CACHE_NAME);
  } catch {
    return false;
  }
}
