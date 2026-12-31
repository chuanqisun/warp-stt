// SPDX-License-Identifier: Apache-2.0
// Zero-dependency asset resolution, streaming binary fetch, and browser Cache Storage helpers for `warp-stt`.
// Kept separate from `engine.ts` so UI shells can manage cached weights without pulling engine code onto the main thread.

import { isNodeRuntime } from "./capabilities.js";
import type { ProgressEvent } from "./types.js";

/** Exact byte length of the bundled multilingual `models/whistle.cact` weights (`16.92 MB`). */
const MODEL_BYTE_LENGTH = 16_919_407 as const;
const MODEL_CACHE_NAME = "warp-stt-models-v1" as const;

const ESM_SH_ASSET_RE = /^(?:\/v\d+)?\/((?:@[^/]+\/)?[^/]+@[^/]+)\/(?:(?:es\d{4}|esnext|denonext|node)\/)?(?:.*\/)?(dist-wasm|models)\/(.+)$/;

/** Normalize package asset URLs when served from `esm.sh` (routes `.cact` weights to jsDelivr). */
export function normalizeCdnAssetUrl(url: URL): URL {
  if (url.hostname !== "esm.sh") return url;
  const match = url.pathname.match(ESM_SH_ASSET_RE);
  if (!match) return url;
  const [, pkgWithVersion, dir, file] = match;
  return dir === "models"
    ? new URL(`https://cdn.jsdelivr.net/npm/${pkgWithVersion}/models/${file}`)
    : new URL(`/${pkgWithVersion}/dist-wasm/${file}`, url.origin);
}

export type WasmBinaryName = "warp_stt_mt.wasm" | "warp_stt_st.wasm" | "warp_stt_mt_simd.wasm" | "warp_stt_st_simd.wasm";

export function resolveDefaultWasmUrl(filename: WasmBinaryName): URL {
  switch (filename) {
    case "warp_stt_mt.wasm":
      return normalizeCdnAssetUrl(new URL("../dist-wasm/warp_stt_mt.wasm", import.meta.url));
    case "warp_stt_st.wasm":
      return normalizeCdnAssetUrl(new URL("../dist-wasm/warp_stt_st.wasm", import.meta.url));
    case "warp_stt_mt_simd.wasm":
      return normalizeCdnAssetUrl(new URL("../dist-wasm/warp_stt_mt_simd.wasm", import.meta.url));
    case "warp_stt_st_simd.wasm":
      return normalizeCdnAssetUrl(new URL("../dist-wasm/warp_stt_st_simd.wasm", import.meta.url));
  }
}

export function resolveDefaultModelUrl(): URL {
  return normalizeCdnAssetUrl(new URL("../models/whistle.cact", import.meta.url));
}

function runtimeBaseUrl(): string {
  return (typeof document !== "undefined" && document.baseURI) || (typeof location !== "undefined" && location.href) || import.meta.url;
}

export function resolveUrlString(url?: string | URL): string | undefined {
  if (!url) return undefined;
  if (url instanceof URL) return url.href;
  try {
    return new URL(url, runtimeBaseUrl()).href;
  } catch {
    return url;
  }
}

export function resolveWasmUrl(filename: WasmBinaryName, baseUrl?: string | URL): URL {
  if (!baseUrl) return resolveDefaultWasmUrl(filename);
  if (baseUrl instanceof URL) {
    return new URL(filename, baseUrl.href.endsWith("/") ? baseUrl : new URL(`${baseUrl.href}/`));
  }
  const dir = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  return new URL(filename, new URL(dir, runtimeBaseUrl()));
}

export async function fetchBinary(
  url: string | URL,
  phase: "wasm" | "model",
  options: { signal?: AbortSignal; onProgress?: (ev: ProgressEvent) => void } = {},
): Promise<Uint8Array> {
  const href = url instanceof URL ? url.href : url;
  const { signal, onProgress } = options;

  if (href.startsWith("file://") && isNodeRuntime()) {
    const fsSpec = "node:fs/promises";
    const urlSpec = "node:url";
    const [{ readFile }, { fileURLToPath }] = (await Promise.all([import(/* @vite-ignore */ fsSpec), import(/* @vite-ignore */ urlSpec)])) as [
      { readFile(p: string): Promise<Uint8Array> },
      { fileURLToPath(u: string): string },
    ];
    const buf = await readFile(fileURLToPath(href));
    const out = new Uint8Array(buf.byteLength);
    out.set(buf);
    onProgress?.({ phase, loaded: out.byteLength, total: out.byteLength });
    return out;
  }

  const res = await fetch(href, { signal });
  if (!res.ok) throw new Error(`Failed to fetch ${phase} (${res.status} ${res.statusText}): ${href}`);
  const expectedTotal = Number(res.headers.get("content-length")) || (phase === "model" ? MODEL_BYTE_LENGTH : 0);

  if (!res.body || !onProgress) {
    const bytes = new Uint8Array(await res.arrayBuffer());
    onProgress?.({ phase, loaded: bytes.byteLength, total: expectedTotal || bytes.byteLength });
    return bytes;
  }

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress({ phase, loaded, total: expectedTotal ? Math.max(expectedTotal, loaded) : 0 });
  }
  const out = new Uint8Array(loaded);
  for (let i = 0, off = 0; i < chunks.length; off += chunks[i++].byteLength) out.set(chunks[i], off);
  onProgress({ phase, loaded: out.byteLength, total: out.byteLength });
  return out;
}

async function openCache(): Promise<Cache | null> {
  if (typeof caches === "undefined") return null;
  try {
    return await caches.open(MODEL_CACHE_NAME);
  } catch {
    return null;
  }
}

export interface ModelDownloadOptions {
  /** Override model URL (defaults to the bundled multilingual Whistle weights). */
  url?: string | URL;
  /** Persist downloaded weights in browser Cache Storage (default `true`). */
  cache?: boolean;
  /** Abort signal to cancel an in-flight download. */
  signal?: AbortSignal;
  onProgress?: (event: ProgressEvent) => void;
}

/** Browser Cache Storage manager for the bundled 16.9 MB Whistle model weights (zero WASM dependencies). */
export const modelCache = {
  byteLength: MODEL_BYTE_LENGTH,
  cacheName: MODEL_CACHE_NAME,

  /** Returns `true` when the model weights are already stored offline in browser Cache Storage. */
  async has(url?: string | URL): Promise<boolean> {
    const cache = await openCache();
    return cache ? Boolean(await cache.match(resolveUrlString(url ?? resolveDefaultModelUrl())!)) : false;
  },

  /** Load model weights from Cache Storage if present, or download with streaming progress and cache them. */
  async download(options: ModelDownloadOptions = {}): Promise<Uint8Array> {
    const href = resolveUrlString(options.url ?? resolveDefaultModelUrl())!;
    const useCache = options.cache ?? true;
    const cache = useCache ? await openCache() : null;

    const hit = cache ? await cache.match(href) : null;
    if (hit) {
      const cached = new Uint8Array(await hit.arrayBuffer());
      options.onProgress?.({ phase: "model", loaded: cached.byteLength, total: cached.byteLength });
      return cached;
    }

    const bytes = await fetchBinary(href, "model", { signal: options.signal, onProgress: options.onProgress });
    if (cache) {
      try {
        await cache.put(
          href,
          new Response(bytes.slice().buffer, {
            headers: { "Content-Type": "application/octet-stream", "Content-Length": String(bytes.byteLength) },
          }),
        );
      } catch {
        // Ignore quota / private-browsing Cache Storage failures; model still runs in memory
      }
    }
    return bytes;
  },

  /** Delete all locally cached `warp-stt` model weights from browser Cache Storage. */
  async clear(): Promise<boolean> {
    if (typeof caches === "undefined") return false;
    try {
      return await caches.delete(MODEL_CACHE_NAME);
    } catch {
      return false;
    }
  },
};
