import { resolve } from "node:path";
import { defineConfig } from "vite";

const ROOT = resolve(import.meta.dirname, "..");

const COOP_COEP_HEADERS = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
  "Cross-Origin-Resource-Policy": "same-origin",
};

export default defineConfig({
  root: import.meta.dirname,
  base: process.env.VITE_BASE ?? "./",
  assetsInclude: ["**/*.cact", "**/*.wasm", "**/*.wav"],
  resolve: {
    alias: [
      { find: /^warp-stt\/worker-host(\?.*)?$/, replacement: `${resolve(ROOT, "src/worker.ts")}$1` },
      { find: /^warp-stt\/worker$/, replacement: resolve(ROOT, "src/worker-client.ts") },
      { find: /^warp-stt\/engine$/, replacement: resolve(ROOT, "src/engine-entry.ts") },
      { find: /^warp-stt\/audio$/, replacement: resolve(ROOT, "src/audio.ts") },
      { find: /^warp-stt\/model(\?.*)?$/, replacement: `${resolve(ROOT, "models/whistle.cact")}$1` },
      { find: /^warp-stt\/wasm\/(.*)$/, replacement: `${resolve(ROOT, "dist-wasm")}/$1` },
      { find: /^warp-stt$/, replacement: resolve(ROOT, "src/index.ts") },
    ],
  },
  worker: { format: "es" },
  build: {
    outDir: resolve(import.meta.dirname, "dist"),
    emptyOutDir: true,
    target: "es2022",
  },
  server: {
    port: 5173,
    headers: COOP_COEP_HEADERS,
    fs: { allow: [ROOT] },
  },
  preview: {
    port: 4173,
    headers: COOP_COEP_HEADERS,
  },
});
