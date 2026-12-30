import { resolve } from 'node:path';
import { defineConfig } from 'vite';

const ROOT = resolve(__dirname, '..');

const COOP_COEP_HEADERS = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
  'Cross-Origin-Resource-Policy': 'same-origin',
};

export default defineConfig({
  root: __dirname,
  base: process.env.VITE_BASE ?? './',
  assetsInclude: ['**/*.cact', '**/*.wasm', '**/*.wav'],
  resolve: {
    alias: [
      { find: /^whistle-wasm\/worker(\?.*)?$/, replacement: `${resolve(ROOT, 'src/worker.ts')}$1` },
      { find: /^whistle-wasm\/engine$/, replacement: resolve(ROOT, 'src/engine-entry.ts') },
      { find: /^whistle-wasm\/streaming$/, replacement: resolve(ROOT, 'src/streaming.ts') },
      { find: /^whistle-wasm\/audio$/, replacement: resolve(ROOT, 'src/audio-capture.ts') },
      { find: /^whistle-wasm\/wasm\/(.*)$/, replacement: `${resolve(ROOT, 'dist-wasm')}/$1` },
      { find: /^whistle-wasm$/, replacement: resolve(ROOT, 'src/index.ts') },
    ],
  },
  worker: {
    format: 'es',
  },
  build: {
    outDir: resolve(__dirname, 'dist'),
    emptyOutDir: true,
    target: 'es2022',
  },
  server: {
    port: 5173,
    headers: COOP_COEP_HEADERS,
    fs: {
      allow: [ROOT],
    },
  },
  preview: {
    port: 4173,
    headers: COOP_COEP_HEADERS,
  },
});
