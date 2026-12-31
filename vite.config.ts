import { resolve } from 'node:path';
import { defineConfig } from 'vite';

export default defineConfig({
  build: {
    target: 'es2022',
    sourcemap: true,
    emptyOutDir: true,
    assetsInlineLimit: 0,
    lib: {
      entry: {
        index: resolve(__dirname, 'src/index.ts'),
        engine: resolve(__dirname, 'src/engine-entry.ts'),
        audio: resolve(__dirname, 'src/audio.ts'),
        'worker-client': resolve(__dirname, 'src/worker-client.ts'),
        worker: resolve(__dirname, 'src/worker.ts'),
      },
      formats: ['es'],
      fileName: (_format, entryName) => `${entryName}.js`,
    },
    rollupOptions: {
      external: ['node:worker_threads', 'node:fs/promises', 'node:fs', 'node:path', 'node:url'],
    },
  },
});
