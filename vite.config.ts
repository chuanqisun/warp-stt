import { resolve } from 'node:path';
import { defineConfig } from 'vite';

export default defineConfig({
  build: {
    target: 'es2022',
    sourcemap: true,
    emptyOutDir: true,
    lib: {
      entry: {
        index: resolve(__dirname, 'src/index.ts'),
        'engine-entry': resolve(__dirname, 'src/engine-entry.ts'),
        streaming: resolve(__dirname, 'src/streaming.ts'),
        worker: resolve(__dirname, 'src/worker.ts'),
        'audio-capture': resolve(__dirname, 'src/audio-capture.ts'),
      },
      formats: ['es'],
      fileName: (_format, entryName) => `${entryName}.js`,
    },
    rollupOptions: {
      external: ['node:worker_threads', 'node:fs', 'node:path', 'node:url'],
    },
  },
});
