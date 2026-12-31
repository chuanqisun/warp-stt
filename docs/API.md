# Warp STT API Reference

`warp-stt` exposes focused, tree-shakeable ESM entry points with **zero coupling between speech recognition and browser audio capture**, and **zero manual model-path configuration**.

## Entry Points

| Import Path | Role | Dependencies | Runtime |
| :--- | :--- | :--- | :--- |
| `warp-stt` | Root barrel re-exporting `engine`, `audio`, and `worker` | Engine + Audio + Worker | Browser, Node, `esm.sh` |
| `warp-stt/engine` | Pure WebAssembly Relaxed-SIMD ASR & streaming sessions | Zero DOM, zero Web Audio | Browser, Worker, Node |
| `warp-stt/audio` | `MicrophoneCapture`, `AudioRecorder`, `decodeAudioFile`, WAV/PCM utils | Zero WASM, zero ASR | Browser (PCM/WAV in Node) |
| `warp-stt/worker` | Dedicated Web Worker client (`WorkerClient`) | Web Worker + Engine | Browser |
| `warp-stt/worker-host` | Worker script for Vite `import SttWorker from 'warp-stt/worker-host?worker'` | Engine | Web Worker |
| `warp-stt/model` | Bundled multilingual Whistle weights (`16.92 MB`, 7 languages) | Static binary asset | Bundlers / CDN |
| `warp-stt/wasm/warp_stt_{mt,st}.wasm` | Compiled pure-WABT Relaxed-SIMD WASM binaries (`~32 KB` each) | Static binary asset | Bundlers / CDN |

Use `warp-stt/engine` alone when supplying raw 16 kHz mono `Float32Array` PCM from your own Web Audio graph, WebRTC track, LiveKit stream, or Node.js pipeline. Use `warp-stt/audio` when you want turnkey `AudioWorklet` microphone capture, whole-clip recording, or browser audio file decoding.

---

## Zero-Config Bundling

You do **not** need to download, copy, or pass a model URL or WASM path:

```ts
import { SpeechEngine } from 'warp-stt/engine';

const engine = await SpeechEngine.create(); // auto-loads bundled model + optimal WASM (4T MT or 1T ST)
```

- **Vite apps:** Standard `new URL('../models/whistle.cact', import.meta.url)` and `new URL('../dist-wasm/warp_stt_{mt,st}.wasm', import.meta.url)` references are statically analyzed by Vite, which automatically emits **only the single canonical Whistle model** and WASM binaries into `dist/assets/` with full `base` path support (including GitHub Pages subpaths).
- **Browser (`esm.sh`):** Importing from `https://esm.sh/warp-stt` resolves the bundled model and WASM directly from the published package with zero configuration.
- **Node.js:** Reads the bundled `.cact` and `.wasm` files straight from disk via `file://`.
- **Custom hosting (optional):** Pass `modelUrl`, `modelBytes`, `wasmBaseUrl`, `wasmMtUrl`, `wasmStUrl`, or `loadWasm` only if you want to host weights on a custom CDN or override them at runtime.

---

## Three First-Class Transcription Modes

Both `SpeechEngine` (in-process) and `WorkerClient` (dedicated Web Worker) implement the exact same `SpeechRecognizer` contract across all three modes:

| Mode | Input → Output | When to Use |
| :--- | :--- | :--- |
| **Batch** (`transcribe`) | Full audio in → full text out | Recorded files, voice notes, push-to-talk clips, offline Node jobs. |
| **Half-Duplex** (`mode: 'half-duplex'`) | Stream audio chunks in → hold text → `finalize()` | Dictation / push-to-talk where you want **0.00% quality loss** vs. Batch while front-loading heavy encoder/decoder work as the user speaks (`7–10×` faster `finalize()` on long utterances). |
| **Full-Duplex** (`mode: 'full-duplex'`) | Stream audio chunks in → stream finalized + tentative text out live | Live captions, voice assistants, and real-time dictation with tunable latency vs. accuracy (`speed` / `balanced` / `quality`). |

### 1. Batch Mode (`transcribe`)

Send complete 16 kHz mono `Float32Array` PCM (any length) and get the complete transcript, optional `L4H4` word timestamps, and timing metrics (`ttftMs`, `tokensPerSec`, `xRealtime`). Clips `<= 30 s` run in a single batched 5-beam pass; clips `> 30 s` automatically segment via `StreamAtt` without truncation.

```ts
import { SpeechEngine } from 'warp-stt/engine';

const engine = await SpeechEngine.create();

const res = engine.transcribe(pcm16k, {
  language: 'en',    // 'en' | 'de' | 'fr' | 'es' | 'it' | 'nl' | 'pl'
  beamSize: 5,       // 1..5 (default 5)
  timestamps: true,  // calibrated Layer-4 Head-4 cross-attention word timings
  onToken: (ev) => {
    // Live token stream during single-window decode (<= 30 s)
    console.log(ev.text, `${ev.elapsedMs.toFixed(1)}ms`);
  },
});

console.log(res.text);
console.log(res.words); // [{ text, startSec, endSec, startTokenIndex, endTokenIndex }]
console.log(`TTFT ${res.ttftMs.toFixed(1)} ms · ${res.tokensPerSec.toFixed(0)} tok/s · ${res.xRealtime.toFixed(1)}× RT`);
```

### 2. Half-Duplex Mode (`createSession({ mode: 'half-duplex' })`)

Stream audio chunks as they arrive and process bounded `StreamAtt` window passes silently in the background (`24 s` ceiling, `4 s` retained context). No tentative text is emitted while streaming (`push()` returns `null`). When the user finishes speaking or uploading, call `finalize()` to emit the complete transcript:

- **Clips `<= 24 s`:** `100%` bit-exact parity with Batch mode (`0.00%` WER difference).
- **Long streams (`> 24 s`):** Front-loads completed segments as audio arrives, cutting `finalize()` wall time by **`7–10×`** (`86.6 ms` vs. `865.2 ms` on 95 s of speech) with **0.00% quality degradation** vs. Batch.

```ts
const session = engine.createSession({
  mode: 'half-duplex',
  language: 'en',
  onUpdate: (u) => {
    // Called ONLY once on finalize() (u.isFinal === true, u.pending === '')
    console.log(u.committed, u.stats.finalizeMs, u.stats.frontloadedPasses);
  },
});

for (const chunk16k of incomingAudioChunks) {
  await session.push(chunk16k); // silently front-loads completed windows; returns null
}

const final = await session.finalize();
console.log(final.text);
console.log(final.stats); // { finalizeMs, frontloadedPasses, frontloadedMs, lastTtftMs, tokensPerSec, ... }
```

### 3. Full-Duplex Mode (`createSession({ mode: 'full-duplex' })`)

Stream audio chunks in and receive live updates separating **strictly immutable finalized text** (`u.committed`) from **tentative tail text** (`u.pending`) powered by `SimulAlign` (`AlignAtt` + `StabilitySpan` + `TailGuard`) and `StreamAtt` bounded windowing.

Choose one of three calibrated presets (adjustable live mid-stream via `session.updateOptions()`):

| Preset | Acoustic Lag | Stability Span | Tail Guard | Character |
| :--- | :---: | :---: | :---: | :--- |
| `'speed'` | `480 ms` | `250 ms` | `1` word | Snappiest live feedback (`~590 ms` avg commit lag) |
| `'balanced'` _(default)_ | `720 ms` | `750 ms` | `1` word | Recommended default (`~948 ms` avg lag, `0.80%` WER on 95s stream) |
| `'quality'` | `960 ms` | `1000 ms` | `2` words | Maximum stability (`~1,214 ms` avg lag, highest accuracy) |

```ts
const session = engine.createSession({
  mode: 'full-duplex',
  preset: 'balanced', // 'speed' | 'balanced' | 'quality'
  language: 'en',
  onUpdate: (u) => {
    // Render finalized and tentative text cleanly in a single paragraph:
    committedEl.textContent = u.committed;
    pendingEl.textContent = u.pending ? (u.committed ? ` ${u.pending}` : u.pending) : '';
  },
});

for (const chunk16k of liveMicChunks) {
  await session.push(chunk16k);
}

// Switch latency/accuracy preset or language on the fly:
await session.updateOptions({ preset: 'quality' });

const final = await session.finalize();
```

---

## Off-Main-Thread Worker (`warp-stt/worker`)

Keep all WebAssembly compilation, weight unpacking, and inference off the UI thread with `WorkerClient`. It implements the exact same `SpeechRecognizer` interface (`transcribe`, `createSession`, `dispose`) as `SpeechEngine`.

### With Vite (Zero Model/WASM Config)

```ts
import { WorkerClient } from 'warp-stt/worker';
import SttWorker from 'warp-stt/worker-host?worker';

const stt = await WorkerClient.create({
  createWorker: () => new SttWorker(),
  onProgress: ({ phase, loaded, total }) => {
    console.log(phase, total > 0 ? Math.round((loaded / total) * 100) : 0);
  },
});

// Use identically to SpeechEngine across Batch, Half-Duplex, and Full-Duplex:
const res = await stt.transcribe(pcm16k, { language: 'en', timestamps: true });
const session = stt.createSession({ mode: 'full-duplex', preset: 'balanced', onUpdate });
```

> **Multi-threaded `SharedArrayBuffer` acceleration:** Serving your app with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` unlocks 4-thread WASM execution (`~180× RT`). Without those headers, `warp-stt` automatically falls back to single-threaded `warp_stt_st.wasm` (`~86× RT`) with identical accuracy.

---

## Engine Reference (`warp-stt/engine`)

### `SpeechEngine.create(options?: EngineOptions): Promise<SpeechEngine>`

Probes browser/Node capabilities (`detectCapabilities()`), loads the bundled WASM binary (`warp_stt_mt.wasm` when `SharedArrayBuffer` + cross-origin isolation are available and `threads > 1`, otherwise `warp_stt_st.wasm`) and bundled `models/whistle.cact`, and unpacks weights into linear memory.

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `threads` | `number` | `auto` (`min(4, cores)` if COI, else `1`) | WASM thread pool size (`1` = single-threaded, `2..8` = shared-memory pool). |
| `modelUrl` | `string \| URL` | bundled `models/whistle.cact` | Override URL for `.cact` model weights. |
| `modelBytes` | `Uint8Array` | — | Pre-loaded `.cact` bytes (skips fetch). |
| `wasmBaseUrl` | `string \| URL` | bundled `dist-wasm/` | Override base URL for `warp_stt_{mt,st}.wasm`. |
| `wasmMtUrl` / `wasmStUrl` | `string` | — | Explicit URLs for MT / ST WASM binaries. |
| `wasmBytes` | `Uint8Array` | — | Pre-loaded `.wasm` bytes. |
| `loadWasm` | `(filename: string) => Promise<ArrayBuffer \| Uint8Array>` | — | Custom WASM loader hook. |
| `onProgress` | `(ev: ProgressEvent) => void` | — | Download & init progress callback (`'wasm' \| 'model' \| 'init'`). |

#### Properties on `SpeechEngine` & `WorkerClient`

- `threads: number` — Active WASM thread count.
- `sharedMemory: boolean` — Whether shared memory (`warp_stt_mt.wasm`) is active.
- `wasmByteLength: number` — Size in bytes of the loaded `.wasm` module.
- `initMs: number` — Initialization wall time in milliseconds.
- `sampleRate: 16000` — Required input PCM sample rate (`SAMPLE_RATE`).
- `modelInfo: ModelInfo` — Model metadata (`decLayers`, `engramCount`, `vocabSize`, `languages`, `modelByteLength`, `totalMemBytes`).

#### `TranscribeResult` (Batch Mode)

```ts
interface TranscribeResult {
  text: string;
  tokenIds: number[];
  tokenFrames?: number[];   // encoder frame index (80 ms/frame) per token when timestamps=true
  words?: WordTiming[];     // word-level startSec / endSec when timestamps=true
  ttftMs: number;           // time to first decoded token (ms)
  decodeMs: number;         // total decoder wall time (ms)
  totalMs: number;          // end-to-end encode + decode time (ms)
  audioSec: number;         // input duration in seconds
  xRealtime: number;        // audioSec / (totalMs / 1000)
  tokensPerSec: number;     // decoded tokens per second
  encode: EncodeStats;      // { melFrames, encoderFrames, melMs, stemMs, encoderMs, totalMs }
  beamSize: number;
}
```

#### `TranscriptUpdate` & `SessionStats` (Half-Duplex & Full-Duplex)

```ts
interface TranscriptUpdate {
  mode: 'half-duplex' | 'full-duplex';
  committed: string;        // strictly append-only finalized transcript
  committedDelta: string;   // newly finalized text added on this update
  pending: string;          // tentative live tail (always '' in half-duplex & on isFinal)
  text: string;             // combined committed + pending
  words: WordTiming[];      // committed words with absolute stream timestamps
  isFinal: boolean;         // true on finalize()
  stats: SessionStats;      // { passes, frontloadedPasses, frontloadedMs, finalizeMs,
                            //   lastPassMs, lastTtftMs, avgWordLatencyMs, tokensPerSec,
                            //   totalTokens, meanPassMs, maxPassMs, activeWindowSec,
                            //   totalAudioSec, trimCount, cpuPercent, realtimeMisses }
}
```

---

## Audio Utilities (`warp-stt/audio`) — Optional & Decoupled

`warp-stt/engine` has **zero** dependency on `warp-stt/audio`. Import these helpers only if you don't bring your own audio pipeline:

- **`MicrophoneCapture`**: Low-latency `AudioWorklet` (with `ScriptProcessorNode` fallback) live microphone stream downsampled cleanly to 16 kHz mono `Float32Array` chunks (`start({ onChunk, onLevel, chunkMs })`, `stop()`).
- **`AudioRecorder`**: Whole-utterance microphone recorder returning `{ pcm, durationSec, sampleRate }` on `stop()` (ideal for Batch mode).
- **`decodeAudioFile(source: Blob | ArrayBuffer)`**: Decodes WAV/MP3/OGG/M4A/WebM files via `AudioContext.decodeAudioData` (or zero-DOM WAV parser) and resamples to 16 kHz mono `Float32Array`.
- **Pure PCM / WAV helpers (Browser & Node):** `resampleTo16k`, `downmixToMono`, `computeRms`, `encodeWav`, `decodeWav`.

---

## Zero-Build Single-HTML (`esm.sh`)

Run `warp-stt` in a plain `.html` page without a bundler — see [`demo/public/minimal.html`](../demo/public/minimal.html):

```html
<script type="module">
  import { SpeechEngine, MicrophoneCapture } from 'https://esm.sh/warp-stt';

  const engine = await SpeechEngine.create();
  const session = engine.createSession({
    mode: 'full-duplex', // or 'half-duplex'
    preset: 'balanced',  // 'speed' | 'balanced' | 'quality'
    onUpdate: (u) => console.log(u.committed, '|', u.pending),
  });

  const mic = new MicrophoneCapture();
  await mic.start({ onChunk: (pcm16k) => session.push(pcm16k) });
</script>
```
