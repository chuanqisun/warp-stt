# Warp STT API Reference

Warp STT splits speech recognition, browser audio capture, and worker orchestration into small, tree-shakeable ESM entry points. Because each subpath carries only its own dependencies and resolves the single bundled model automatically, you can adopt the full stack or plug the core engine into an existing audio pipeline without path configuration.

## Entry Points

| Import Path                           | Role                                                                              | Dependencies             | Runtime                   |
| :------------------------------------ | :-------------------------------------------------------------------------------- | :----------------------- | :------------------------ |
| `warp-stt`                            | Root barrel re-exporting `engine`, `audio`, and `worker`                          | Engine, Audio, Worker    | Browser, Node, `esm.sh`   |
| `warp-stt/engine`                     | Raw WebAssembly Relaxed-SIMD ASR and streaming sessions                           | Zero DOM, zero Web Audio | Browser, Worker, Node     |
| `warp-stt/audio`                      | `MicrophoneCapture`, `AudioRecorder`, `decodeAudioFile`, WAV/PCM helpers          | Zero WASM, zero ASR      | Browser (PCM/WAV in Node) |
| `warp-stt/worker`                     | Dedicated Web Worker client (`WorkerClient`)                                      | Web Worker and Engine    | Browser                   |
| `warp-stt/worker-host`                | Worker host module for Vite `import SttWorker from 'warp-stt/worker-host?worker'` | Engine                   | Web Worker                |
| `warp-stt/model`                      | Bundled multilingual Whistle weights (`16.92 MB`, 7 languages)                    | Static binary asset      | Bundlers, CDN             |
| `warp-stt/wasm/warp_stt_{mt,st}.wasm` | Compiled raw WebAssembly Relaxed-SIMD binaries (`~32 KB` each)                    | Static binary asset      | Bundlers, CDN             |

Import `warp-stt/engine` on its own whenever your application already captures 16 kHz mono `Float32Array` PCM through Web Audio, WebRTC, LiveKit, or a Node.js stream. Add `warp-stt/audio` when you want turnkey `AudioWorklet` microphone capture, whole-clip recording, or browser audio file decoding.

## Zero-Config Bundling

Initializing Warp STT requires no downloaded weights, no static-folder copies, and no URL arguments:

```ts
import { SpeechEngine } from "warp-stt/engine";

const engine = await SpeechEngine.create(); // loads bundled model and optimal WASM (4T MT or 1T ST)
```

Behind that single call, `src/engine.ts` references `models/whistle.cact` and `dist-wasm/warp_stt_{mt,st}.wasm` through static `new URL(..., import.meta.url)` expressions. Each target environment handles those URLs natively:

- **Vite applications:** Static asset analysis emits only the single canonical Whistle model and WASM binaries into `dist/assets/`, rewriting their URLs automatically for any `base` path (including GitHub Pages subpaths).
- **Zero-build browsers (`esm.sh`):** Importing from `https://esm.sh/warp-stt` loads the WASM binaries directly from `esm.sh` and routes `models/whistle.cact` to `cdn.jsdelivr.net/npm/warp-stt@<version>/models/whistle.cact` (because `esm.sh` strips `.cact` files during tarball extraction).
- **Node.js:** Local `file://` URLs read the weights and WASM straight from `node_modules`.
- **Custom hosting (optional):** Pass `modelUrl`, `modelBytes`, `wasmBaseUrl`, `wasmMtUrl`, `wasmStUrl`, or `loadWasm` only when serving assets from your own CDN or in-memory buffer.

### Respectful Download Consent and Cache Management

Because `models/whistle.cact` is `16.9 MB`, browser applications can ask users before downloading, display live progress, cache the weights offline in Browser Cache Storage (`warp-stt-models-v1`), and delete them on demand using the built-in helpers from `warp-stt/engine`:

```ts
import { SpeechEngine, MODEL_BYTE_LENGTH, hasCachedModel, downloadModel, deleteCachedModel } from "warp-stt/engine";

if (!(await hasCachedModel())) {
  // Prompt user before fetching (MODEL_BYTE_LENGTH === 16_919_407 bytes)
}

const modelBytes = await downloadModel({
  onProgress: ({ loaded, total }) => console.log(`${Math.round((loaded / total) * 100)}%`),
});
const engine = await SpeechEngine.create({ modelBytes });

// Free cached browser storage anytime:
await engine.dispose();
await deleteCachedModel();
```

## Three Transcription Modes

Both `SpeechEngine` (in-process) and `WorkerClient` (dedicated Web Worker) implement the same `SpeechRecognizer` contract. Choosing between the three modes depends strictly on when audio arrives and when text should appear:

| Mode                                    | Input to Output                               | Best Fit                                                                                                                                                                              |
| :-------------------------------------- | :-------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Batch** (`transcribe`)                | Full audio to full text                       | Recorded files, voice notes, push-to-talk clips, and offline Node.js jobs.                                                                                                            |
| **Half-Duplex** (`mode: 'half-duplex'`) | Stream audio in, hold text, then `finalize()` | Dictation and chunked uploads that require **0.00% quality loss** against Batch while front-loading work as the speaker talks (`7×` to `10×` faster `finalize()` on long utterances). |
| **Full-Duplex** (`mode: 'full-duplex'`) | Stream audio in, stream text out live         | Live captions, voice agents, and real-time dictation with a tunable latency-accuracy preference (`speed`, `balanced`, `quality`).                                                     |

### 1. Batch Mode (`transcribe`)

Batch mode accepts a complete 16 kHz mono `Float32Array` buffer of any length and returns the full transcript, optional word timestamps, and timing metrics (`ttftMs`, `tokensPerSec`, `xRealtime`). Clips up to 30 s execute in one batched 5-beam pass; longer recordings automatically segment through `StreamAtt` without truncation.

```ts
import { SpeechEngine } from "warp-stt/engine";

const engine = await SpeechEngine.create();

const res = engine.transcribe(pcm16k, {
  language: "en", // 'en' | 'de' | 'fr' | 'es' | 'it' | 'nl' | 'pl'
  beamSize: 5, // 1..5 (default 5)
  timestamps: true, // calibrated Layer-4 Head-4 cross-attention word timings
  onToken: (ev) => {
    // Emitted per decoded token during single-window inference (<= 30 s)
    console.log(ev.text, `${ev.elapsedMs.toFixed(1)}ms`);
  },
});

console.log(res.text);
console.log(res.words); // [{ text, startSec, endSec, startTokenIndex, endTokenIndex }]
console.log(`TTFT ${res.ttftMs.toFixed(1)} ms · ${res.tokensPerSec.toFixed(0)} tok/s · ${res.xRealtime.toFixed(1)}× RT`);
```

### 2. Half-Duplex Mode (`createSession({ mode: 'half-duplex' })`)

When audio arrives incrementally but the UI should display text only after the speaker stops, open a Half-Duplex session. While chunks flow into `push()`, the session holds all text (`push()` returns `null`) and silently front-loads completed `StreamAtt` windows once buffered audio reaches 24 s (retaining 4 s of context). Calling `finalize()` then decodes only the remaining tail:

- **Utterances up to 24 s** produce bit-exact Batch parity (`0.00%` WER difference).
- **Longer streams (over 24 s)** cut `finalize()` wall time by **7× to 10×** (`86.6 ms` versus `865.2 ms` on 95 s of speech) with **0.00% quality degradation** relative to Batch.

```ts
const session = engine.createSession({
  mode: "half-duplex",
  language: "en",
  onUpdate: (u) => {
    // Invoked once on finalize() with u.isFinal === true and u.pending === ''
    console.log(u.committed, u.stats.finalizeMs, u.stats.frontloadedPasses);
  },
});

for (const chunk16k of incomingAudioChunks) {
  await session.push(chunk16k); // buffers audio and silently front-loads long streams; returns null
}

const final = await session.finalize();
console.log(final.text);
console.log(final.stats); // { finalizeMs, frontloadedPasses, frontloadedMs, lastTtftMs, tokensPerSec, ... }
```

### 3. Full-Duplex Mode (`createSession({ mode: 'full-duplex' })`)

When users expect words on screen as they speak, open a Full-Duplex session. Each inference hop separates **strictly append-only finalized text** (`u.committed`) from **tentative live tail text** (`u.pending`) using `SimulAlign` (`AlignAtt`, `StabilitySpan`, and `TailGuard`) and `StreamAtt` bounded windowing.

Tune the latency-accuracy tradeoff with one of three calibrated presets, which you can also update mid-stream through `session.updateOptions()`:

| Preset                   | Acoustic Lag | Stability Span | Tail Guard | Profile                                                             |
| :----------------------- | :----------: | :------------: | :--------: | :------------------------------------------------------------------ |
| `'speed'`                |   `480 ms`   |    `250 ms`    | `0` words  | Lowest emission latency (`~590 ms` average word lag)                |
| `'balanced'` _(default)_ |   `640 ms`   |    `750 ms`    |  `1` word  | Default balance (`~948 ms` average lag, `0.80%` WER on 95 s stream) |
| `'quality'`              |   `960 ms`   |   `1,000 ms`   | `2` words  | Maximum stability and accuracy (`~1,214 ms` average lag)            |

```ts
const session = engine.createSession({
  mode: "full-duplex",
  preset: "balanced", // 'speed' | 'balanced' | 'quality'
  language: "en",
  onUpdate: (u) => {
    // Display finalized and tentative text cleanly in a single paragraph
    committedEl.textContent = u.committed;
    pendingEl.textContent = u.pending ? (u.committed ? ` ${u.pending}` : u.pending) : "";
  },
});

for (const chunk16k of liveMicChunks) {
  await session.push(chunk16k);
}

// Adjust preset or language without resetting the active stream
await session.updateOptions({ preset: "quality" });

const final = await session.finalize();
console.log(`Avg word latency: ${final.stats.avgWordLatencyMs} ms`);
```

## Off-Main-Thread Worker (`warp-stt/worker`)

Running WebAssembly inside a dedicated Web Worker keeps UI rendering and microphone capture completely responsive. `WorkerClient` exposes the exact same `SpeechRecognizer` methods (`transcribe`, `createSession`, `dispose`) as `SpeechEngine`, so migrating an app takes only a two-line swap:

```ts
import { WorkerClient } from "warp-stt/worker";
import SttWorker from "warp-stt/worker-host?worker";

const stt = await WorkerClient.create({
  createWorker: () => new SttWorker(),
  onProgress: ({ phase, loaded, total }) => {
    console.log(phase, total > 0 ? Math.round((loaded / total) * 100) : 0);
  },
});

// Identical API across Batch, Half-Duplex, and Full-Duplex
const res = await stt.transcribe(pcm16k, { language: "en", timestamps: true });
const session = stt.createSession({ mode: "full-duplex", preset: "balanced", onUpdate });
```

> **Multi-threaded acceleration:** Serving your site with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` unlocks the 4-thread `SharedArrayBuffer` pool (`~180× RT`). Without those headers, Warp STT automatically loads single-threaded `warp_stt_st.wasm` (`~86× RT`) with bit-exact accuracy.

## Engine Reference (`warp-stt/engine`)

### `SpeechEngine.create(options?: EngineOptions): Promise<SpeechEngine>`

Probes runtime SIMD and threading capabilities (`detectCapabilities()`), fetches the optimal bundled WASM binary (`warp_stt_mt.wasm` when cross-origin isolated with `threads > 1`, otherwise `warp_stt_st.wasm`) and bundled `models/whistle.cact`, and unpacks the model into linear memory.

| Option                    | Type                                                       | Default                                   | Description                                                                 |
| :------------------------ | :--------------------------------------------------------- | :---------------------------------------- | :-------------------------------------------------------------------------- |
| `threads`                 | `number`                                                   | `auto` (`min(4, cores)` if COI, else `1`) | WASM thread count (`1` for single-threaded, `2..8` for shared-memory pool). |
| `modelUrl`                | `string \| URL`                                            | bundled `models/whistle.cact`             | Override URL for `.cact` model weights.                                     |
| `modelBytes`              | `Uint8Array`                                               | -                                         | Pre-loaded `.cact` bytes (bypasses network or disk fetch).                  |
| `wasmBaseUrl`             | `string \| URL`                                            | bundled `dist-wasm/`                      | Override base URL for `warp_stt_{mt,st}.wasm`.                              |
| `wasmMtUrl` / `wasmStUrl` | `string`                                                   | -                                         | Explicit URLs for the multi-threaded and single-threaded WASM binaries.     |
| `wasmBytes`               | `Uint8Array`                                               | -                                         | Pre-loaded `.wasm` bytes.                                                   |
| `loadWasm`                | `(filename: string) => Promise<ArrayBuffer \| Uint8Array>` | -                                         | Custom WASM binary loader hook.                                             |
| `onProgress`              | `(ev: ProgressEvent) => void`                              | -                                         | Progress callback across `'wasm'`, `'model'`, and `'init'` phases.          |

#### Properties on `SpeechEngine` and `WorkerClient`

- `threads: number`: Active WASM thread count.
- `sharedMemory: boolean`: `true` when `warp_stt_mt.wasm` runs on a shared linear memory.
- `wasmByteLength: number`: Byte size of the loaded `.wasm` binary.
- `initMs: number`: Wall-clock initialization duration in milliseconds.
- `sampleRate: 16000`: Required input PCM sample rate (`SAMPLE_RATE`).
- `modelInfo: ModelInfo`: Loaded model metadata (`decLayers`, `engramCount`, `vocabSize`, `languages`, `modelByteLength`, `totalMemBytes`).

#### `TranscribeResult` (Batch Mode)

```ts
interface TranscribeResult {
  text: string;
  tokenIds: number[];
  tokenFrames?: number[]; // encoder frame index (80 ms/frame) per token when timestamps=true
  words?: WordTiming[]; // word-level startSec / endSec boundaries when timestamps=true
  ttftMs: number; // time to first decoded token (ms)
  decodeMs: number; // total decoder wall time (ms)
  totalMs: number; // end-to-end encode + decode time (ms)
  audioSec: number; // input audio duration in seconds
  xRealtime: number; // audioSec / (totalMs / 1000)
  tokensPerSec: number; // decoded tokens per second
  encode: EncodeStats; // { melFrames, encoderFrames, melMs, stemMs, encoderMs, totalMs }
  beamSize: number;
}
```

#### `TranscriptUpdate` and `SessionStats` (Half-Duplex and Full-Duplex)

```ts
interface TranscriptUpdate {
  mode: "half-duplex" | "full-duplex";
  committed: string; // strictly append-only finalized transcript
  committedDelta: string; // newly finalized text added on this update
  pending: string; // tentative live tail (always '' in half-duplex and on isFinal)
  text: string; // combined committed + pending text
  words: WordTiming[]; // committed words with absolute stream timestamps
  isFinal: boolean; // true on finalize()
  stats: SessionStats; // { passes, frontloadedPasses, frontloadedMs, finalizeMs,
  //   lastPassMs, lastTtftMs, avgWordLatencyMs, tokensPerSec,
  //   totalTokens, meanPassMs, maxPassMs, activeWindowSec,
  //   totalAudioSec, trimCount, cpuPercent, realtimeMisses }
}
```

## Optional Audio Utilities (`warp-stt/audio`)

Because `warp-stt/engine` has zero dependency on Web Audio or DOM APIs, `warp-stt/audio` is entirely optional. Import its utilities whenever you want turnkey browser audio plumbing:

- **`MicrophoneCapture`**: Streams live microphone audio through an inline `AudioWorklet` (falling back to `ScriptProcessorNode`), downsampling cleanly to 16 kHz mono `Float32Array` chunks (`start({ onChunk, onLevel, chunkMs })`, `stop()`).
- **`AudioRecorder`**: Records complete utterances for Batch mode and resolves `{ pcm, durationSec, sampleRate, toWavBlob }` on `stop()`.
- **`decodeAudioFile(source: Blob | ArrayBuffer)`**: Decodes WAV, MP3, OGG, M4A, or WebM files via `AudioContext.decodeAudioData` (using a zero-DOM parser for WAV) and resamples to 16 kHz mono PCM.
- **PCM and WAV helpers (Browser and Node):** `resampleTo16k`, `downmixToMono`, `computeRms`, `encodeWav`, and `decodeWav`.

## Zero-Build Single-HTML (`esm.sh`)

To run Warp STT in a standalone HTML page without a bundler, import directly from `esm.sh`. See [`demo/public/minimal.html`](../demo/public/minimal.html) for a complete runnable page:

```html
<script type="module">
  import { SpeechEngine, MicrophoneCapture } from "https://esm.sh/warp-stt";

  const engine = await SpeechEngine.create();
  const session = engine.createSession({
    mode: "full-duplex", // or 'half-duplex'
    preset: "balanced", // 'speed' | 'balanced' | 'quality'
    onUpdate: (u) => console.log(u.committed, "|", u.pending),
  });

  const mic = new MicrophoneCapture();
  await mic.start({ onChunk: (pcm16k) => session.push(pcm16k) });
</script>
```
