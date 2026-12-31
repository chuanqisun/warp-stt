# Warp STT API Reference

Warp STT separates speech transcription, browser microphone capture, and worker orchestration into four tree-shakeable ESM entry points. Each subpath mirrors `warp-tts` symmetrically and carries zero symbol collisions when both packages run side by side.

## Entry Points

| Import Path                                   | Role                                                                               | Dependencies             | Runtime                   |
| :-------------------------------------------- | :--------------------------------------------------------------------------------- | :----------------------- | :------------------------ |
| `warp-stt`                                    | Root barrel re-exporting `engine`, `audio`, and `worker`                           | Engine, Audio, Worker    | Browser, Node, `esm.sh`   |
| `warp-stt/engine`                             | `Transcriber`, `TranscriptionSession`, `modelCache`, `getSttCapabilities`          | Zero DOM, zero Web Audio | Browser, Worker, Node     |
| `warp-stt/audio`                              | `Microphone`, `Recorder`, `decodeAudio`, WAV/PCM helpers                           | Zero WASM, zero ASR      | Browser (PCM/WAV in Node) |
| `warp-stt/worker`                             | Dedicated Web Worker client (`WorkerTranscriber`)                                  | Web Worker and Engine    | Browser                   |
| `warp-stt/worker-host`                        | Worker host module for Vite `import SttWorker from 'warp-stt/worker-host?worker'`  | Engine                   | Web Worker                |
| `warp-stt/model`                              | Bundled multilingual Whistle weights (`16.92 MB`, 7 languages)                     | Static binary asset      | Bundlers, CDN             |
| `warp-stt/wasm/warp_stt_{mt,st}{,_simd}.wasm` | Compiled raw WebAssembly Relaxed-SIMD and standard-SIMD binaries (`32` to `36 KB`) | Static binary asset      | Bundlers, CDN             |

Import `warp-stt/engine` alone when your app already supplies 16 kHz mono `Float32Array` PCM from Web Audio, WebRTC, LiveKit, or Node.js. Add `warp-stt/audio` when you want turnkey `AudioWorklet` microphone capture (`Microphone`), whole-clip recording (`Recorder`), or browser audio decoding (`decodeAudio`).

## Zero-Config Bundling and Model Cache

Initializing `Transcriber` requires no downloaded weights, no static-folder copies, and no path configuration:

```ts
import { Transcriber } from "warp-stt/engine";

const stt = await Transcriber.create();
```

Static `new URL(..., import.meta.url)` expressions let each runtime resolve the bundled model and WASM binaries natively. Vite emits them with full `base` path support, Node reads them directly from disk, and `esm.sh` serves `.wasm` natively while routing `.cact` weights to jsDelivr. Pass `model`, `wasmBaseUrl`, `wasmBytes`, or `loadWasm` only when serving assets from custom hosting or memory buffers.

Because `models/whistle.cact` is `16.9 MB`, browser UIs can ask users before downloading, track progress, cache weights offline in Browser Cache Storage (`warp-stt-models-v1`), and delete them later through `modelCache`. The helper carries zero WASM dependencies, so main-thread UI shells stay small:

```ts
import { Transcriber, modelCache } from "warp-stt/engine";

if (!(await modelCache.has())) {
  // Prompt user before fetching (modelCache.byteLength === 16_919_407)
}

const model = await modelCache.download({
  onProgress: ({ loaded, total }) => console.log(`${Math.round((loaded / total) * 100)}%`),
});
const stt = await Transcriber.create({ model });

// Free cached browser storage anytime:
await stt.dispose();
await modelCache.clear();
```

## Three Execution Patterns

Both `Transcriber` (in-process) and `WorkerTranscriber` (dedicated Web Worker) implement the identical `SpeechTranscriber` interface across Batch, Half-Duplex, and Full-Duplex modes.

| Mode                                    | Input to Output                               | Best Fit                                                                                                                                                                              |
| :-------------------------------------- | :-------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Batch** (`transcribe`)                | Full audio to full text                       | Recorded files, voice notes, push-to-talk clips, and offline Node.js jobs.                                                                                                            |
| **Half-Duplex** (`mode: 'half-duplex'`) | Stream audio in, hold text, then `finalize()` | Dictation and chunked uploads that require **0.00% quality loss** against Batch while front-loading work as the speaker talks (`7×` to `10×` faster `finalize()` on long utterances). |
| **Full-Duplex** (`mode: 'full-duplex'`) | Stream audio in, stream text out live         | Live captions, voice agents, and real-time dictation with a tunable latency preset (`speed`, `balanced`, `quality`).                                                                  |

### 1. Batch Transcription (`transcribe`)

`transcribe()` accepts a complete 16 kHz mono `Float32Array` buffer of any length and returns the transcript, optional word timestamps (`TranscriptWord[]`), and timing metrics (`ttftMs`, `tokensPerSec`, `xRealtime`). Clips up to 30 s run in one batched 5-beam pass; longer recordings segment automatically through `StreamAtt` without truncation.

```ts
const res = stt.transcribe(pcm16k, {
  language: "en", // 'en' | 'de' | 'fr' | 'es' | 'it' | 'nl' | 'pl'
  beamSize: 5, // 1..5 (default 5)
  timestamps: true, // calibrated Layer-4 Head-4 cross-attention word timings
  onToken: (ev) => console.log(ev.text, `${ev.elapsedMs.toFixed(1)}ms`),
});

console.log(res.text);
console.log(res.words); // [{ text, startSec, endSec, startTokenIndex, endTokenIndex }]
```

### 2. Pull Streaming Pipeline (`stream`)

`stream()` consumes any `AsyncIterable<Float32Array>` (including `Microphone`) or `ReadableStream<Float32Array>` and yields each `TranscriptUpdate` as audio arrives. When the input stream ends, `stream()` runs `finalize()`, yields the final update (`isFinal: true`), and disposes the underlying session in `finally`.

```ts
// Full-Duplex live streaming directly from Microphone:
await mic.start();
for await (const u of stt.stream(mic, { mode: "full-duplex", preset: "balanced", language: "en" })) {
  committedEl.textContent = u.committed;
  pendingEl.textContent = u.pending ? (u.committed ? ` ${u.pending}` : u.pending) : "";
}

// Half-Duplex zero-loss streaming (yields once on finalize):
for await (const u of stt.stream(audioChunks, { mode: "half-duplex", language: "en" })) {
  console.log(u.text, u.stats.finalizeMs);
}
```

### 3. Interactive Sessions (`createSession`)

Open a `RecognitionSession` when your app needs imperative `push()` calls, mid-stream option updates (`session.update()`), or multi-turn reuse (`session.reset()`). Always call `session.dispose()` when finished so `WorkerTranscriber` releases its worker-side PCM buffer.

| Preset                   | Acoustic Lag | Stability Span | Tail Guard | Profile                                                             |
| :----------------------- | :----------: | :------------: | :--------: | :------------------------------------------------------------------ |
| `'speed'`                |   `480 ms`   |    `250 ms`    | `0` words  | Lowest emission latency (`~590 ms` average word lag)                |
| `'balanced'` _(default)_ |   `640 ms`   |    `750 ms`    |  `1` word  | Default balance (`~948 ms` average lag, `0.80%` WER on 95 s stream) |
| `'quality'`              |   `960 ms`   |   `1,000 ms`   | `2` words  | Maximum stability and accuracy (`~1,214 ms` average lag)            |

```ts
const session = stt.createSession({
  mode: "full-duplex", // or 'half-duplex'
  preset: "balanced", // 'speed' | 'balanced' | 'quality'
  language: "en",
  onUpdate: (u) => render(u.committed, u.pending),
});

for (const chunk16k of liveMicChunks) {
  await session.push(chunk16k);
}

// Adjust preset or language without resetting the active stream:
await session.update({ preset: "quality" });

const final = await session.finalize();
await session.dispose();
```

## Off-Main-Thread Worker (`warp-stt/worker`)

`WorkerTranscriber` runs WebAssembly in a dedicated Web Worker so UI rendering and audio capture stay responsive. It implements the exact `SpeechTranscriber` contract and serializes per-session RPCs (`push`, `update`, `finalize`, `reset`, `dispose`) in FIFO order automatically:

```ts
import { WorkerTranscriber } from "warp-stt/worker";
import SttWorker from "warp-stt/worker-host?worker";

const stt = await WorkerTranscriber.create({
  worker: () => new SttWorker(),
  onProgress: ({ phase, loaded, total }) => console.log(phase, loaded, total),
});

const res = await stt.transcribe(pcm16k, { language: "en", timestamps: true });
for await (const u of stt.stream(mic, { mode: "full-duplex" })) render(u);
await stt.dispose();
```

Serving your site with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` unlocks the four-thread `SharedArrayBuffer` pool (`~180× RT`). Without those headers, Warp STT loads single-threaded WASM (`~86× RT`) with bit-exact accuracy.

## Engine Reference (`warp-stt/engine`)

### `Transcriber.create(options?: TranscriberOptions): Promise<Transcriber>`

| Option        | Type                          | Default                                   | Description                                                                   |
| :------------ | :---------------------------- | :---------------------------------------- | :---------------------------------------------------------------------------- |
| `threads`     | `number`                      | `auto` (`min(4, cores)` if COI, else `1`) | WASM thread count (`1` single-threaded, `2..8` shared-memory pool).           |
| `model`       | `string \| URL \| Uint8Array` | bundled `models/whistle.cact`             | Override `.cact` model URL or pass pre-loaded bytes (e.g. from `modelCache`). |
| `wasmBaseUrl` | `string \| URL`               | bundled `dist-wasm/`                      | Override base directory URL for `warp_stt_{mt,st}{,_simd}.wasm`.              |
| `wasmBytes`   | `Uint8Array`                  | -                                         | Pre-loaded `.wasm` bytes.                                                     |
| `loadWasm`    | `WasmLoader`                  | -                                         | Custom `(filename: string) => Promise<ArrayBuffer \| Uint8Array>` loader.     |
| `onProgress`  | `(ev: ProgressEvent) => void` | -                                         | Progress callback across `'wasm'`, `'model'`, and `'init'` phases.            |

### Properties, Probes, and Core Types

- **Instance properties:** `threads: number`, `sharedMemory: boolean`, `wasmByteLength: number`, `initMs: number`, `sampleRate: 16000` (`STT_SAMPLE_RATE`), `modelInfo: ModelInfo`.
- **`getSttCapabilities(): SttCapabilities`**: Cached runtime probe returning `{ simd, relaxedSimd, sharedArrayBuffer, crossOriginIsolated, workers, audioWorklet, hardwareConcurrency, recommendedThreads }`.
- **`TranscribeResult`**: `{ text, tokenIds, tokenFrames?, words?, ttftMs, decodeMs, totalMs, audioSec, xRealtime, tokensPerSec, encode, beamSize }`.
- **`TranscriptWord`**: `{ text, startSec, endSec, startTokenIndex, endTokenIndex }`.
- **`TranscriptUpdate`**: `{ mode, committed, committedDelta, pending, text, words, isFinal, stats }`.
- **`SessionOptions`**: `{ mode?, preset?, language?, beamSize?, endpointSilenceMs?, onUpdate?, tuning?: SessionTuning }`. Low-level `SimulAlign` and `StreamAtt` parameters (`hopMs`, `commitLagMs`, `stabilitySpanMs`, `tailGuardWords`, `tailPadFrames`, `minStartMs`, `maxWindowMs`, `keepContextMs`, `silenceRmsThreshold`) live under `tuning` to keep everyday configuration concise.

## Audio Input and Utilities (`warp-stt/audio`)

`warp-stt/audio` carries zero WASM or engine imports and pairs cleanly with `warp-tts/audio` (`Speaker`) or third-party Web Audio graphs:

- **`Microphone`**: Captures live audio through an inline `AudioWorklet` (with `data:` URI fallback for WebKit and iOS Safari), downsampling to 16 kHz mono `Float32Array` chunks (~80 ms). Supports both `onChunk` callbacks and `AsyncIterable<Float32Array>` (`for await (const pcm of mic)` or `stt.stream(mic)`).
- **`Recorder`**: Records complete utterances for Batch mode (accepts `MicrophoneOptions`) and resolves `{ pcm, durationSec, sampleRate, toWavBlob }` on `stop()`.
- **`decodeAudio(input: File | Blob | ArrayBuffer)`**: Decodes WAV, MP3, OGG, M4A, or WebM files to 16 kHz mono PCM, using a zero-DOM parser for WAV.
- **PCM and WAV helpers (Browser and Node):** `resamplePcm`, `downmixToMono`, `computeRms`, `encodeWav`, `decodeWav`, and `STT_SAMPLE_RATE` (`16000`).

### `Microphone`

```ts
import { Microphone } from "warp-stt/audio";

const mic = new Microphone({
  audioContext: myCtx, // optional shared AudioContext (never closed on stop())
  stream: existingStream, // optional caller-owned MediaStream (tracks never stopped on stop())
  source: existingNode, // optional caller-owned AudioNode (only disconnected from capture worklet)
});
```

- `active: boolean`: `true` while audio capture is active.
- `context: AudioContext | null`: Active `AudioContext` while running, or `null` when stopped.
- `muted: boolean` / `setMuted(muted: boolean)`: Soft mute gate. When `true`, incoming chunks are dropped while keeping `MediaStream`, `AudioContext`, and iOS audio routing warm with zero stop/restart glitches. Resets to `false` on `stop()`.
- `start(options?: CaptureOptions): Promise<{ nativeSampleRate: number }>`: Starts capture (`{ onChunk?, onLevel?, constraints?, audioContext?, stream?, source? }`). Worklet registration is cached per `AudioContext` (`WeakSet`), and `statechange` and `visibilitychange` listeners auto-resume suspended contexts after iOS interruptions.
- `resume(): Promise<void>`: Explicitly resumes a suspended or interrupted `AudioContext`.
- `stop(): Promise<void>` / `dispose(): Promise<void>`: Stops capture, ends active async iterators, disconnects internal nodes, stops owned `MediaStream` tracks, and closes owned `AudioContext` instances while preserving caller-owned resources.

## Full-Duplex Composition and iOS `navigator.audioSession`

On iOS 17+ Safari, `navigator.audioSession` is a page-global singleton mapped to `AVAudioSession`. WebKit rejects `getUserMedia()` with `InvalidStateError` whenever `navigator.audioSession.type` is an output-only category (`"playback"`, `"ambient"`, `"transient"`, or `"transient-solo"`).

Both `warp-stt` and `warp-tts` follow symmetric non-ownership rules so they compose cleanly with each other and with third-party audio or WebRTC libraries:

| App Architecture                                                                                  | App-level `navigator.audioSession.type`   | Behavior                                                                                                   |
| :------------------------------------------------------------------------------------------------ | :---------------------------------------- | :--------------------------------------------------------------------------------------------------------- |
| **Playback-only** (`warp-tts` without mic)                                                        | Set `"playback"` once at app level        | Bypasses iPhone silent switch over speaker and A2DP Bluetooth.                                             |
| **Capture-only or zero-config full-duplex** (`warp-stt` alone, or `warp-stt` + `warp-tts`)        | Leave `"auto"` untouched                  | Neither library mutates `"auto"`; WebKit uses `PlayAndRecord` while mic is live and restores A2DP on stop. |
| **Long-running full-duplex** (`warp-stt` + `warp-tts` with silent-switch bypass before/after mic) | Set `"play-and-record"` once on Start tap | Neither library mutates `"play-and-record"`; zero category flapping; silent switch bypassed throughout.    |

When a hybrid app or third-party playback library has set an output-only category, `Microphone.start()` protects `getUserMedia()` automatically. It promotes `navigator.audioSession.type` to `"play-and-record"` before opening the mic (refcounted across overlapping instances) and restores the previous category after stopping owned tracks and closing owned contexts, unless the app changed it in the meantime.

### Full-Duplex Voice Agent (`warp-stt` + `warp-tts`)

```ts
import { Transcriber, Microphone } from "warp-stt";
import { Synthesizer, Speaker } from "warp-tts";

const stt = await Transcriber.create();
const tts = await Synthesizer.create();

const audioContext = new AudioContext();
const mic = new Microphone({ audioContext });
const speaker = new Speaker({ audioContext });

startBtn.onclick = async () => {
  // Optional one-liner: bypasses the iPhone silent switch even before mic opens and after stop
  if ("audioSession" in navigator) navigator.audioSession.type = "play-and-record";

  await speaker.unlock();
  await mic.start();

  for await (const u of stt.stream(mic, { mode: "full-duplex" })) {
    renderTranscript(u.committed, u.pending);
  }
};

// Mute or unmute either direction mid-call without tearing down getUserMedia or iOS routing:
muteMicBtn.onclick = () => mic.setMuted(!mic.muted);
muteSpeakerBtn.onclick = () => speaker.setMuted(!speaker.muted);
```

### Tapping an Existing WebRTC `MediaStream` or Web Audio `AudioNode`

```ts
// Never calls getUserMedia(), never touches navigator.audioSession, and preserves caller resources:
const mic = new Microphone({ audioContext: appCtx, stream: webrtcStream });
await mic.start();
for await (const u of stt.stream(mic)) console.log(u.committed);
```

## Zero-Build Single-HTML (`esm.sh`)

See [`demo/public/minimal.html`](../demo/public/minimal.html) for a runnable three-mode page:

```html
<script type="module">
  import { Transcriber, Microphone } from "https://esm.sh/warp-stt";

  const stt = await Transcriber.create();
  const mic = new Microphone();

  await mic.start();
  for await (const u of stt.stream(mic, { mode: "full-duplex" })) {
    console.log(u.committed, "|", u.pending);
  }
</script>
```
