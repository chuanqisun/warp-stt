# Warp STT API Reference

`warp-stt` is organized into focused, tree-shakeable ESM subpaths with **zero coupling between speech recognition and browser audio capture**:

| Import Subpath | Contents | Environment |
|---|---|---|
| `warp-stt` | Root barrel re-exporting `engine`, `audio`, and `worker` | Browser & Node.js |
| `warp-stt/engine` | `SpeechEngine`, `TranscriptionSession`, `Tokenizer`, `detectCapabilities` (**zero DOM / Web Audio**) | Browser, Worker, Node.js |
| `warp-stt/audio` | `MicrophoneCapture`, `AudioRecorder`, `decodeAudioFile`, `resampleTo16k`, `encodeWav`, `decodeWav`, `downmixToMono`, `computeRms` | Browser (PCM/WAV helpers work in Node too) |
| `warp-stt/worker` | `WorkerClient` (symmetric `SpeechRecognizer` off the main thread; supports `esm.sh` Blob shim) | Browser |
| `warp-stt/worker-host` | Dedicated worker entrypoint for Vite `import SttWorker from 'warp-stt/worker-host?worker'` | Web Worker |
| `warp-stt/wasm/warp_stt_{mt,st}.wasm` | Compiled pure-WABT Relaxed-SIMD WASM binaries (`33 KB` each) | Static asset / Vite `?url` |

---

## Common Interface: `SpeechRecognizer`

Both `SpeechEngine` (in-process) and `WorkerClient` (dedicated Web Worker) implement the same `SpeechRecognizer` contract:

```ts
interface SpeechRecognizer {
  readonly threads: number;
  readonly sharedMemory: boolean;
  readonly wasmByteLength: number;
  readonly initMs: number;
  readonly sampleRate: 16000;
  readonly modelInfo: ModelInfo;

  transcribe(pcm: Float32Array, options?: TranscribeOptions): TranscribeResult | Promise<TranscribeResult>;
  createSession(options?: SessionOptions): RecognitionSession;
  dispose(): Promise<void>;
}
```

---

## Three First-Class Modes

### 1. Batch Mode (`transcribe`)
Pass complete 16 kHz mono Float32 PCM (any duration) and receive the full transcript, optional `L4H4` word timestamps, and timing metrics. Clips `<= 30 s` run in a single 5-beam pass; clips `> 30 s` automatically segment via `StreamAtt` without silent truncation.

```ts
import { SpeechEngine } from 'warp-stt/engine';

const stt = await SpeechEngine.create({ modelUrl: '/models/whistle.cact' });
const res = stt.transcribe(pcm16k, { language: 'en', timestamps: true });
console.log(res.text, res.words, `${res.xRealtime.toFixed(1)}x RT`);
```

### 2. Half-Duplex Mode (`createSession({ mode: 'half-duplex' })`)
Stream audio chunks as they arrive (e.g., push-to-talk or chunked upload), silently front-loading attention-guided `StreamAtt` window passes while holding all text until `finalize()`. Zero quality impact vs. Batch (`100%` bit-exact for clips `<= 24 s`, and `6–15×` faster `finalize()` on long streams `> 24 s`).

```ts
const session = stt.createSession({ mode: 'half-duplex', language: 'en' });
for (const chunk of incomingChunks16k) {
  await session.push(chunk); // returns null (no partial text emitted)
}
const final = await session.finalize();
console.log(final.text, final.stats.frontloadedPasses, `${final.stats.finalizeMs}ms`);
```

### 3. Full-Duplex Mode (`createSession({ mode: 'full-duplex' })`)
Stream audio chunks in and receive live strictly-immutable `committed` + tentative `pending` transcript updates in real time (`SimulAlign` + `StreamAtt`).

```ts
const session = stt.createSession({
  mode: 'full-duplex',
  preset: 'balanced', // 'fast' | 'balanced' | 'accurate' | 'ultra'
  language: 'en',
  onUpdate: (u) => {
    console.log('COMMITTED:', u.committed, '| PENDING:', u.pending);
  },
});
// Bring your own audio source (MicrophoneCapture, WebRTC, LiveKit, Node stream, etc.)
```

---

## Bring Your Own Audio System

`warp-stt/engine` has **zero** dependency on `AudioContext`, `MediaDevices`, or `window`. Any audio pipeline that supplies 16 kHz mono `Float32Array` samples (`[-1, 1]`) plugs straight into `transcribe()` or `session.push(pcm16k)`. When you do want turnkey browser capture, import `MicrophoneCapture`, `AudioRecorder`, or `decodeAudioFile` from `warp-stt/audio`.

---

## Zero-Build Single-HTML (`esm.sh`)

```html
<script type="module">
  import { SpeechEngine, MicrophoneCapture } from 'https://esm.sh/warp-stt';

  const stt = await SpeechEngine.create(); // auto-loads WASM from package + HF whistle.cact
  const session = stt.createSession({ mode: 'full-duplex', onUpdate: (u) => console.log(u.text) });
  const mic = new MicrophoneCapture();
  await mic.start({ onChunk: (pcm16k) => session.push(pcm16k) });
</script>
```
