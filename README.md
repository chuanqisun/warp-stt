# warp-stt

Faster-than-light speech recognition for the web — pure handwritten WebAssembly (**WAT via WABT**, zero C/Rust) Relaxed-SIMD engine for Cactus Compute's multilingual **Whistle** ASR (`16.92 MB`, **7 languages**: `en, de, fr, es, it, nl, pl`), supporting **Batch**, **Half-Duplex**, and **Full-Duplex** modes with decoupled audio capture and zero-config `esm.sh` browser support.

## Three Modes, One Tiny Engine

| Mode | Input → Output | Behavior |
|---|---|---|
| **Batch** (`transcribe`) | Full audio → full text | Direct 5-beam pass (`<= 30 s`) or automatic `StreamAtt` windowing (`> 30 s`, zero truncation). |
| **Half-Duplex** (`mode: 'half-duplex'`) | Stream audio in → hold text → finalize | Front-loads `StreamAtt` window passes silently while audio arrives with **0.00% quality loss** (`100%` bit-exact Batch parity `<= 24 s`, `6.5×` faster `finalize()` on 95s dictation). |
| **Full-Duplex** (`mode: 'full-duplex'`) | Stream audio in → stream text out live | `SimulAlign` (`AlignAtt` + `StabilitySpan` + `TailGuard`) + `StreamAtt` bounded-window streaming via Whistle's calibrated `L4H4` alignment head. |

## Benchmark Summary

Reference machine: AMD Ryzen AI 9 HX PRO 370 (Linux, Node.js v26.7.0, WABT 1.0.42). See [docs/ARCHITECTURE_DECISIONS.md](./docs/ARCHITECTURE_DECISIONS.md) for the complete architecture decision record and [docs/API.md](./docs/API.md) for the full API reference.

| Metric | Official `cactus.wasm` (`1T`, 5-Beam) | **`warp-stt` 1T ST (5-Beam)** | **`warp-stt` 4T MT (5-Beam)** |
|---|---:|---:|---:|
| **WASM Runtime (raw / brotli-11)** | `1,376.4 KB` / `368.7 KB` | **`32.2 KB` / `8.6 KB`** (`42.7×` smaller) | **`32.3 KB` / `8.7 KB`** (`42.6×` smaller) |
| **Model Weights (raw / brotli-6)** | `16.92 MB` / `15.86 MB` | `16.92 MB` / `15.86 MB` | `16.92 MB` / `15.86 MB` |
| **7-Domain Blind TEST (`5,370` w)** | `18.83%` (`1,011`) @ `11.5× RT` | **`18.96%` (`1,018`)** @ **`86× RT`** | **`18.96%` (`1,018`)** @ **`180× RT`** |
| **LibriSpeech-24 (`475` w)** | `4.21%` (`20/475`) @ `11.5× RT` | **`3.58%` (`17/475`)** @ **`77× RT`** | **`3.58%` (`17/475`)** @ **`162× RT`** |
| **95s Full-Duplex (`251` w)** | — (`526 / 1,580 ms`, `21` misses) | **`0.80%` (`2/251`)**, `74 / 124 ms` (`0` misses) | **`0.80%` (`2/251`)**, **`29 / 46 ms`** (`11.7%` CPU, `0` misses) |

## Quick Start

### Single-HTML Zero-Build (`esm.sh`)

See [demo/public/minimal.html](./demo/public/minimal.html) for a complete runnable single-file example:

```html
<script type="module">
  import { SpeechEngine, MicrophoneCapture } from 'https://esm.sh/warp-stt';

  const stt = await SpeechEngine.create(); // auto-loads WASM + HuggingFace whistle.cact
  const session = stt.createSession({
    mode: 'full-duplex', // or 'half-duplex'
    onUpdate: (u) => console.log(u.committed, '|', u.pending),
  });
  const mic = new MicrophoneCapture();
  await mic.start({ onChunk: (pcm16k) => session.push(pcm16k) });
</script>
```

### Decoupled Engine (`warp-stt/engine` — Bring Your Own Audio)

```ts
import { SpeechEngine } from 'warp-stt/engine';

const stt = await SpeechEngine.create({ modelUrl: '/models/whistle.cact' });

// 1. Batch
const batch = stt.transcribe(pcm16k, { language: 'en', timestamps: true });

// 2. Half-Duplex (stream in, front-load work silently, hold text until finalize)
const half = stt.createSession({ mode: 'half-duplex', language: 'en' });
for (const chunk of chunks16k) half.push(chunk);
const halfResult = half.finalize();

// 3. Full-Duplex (stream in, stream immutable + tentative text out live)
const full = stt.createSession({
  mode: 'full-duplex',
  preset: 'balanced',
  onUpdate: (u) => console.log(u.committed, u.pending),
});
for (const chunk of chunks16k) full.push(chunk);
const fullResult = full.finalize();

await stt.dispose();
```

### Off-Main-Thread Worker with Vite (`warp-stt/worker`)

```ts
import { WorkerClient } from 'warp-stt/worker';
import { MicrophoneCapture } from 'warp-stt/audio';
import SttWorker from 'warp-stt/worker-host?worker';
import wasmMtUrl from 'warp-stt/wasm/warp_stt_mt.wasm?url';
import wasmStUrl from 'warp-stt/wasm/warp_stt_st.wasm?url';

const stt = await WorkerClient.create({
  createWorker: () => new SttWorker(),
  modelUrl: './whistle.cact',
  wasmMtUrl,
  wasmStUrl,
});
// Same `stt.transcribe()` and `stt.createSession({ mode })` API as `SpeechEngine`!
```

> Enable `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` headers (or include `coi-serviceworker` on static hosts like GitHub Pages) to unlock 4-thread `SharedArrayBuffer` acceleration (`~180×` RT). Without those headers, `warp-stt` automatically falls back to `warp_stt_st.wasm` (`~86×` RT).

## Project Layout

```text
warp-stt/
├── native/wat-engine/   # Pure-WABT Relaxed-SIMD WAT sources (zero C/Rust)
├── dist-wasm/           # Compiled warp_stt_mt.wasm & warp_stt_st.wasm (~32 KB each)
├── src/                 # Modular TS library (`engine`, `audio`, `worker`, `session`, `cact`)
├── demo/                # Unstyled 3-mode Vite demo + demo/public/minimal.html (esm.sh)
├── benchmarks/          # Reproducible benchmark suite (`npm run bench`)
├── docs/                # API reference & architecture decision record
├── scripts/             # WABT assembler, WASM build, and dataset fetchers
└── tests/               # Vitest unit + end-to-end accuracy & streaming suite
```

## Development

```bash
npm install
npm run fetch:data                       # Downloads 24 LibriSpeech WAVs (needed for tests & demo)
npm run build                            # Assembles WAT -> dist-wasm/*.wasm + Vite lib + .d.ts
npm test                                 # Runs Vitest suite (Batch, Half-Duplex, Full-Duplex)
npm run bench                            # Runs reproducible benchmarks (LS-24, 95s, 7-domain)
npm run dev:demo                         # Launches unstyled 3-mode Vite demo (zero custom plugins)
npm run build:demo                       # Builds GitHub-Pages-ready demo/dist/ (default base='./')
VITE_BASE=/warp-stt/ npm run build:demo  # Builds demo/dist/ for a custom subpath
```
