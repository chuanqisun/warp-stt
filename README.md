<p align="center">
  <img src="assets/hero-pipeline.jpg" alt="warp-stt: Faster-than-light speech recognition for the web" width="100%" />
</p>

Warp STT runs local neural speech recognition directly in your browser using raw WebAssembly. Built from modular WAT sources with Relaxed SIMD, the runtime compiles to **32 KB** (**8.7 KB brotli-11**) with zero C or Rust toolchains. On top of that kernel, Warp STT executes Cactus Compute's **16.92 MB** multilingual **Whistle** model (**7 languages**: `en, de, fr, es, it, nl, pl`) with batched 5-beam search at **180× real time** on four threads and **86× real time** on one thread. Applications can consume that throughput across **Batch**, zero-loss **Half-Duplex**, and live **Full-Duplex** streaming without a single server round trip.

**[Live demo](https://chuanqisun.github.io/warp-stt/)**

## Getting Started

Read the full **[API Reference](docs/API.md)** for all options, types, and entry points.

### Minimal Browser Page (`esm.sh`)

To test Warp STT without a bundler or build step, load it directly in plain HTML from `esm.sh`. Inspect [`minimal.html`](https://github.com/chuanqisun/warp-stt/blob/master/demo/public/minimal.html) for a full 3-mode example, or [try it live](https://chuanqisun.github.io/warp-stt/minimal.html).

```html
<!doctype html>
<html>
  <body>
    <button id="toggle">Start Mic</button>
    <p><span id="committed"></span><span id="pending" style="color: gray"></span></p>

    <script type="module">
      import { SpeechEngine, MicrophoneCapture } from "https://esm.sh/warp-stt";

      const engine = await SpeechEngine.create(); // loads bundled model and WASM automatically
      const mic = new MicrophoneCapture();
      let session = null;

      document.getElementById("toggle").onclick = async () => {
        if (session) {
          await mic.stop();
          committed.textContent = session.finalize().committed;
          pending.textContent = "";
          session = null;
          return;
        }
        session = engine.createSession({
          mode: "full-duplex", // or "half-duplex"
          onUpdate: (u) => {
            committed.textContent = u.committed;
            pending.textContent = u.pending ? ` ${u.pending}` : "";
          },
        });
        await mic.start({ onChunk: (pcm16k) => session?.push(pcm16k) });
      };
    </script>
  </body>
</html>
```

### Install and Zero-Config Bundling

When building an application with Vite, esbuild, or Node.js, install the package from npm:

```bash
npm install warp-stt
```

Once installed, Warp STT requires no manual weight downloads and no path configuration. The package ships with one canonical multilingual Whistle model (`models/whistle.cact`) alongside both raw WebAssembly binaries (`warp_stt_mt.wasm` and `warp_stt_st.wasm`), referenced through standard `new URL(..., import.meta.url)` expressions. Because bundlers resolve those URLs statically, Vite emits only that single model with full `base` path support, Node reads the assets straight from disk, and `esm.sh` serves them directly from the package.

### Three Modes and Decoupled Audio

Speech recognition and audio capture stay cleanly separated across focused entry points (`warp-stt/engine`, `warp-stt/audio`, and `warp-stt/worker`). Importing `warp-stt/engine` alone brings zero browser audio code, so you can feed 16 kHz mono PCM from Web Audio, WebRTC, LiveKit, or Node.js directly into any of three modes:

| Mode                                    | Input to Output                               | Behavior                                                                                                                                                                      |
| :-------------------------------------- | :-------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Batch** (`transcribe`)                | Full audio to full text                       | Runs a single batched 5-beam pass up to 30 s, then switches to `StreamAtt` windowing for longer files with optional word timestamps.                                          |
| **Half-Duplex** (`mode: 'half-duplex'`) | Stream audio in, hold text, then `finalize()` | Silently front-loads `StreamAtt` windows as audio arrives with **0.00% quality loss**, matching Batch bit-for-bit up to 24 s while cutting 95 s `finalize()` time by **10×**. |
| **Full-Duplex** (`mode: 'full-duplex'`) | Stream audio in, stream text out live         | Combines `SimulAlign` (`AlignAtt`, `StabilitySpan`, and `TailGuard`) with `StreamAtt` windowing behind a 3-stop preference (`'speed'`, `'balanced'`, `'quality'`).            |

All three modes share one compact API on `SpeechEngine`:

```ts
import { SpeechEngine } from "warp-stt/engine";

const engine = await SpeechEngine.create();

// 1. Batch: send complete audio in and receive the full transcript.
const batch = engine.transcribe(pcm16k, { language: "en", timestamps: true });

// 2. Half-Duplex: stream audio chunks in, front-load work silently, and finalize on stop.
const half = engine.createSession({ mode: "half-duplex", language: "en" });
for (const chunk of chunks16k) half.push(chunk);
const halfResult = half.finalize();

// 3. Full-Duplex: stream audio chunks in while receiving finalized and tentative text live.
const full = engine.createSession({
  mode: "full-duplex",
  preset: "balanced", // "speed" | "balanced" | "quality"
  language: "en",
  onUpdate: (u) => console.log(u.committed, "|", u.pending),
});
for (const chunk of chunks16k) full.push(chunk);
const fullResult = full.finalize();

await engine.dispose();
```

In interactive browser apps, keep WebAssembly off the main thread by swapping `SpeechEngine.create()` for `WorkerClient.create()` from `warp-stt/worker`. Both classes implement the identical `SpeechRecognizer` interface:

```ts
import { WorkerClient } from "warp-stt/worker";
import SttWorker from "warp-stt/worker-host?worker";

const stt = await WorkerClient.create({ createWorker: () => new SttWorker() });
```

## Architecture

### Raw WebAssembly Runtime (Zero C / Zero Rust)

Every DSP stage, Conformer encoder block, cross-attention head, batched 5-beam decoder step, and `SharedArrayBuffer` worker barrier is written directly in modular `.wat` files under [`native/wat-engine/`](native/wat-engine/). WABT (`wat2wasm`) assembles those sources into two 32 KB binaries (`8.7 KB` brotli-11), and `SpeechEngine.create()` selects the fastest build supported by the host page:

- **Four-thread Relaxed SIMD with `SharedArrayBuffer` (`warp_stt_mt.wasm`):** Loads automatically when the page sends `COOP: same-origin` and `COEP: require-corp`, reaching **180.2× RT** and **13.3 ms TTFT**.
- **Single-thread Relaxed SIMD fallback (`warp_stt_st.wasm`):** Loads automatically on standard pages without isolation headers, reaching **86.3× RT** and **36.3 ms TTFT** with bit-exact accuracy.

Three kernel choices drive that speed and tiny binary size: fused Hadamard-U7 INT8 dot-product GEMM panels (`i32x4.relaxed_dot_i8x16_i7x16_add_s`), batched 5-beam KV-cache stepping that amortizes weight reads across all five beams, and a flat zero-copy linear memory layout. See [docs/ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md) for the full design record and ablations.

### Attention-Guided Streaming (`SimulAlign` and `StreamAtt`)

Most browser streaming pipelines cut audio on silence thresholds or drop beam search to stay fast, which hurts accuracy on spontaneous speech. Warp STT takes a different path by reading Whistle's calibrated **Layer-4 Head-4 (`L4H4`)** encoder-decoder cross-attention directly inside WebAssembly at zero extra matmul cost. That single alignment signal powers both streaming modes:

- **Full-Duplex (`SimulAlign`):** Combines `AlignAtt` acoustic right-context lag, `StabilitySpan` multi-hop hypothesis agreement, and `TailGuard` trailing-word padding. As a result, `committed` text stays strictly append-only while `pending` displays low-latency tentative words.
- **Half-Duplex and Long Streams (`StreamAtt`):** Trims old audio frames at aligned word and sentence boundaries while retaining prefix tokens. Consequently, Half-Duplex preserves **0.00% WER loss** against Batch, and continuous 95-second Full-Duplex dictation holds **0.80% WER** (`2/251` words) with zero real-time misses.

## Benchmarks

All benchmarks below ran in WebAssembly on **Node v26.7.0 (V8 TurboFan)** and an **AMD Ryzen AI 9 HX PRO 370 (Zen 5)**. Each engine executed the identical `16.92 MB` multilingual `whistle.cact` weights with 5-beam search across three corpora: **280 blind English clips across 7 domains** (`1,984.7 s`, `5,370` words), **LibriSpeech-24** (`475` words), and a **95-second continuous dictation stream** (`251` words).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/bench-speed-light.svg" />
    <img src="assets/bench-speed.svg" alt="WebAssembly multilingual ASR throughput comparison: warp-stt 4T at 180.2x RT and 1T at 86.3x RT versus official cactus.wasm at 11.5x RT" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/bench-size-light.svg" />
    <img src="assets/bench-size.svg" alt="WebAssembly ASR runtime footprint comparison: warp-stt at 32.3 KB raw (8.7 KB brotli-11) versus cactus.wasm at 1,376.4 KB raw (368.7 KB brotli-11)" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/bench-wer-light.svg" />
    <img src="assets/bench-wer.svg" alt="Word Error Rate across 7 blind English domains and LibriSpeech-24 comparing warp-stt and official cactus.wasm" width="100%" />
  </picture>
</p>

| Engine                               |  WASM Raw / Brotli-11 |          7-Domain Speed | Median TTFT | 7-Domain WER (`5,370` w) | LS-24 WER (`475` w) |       95s Half-Duplex Finalize |             95s Full-Duplex (`251` w) |
| :----------------------------------- | --------------------: | ----------------------: | ----------: | -----------------------: | ------------------: | -----------------------------: | ------------------------------------: |
| **`warp-stt` 4T MT** _(5-Beam)_      |  **32.3 KB / 8.7 KB** | **180.2× RT** (`15.7×`) | **13.3 ms** |     **18.96%** (`1,018`) |    **3.58%** (`17`) | **86.6 ms** (`10.0×` vs Batch) | **0.80%**, `30.5 ms` mean, `0` misses |
| **`warp-stt` 1T ST** _(5-Beam)_      |  **32.2 KB / 8.6 KB** |   **86.3× RT** (`7.5×`) | **36.3 ms** |     **18.96%** (`1,018`) |    **3.58%** (`17`) | **270.1 ms** (`7.1×` vs Batch) | **0.80%**, `75.3 ms` mean, `0` misses |
| `cactus.wasm` 1T _(upstream 5-Beam)_ | 1,376.4 KB / 368.7 KB |       11.5× RT (`1.0×`) |    216.0 ms |         18.83% (`1,011`) |        4.21% (`20`) |                              - |            `526 ms` mean, `21` misses |

Across every corpus, the 1T and 4T builds produce bit-exact transcripts while cutting WASM binary size by **42.6×** relative to `cactus.wasm`. In Half-Duplex mode, clips up to 24 s match Batch bit-for-bit, and the 95-second stream preserves Batch's exact `1.99%` WER while reducing finalize wait time from `865.2 ms` to `86.6 ms`.

## Development

```bash
npm install                              # Install dev dependencies
npm run fetch:data                       # Download 24 LibriSpeech clips for tests and benchmarks
npm run build                            # Assemble WAT into dist-wasm/*.wasm and compile dist/
npm test                                 # Run Vitest suite across Batch, Half-Duplex, and Full-Duplex
npm run bench                            # Run reproducible benchmarks (LS-24, 95s, 7-domain)
npm run dev:demo                         # Launch the interactive 3-mode Vite demo
npm run build:demo                       # Build the production demo into demo/dist/
VITE_BASE=/warp-stt/ npm run build:demo  # Build demo/dist/ for a custom subpath
```

## Citation

Machine-readable citation metadata lives in [`CITATION.cff`](CITATION.cff), which powers GitHub's "Cite this repository" button. If you use Warp STT in academic work or software, cite it with the following BibTeX entry:

```bibtex
@software{sun2026warpstt,
  author  = {Sun, Chuanqi},
  title   = {{Warp STT}: Faster-than-light speech recognition for the web},
  year    = {2026},
  month   = dec,
  version = {0.1.0},
  license = {Apache-2.0},
  url     = {https://github.com/chuanqisun/warp-stt}
}
```

## License and Attribution

Warp STT is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

This repository redistributes the Apache-2.0 multilingual Whistle model weights (`models/whistle.cact`) from **Cactus Compute** ([https://huggingface.co/Cactus-Compute/whistle](https://huggingface.co/Cactus-Compute/whistle)) without using the Cactus Compute name or logo. Full redistribution notices appear in [`NOTICE`](NOTICE).

## Warp Ecosystem

- **[warp-tts](https://github.com/chuanqisun/warp-tts)**: Faster-than-light local WebAssembly neural text-to-speech for the web. Pair it with Warp STT to build complete, offline, full-duplex voice loops directly in the browser.

<p align="center">
  <img src="assets/footer-vfx.gif" alt="warp-stt: Relativistic Doppler lensing ripple animation" width="100%" />
</p>
