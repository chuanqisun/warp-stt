<p align="center">
  <img src="assets/hero-pipeline.jpg" alt="warp-stt: Faster-than-light speech recognition for the web" width="100%" />
</p>

Warp STT is a local pure handwritten WebAssembly (**WAT via WABT**, zero C/Rust) Relaxed-SIMD neural speech recognition engine built for modern web browsers. It runs Cactus Compute's **16.92 MB** multilingual **Whistle** model (**7 languages**: `en, de, fr, es, it, nl, pl`) with batched 5-beam search at **180× real time** (4T) / **86× real time** (1T) in a **32 KB** (**8.7 KB brotli-11**) WASM binary — supporting **Batch**, zero-loss **Half-Duplex**, and real-time **Full-Duplex** streaming with zero server round trips.

**[Live demo](https://chuanqisun.github.io/warp-stt/)**

## Getting Started

See **[API Reference](docs/API.md)**

### Minimal Browser Page (`esm.sh`)

You can run Warp STT directly in a plain HTML page with no bundler or build step. See [`minimal.html`](https://github.com/chuanqisun/warp-stt/blob/master/demo/public/minimal.html), or [try it live](https://chuanqisun.github.io/warp-stt/minimal.html).

```html
<!doctype html>
<html>
  <body>
    <button id="toggle">Start Mic</button>
    <p><span id="committed"></span><span id="pending" style="color: gray"></span></p>

    <script type="module">
      import { SpeechEngine, MicrophoneCapture } from "https://esm.sh/warp-stt";

      const engine = await SpeechEngine.create(); // auto-loads bundled model + WASM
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

### Install & Zero-Config Bundling

```bash
npm install warp-stt
```

You never have to download weights manually or configure model/WASM paths. `warp-stt` ships with the single canonical multilingual Whistle model (`models/whistle.cact`) and both pure-WABT WASM binaries (`warp_stt_mt.wasm` and `warp_stt_st.wasm`) referenced via standard `new URL(..., import.meta.url)` — Vite automatically bundles only that single model with full `base` path support, Node reads directly from disk, and `esm.sh` loads directly from the published package.

### Three Modes & Decoupled Audio

Warp STT separates recognition from audio capture into focused subpaths (`warp-stt/engine`, `warp-stt/audio`, `warp-stt/worker`). Import `warp-stt/engine` alone to bring your own 16 kHz PCM pipeline (Web Audio, WebRTC, LiveKit, or Node.js) with zero browser audio code:

| Mode | Input → Output | Behavior |
| :--- | :--- | :--- |
| **Batch** (`transcribe`) | Full audio → full text | Direct batched 5-beam pass (`<= 30 s`) or automatic `StreamAtt` windowing (`> 30 s`), with optional `L4H4` word timestamps. |
| **Half-Duplex** (`mode: 'half-duplex'`) | Stream audio in → hold text → `finalize()` | Silently front-loads `StreamAtt` window passes as audio arrives with **0.00% quality loss** (`100%` bit-exact Batch parity `<= 24 s`, **`10×` faster `finalize()`** on 95 s dictation). |
| **Full-Duplex** (`mode: 'full-duplex'`) | Stream audio in → stream text out live | `SimulAlign` (`AlignAtt` + `StabilitySpan` + `TailGuard`) + `StreamAtt` bounded windowing with a 3-stop latency/accuracy preset (`'speed'`, `'balanced'`, `'quality'`). |

```ts
import { SpeechEngine } from "warp-stt/engine";

const engine = await SpeechEngine.create();

// 1. Batch: complete audio in -> complete transcript out
const batch = engine.transcribe(pcm16k, { language: "en", timestamps: true });

// 2. Half-Duplex: stream chunks in, front-load work silently, hold text until finalize
const half = engine.createSession({ mode: "half-duplex", language: "en" });
for (const chunk of chunks16k) half.push(chunk);
const halfResult = half.finalize();

// 3. Full-Duplex: stream chunks in, stream finalized + tentative text out live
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

In browser apps, swap `SpeechEngine.create()` for `WorkerClient.create()` from `warp-stt/worker` to keep all WebAssembly work off the main thread:

```ts
import { WorkerClient } from "warp-stt/worker";
import SttWorker from "warp-stt/worker-host?worker";

const stt = await WorkerClient.create({ createWorker: () => new SttWorker() });
```

---

## Nuance

### Pure Hand-Written WebAssembly Text Format (Zero C / Zero Rust)

Every DSP, Conformer encoder, cross-attention, batched 5-beam decoder, and `SharedArrayBuffer` thread-pool kernel lives in modular `.wat` sources under [`native/wat-engine/`](native/wat-engine/), assembled directly with WABT (`wat2wasm`) into two ~32 KB binaries (`8.7 KB` brotli-11):

- **4-thread Relaxed SIMD + `SharedArrayBuffer` (`warp_stt_mt.wasm`):** Automatically selected when `crossOriginIsolated` (`COOP: same-origin` + `COEP: require-corp`) is enabled, delivering **180.2× RT** and **13.3 ms TTFT**.
- **1-thread Relaxed SIMD fallback (`warp_stt_st.wasm`):** Automatically selected on standard non-isolated pages (zero headers required), delivering **86.3× RT** and **36.3 ms TTFT** with bit-exact accuracy.

Key micro-architectural wins — fused Hadamard-U7 3-bit INT8 dot-product GEMM panels (`i32x4.relaxed_dot_i8x16_i7x16_add_s`), batched 5-beam KV-cache stepping (amortizing weight reads across all 5 beams), and zero-copy WASM linear memory layout — are documented in [docs/ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md).

### Streaming Architecture: `SimulAlign` + `StreamAtt`

Rather than dropping beam search or bolting on brittle silence-only chunkers, Warp STT uses Whistle's calibrated **Layer-4 Head-4 (`L4H4`)** encoder–decoder cross-attention directly inside WASM:

- **Full-Duplex (`SimulAlign`):** Combines `AlignAtt` acoustic right-context lag, `StabilitySpan` multi-hop hypothesis agreement, and `TailGuard` trailing-word padding so `committed` text is strictly append-only while `pending` shows low-latency tentative words.
- **Half-Duplex & Unbounded Streams (`StreamAtt`):** Attention-guided window eviction trims old acoustic frames while preserving prefix tokens, delivering **0.00% WER loss** on Half-Duplex and **0.80% WER** (`2/251` words, `0` real-time misses) on continuous 95-second speech.

---

## Benchmarks

Every engine below was measured in WebAssembly on **Node v26.7.0 (V8 TurboFan)** and an **AMD Ryzen AI 9 HX PRO 370 (Zen 5)** using the identical `16.92 MB` multilingual `whistle.cact` model (`5-beam` search) across **280 blind English clips across 7 domains** (`1,984.7 s`, `5,370` words), **LibriSpeech-24** (`475` words), and a **95-second continuous dictation stream** (`251` words).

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

| Engine | WASM Raw / Brotli-11 | 7-Domain Speed | Median TTFT | 7-Domain WER (`5,370` w) | LS-24 WER (`475` w) | 95s Half-Duplex Finalize | 95s Full-Duplex (`251` w) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`warp-stt` 4T MT** _(5-Beam)_ | **32.3 KB / 8.7 KB** | **180.2× RT** (`15.7×`) | **13.3 ms** | **18.96%** (`1,018`) | **3.58%** (`17`) | **86.6 ms** (`10.0×` vs Batch) | **0.80%**, `30.5 ms` mean, `0` misses |
| **`warp-stt` 1T ST** _(5-Beam)_ | **32.2 KB / 8.6 KB** | **86.3× RT** (`7.5×`) | **36.3 ms** | **18.96%** (`1,018`) | **3.58%** (`17`) | **270.1 ms** (`7.1×` vs Batch) | **0.80%**, `75.3 ms` mean, `0` misses |
| `cactus.wasm` 1T _(upstream 5-Beam)_ | 1,376.4 KB / 368.7 KB | 11.5× RT (`1.0×`) | 216.0 ms | 18.83% (`1,011`) | 4.21% (`20`) | — | — (`526 ms` mean, `21` misses) |

Both `warp-stt` builds share the identical `16.92 MB` (`15.86 MB` brotli-6) multilingual Whistle weights and achieve bit-exact parity between 1T and 4T across every benchmark corpus. Half-Duplex achieves **0.00% WER loss** vs. Batch (`100%` bit-exact `<= 24 s`, identical `1.99%` WER on the 95 s stream while slashing finalize time from `865.2 ms` to `86.6 ms`).

---

## Development

```bash
npm install                              # Install dev dependencies
npm run fetch:data                       # Download 24 LibriSpeech WAVs for tests & benchmarks
npm run build                            # Assemble WAT -> dist-wasm/*.wasm + TypeScript dist/
npm test                                 # Run Vitest suite (Batch, Half-Duplex, Full-Duplex)
npm run bench                            # Run reproducible benchmarks (LS-24, 95s, 7-domain)
npm run dev:demo                         # Launch minimalist 3-mode Vite demo
npm run build:demo                       # Build GitHub-Pages-ready demo/dist/
VITE_BASE=/warp-stt/ npm run build:demo  # Build demo/dist/ for a custom subpath
```

---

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

---

## License and Attribution

Warp STT is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

Warp STT reuses the Apache-2.0 multilingual Whistle model weights (`models/whistle.cact`) from **Cactus Compute** ([https://huggingface.co/Cactus-Compute/whistle](https://huggingface.co/Cactus-Compute/whistle)) without using the Cactus Compute name or logo. Full redistribution notices appear in [`NOTICE`](NOTICE).

<p align="center">
  <img src="assets/footer-vfx.gif" alt="warp-stt: Relativistic Doppler lensing ripple animation" width="100%" />
</p>
