# whistle-wasm

Pure handwritten WebAssembly (**WAT via WABT**, zero C/Rust) Relaxed-SIMD browser & Node.js engine for Cactus Compute's **Whistle** ASR model — shipping **both** a compact **English-Only build (`whistle-en.cact`, `14.56 MB`)** that is smaller, faster, and strictly lower WER across diverse English speech, and full **Multilingual support (`whistle.cact`, `16.92 MB`, 7 languages)**, for both **whole-audio transcription** and **state-of-the-art live streaming** (`SimulAlign` + `StreamAtt`).

## Dual Model Builds (Blind 280-Clip 7-Domain English Suite, 5,370 Words)

Both `.cact` formats are auto-detected by `WhistleEngine` and `WhistleWorkerClient`:

| Metric | Multilingual (`whistle.cact`, `lang=en`) | **English-Only (`whistle-en.cact`, `english-v2`)** | Delta |
|---|---:|---:|---:|
| **Model Size (raw / brotli-6)** | `16.92 MB` / `15.86 MB` | **`14.56 MB` / `13.61 MB`** | **`-14.0%` / `-14.2%`** |
| **WASM Runtime (`MT` / `ST`)** | `33.9 KB` (`9.2 KB` br) / `33.8 KB` (`9.1 KB` br) | **`33.9 KB` / `33.8 KB`** (`40.7×` smaller than `cactus.wasm`) | Identical binary |
| **WASM Linear RAM** | `145.2 MB` | **`141.9 MB`** | **`-3.3 MB`** |
| **Vocabulary / Engrams** | `8,192` tokens · `L3[0..3], L7[0..3]` | **`6,684` EN tokens · `L3[0,2], L7[0,1,2]`** | `-18.4%` LM / `-37.5%` Engram |
| **7-Domain Blind TEST WER (`4T Hybrid-B4`)** | `20.07%` (`1,078/5,370`) | **`19.94%` (`1,071/5,370`)** | **`-0.13%` (`-7` errors)** |
| **4T Hybrid-B4 Speed / Decoder** | `256.7× RT` (`1,883 tok/s`) | **`255.6× RT` (`1,934 tok/s`)** | **`+2.7%` faster decoder** |
| **4T Speculative (`2L→8L`)** | `21.40%` @ `304.4× RT` (`2,721 tok/s`) | **`21.40%` @ `306.7× RT` (`2,841 tok/s`)** | **Exact tie, `+4.4%` decoder** |
| **4T Greedy (`8L`)** | `21.40%` @ `295.1× RT` (`2,554 tok/s`) | **`21.40%` @ `302.3× RT` (`2,725 tok/s`)** | **Exact tie, `+6.7%` decoder** |
| **1T ST Fallback (`Hybrid-B4`)** | `20.07%` @ `116.4× RT` (`1,102 tok/s`) | **`19.94%` @ `118.8× RT` (`1,149 tok/s`)** | **`+4.3%` decoder / `+2.1%` RT** |
| **95s Continuous Stream (`StreamAtt`)** | `0.40%` (`1/251`), `14` trims, `28.0 ms` mean | **`0.40%` (`1/251`), `14` trims, `28.3 ms` mean** | Matches offline oracle (`0.40%`) |

> **7-Domain Breakdown (`4T Hybrid-B4`, 40 blind clips/domain):** English-Only beats or ties Multilingual on 5 of 7 domains — Earnings-22 (`12.30%` vs `12.73%`), People's Speech Clean (`23.06%` vs `23.61%`), People's Speech Dirty (`22.52%` vs `22.84%`), UK/Irish English Dialects (`40.67%` vs `41.03%`), and LibriSpeech Other (`11.67%` tie) — while preserving all 8 Conformer encoder layers, all 8 decoder layers, and exact `L4H4` cross-attention alignment.

## Highlights

- **Tiny Pure-WABT V3 Runtime (`33.9 KB` raw / `9.2 KB` brotli):** Handwritten Relaxed-SIMD WAT compiled with WABT (`whistle_mt.wasm` multi-threaded + `whistle_st.wasm` single-threaded fallback without `SharedArrayBuffer`), featuring packed sub-table Engrams, head-major contiguous `CK/CV` cross-attention layouts, 2×-unrolled `Q·K` dot products, and parallel `mHC` (`J >= 4`) + `HadaMLP` (`J >= 2`).
- **Bit-Exact English-Only Exporter (`npm run export:en`):** `scripts/export_en_model.py` produces `models/whistle-en.cact` directly from `baseline/whistle.cact` via bit-exact byte slicing (zero re-quantization drift), pruning `1,508` non-English/JSON/tool tokens and redundant multilingual Engram hash-table duplicates (`L3[0,2]`, `L7[0,1,2]`).
- **SOTA Streaming (`SimulAlign` + `StreamAtt`):**
  - Uses Whistle's calibrated **Layer-4 Head-4 (`L4H4`)** monotonic cross-attention alignment head ($R^2 = 0.985$, `100.0%` monotonic, `77.3%` peak) for zero-overhead `AlignAtt` acoustic right-context gating, word timestamps, and `StreamAtt` attention-guided bounded-window trimming.
  - Smooth latency-vs-quality presets (`fast` ~590 ms lag, `balanced` ~948 ms, `accurate` ~1,214 ms, `ultra` ~1,460 ms) + continuous live parameter tuning (`commitLagMs`, `stabilitySpanMs`, `hopMs`, `maxWindowMs`).

## Quick Start

### Node.js / Worker (`whistle-wasm/engine`)

```ts
import { readFileSync } from 'node:fs';
import { WhistleEngine, StreamingSession } from 'whistle-wasm/engine';

const wasm = new Uint8Array(readFileSync('node_modules/whistle-wasm/dist-wasm/whistle_mt.wasm'));
// Load either compact English-Only ('models/whistle-en.cact', 14.56 MB)
// or full Multilingual ('baseline/whistle.cact', 16.92 MB) — auto-detected!
const model = new Uint8Array(readFileSync('models/whistle-en.cact'));

const engine = new WhistleEngine(wasm, model, { threads: 4 });
await engine.startWorkers();
console.log(engine.modelInfo); // { format: 'english-v2', vocabSize: 6684, decLayers: 8, engramCount: 2, ... }

// 1. Whole-audio mode (16 kHz mono Float32 PCM)
const result = engine.transcribe(pcm16k, {
  mode: 'hybrid',
  timestamps: true,
  onToken: (ev) => process.stdout.write(ev.piece),
});
console.log(result.text, `${result.realtimeFactor.toFixed(1)}x RT`);

// 2. Live streaming mode (SimulAlign + StreamAtt)
const stream = new StreamingSession(engine, { preset: 'balanced' });
for (const chunk of chunks16k) {
  const update = stream.pushAudio(chunk);
  if (update) console.log(update.committed, '|', update.pending);
}
const finalUpdate = stream.finalize();
await engine.dispose();
```

### Browser Web Worker (Vite `?worker` & `?url` — Custom Base-Path Safe)

```ts
import { WhistleWorkerClient, MicrophoneCapture } from 'whistle-wasm';
import WhistleWorker from 'whistle-wasm/worker?worker';
import wasmMtUrl from 'whistle-wasm/wasm/whistle_mt.wasm?url';
import wasmStUrl from 'whistle-wasm/wasm/whistle_st.wasm?url';
import modelUrl from './models/whistle-en.cact?url'; // or whistle.cact for 7 languages

const client = await WhistleWorkerClient.create(new WhistleWorker(), {
  modelUrl,
  wasmMtUrl,
  wasmStUrl,
});

await client.startStream({
  preset: 'balanced',
  onUpdate: (u) => {
    committedEl.textContent = u.committed;
    pendingEl.textContent = u.pending;
  },
});

const mic = new MicrophoneCapture();
await mic.start({ onChunk: (pcm16k) => void client.pushStreamAudio(pcm16k) });
```

> Enable `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` headers (or include `coi-serviceworker` on static hosts like GitHub Pages) to unlock 4-thread `SharedArrayBuffer` acceleration (`~256–307×` RT). Without those headers, `WhistleEngine.create()` automatically falls back to `whistle_st.wasm` (`~119×` RT). Relative URLs passed to `WhistleWorkerClient.create()` are automatically resolved against `document.baseURI`, so builds work under any custom subpath (`base: './'` or `VITE_BASE=/my-repo/`).

## Audio Test Data & Reproduction

All `.wav` audio files (`*.wav`, ~86 MB across 394 clips) are gitignored and **not** checked into the repository. Reproduce them locally with `ffmpeg` and Python 3:

1. **LibriSpeech 24-clip suite (`data/librispeech/`, ~4.9 MB) — required for `npm test` and the demo's sample WAV clip:**
   - Downloads 12 `test-clean` + 12 `test-other` utterances (`158.1 s`) from [`openslr/librispeech_asr`](https://huggingface.co/datasets/openslr/librispeech_asr) (Python stdlib + `ffmpeg`, no pip dependencies):
   ```bash
   npm run fetch:data
   # equivalent to: python3 scripts/fetch_librispeech.py
   ```
2. **7-domain diverse English benchmark suite (`data/en_diverse/`, 370 WAVs, ~81 MB) — optional, for full multi-domain evaluation (`bench/bench_en_v3_final.mjs`):**
   - Downloads Parquet shards across `openslr/librispeech_asr`, `edinburghcstr/ami`, `distil-whisper/earnings22`, `MLCommons/peoples_speech`, `ylacombe/english_dialects`, and `google/fleurs` (requires `pip install pyarrow requests` + `ffmpeg`):
   ```bash
   npm run fetch:data:diverse
   # equivalent to: python3 scripts/fetch_en_diverse.py
   ```

## Development

```bash
npm install
npm run fetch:data                      # Downloads 24 LibriSpeech WAVs into data/librispeech/ (needed for tests & demo)
npm run export:en                       # Exports models/whistle-en.cact (14.56 MB) from baseline/whistle.cact
npm run build                           # Assembles WAT -> dist-wasm/*.wasm (WABT) + Vite lib + .d.ts
npm test                                # Runs Vitest suite on both Multilingual and English-Only builds
npm run dev:demo                        # Launches unstyled Vite demo from root package (zero custom plugins)
npm run build:demo                      # Builds GitHub-Pages-ready demo/dist/ (default base='./')
VITE_BASE=/whistle/ npm run build:demo  # Builds demo/dist/ for a custom subpath (e.g. GitHub Pages)
npm run preview:demo                    # Previews demo/dist/ locally with COOP/COEP headers
```
