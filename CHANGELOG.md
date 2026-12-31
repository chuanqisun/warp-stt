# Changelog

All notable changes to `warp-stt` will be documented in this file.

## [0.1.0] - 2026-12-30

### Added
- Pure handwritten WebAssembly (**WAT via WABT**, zero C/Rust) Relaxed-SIMD engine (`warp_stt_mt.wasm` 32.3 KB / 8.7 KB br11, `warp_stt_st.wasm` 32.2 KB / 8.6 KB br11) running Cactus Compute's 16.92 MB multilingual Whistle model (7 languages: `en, de, fr, es, it, nl, pl`) with batched 5-beam search at up to **180.2× real time** (4T) / **86.3× real time** (1T).
- Three first-class transcription modes sharing a symmetric `SpeechRecognizer` interface across `SpeechEngine` and `WorkerClient`:
  - **Batch** (`transcribe`): full audio in → full text + optional `L4H4` word timestamps out (automatic `StreamAtt` windowing > 30 s).
  - **Half-Duplex** (`createSession({ mode: 'half-duplex' })`): stream audio chunks in, front-load `StreamAtt` window passes silently with zero quality loss, hold text until `finalize()`.
  - **Full-Duplex** (`createSession({ mode: 'full-duplex' })`): stream audio chunks in, stream finalized + tentative text live via `SimulAlign` (`AlignAtt` + `StabilitySpan` + `TailGuard`) + `StreamAtt` with 3 calibrated presets (`speed`, `balanced`, `quality`).
- Decoupled ESM subpaths (`warp-stt`, `warp-stt/engine`, `warp-stt/audio`, `warp-stt/worker`, `warp-stt/worker-host`, `warp-stt/model`) with zero-config single-model Vite bundling and `esm.sh` support.
- Minimalist high-contrast light/dark web demo (`demo/`) with CSS `color-scheme`, 3-mode switcher, 3-position Speed/Balanced/Quality slider, single-paragraph live transcript, and Commit → Start/End, TTFT, and Decoder Speed telemetry, plus a single-HTML `esm.sh` example (`demo/public/minimal.html`).
