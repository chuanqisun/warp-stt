# Changelog

## v0.3.1

- Fixed: Full-Duplex live speech onset on quiet raw microphones (such as iOS Safari with `echoCancellation: false`) by gating on click-immune 20 ms-block peak RMS, trimming > 30 s silent buffers, and auto-resuming iOS `"interrupted"` `AudioContext` states
- Fixed: `TypeError` (`commSpans[bestW + 1].startFrame`) and duplicate archived text in `StreamAtt` window trimming when 1 or 2 committed words precede a long pause or app switch

## v0.3.0

- Changed: Unified the public API across `warp-stt` and `warp-tts` with conflict-free naming (`Transcriber`, `WorkerTranscriber`, `Microphone`, `Recorder`, `modelCache`, `getSttCapabilities`, `STT_SAMPLE_RATE`, `TranscriptWord`, `decodeAudio`, `resamplePcm`)
- Added: Pull-driven `stream()` on `Transcriber` and `WorkerTranscriber`, `AsyncIterable<Float32Array>` support on `Microphone`, soft `muted` / `setMuted()` gating, `resume()`, and shared `AudioContext` / `MediaStream` / `AudioNode` composition
- Fixed: iOS 17+ Safari `InvalidStateError` when capturing under output-only `navigator.audioSession.type` via a refcounted promotion and restoration guard
- Fixed: Worker session memory leak (`session.dispose()`), out-of-order worker RPC races (per-session FIFO serialization), worker leaks on init failure, and dangling `.map` files in the npm package

## v0.2.0

- Added: Support for standard-SIMD WASM binaries and improve error handling
- Added: Error handling for microphone handling

## v0.1.2

- Chore: dependencies update

## v0.1.1

- Fixed: Asset export for minimal demo html

## v0.1.0

- Added: Initial release
