# Warp STT — Architecture Decisions & Benchmark Record

This document records the final architectural choices locked into `warp-stt` (built on Cactus Compute's Whistle model), the empirical benchmarks across models, decoding algorithms, compute backends, and transcription modes that drove each decision, and the numerical correctness fixes discovered while auditing against official `cactus.wasm`.

All measurements below were collected on the same reference machine (**AMD Ryzen AI 9 HX PRO 370 / Radeon 890M RADV GFX1150, Linux, Node.js v26.7.0, WABT 1.0.42**) with zero background contention.

---

## 1. Final Locked-In Architecture

| Dimension | Final Choice | Key Numbers |
|---|---|---|
| **Compute Runtime** | Pure handwritten WebAssembly (**WAT via WABT**, zero C/Rust) with Relaxed SIMD (`whistle_mt.wasm` 4T SAB + `whistle_st.wasm` 1T fallback) | `32.96 KB` (`8.87 KB` brotli-11) MT · `32.86 KB` (`8.75 KB` br11) ST — **`41.8×` smaller** than `cactus.wasm` (`1,376.4 KB` / `368.7 KB` br) |
| **Model Weights** | **Full Multilingual** `baseline/whistle.cact` (`8L` Conformer encoder + `8L` decoder + `2×4` Engrams, `8,192` BPE vocab, **7 languages**: `en, de, fr, es, it, nl, pl`) | `16.92 MB` raw · `15.86 MB` brotli-6 · **`135.4 MB`** WASM linear RAM (5 beam slots) |
| **Decoding Algorithm** | **Batched 5-Beam Search** (Joint-EOS top-5 ranking + exact `score / max(1, len)` mean log-prob normalization) | `18.96%` 7-domain TEST · `3.58%` LS-24 · **`180.2× RT`** (4T) · **`86.3× RT`** (1T) |
| **Streaming Pipeline** | **`SimulAlign` (`AlignAtt` + `StabilitySpan` + `TailGuard`) + `StreamAtt`** using Whistle's calibrated `L4H4` cross-attention head ($R^2 = 0.985$, `100.0%` monotonic) | `0.80%` WER (`2/251`) on 95s continuous stream · **`29.3 ms` mean / `46.0 ms` max pass** (`11.7%` CPU, `0` RT misses on 4T) |
| **Packaging & Demo** | Single root `package.json`, zero custom Vite plugins, unstyled Vite demo using `?worker` / `?url` (`base: process.env.VITE_BASE ?? './'`) | Safe under custom subpaths (e.g., GitHub Pages `VITE_BASE=/whistle/`) |

---

## 2. Final Standing vs. Official `cactus.wasm`

Evaluated on:
1. **7-Domain Blind English TEST (`280` clips, `1,984.7 s`, `5,370` words):** 40 clips each from `librispeech_clean`, `librispeech_other`, `ami_meetings`, `earnings22`, `peoples_clean`, `peoples_dirty`, and `english_dialects`.
2. **LibriSpeech-24 (`24` clips, `158.1 s`, `475` words):** 12 `test-clean` + 12 `test-other`.
3. **95-Second Continuous Stream (`251` words):** 10 concatenated clean utterances with `0.35 s` silence gaps, `250 ms` hops, `balanced` preset (`14 s` `StreamAtt` window ceiling).

| Metric | Official `cactus.wasm` (`1T`, 5-Beam) | **`whistle-wasm` 1T ST (5-Beam)** | **`whistle-wasm` 4T MT (5-Beam)** |
|---|---:|---:|---:|
| **WASM Runtime (raw / br-11)** | `1,376.4 KB` / `368.7 KB` | **`32.86 KB` / `8.75 KB`** (`41.9×` smaller) | **`32.96 KB` / `8.87 KB`** (`41.8×` smaller) |
| **Model Weights (raw / br-6)** | `16.92 MB` / `15.86 MB` | `16.92 MB` / `15.86 MB` | `16.92 MB` / `15.86 MB` |
| **WASM Linear RAM** | `80.9 MB` | `135.4 MB` | `135.4 MB` |
| **7-Domain Blind TEST WER** | `18.83%` (`1,011/5,370`) | **`18.96%` (`1,018/5,370`)** (`+0.13%`) | **`18.96%` (`1,018/5,370`)** (`+0.13%`, bit-exact) |
| **7-Domain Speed / Throughput** | `11.5× RT` (`90 tok/s`) | **`86.3× RT`** (`609 tok/s`, **`7.5×` faster**) | **`180.2× RT`** (`1,064 tok/s`, **`15.7×` faster**) |
| **7-Domain Mean TTFT** | `216.0 ms` | **`36.3 ms`** (`6.0×` faster) | **`13.3 ms`** (`16.2×` faster) |
| **LibriSpeech-24 WER** | `4.21%` (`20/475`) | **`3.58%` (`17/475`)** (`-0.63%` better) | **`3.58%` (`17/475`)** (`-0.63%` better) |
| **LibriSpeech-24 Speed** | `11.5× RT` | **`76.7× RT`** (`2,062 ms`) | **`161.9× RT`** (`977 ms`) |
| **95s Continuous Stream WER** | — (`526.4 / 1,580.3 ms`, `21` misses) | **`0.80%` (`2/251`)**, `74.0 / 124.4 ms` (`0` misses) | **`0.80%` (`2/251`)**, **`29.3 / 46.0 ms`** (`11.7%` CPU, `0` misses) |

**Per-domain WER breakdown on the 280-clip 7-domain blind TEST suite (`5,370` words):**

| Engine | `ls_clean` | `ls_other` | `ami` | `earnings22` | `ps_clean` | `ps_dirty` | `dialects` | **Overall** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Official `cactus.wasm` (`1T`, 5-Beam) | `4.7%` | `11.3%` | `31.8%` | `11.2%` | `20.7%` | `21.1%` | `40.3%` | **`18.83%`** (`1,011`) |
| **`whistle-wasm` (`4T`/`1T`, 5-Beam)** | `4.9%` | **`10.7%`** | **`31.1%`** | `11.4%` | `21.6%` | `21.2%` | `40.5%` | **`18.96%`** (`1,018`) |

---

## 3. Decision 1 — Full Multilingual Build vs. Removed English-Only Variants

We extensively investigated whether an English-only distilled or pruned model could shrink footprint and boost speed while matching or beating the multilingual model on English speech.

### 3.1 Final Post-Fix Head-to-Head (Multilingual vs. Best English-Only `2+3` Engram Build)

The strongest English-only candidate (`whistle-en.cact`, `14.56 MB` raw / `13.61 MB` br6) used bit-exact byte slicing with zero re-quantization drift, removing `1,508` non-English/tool BPE tokens (`8,192 → 6,684`) and pruning 3 of 8 Engram hash sub-tables (`L3=[0,2]`, `L7=[0,1,2]`). After applying all three correctness fixes (Section 6), we compared both models directly under identical 5-beam decoding:

| Metric (5-Beam Search) | **Multilingual (`whistle.cact`, KEPT)** | English-Only `2+3` (`whistle-en.cact`, REMOVED) | Delta |
|---|---:|---:|---:|
| **Disk Size (raw / brotli-6)** | `16.92 MB` / `15.86 MB` | `14.56 MB` / `13.61 MB` | `-2.36 MB` (`-2.25 MB` br6) |
| **Languages Supported** | **7** (`en, de, fr, es, it, nl, pl`) | 1 (`en` only) | `-6` languages |
| **7-Domain Blind TEST (`5,370` w)** | **`18.96%`** (`1,018`) | `18.98%` (`1,019`) | `+0.02%` worse |
| **LibriSpeech-24 (`475` w)** | **`3.58%`** (`17`) | `4.42%` (`21`) | **`+0.84%` worse** |
| **95s Continuous Stream (`251` w)** | **`0.80%`** (`2`) | `2.39%` (`6`) | **`+1.59%` worse** |
| **4T Throughput (pre-cleanup)** | `160.4× RT` (`946 tok/s`) | `172.4× RT` (`1,023 tok/s`) | `+7.5%` speed |
| **4T Throughput (post-cleanup)** | **`180.2× RT` (`1,064 tok/s`)** | *(removed)* | Faster than pre-cleanup EN-only! |

### 3.2 Rejected English-Only Compression & Distillation Ablations

Earlier DEV (`90` clips, `1,829` words) and TEST (`280` clips, `5,370` words) ablations established why further shrinking was not viable without large-scale retraining:

| Experiment | Size | DEV / TEST Impact | Outcome |
|---|---:|---|---|
| Vocab pruning below `V=6,684` (`4,864` / `4,096` / `3,072`) | `-0.88` to `-1.35 MB` | `+0.49%` to `+6.01%` DEV WER | Rejected (BPE merge table degradation) |
| Embedding `CQ4 → CQ2` downgrade | `-1.05 MB` | `+2.46%` DEV WER | Rejected (tied LM head precision loss) |
| Engram 1-bit quantization or table re-hashing (`M=9216..4608`) | `-2.51` to `-3.76 MB` | `+0.65%` to `+1.47%` DEV WER | Rejected |
| Dropping entire Layer-3 Engram site (`8L+1Eg`) | `13.89 MB` | `+0.28%` TEST WER (`+0.93%` clean) | Rejected |
| Low-data (~5h) KD / WiSE / 7-layer decoder drop (`7L+1Eg`) | `13.23 MB` | `+0.95%` to `+1.14%` TEST WER (`+2.85%` greedy) | Rejected |

**Why we removed English-only completely:**
1. Once Sinkhorn underflow and Joint-EOS beam search were fixed, the full multilingual model **beat** English-only `2+3` on every benchmark (`18.96%` vs `18.98%` 7-domain, `3.58%` vs `4.42%` LS-24, `0.80%` vs `2.39%` 95s streaming).
2. Dropping 3 Engram sub-tables only saved `2.25 MB` compressed while sacrificing 6 languages and adding `orig_tok_map` / `tab_mask` / `active_K` branching inside the hot WAT Engram kernel.
3. Removing the English-only format and sub-table branching actually **sped up** the full multilingual engine from `160.4× RT → 180.2× RT` (4T) and `76.1× RT → 86.3× RT` (1T) — making the simplified multilingual engine faster than the removed English-only build had been!

---

## 4. Decision 2 — Batched 5-Beam Search vs. Removed Decode Variants

Prior to simplification, the engine supported four decode modes: `beam` (5-beam), `hybrid` (adaptive 2L→8L speculative + 4-beam fallback), `speculative` (lossless 2L→8L greedy draft/verify), and `greedy` (8L argmax).

### 4.1 Zero-Contention Apples-to-Apples Comparison on Multilingual `whistle.cact`

| Decode Mode | 7-Domain TEST (`5,370` w) | LS-24 (`475` w) | 95s Stream (`251` w) | 4T Speed (TEST) | 1T Speed (TEST) | 4T Stream Pass (mean / max) |
|---|---:|---:|---:|---:|---:|---:|
| **`5-Beam` (KEPT, post-cleanup)** | **`18.96%`** (`1,018`) | **`3.58%`** (`17`) | **`0.80%`** (`2`) | **`180.2× RT`** (`1,064 tok/s`) | **`86.3× RT`** (`609 tok/s`) | **`29.3 / 46.0 ms`** (`11.7%` CPU) |
| `5-Beam` (pre-cleanup, 6 slots) | `18.96%` (`1,018`) | `3.58%` (`17`) | `0.80%` (`2`) | `160.4× RT` (`946 tok/s`) | `76.1× RT` (`530 tok/s`) | `32.8 / 58.8 ms` (`13.1%` CPU) |
| `Hybrid-B4` (REMOVED) | `19.14%` (`1,028`) | `3.79%` (`18`) | `0.80%` (`2`) | `224.5× RT` (`1,701 tok/s`) | `117.7× RT` (`1,139 tok/s`) | `30.6 / 82.3 ms` |
| `Speculative 2L→8L` (REMOVED) | `20.37%` (`1,094`) | `6.11%` (`29`) | `2.79%` (`7`) | `276.3× RT` (`2,516 tok/s`) | `131.7× RT` | `29.1 / 70.3 ms` |
| `Greedy 8L` (REMOVED) | `20.37%` (`1,094`) | `6.11%` (`29`) | `2.79%` (`7`) | `277.1× RT` (`2,371 tok/s`) | `135.6× RT` | — |

**Why we locked in 5-Beam and removed `hybrid`, `speculative`, and `greedy`:**
1. **Strictly best accuracy across every benchmark:** `5-Beam` beats `Hybrid-B4` by `-10` edits on 7-domain TEST (`18.96%` vs `19.14%`) and `-1` edit on LS-24 (`3.58%` vs `3.79%`), and beats `Speculative`/`Greedy` by **`-1.41%` absolute WER** on 7-domain (`-76` edits) and **`-2.53%`** on LS-24 (`-12` edits).
2. **Better streaming tail latency (`46.0 ms` vs `82.3 ms` peak):** `Hybrid-B4` suffered occasional sync spikes (`syncDraft2L` catch-up passes) when switching between 2L speculative and 4-beam modes; pure batched 5-beam has flat, predictable per-step latency.
3. **Massive RAM & complexity reduction:** Removing the 2L draft ladder eliminated beam slot 5 (saving **`9.8 MB`** of WASM linear RAM: `145.2 MB → 135.4 MB`), removed `pLayers2`, `use2lMhc`, `argmax_f32`, `collapseMargin`, `collapseStreak`, `probThresh`, and `speculativeK`, cutting `src/engine.ts` from `1,735` lines to `~600` lines and shrinking `whistle_mt.wasm` to `32.96 KB` (`8.87 KB` br11).
4. **Already vastly faster than real-time:** At `180.2× RT` on 4T (`15.7×` faster than `cactus.wasm`) and `86.3× RT` on 1T (`7.5×` faster than `cactus.wasm`), 5-beam uses only `11.7%` CPU during live `250 ms`-hop streaming.

---

## 5. Decision 3 — Pure-WABT WASM vs. WebGPU & WebGL2

We built and benchmarked dedicated WebGL2 (`bench/webgl2_bench.html`) and WebGPU (`bench/webgpu_dawn_bench.mjs`, testing `FP16`, `DP4a`, and `WMMA` subgroup-matrix shaders) prototypes on the Radeon 890M iGPU before locking in Pure-WABT Relaxed-SIMD WASM.

| Backend | 8L Encoder `8.5s` (`T=108`) | 8L Encoder `25.6s` (`T=320`) | 8L Decoder Step (`J=1`) | 8L Decoder Batched (`J=4/5`) | End-to-End Suitability |
|---|---:|---:|---:|---:|---|
| **Pure-WABT WASM (`4T`, KEPT)** | `3.57 ms` | `10.44 ms` | `0.40 ms` | **`~0.94 ms`** (`J=5`, `1,064 tok/s`) | **Winner:** universal browser/Node support, `33 KB`, zero shader compilation, no GPU readback stalls |
| **Pure-WABT WASM (`1T` ST, KEPT)** | `10.1 ms` | `29.4 ms` | `0.85 ms` | **`~1.64 ms`** (`J=5`, `609 tok/s`) | Seamless non-SAB fallback (`7.5×` faster than `cactus.wasm`) |
| **WebGPU Dawn `DP4a` (REJECTED)** | `1.55 ms` (`1,372 GMAC/s`) | `4.18 ms` (`1,426 GMAC/s`) | `0.38 ms` sync (`0.20 ms` GPU) | `0.54 ms` sync (`J=4`, GEMMs only) | 48 tiny sequential non-GEMM ops per step + `mapAsync` sync/readback overhead (`100 ms/step` stall in Firefox) + inconsistent browser/iGPU availability |
| **WebGPU Dawn `FP16` (REJECTED)** | `2.78 ms` | `7.15 ms` | `0.51 ms` sync | `0.59 ms` sync | Slower than `DP4a`, higher memory bandwidth |
| **WebGL2 `RGBA8_SNORM` (REJECTED)** | `4.98 ms` (`+KV rb`) | `16.92 ms` (`+KV rb`) | `1.58 ms` (`633 tok/s`) | — | `2.2–4.5×` slower than 4T WASM due to FBO ping-pong and `readPixels` sync floor |

### Precision Proof: Hadamard-`U7` vs. Official `cactus.wasm` vs. Exact FP32

Our pure-WABT GEMM uses **Walsh-Hadamard rotated `U7` activation quantization (`i32x4.relaxed_dot_i8x16_i7x16_add_s`)** so weights remain in Whistle's native codebook scale without float dequantization during matmuls. Measuring relative L2 error against exact unquantized FP32 encoder outputs confirmed that Hadamard-`U7` is actually **more faithful to FP32 than official `cactus.wasm`** (which quantizes activations to unrotated `int8` at `1/127.0` in `func[288]`):

- **Encoder relative L2 vs. exact FP32:**
  - `whistle-wasm` (Hadamard-`U7`): **`0.75% – 1.14%`**
  - Official `cactus.wasm` (unrotated `int8`): `1.07% – 1.43%`
  - `whistle-wasm` vs. `cactus.wasm`: `1.5%` (`cos = 0.9999`)
- **Decoder precision on the 13 hardest clips:** Our Hadamard-`U7` decoder produced **`55` word edits** vs. **`57` edits** for an exact FP32 decoder reference (symmetric borderline rounding).

---

## 6. Decision 4 — Critical Correctness Bugs Discovered & Fixed vs. `cactus.wasm`

Disassembling and comparing our engine layer-by-layer against official `cactus.wasm` (`baseline/cactus.wasm`) uncovered three subtle correctness gaps that were completely resolved before finalizing the architecture:

1. **4×4 Sinkhorn `exp(-87)` Underflow in mHC (`wat/common/math.wat`):**
   - *Root cause:* Encoder Layer 1's residual mixing logits (`hr_logits`) span `[-93.9, +153.7]` (range `> 247`). Computing `exp(x - max)` directly in FP32 clamped negative values at `-87` and caused Sinkhorn row/column normalizations to drift by up to `0.98`, producing `24–30%` encoder L2 error vs. `_cactus_embed`.
   - *Fix:* Implemented a hybrid `$sinkhorn_4x4` kernel that uses fast `exp` scaling when `max - min <= 35.0` and switches automatically to exact 20-iteration log-space `logsumexp` Sinkhorn whenever `max - min > 35.0`.
   - *Impact:* Dropped encoder L2 drift from **`29.8% → 1.5%`** (`cos = 0.9999`) with **zero measurable speed penalty**, and dropped 7-domain TEST WER from `20.07% → 19.09%`.
2. **Exact Mean Log-Prob Length Normalization (`src/engine.ts`):**
   - *Root cause:* GNMT length normalization `score / ((5 + L) / 6)^0.6` under-penalized short hypotheses on noisy long utterances (e.g., premature truncation costing `13` extra deletion edits on `ps_dirty_26`).
   - *Fix:* Aligned with official `cactus.wasm` (`func[374]`): exact `score / max(1, len)` (`lengthAlpha = 1.0`).
3. **Joint-EOS Top-`B` Candidate Ranking (`src/engine.ts`):**
   - *Root cause:* Pushing any `EOS` appearing in a beam's top-`B` directly into `finished` allowed low-scoring `EOS` events to pollute the finished beam pool and stop search early.
   - *Fix:* Ranked `EOS` and non-`EOS` candidates **jointly** by raw cumulative log-prob inside the top-`B` selection (exact `cactus.wasm` `func[374]` behavior), stopping once `finished.length >= B`.
   - *Impact:* Improved 7-domain TEST WER from **`19.09% → 18.96%`** (`1,018/5,370`, within `7` words of `cactus.wasm`) and LibriSpeech-24 WER from **`3.79% → 3.58%`** (`17/475`, beating `cactus.wasm`'s `4.21%`).

---

## 7. Decision 5 — Streaming Architecture (`SimulAlign` + `StreamAtt`)

Cross-attention head calibration across all `8 × 8 = 64` decoder heads identified **Layer-4 Head-4 (`L4H4`)** as Whistle's strongest monotonic acoustic alignment head:
- Linear alignment fit: **$R^2 = 0.985$**
- Monotonicity: **`100.0%`**
- Mean attention peak mass: **`77.3%`** (`0.2%` sink mass)

`StreamingSession` uses `L4H4` directly (captured at zero extra matmul cost during Layer 4 cross-attention) for both:
- **`SimulAlign` (`AlignAtt` + `StabilitySpan` + `TailGuard`):** Strictly append-only (immutable) word commits without brittle VAD thresholds.
- **`StreamAtt` Bounded-Window Trimming:** Drops oldest audio and committed prefix at optimal aligned pause/sentence boundaries once the buffer reaches `maxWindowMs` (`14 s`), preserving `keepContextMs` (`3.5 s`) for continuous hours-long streaming (`0.80%` WER, `29.3 ms` mean / `46.0 ms` max pass on 4T).

Calibrated latency-vs-quality presets (`LATENCY_PRESETS` in `src/streaming.ts`, measured on 24-utterance LibriSpeech, `475` words, `250 ms` hops):

| Preset | `commitLagMs` | `stabilitySpanMs` | `tailGuardWords` | Mean Commit Lag | 1st-Pending Latency | LibriSpeech-24 WER (`clean` / `all`) |
|---|---:|---:|---:|---:|---:|---:|
| `fast` | `480 ms` | `250 ms` | `0` | `~590 ms` | `252 ms` | `1.87%` / `5.68%` |
| `balanced` *(default)* | `640 ms` | `750 ms` | `1` | `~948 ms` | `252 ms` | `1.50%` / `5.05%` |
| `accurate` | `960 ms` | `1,000 ms` | `2` | `~1,214 ms` | `252 ms` | `0.75%` / `4.63%` |
| `ultra` | `1,600 ms` | `0 ms` | `0` | `~1,460 ms` | `252 ms` | `0.37%` / `4.42%` |

---

## 8. Decision 6 — Three First-Class Modes & Zero-Loss Half-Duplex Design

`warp-stt` unifies **Batch**, **Half-Duplex**, and **Full-Duplex** on one shared `StreamAtt` windowing engine (`src/session.ts`):

- **Batch (`transcribe`):** Direct single-pass 5-beam decode for audio `<= 30 s`, automatically delegating `> 30 s` audio to `StreamAtt` windowing so long files are never silently truncated.
- **Full-Duplex (`createSession({ mode: 'full-duplex' })`):** Live `SimulAlign` + `StreamAtt` streaming.
- **Half-Duplex (`createSession({ mode: 'half-duplex' })`):** Streams audio chunks in while holding all text until `finalize()`, silently front-loading `StreamAtt` window passes at `maxWindowMs = 24 s` (`keepContextMs = 4 s`).

### Falsified Half-Duplex Hypotheses (Why `win=24s` `StreamAtt` Won)

Before locking in Half-Duplex, we benchmarked 7 candidate front-loading strategies across LS-24 (`475` words), 280-clip 7-domain TEST (`5,370` words), and the 95s continuous stream (`251` words):

| Strategy | LS-24 WER | 280-Clip 7D WER | 95s Stream WER | 95s `finalize()` Latency | Outcome |
|---|---:|---:|---:|---:|---|
| Batch (`<=30s` single / `25s` fixed chunk) | `3.58%` (`17`) | `18.96%` (`1,018`) | `3.19%` (`8`) | `622.6 ms` | Reference |
| Mid-utterance `AlignAtt` prefix-lock (`lag=1.6–1.9s`) | `4.42–4.63%` | `18.98–19.53%` | `0.80–1.99%` | `17.8–28.0 ms` | **Rejected:** locks early tokens under partial RMS gain (`+0.84%` LS-24 WER) |
| RMS silence pause trimming (`500–600 ms`) | `4.00–4.63%` | `21.08–22.29%` | `0.80–1.20%` | `3.8–42.5 ms` | **Rejected:** mid-sentence hesitations in AMI/Earnings cause `+2.1–3.3%` WER |
| Sentence-punctuation archiving (`hop=2s`) | `4.00%` (`19`) | `19.31%` (`1,037`) | `1.20%` (`3`) | `77.1 ms` | **Rejected:** `+0.35%` 7D regression |
| **`StreamAtt` Window Ceiling (`win=24s, keep=4s`, KEPT)** | **`3.58%` (`17`)** | **`18.96%` (`1,018`)** | **`1.99%` (`5`, 0 seam errors)** | **`95.1 ms` (`6.5×` faster)** | **Winner:** `0.00%` bit-exact Batch parity `<= 24 s`, front-loads `~89%` of work on `> 24 s` streams |
