# Warp STT Architecture Decisions and Benchmark Record

This document records the architectural choices locked into `warp-stt`, the empirical benchmarks that decided each tradeoff, and the numerical correctness bugs uncovered while auditing against official `cactus.wasm`.

Every measurement below comes from the same reference machine (**AMD Ryzen AI 9 HX PRO 370 / Radeon 890M RADV GFX1150, Linux, Node.js v26.7.0, WABT 1.0.42**) with zero background contention.

## 1. Final Locked-In Architecture

After evaluating WebGPU, WebGL2, English-only pruning, greedy and speculative decoders, and seven streaming policies, Warp STT converged on one minimal architecture:

| Dimension              | Final Choice                                                                                                                                                                                            | Key Numbers                                                                                                                                   |
| :--------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------- |
| **Compute Runtime**    | Raw WebAssembly (**WAT via WABT**, zero C/Rust) with Relaxed SIMD (`warp_stt_mt.wasm` 4T SAB and `warp_stt_st.wasm` 1T fallback)                                                                        | `32.30 KB` (`8.73 KB` brotli-11) MT; `32.19 KB` (`8.63 KB` br-11) ST (**42.6× smaller** than `cactus.wasm`'s `1,376.4 KB` / `368.7 KB` br-11) |
| **Model Weights**      | Single canonical multilingual `models/whistle.cact` (`8L` Conformer encoder, `8L` decoder, `2×4` Engrams, `8,192` BPE vocab, **7 languages**: `en, de, fr, es, it, nl, pl`)                             | `16.92 MB` raw, `15.86 MB` brotli-6, **`135.4 MB`** WASM linear RAM (5 beam slots)                                                            |
| **Decoding Algorithm** | **Batched 5-Beam Search** (Joint-EOS top-5 ranking and exact `score / max(1, len)` mean log-prob normalization)                                                                                         | `18.96%` 7-domain TEST, `3.58%` LS-24, **`180.2× RT`** (4T), **`86.3× RT`** (1T)                                                              |
| **Streaming Pipeline** | **`SimulAlign` (`AlignAtt`, `StabilitySpan`, `TailGuard`) and `StreamAtt`** driven by Whistle's calibrated `L4H4` cross-attention head ($R^2 = 0.985$, `100.0%` monotonic)                              | `0.80%` WER (`2/251`) on 95 s stream; **`30.5 ms` mean / `47.5 ms` max pass** (`11.7%` CPU, `0` RT misses on 4T)                              |
| **Packaging and Demo** | Single root `package.json`, pure `tsc` library emit preserving static `new URL(..., import.meta.url)` asset bundling, minimalist high-contrast 3-mode Vite demo (`base: process.env.VITE_BASE ?? './'`) | Zero user model-path config across Vite, `esm.sh`, Node.js, and GitHub Pages (`VITE_BASE=/warp-stt/`)                                         |

## 2. Final Standing vs. Official `cactus.wasm`

We evaluated both engines on three English test suites covering clean speech, noisy meetings, earnings calls, dialects, and continuous dictation:

1. **7-Domain Blind English TEST (`280` clips, `1,984.7 s`, `5,370` words):** 40 clips each from `librispeech_clean`, `librispeech_other`, `ami_meetings`, `earnings22`, `peoples_clean`, `peoples_dirty`, and `english_dialects`.
2. **LibriSpeech-24 (`24` clips, `158.1 s`, `475` words):** 12 `test-clean` and 12 `test-other` utterances.
3. **95-Second Continuous Stream (`251` words):** 10 concatenated clean utterances separated by `0.35 s` silence gaps, streamed in `250 ms` hops under the `balanced` preset (`14 s` `StreamAtt` window ceiling).

| Metric                          | Official `cactus.wasm` (`1T`, 5-Beam) |                         **`warp-stt` 1T ST (5-Beam)** |                                         **`warp-stt` 4T MT (5-Beam)** |
| :------------------------------ | ------------------------------------: | ----------------------------------------------------: | --------------------------------------------------------------------: |
| **WASM Runtime (raw / br-11)**  |             `1,376.4 KB` / `368.7 KB` |            **`32.2 KB` / `8.6 KB`** (`42.7×` smaller) |                            **`32.3 KB` / `8.7 KB`** (`42.6×` smaller) |
| **Model Weights (raw / br-6)**  |               `16.92 MB` / `15.86 MB` |                               `16.92 MB` / `15.86 MB` |                                               `16.92 MB` / `15.86 MB` |
| **WASM Linear RAM**             |                             `80.9 MB` |                                            `135.4 MB` |                                                            `135.4 MB` |
| **7-Domain Blind TEST WER**     |              `18.83%` (`1,011/5,370`) |               **`18.96%` (`1,018/5,370`)** (`+0.13%`) |                    **`18.96%` (`1,018/5,370`)** (`+0.13%`, bit-exact) |
| **7-Domain Speed / Throughput** |               `11.5× RT` (`90 tok/s`) |       **`86.3× RT`** (`609 tok/s`, **`7.5×` faster**) |                   **`180.2× RT`** (`1,064 tok/s`, **`15.7×` faster**) |
| **7-Domain Mean TTFT**          |                            `216.0 ms` |                         **`36.3 ms`** (`6.0×` faster) |                                        **`13.3 ms`** (`16.2×` faster) |
| **LibriSpeech-24 WER**          |                    `4.21%` (`20/475`) |              **`3.58%` (`17/475`)** (`-0.63%` better) |                              **`3.58%` (`17/475`)** (`-0.63%` better) |
| **LibriSpeech-24 Speed**        |                            `11.5× RT` |                           **`76.7× RT`** (`2,062 ms`) |                                            **`161.9× RT`** (`977 ms`) |
| **95s Continuous Stream WER**   |    `526.4 / 1,580.3 ms` (`21` misses) | **`0.80%` (`2/251`)**, `75.3 / 125.0 ms` (`0` misses) | **`0.80%` (`2/251`)**, **`30.5 / 47.5 ms`** (`11.7%` CPU, `0` misses) |

Per-domain WER on the 280-clip 7-domain blind TEST suite (`5,370` words) confirms close parity across every acoustic regime:

| Engine                                | `ls_clean` |  `ls_other` |       `ami` | `earnings22` | `ps_clean` | `ps_dirty` | `dialects` |            **Overall** |
| :------------------------------------ | ---------: | ----------: | ----------: | -----------: | ---------: | ---------: | ---------: | ---------------------: |
| Official `cactus.wasm` (`1T`, 5-Beam) |     `4.7%` |     `11.3%` |     `31.8%` |      `11.2%` |    `20.7%` |    `21.1%` |    `40.3%` | **`18.83%`** (`1,011`) |
| **`warp-stt` (`4T`/`1T`, 5-Beam)**    |     `4.9%` | **`10.7%`** | **`31.1%`** |      `11.4%` |    `21.6%` |    `21.2%` |    `40.5%` | **`18.96%`** (`1,018`) |

## 3. Decision 1: Keep Full Multilingual Weights Over English-Only Pruning

We tested whether pruning Whistle to English-only could reduce download size and boost throughput without sacrificing English accuracy. The evidence showed the opposite.

### 3.1 Post-Fix Head-to-Head Comparison

Our strongest English-only candidate (`whistle-en.cact`, `14.56 MB` raw / `13.61 MB` brotli-6) used bit-exact byte slicing with zero re-quantization drift, removing `1,508` non-English and tool BPE tokens (`8,192` to `6,684`) and dropping 3 of 8 Engram hash sub-tables (`L3=[0,2]`, `L7=[0,1,2]`). Once all three correctness fixes in Section 6 landed, we benchmarked both models under identical 5-beam decoding:

| Metric (5-Beam Search)              | **Multilingual (`whistle.cact`, KEPT)** | English-Only `2+3` (`whistle-en.cact`, REMOVED) |                           Delta |
| :---------------------------------- | --------------------------------------: | ----------------------------------------------: | ------------------------------: |
| **Disk Size (raw / brotli-6)**      |                 `16.92 MB` / `15.86 MB` |                         `14.56 MB` / `13.61 MB` |     `-2.36 MB` (`-2.25 MB` br6) |
| **Languages Supported**             |    **7** (`en, de, fr, es, it, nl, pl`) |                                   1 (`en` only) |                  `-6` languages |
| **7-Domain Blind TEST (`5,370` w)** |                  **`18.96%`** (`1,018`) |                              `18.98%` (`1,019`) |                  `+0.02%` worse |
| **LibriSpeech-24 (`475` w)**        |                      **`3.58%`** (`17`) |                                  `4.42%` (`21`) |              **`+0.84%` worse** |
| **95s Continuous Stream (`251` w)** |                       **`0.80%`** (`2`) |                                   `2.39%` (`6`) |              **`+1.59%` worse** |
| **4T Throughput (pre-cleanup)**     |               `160.4× RT` (`946 tok/s`) |                     `172.4× RT` (`1,023 tok/s`) |                   `+7.5%` speed |
| **4T Throughput (post-cleanup)**    |         **`180.2× RT` (`1,064 tok/s`)** |                                     _(removed)_ | Faster than pre-cleanup EN-only |

### 3.2 Rejected Compression and Distillation Ablations

Earlier DEV (`90` clips, `1,829` words) and TEST (`280` clips, `5,370` words) ablations proved that further compression degrades accuracy unless followed by large-scale retraining:

| Experiment                                                     |                  Size | DEV / TEST Impact                               | Outcome                                |
| :------------------------------------------------------------- | --------------------: | :---------------------------------------------- | :------------------------------------- |
| Vocab pruning below `V=6,684` (`4,864` / `4,096` / `3,072`)    | `-0.88` to `-1.35 MB` | `+0.49%` to `+6.01%` DEV WER                    | Rejected (BPE merge degradation)       |
| Embedding `CQ4` to `CQ2` downgrade                             |            `-1.05 MB` | `+2.46%` DEV WER                                | Rejected (tied LM head precision loss) |
| Engram 1-bit quantization or table re-hashing (`M=9216..4608`) | `-2.51` to `-3.76 MB` | `+0.65%` to `+1.47%` DEV WER                    | Rejected                               |
| Dropping entire Layer-3 Engram site (`8L+1Eg`)                 |            `13.89 MB` | `+0.28%` TEST WER (`+0.93%` clean)              | Rejected                               |
| Low-data (~5 h) KD / WiSE / 7-layer decoder drop (`7L+1Eg`)    |            `13.23 MB` | `+0.95%` to `+1.14%` TEST WER (`+2.85%` greedy) | Rejected                               |

Three results sealed the decision to remove English-only variants:

1. After Sinkhorn and Joint-EOS fixes, the full multilingual model beat English-only `2+3` on every benchmark (`18.96%` vs. `18.98%` 7-domain, `3.58%` vs. `4.42%` LS-24, `0.80%` vs. `2.39%` 95 s streaming).
2. Dropping 3 Engram sub-tables saved only `2.25 MB` compressed while discarding six languages and injecting `orig_tok_map`, `tab_mask`, and `active_K` branches into the hot WAT Engram loop.
3. Removing those branches lifted full multilingual throughput from `160.4× RT` to **`180.2× RT`** on 4T (and `76.1× RT` to **`86.3× RT`** on 1T), surpassing the removed English-only build on speed as well as accuracy.

## 4. Decision 2: Lock In Batched 5-Beam Search

Early prototypes supported four decode strategies: `5-Beam`, `Hybrid-B4` (adaptive 2L to 8L speculative draft with 4-beam fallback), `Speculative 2L→8L` (lossless greedy draft/verify), and `Greedy 8L`. Measuring all four without contention showed that batched 5-beam delivers the best accuracy, lowest tail latency, and cleanest codebase.

| Decode Mode                       | 7-Domain TEST (`5,370` w) |    LS-24 (`475` w) | 95s Stream (`251` w) |                 4T Speed (TEST) |              1T Speed (TEST) |        4T Stream Pass (mean / max) |
| :-------------------------------- | ------------------------: | -----------------: | -------------------: | ------------------------------: | ---------------------------: | ---------------------------------: |
| **`5-Beam` (KEPT, post-cleanup)** |    **`18.96%`** (`1,018`) | **`3.58%`** (`17`) |    **`0.80%`** (`2`) | **`180.2× RT`** (`1,064 tok/s`) | **`86.3× RT`** (`609 tok/s`) | **`29.3 / 46.0 ms`** (`11.7%` CPU) |
| `5-Beam` (pre-cleanup, 6 slots)   |        `18.96%` (`1,018`) |     `3.58%` (`17`) |        `0.80%` (`2`) |       `160.4× RT` (`946 tok/s`) |     `76.1× RT` (`530 tok/s`) |     `32.8 / 58.8 ms` (`13.1%` CPU) |
| `Hybrid-B4` (REMOVED)             |        `19.14%` (`1,028`) |     `3.79%` (`18`) |        `0.80%` (`2`) |     `224.5× RT` (`1,701 tok/s`) |  `117.7× RT` (`1,139 tok/s`) |                   `30.6 / 82.3 ms` |
| `Speculative 2L→8L` (REMOVED)     |        `20.37%` (`1,094`) |     `6.11%` (`29`) |        `2.79%` (`7`) |     `276.3× RT` (`2,516 tok/s`) |                  `131.7× RT` |                   `29.1 / 70.3 ms` |
| `Greedy 8L` (REMOVED)             |        `20.37%` (`1,094`) |     `6.11%` (`29`) |        `2.79%` (`7`) |     `277.1× RT` (`2,371 tok/s`) |                  `135.6× RT` |                                  - |

Locking in batched 5-beam produced four concrete gains:

1. **Highest accuracy across every corpus:** 5-Beam beat `Hybrid-B4` by `10` edits on 7-domain TEST (`18.96%` vs. `19.14%`) and beat greedy/speculative decoding by **`1.41%` absolute WER** (`76` fewer edits) on 7-domain and **`2.53%`** (`12` fewer edits) on LS-24.
2. **Tighter streaming tail latency (`46.0 ms` vs. `82.3 ms` peak):** `Hybrid-B4` spiked whenever fallback synchronization rebuilt the 2L draft state, whereas batched 5-beam maintains flat per-step latency.
3. **Lower memory and simpler code:** Dropping the 2L draft ladder removed beam slot 5 (saving **`9.8 MB`** of WASM linear RAM, from `145.2 MB` down to `135.4 MB`), trimmed `src/engine.ts` from `1,735` lines to `~600` lines, and shrank the WASM binary to `32.3 KB`.
4. **Abundant headroom:** At `180.2× RT` on 4T (`15.7×` faster than `cactus.wasm`), 5-beam consumes only `11.7%` CPU during live `250 ms`-hop streaming.

## 5. Decision 3: Raw WebAssembly vs. WebGPU and WebGL2

Before committing to raw WebAssembly, we built dedicated WebGL2 (`RGBA8_SNORM`) and WebGPU Dawn (`FP16`, `DP4a`, and `WMMA` subgroup-matrix) prototypes on the Radeon 890M iGPU. Although WebGPU achieved high raw encoder FLOPS, per-step decoder synchronization made CPU Relaxed SIMD the clear end-to-end winner.

| Backend                             | 8L Encoder `8.5s` (`T=108`) | 8L Encoder `25.6s` (`T=320`) |        8L Decoder Step (`J=1`) |          8L Decoder Batched (`J=4/5`) | End-to-End Verdict                                                                                                             |
| :---------------------------------- | --------------------------: | ---------------------------: | -----------------------------: | ------------------------------------: | :----------------------------------------------------------------------------------------------------------------------------- |
| **Raw WASM (`4T`, KEPT)**           |                   `3.57 ms` |                   `10.44 ms` |                      `0.40 ms` | **`~0.94 ms`** (`J=5`, `1,064 tok/s`) | **Winner:** universal browser/Node support, `32 KB`, zero shader warmup, no GPU readback stalls                                |
| **Raw WASM (`1T` ST, KEPT)**        |                   `10.1 ms` |                    `29.4 ms` |                      `0.85 ms` |   **`~1.64 ms`** (`J=5`, `609 tok/s`) | Automatic non-SAB fallback (`7.5×` faster than `cactus.wasm`)                                                                  |
| **WebGPU Dawn `DP4a` (REJECTED)**   |  `1.55 ms` (`1,372 GMAC/s`) |   `4.18 ms` (`1,426 GMAC/s`) | `0.38 ms` sync (`0.20 ms` GPU) |    `0.54 ms` sync (`J=4`, GEMMs only) | 48 tiny sequential non-GEMM ops per step plus `mapAsync` sync stalls (`100 ms/step` in Firefox) and uneven browser/GPU support |
| **WebGPU Dawn `FP16` (REJECTED)**   |                   `2.78 ms` |                    `7.15 ms` |                 `0.51 ms` sync |                        `0.59 ms` sync | Slower than `DP4a` with higher memory traffic                                                                                  |
| **WebGL2 `RGBA8_SNORM` (REJECTED)** |        `4.98 ms` (`+KV rb`) |        `16.92 ms` (`+KV rb`) |        `1.58 ms` (`633 tok/s`) |                                     - | `2.2×` to `4.5×` slower than 4T WASM due to FBO ping-pong and `readPixels` stalls                                              |

### Numerical Precision: Hadamard-`U7` vs. `cactus.wasm` and Exact FP32

Our WAT GEMM kernels apply **Walsh-Hadamard rotated `U7` activation quantization (`i32x4.relaxed_dot_i8x16_i7x16_add_s`)**, keeping Whistle weights in their native codebook scale without float dequantization in inner loops. Auditing encoder outputs against an exact unquantized FP32 reference confirmed that Hadamard-`U7` stays closer to FP32 than official `cactus.wasm` (which quantizes activations to unrotated `int8` at `1/127.0` in `func[288]`):

- **Encoder relative L2 error vs. exact FP32:** `warp-stt` (Hadamard-`U7`) lands between **`0.75%` and `1.14%`**, whereas official `cactus.wasm` (unrotated `int8`) lands between `1.07%` and `1.43%` (cross-engine cosine similarity `0.9999`).
- **Decoder parity on the 13 hardest clips:** Our Hadamard-`U7` decoder produced **`55` word edits** against **`57` edits** for the exact FP32 decoder reference.

## 6. Decision 4: Numerical Correctness Fixes vs. `cactus.wasm`

Comparing intermediate tensors layer by layer against `cactus.wasm` exposed three subtle correctness bugs that we fixed before locking the architecture:

1. **4×4 Sinkhorn `exp(-87)` underflow in mHC (`native/wat-engine/common/math.wat`):**
   - _Cause:_ Encoder Layer 1 residual mixing logits (`hr_logits`) span `[-93.9, +153.7]` (a dynamic range above `247`). Direct FP32 `exp(x - max)` clamped negative entries at `-87`, causing Sinkhorn row and column sums to drift by up to `0.98` and pushing encoder L2 error to `24%` to `30%`.
   - _Fix:_ `$sinkhorn_4x4` uses fast `exp` scaling whenever `max - min <= 35.0` and switches automatically to exact 20-iteration log-space `logsumexp` Sinkhorn when `max - min > 35.0`.
   - _Result:_ Encoder L2 drift fell from **`29.8%` to `1.5%`** (`cos = 0.9999`) with zero speed penalty, cutting 7-domain TEST WER from `20.07%` to `19.09%`.
2. **Exact mean log-prob length normalization (`src/engine.ts`):**
   - _Cause:_ GNMT length normalization `score / ((5 + L) / 6)^0.6` under-penalized short hypotheses on noisy long utterances, costing `13` extra deletions on `ps_dirty_26`.
   - _Fix:_ Matched `cactus.wasm` (`func[374]`) with exact `score / max(1, len)` (`lengthAlpha = 1.0`).
3. **Joint-EOS top-`B` candidate ranking (`src/engine.ts`):**
   - _Cause:_ Inserting every top-`B` `EOS` token directly into `finished` allowed low-scoring `EOS` hypotheses to terminate beam search prematurely.
   - _Fix:_ Ranked `EOS` and non-`EOS` candidates jointly by raw cumulative log-prob inside top-`B` selection, stopping only once `finished.length >= B`.
   - _Result:_ 7-domain TEST WER improved from **`19.09%` to `18.96%`** (`1,018/5,370`, within `7` words of `cactus.wasm`), and LibriSpeech-24 WER dropped from **`3.79%` to `3.58%`** (`17/475`, beating `cactus.wasm`'s `4.21%`).

## 7. Decision 5: Attention-Guided Streaming (`SimulAlign` and `StreamAtt`)

Evaluating all `8 × 8 = 64` decoder cross-attention heads isolated **Layer-4 Head-4 (`L4H4`)** as Whistle's monotonic acoustic alignment head: linear fit $R^2 = 0.985$, monotonicity **`100.0%`**, and mean peak attention mass **`77.3%`** (`0.2%` sink mass).

`TranscriptionSession` (`src/session.ts`) reads `L4H4` directly during Layer 4 cross-attention to drive both streaming mechanisms:

- **`SimulAlign` (`AlignAtt`, `StabilitySpan`, `TailGuard`):** Commits words strictly append-only without VAD silence hacks.
- **`StreamAtt` bounded-window trimming:** Evicts old audio frames and committed prefix tokens at aligned pause or sentence boundaries once buffered audio hits `maxWindowMs` (`14 s`), preserving `keepContextMs` (`3.5 s`) for indefinite streaming (`0.80%` WER, `30.5 ms` mean / `47.5 ms` max pass on 4T).

Calibrated latency-accuracy presets (`LATENCY_PRESETS` in `src/session.ts`, measured across 24 LibriSpeech clips, `475` words, `250 ms` hops):

| Preset                 | `commitLagMs` | `stabilitySpanMs` | `tailGuardWords` | Mean Commit Lag | 1st-Pending Latency | LibriSpeech-24 WER (`clean` / `all`) |
| :--------------------- | ------------: | ----------------: | ---------------: | --------------: | ------------------: | -----------------------------------: |
| `speed`                |      `480 ms` |          `250 ms` |              `0` |       `~590 ms` |            `252 ms` |                    `1.87%` / `5.68%` |
| `balanced` _(default)_ |      `640 ms` |          `750 ms` |              `1` |       `~948 ms` |            `252 ms` |                    `1.50%` / `5.05%` |
| `quality`              |      `960 ms` |        `1,000 ms` |              `2` |     `~1,214 ms` |            `252 ms` |                    `0.75%` / `4.63%` |

## 8. Decision 6: Three Modes and Zero-Loss Half-Duplex Design

Warp STT unifies **Batch**, **Half-Duplex**, and **Full-Duplex** on one `StreamAtt` windowing engine (`src/session.ts`):

- **Batch (`transcribe`):** Runs a direct 5-beam pass up to `30 s`, then delegates longer audio to `StreamAtt` windowing so long files never truncate.
- **Full-Duplex (`createSession({ mode: 'full-duplex' })`):** Streams finalized and tentative text live through `SimulAlign` and `StreamAtt`.
- **Half-Duplex (`createSession({ mode: 'half-duplex' })`):** Buffers incoming audio chunks, holds all text until `finalize()`, and front-loads `StreamAtt` window passes silently once buffered audio reaches `maxWindowMs = 24 s` (`keepContextMs = 4 s`).

### Falsified Half-Duplex Hypotheses

Before settling on the `24 s` `StreamAtt` ceiling, we tested four alternative front-loading policies across LS-24 (`475` words), 280-clip 7-domain TEST (`5,370` words), and the 95 s continuous stream (`251` words). Every eager mid-utterance strategy degraded accuracy:

| Strategy                                                  |          LS-24 WER |        280-Clip 7D WER |                   95s Stream WER |         95s `finalize()` Latency | Verdict                                                                                                 |
| :-------------------------------------------------------- | -----------------: | ---------------------: | -------------------------------: | -------------------------------: | :------------------------------------------------------------------------------------------------------ |
| Batch (`<=30s` single / `25s` fixed chunk)                |     `3.58%` (`17`) |     `18.96%` (`1,018`) |                    `3.19%` (`8`) |                       `622.6 ms` | Reference                                                                                               |
| Mid-utterance `AlignAtt` prefix-lock (`lag=1.6–1.9s`)     |       `4.42–4.63%` |         `18.98–19.53%` |                     `0.80–1.99%` |                   `17.8–28.0 ms` | **Rejected:** locks early tokens under partial RMS gain (`+0.84%` LS-24 WER)                            |
| RMS silence pause trimming (`500–600 ms`)                 |       `4.00–4.63%` |         `21.08–22.29%` |                     `0.80–1.20%` |                    `3.8–42.5 ms` | **Rejected:** mid-sentence pauses in AMI/Earnings cost `+2.1%` to `+3.3%` WER                           |
| Sentence-punctuation archiving (`hop=2s`)                 |     `4.00%` (`19`) |     `19.31%` (`1,037`) |                    `1.20%` (`3`) |                        `77.1 ms` | **Rejected:** `+0.35%` 7D regression                                                                    |
| **`StreamAtt` Window Ceiling (`win=24s, keep=4s`, KEPT)** | **`3.58%` (`17`)** | **`18.96%` (`1,018`)** | **`1.99%` (`5`, 0 seam errors)** | **`86.6 ms` (`10.0×` vs Batch)** | **Winner:** `0.00%` bit-exact Batch parity up to `24 s`, front-loads `~90%` of work on `> 24 s` streams |
