;; SPDX-License-Identifier: Apache-2.0
;; Warp STT WAT Engine — Multi-Threaded Relaxed-SIMD + SharedArrayBuffer Entry Manifest
;; Assembled by scripts/wat-assemble.mjs and compiled by WABT wat2wasm --enable-all -> dist-wasm/warp_stt_mt.wasm

(module
  (import "env" "memory" (memory 1 32768 shared))

  ;;@include "common/macros.wat"
  ;;@include "common/wht.wat"
  ;;@include "common/math.wat"
  ;;@include "common/gemm.wat"
  ;;@include "common/hadamard_mlp.wat"
  ;;@include "common/frontend.wat"
  ;;@include "common/encoder.wat"
  ;;@include "common/decoder.wat"
  ;;@include "common/topk.wat"
)
