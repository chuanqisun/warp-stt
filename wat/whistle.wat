;; SPDX-License-Identifier: Apache-2.0
;; Whistle WAT Engine — Complete Pure-WABT Modular Entry Manifest (Relaxed SIMD + Shared Memory Threads)
;; Assembled by scripts/wat-assemble.mjs and compiled directly by WABT wat2wasm --enable-all!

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
