;; SPDX-License-Identifier: Apache-2.0
;; Whistle WAT Engine — Single-Threaded Fallback Entry Manifest (Relaxed SIMD, NO SharedArrayBuffer)
;; Compiled with `-D SHARED_MEM=0` via scripts/wat-assemble.mjs -> dist-wasm/whistle_st.wasm

(module
  (import "env" "memory" (memory 1 32768))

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
