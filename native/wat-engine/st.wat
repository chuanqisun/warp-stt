;; SPDX-License-Identifier: Apache-2.0
;; Warp STT WAT Engine — Single-Threaded Relaxed-SIMD Fallback Entry Manifest (No SharedArrayBuffer)
;; Assembled by scripts/wat-assemble.mjs -D SHARED_MEM=0 -> dist-wasm/warp_stt_st.wasm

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
