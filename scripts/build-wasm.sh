#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Locate WABT tools (prefer local .tools/wabt-1.0.42, fallback to PATH)
WABT_BIN="${WABT_BIN:-}"
if [[ -z "$WABT_BIN" ]]; then
  if [[ -x "$ROOT_DIR/.tools/wabt-1.0.42/bin/wat2wasm" ]]; then
    WABT_BIN="$ROOT_DIR/.tools/wabt-1.0.42/bin"
  elif command -v wat2wasm >/dev/null 2>&1; then
    WABT_BIN="$(dirname "$(command -v wat2wasm)")"
  else
    echo "Error: wat2wasm not found. Install WABT >= 1.0.34 or set WABT_BIN." >&2
    exit 1
  fi
fi

mkdir -p build dist-wasm

STD_SIMD_FLAGS=(
  --disable-relaxed-simd
  --disable-tail-call
  --disable-extended-const
  --disable-memory64
  --disable-multi-memory
  --disable-exceptions
)

echo "[build-wasm] Assembling multi-threaded WASM (Relaxed SIMD + Shared Memory)..."
node scripts/wat-assemble.mjs native/wat-engine/mt.wat -D SHARED_MEM=1 -D RELAXED_SIMD=1 -o build/warp_stt_mt.expanded.wat
"$WABT_BIN/wat2wasm" --enable-all build/warp_stt_mt.expanded.wat -o dist-wasm/warp_stt_mt.wasm
"$WABT_BIN/wasm-validate" --enable-all dist-wasm/warp_stt_mt.wasm

echo "[build-wasm] Assembling single-threaded fallback WASM (Relaxed SIMD, no Threads/SharedArrayBuffer)..."
node scripts/wat-assemble.mjs native/wat-engine/st.wat -D SHARED_MEM=0 -D RELAXED_SIMD=1 -o build/warp_stt_st.expanded.wat
"$WABT_BIN/wat2wasm" build/warp_stt_st.expanded.wat -o dist-wasm/warp_stt_st.wasm
"$WABT_BIN/wasm-validate" dist-wasm/warp_stt_st.wasm

echo "[build-wasm] Assembling multi-threaded standard-SIMD fallback WASM (Safari/WebKit + Shared Memory)..."
node scripts/wat-assemble.mjs native/wat-engine/mt.wat -D SHARED_MEM=1 -D RELAXED_SIMD=0 -o build/warp_stt_mt_simd.expanded.wat
"$WABT_BIN/wat2wasm" --enable-threads "${STD_SIMD_FLAGS[@]}" build/warp_stt_mt_simd.expanded.wat -o dist-wasm/warp_stt_mt_simd.wasm
"$WABT_BIN/wasm-validate" --enable-threads "${STD_SIMD_FLAGS[@]}" dist-wasm/warp_stt_mt_simd.wasm

echo "[build-wasm] Assembling single-threaded standard-SIMD fallback WASM (iOS Safari / no Relaxed SIMD)..."
node scripts/wat-assemble.mjs native/wat-engine/st.wat -D SHARED_MEM=0 -D RELAXED_SIMD=0 -o build/warp_stt_st_simd.expanded.wat
"$WABT_BIN/wat2wasm" "${STD_SIMD_FLAGS[@]}" build/warp_stt_st_simd.expanded.wat -o dist-wasm/warp_stt_st_simd.wasm
"$WABT_BIN/wasm-validate" "${STD_SIMD_FLAGS[@]}" dist-wasm/warp_stt_st_simd.wasm

ls -lh dist-wasm/warp_stt_mt.wasm dist-wasm/warp_stt_st.wasm dist-wasm/warp_stt_mt_simd.wasm dist-wasm/warp_stt_st_simd.wasm
