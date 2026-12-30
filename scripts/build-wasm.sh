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

echo "[build-wasm] Assembling multi-threaded WASM (Relaxed SIMD + Shared Memory)..."
node scripts/wat-assemble.mjs wat/whistle.wat -D SHARED_MEM=1 -o build/whistle_mt.expanded.wat
"$WABT_BIN/wat2wasm" --enable-all build/whistle_mt.expanded.wat -o dist-wasm/whistle_mt.wasm
"$WABT_BIN/wasm-validate" --enable-all dist-wasm/whistle_mt.wasm
cp dist-wasm/whistle_mt.wasm build/whistle.wasm

echo "[build-wasm] Assembling single-threaded fallback WASM (Relaxed SIMD, no Threads/SharedArrayBuffer)..."
node scripts/wat-assemble.mjs wat/whistle_st.wat -D SHARED_MEM=0 -o build/whistle_st.expanded.wat
"$WABT_BIN/wat2wasm" build/whistle_st.expanded.wat -o dist-wasm/whistle_st.wasm
"$WABT_BIN/wasm-validate" dist-wasm/whistle_st.wasm

ls -lh dist-wasm/whistle_mt.wasm dist-wasm/whistle_st.wasm
