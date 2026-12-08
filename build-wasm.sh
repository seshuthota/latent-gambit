#!/usr/bin/env bash
# Build the engine for the browser: web/src/wasm/{gambit_wasm.js, gambit_wasm_bg.wasm}
set -euo pipefail
cd "$(dirname "$0")"
cargo build -p gambit-wasm --release --target wasm32-unknown-unknown --config profile.release.debug=0
wasm-bindgen --target web --out-dir web/src/wasm target/wasm32-unknown-unknown/release/gambit_wasm.wasm
ls -la web/src/wasm/*.wasm
