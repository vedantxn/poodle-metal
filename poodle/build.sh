#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
build="${BUILD_DIR:-build-metal}"
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_WEBUI=OFF -DLLAMA_BUILD_UI=OFF -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF
cmake --build "$build" --parallel "${JOBS:-6}" --target llama-server llama-bench llama-quantize test-backend-ops
