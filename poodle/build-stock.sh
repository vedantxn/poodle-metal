#!/bin/bash
# Build the unmodified reference from the pinned git object, without switching branches.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
upstream=3e09b6332076c062356d4fd3201247cb2d2b8d7d
src="$PWD/.lab/upstream-$upstream"
mkdir -p .lab
if [[ ! -d "$src" ]]; then
    mkdir "$src"
    git archive "$upstream" | tar -x -C "$src"
fi
cmake -S "$src" -B .lab/build-stock -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_WEBUI=OFF \
    -DLLAMA_BUILD_UI=OFF -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF
cmake --build .lab/build-stock --parallel 6 --target llama-server
cp .lab/build-stock/bin/llama-server .lab/stock
