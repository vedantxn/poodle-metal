#!/bin/bash
set -eu
cd "$(dirname "$0")/../build-metal"
c++ -std=c++17 -O3 -I../include -I../ggml/include -I../vendor ../poodle/tree.cpp \
    src/libllama.a ggml/src/libggml.a ggml/src/libggml-cpu.a ggml/src/ggml-blas/libggml-blas.a \
    ggml/src/ggml-metal/libggml-metal.a ggml/src/libggml-base.a \
    -framework Accelerate -framework Foundation -framework Metal -framework MetalKit \
    -o bin/poodle-tree
