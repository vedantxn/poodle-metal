#!/bin/bash
set -eu
cd "$(dirname "$0")/../build-metal"
c++ -std=c++17 -O3 -I../ggml/include ../poodle/kernels.cpp \
    ggml/src/libggml.a ggml/src/libggml-cpu.a ggml/src/ggml-blas/libggml-blas.a \
    ggml/src/ggml-metal/libggml-metal.a ggml/src/libggml-base.a \
    -framework Accelerate -framework Foundation -framework Metal -framework MetalKit \
    -o bin/poodle-kernels
if [[ "$*" != "--build-only" ]]; then
    for v in 0 1; do
        POODLE_VERIFY="$v" bin/poodle-kernels "$MODEL" > "../.lab/kernels-$v.csv" || {
            rc=$?
            if [[ "$v" == 0 && "$rc" == 1 ]]; then
                echo "Stock reference exceeded the numerical tolerance. Inspect kernels-0.csv." >&2
            else
                exit "$rc"
            fi
        }
    done
fi
