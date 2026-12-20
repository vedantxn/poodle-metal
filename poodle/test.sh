#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
python poodle/test.py
c++ -std=c++17 -Icommon -Iinclude -Isrc -Iggml/include -Ivendor poodle/test_policy.cpp -o build-metal/bin/test-poodle-policy
build-metal/bin/test-poodle-policy
c++ -std=c++17 -Icommon -Iinclude -Isrc -Iggml/include -Ivendor poodle/test_edit.cpp -o build-metal/bin/test-poodle-edit
build-metal/bin/test-poodle-edit
c++ -std=c++17 -Icommon -Iinclude -Isrc -Iggml/include -Ivendor poodle/test_forms.cpp -o build-metal/bin/test-poodle-forms
build-metal/bin/test-poodle-forms
c++ -std=c++17 -Icommon -Ivendor poodle/test_fields.cpp -o build-metal/bin/test-poodle-fields
build-metal/bin/test-poodle-fields
cd build-metal
c++ -std=c++17 -O2 -I../ggml/include ../poodle/test_projection.cpp \
    ggml/src/libggml.a ggml/src/libggml-cpu.a ggml/src/ggml-blas/libggml-blas.a \
    ggml/src/ggml-metal/libggml-metal.a ggml/src/libggml-base.a \
    -framework Accelerate -framework Foundation -framework Metal -framework MetalKit \
    -o bin/test-poodle-projection
bin/test-poodle-projection
echo "Native policy, projection and ID remapping passed."
