#!/usr/bin/env bash
set -euo pipefail

cmake -S . -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="$(command -v python)" \
    -DUSE_CUDA=OFF -DUSE_TENSTORRENT=ON
cmake --build build --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
