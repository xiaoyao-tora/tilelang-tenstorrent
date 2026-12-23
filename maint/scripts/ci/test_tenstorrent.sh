#!/usr/bin/env bash
set -euo pipefail

export TTLANG_COMPILE_ONLY=1
# Missing bindings would silently skip real TTL codegen tests.
python -c 'from tilelang.tenstorrent.ttl_codegen.bindings import load_bindings; load_bindings()'

suite=testing/python/tenstorrent
python -m pytest -q -ra --junitxml=build/tenstorrent.xml "$suite" \
    --ignore="$suite/hardware" --ignore="$suite/e2e" --ignore="$suite/e_to_e"
