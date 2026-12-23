# Tenstorrent tests

Tenstorrent-specific tests are grouped by compiler and execution boundary:

- `frontend/`: DSL construction, TIRX capture, allocation metadata, topology,
  transfers, and collectives.
- `lower/`: Tenstorrent pass-pipeline, structured fallback, shared-grid
  formation, compute, accumulator, and composition tests.
- `device_ir/`: Device IR schema, verification, compaction, resource, and
  lifetime tests.
- `semantics/`: CPU logical reference models and comparisons against NumPy
  and PyTorch. Hardware execution is covered separately.
- `backend/`: target registration, capabilities, and lazy backend imports.
- `codegen/`: TTL emission and optional TT-Lang boundary tests.
- [`e2e/`](e2e/README.md) runs general numerical tests through TTNN. Each
  kernel uses the common runner to compare every output with PyTorch.
- [`hardware/`](hardware/README.md) covers device-specific regressions, runtime
  behavior and workload validation, including the [Wormhole B0 transpose and
  GEMM regressions](hardware/test_device_wormhole.py).
  The [recorded Wormhole B0 runs](hardware/README.md#recorded-hardware-results)
  include 26 original SUMMA cases and 110 DST cases. See the hardware README
  for newer cases awaiting device validation.
- [`performance/`](performance/README.md) provides opt-in device benchmarks
  and offline tests of their measurement protocols.
- `workloads/`: the first-class kernel corpus shared by compiler-stage tests.
  Its registry records stable variants, capability tags, required stages, and
  architectures; workload modules contain no pytest assertions or generated IR.
- `_support/`: reusable non-test modules. It currently contains the shared
  Device IR mutation/traversal helpers, round-trip validation, NumPy interpreters and
  shared PyTorch reference cases. Modules in this directory must not use the `test_` prefix.

Superseded Device IR, PipeNet, and versioned TTL-emitter tests are removed from
active collection; Git history remains their archive. Environment-gated tests
must correspond to a compiler or hardware path that is still supported.

Run the dedicated suite from the repository root:

```bash
python -m pytest -q testing/python/tenstorrent
```

Run the complete frontend-to-Device-IR workload matrix with:

```bash
python -m pytest -q \
  testing/python/tenstorrent/lower/test_tilelang_tenstorrent_workload_corpus.py
```

Run both offline compilation stages and save the package versions, source
locations and per-architecture results to a JUnit report.

```bash
python -m pytest -q -rs --junitxml=build/tenstorrent-compilation.xml \
  testing/python/tenstorrent/codegen/test_tilelang_tenstorrent_workload_compilation.py
```

The [workload matrix](workloads/README.md#validation-boundaries) includes
supported cases and known compiler limitations. All public JIT cases use
compile-only mode with the TileLang cache disabled for the duration of each
test. They require TTNN and the pinned TT-Lang compiler, without a device.

Changes to native Tenstorrent passes must be rebuilt before running the suite.
Passing frontend, Lower, Device IR, or CPU reference tests does not establish
TTL compilation, TTNN execution, device numerical correctness, or performance.
