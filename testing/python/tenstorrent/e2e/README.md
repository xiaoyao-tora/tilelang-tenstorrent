# Tenstorrent end-to-end numerical tests

Each case compiles a TileLang PrimFunc through TT-Lang, sends inputs to the
device, launches the kernel through TTNN and reads back every output. The
test checks output count, dtype, shape, finite values and agreement with a
PyTorch reference computed from the same inputs. A passing case covers the
specified shape, schedule, precision and tolerances. These tests do not
measure performance. Keep architecture-specific regressions in
[hardware](../hardware/README.md), offline compiler checks in
[codegen](../codegen/) and timing runs in [performance](../performance/README.md).

## Running tests

Use a built TileLang checkout with the pinned TT-Lang and TTNN packages.
Run from the repository root with an available Tenstorrent device or a
configured `TT_METAL_SIMULATOR`. Install `pytest-timeout` to enforce case
timeouts. Use one pytest worker per device.

```bash
unset TTLANG_COMPILE_ONLY
python -m pytest -q -ra testing/python/tenstorrent/e2e
python -m pytest -v testing/python/tenstorrent/e2e/layer_norm
```

The [parent fixtures](../conftest.py) mark these cases as
`tenstorrent_hardware` and skip them if the packages or device are missing.
Check the skip summary when reviewing a run. `TT_DEVICE_ID` selects the
device and defaults to 0. TTNN detects the architecture unless
`TILELANG_TT_ARCH` overrides it.

## Adding a kernel

Follow the [LayerNorm example](layer_norm/) for a new kernel or add a row
to an existing test's `pytest.mark.parametrize` for a new configuration.

```text
e2e/
├── comm/
│   └── runner.py
├── conftest.py
└── layer_norm/
    ├── kernel.py
    └── test_e2e_layer_norm.py
```

- `<kernel>/kernel.py` defines a `make_<kernel>` factory with no pytest or
  device setup. If the implementation already exists unchanged in
  [workloads](../workloads/) or [examples](../../../../examples/tenstorrent/),
  re-export the factory here to keep a single source of truth.
- `<kernel>/test_e2e_<kernel>.py` owns the cases, input ranges, reference and
  tolerances. Use the unique file name for pytest discovery across suites.
  Import the factory through its full package path.
- `conftest.py` provides `rand` with a fresh seeded generator for each case
  and `check_kernel` with the shared device and architecture.
- [`comm/runner.py`](comm/runner.py) handles compilation, launch and numerical
  checks using [hardware utilities](../hardware/utils.py). Pass a tuple of
  references in output order for a multi-output kernel. Set `output_dtype`
  explicitly for outputs other than BF16.

## Precision and coverage

The [compiler workload registry](../workloads/registry.py) tracks lowering
coverage separately. The following differences matter when interpreting
these device results.

- RMSNorm and LayerNorm convert BF16 inputs to FP32 buffers before computing
  statistics and cast the final result back to BF16.
- Softmax and the paired broadcast reductions use BF16 fragments. The GEMM
  epilogues, K-block accumulation, fused MLP and QKV projections also use BF16
  accumulator fragments. These cases do not establish full-K FP32 accumulation
  or a particular hardware DST width.
- The FP32 transpose processes a 64 × 96 matrix both as a whole block and
  in 64 × 32 strips. Both transpose-plus-one results must match exactly.
  BF16 uses a whole block with a rounding tolerance.
- [All-Gather](all_gather/) broadcasts each core's shard to the entire row
  and writes it into the corresponding columns of every output replica.
  The tests require exact agreement for BF16 and FP32 on two and four cores.
  [Linear with All-Gather](linear_all_gather/) uses the same schedule after
  a local GEMM and checks every replica against a full PyTorch matrix product.
- [Sum All-Reduce](all_reduce/) broadcasts each contribution to the row,
  including the sender, and sums all contributions locally. The inputs are
  multiples of 1/64 so the two- and four-core sums are exactly representable
  in BF16 and FP32. [Linear with All-Reduce](linear_all_reduce/) partitions
  the K dimension across cores and compares every replica with a full,
  unpartitioned PyTorch matrix product.

These examples exercise explicit broadcasts. The [collective programs](../_support/collective_cases.py)
call `T.comm.all_gather` and `T.comm.all_reduce` directly with shared buffers.
The [hardware tests](../hardware/test_collectives.py) check those results on
each participating core when a device or simulator is available.
