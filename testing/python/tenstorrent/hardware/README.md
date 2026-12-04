# TileLang Tenstorrent hardware tests

These tests execute the public TileLang TTNN path on a Tenstorrent device:

```text
TileLang frontend -> Device Lower -> TTL Codegen -> TT-Lang -> ttnn.generic_op
```

These tests require the pinned TT-Lang/TTNN environment and a device or a
configured `TT_METAL_SIMULATOR`. Pytest skips these cases when the required
environment is unavailable.

## Recorded hardware results

A Wormhole B0 run passed all 13 cases, including the opt-in 2x2 BF16 SUMMA case.

| Coverage | Passed cases |
| --- | ---: |
| TTNN tensor round-trip through DRAM and L1 | 2 |
| BF16 and FP32 Add with automatic and preallocated outputs | 4 |
| BF16 and FP32 Sum and Max reductions | 4 |
| FP32 elementwise chain | 1 |
| Repeated launch with a reused kernel and output tensor | 1 |
| Experimental 2x2 BF16 SUMMA | 1 |

The suite checks launch, numerical correctness, and completion for these
cases. Blackhole silicon validation and performance measurements are pending.
Required full-K FP32 matmul and dynamic DFB family selection remain capability
gates.

## Environment

Use the pinned local environment and ensure TT-Metal device nodes and hugepages
are available:

```bash
source /home/xiaoyao/.venvs/ttlang-4ca4b89/bin/activate
unset TTLANG_COMPILE_ONLY
```

Optional settings:

```bash
export TT_DEVICE_ID=0
export TILELANG_TT_ARCH=wormhole_b0  # otherwise detected through TTNN
```

Install `pytest-timeout` on a hardware host so the timeout markers can interrupt
device deadlocks.

## Run

Run the 12 default cases, covering TTNN tensor transfers, single-core
correctness, and repeated launches:

```bash
python -m pytest -v testing/python/tenstorrent/hardware \
  --timeout-method=thread
```

Set `TILELANG_TT_RUN_EXPERIMENTAL_SUMMA=1` to run the experimental multi-core
SUMMA case. The test uses a subprocess so that a native compiler or device
failure can be reported by pytest:

```bash
TILELANG_TT_RUN_EXPERIMENTAL_SUMMA=1 \
python -m pytest -v \
  testing/python/tenstorrent/hardware/test_multicore_summa.py \
  --timeout-method=thread
```
