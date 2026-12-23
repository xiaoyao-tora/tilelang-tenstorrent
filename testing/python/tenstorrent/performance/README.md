# Tenstorrent performance measurements

Run [the benchmark](benchmark.py) from the repository root in the
[hardware environment](../hardware/README.md#environment). Use an idle board
and a fresh Python process for each run. Keep the same board, device ID,
firmware, clock settings and host load for comparisons. Use the same timeout
for both runs. Do not use a simulator or compile-only mode.

```bash
unset TTLANG_COMPILE_ONLY TT_METAL_SIMULATOR TILELANG_DISABLE_CACHE
export TT_DEVICE_ID=0
timeout 15m python -m testing.python.tenstorrent.performance.benchmark \
    --output build/tt-perf/base.json
```

After rebuilding the candidate, compare it with the saved run on that device.

```bash
timeout 15m python -m testing.python.tenstorrent.performance.benchmark \
    --baseline build/tt-perf/base.json --output build/tt-perf/candidate.json
```

Each report needs a new path. A latency regression produces a comparison
report and a nonzero exit status. Incompatible runs, missing hardware,
cache misses on the second TileLang compile, numerical failures and
incomplete measurements fail the run without producing a usable baseline.

## Workloads and numerical checks

| Pair | Work and placement |
| --- | --- |
| TileLang Add and `ttnn.add` | One 32×32 output. TileLang launches on 1×1. TTNN selects its own placement. |
| Delayed and conservative [pipelines](../_support/loop_cases.py) | Two 160×32 outputs for sum and difference. Five iterations starting at −2, three requested stages and a 1×1 grid. The benchmark checks matching physical buffer allocations and distinct program hashes. |

All cases use device-resident tiled FP32 inputs and preallocated interleaved
DRAM outputs. Each pair uses identical inputs and PyTorch references. Small
integers give exact results. Outputs start with NaNs. The first two launches
alternate inputs, and each measured round changes the input again. The
benchmark checks every element after each of the first two launches, after
warmup and after each round. The host-to-device setup and result checks run
outside the timers.

## Timing and interpretation

- `first_compile_ns` measures the first public TileLang compile of each
  program in this process. `cached_compile_ns` times the next call, which
  must return the same compiled kernel object. Both fields are null for
  native TTNN. Neither timer includes input preparation.
- `first_launch` and `second_launch` capture individual calls before
  warmup. The device program cache is enabled. The first call may include
  TT-Metal build and loading. A faster second call alone cannot prove a
  device cache hit.
- Each sample records host wall time through the call's return and through
  the following `ttnn.synchronize_device`. Their difference measures the
  remaining host synchronization time. The synchronized latency includes
  adapter, dispatch and device work. Measuring individual NoC waits, compute
  overlap or device-only latency requires a separate device trace.
- Defaults are `--warmup 5 --iterations 20 --repeats 7` with minima of
  1, 3 and 5. Every invocation is synchronized. The order reverses every
  round. Each reported latency is the median of round medians. Output
  throughput divides the number of output elements across all outputs by
  the synchronized latency in seconds. This measures serial invocations.
- `latency_ratios` compares TileLang to native Add and delayed to
  conservative scheduling. Values below one mean lower synchronized latency
  for the numerator.

## Regression rule

The comparison requires matching device IDs, host, architecture, compute
grid, dependencies, runtime settings, data digests, shapes, resources and
sampling protocol. The TileLang version, Git revision when available, and emitted program
hashes are recorded separately and may change between runs. The recorded ID is host-local. Verify the board
identity independently if cards were replaced or renumbered.

The benchmark reconstructs each baseline limit from its raw synchronized
round medians. For their median `m` and median absolute deviation `d`, the
screening threshold is `m + 3 × 1.4826 × d`. If `d` is zero, it uses the
largest round median. Only synchronized steady-state latency is gated.
The rule flags changes for investigation. Confirm them with fresh runs
before drawing conclusions about hardware performance.

Run `python -m pytest -q testing/python/tenstorrent/performance` to test
sampling, numerical rejection and comparisons offline. With both compiler
packages installed, the tests also compile both pipeline policies for
Wormhole B0 and Blackhole and compare the physical resource metadata.

## Wormhole B0 transpose and GEMM

Run the [Wormhole B0 benchmark](wormhole.py) on an idle device from the
repository root. It shares the [device inputs and references](../hardware/wormhole_launches.py)
with the [numerical regressions](../hardware/test_device_wormhole.py).

```bash
unset TTLANG_COMPILE_ONLY TT_METAL_SIMULATOR
timeout 15m python -m testing.python.tenstorrent.performance.wormhole
```

This command prints 16 single-core measurements. FP32 transpose and copy
use 64×96 and 256×384 matrices. BF16 and FP32 GEMM use M×N×K of 32×32×32
and 64×64×128. Each size also compares fused and two-stage BF16 epilogues
with matrix and column bias.

Each case checks its output before warmup and after timing. Ten warmup
calls precede 100 individually synchronized samples with preallocated
tiled DRAM outputs. The two-stage measurement includes both launches and
one final synchronization. The command prints p50 and p95 in microseconds.
Effective throughput at p50 counts one read and one write for copy and
transpose, and 2×M×N×K operations for GEMM. These measurements are separate
from the JSON baseline comparison above.
