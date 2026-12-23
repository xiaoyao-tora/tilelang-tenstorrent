# TileLang Tenstorrent hardware tests

These tests execute the public TileLang TTNN path on a Tenstorrent device:

```text
TileLang frontend -> Device Lower -> TTL Codegen -> TT-Lang -> ttnn.generic_op
```

These tests require the pinned TT-Lang/TTNN environment and a device or a
configured `TT_METAL_SIMULATOR`. Pytest skips these cases when the required
environment is unavailable.

## Recorded hardware results

Previous Wormhole B0 runs covered the cases in the table below. The shared
GEMM tests, eight full-K GEMM workloads, revised repeated launches, six
reduction workloads, 14 collective cases, seven loop cases, two runtime cases
and six communication and attention cases still await device validation.

| Coverage | Passed cases |
| --- | ---: |
| TTNN tensor round-trip through DRAM and L1 | 2 |
| BF16 and FP32 Add with automatic and preallocated outputs | 4 |
| BF16 and FP32 Sum and Max reductions | 4 |
| FP32 elementwise chain | 1 |
| Repeated launch with a reused kernel and output tensor | 1 |
| Original BF16 SUMMA across 13 shapes and two schedules | 26 |
| DST SUMMA, rounding and input precision | 92 |
| DST GEMM with B-first loads and broadcasts | 18 |

The suite checks launch, numerical correctness, and completion for these
cases. Blackhole silicon validation is pending.
The compiler now selects DST accumulation for verified full-K GEMM blocks
and pipelined K reductions, including the tensor-parallel linear workloads.
Guarded DFB selection is supported for balanced loads, receives and AllGather copies.

## Environment

Use the [pinned environment](../../../../README.md#tenstorrent-development-installation)
with TTNN 0.77.0 and SFPI 7.69.0. If the host previously used TTNN 0.75.0,
refresh SFPI as described in the installation guide. Ensure TT-Metal device
nodes and hugepages are available.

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

[Reduction workload tests](test_reduction_workloads.py) check both broadcast
outputs at two grid sizes, mixed and all-FP32 LayerNorm, RMSNorm over
several input scales and stable Softmax with large logits. They share
the same inputs and independent PyTorch references as the CPU Device IR
tests. Report each target separately, including any row reduction precision
warnings or numerical failures.

[Full-K GEMM tests](test_gemm_workloads.py) run eight registered workloads.
Each uses NaN-filled outputs and a 120-second timeout. The bias, projection
residual and SiLU cases cancel a product of magnitude 512 so a premature BF16
conversion would erase the smaller contribution from the second K tile.
The four pipelined K blocks contribute 512, 1, −512 and 3/512. Full FP32
accumulation followed by a single BF16 conversion yields 1 + 1/128. Rounding
after each update yields only 3/512. Both tensor-parallel cases compare every
rank against the sum or ordered column concatenation of the FP32 products.
On Wormhole even HiFi4 with FP32 DST can lose small terms within one
matrix instruction. The full-K linear workloads partition finite weights
at 1/256 of each column's peak magnitude. They accumulate both parts in
separate FP32 products and add them before communication. This doubles
the contraction work and uses additional shared buffers. It preserves
the exact cancellation witnesses without guaranteeing IEEE FP32 accuracy
for arbitrary inputs.

Five GEMM cases require exact equality. SiLU uses provisional relative and
absolute tolerances of 0.02 and 0.002. The RMSNorm cases use seed 23 and
preserve the BF16 intermediate buffers in the PyTorch reference. Check all
three Q/K/V outputs at relative and absolute tolerances of 0.02, and the
squared-ReLU MLP with residual at 0.03 relative and 0.05 absolute. Record
measured errors and any precision warnings separately for each target.

[Collective tests](test_collectives.py) check every output rank and round
against a PyTorch reference. They cover row, column and full-grid groups,
both gather axes, multi-tile contributions and sum, max and min AllReduce.
The inputs are small finite integers with exactly representable partial sums.
The standard cases start with NaN-filled outputs. Six more cases use
automatically allocated outputs with 16×32, 32×16 and 8×32 tiles for two
rounds of AllGather or AllReduce. Each case has a 120-second timeout.
Run with pytest-timeout enabled and record timeouts separately from mismatches.

[Loop tests](test_loops.py) compare both outputs of a five-iteration,
three-stage pipeline under each wait policy. The shared-state cases
check each update and the last result after the loop with one and two
blocks. A nested fragment case sums six distinct input tiles.

Two additional loop cases check signed page selection and conversion of
the loop index to an FP32 tile. The serial loop starts at 1 and the
three-stage pipeline starts at −1. Each stores five separate output tiles.
Distinct row and column values identify the pages selected by
`(2 - k) % 3` and `(k - 2) // 3 + 1` before adding `float(k)`.
Two long-loop cases check every output for 65 iterations starting at −33
with BF16 or FP32 indices. All nine cases use exact integer references,
NaN-filled outputs and a 120-second timeout. Transfer overlap requires
separate measurement.

[Boundary-page tests](test_device_tile_tails.py) use 33×45 inputs padded
with 19 to detect accidental reads from inactive lanes. Both BF16 and FP32
cover addition, column sum, row maximum with all-negative inputs, and
a 33×45 by 45×37 GEMM. The tests repeat the reductions and GEMM with
computed inputs. Summing the exponential of a row of zeros must give 45
even though the physical row includes 64 lanes. A separate FP32 shared
softmax uses NaN padding and checks all 33×45 visible outputs.

[Program cache](test_program_cache.py) checks that new Tensor addresses
reuse a TT-Metal program and a dtype change creates a new entry. The
[concurrent Pipe test](test_runtime_lifetime.py) submits eight distinct
AllReduce inputs from four threads after an invalid invocation. These
checks require device execution even when offline compilation succeeds.

[Communication and attention tests](test_communication.py) exercise two
independent transfers with identical endpoints, a single transfer and
orthogonal broadcasts over one and three iterations. These four tests
expect exact results. Both FlashAttention variants use a dense FP32 softmax
reference computed from the same BF16 inputs at seed 17. The all-BF16
case uses a head dimension of 32. The mixed case uses a head dimension of
64, FP32 GEMM accumulators and FP32 online state. On its fourth query the
two halves of the dot product contribute 512 ± 1 and −512. Premature BF16
rounding would turn both scores into zero before scaling. Both cases use
provisional tolerances of 0.02 absolute and 0.03 relative. Record the measured
errors and row reduction fallback warnings separately for each architecture.

The 17 [Wormhole B0 regressions](test_device_wormhole.py) cover exact FP32
transpose and copy, BF16 and FP32 GEMM, a scaled FP32 fragment across one,
two or four cores, and fused versus two-stage BF16 bias addition. The
standalone BF16 GEMM accumulates in FP32 and rounds once to BF16, matching
the reference. The two-stage epilogue uses this same rounded product before
scaling. Native BF16 destination selection remains covered separately. The
[offline checks](../codegen/test_wormhole_regressions.py) verify DST width
and the FP32 buffer that holds the full-K product for the epilogue.
Run the [timings](../performance/README.md#wormhole-b0-transpose-and-gemm)
separately. Device results for these regressions are pending.

Pytest collects 296 cases in this directory. The default run includes
140 general cases and the 17 regressions on Wormhole B0. Other architectures
skip those 17. The three endurance checks and the 26 and 110 cases in
the two SUMMA suites are opt-in. The separate [general numerical
suite](../e2e/README.md) shares the `tenstorrent_hardware` marker.

```bash
python -m pytest -v testing/python/tenstorrent/hardware \
  --timeout-method=thread
```

The repeated launch tests compile once and run four additions with expected
values 11, 14, 17, and 20. One test reuses a single output address and the
other alternates two preallocated outputs. Both check object identity,
address stability, and the result of every launch.

Set `TILELANG_TT_RUN_EXPERIMENTAL_SUMMA=1` to run the original multi-core
SUMMA suite. The test uses a subprocess so that a native compiler or device
failure can be reported by pytest:

```bash
TILELANG_TT_RUN_EXPERIMENTAL_SUMMA=1 \
python -m pytest -v \
  testing/python/tenstorrent/hardware/test_multicore_summa.py \
  --timeout-method=thread
```

### SUMMA data movement schedules

The opt-in SUMMA test runs 13 shape/grid configurations with both `endpoint` and `row_col`. Select a schedule with
`-k endpoint` or `-k row_col`. Both passed the 64³ BF16 numerical test on
Wormhole B0 with TT-Lang `4ca4b89d` and TT-Metal `ea042c4a`.

The initial loopback implementation at commit `31d2a761` produced the following results.

| BF16 GEMM | Core grid | Endpoint cycles | Row/col cycles | Cycle reduction |
| --- | --- | ---: | ---: | ---: |
| 128³ | 2×2 | 11,229 | 8,862 | 21.1% |
| 256³ | 4×4 | 20,329.5 | 14,587 | 28.2% |

Both runs used 64×64×64 blocks, BF16 accumulation, interleaved DRAM inputs
and a preallocated output. Each schedule ran 12 synchronized launches with
`TT_METAL_DEVICE_PROFILER=1`. The table gives the median over the last ten
launches, measured from the earliest kernel start to the latest kernel end
across participating cores in the device profiler CSV. The output correlation
with the BF16-rounded PyTorch FP32 reference exceeded 0.9999 in each run.

### Local panel reuse on Wormhole B0

All 26 numerical tests passed. Each test compares the complete device result
against PyTorch and checks the relative norm error on every core's output block.
The table compares fresh runs of endpoint and row/column loopback at
`31d2a761` against row/column with local reuse. Shapes are M × N × K,
grids are columns × rows. The final column gives the percentage of loopback cycles saved.
Each run used device-resident BF16 inputs (seed 29), BF16 accumulation and a
preallocated output. For each of 12 synchronized launches, group device kernel
zone timestamps by run host ID. Subtract the earliest start from the latest
end across all participating BRISC, NCRISC and TRISC threads. Discard the
first two launches and take the median of the remaining ten spans. The
single-core case has no broadcast and serves as a control.

| Shape | Grid | Endpoint | Row/col loopback | Row/col local | Reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| 64×64×64 | 2×2 | 7764.5 | 5556 | 4754.5 | 14.4% |
| 32×32×96 | 1×1 | 5524.5 | 5478 | 5490.5 | -0.2% |
| 32×256×160 | 4×1 | 10476.5 | 11050.5 | 10501 | 5.0% |
| 256×32×160 | 1×4 | 11335.5 | 9989 | 9854.5 | 1.3% |
| 64×96×32 | 3×2 | 5171.5 | 4188.5 | 3676 | 12.2% |
| 64×320×192 | 5×2 | 13773 | 11028.5 | 9514.5 | 13.7% |
| 320×64×192 | 2×5 | 13126 | 9393.5 | 8758.5 | 6.8% |
| 128×128×128 | 2×2 | 11244.5 | 8860.5 | 8325 | 6.0% |
| 128×128×128 | 4×2 | 9614 | 6875.5 | 6385 | 7.1% |
| 128×128×128 | 2×4 | 9733 | 7754 | 7407 | 4.5% |
| 256×256×256 | 4×4 | 20225 | 14565.5 | 14270.5 | 2.0% |
| 96×192×1024 | 3×3 | 53153 | 35420 | 32817.5 | 7.3% |
| 512×512×256 | 8×8 | 40306.5 | 23735.5 | 23454 | 1.2% |

[Per-launch cycles, block sizes, stage counts and numerical correlations](summa_wormhole_cycles.csv)

### DST-resident SUMMA

Run the DST suite with the pinned TT-Lang and TTNN environment and the
checkout on `PYTHONPATH`.

```bash
TILELANG_TT_RUN_EXPERIMENTAL_SUMMA=1 python -m pytest -q -s \
  testing/python/tenstorrent/hardware/test_summa_dst.py
```

The suite covers the 13 shapes above, a 32-stage reduction, the eight-tile
BF16 boundary, two input-precision probes, and adversarial rounding checks.
The B-first cases cover single-core and multicore GEMMs on square and
rectangular matrices. The square inputs distinguish `A @ B` from `B @ A`.
Each case launches twice into separate outputs initialized with NaNs.
Both outputs must be finite and match exactly, so skipped writes remain
detectable even when the expected value is zero. The TTNN adapter manages
its owned PipeNet allocations. Lines beginning with `DST_METRICS` contain the full
matrix PCC, one relative L2 error per core, and maximum absolute error.
See [SUMMA measurements](../../../../benchmark/tenstorrent/summa_dst.md)
for the results and profiler workflow.

## Acceptance report and long runs

Run one board at a time with pytest-timeout installed. Choose a fresh
directory per run. The architecture override must match both TTNN and the
opened physical device. A simulator is recorded separately.

```bash
unset TTLANG_COMPILE_ONLY
export TILELANG_TT_HARDWARE_REPORT=build/tt-validation/run.json
export TILELANG_TT_ENDURANCE_DIR=build/tt-validation/endurance
export TILELANG_TT_ENDURANCE_ROUNDS=104
python -m pytest -v -rs testing/python/tenstorrent/hardware --timeout-method=thread
```

The [endurance cases](test_endurance.py) run AllGather, sum AllReduce and
a two-block state update. Each case reuses its output and checks every
launch. Set between 1 and 10000 rounds. A run of 104 exercises both input
offset wraparounds. Each case has a 300-second timeout. Without a round
count these three cases are skipped.

The optional [JSON report](report.py) records the checkout revision, compiler
builds, target, case status and elapsed time. For measured cases it records
program and Tensor metadata and numerical comparisons. Null seeds identify
deterministic inputs and omitted tolerances use PyTorch defaults. The
per-case endurance files retain the last checked round. Preserve the pytest
log and process exit code alongside the report. An abrupt termination leaves
a running case and no final exit code. Use the log to distinguish a timeout
from a crash. Missing devices produce skips with no observed target. Check
the results even if pytest exits successfully.

For timing and regression thresholds use the separate
[hardware benchmark](../performance/README.md) on an idle board.

## Numeric alignment checks

`test_numeric_tiles.py` checks exact integer sums and 0/1 comparison masks
with automatic and supplied outputs. It also tests UINT8 copies, same-format
BFP4_B and BFP8_B transfers, and direct FP32 unpacking against the values
read back from the quantized input. Small tile tests cover addition with
four physical shapes and BF16/FP32 transpose with 16×16, 16×32 and
32×16 tiles. Both rectangular orientations test preserving and swapping
the tile dimensions. Shared GEMM combines 16×32, 32×16 and 16×16 tiles with both
RHS orientations. Reduction tests check the logical row or column and
one-dimensional output order, including 8×32, 16×32 and 32×16 row
reductions. Two 8×32 mixed-precision tests add three BF16 contributions
per row, 4096, a small positive integer and −4096. They check that the
result is FP32 and preserves that integer for both a column and a vector
output. Five 16×32 layout tests exercise serial and pipelined panels,
per-core guards, a value fed back over three iterations, and an inter-core
transfer between two transposes. They use exact FP32 integer references.
The compact copy reads two overlapping
UINT8 windows from L1 and writes to DRAM. The full-K GEMM checks cover an
automatically split 96×96 output and a 160×160 output with transposed RHS.
They verify cancellation and placement across subblock boundaries.
The serial GEMM tests check for premature rounding. Their outputs must
contain ones in both BF16 and FP32. Four Packer L1 tests cover 96×96
outputs across three streamed K stages. Each launches the same kernel
twice with opposite signs to check for stale partial sums. They await
device validation. These cases use the same device gate as the rest of this suite. Offline compilation does not count
as a hardware result.
