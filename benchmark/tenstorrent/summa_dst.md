# SUMMA with resident DST on Wormhole B0

The numbers below are historical. Eligible small BF16 reductions now
select DST by default. The benchmark disables automatic streaming selection
only for its CB controls and checks for a reload in the resulting TRISC.

On device 0, row/column DST had the lowest median cycle count in all 12 BF16
cases. Its median reduction across cases was **19.2%** against row/column
CB and **4.1%** against TT-Lang balanced. The latter comparison includes
differences in the data movement code. TT-Lang balanced used Packer L1 and
had lower worst-core relative L2 error in 11 of the 12 cases.

The [measurement table](summa_dst_wormhole.csv) has all 108 combinations of
shape, schedule and precision. It includes the median, quartiles, range,
per-RISC median duration, physical CB count, PCC, worst-core relative L2
error, maximum absolute error and repeated-output check.

## BF16 median device cycles

Each core owns one output block. Shapes are M × N × K and grids are columns × rows.
The last column is the fraction of row/column CB cycles saved by row/column DST.

| Shape | Grid | Endpoint CB | Row/col CB | Balanced | Endpoint DST | Row/col DST | Saved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64×64×64 | 2×2 | 7,720.5 | 4,772.5 | 3,428.5 | 6,435.5 | 3,304.5 | 30.8% |
| 64×96×32 | 3×2 | 5,143.5 | 3,679 | 2,501 | 3,830.5 | 2,368.5 | 35.6% |
| 64×320×192 | 5×2 | 13,850 | 9,516.5 | 8,449.5 | 12,187 | 7,830 | 17.7% |
| 320×64×192 | 2×5 | 13,140.5 | 8,759.5 | 7,726 | 11,550.5 | 7,210.5 | 17.7% |
| 128×128×128 | 2×2 | 11,276.5 | 8,310.5 | 5,816.5 | 9,074.5 | 5,590 | 32.7% |
| 128×128×128 | 4×2 | 9,640 | 6,411.5 | 5,054 | 8,098.5 | 4,861.5 | 24.2% |
| 128×128×128 | 2×4 | 9,735.5 | 7,398 | 6,084 | 8,194.5 | 5,817 | 21.4% |
| 256×256×256 | 4×4 | 20,332 | 14,278 | 11,754.5 | 18,093 | 11,504.5 | 19.4% |
| 96×192×1024 | 3×3 | 53,160.5 | 33,107.5 | 32,354 | 51,495.5 | 31,372.5 | 5.2% |
| 512×512×256 | 8×8 | 40,318 | 23,385 | 20,846 | 37,863.5 | 18,945 | 19.0% |
| 256×256×1024 | 4×4 | 62,474.5 | 40,805 | 34,327 | 59,945 | 33,525.5 | 17.8% |
| 512×512×1024 | 8×8 | 87,358.5 | 44,998 | 43,285 | 85,056.5 | 40,224.5 | 10.6% |

For the 256³ case with 64³ blocks, changing the row/column accumulator
reduced physical CBs from five to three and removed all 12 static
`copy_tile` call sites. The generated compute kernel reserves four output
tiles and acquires DST once. Each of four stages waits on both panels,
multiplies two K tiles, then pops both panels. A single
`pack_tile_block` writes all four output slots after the final stage.
Endpoint uses two extra CBs for the source loopbacks.

Row/column DST measured 11,504.5 cycles (Q1–Q3, 11,384.75–11,634) versus
14,278 (14,235.75–14,350) for row/column CB. TT-Lang balanced measured
11,754.5 (11,615.5–12,022.25). The quartiles for the two fastest
implementations overlap. The data describes this device and run.

## FP32 accumulation

Both variants below hold FP32 DST over the entire K reduction. Mixed precision
uses BF16 inputs and output. The FP32 version uses FP32 inputs and output.
Only schedules with a verified full-K FP32 destination were compared.

| Shape | Grid | Mixed endpoint | Mixed row/col | FP32 endpoint | FP32 row/col |
| --- | --- | ---: | ---: | ---: | ---: |
| 64×64×64 | 2×2 | 6,421.5 | 3,321 | 7,299 | 3,935.5 |
| 64×96×32 | 3×2 | 3,813 | 2,390 | 4,409 | 2,829 |
| 64×320×192 | 5×2 | 12,215.5 | 7,957.5 | 18,061.5 | 11,773 |
| 320×64×192 | 2×5 | 11,565 | 7,221 | 15,967.5 | 10,333 |
| 128×128×128 | 2×2 | 9,087 | 5,589 | 12,800 | 8,131.5 |
| 128×128×128 | 4×2 | 8,080.5 | 4,844 | 11,293.5 | 6,886 |
| 128×128×128 | 2×4 | 8,189.5 | 5,815.5 | 10,862 | 8,285 |
| 256×256×256 | 4×4 | 18,127 | 11,503 | 28,686 | 17,269.5 |
| 96×192×1024 | 3×3 | 51,484.5 | 31,212.5 | 67,919.5 | 44,176 |
| 512×512×256 | 8×8 | 37,866 | 18,836.5 | 58,035 | 26,916.5 |
| 256×256×1024 | 4×4 | 59,884.5 | 33,580.5 | 92,192 | 48,671 |
| 512×512×1024 | 8×8 | 85,048.5 | 40,240.5 | 148,824.5 | 71,145.5 |

## Numerical checks

The [device suite](../../testing/python/tenstorrent/hardware/test_summa_dst.py)
passed all 92 tests. The 86 random cases cover both schedules, the 13
original shapes, a 32-stage 128×128×2048 reduction and an eight-tile
BF16 output block. Each repeated launch produced identical results.
The reference used PyTorch FP32 matmul on the actual input values.
PCC spans the full matrix. Relative L2 is the error norm divided by
the reference norm within each core's output block.

| Precision | Cases | Lowest PCC | Largest core relative L2 | Maximum absolute error |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 30 | 0.99961924 | 0.039592 | 0.764595 |
| Mixed | 28 | 0.99999854 | 0.001771 | 0.032171 |
| FP32 | 28 | 0.99999989 | 0.001082 | 0.017612 |

The largest BF16 error occurred at K = 2048, close to the 0.04 per-core
test limit. For the 256³ case the worst relative L2 was 0.009392 with
BF16 DST, 0.005658 with balanced and 0.001720 with mixed DST.

Four tests added fourteen unit increments to 1,024 in separate stages,
then subtracted 1,024 on half the columns. Both schedules returned
1,038 and 14 with FP32 output, and 1,040 and 14 after final BF16 conversion.
A reference that rounded to BF16 after each stage returned 1,024 and zero.

Two identity-product probes varied one input at a time with values
`1 + 2**(-i)` for i from 1 to 23. Under HiFi4, the last observed nonzero
increment was 2⁻¹⁰ for the left operand and 2⁻⁹ for the right. Smaller
increments disappeared. This bounds the measured input behavior around
one on this device. FP32 accumulation does not guarantee IEEE FP32
multiplication of arbitrary operands.

## Regression results

At measurement time on `0bf2b11a`, all 95 focused compiler tests passed. The full Tenstorrent host suite
reported 1,582 passes, 130 hardware skips, two expected failures and nine
failures in `test_tilelang_tenstorrent_tensor_layout.py`. The same nine
cases failed with the baseline native library. The layout tests came from a separate development branch and are absent from the SUMMA-only change against `30a93529`. Separate Wormhole runs
passed the 12 default hardware cases, 26 original SUMMA cases and 92 DST
cases. The DST suite releases each program's cached PipeNet allocations
after the second launch to keep the test process within the device L1 budget.

## Reproduction

Measured on 2026-12-21 with TileLang `0bf2b11a` based on `ea22841c`,
TT-Lang `4ca4b89d`, TT-Metal `ea042c4a`, Wormhole B0 at 1,000 MHz,
HiFi4 and double-buffered DST. Blackhole validation covered compilation only.
The benchmark uses the pinned `make_balanced_kernel` with the same grid,
block geometry and BF16 destination policy. All implementations use
seed 29, shared interleaved DRAM inputs and preallocated outputs.
The driver synchronizes each launch, warms each implementation twice,
then rotates and reverses the order for 20 samples per implementation.

Group the device profiler kernel zones by run host ID. Overall cycles span
the earliest start to the latest end across the grid. Each RISC column is
the median of that RISC's longest core duration per launch. Quartiles use
inclusive linear interpolation. Percentage reductions compare medians for
the same case and give each case equal weight.

Run from the worktree in an environment with the pinned TT-Lang compiler,
TTNN, TT-Metal and a free device. Use a fresh output directory per run.

```bash
export PYTHONPATH="$PWD" TT_DEVICE_ID=0 OMP_NUM_THREADS=4
unset TTLANG_COMPILE_ONLY
TILELANG_TT_RUN_EXPERIMENTAL_SUMMA=1 python -m pytest -q -s testing/python/tenstorrent/hardware/test_summa_dst.py
for precision in bf16 mixed fp32; do
  for shape in smoke one-stage wide tall 128-square 128-wide-grid 128-tall-grid \
      256-square long-k large-grid 256-long-k 512-long-k; do
    python benchmark/tenstorrent/summa_dst.py --precision "$precision" --case "$shape" \
      --output "build/summa_dst/profiles/$precision-$shape" || exit 1
  done
done
```

Each output directory holds the three generated C++ kernels per variant,
`config.json`, `result.json`, `cycles.csv` and the raw
`.logs/profile_log_device.csv`. The local archive
`build/summa_dst_wormhole.tar.gz` also contains the numerical test metrics.

## Checking the automatic BF16 schedule

A wheel without Tracy cannot collect device kernel zones. For a
synchronized launch comparison use the sampling helper in
[performance/benchmark.py](../../testing/python/tenstorrent/performance/benchmark.py).
Time the public call and device synchronization together. These times
include host dispatch and should be compared within each row only.

The following check used Wormhole B0 device 0, TT-Lang `4ca4b89d` light,
TTNN 0.77.0 and SFPI 7.69.0. Both kernels used BF16, a 2 × 2 grid,
`row_col`, K = 256 and BK = 64. The one-output case used `make_summa`.
The other rows used [make_balanced_gemm](../../testing/python/tenstorrent/e2e/gemm_variation/kernel.py)
with M = 4 × BM and N = 6 × BN, giving each core six independent outputs.

| Block | Outputs per core | State CB (µs) | Automatic (µs) | Automatic schedule |
| --- | ---: | ---: | ---: | --- |
| 64 × 64 | 1 | 360.3 | 350.5 | DST |
| 64 × 64 | 6 | 864.5 | 821.2 | DST |
| 96 × 96 | 6 | 895.2 | 825.0 | Packer L1 |
| 128 × 128 | 6 | 520.7 | 422.8 | Packer L1 |

For each pair, use the same input tensors and two preallocated outputs.
Compile distinct kernel symbols, disabling `artifact.analyze_dst_gemm` only
for the state-CB control during compilation, as in [summa_dst.py](summa_dst.py).
Verify the selected schedule in the generated compute source. Alternate
the order of the calls, discard six warmups per kernel and report the median
of 40 synchronized samples per kernel. On the sampled inputs the two resident
cases matched the control exactly. Check L1 results against a floating-point
reference because BF16 panel grouping changes rounding.
