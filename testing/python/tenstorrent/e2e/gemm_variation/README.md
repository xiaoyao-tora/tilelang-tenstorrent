# Automatic streaming GEMM

The [balanced GEMM](kernel.py) divides the output evenly across a rectangular
grid. Each core clears its own fragment, consumes all K panels and exports
one result before moving to the next independent output block. Both
`endpoint` and `row_col` use the same compute policy.

```python
from testing.python.tenstorrent.e2e.gemm_variation.kernel import make_balanced_gemm

small = make_balanced_gemm(256, 768, 256, bm=64, bn=128)
large = make_balanced_gemm(384, 576, 256, bm=96, bn=96)
mixed = make_balanced_gemm(256, 576, 256, bm=64, bn=96, accum_dtype="float32")
```

These examples each use 2 × 2 cores, six blocks per core and four panels
per output. The compiler selects a schedule for one block at a time.

| Example | Tiles | Accumulation | Selected schedule |
| --- | ---: | --- | --- |
| small | 8 | BF16 | DST resident |
| large | 9 | BF16 | Packer L1 in the output CB |
| mixed | 6 | FP32 | Packer L1 in a private FP32 CB, then convert to BF16 |

The first panel overwrites the L1 block and subsequent panels accumulate.
The packer resets before the next output. BF16 arithmetic can change
rounding when a panel product is added to a prior partial sum.
Use FP32 accumulation when partial sums must retain FP32 precision.
An explicit `tt.gemm_accumulation="dst"` still requires a complete block
to fit in DST.

Run the [codegen checks](../../codegen/test_streaming_outputs.py) without a device.
For numerical tests on hardware, run the following from the checkout.

```bash
unset TTLANG_COMPILE_ONLY
python -m pytest -q testing/python/tenstorrent/e2e/gemm_variation
```

Set `TILELANG_TT_RUN_EXPERIMENTAL_SUMMA=1` to include the 10240 × 13312
output with K = 8192. The 256 × 256 and 256 × 128 block sizes use 4 × 8
and 8 × 8 cores respectively, each computing 5 × 13 outputs.
