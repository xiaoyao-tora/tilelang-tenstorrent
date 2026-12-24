# Tenstorrent frontend contracts

Use `from tilelang.tenstorrent import language as T` for `T.Tiles`,
`T.comm`, and the PipeRef overload of `T.copy`. Communication records are
ordered events: repeated records remain distinct, and a selected PipeRef is
valid only inside its source or destination iteration.

`T.Tiles` retains its logical extents until `CanonicalizeTTElementwise`
captures the complete expression, access maps, broadcast recipes, and effects.
Each body must contain exactly one elementwise assignment; use a separate
`T.Tiles` scope for each additional output or intermediate value.
The annotations are a structural contract; missing scope/kind markers and
storage descriptors containing deleted loop variables are rejected.
The rank-2, 32-by-32 tiled contract is the baseline. Existing supported batch
dimensions remain available. Scalar `T.Parallel` and the default language
dialect retain their existing behavior.

Allocation annotations describe storage, independently of compute metadata.
`tt.dfb_block_count` must be an integer in `[1, 32]`, and `tt.tile_shape`
defaults to `(32, 32)`. Use positive static extents. The [physical tile
table](../../tilelang/tenstorrent/ttl_codegen/README.md#physical-tiles)
lists supported subtile shapes. Native BF16 and FP32 shared operations can
also use [partial boundary pages](../../tilelang/tenstorrent/ttl_codegen/README.md#partial-boundary-pages).
Metadata normalization follows Buffer identity across SBlock allocations
and statement-level allocations produced by `LowerOpaqueBlock`.

## GEMM numerical requirements

An accumulator fragment's dtype describes its required numerical precision.
It does not change the input or output tensor's storage dtype.
`LegalizeTenstorrentTileOps` analyzes the complete GEMM lifetime after region
normalization and structured-dataflow verification. The analysis is internal to
that pass; it does not expose a standalone transform or store a frontend
requirement table. Successful legalization writes explicit accumulator
init/update/materialize operations with the input, accumulation and output dtype
contract needed by program formation.

The fragment contract accepts these input/accumulator/output combinations:

| Input storage | Accumulator | Output storage |
| --- | --- | --- |
| BF16 | BF16 | BF16 |
| BF16 | FP32 | BF16 |
| BF16 | FP32 | FP32 |
| FP32 | FP32 | FP32 |

The supported lifetime uses one dominating `T.clear` or `clear_accum=True`,
followed by updates to the same complete fragment, and one final `T.copy`
after all K updates. This analysis accepts static serial and pipelined K loops.
Ambiguous aliases, conditional lifetimes, intermediate materialization,
ordinary overwrites, and unsupported dtype combinations are diagnosed.
An unrelated FP32 temporary does not create a GEMM precision requirement.

When no verified GEMM plan matches the default strategy, Wormhole B0
can also handle one all-FP32 fragment. This requires one static
`matmul_block` covering each core's full K extent in 32-bit DST.

## DST-resident GEMM

The default `tt.gemm_accumulation` value is `"default"`. Select `"dst"` to
require one destination register acquisition across all K stages.
This option works with either `tt.dm_schedule` setting. The SUMMA factory
exposes both options.

```python
from examples.tenstorrent.summa import make_summa

kernel = make_summa(
    core_m=4, core_n=4, k_stages=4,
    block_m=64, block_n=64, block_k=64,
    input_dtype="bfloat16", accum_dtype="float32",
    dm_schedule="row_col", gemm_accumulation="dst",
)
```

In a custom `@T.prim_func`, set `T.func_attr({"tt.gemm_accumulation": "dst"})`.
Use a full rank-2 fragment. Call `T.clear` before a static `T.serial` or
`T.Pipelined` loop with a positive trip count. Supply two DFB panels and issue one
`T.gemm(a, b, acc, clear_accum=False)` per iteration. After the loop,
copy the complete result to a disjoint output block on each core.
The reduction excludes consumers inside K, transposes, Split-K and dynamic shapes.
After a serial BF16 reduction, same-shape pointwise statements can read the
completed fragment. For example, this computes SiLU with a residual.

```python
for i, j in T.Tiles(out):
    out[i, j] = T.silu(acc[i, j]) + residual[i, j]
```

The compiler keeps the sum in a private one-block BF16 CB until the
last consumer. This costs two bytes per output element per core. Both
resident DST and Packer L1 finish the reduction before ordinary tile
code reads the sum. [More examples](../../testing/python/tenstorrent/e2e/gemm_variation/README.md#bf16-pointwise-consumers)
show multiple statements and side inputs. The default policy leaves
casts, broadcasts and explicit accumulator-to-shared copies on the ordinary
lowering path.

The default policy recognizes the following schedules. For an eligible
BF16 reduction it uses DST for up to eight output tiles per block and
Packer L1 for larger blocks. Compressed or transposed inputs retain the
ordinary matmul route. The same scheduling rule applies to each independent
block in a static serial output loop. Keep the clear, K loop and final copy
together inside that loop. See the [multi-block example](../../testing/python/tenstorrent/e2e/gemm_variation/README.md).

For kernels requiring full-K FP32 accumulation, two schedules are supported.

- A uniform serial or `T.Pipelined` reduction uses DST across K if the
  output fits. Larger blocks use Packer L1 accumulation. Both schedules
  retain the input FIFO depth and wait policy.
- A straight-line, zero-initialized GEMM can feed an epilogue or collective
  if both input blocks cover all K tiles. Each result is packed directly
  from DST into a private FP32 buffer. A program can contain several such
  GEMMs, each with its own complete reduction and result lifetime.

The loop may start below zero. For example, `T.serial(-1, 1)` with
`(k + 1) * 32` selects panels starting at 0 and 32. TTL code generation
requires provably tile-aligned Tensor copy offsets on every iteration.
An offset such as `k * 32 + 16` requires a cross-tile read and is rejected.

On Wormhole B0 and Blackhole a fully resident output block needs
`(block_m // 32) * (block_n // 32)` slots in double-buffered DST.
Each tile is 32 × 32. BF16 accumulation allows eight output tiles.
FP32 accumulation allows four, including when the final output is BF16.
The K panel width determines the inner tile loop and does not consume
additional output slots.

With `"dst"`, exceeding that capacity is an error. With `"default"`, a
larger uniform reduction uses one L1 block across K. For example, a
96 × 96 output has nine tiles. When BF16 inputs feed FP32 accumulation,
each stage computes three groups of three. The first stage overwrites
the nine tiles and later stages add to them. A BF16 output requires
a separate 36 KiB FP32 block per core (9 × 32 × 32 × 4 bytes) until the
final conversion. FP32 output can use its own buffer directly. Check
the total L1 footprint, including both input FIFOs and the output buffer.

The Device verifier checks the lifetime and output ownership. Before EmitC
conversion TileLang checks destination precision, the full K iteration
space, panel synchronization, pack addresses and accumulation mode.
A failed proof stops compilation. A mixed-precision
attention loop can use separate verified full-K block products when
each product has independent inputs and an independent result lifetime.

FP32 destination precision applies to accumulation. The hardware can reduce
the precision of FP32 operands before multiplication. See the
[Wormhole results](../../benchmark/tenstorrent/summa_dst.md) for the
operand probe, accuracy and device-cycle measurements.

## Loop indices in copies and tile expressions

Page calculations preserve floor division and modulo for negative dividends
when the compiler can prove safe bounds. The pinned code generator uses
unsigned loop counters and signed 32-bit `min` and `max`. Unsafe loop bounds
and operands are rejected before generating device code.

An expression such as `T.Cast("float32", k)` inside `T.Tiles` can broadcast
a static loop's current index. All index values must be in the contiguous
exact integer range of the target type, from −256 to 256 for BF16 and
from −2²⁴ to 2²⁴ for FP32. The loop's own schedule limits still apply.

Up to 32 iterations, the code selects one constant tile per iteration
from a single scratch buffer. Longer loops split the zero-based trip
number into base-eight digits. For a 33-iteration loop starting at −17,
the two buffers select one of five high parts (−17, −9, −1, 7, 15) and
one of eight low parts (0 through 7). Their sum is the loop index.
A 1024-iteration loop uses four single-block scratch buffers and 26
static fills. Repeated uses in one expression share the result.

## Validation boundary

Hardware-independent tests check the frontend, Device IR, initial TTL
and TTKernel schedule on both targets. The opt-in tests under
`testing/python/tenstorrent/hardware` run the generated kernels with TTNN.
Blackhole silicon validation remains pending.
