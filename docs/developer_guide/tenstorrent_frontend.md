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
currently requires `(32, 32)`. Explicit metadata requires positive static,
tile-aligned shared storage. Metadata normalization follows Buffer identity
across SBlock allocations and statement-level allocations produced by
`LowerOpaqueBlock`; buffer names are not identities.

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
| FP32 | FP32 | FP32 |

The supported lifetime uses one dominating `T.clear` or `clear_accum=True`,
followed by updates to the same complete fragment, and one final `T.copy`
after all K updates. This analysis accepts static serial and pipelined K loops.
Ambiguous aliases, conditional lifetimes, intermediate materialization,
ordinary overwrites, and unsupported dtype combinations are diagnosed.
An unrelated FP32 temporary does not create a GEMM precision requirement.

When no verified DST plan matches the default strategy, Wormhole B0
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
This whole-loop strategy excludes intermediate consumers, fused epilogues,
transposes, Split-K and dynamic shapes.

The default policy also recognizes two cases requiring FP32 accumulation.

* A uniform `T.Pipelined` reduction meeting the conditions above uses the
  same DST strategy and retains the input FIFO depth and wait policy.
* A straight-line, zero-initialized GEMM can feed an epilogue or collective
  if both input blocks cover all K tiles. Each result is packed directly
  from DST into a private FP32 buffer. A program can contain several such
  GEMMs, each with its own complete reduction and result lifetime.

The loop may start below zero. For example, `T.serial(-1, 1)` with
`(k + 1) * 32` selects panels starting at 0 and 32. TTL code generation
requires provably tile-aligned Tensor copy offsets on every iteration.
An offset such as `k * 32 + 16` requires a cross-tile read and is rejected.

On Wormhole B0 and Blackhole the output block needs
`(block_m // 32) * (block_n // 32)` slots in double-buffered DST.
Each tile is 32 × 32. BF16 accumulation allows eight output tiles.
FP32 accumulation allows four, including when the final output is BF16.
The K panel width determines the inner tile loop and does not consume
additional output slots.

The Device verifier checks the lifetime and output ownership. TileLang emits
one TTL DST section per reduction and checks the TTKernel operations before
EmitC conversion. The check covers destination precision, the full K
iteration space, per-stage panel synchronization, and packing every output
slot exactly once. A failed proof stops compilation. For example, a serial
multi-update FP32 reduction still needs explicit `"dst"`. A mixed-precision
attention loop with intermediate consumers falls outside this contract.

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
a static loop's current index. The emitter selects a constant tile using
the loop counter. Each index is limited to 32 iterations. All values must
be exactly representable in the contiguous integer range of the target
type, from −256 to 256 for BF16 and from −2²⁴ to 2²⁴ for FP32.

## Validation boundary

Hardware-independent tests check the frontend, Device IR, initial TTL
and TTKernel schedule on both targets. The opt-in tests under
`testing/python/tenstorrent/hardware` run the generated kernels with TTNN.
Blackhole silicon validation remains pending.
