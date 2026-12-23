# Tenstorrent tensor layout inference

`InferTenstorrentTensorLayout` is Pass 10 of the current thirteen-pass pipeline.
It derives tile geometry for frontend resources before device formation.
It does not reorder tensor data or allocate physical L1/DST storage.

## Geometry and bank distribution

Element encoding and bank distribution are independent. Row-major versus tiled
encoding describes the organization of elements into pages. Interleaved versus
sharded distribution describes how those pages are assigned to memory banks.
Compact logical Buffer strides do not perform a row-major-to-tiled conversion.

The `TTBufferMetadata.memory_layout` field describes Tensor bank distribution.

| Metadata kind | `memory_layout` after inference | `layout_origin` | Geometry and storage |
| --- | --- | --- | --- |
| `tensor` | `interleaved` in the basic path | `inferred`, or the preserved explicit origin | Tensor ABI shape, tile shape and tile grid |
| `logical_dfb_candidate` | empty; not applicable | `unset` | Core-local tile geometry and DFB capacity |
| `compute_fragment` | empty; not applicable | `unset` | Compute-local logical shape and tile geometry; no DFB capacity |

An empty distribution field on a local resource does not mean missing geometry.
For example, a `(64, 128)` DFB candidate or fragment still has `(32, 32)` tiles
and a `(2, 4)` tile grid. A fragment is a logical compute value; its scope does
not guarantee permanent physical DST residency.

An L1 **Tensor** can have interleaved or sharded bank distribution in the
Tenstorrent programming model. That differs from a `T.alloc_shared` allocation,
which denotes a separate local resource instance on each participating Core.
Current TileLang Tensor ABI formation supports DRAM interleaved tensors only.

## Supported constraints and failure behavior

The basic path requires static positive shapes, compact logical row-major
strides and `(32, 32)` tiles. It preserves the physical BFP storage format
separately from the logical element type. General tail padding, storage views,
Tensor sharding and single-bank Tensor ABI mappings remain unsupported.
A rank-two shared buffer can hold a keepdims reduction with a single row
or column when every consumer broadcasts that same axis. Inference checks
all uses of the underlying storage. A scalar read or a direct copy from the
partial tile still requires a padding contract and is rejected. Fragment
reductions retain their existing compute geometry rules.

An unspecified Tensor distribution becomes `interleaved`. An explicit
`interleaved` value preserves its origin and source span. An explicitly
requested different distribution raises `NotImplementedError`; it is never
silently overwritten. Tensor shard specifications also remain unsupported.
Bank-distribution attributes on a Core-local DFB candidate or fragment raise
`ValueError`, because those attributes describe a different resource category.

Inference builds a new metadata table and publishes it only after every entry
succeeds. Failure leaves the input module unchanged. The pass preserves the
body and Buffer identities. Earlier, `NormalizeTenstorrentRegions` can replace
a Buffer when it resolves a stride alias. The allocation, communication
operands, metadata table and topology must all reference the replacement,
even when both endpoints already cover their full buffers.

Formation carries only Tensor bank distribution
into `TensorDescriptor`; local stream and compute-value descriptors retain
their own geometry and ownership contracts.

Supporting sharded tensors requires an explicit ABI, shard/bank mapping,
compatible copy addressing, independent Device verification and TTL mapping.
Setting a different string alone does not implement this capability. General
row-major/tiled ABI conversion is likewise a separate extension.

## Shared frontend and internal-resource geometry

`transform/tensor_layout_utils.h/.cc` owns the basic geometry rules. Pass 10
completes frontend metadata through `InferTenstorrentBufferLayout`. Formation
uses the same function for transport buffers, collective temporaries, compute
materialization and accumulator output storage. All local metadata has an empty
Tensor distribution and `layout_origin="unset"`.

Whole-tile storage and singleton compute coverage are explicit policies.
Formation may select singleton coverage when materializing an existing compute
value; that preserves its logical shape and does not define padding values or
permit arbitrary partial stores. Existing consumer checks remain mandatory.
For example, FlashAttention's `(32, 1)` reduction result and `(32, 32)` row-state
DFB both cover one tile, but have different logical domains.

Batch axes retain element counts: `(2, 8, 1024, 64)` becomes `(2, 8, 32, 2)`
tiles. An existing inconsistent grid is rejected rather than overwritten.
Grid rounding avoids addition overflow, explicit compact strides use checked
integer products, and missing metadata and invalid DFB capacity are diagnosed.
The Device verifier recomputes geometry from final descriptors, including
compute-value tile shapes; it does not trust a frontend inference marker.

## TT-Lang type and slice mapping

`tilelang/tenstorrent/ttl_codegen/layout.py` validates the basic already-tiled
DRAM ABI when the emitter constructs TT-Lang types.
Its layout distribution grid follows the pinned frontend convention: launch
`(x, y)` maps to MLIR `(y, x)`. This is distinct from the Tensor's tile grid.

For a static slice `Q[1, 7, 96:128, 0:64]`, the full Tensor tile indices are
`[1, 7, 3, 0]` and the rank-reduced slice shape is `[1, 2]` tiles. Scalar-selected
batch/head axes remain in address linearization. The slice planner checks static bounds,
alignment and the unit-transaction block shape. For symbolic starts, Lower
proves alignment and the emitter converts the indices to tile units using
the enclosing Core and loop bindings.

Ordinary copy/store operations do not perform implicit retile or dtype
conversion. Explicit casts and accumulator materialization retain their own
numerical contracts, including BF16 storage with FP32 accumulation in the two
priority examples. `transpose_B=True` changes GEMM interpretation, not the K
panel's storage geometry.

Pure mapping tests run without TT hardware. An optional test builds and verifies
an actual rank-reduced TTL slice using the revision-checked compiler bindings.
A skip means those bindings were unavailable, not that TTL compilation passed.
Full generated TTL compilation and hardware execution remain separate checks.

## Regression coverage

- `testing/python/tenstorrent/lower/test_tilelang_tenstorrent_tensor_layout.py`
- `testing/python/tenstorrent/lower/test_tilelang_tenstorrent_layout_examples.py`
- `testing/python/tenstorrent/codegen/test_tilelang_tenstorrent_layout_mapping.py`
