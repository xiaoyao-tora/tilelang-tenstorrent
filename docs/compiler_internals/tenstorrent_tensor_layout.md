# Tenstorrent tensor layout inference

`InferTenstorrentTensorLayout` is Pass 10 of the current thirteen-pass pipeline.
It derives tile geometry for frontend resources before device formation.
It does not reorder tensor data or allocate physical L1/DST storage.

## Geometry and bank distribution

Element encoding and bank distribution are independent. Row-major versus tiled
encoding describes the organization of elements into pages. Interleaved versus
sharded distribution describes how those pages are assigned to memory banks.
Compact logical Buffer strides do not perform a row-major-to-tiled conversion.

`TTBufferMetadata.memory_layout` describes **Tensor bank distribution**:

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

The basic path supports BF16/FP32, static positive shapes, compact logical
row-major strides and `(32, 32)` tiles. General tail padding, storage views,
Tensor sharding and single-bank Tensor ABI mappings remain unsupported.
Singleton fragment reduction axes retain their existing compute geometry rules.

An unspecified Tensor distribution becomes `interleaved`. An explicit
`interleaved` value preserves its origin and source span. An explicitly
requested different distribution raises `NotImplementedError`; it is never
silently overwritten. Tensor shard specifications also remain unsupported.
Bank-distribution attributes on a Core-local DFB candidate or fragment raise
`ValueError`, because those attributes describe a different resource category.

Inference builds a new metadata table and publishes it only after every entry
succeeds. Failure leaves the input module unchanged. The pass preserves the
body and Buffer identities. Formation carries only Tensor bank distribution
into `TensorDescriptor`; local stream and compute-value descriptors retain
their own geometry and ownership contracts.

Supporting sharded tensors requires an explicit ABI, shard/bank mapping,
compatible copy addressing, independent Device verification and TTL mapping.
Setting a different string alone does not implement this capability. General
row-major/tiled ABI conversion is likewise a separate extension.

## Non-interleaved use case

A bandwidth-bound matrix multiplication can width-shard its weight matrix
across DRAM banks and assign each reader a corresponding bank/shard. The
reader then streams its own partition rather than visiting every bank.
Tenstorrent documents this approach for small-height activations and wide
weight matrices to reduce NoC congestion. This is a motivation for future
support, not a capability implemented by this pass.

See the official [tensor and memory layout report](https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/tensor_layouts/tensor_layouts.md)
and [DRAM bandwidth report](https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/Saturating_DRAM_bandwidth/Saturating_DRAM_bandwidth.md).

Regression tests are in
`testing/python/tenstorrent/lower/test_tilelang_tenstorrent_tensor_layout.py`.
