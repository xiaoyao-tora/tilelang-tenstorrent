# Tenstorrent compiler workload corpus

This directory owns complete TileLang programs used as shared inputs for
Tenstorrent compiler-completeness tests. Workloads are not pytest tests,
generated Device IR, runtime kernels, or public TileLang APIs.

`registry.py` is the authoritative catalog. It assigns every test variant a
stable ID, factory parameters, capability tags, required compiler stages, and
architectures. `tensor_parallel_linear.py` therefore contributes two cases
without duplicating its source.

SUMMA and FlashAttention remain canonical public examples under
`examples/tenstorrent`. The registry imports their factories instead of keeping
test-only copies. All other corpus factories live in this directory.

## Validation boundaries

Every active case currently requires frontend construction, Device lowering,
Device verification, JSON serialization, and textual TIRX parse/reverification
on Wormhole B0 and Blackhole. These stages run from
`lower/test_tilelang_tenstorrent_workload_corpus.py`.

The [offline compile tests](../codegen/test_tilelang_tenstorrent_workload_compilation.py)
run each combination at two further stages.

| Stage | Required success on each architecture | Checks |
| --- | ---: | --- |
| `ttl` | 13 of 21 | Emit the initial TTL module and verify MLIR |
| `jit` | 13 of 21 | Use the public TTNN JIT to generate a package and three nonempty C++ files |

The JIT tests compare the logical thread roles, tensor argument indices and
output ABI with Device IR. They check physical CB configurations and PipeNet
synchronization and addressing metadata. Every remaining combination must
raise its designated exception at the expected stage. A previously rejected
combination that starts compiling requires an update to the registry and test.

The additional single-tile broadcast and all-FP32 LayerNorm controls are
outside the 21 registered variants. Both targets also compile the mixed
broadcast/reduction, LayerNorm, RMSNorm and Softmax variants. The other
eight variants require full-K FP32 matmul accumulation and fail before TTL
emission until the pinned compiler can guarantee that schedule.

FP32 storage, reduction operands and destination registers alone cannot
guarantee full-precision arithmetic inside the reduction. The pinned
compiler treats `reduce-full-fp32` as a preference. It does not offer full
FP32 row reduction on either target and warns about fallback on Blackhole.

The initial TTL tests require the pinned TT-Lang compiler. Only the public
JIT tests also require TTNN. Missing dependencies produce explicit skips.
A successful package still needs device validation for numerical correctness,
deadlock freedom and performance.

The [hardware suite](../hardware/README.md#recorded-hardware-results) records
13 passing cases on Wormhole B0 for its own test matrix.

Generated `.tirx` files do not belong here. Parser compatibility fixtures, when
needed, belong under `device_ir/fixtures/`; ad hoc exports belong under `build/`.

## Adding a workload

1. Add one factory module with no pytest assertions or artifact-writing entry
   point.
2. Add every supported variant to `ALL_WORKLOADS` with a stable ID and tags.
3. Select the required stages in the registry. Use `_TTL_STAGES` for verified
   initial TTL and `_JIT_STAGES` for a compiled TTNN package.
4. For any unsupported stage, specify its first failing operation and diagnostic
   in the offline compile tests. Keep failure assertions out of the factories.
