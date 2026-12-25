# Tenstorrent accumulator and precision contract

Device IR v5 adds a persistent GEMM accumulator independently of DFB storage.
The initial supported lowering subset is one Core, rank-2 full fragment regions,
32×32 physical tiles and bounded static serial K loops. Device IR v6 composes
these accumulator lifetimes with static multicore PipeNet programs, including
fixed-source SUMMA. The current shared-grid backend also supports a static
K pipeline with a verified full-reduction DST lifetime. Existing
v1–v5 operations retain their original storage and scheduling contracts.

## Lowering and ownership

The frontend allocates the accumulator with `T.alloc_fragment`. A dominating
`T.clear` or a first GEMM with `clear_accum=True` initializes it. All later
updates use the same region and accumulation dtype. One final `T.copy` after
the complete K reduction materializes it to a shared output or Tensor.
Ordinary stores, intermediate copies, ambiguous aliases and cross-slot uses
are rejected.

For the current shared-grid contract, accumulator IDs are local to the executing
Core. The complete identity is `(accumulator ID, Core coordinate, occurrence)`,
so every Core owns an independent complete-K lifetime even when all Cores execute
one shared TRISC body and retain the same frontend Buffer handle. Versioned v6
artifacts keep their historical globally unique IDs. Static K-loop expansion
propagates scalar aliases such as `k_begin = stage * block_k` before validating
transfer regions.

For source-inclusive SUMMA multicast, BRISC owns the complete source transaction:
reserve, Tensor load, copy completion, and send completion. NCRISC publishes a
separate loopback/remote receive generation, and every TRISC instance consumes
that uniform generation. This preserves local SPSC ownership without a TRISC
snapshot copy. Releases follow the final local computation or output write
completion. These are logical Device IR scheduling contracts; physical circular
buffer allocation and hardware synchronization remain code-generation work.

The accumulator analysis inside `LegalizeTenstorrentTileOps` establishes
frontend lifetime facts, without claiming that a target can compile or execute
the program. Regions normalization makes bounded static K slices concrete.
Legalization emits accumulator operations carrying the dtype contract directly;
layout validation does not assign them a CB or a physical DST index. Formation
creates one logical accumulator, its updates, and a final output DFB. DCE keeps
the accumulator's input dependencies live until materialization.

```text
BF16 Tensor inputs → BF16 input DFB generations
→ persistent FP32 accumulator, full K updates
→ final BF16 output DFB → Tensor writer
```

Current Device IR stores typed `AccumulatorDescriptor` prototypes and instance
relations in `tt.accumulator_families`. Diagnostic expansion may materialize an
`tt.accumulator_table` with synthetic globally unique IDs, but those IDs are not
part of the persisted shared-grid body contract. Each descriptor records:

- a Core-local `accumulator_id`, independently numbered from DFB IDs;
- `accumulator_region`, preserving fragment Buffer/data identity;
- `input_dtype`, `accumulation_dtype`, `output_dtype`;
- `full_k_tiles`, the sum of K tiles across all updates in one accumulator lifetime;
- `source_span`.

Final operations are registered, effectful TileLang intrinsics:

| Operation | Operands |
| --- | --- |
| `tl.tt.accumulator_init` | Core-local accumulator ID |
| `tl.tt.gemm_update` | lhs DFB, rhs DFB, Core-local accumulator ID, transpose A, transpose B |
| `tl.tt.accumulator_materialize` | Core-local accumulator ID, output DFB |

Only TRISC owns these operations. Input DFB waits and output reserve/writer
ordering remain part of the ordinary verified DFB protocol. A final Tensor copy
gets an output DFB even if the frontend did not explicitly allocate one.

Within the data movement slot, a Tensor load shares its loop nest with
the reservation and copy completion. A Tensor store shares its loop nest
with the wait, copy completion and release. Equal trip counts in sibling
loops cannot establish this ordering. Producer and consumer slots have
independent loop trees.

Each execution of the initializer starts a fresh reduction. The verifier
checks that the loops enclosing initialization also enclose every update,
and that direct materialization occurs in the same loop nest as initialization.
Only the additional loops around an update multiply its K contribution.
This rule applies to both `gemm_update` and `compute_value_gemm` and preserves
the full execution counts for DFB and communication operations.

For example, a core computing 5 × 13 output blocks with 32 panels of width
256 executes 65 initializations and 2,080 GEMMs. Each lifetime covers
32 × (256 / 32) = 256 K tiles.

## Final precision requirements

`InferTenstorrentComputeRequirements` runs after formation and before the final
Device verifier. It derives typed `tt.compute_requirements` per compute function:

- `destination_width`: `unconstrained`, `bits16_required`, `bits32_required`;
- `matmul_full_fp32`: `allowed`, `required`, `forbidden`;
- `accumulators`: the function's typed descriptors.

| Input | Accumulation | Output | Destination width | Full FP32 |
| --- | --- | --- | --- | --- |
| BF16 | BF16 | BF16 | bits16_required | forbidden |
| BF16 | FP32 | BF16 | bits32_required | required |
| BF16 | FP32 | FP32 | bits32_required | required |
| FP32 | FP32 | FP32 | bits32_required | required |

The final verifier resolves each local ID in the current Core, then independently
checks lexical lifetime, full K tile count, operation operands, dtype/shape, slot
ownership and the stored requirements.
Forged or stale requirements are rejected, not repaired. In v1–v7, a 16/32-bit
conflict in one compute kernel is an error; no implicit widening or narrowing
occurs. v8 supports explicit regions with independent requirements and exact
DFB snapshots at boundaries; see [Flash Attention Lower](tenstorrent_flash_attention_lower.md).
Merely allocating an FP32 fragment does not imply a GEMM precision requirement.

Versions 5 and 6 require this attribute. Older Device modules remain readable;
GEMM source generation requires explicit verified requirements and asks callers
to run the current Lower pipeline when they are missing.

## Initial TTL generation

`build_ttl_without_compile` receives Device IR that has already passed the final
Lower verifier, checks the target/stage handoff, then lazily imports the pinned
TT-Lang production bindings. It constructs and verifies typed MLIR operations
and returns an in-memory `TenstorrentTTLModuleNode` that owns the MLIR context
and Module. `inspect_source()` is a debug view; normal compilation does not
serialize and parse the Module.

For a shared GEMM with `clear_accum=False`, TT-Lang folds the addition of
the previous output into a preload of the matmul destination registers.
When C uses `bfp_bf8` or `bfp_bf4` storage, the emitter first unpacks C
into a private circular buffer holding one logical BF16 block. This keeps
the in-place type conversion separate from the preload so that the copy
and the matmul use the same DST slots. A 32×32 block needs 2 KiB of BF16
payload. Overwrites and ordinary BF16 updates skip this temporary.

With `tt.gemm_accumulation="dst"`, program formation retains the selected
strategy on the Device module. The strategy contributes to the serialized
Device contract and program hash. Each core must execute an unconditional
TRISC reduction with no hidden block state. The Device verifier substitutes
the core coordinates and checks every output axis against its tensor extent
before checking tile ownership across cores. Disjoint blocks may cover a
subset of the tensor.

The TRISC emitter reserves the output DFB and creates one `ttl.dst_section`.
Each iteration waits on both inputs, calls `ttl.tile_matmul_block` with
destination index zero and releases the input panels. After the loop,
`ttl.tile_store` packs the numbered slots into the reserved output in row-major
order. The data movement functions use the existing schedule.

The operands of `gemm_update` determine the left and right panels. Each
must be waited on once before the update and released once afterwards.
The emitter preserves the order of the waits and releases independently.
Before conversion to TTKernel erases `ttl.bind_cb`, the adapter records
each logical `dfb_id` and the allocator's physical `cb_index`. It uses
the physical index to identify the corresponding TTKernel SSA value.
This allows B-first loads while detecting swapped operands even when the
two panels have identical types and shapes.

After affine lowering and before EmitC, the adapter verifies the compute function, physical CB types,
destination width, acquisition, both K loop bounds and strides, matmul
operands, final pack coverage, release and publication. Unit-trip loops can
fold away. Any unexpected operation, including an intermediate pack, reload,
clear or Packer L1 reconfiguration, fails verification inside the reduction.

A default-policy FP32 pipeline can select this same lowering after the
verifier checks its entire TRISC reduction and the input pipeline contracts.
Selection leaves the original Device module and data movement policy intact.

If a uniform streaming reduction exceeds four FP32 or eight BF16 slots,
the default policy reserves a single buffer in L1 across K. It can use
the output CB when its format matches the accumulator. FP32 accumulation
with BF16 output uses a one-block private FP32 CB and a final conversion.
`VerifyStreamingGemm` counts that private block in the per-core
`tt.l1_capacity_bytes` check. The serialized Device storage groups stay
unchanged. Explicit `"dst"` still requires the entire accumulator to fit.

The [L1 boundary tests](../../testing/python/tenstorrent/codegen/test_streaming_l1_budget.py)
check the maximum per-core payload against the physical CB list in the
compiled package. They use the pinned TT-Lang offline default of 1432 KiB
when the module has no system descriptor. These programs allocate no
synchronized-reset scratch or PipeNet scratch. For example, a 12×16 tile
output and 5-tile K panel with single-buffered BF16 inputs use 140 input
tiles, 192 BF16 output tiles and 192 FP32 partials. The total is
`(140 + 192) × 2048 + 192 × 4096 = 1466368` bytes. A one-byte reduction
of either budget must fail. The tests also cover two 2×2 SUMMA schedules
and increased input FIFO depth on a 2×2 grid. Physical placement and
available L1 on a running device still require device measurements.

The pinned compiler lowers `ttl.store` with `accumulate` to Packer L1.
Mixed BF16 inputs and FP32 accumulation use explicit subblocks inside
`ttl.l1_acc_loop`. Widening the panels would create other packs in the
same loop while L1 accumulation is enabled. The TTKernel checker evaluates
the subblock indices for one stage and verifies K coverage and a unique
absolute pack per output tile. The packer starts disabled, enables after
the first complete stage and resets after publication. The final BF16
conversion reads each FP32 tile once with accumulation disabled.

For a straight-line TRISC body, `analyze_block_gemms` resolves local value
versions and accumulator IDs from the family columns. A product must start
at zero and cover every K tile with a single pair of input blocks.
The emitter creates one DST section per subblock of up to four FP32
output tiles. It packs directly to a one-block FP32 CB before resuming the
epilogue or collective. A result ordinal on `ttl.bind_cb` survives
renumbering of compiler-allocated DFBs.

The final TTKernel check visits guarded per-Core bodies, validates live
input panels and physical result bindings, and matches each complete
transaction. A preceding row reduction may temporarily enable Packer L1
accumulation. Every path to a GEMM must have it disabled.

When no verified GEMM plan matches, Wormhole B0 can verify a single fragment with
FP32 inputs, accumulation and output. The adapter records the local K tile
count in `full_fp32_k_tiles` and requires exactly one static
`ttkernel.matmul_block` with that K operand and 32-bit DST. Split K updates
that reach this path fail the check before EmitC conversion.

See [frontend usage and limits](../developer_guide/tenstorrent_frontend.md#dst-resident-gemm).

Verified destination width maps to compute function `fp32_dest_acc_en`:
32-bit sets `true`, 16-bit sets `false`, unconstrained omits the attribute.
The function constraint must survive TT-Lang compute configuration. Setting
an attribute alone is not evidence of full-K numerical correctness.

Device `tensor_backing` currently records copy provenance. It is not blindly
translated to a TTL zero-copy L1 alias. Physical CB allocation, synchronization
completion, DST allocation and TTKernel lowering remain owned by TT-Lang.

## Validation layers

Hardware-independent tests cover schema serialization, deterministic lowering,
full-K lifetime, conflicting requirements, structured return and a CPU numerical
reference executing the generated Device stream. The shared CPU models in
`testing/python/tenstorrent/_support/reference.py` model typed constants and
explicit casts while requiring exact-dtype compute-value materialization. The numerical
reference distinguishes final BF16 materialization from erroneous
intermediate BF16 pack/reload; it does not certify hardware arithmetic.

Optional integration tests require actual TT-Lang bindings for typed emission,
parser/verifier checks and compiler tools for compile-only checks. Missing
dependencies are reported or skipped explicitly. Simulator and Tenstorrent
hardware validation are separate gates; source generation is not execution.
