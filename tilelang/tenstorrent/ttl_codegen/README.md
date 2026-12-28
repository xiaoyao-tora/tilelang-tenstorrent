# Tenstorrent initial TTL code generation

The optional compiler ABI is pinned to TT-Lang commit
`4ca4b89de95242ccb9bca8ade71200ac81a59e38`. Importing TileLang does not load
TT-Lang or TTNN. Selecting Tenstorrent device code generation lazily loads the
pinned compiler bindings and checks `build_info()["ttlang"]`.

The production input is current `tt.ir_stage="device"` IR returned by the
fixed Tenstorrent Lower pipeline. The default path trusts the Device verifier
in Pass 13. Explicit DST GEMM repeats `VerifyTenstorrentDeviceIR`.
Automatic streaming GEMM rechecks the same TRISC reduction, input
lifetimes and output ownership before choosing the accumulator location.
Emitters check individual mappings while constructing a temporary TTL module.

The emitter consumes the three shared TRISC/NCRISC/BRISC functions in
`tt.kernel_order`. It creates typed Tensor layouts, logical DFB bindings,
explicit DFB lifecycle operations, SCF control flow, compute SSA values and
PipeNet record regions. Resource aliases and inline kinded references are
resolved from the current Device body. The emitter uses descriptor families
for typed lookup.

For serial and pipelined loops with a negative lower bound, the emitter
counts from zero and restores the original index inside the loop. This keeps
the generated unsigned loop counter in range. The scalar analyzer uses the
original loop bounds to prove tile alignment before converting each Tensor
slice offset to a page index. An unproven offset stops TTL generation.
Integer index comparisons use the low 32 bits and the operand signedness.
For example, `uint32(k - 1) < 2` selects the false arm when `k = 0`.
For 64-bit operands the emitter requires a proof that the comparison fits
the corresponding signed or unsigned 32-bit device range.

Device pipeline loops retain `tt.pipeline_stages` and
`tt.pipeline_wait_policy`. For N iterations and S stages, the delayed
NCRISC schedule reads D-1 iterations ahead, where D is the smaller of N
and S. It primes the input CBs, issues independent reads and older output
writes before fencing them, then drains the remaining outputs. Each read
completes before publication and each write completes before release.
Each DM slot has at most one pending copy per DFB. For direct movement the
producer completes the read and publishes the block before a separate DM
slot can issue the write. A later reserve needs an advanced write pointer. Repeated writes to the same Tensor stay ordered.
Conservative, single-stage and one-direction transfers keep one loop.
This scheduling test establishes issue order only. Device overlap and
throughput still need measurement.

For straight-line BF16 computation, a fragment stored for a reduction
can feed a later elementwise expression from that same DFB. Lower keeps
the acquisition live through the last dependent use, so the backend
can consume the stored result without replaying the producer. An in-place
accumulator update must read the exact previous value, even when the
expression refers to its DFB by operand index.

A full, same-dtype fragment copy to native shared BF16 storage can also
supply a later reduction on the same fragment version. This requires
complete 32×32 tiles, the current shared generation and a compatible
TRISC reader. A conversion, overwrite or new fragment version prevents
reuse. Loop and pipeline lifetimes are handled separately.

For loop-carried compute values, TileLang emits a private two-block CB
marked `ttl.compiler_allocated` before the pinned TT-Lang synchronization
pass. The old block stays live until the updated value is stored. The
loop publishes that value and the parent waits for the final result.
TT-Lang inserts the final pop and assigns physical indices. User DFBs
keep their declared capacity and explicit synchronization. A one-block
recurrence stages its update separately and writes it back to the same
FIFO after the last read. For an updated block also read inside a loop,
the parent must acquire the republished generation before using it.

For a Core-affine DFB ID, the emitter guards each reachable static binding
over the verified Core domain. Each branch contains a complete load, receive
or gather-copy transaction. The CB operands trace directly to `ttl.bind_cb`
and the branch yields no handle. Other dynamic DFB uses remain unsupported.

For point-to-point nets with multiple records, a send selects the body record
at its source and a receive selects it at its destination. Only copy and wait
run inside each matching PipeNet callback. The enclosing Device guards and
loops own the reservation, publication and occurrence count. Multicast keeps
its complete destination range.

For a direct send from a Tensor load, `tt.forward_reserved=1` on
`dfb_copy_wait` keeps the current CB write slot reserved until the outgoing
transfer completes. Sending an already published block requires a local
`dfb_wait` so TT-Lang selects the read pointer.

Before creating Pipe attributes, the emitter counts static schedule events
per launch coordinate across all PipeNets. A send contributes one event
and each receiver contributes a post and a wait, including a sender that
receives its own multicast. The pinned TT-Lang limit is 4096 events per
coordinate. A rectangular range needs one callback per direction and its
enclosing loop does not multiply the count. Static record count, serialized
module size and build time are separate measurements.

AllGather stores each rank into a view of the reserved output before releasing
that input. Larger contributions use rectangular subblocks of at most four
tiles so the pinned compiler can trace each destination offset to the original
reservation. The final rank publishes the output once. AllReduce uses the
local contribution at rank zero, folds the remaining ranks in order and
broadcasts the result. A singleton publishes the local copy directly.

On a single row of cores, a broadcast schedule can select PipeNet x by
`core_x()` when each network has exactly one record from core x to the
entire row including itself. The emitter verifies that mapping before
expanding sends and waits into static PipeNet regions. Each sender runs
just its own `ttl.pipenet_foreach_src` region. The `row_col` schedule uses
the same `pipe_region` helper to restore the enclosing receive region
after a nested send and its wait.

A standalone `dfb_local_copy` stores and publishes its output before the
source is released. At the root of a multi-core reduction the local
contribution goes into a private, one-block circular buffer first. Only
the completed reduction is published to the output stream. Programs
requiring dynamic DFB selection in the data-movement kernels still fail
with the resource diagnostic described above.

All-gather can copy each received shard directly to a tensor slice.
For shared DFB assembly, `tl.tt.dfb_gather_copy` stores into
`tensor.extract_slice` views of the reserved buffer. This preserves the
DFB association required by `ttl.store`.

A shared GEMM with `clear_accum=False` reads the previous output from the
fourth DFB operand and adds it to the matrix product. An overwrite has
only three operands. The pinned TTL reduction operation has no NaN policy
flag, so codegen rejects `nan_propagate=True` explicitly.

The result is `TenstorrentTTLModuleNode`, which owns both the MLIR context and
the initial TTL module. It also carries the target, launch grid, static Tensor
ABI, hard precision policy, dependency revision and deterministic contract
digest. Normal compilation passes this object directly to the TT-Lang adapter.
TTL text is available through `inspect_source()` for debugging only; the
production handoff does not serialize and parse the module.

On Wormhole B0, [broadcast reuse](broadcast.py) runs on the initial TTL
module before TT-Lang schedules compute. For a 16-bit DST, a BF16 exponential
computed on a single 32×32 tile can also feed a row or column broadcast
spanning at least four tiles. The two expressions must use identical
operations, constants and SSA inputs with the same broadcast axes. Each
chain must lead to one store in a straight-line core branch. Scratch CBs
are shared only after both stores have consumed their previous value.
The adapter keeps a copy of the original module and retries without this
optimization if the physical DFB count or L1 budget is exceeded.

Before affine lowering, [the Wormhole passes](../ttkernel_passes.py)
check FP32 unpack and reconfigure packing. Before enabling FP32 transpose unpack,
the adapter checks every use of the physical input CB in the compute kernel.
A GEMM or FPU operation can write the transpose input. Reading that same CB
through SrcA/B conflicts with `UnpackToDestFp32` and stops compilation.
This also applies when the allocator reuses one physical CB for distinct
logical DFBs.

The transpose pass moves the long initialization ahead of consecutive
TT-Lang tile and subblock loops. Each loop must be statically nonempty,
the input and output CBs must match the common initialization, and the nest
must contain only the transpose, its indexing, packing and synchronization.
The pass never moves initialization across a user loop. Repeated hardware
setup in UNPACK can clear `SrcA_override` while MATH is still transposing
the previous subblock.

When a compute stage pushes an FP32 CB and the next `init_sfpu` consumes it
to produce BF16, the pack pass inserts `ttkernel.pack_reconfig_data_format`
for the BF16 output CB immediately before the initialization. This orders the
format change after pending FP32 writes. The pass only matches transitions
within a single block. Between the push and initialization it allows CB
waits, pops, reservations and a Packer L1 reset.

After affine lowering, the adapter shares common TRISC instructions
across disjoint equality guards on one logical core coordinate. It
compares physical CB operands, constants, attributes and loop bodies.
An OR of the original predicates guards each shared prefix. Each core
keeps its own operation order and suffix. This runs after CB scheduling
so a wait and its consumers can share a prefix without exposing partially
resolved DFB lifetimes to the TTL allocation passes. Strided transposed
RHS expansion still runs on the resulting TTKernel program.

The TileLang TT-Lang adapter verifies the received module and drives the pinned
`ttl-to-ttkernel-pipeline` with the verifier enabled. It then uses the pinned
TT-Lang Python compiler ABI to translate final TTKernel functions to C++,
resolve physical DFB and PipeNet runtime metadata, and return the existing
`CompiledTTNNKernel`. The adapter checks the complete helper surface before
mutating the module, so a TT-Lang ABI mismatch fails before compilation.

On both architectures the final EmitC pass keeps one unconditional
`compute_kernel_hw_startup<SrcOrder::Reverse>` at compute kernel entry.
The pinned TT-Lang lowering emits a startup for every long matmul init,
including calls in nested loops. Repeating hardware setup after compute
starts violates TT-Metal's initialization contract. Each subblock keeps
its own shape-specific matmul init. On a loop backedge, a guarded path or a
change of physical operands, the pass restores the input and packer
configuration at the original site before that init. The pass operates on
MLIR calls before C++ translation.

For Wormhole B0 matmul kernels with broadcasts, the adapter also checks
the resolved physical CBs, DST width and Compute API calls. When every
CB holds native 32×32 BF16 tiles and DST is 16-bit, a single startup
covers both operand formats and the packer. The short broadcast overload
sets up the unpack and math instructions. A separate copy, fill, reduction
or binary initializer can also replace the corresponding full setup in
the same block. The pass keeps CB operations, DST fences, reduction masks
and arithmetic in place. It preserves the math thread's source-zero mode
for unary copies and restores the operand default for broadcasts and
binary operations. This matters for signed zero.

The short overload and zero-mode helpers require the checked TTNN 0.77.0
headers. Their availability participates in the cache key. Unknown calls,
FP32 unpack, mixed formats, nonstandard tiles and runtime overrides keep
the original path. A loop can drop the outer SFPU setup only for a
statically nonempty subblock that starts with DST acquisition and a
matching broadcast initializer. A guarded single-use BF16 export can
also pack directly to the final CB when the local CB has no other uses
on this path. The adapter checks this after receiving the initial TTL
and before running the TT-Lang allocation pipeline.

Explicit `tt.gemm_accumulation="dst"` takes precedence on Wormhole B0 and
Blackhole. The adapter records physical CB bindings before TTKernel
conversion and verifies the K loops, operands, DST precision and final
pack after affine lowering. This supports multiple serial K stages and
FP32 accumulation with BF16 storage. A failed check stops compilation.

A streaming reduction with a pointwise consumer uses one private BF16
block for the complete sum. The Device verifier checks the accumulator
lifetime and includes this block in the per-core L1 budget. When a terminal
copy forwards a private epilogue result directly into the writer CB, the
streaming budget excludes the eliminated temporary. The serialized
`tt.l1_payload_bytes` still covers every original Device storage group.
The compiler reserves the sum inside each output iteration. A small reduction
packs it once from DST. For a larger reduction the first panel overwrites
the block and later panels accumulate into it.

After publication and any Packer L1 reset, [the emitter](gemm_epilogue.py)
binds the acquired block to the original `compute_value_state_result` and
replays the Device statements with the ordinary statement emitter. A side
buffer can have several mathematical uses during the same wait/pop interval.
[The TTKernel check](verify_epilogue.py) therefore follows the ordered value
operands and tile offsets independently of the synchronization order.
It compares tile-fill literals by their FP32 bits. For a DST-resident
reduction with `subblock_sync=True`, the outer reserve checks space for
the complete output. Each inner reserve and push must cover the same
contiguous set of tiles. Pack offsets are relative to that subblock,
while input offsets still address the complete sum.

This optimization targets straight-line, same-shape BF16 consumers of a
serial K loop. Casts, masks, broadcasts and explicit accumulator-to-shared
copies retain ordinary lowering under the default policy. See the
[examples](../../../testing/python/tenstorrent/e2e/gemm_variation/README.md#bf16-pointwise-consumers).

The default strategy can use verified DST and Packer L1 plans on both
targets. If no plan matches, Wormhole B0 also supports an all-FP32 fragment
on one or more cores.
The adapter rejects split K updates by requiring exactly one static
`ttkernel.matmul_block` covering the full local K tile count. It also
checks that the resolved compute kernels use 32-bit DST.

`TTNNKernelAdapter` connects the compiled object to TileLang JIT. Its initial
runtime ABI accepts only device-resident, tiled `ttnn.Tensor` objects. It
checks shape, dtype, memory space, device and output positions, allocates
missing outputs, serializes calls that share mutable runtime-resource lifetime,
and delegates Program construction and execution to
`CompiledTTNNKernel -> ttnn.generic_op`.

The in-process TileLang cache looks up the frontend IR, target, pass
configuration, flags, generator and dependency builds before lowering.
The device program hash also covers the verified Device contract, grid,
Tensor ABI, precision and resolved public compiler options. The pinned
wheel exposes the compiler's Metal revision. Installed TTNN and Metal
libraries have separate content digests. Temporary C++ sources are
checked before reuse and launch. A damaged cache entry is rebuilt on the
next compile. An existing handle detects changed sources and raises.

TTNN cache clearing drops in-memory references only. A shutdown hook
runs after user code and before native binding teardown. All adapters
sharing one runtime cache serialize dispatch on its lock. TileLang waits
for outstanding owned Pipe resources before retiring them. This can add
synchronization cost. Calls without hidden resources remain asynchronous.
An attempted compiler pipeline consumes its mutable TTL module even on
failure. Start a new compilation from the original program to retry.

Frontend construction, Device Lower, initial TTL verification, TT-Lang
compile-only, TTNN runtime execution, hardware numerics and performance remain
separate validation levels.

The [hardware suite](../../../testing/python/tenstorrent/hardware/README.md#recorded-hardware-results)
records 13 passing cases on Wormhole B0 through the TTNN adapter, including the
opt-in 2x2 BF16 SUMMA case.

## Numerical primitives

The TTNN adapter checks and allocates BF16, FP32, INT32, UINT32 and UINT16
tensors. Integer tile operations are same-type add, subtract, multiply and
broadcast. A scalar constant or a cast involving an integer tensor is outside
that subset.

In a `T.Tiles` expression, `T.gt(x, y)`, `T.lt`, `T.eq` and `T.ne` return 1
or 0 in the common BF16 or FP32 input dtype. Lower retains the predicate and
a typed Select. TTL emission recognizes exactly those masks. General Select,
Boolean tensor storage and integer comparisons are unsupported.
The verifier substitutes scalar core coordinates without simplifying
tile-dependent arithmetic or predicates. In particular, self-comparisons
and `x - x` retain their input, including when it contains NaNs.

Use `T.neg`, `T.relu`, `T.sigmoid`, `T.recip`, `T.tan`, `T.asin`, `T.acos`,
`T.atan`, `T.sign`, `T.gelu`, `T.silu`, `T.hardsigmoid`, `T.expm1`, `T.square`,
`T.softsign`, `T.signbit`, `T.frac` and `T.trunc` for the corresponding
TT-Lang primitives. They preserve the floating tile dtype. The CPU reference
checks the logical operations. Numerical tolerances on silicon depend on the
underlying TT-Metal implementation.

UINT8 supports Tensor to shared DFB to Tensor transfer. The writer consumes
the loaded DFB directly. Compute passthrough and UINT8 arithmetic are rejected.
A same-format BFP4_B or BFP8_B transfer also bypasses compute when a
single export is the only consumer of the loaded shared buffer. This
also applies to straight-line native BF16 transfers with 32×32 tiles.
Other readers still require an independent export snapshot. For arithmetic,
a BFP input keeps its logical BF16 interpretation unless the expression
explicitly uses `T.cast(x, "float32")`, which unpacks directly to FP32.
Shared BF16 inputs widen before a shared FP32 GEMM, including accumulation
into an existing FP32 tile. A shared product alone makes no full-K DST claim.

Pass `compile_flags=["--tt-math-fidelity=HiFi4"]` to the TTNN backend or
`math_fidelity="HiFi4"` to `compile_ttl_module`. The pinned TT-Lang runtime
validates LoFi, HiFi2, HiFi3 and HiFi4. Each explicit choice participates in
the program hash. Omitting it preserves the TT-Lang default.

### BF16 broadcasts and SFPU replay on Wormhole B0

The native BF16 startup checks below restrict these EmitC transformations
to uniform 32×32 BF16 tiles with 16-bit DST. They run after optional FPU
column broadcast selection and leave the CB schedule unchanged.

Consecutive broadcasts of the same CB tile along the same axis may
share the last loaded DST slot. The pass follows each earlier slot to
its first overwrite or release. Binary operations read both inputs before
writing the output. An intervening write to the retained slot, a pack
of a removed value, a dynamic index or an unknown operation blocks the
rewrite while the old values are live.

After the corresponding initializer, up to four adjacent default-mode
`add_binary_tile` or `sub_binary_tile` calls of the same kind can share
one traversal. Each vector loads the left operands into separate local
registers and loads each distinct right operand once. The pass rejects
a group if a result would overwrite a later input or result. Subtraction
uses the LLK operand order, multiplying the right operand by negative
one and adding the left. A single operation needs one delay instruction
before its store. Larger groups use independent arithmetic to cover the
delay. Only the final store advances DST. Explicit rounding templates,
dynamic addresses and nonstandard calls stay on the ordinary path.

A run of two to eight `fill_tile` calls can store one finite FP32 constant
to distinct slots in the same traversal. The helper loads both halves
of that constant into one register and records the stores. It requires
a binary SFPU operation in the kernel to supply the LLK traversal header.
Both rewrites retain the original calls for host and non-math threads.

Consecutive ordinary `mul_binary_tile` calls on static DST slots 0 through
7 share setup after a standard `mul_binary_tile_init`. The math thread sets
address modifier 6 for a two-row increment, loads the bit mask into L4 and
configures a load macro once per group. Each product finishes its entire
DST traversal before the next one starts. The macro control is reset at
the group boundary, including before a nonstandard call. Other threads,
builds without `TT_SFPLOADMACRO` and builds with `DISABLE_SFPLOADMACRO`
keep the original calls.

Each product records 11 instructions in SFPU replay slots 0 through 10,
below the matmul region starting at slot 16. The LLK traverses four faces
with eight vectors each. Each vector starts with `0x00007fff` in L1.
The first load schedules a nonzero test alongside the multiply. The second
test runs while the product becomes available. For nonzero lanes the first
integer add accumulates the product bits from L0 into L1. The shift can
now overwrite L0 to extract bit 16 of the original product. The second add
applies that bit to L1 for round-to-nearest-even. Masked lanes still hold
`0x00007fff`. Re-enabling all lanes and storing only the upper 16 bits
writes positive zero for those lanes, as required by the LLK.

If a run of fills supplies a normal nonzero constant to the right side of
in-place products, the math thread can load its upper FP32 half directly
into L2. The original fill would truncate the literal on its way to BF16
DST. Each source must be at the same nonnegative offset from its result.
The check tracks which slots still contain the constant until register
release. A later read of those slots, an unknown operation or an unproven
index keeps the ordinary fill and product. The ten-instruction replay
retains the left-zero test and the same integer rounding rule.

After a standard `exp2_tile_init`, static `exp2_tile` calls share the three
FP32 coefficients of the installed BF16 polynomial. The math thread
records the load and 15 arithmetic instructions in slots 0 through 15.
Extracting the exponent during the first multiply-add keeps the order of
the polynomial intact. The store remains outside replay so the recording
ends before the matmul region. Scaling and exponentiation retain their
intermediate BF16 store and load.

Two adjacent `div_binary_tile` calls can share one FP32 reciprocal if
they read the same denominator slot, have distinct numerator and output
slots within their respective pairs, and the first result overwrites
neither the second numerator nor the divisor. Both quotients use the
original two Newton iterations, zero-denominator handling and independent
BF16 rounding. The final integer bias still includes bit 16 for ties.
The BF16 store discards the low half directly. An FP32 destination would
require a separate mask. Unpaired operations keep the standard call.

Only the math thread uses the helpers. Other threads and host traces see
the original arithmetic calls. The adapter checks the TTNN version and
Wormhole operation, instruction and traversal headers. Product replay
also requires the pinned address modifier definition. Division requires
the pinned reciprocal implementation. Runtime path overrides or header
mismatches disable the affected helpers. The program hash records
`wormhole_bf16_mul_replay`, `wormhole_bf16_group_replay`,
`wormhole_bf16_exp_replay` and `wormhole_bf16_div_pair`. Group replay
checks the bundled fill API and implementation. Exponentiation checks the
unary traversal, compute API and polynomial implementation independently.

### Optional column broadcast multiplication

Pass `compile_flags=["--tt-fpu-broadcast-mul"]` to the TTNN backend or
`fpu_broadcast_mul=True` to `compile_ttl_module` to allow a different
BF16 multiplication path. The option defaults to false and participates
in the program hash. FPU multiplication can round differently from the
SFPU software rounding sequence, including for finite inputs. Check
the output against the application's tolerances before using this flag.

For an eligible Wormhole B0 kernel with default fidelity or HiFi4, the
adapter can replace separate CB copies, column broadcasts and SFPU
multiplies with `mul_tiles_bcast_cols`. The FPU reads each pair of CBs
directly. The pass checks the entire DST transaction, including later
reads and packs. Each load must have a single matching multiply, each
product needs a fresh slot, and no CB operation may interrupt the group.
The original indices, subblock step, subsequent math and DST fences
stay in place. Other broadcast axes, mixed precision, unsupported
consumers and `--no-ttl-fpu-binary-ops` retain the original arithmetic.

## Physical tiles

Inside a Tenstorrent PrimFunc, place `T.annotate_tile_shape((16, 32))`
before `T.Kernel` to select a uniform physical tile. The default is 32×32.
A shared allocation can omit `tt.tile_shape` or declare the same pair.
For independent layouts, use `T.annotate_tile_shape({A: (8, 32), C: (8, 32)})`.
Unlisted Tensor parameters and shared buffers then default to 32×32. Give
matching shared allocations `annotations={"tt.tile_shape": (8, 32)}`.
Each transfer must preserve physical tile shape. Elementwise operands
and their output must agree. Point transfers, broadcasts and collectives
require matching physical tiles at both endpoints. The payload must span
whole tiles. Gather and reduction temporaries inherit the source tile grid.

The physical shape determines the Tensor grid, DFB block size, page offsets
and TTNN ABI. For example, a 32×64 BF16 buffer with 16×32 tiles has two
rows and two columns of tiles, each of 1024 bytes.

With the default 32×32 tile, a rank-one copy has an implicit row and one
page index along the width. A slice `A[32:96]` starts at page 1 and spans
two pages. Leading batch axes of higher-rank Tensors have tile extent 1.

| Use | Physical dimensions |
| --- | --- |
| Dense rank-2 Tensor transfers through shared storage | Heights 1, 2, 4, 8, 16 or 32 and widths 16 or 32 |
| Shared elementwise operations and fills | 16×16, 16×32, 32×16, 32×32 or heights 1, 2, 4, 8 with width 32 |
| Shared BF16 and FP32 casts and transpose | 16×16, 32×32, 16×32 or 32×16. A direct BF16 to FP32 cast also supports 8×32 |
| Shared GEMM | H×32 by 32×32 for all supported H, plus the combinations below |
| Shared sum/max, with or without keepdims | Both axes for 16×16, 16×32, 32×16 and 32×32. Axis 1 for 8×32, including BF16 input and FP32 output |
| BF16/FP32 inter-core communication | Same physical shapes as shared elementwise operations |
| BFP arithmetic, fragments and accumulator GEMM | 32×32 |

A shared GEMM also supports 16×32 by 32×16, 32×32 by 32×16 and
32×16 by 16×32. With `transpose_B=True`, use H×32 by 32×32 or
16×32 by 16×32. Each output tile has the left M and effective right N
dimensions. The physical and logical K dimensions must both agree.
For example, `T.annotate_tile_shape({A: (16, 32), B: (32, 16), C: (16, 16)})`
and matching shared allocations express a 16×16 result per tile.

Keepdims reduction uses `T.reduce(a, c, "sum", 1, True)` with
logical result shape (M, 1), or axis 0 with shape (1, N). The result and
its Tensor export preserve the input tile shape. Only the first column or
row is logically visible. For a BF16 input and FP32 result, the reduction
consumes FP32 tiles. At heights of 16 or more the conversion uses the
compute typecast. For 8×32 tiles the data movement kernel places each
BF16 bit pattern in the high 16 bits of an FP32 element and clears the low
bits. This conversion also handles a direct shared BF16 to FP32 copy.
It preserves signed zeros, infinities and NaN payloads before arithmetic.

A shared vector result keeps the public Tensor and Device IR shape (L,).
In a vector reduction, TTL represents its layout as (1, L) with a leading
zero page index. Reducing axis 0 already yields a row, including for 16×32
and 32×16 tiles. Axis 1 leaves the values in column zero. Square tiles
use `ttl.transpose` to move that column to row zero. For 8×32, 16×32 and
32×16 tiles, a data movement kernel copies only the first column into
the output row. A 40×96 input with 8×32 tiles reduces to five vertical
pages and exports two horizontal pages. The vector length remains 40.
Copy-only vector kernels continue to use one page index.

For a rectangular transpose, both logical matrices must be tile-aligned.
For example, transposing 64×96 with 16×32 tiles changes the grid from 4×3
to 6×2. To exchange physical dimensions too, select 16×32 for the input
and 32×16 for the output and match the two shared allocations. This gives
a 3×4 output grid. Ordinary copies still require identical tile shapes.

[Device formation](../../../src/tenstorrent/transform/form_device_program.cc)
schedules [block repacking](repack.py) on BRISC in the same transaction
graph as computation and communication. Each operation follows its static
core guard and loop. A transfer can consume the result after publication.
A loop-carried result returns through the TRISC feedback buffer. The Device
verifier checks the producer, consumer, shape, multiplicity and ordering.

A direct rectangular transpose uses the input and output CBs. For example,
the 64×96 FP32 transpose above uses two 24 KiB blocks in a single iteration.
A row reduction writes its column block before BRISC fills the vector
output. A source shared with TRISC can require a separate snapshot to
preserve one reader per FIFO. All of these CBs participate in storage
planning. Scalar L1 traffic still has a device latency cost.

The pinned TT-Lang raw indexing assumes two 16×16 faces per face row.
On both targets the adapter [rewrites marked TTKernel offsets](../ttkernel_passes.py)
before EmitC using the actual tile height and number of 16-column strips
per block row. Widening preserves coordinates. Transpose exchanges them.
Compilation stops if the marked loop count changes.

Use aligned full tiles for non-default geometries except for the last
page of a vector reduction result.
Short 16-wide tiles, UINT8 and smaller BFP tiles require direct movement.
BFP payload accounting includes the mantissas and one exponent byte per
16 elements, with the exponent section rounded up to 16 bytes per tile.

DRAM reads into a compact circular buffer also require a physical page size
divisible by 32 bytes on Wormhole B0 or 64 bytes on Blackhole. This keeps the
low address bits of each DRAM source and L1 destination equal. For example,
2×16 UINT8 pages work on Wormhole B0, while 4×16 UINT8 pages work on both.
TTL emission rejects unsupported strides even when the logical payload fits
in L1. This restriction applies to reads from DRAM, including BFP storage.

To transfer smaller pages, set `T.annotate_memory_space({A: "l1"})`
and upload A with `memory_config=ttnn.L1_MEMORY_CONFIG`. Unlisted Tensors
stay in DRAM. L1 reads and all writes require 16-byte alignment on both
targets. This supports e.g. 1×16 UINT8 input windows and 8×32 BFP8_B
pages (272 bytes). A 1×16 BFP4_B page (24 bytes) still fails alignment.
The adapter checks the input memory space and uses each output's own
memory configuration. The caller must provide sufficient device L1.

Pass `tile=ttnn.Tile((16, 32))` when uploading the inputs in this example.
The adapter checks the physical dimensions and face order of inputs and
outputs, including preallocated outputs and default 32×32 tiles. TTNN must
expose the tile with both `transpose_of_faces` and `transpose_within_face`
set to false. A transposed physical layout needs a separate conversion.
Automatic allocation uses `ttnn.empty` for default tiles. For non-default
tiles, TTNN 0.77.0 provides `ttnn.allocate_tensor_on_device(spec, device)`.
The adapter passes a `ttnn.TensorSpec` with the logical shape, physical tile,
storage dtype and DRAM or L1 buffer type. Both routes allocate uninitialized
device storage. A preallocated output keeps its identity and skips allocation.

## Partial boundary pages

For rank-2 BF16 and FP32 shared computations with native 32×32 tiles,
the Tensor ABI keeps logical extents and the DFB uses a ceiling-divided
grid. For example, adding two 33×45 inputs writes four complete pages
to a TTNN Tensor with padded shape 64×64. TTNN exposes the 33×45 logical
result. The adapter checks the padded stride. A partial transfer must
end at the logical Tensor boundary so an export cannot overwrite a
neighboring slice. Page starts must remain tile-aligned.

For sum and max, the reader initializes the unused lanes along the reduced
axis to zero and negative infinity respectively. For shared GEMM it writes
zero to the unused K lanes of both operands, accounting for transpose B.
These stores use the reserved L1 block after the read barrier and before
publication. They do not mutate the caller's input. Independent output
lanes in elementwise and GEMM M/N tails need no reader stores.

A computed shared block needs fresh padding at its point of use. For
example, `exp(0)` contributes one to a sum if the input alone was padded.
For a partial contracted axis, BRISC copies the active region to a new
block and overwrites the inactive strip, including any NaNs. TRISC
consumes the returned block for that operand. The original remains
available to other consumers. This also handles a single input used for
both sum and max with conflicting padding requirements. The first compatible
use can consume the reader's padding directly and the other gets its own
copy. When a loop produces a new block each iteration, the padding copy
executes in that loop before the corresponding contraction.

The Device verifier checks the intermediate extent against the producer
of the acquired DFB transaction. Dynamic shapes, fragments with tails,
packed BFP and inter-core payloads with partial pages remain outside this path.
Query this subset with `shape_class="static_tail"` in `lower_capability`.

## Full-K FP32 accumulation

A zero-initialized FP32 fragment accepts BF16 input panels with a BF16 or
FP32 final output. FP32 input panels require FP32 output. A full-K block
product can transpose the right panel. The initial TTL plan stores the
product from DST to an FP32 circular buffer before an optional conversion
to BF16. A uniform
serial or pipelined K loop can instead keep its accumulator in DST across
updates and pack the final result directly to its output format. This path
requires two input waits, one update and two releases on each iteration.
The adapter verifies each physical CB against its own storage type.

A guarded core may also stream its reduction through an explicit DST
section. The zero-initialized accumulator must be updated by one static
serial loop starting at zero, with one wait per distinct input, one
non-transposed GEMM and one release per input at each iteration. This
requires native 32×32 tiles and at most four FP32 output tiles.
The stage count times the panel depth must equal the declared full K.
The verifier checks physical CBs, loop bounds, tile offsets and both
panel lifetimes before allowing a single final pack. No intermediate
panel product is converted to BF16. The uniform DST path and this
guarded case share the same resident loop emitter.
See the [panel schedule tests](../../../testing/python/tenstorrent/codegen/test_guarded_panel_gemm.py).

For guarded full-K products on Wormhole B0, the adapter can pack a
single-use BF16 result directly into the final send or output CB. FPU
binary operations are permitted with 32-bit DST when every eligible
operand is already a BF16 CB read. An FP32 operand retains the SFPU path.
After verifying the original full-K schedule, a single DST section
followed by a one-to-one reload and BF16 conversion can keep the result
in its original slots. Each SFPU rounding instruction runs after the
complete K reduction and before the first pack. The original allocation
budget still includes the private FP32 CB. Unsupported epilogues retain
the separate conversion. See the [guarded compute tests](../../../testing/python/tenstorrent/codegen/test_wormhole_guarded_compute.py).

For this folded transaction, the pinned TT-Lang lowering expands both
the long and short block initializers into the same shape setup. The
verified long initializer covers the setup across DST acquisition.
Wormhole B0 keeps the long initializer and any required operand or pack
reconfiguration at the branch boundary.

If the narrowed result immediately feeds a final pointwise add or
subtract on distinct, equally sized native BF16 buffers, the existing
hardware configuration also covers that binary section. The verifier
checks both inputs, every tile index, the output pack and the entire
sequence through the branch exit. In this case the adapter omits
`binary_op_init_common` and moves the operation-specific initializer
before the input waits. This initializer reads CB descriptors only.
The waits, reservations, DST synchronization and releases stay in order.
Unsupported consumers keep the original binary initialization.

For a verified group of two to four consecutive DST slots, the Wormhole
math thread records seven instructions per FP32-to-BF16 conversion
and replays them eight times per face. A register shift by −16 takes
bit 16 from the same vector used for the rounding bias. This saves a
second load from DST. The final AND with `0xffff0000` remains necessary
for the FP32 store. The adapter retains the original typecast initialization,
face traversal, register fences and pack. The SFPU uses replay slots 0
through 6. Matmul starts at slot 16. This optimization runs after TTKernel verification,
so it leaves the initial TTL and both data movement threads unchanged.

The instruction count depends on the LLK implementation. The adapter
requires TTNN 0.77.0 and checks the bundled Wormhole typecast, SFPU
instruction and unary traversal header digests. A missing or different header, a TT-Metal root override
(`TT_METAL_HOME` or `TT_METAL_RUNTIME_ROOT`) or another target keeps
the standard conversion. The capability is part of the program cache
key. Host traces and threads without the math replay macro keep the
typed TT-Metal calls as well.

These plans require native 32×32 tiles. Each DST section holds at most
four FP32 output tiles. When both full K panels are available, codegen
splits the output into consecutive row-major rectangles. A 96×96 block
uses three sections of three slots each. Each section completes K and
packs to its own range of the same reserved output CB. Consumers see one
push after the last section. An [explicit 3×3 grid](../../../testing/python/tenstorrent/codegen/test_tilelang_tenstorrent_mixed_precision_codegen.py)
can also assign a distinct 32×32 result to each core for a 96×96 product.

For a uniform K loop exceeding four FP32 or eight BF16 tiles, the default
strategy subblocks each panel and reserves one L1 block across all stages.
With matching input and accumulator types, `ttl.store` uses `accumulate`.
For BF16 inputs with FP32 accumulation, explicit `ttl.tile_matmul_block`
sections and `ttl.l1_acc_loop` keep panel casts out of the packer.
Each stage writes every absolute output address once. The first stage
overwrites the block. Following stages add their products in the packer.
Publication and disabling accumulation precede any final conversion.
A BF16 output with FP32 accumulation requires a private FP32 block.
The explicit L1 budget includes this block. Compressed BFP input panels
with BF16 accumulation retain the generic matmul path.

The [streaming tests](../../../testing/python/tenstorrent/codegen/test_streaming_l1_gemm.py)
check physical CBs, loop bounds, panel indices, pack addresses, mode changes
and final narrowing. TT-Lang must enable DST maximization and block matmul
and leave subblock synchronization disabled. A serial loop over multiple
output blocks on one core remains outside this proof.

The [host replay](../../../testing/python/tenstorrent/codegen/test_streaming_replay.py)
compiles the generated TRISC C++ body with a C++17 trace header.
The host executes the emitted loops and branches. A NumPy model then
applies the recorded tile addresses, physical CB bindings, DST operations,
L1 mode changes and BF16 rounding to ordered input panels. The tests
compare with a dense matrix product and inject faults in precision,
addresses and accumulation. This check excludes DMA execution, hardware
math fidelity, inter-thread synchronization and performance.
