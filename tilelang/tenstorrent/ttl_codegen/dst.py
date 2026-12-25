"""Prove and emit a full streaming K reduction using DST or Packer L1."""

from __future__ import annotations

from dataclasses import dataclass

from tvm import tirx

from .. import transform
from .block_gemm import emit_fp32_subblocks
from .gemm_epilogue import GemmEpilogue, analyze_epilogue, emit_epilogue, forward_terminal_copy, matches_epilogue
from .resources import resource_alias_prologue, resolve_resource_operand


@dataclass(frozen=True)
class DstGemm:
    symbol: str
    lhs: int
    rhs: int
    output: int
    stages: int
    m: int
    n: int
    k: int
    storage: str
    output_storage: str
    fp32: bool
    waits: tuple[int, int]
    releases: tuple[int, int]
    target_arch: str
    output_loops: tuple[int, ...] = ()
    epilogue: GemmEpilogue | None = None
    # Filled only after TT-Lang has assigned physical indices to ttl.bind_cb.
    physical_cbs: tuple[tuple[int, int], ...] = ()
    partial_cb: int | None = None

    @property
    def use_l1(self):
        return self.slots > (4 if self.fp32 else 8)

    @property
    def private_partial(self):
        return self.use_l1 and self.fp32 and self.output_storage == "bfloat16"

    @property
    def buffer_tiles(self):
        sizes = {self.lhs: self.m * self.k, self.rhs: self.k * self.n, self.output: self.slots}
        if self.epilogue:
            for _, dfb, _ in self.epilogue.events:
                if dfb is not None:
                    sizes.setdefault(dfb, self.slots)
        return sizes

    @property
    def slots(self):
        return self.m * self.n


def _streaming_body(func):
    """Find the per-output reduction, keeping the independent iteration counts."""
    body = func.body
    if isinstance(body, tirx.SBlockRealize) and str(body.block.name_hint) == "root":
        body = body.block.body
    items = body.seq if isinstance(body, tirx.SeqStmt) else [body]
    work = [stmt for stmt in items if not isinstance(stmt, tirx.Bind)]
    if len(work) != 1 or not isinstance(work[0], tirx.SBlockRealize):
        return None, ()
    body = work[0].block.body
    loops = []
    while isinstance(body, tirx.For):
        if body.kind != tirx.ForKind.SERIAL or body.annotations or not isinstance(body.extent, tirx.IntImm):
            return None, ()
        loops.append(int(body.extent))
        body = body.body
    return body, tuple(loops)


def _native_bf16_reduction(mod, loop):
    # Compressed panels and transposes still use ordinary matmul. Both
    # resident and subblocked schedules require complete native tiles.
    families = mod.attrs["tt.accumulator_families"]
    if len(families) != 1 or not isinstance(loop.body, tirx.SeqStmt) or len(loop.body.seq) != 5:
        return False
    desc = families[0].prototype
    region = desc.accumulator_region.region
    if str(desc.accumulation_dtype) != "bfloat16" or len(region) != 2 or any(int(axis.extent) % 32 for axis in region):
        return False
    update = loop.body.seq[2]
    if not isinstance(update, tirx.Evaluate) or not isinstance(update.value, tirx.Call) or str(update.value.op.name) != "tl.tt.gemm_update":
        return False
    if int(update.value.args[3]) or int(update.value.args[4]):
        return False
    return all(not str(g.storage_format) and tuple(map(int, g.tile_shape)) == (32, 32) for g in mod.attrs["tt.dfb_storage_groups"])


def analyze_dst_gemm(mod) -> DstGemm | None:
    strategy = str(mod.attrs.get("tt.gemm_accumulation", "default"))
    if strategy not in ("default", "dst"):
        raise ValueError("tt.gemm_accumulation must be default or dst")
    if strategy == "dst":
        # Codegen can be invoked directly on a modified Device module.
        transform.VerifyTenstorrentDeviceIR()(mod)
    elif not mod.attrs.get("tt.accumulator_families"):
        return None

    func = next(f for f in mod.functions.values() if str(f.attrs["tt.kernel_slot"]) == "trisc")
    reduction, output_loops = _streaming_body(func)
    with_epilogue = matches_epilogue(reduction, mod)
    if strategy == "default":
        requirements = func.attrs.get("tt.compute_requirements")
        if requirements is None:
            return None
        if not with_epilogue:
            if not isinstance(reduction, tirx.SeqStmt) or len(reduction.seq) != 4:
                return None
            loop = reduction.seq[1]
            if not isinstance(loop, tirx.For) or loop.kind != tirx.ForKind.SERIAL:
                return None
            if str(requirements.matmul_full_fp32) != "required" and not _native_bf16_reduction(mod, loop):
                return None
        transform._verify_streaming_gemm(mod)

    if not isinstance(reduction, tirx.SeqStmt):
        raise ValueError("DST GEMM requires a single uniform TRISC reduction")
    aliases = resource_alias_prologue(func)

    def dfb(stmt, pos=0):
        return resolve_resource_operand(stmt.value.args[pos], aliases, "tl.tt.dfb_stream_ref").identifier

    def acc(stmt, pos=0):
        return resolve_resource_operand(stmt.value.args[pos], aliases, "tl.tt.accumulator_ref").identifier

    epilogue = None
    if with_epilogue:
        epilogue = analyze_epilogue(reduction, aliases)
        loop = reduction.seq[2]
        _, wait0, wait1, update, _, release0, release1 = loop.body.seq
        lhs, rhs, output = dfb(update, 1), dfb(update, 2), epilogue.output
    else:
        if len(reduction.seq) != 4:
            raise ValueError("Unsupported streaming GEMM epilogue")
        init, loop, reserve, store = reduction.seq
        wait0, wait1, update, release0, release1 = loop.body.seq
        lhs, rhs, output = dfb(update), dfb(update, 1), dfb(store, 1)
        if not (acc(init) == acc(update, 2) == acc(store)):
            raise ValueError("DST GEMM requires a single accumulator")
        if dfb(reserve) != output:
            raise ValueError("DST GEMM must reserve its materialized output")
    waits = (dfb(wait0), dfb(wait1))
    releases = (dfb(release0), dfb(release1))
    # The verifier fixes the two waits before the GEMM and the two releases
    # after it. Their order within either pair is independent of operand order.
    panels = {lhs, rhs}
    if lhs == rhs or set(waits) != panels or set(releases) != panels:
        raise ValueError("DST GEMM requires one wait and one release per distinct input panel")
    if output in panels:
        raise ValueError("DST GEMM requires a separate reservation for the materialized output")
    groups = {int(group.storage_group_id): group for group in mod.attrs["tt.dfb_storage_groups"]}
    a, b, c = (groups[i] for i in (lhs, rhs, output))
    if any(tuple(map(int, g.tile_shape)) != (32, 32) or str(g.storage_format) for g in (a, b, c)):
        raise ValueError("DST GEMM requires three distinct DFBs with native 32x32 tiles")
    m, k = map(int, a.block_shape_in_tiles)
    n = int(b.block_shape_in_tiles[1])
    stages = int(loop.extent)
    storage = str(a.element_dtype)
    if tuple(map(int, b.block_shape_in_tiles)) != (k, n) or tuple(map(int, c.block_shape_in_tiles)) != (m, n):
        raise ValueError("DST GEMM requires compatible M/N/K panel and output shapes")
    output_storage = str(c.element_dtype)
    if str(b.element_dtype) != storage:
        raise ValueError("DST GEMM requires matching input storage precision")
    fp32 = str(func.attrs["tt.compute_requirements"].destination_width) == "bits32_required"
    for family in mod.attrs["tt.accumulator_families"]:
        desc = family.prototype
        if tuple(int(r.extent) for r in desc.accumulator_region.region) != (32 * m, 32 * n) or int(desc.full_k_tiles) != stages * k:
            raise ValueError("DST GEMM panels must cover the full accumulator and K reduction")
        if str(desc.input_dtype) != storage or str(desc.output_dtype) != output_storage:
            raise ValueError("DST GEMM storage precision disagrees with the accumulator")
        if str(desc.accumulation_dtype) != ("float32" if fp32 else "bfloat16"):
            raise ValueError("DST GEMM destination width disagrees with accumulator precision")
    return DstGemm(
        str(func.attrs["global_symbol"]),
        lhs,
        rhs,
        output,
        stages,
        m,
        n,
        k,
        storage,
        output_storage,
        fp32,
        waits,
        releases,
        str(mod.attrs["tt.target_arch"]),
        output_loops,
        epilogue,
    )


def emit_dst_gemm(emitter, plan: DstGemm):
    """Execute one full reduction in each independent output iteration."""
    b = emitter.bindings
    index = emitter.scalar.index_constant

    destination = emitter.cbs[plan.output]
    tail = ()
    if plan.epilogue:
        body, _ = _streaming_body(emitter.function)
        tail = body.seq[4:]
        if plan.epilogue.elided is not None:
            tail, _, _ = forward_terminal_copy(tail, emitter.aliases)
        typ = emitter.type_converter.block_type(emitter.groups[plan.output])
        destination = emitter.bind_private_cb(typ, block_count=1)
        destination.owner.attributes["tilelang.l1_partial"] = b.ir.UnitAttr.get()

    def emit_block(depth):
        if depth == len(plan.output_loops):
            emit = _emit_l1_gemm if plan.use_l1 else _emit_resident_gemm
            emit(emitter, plan, destination)
            if plan.epilogue:
                emit_epilogue(emitter, plan, destination, tail)
            return
        # DMA retains the actual slice indices. TRISC only consumes the
        # ordered stream of panels, so its counters can start at zero.
        loop = b.scf.ForOp(index(0), index(plan.output_loops[depth]), index(1), [])
        with b.ir.InsertionPoint(loop.body):
            emit_block(depth + 1)
            b.scf.YieldOp([])

    emit_block(0)


def _emit_resident_gemm(emitter, plan, output):
    from ttl.dialects.builtin import unrealized_conversion_cast

    b = emitter.bindings
    ttl, ir = b.ttl, b.ir
    out_type = emitter.type_converter.block_type(emitter.groups[plan.output])
    index = emitter.scalar.index_constant
    reserved = ttl.cb_reserve(out_type, output)
    section = ttl.dst_section()
    with ir.InsertionPoint(ir.Block.create_at_start(section.body, [])):
        loop = b.scf.ForOp(index(0), index(plan.stages), index(1), [])
        with ir.InsertionPoint(loop.body):
            panels = {i: ttl.cb_wait(emitter.type_converter.block_type(emitter.groups[i]), emitter.cbs[i]) for i in plan.waits}
            ttl.tile_matmul_block(panels[plan.lhs].type.element_type, panels[plan.lhs], panels[plan.rhs], index(0))
            for i in plan.releases:
                ttl.cb_pop(emitter.cbs[i])
            b.scf.YieldOp([])
        # Follow TT-Lang ConvertTTLComputeToSCF for reductions. The result
        # lives in the explicit DST slot across the SCF region boundary.
        tile = unrealized_conversion_cast([out_type.element_type], [])
        for slot in range(plan.slots):
            ttl.tile_store(tile, reserved, [index(slot // plan.n), index(slot % plan.n)], index(slot))
        ttl.yield_([])
    ttl.cb_push(output)


def _emit_l1_gemm(emitter, plan, output):
    """Reserve once. The first panel overwrites and the rest accumulate in L1."""
    b = emitter.bindings
    ttl, ir = b.ttl, b.ir
    index = emitter.scalar.index_constant
    out_type = emitter.type_converter.block_type(emitter.groups[plan.output])
    cb, acc_type = output, out_type
    if plan.private_partial:
        acc_type = ir.RankedTensorType.get([plan.m, plan.n], emitter.type_converter.tile_type("float32", (32, 32)))
        cb = emitter.bind_private_cb(acc_type, block_count=1)
        cb.owner.attributes["tilelang.l1_partial"] = ir.UnitAttr.get()

    reserved = ttl.cb_reserve(acc_type, cb)
    loop = b.scf.ForOp(index(0), index(plan.stages), index(1), [])
    with ir.InsertionPoint(loop.body):
        panels = {}
        for i in plan.waits:
            typ = emitter.type_converter.block_type(emitter.groups[i])
            panels[i] = ttl.attach_cb(typ, ttl.cb_wait(typ, emitter.cbs[i]), emitter.cbs[i])
        lhs, rhs = panels[plan.lhs], panels[plan.rhs]
        if plan.fp32 and plan.storage == "bfloat16":
            # ttl.matmul requires matching element types. Widening the panels
            # would also accumulate their packs while Packer L1 is enabled.
            # Use TT-Lang's loop marker and pack only FP32 products instead.
            loop.attributes["ttl.l1_acc_loop"] = ir.UnitAttr.get()
            emit_fp32_subblocks(emitter, plan, lhs, rhs, reserved, acc_type)
        else:
            ttl.store(ttl.matmul(acc_type, lhs, rhs), reserved, accumulate=True)
        for i in plan.releases:
            ttl.cb_pop(emitter.cbs[i])
        b.scf.YieldOp([])
    ttl.cb_push(cb)
    if plan.private_partial:
        final = ttl.attach_cb(acc_type, ttl.cb_wait(acc_type, cb), cb)
        out = ttl.cb_reserve(out_type, output)
        ttl.store(ttl.typecast(out_type, final), out)
        ttl.cb_push(output)
        ttl.cb_pop(cb)
