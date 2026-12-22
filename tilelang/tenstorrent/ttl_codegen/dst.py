"""Prove and emit a complete DST-resident GEMM."""

from __future__ import annotations

from dataclasses import dataclass

from tvm import tirx

from .. import transform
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
    # Filled only after TT-Lang has assigned physical indices to ttl.bind_cb.
    physical_cbs: tuple[tuple[int, int], ...] = ()

    @property
    def slots(self):
        return self.m * self.n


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
    body = func.body
    if isinstance(body, tirx.SBlockRealize) and str(body.block.name_hint) == "root":
        body = body.block.body
    items = body.seq if isinstance(body, tirx.SeqStmt) else [body]
    work = [stmt for stmt in items if not isinstance(stmt, tirx.Bind)]
    uniform = len(work) == 1 and isinstance(work[0], tirx.SBlockRealize)
    if strategy == "default":
        # Serial and pipelined producers can feed a static full-K reduction
        # without spilling partial sums into a loop-carried CB. Select this
        # only for a hard FP32 requirement. Keep the original Device IR intact.
        requirements = func.attrs.get("tt.compute_requirements")
        if not uniform or requirements is None or str(requirements.matmul_full_fp32) != "required":
            return None
        reduction = work[0].block.body
        if not isinstance(reduction, tirx.SeqStmt) or len(reduction.seq) != 4:
            return None
        loop = reduction.seq[1]
        if not isinstance(loop, tirx.For) or loop.kind != tirx.ForKind.SERIAL:
            return None
        # Require the same proof of the transaction and per-Core lifetimes.
        transform.VerifyTenstorrentDeviceIR()(mod.with_attr("tt.gemm_accumulation", "dst"))

    if not uniform:
        raise ValueError("DST GEMM requires a single uniform TRISC reduction")
    aliases = resource_alias_prologue(func)
    init, loop, reserve, store = work[0].block.body.seq
    wait0, wait1, update, release0, release1 = loop.body.seq

    def dfb(stmt, pos=0):
        return resolve_resource_operand(stmt.value.args[pos], aliases, "tl.tt.dfb_stream_ref").identifier

    def acc(stmt, pos=0):
        return resolve_resource_operand(stmt.value.args[pos], aliases, "tl.tt.accumulator_ref").identifier

    lhs, rhs, output = dfb(update), dfb(update, 1), dfb(store, 1)
    if not (acc(init) == acc(update, 2) == acc(store)):
        raise ValueError("DST GEMM requires a single accumulator")
    waits = (dfb(wait0), dfb(wait1))
    releases = (dfb(release0), dfb(release1))
    # The verifier fixes the two waits before the GEMM and the two releases
    # after it. Their order within either pair is independent of operand order.
    panels = {lhs, rhs}
    if lhs == rhs or set(waits) != panels or set(releases) != panels:
        raise ValueError("DST GEMM requires one wait and one release per distinct input panel")
    if dfb(reserve) != output or output in panels:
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
    return DstGemm(str(func.attrs["global_symbol"]), lhs, rhs, output, stages, m, n, k, storage, output_storage, fp32, waits, releases)


def emit_dst_gemm(emitter, plan: DstGemm):
    """Emit the entire TRISC region without creating a loop-carried state CB."""
    from ttl.dialects.builtin import unrealized_conversion_cast

    b = emitter.bindings
    ttl, ir = b.ttl, b.ir
    output = emitter.cbs[plan.output]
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
