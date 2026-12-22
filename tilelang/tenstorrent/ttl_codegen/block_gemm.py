"""Full-K FP32 GEMMs embedded in a larger TRISC program."""

from __future__ import annotations

from dataclasses import dataclass

from tvm import tirx

from .. import transform
from .resources import column_values, family_descriptor_map, resource_alias_prologue, resolve_resource_operand


@dataclass(frozen=True)
class BlockGemm:
    lhs: int
    rhs: int
    m: int
    n: int
    k: int
    storage: str
    physical_cbs: tuple[int, ...] = ()

    @property
    def slots(self):
        return self.m * self.n


@dataclass(frozen=True)
class BlockGemms:
    symbol: str
    blocks: tuple[BlockGemm, ...]

    @property
    def fp32(self):
        return True


def analyze_block_gemms(mod) -> BlockGemms | None:
    """Prove that each update covers an entire zero-initialized accumulator.

    Per-Core bodies can be guarded. Within each body, require straight-line
    updates and match all the accumulator descriptors independently of the
    order in which other compute values and transport operations occur.
    """
    if not mod.attrs.get("tt.accumulator_families"):
        return None
    func = next(f for f in mod.functions.values() if str(f.attrs["tt.kernel_slot"]) == "trisc")
    req = func.attrs.get("tt.compute_requirements")
    if req is None or str(req.matmul_full_fp32) != "required" or str(req.destination_width) != "bits32_required":
        return None
    transform.VerifyTenstorrentDeviceIR()(mod)
    aliases = resource_alias_prologue(func)
    groups = {int(g.storage_group_id): g for g in mod.attrs["tt.dfb_storage_groups"]}
    values = family_descriptor_map(mod, "tt.compute_value_families", "value_id")

    # A family prototype describes the type. Version and accumulator IDs
    # belong to individual rows and can differ from the prototype.
    origins = {}
    for family in mod.attrs.get("tt.compute_value_families", ()):
        columns = [column_values(family.fields[key]) for key in ("value_id", "accumulator_id", "previous_value_id")]
        for value, acc, previous in zip(*columns, strict=True):
            if origins.setdefault(value, (acc, previous)) != (acc, previous):
                return None
    descriptors = family_descriptor_map(mod, "tt.accumulator_families", "accumulator_id")
    for family in mod.attrs["tt.accumulator_families"]:
        for acc in column_values(family.fields["accumulator_id"]):
            if int(descriptors[acc].full_k_tiles) != int(family.prototype.full_k_tiles):
                return None

    def resource(arg, kind):
        return resolve_resource_operand(arg, aliases, "tl.tt." + kind + "_ref").identifier

    def work_items(stmt):
        if isinstance(stmt, tirx.SeqStmt):
            for child in stmt.seq:
                yield from work_items(child)
        elif isinstance(stmt, tirx.IfThenElse):
            yield from work_items(stmt.then_case)
            if stmt.else_case is not None:
                yield from work_items(stmt.else_case)
        elif isinstance(stmt, tirx.SBlockRealize):
            if str(stmt.block.name_hint) == "root":
                yield from work_items(stmt.block.body)
            else:
                yield stmt.block.body
        elif not isinstance(stmt, tirx.Bind):
            yield stmt

    blocks = []
    for body in work_items(func.body):
        zeros, initialized, updated = set(), set(), set()
        covered = set()
        for stmt in body.seq if isinstance(body, tirx.SeqStmt) else [body]:
            if not isinstance(stmt, tirx.Evaluate) or not isinstance(stmt.value, tirx.Call):
                return None
            call = stmt.value
            name, args = str(call.op.name), call.args
            kind = call.annotations.get("tt.compute_kind")
            kind = str(getattr(kind, "value", kind))
            if name == "tl.tt.compute_value" and kind == "fill":
                expr = call.annotations.get("tt.expression")
                if isinstance(expr, tirx.FloatImm) and float(expr.value) == 0:
                    zeros.add(resource(args[0], "compute_value"))
            elif name == "tl.tt.accumulator_init":
                acc = resource(args[0], "accumulator")
                if acc in initialized:
                    return None
                initialized.add(acc)
            elif name == "tl.tt.accumulator_materialize":
                target = groups[resource(args[1], "dfb_stream")]
                if resource(args[0], "accumulator") not in updated or str(target.element_dtype) != "float32":
                    return None
            if kind == "gemm":
                return None
            if name not in ("tl.tt.compute_value_gemm", "tl.tt.gemm_update"):
                continue
            result = None
            if name == "tl.tt.compute_value_gemm":
                if int(call.annotations["tt.transpose_a"]) or int(call.annotations["tt.transpose_b"]):
                    return None
                out = resource(args[0], "compute_value")
                old = resource(args[3], "compute_value")
                acc, previous = origins[out]
                if old not in zeros or previous != old or origins[old] != (acc, -1):
                    return None
                result = values[out]
                if str(result.dtype) != "float32" or tuple(map(int, result.compute_tile_shape)) != (32, 32):
                    return None
                a, b = args[1:3]
            else:
                acc = resource(args[2], "accumulator")
                if acc not in initialized or int(args[3]) or int(args[4]):
                    return None
                updated.add(acc)
                a, b = args[:2]
            if acc in covered or acc not in descriptors:
                return None
            covered.add(acc)
            desc = descriptors[acc]
            lhs, rhs = resource(a, "dfb_stream"), resource(b, "dfb_stream")
            x, y = groups[lhs], groups[rhs]
            if lhs == rhs or any(tuple(map(int, g.tile_shape)) != (32, 32) or str(g.storage_format) for g in (x, y)):
                return None
            m, k = map(int, x.block_shape_in_tiles)
            r, n = map(int, y.block_shape_in_tiles)
            shape = (32 * m, 32 * n)
            if r != k or k != int(desc.full_k_tiles) or not 0 < m * n <= 4:
                return None
            if tuple(int(d.extent) for d in desc.accumulator_region.region) != shape:
                return None
            if result is not None and tuple(map(int, result.logical_shape)) != shape:
                return None
            storage = str(desc.input_dtype)
            if storage not in ("bfloat16", "float32") or any(str(g.element_dtype) != storage for g in (x, y)):
                return None
            if str(desc.accumulation_dtype) != "float32":
                return None
            blocks.append(BlockGemm(lhs, rhs, m, n, k, storage))
        if initialized != updated or (covered and covered != descriptors.keys()):
            return None
    return BlockGemms(str(func.attrs["global_symbol"]), tuple(blocks)) if blocks else None


def emit_block_gemm(emitter, a, b):
    """Publish FP32 directly from DST before resuming the ordinary epilogue."""
    from ttl.dialects.builtin import unrealized_conversion_cast

    ordinal = emitter.block_index
    plan = emitter.block_gemms.blocks[ordinal]
    emitter.block_index += 1
    if (emitter.dfb_id(a), emitter.dfb_id(b)) != (plan.lhs, plan.rhs):
        raise ValueError("full-K GEMM operands disagree with the verified plan")
    lhs, rhs = emitter.value_for_dfb_operand(a), emitter.value_for_dfb_operand(b)
    ttl, ir = emitter.bindings.ttl, emitter.bindings.ir
    typ = ir.RankedTensorType.get([plan.m, plan.n], emitter.type_converter.tile_type("float32", (32, 32)))
    index = emitter.scalar.index_constant
    cb = emitter.bind_private_cb(typ, block_count=1)
    # TT-Lang renumbers compiler-allocated DFBs before physical CB assignment.
    cb.owner.attributes["tilelang.gemm_result"] = ir.IntegerAttr.get(ir.IndexType.get(), ordinal)
    reserved = ttl.cb_reserve(typ, cb)
    section = ttl.dst_section()
    with ir.InsertionPoint(ir.Block.create_at_start(section.body, [])):
        ttl.tile_matmul_block(lhs.type.element_type, lhs, rhs, index(0))
        # As in emit_dst_gemm, tile_store reads the explicit DST slot. Do not
        # stage a BF16 matmul result and widen it after rounding.
        tile = unrealized_conversion_cast([typ.element_type], [])
        for slot in range(plan.slots):
            ttl.tile_store(tile, reserved, [index(slot // plan.n), index(slot % plan.n)], index(slot))
        ttl.yield_([])
    ttl.cb_push(cb)
    return ttl.attach_cb(typ, ttl.cb_wait(typ, cb), cb)
