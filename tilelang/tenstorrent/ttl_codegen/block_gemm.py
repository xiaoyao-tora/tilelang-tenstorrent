"""Full-K FP32 GEMMs embedded in a larger TRISC program."""

from __future__ import annotations

from dataclasses import dataclass

from tvm import tirx

from .. import transform
from .bindings import ensure_tensor_dialect
from .resources import column_values, family_descriptor_map, resource_alias_prologue, resolve_resource_operand, stream_selector


@dataclass(frozen=True)
class BlockGemm:
    lhs: int
    rhs: int
    m: int
    n: int
    k: int
    storage: str
    transpose_rhs: bool
    loops: tuple[tuple[int, int], ...]
    # How many enclosing loops reuse each panel from an earlier wait.
    panel_reuse: tuple[int, int]
    physical_cbs: tuple[int, ...] = ()
    # Nonzero only for a verified, loop-carried K reduction.
    stages: int = 0
    waits: tuple[int, ...] = ()
    releases: tuple[int, ...] = ()

    @property
    def slots(self):
        return self.m * self.n

    def subblocks(self):
        return fp32_subblocks(self.m, self.n)


def fp32_subblocks(m, n):
    """Consecutive output ranges, each fitting double-buffered FP32 DST."""
    width = min(4, n)
    height = 4 // width
    for row in range(0, m, height):
        for col in range(0, n, width):
            yield row, col, min(height, m - row), min(width, n - col)


@dataclass(frozen=True)
class BlockGemms:
    symbol: str
    blocks: tuple[BlockGemm, ...]

    @property
    def fp32(self):
        return True


def panel_update(loop):
    """Match a closed wait/update/release transaction with fixed streams."""
    if (
        loop.kind != tirx.ForKind.SERIAL
        or "tt.pipeline_stages" in loop.annotations
        or not isinstance(loop.min, tirx.IntImm)
        or int(loop.min) != 0
        or not isinstance(loop.extent, tirx.IntImm)
        or int(loop.extent) < 2
        or not isinstance(loop.body, tirx.SeqStmt)
        or len(loop.body.seq) != 5
    ):
        return None
    expected = ("dfb_wait", "dfb_wait", "gemm_update", "dfb_release", "dfb_release")
    for stmt, name in zip(loop.body.seq, expected, strict=True):
        if not isinstance(stmt, tirx.Evaluate) or not isinstance(stmt.value, tirx.Call) or str(stmt.value.op.name) != "tl.tt." + name:
            return None
        streams = stmt.value.args[:2] if name == "gemm_update" else stmt.value.args[:1]
        if any(stream_selector(x) is not None for x in streams):
            return None
    return loop.body.seq[2].value


def analyze_block_gemms(mod) -> BlockGemms | None:
    """Prove that each update covers an entire zero-initialized accumulator.

    A top-level panel loop counts as one update when every iteration consumes
    exactly one pair and the complete reduction fits in DST. Other serial
    loops must initialize their independent products in the same iteration.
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

    def statements(body, loops=()):
        # Each syntactic loop body has its own zero definitions. Even when
        # a unit-trip loop folds away, its definitions remain local here.
        zeros = set()
        for stmt in body.seq if isinstance(body, tirx.SeqStmt) else [body]:
            if (
                isinstance(stmt, tirx.For)
                and (loops or panel_update(stmt) is None)
                and stmt.kind == tirx.ForKind.SERIAL
                and "tt.pipeline_stages" not in stmt.annotations
                and isinstance(stmt.min, tirx.IntImm)
                and isinstance(stmt.extent, tirx.IntImm)
                and int(stmt.extent) > 0
            ):
                start = max(0, int(stmt.min))  # emit_for rebases negative loop counters.
                yield from statements(stmt.body, (*loops, (start, start + int(stmt.extent))))
            else:
                yield stmt, loops, zeros

    blocks = []
    for body in work_items(func.body):
        initialized, updated, covered = set(), set(), set()
        waits = {}
        for stmt, loops, zeros in statements(body):
            stages, consumes, releases = 0, (), ()
            if isinstance(stmt, tirx.For):
                call = panel_update(stmt)
                if call is None or loops:
                    return None
                stages = int(stmt.extent)
                consumes = tuple(resource(x.value.args[0], "dfb_stream") for x in stmt.body.seq[:2])
                releases = tuple(resource(x.value.args[0], "dfb_stream") for x in stmt.body.seq[3:])
            elif isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call):
                call = stmt.value
            else:
                return None
            name, args = str(call.op.name), call.args
            kind = call.annotations.get("tt.compute_kind")
            kind = str(getattr(kind, "value", kind))
            # TT-Lang folds unit-trip loops during canonicalization.
            bounds = tuple((lo, hi) for lo, hi in loops if hi - lo > 1)
            if name in ("tl.tt.dfb_wait", "tl.tt.dfb_release") and stream_selector(args[0]) is None:
                panel = resource(args[0], "dfb_stream")
                if name == "tl.tt.dfb_wait":
                    waits[panel] = bounds
                else:
                    waits.pop(panel, None)
            if loops and name in ("tl.tt.accumulator_init", "tl.tt.accumulator_materialize", "tl.tt.gemm_update"):
                return None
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
                acc = resource(args[0], "accumulator")
                if acc not in updated or str(target.storage_format) or tuple(map(int, target.tile_shape)) != (32, 32):
                    return None
                if str(target.element_dtype) not in ("float32", "bfloat16") or str(target.element_dtype) != str(
                    descriptors[acc].output_dtype
                ):
                    return None
            if kind == "gemm":
                return None
            if name not in ("tl.tt.compute_value_gemm", "tl.tt.gemm_update"):
                continue
            result = None
            transpose_rhs = False
            if name == "tl.tt.compute_value_gemm":
                transpose_rhs = bool(int(call.annotations["tt.transpose_b"]))
                if int(call.annotations["tt.transpose_a"]):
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
                if acc not in initialized or int(args[3]):
                    return None
                transpose_rhs = bool(int(args[4]))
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
            if transpose_rhs:
                r, n = n, r
            shape = (32 * m, 32 * n)
            if r != k or k * (stages or 1) != int(desc.full_k_tiles) or min(m, n) <= 0:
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
            if stages:
                panels = {lhs, rhs}
                if transpose_rhs or m * n > 4 or set(consumes) != panels or set(releases) != panels or panels.intersection(waits):
                    return None
                blocks.append(BlockGemm(lhs, rhs, m, n, k, storage, False, (), (0, 0), stages=stages, waits=consumes, releases=releases))
                continue
            if any(i not in waits or bounds[: len(waits[i])] != waits[i] for i in (lhs, rhs)):
                return None
            reuse = (len(bounds) - len(waits[lhs]), len(bounds) - len(waits[rhs]))
            blocks.append(BlockGemm(lhs, rhs, m, n, k, storage, transpose_rhs, bounds, reuse))
        if initialized != updated or (covered and covered != descriptors.keys()):
            return None
    return BlockGemms(str(func.attrs["global_symbol"]), tuple(blocks)) if blocks else None


def emit_block_gemm(emitter, a, b):
    """Publish FP32 directly from DST before resuming the ordinary epilogue."""
    ordinal = emitter.block_index
    plan = emitter.block_gemms.blocks[ordinal]
    emitter.block_index += 1
    if (emitter.dfb_id(a), emitter.dfb_id(b)) != (plan.lhs, plan.rhs):
        raise ValueError("full-K GEMM operands disagree with the verified plan")
    if not plan.stages:
        lhs, rhs = emitter.value_for_dfb_operand(a), emitter.value_for_dfb_operand(b)
    ttl, ir = emitter.bindings.ttl, emitter.bindings.ir
    typ = ir.RankedTensorType.get([plan.m, plan.n], emitter.type_converter.tile_type("float32", (32, 32)))
    cb = emitter.bind_private_cb(typ, block_count=1)
    # TT-Lang renumbers compiler-allocated DFBs before physical CB assignment.
    cb.owner.attributes["tilelang.gemm_result"] = ir.IntegerAttr.get(ir.IndexType.get(), ordinal)
    reserved = ttl.cb_reserve(typ, cb)

    if plan.stages:
        emit_resident_product(emitter, plan, reserved, typ)
    else:
        emit_fp32_subblocks(emitter, plan, lhs, rhs, reserved, typ, transpose_rhs=plan.transpose_rhs)
    ttl.cb_push(cb)
    return ttl.attach_cb(typ, ttl.cb_wait(typ, cb), cb)


def emit_fp32_subblocks(emitter, plan, lhs, rhs, reserved, typ, *, transpose_rhs=False):
    """Pack a full panel product directly to the reserved FP32 block."""
    from ttl.dialects.builtin import unrealized_conversion_cast

    ttl, ir = emitter.bindings.ttl, emitter.bindings.ir
    index = emitter.scalar.index_constant

    def panel(value, offsets, shape):
        if list(value.type.shape) == shape:
            return value
        ensure_tensor_dialect(emitter.bindings, emitter.context)
        view = ir.RankedTensorType.get(shape, value.type.element_type)
        return emitter.bindings.tensor.extract_slice(view, value, [], [], [], offsets, shape, [1, 1])

    for row, col, height, width in fp32_subblocks(plan.m, plan.n):
        x = panel(lhs, [row, 0], [height, plan.k])
        y = panel(rhs, [col, 0], [width, plan.k]) if transpose_rhs else panel(rhs, [0, col], [plan.k, width])
        section = ttl.dst_section()
        with ir.InsertionPoint(ir.Block.create_at_start(section.body, [])):
            ttl.tile_matmul_block(lhs.type.element_type, x, y, index(0), transpose_rhs=transpose_rhs)
            # Reuse DST from slot zero within a single output reservation.
            tile = unrealized_conversion_cast([typ.element_type], [])
            for slot in range(height * width):
                ttl.tile_store(tile, reserved, [index(row + slot // width), index(col + slot % width)], index(slot))
            ttl.yield_([])


def emit_resident_product(emitter, plan, reserved, out_type):
    """Stream all K panels through a single acquisition of the DST slots."""
    from ttl.dialects.builtin import unrealized_conversion_cast

    b = emitter.bindings
    ttl, ir = b.ttl, b.ir
    index = emitter.scalar.index_constant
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
