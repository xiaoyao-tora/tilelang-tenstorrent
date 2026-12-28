"""Use the completed streaming GEMM as an ordinary BF16 compute value."""

from __future__ import annotations

from dataclasses import dataclass
import struct

from tvm import tirx

from .expression import _BINARY, _UNARY
from .resources import resolve_resource_operand


@dataclass(frozen=True)
class GemmEpilogue:
    result: int
    output: int
    elided: int | None
    # Device-side trace used only for checking the lowered instructions.
    # A missing DFB ID denotes the compiler-owned sum buffer.
    events: tuple[tuple[str, int | None, tuple | None], ...]


def fill_literal(value):
    """Compare fill operands at the exact FP32 precision used by TTKernel."""
    return ("literal", struct.pack("<f", float(value)))


def _pointwise(expr):
    if str(expr.dtype) != "bfloat16":
        return False
    if isinstance(expr, tirx.FloatImm):
        return True
    if type(expr) in _BINARY:
        return _pointwise(expr.a) and _pointwise(expr.b)
    if isinstance(expr, tirx.Call):
        name = str(expr.op.name)
        if name in ("tl.tt.compute_value_operand", "tl.tt.dfb_operand"):
            return True
        return name in _UNARY and _pointwise(expr.args[0])
    return False


def matches_epilogue(body, mod):
    """Conservatively filter candidates before the per-core Device proof."""
    if not isinstance(body, tirx.SeqStmt) or len(body.seq) <= 4:
        return False
    seq = body.seq
    loop = seq[2]
    if (
        not isinstance(loop, tirx.For)
        or loop.kind != tirx.ForKind.SERIAL
        or loop.annotations
        or not isinstance(loop.body, tirx.SeqStmt)
        or len(loop.body.seq) != 7
    ):
        return False
    if not all(isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call) for stmt in (*seq[:2], *seq[3:], *loop.body.seq)):
        return False
    if seq[0].value.op.name != "tl.tt.compute_value" or seq[1].value.op.name != "tl.tt.compute_value_state_init":
        return False
    update = loop.body.seq[3].value
    if update.op.name != "tl.tt.compute_value_gemm" or seq[3].value.op.name != "tl.tt.compute_value_state_result":
        return False
    if any(int(update.annotations.get(key, 0)) for key in ("tt.transpose_a", "tt.transpose_b")):
        return False
    families = mod.attrs["tt.accumulator_families"]
    if len(families) != 1:
        return False
    desc = families[0].prototype
    shape = tuple(int(r.extent) for r in desc.accumulator_region.region)
    if (
        any(str(dtype) != "bfloat16" for dtype in (desc.input_dtype, desc.accumulation_dtype, desc.output_dtype))
        or len(shape) != 2
        or any(d % 32 for d in shape)
    ):
        return False
    if any(
        str(g.storage_format) or str(g.element_dtype) != "bfloat16" or tuple(map(int, g.tile_shape)) != (32, 32)
        for g in mod.attrs["tt.dfb_storage_groups"]
    ):
        return False
    stores = 0
    for stmt in seq[4:]:
        call = stmt.value
        if call.op.name in ("tl.tt.dfb_wait", "tl.tt.dfb_reserve", "tl.tt.dfb_release"):
            continue
        store = call.op.name == "tl.tt.dfb_compute"
        if not store and call.op.name != "tl.tt.compute_value":
            return False
        kind = call.annotations["tt.compute_kind"].value
        if stores:
            if not store or stores != 1 or kind != "copy" or len(call.args) != 2:
                return False
        elif kind != "elementwise" or "tt.value_inputs" not in call.annotations or not _pointwise(call.annotations["tt.expression"]):
            return False
        if any(tuple(map(int, grid)) != shape for grid in call.annotations.get("tt.input_shapes", ())):
            return False
        stores += store
    return stores > 0


def forward_terminal_copy(tail, aliases):
    """Forward a private, single-use result to the writer, preserving all other Device statements."""

    def dfb(arg):
        return resolve_resource_operand(arg, aliases, "tl.tt.dfb_stream_ref").identifier

    # Device verification permits one store followed by an optional export copy.
    stores = [stmt.value for stmt in tail if stmt.value.op.name == "tl.tt.dfb_compute"]
    output = stores[-1].args[0]
    dest = dfb(output)
    if len(stores) == 1:
        return tail, dest, None
    first, copy = stores
    temp = dfb(first.args[0])
    if str(copy.annotations["tt.compute_kind"].value) != "copy" or len(copy.args) != 2 or dfb(copy.args[1]) != temp:
        raise ValueError("Expected a terminal copy of the GEMM epilogue")
    forwarded = []
    for stmt in tail:
        call = stmt.value
        if call.op.name != "tl.tt.compute_value":
            target = dfb(call.args[0])
            if target == dest:
                continue
            if target == temp:
                if call.op.name in ("tl.tt.dfb_wait", "tl.tt.dfb_release"):
                    continue
                call = tirx.Call(call.dtype, call.op, [output, *call.args[1:]], call.annotations, call.span)
                stmt = tirx.Evaluate(call, call.span)
        forwarded.append(stmt)
    return tuple(forwarded), dest, temp


def analyze_epilogue(body, aliases):
    """Read the original Device SSA and sync events for comparison with TTKernel.

    CB acquisition order is independent of the expression's ordered (and
    possibly repeated) operands. Private result binding is the only added
    transaction. Nothing in this trace drives code generation.
    """

    def dfb(arg):
        return resolve_resource_operand(arg, aliases, "tl.tt.dfb_stream_ref").identifier

    def value(arg):
        return resolve_resource_operand(arg, aliases, "tl.tt.compute_value_ref").identifier

    result = value(body.seq[3].value.args[0])
    tail, output, elided = forward_terminal_copy(body.seq[4:], aliases)
    values = {result: ("cb", None)}
    events = [("tl.tt.dfb_wait", None, None)]

    def expression(expr, call):
        if isinstance(expr, tirx.FloatImm):
            return fill_literal(expr.value)
        if type(expr) in _BINARY:
            return (_BINARY[type(expr)], expression(expr.a, call), expression(expr.b, call))
        if isinstance(expr, tirx.Call):
            name = expr.op.name
            if name == "tl.tt.dfb_operand":
                return ("cb", dfb(call.args[1 + int(expr.args[0])]))
            if name == "tl.tt.compute_value_operand":
                return values[value(call.annotations["tt.value_inputs"][int(expr.args[0])])]
            if name in _UNARY:
                return (_UNARY[name], expression(expr.args[0], call))
        raise NotImplementedError(f"Unsupported BF16 pointwise verification for {expr}")

    for stmt in tail:
        call = stmt.value
        name = str(call.op.name)
        if name == "tl.tt.compute_value":
            values[value(call.args[0])] = expression(call.annotations["tt.expression"], call)
        elif name == "tl.tt.dfb_compute":
            expr = call.annotations.get("tt.expression")
            expected = expression(expr, call) if expr is not None else ("cb", dfb(call.args[1]))
            events.append((name, dfb(call.args[0]), expected))
        else:
            events.append((name, dfb(call.args[0]), None))
    events.append(("tl.tt.dfb_release", None, None))
    return GemmEpilogue(result, output, elided, tuple(events))


def emit_epilogue(emitter, plan, partial, tail):
    """Replay ordinary Device statements with one new binding at the K boundary."""
    ttl = emitter.bindings.ttl
    typ = emitter.type_converter.block_type(emitter.groups[plan.output])
    with emitter._isolated_transient_state():
        emitter.compute_values[plan.epilogue.result] = ttl.attach_cb(typ, ttl.cb_wait(typ, partial), partial)
        for stmt in tail:
            emitter.emit_statement(stmt)
        ttl.cb_pop(partial)
