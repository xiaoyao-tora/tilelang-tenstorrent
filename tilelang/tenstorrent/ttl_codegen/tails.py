"""Neutralize incomplete reduction and matrix-product pages before contraction."""

from tvm import tirx

from .resources import resolve_resource_operand, resource_alias_prologue


def operand_padding(call, index, group):
    attrs = call.annotations
    kind = attrs["tt.compute_kind"].value
    if kind == "reduce" and index == 0:
        axis = int(attrs["tt.reduce_axis"])
        neutral = {"sum": 0.0, "max": -float("inf"), "min": float("inf")}[attrs["tt.reduce_kind"].value]
    elif kind == "gemm" and index < 2:
        axis = (1 - int(attrs["tt.transpose_a"]), int(attrs["tt.transpose_b"]))[index]
        neutral = 0.0
    else:
        return None
    shape = tuple(map(int, attrs["tt.input_shapes"][index]))
    if len(shape) != 2 or shape[axis] % int(group.tile_shape[axis]) == 0:
        return None
    if tuple(map(int, group.tile_shape)) != (32, 32) or str(group.storage_format):
        raise NotImplementedError("Neutral padding requires native 32x32 BF16 or FP32 tiles")
    return shape, axis, neutral


def reader_padding(mod, groups):
    """Map static input streams to the axes whose padding participates in math.

    Elementwise lanes and outer GEMM axes are independent. TTNN hides those
    output lanes through the logical Tensor shape. Only contracted dimensions
    need neutral values, even when the host supplied nonzero or NaN padding.
    """
    plan = {}
    for func in mod.functions.values():
        if str(func.attrs["tt.kernel_slot"]) != "trisc":
            continue
        aliases = resource_alias_prologue(func)

        def visit(call, aliases=aliases):
            if not isinstance(call, tirx.Call) or call.op.name != "tl.tt.dfb_compute":
                return
            kind = call.annotations["tt.compute_kind"].value
            for index in range({"reduce": 1, "gemm": 2}.get(kind, 0)):
                shape = call.annotations["tt.input_shapes"][index]
                if len(shape) != 2 or all(int(d) % 32 == 0 for d in shape):
                    continue
                stream = resolve_resource_operand(call.args[index + 1], aliases, "tl.tt.dfb_stream_ref").identifier
                group = groups[stream]
                item = operand_padding(call, index, group)
                if item is None:
                    continue
                # Formation assigns incompatible uses to separate streams.
                # Never let an old or manually modified module silently sum
                # uninitialized lanes.
                if str(group.producer_slot) == "trisc" or plan.setdefault(stream, item) != item:
                    raise ValueError("Contracted tail is missing its scheduled padding copy")

        tirx.stmt_functor.post_order_visit(func.body, visit)
    return plan


def emit_reader_padding(emitter, identifier, extents):
    """Overwrite only the inactive strip after the NoC barrier and before push."""
    padding = emitter.reader_padding[identifier]
    if tuple(extents) != padding[0]:
        raise NotImplementedError("A padded reduction or GEMM needs a full rank-2 Tensor load")
    emit_padding(emitter, emitter.reserved[identifier], padding, str(emitter.groups[identifier].element_dtype) == "bfloat16")


def emit_padding(emitter, block, padding, bf16):
    shape, axis, neutral = padding
    b = emitter.bindings
    # RawElementWriteLowering peels this cast and stores the integer bits
    # directly. A floating arith.constant leaves an illegal cast in EmitC.
    typ = b.ir.BF16Type.get(emitter.context) if bf16 else b.ir.F32Type.get(emitter.context)
    bits = {0.0: 0, -float("inf"): 0xFF800000, float("inf"): 0x7F800000}[neutral]
    integer = b.ir.IntegerType.get_signless(16 if bf16 else 32, emitter.context)
    raw = b.arith.ConstantOp(integer, bits >> 16 if bf16 else bits).result
    value = b.ir.Operation.create("builtin.unrealized_conversion_cast", results=[typ], operands=[raw]).results[0]
    end = [int(count) * 32 for count in block.type.shape]
    start = [0, 0]
    start[axis] = shape[axis]
    for_rectangle(emitter, start, end, lambda i, j: b.ttl.raw_element_write(block, [i, j], value))


def for_rectangle(emitter, start, end, body):
    b = emitter.bindings
    constant = emitter.scalar.index_constant
    step = constant(1)
    rows = b.scf.ForOp(constant(start[0]), constant(end[0]), step, [])
    with b.ir.InsertionPoint(rows.body):
        cols = b.scf.ForOp(constant(start[1]), constant(end[1]), step, [])
        with b.ir.InsertionPoint(cols.body):
            body(rows.induction_variable, cols.induction_variable)
            b.scf.YieldOp([])
        b.scf.YieldOp([])
    return rows
