"""Neutralize incomplete reduction and matrix-product pages on the reader."""

from tvm import tirx

from .resources import resolve_resource_operand, resource_alias_prologue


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
            attrs = call.annotations
            kind = attrs["tt.compute_kind"].value
            if kind == "reduce":
                axes = (int(attrs["tt.reduce_axis"]),)
                reduction = attrs["tt.reduce_kind"].value
                value = {"sum": 0.0, "max": -float("inf"), "min": float("inf")}[reduction]
            elif kind == "gemm":
                axes = (1 - int(attrs["tt.transpose_a"]), int(attrs["tt.transpose_b"]))
                value = 0.0
            else:
                return
            for index, axis in enumerate(axes):
                shape = tuple(map(int, attrs["tt.input_shapes"][index]))
                if len(shape) != 2 or shape[axis] % 32 == 0:
                    continue
                stream = resolve_resource_operand(call.args[index + 1], aliases, "tl.tt.dfb_stream_ref").identifier
                group = groups[stream]
                if shape[axis] % int(group.tile_shape[axis]) == 0:
                    continue
                if tuple(map(int, group.tile_shape)) != (32, 32) or str(group.storage_format):
                    raise NotImplementedError("Neutral padding requires native 32x32 BF16 or FP32 tiles")
                item = (shape, axis, value)
                if plan.setdefault(stream, item) != item:
                    raise NotImplementedError("Conflicting padding requirements on one DFB stream require separate Tensor loads")

        tirx.stmt_functor.post_order_visit(func.body, visit)
    return plan


def emit_reader_padding(emitter, identifier, extents):
    """Overwrite only the inactive strip after the NoC barrier and before push."""
    shape, axis, neutral = emitter.reader_padding[identifier]
    if tuple(extents) != shape:
        raise NotImplementedError("A padded reduction or GEMM needs a full rank-2 Tensor load")
    group = emitter.groups[identifier]
    b = emitter.bindings
    constant = emitter.scalar.index_constant
    # RawElementWriteLowering peels this cast and stores the integer bits
    # directly. A floating arith.constant leaves an illegal cast in EmitC.
    bf16 = str(group.element_dtype) == "bfloat16"
    typ = b.ir.BF16Type.get(emitter.context) if bf16 else b.ir.F32Type.get(emitter.context)
    bits = {0.0: 0, -float("inf"): 0xFF800000, float("inf"): 0x7F800000}[neutral]
    integer = b.ir.IntegerType.get_signless(16 if bf16 else 32, emitter.context)
    raw = b.arith.ConstantOp(integer, bits >> 16 if bf16 else bits).result
    value = b.ir.Operation.create("builtin.unrealized_conversion_cast", results=[typ], operands=[raw]).results[0]
    end = [int(count) * 32 for count in group.block_shape_in_tiles]
    start = [0, 0]
    start[axis] = shape[axis]
    step = constant(1)
    rows = b.scf.ForOp(constant(start[0]), constant(end[0]), step, [])
    with b.ir.InsertionPoint(rows.body):
        cols = b.scf.ForOp(constant(start[1]), constant(end[1]), step, [])
        with b.ir.InsertionPoint(cols.body):
            b.ttl.raw_element_write(emitter.reserved[identifier], [rows.induction_variable, cols.induction_variable], value)
            b.scf.YieldOp([])
        b.scf.YieldOp([])
