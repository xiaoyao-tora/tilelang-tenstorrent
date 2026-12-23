"""Lower scheduled BRISC layout changes, padding and widening to L1 accesses."""

from .tails import emit_padding, for_rectangle


def emit_repack(emitter, call):
    b = emitter.bindings
    output = emitter.dfb_id(call.args[0])
    src = emitter.value_for_dfb_operand(call.args[1])
    dst = emitter.reserved.pop(output)
    shape = list(map(int, call.annotations["tt.input_shapes"][0]))
    kind = call.annotations["tt.compute_kind"].value
    transpose = kind == "transpose"
    padding = emitter.reader_padding.get(output)
    bf16 = str(emitter.groups[emitter.dfb_id(call.args[1])].element_dtype) == "bfloat16"
    typ = b.ir.BF16Type.get(emitter.context) if bf16 else b.ir.F32Type.get(emitter.context)
    if kind == "copy":
        # Copy the entire uncontracted dimension, including its hidden lanes.
        if padding is None or tuple(shape) != padding[0]:
            raise ValueError("BRISC padding copy needs a matching contracted operand")
        axis = padding[1]
        shape[1 - axis] = int(src.type.shape[1 - axis]) * 32

    def transfer(i, j):
        value = b.ttl.raw_element_read(typ, src, [i, j])
        if kind == "typecast":
            # BF16 is the high half of the FP32 representation. Preserve
            # every bit, including signed zeros and NaN payloads.
            i16 = b.ir.IntegerType.get_signless(16, emitter.context)
            i32 = b.ir.IntegerType.get_signless(32, emitter.context)
            f32 = b.ir.F32Type.get(emitter.context)
            raw = b.ir.Operation.create("builtin.unrealized_conversion_cast", results=[i16], operands=[value]).results[0]
            bits = b.arith.shli(b.arith.extui(i32, raw), b.arith.ConstantOp(i32, 16).result)
            value = b.ir.Operation.create("builtin.unrealized_conversion_cast", results=[f32], operands=[bits]).results[0]
        b.ttl.raw_element_write(dst, [j, i] if transpose else [i, j], value)

    loop = for_rectangle(emitter, [0, 0], shape, transfer)
    if transpose or kind == "typecast":
        # Preserve both layouts across physical CB allocation. A vector
        # transpose has a single source column and loses the inner loop.
        def layout(block):
            h, w = b.ttcore.ir.TileType.maybe_downcast(block.type.element_type).shape
            return [h, w * block.type.shape[1]]

        loop.attributes["tilelang.repack_layout"] = b.ir.DenseI64ArrayAttr.get([*layout(src), *layout(dst), shape[1], int(transpose)])
        emitter.repack_layouts += 1
    else:
        emit_padding(emitter, dst, padding, bf16)
    b.ttl.cb_push(emitter.cbs[output])
