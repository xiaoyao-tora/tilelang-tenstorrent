"""Wormhole checks and rewrites after TT-Lang schedules TTKernel, before EmitC."""


def run_wormhole_passes(module, bindings, *, full_fp32_k_tiles=None):
    """Apply target-specific passes to a lowered TTKernel module."""
    if full_fp32_k_tiles is not None:
        _verify_full_fp32_matmul(module, bindings, full_fp32_k_tiles)

    ir = bindings.ir
    fp32_buffers = set()
    bf16_buffers = set()
    for entry in module.operation.attributes["ttl.dfb_allocations"]:
        tile_type = bindings.ttcore.ir.TileType.maybe_downcast(ir.TypeAttr(entry["element_type"]).value)
        index = ir.IntegerAttr(entry["dfb_index"]).value
        if tile_type.data_type_as_int == int(bindings.ttcore.DataType.Float32):
            fp32_buffers.add(index)
        elif tile_type.data_type_as_int == int(bindings.ttcore.DataType.BFloat16):
            bf16_buffers.add(index)
    if not fp32_buffers:
        return
    _configure_fp32_transpose(module, ir, fp32_buffers)
    if bf16_buffers:
        _reconfigure_fp32_to_bf16_pack(module, bindings, fp32_buffers, bf16_buffers)


def _cb_index(cb, ir):
    return ir.IntegerAttr(cb.owner.attributes["arg_index"]).value


def _reconfigure_fp32_to_bf16_pack(module, bindings, fp32_buffers, bf16_buffers):
    """Order pending FP32 packs before init_sfpu changes the packer to BF16."""
    ir = bindings.ir
    pending = None
    inits = []

    def visit(op):
        nonlocal pending
        if op.name == "ttkernel.cb_push_back":
            pending = op
            return ir.WalkResult.ADVANCE
        # Only cross CB bookkeeping in the same block. A push publishes
        # the result but does not fence the packer's configuration registers.
        if op.name in ("ttkernel.cb_wait_front", "ttkernel.cb_pop_front", "ttkernel.cb_reserve_back"):
            return ir.WalkResult.ADVANCE
        if pending is not None and op.name == "ttkernel.init_sfpu" and pending.block == op.block:
            source, destination = op.operands
            if pending.operands[0] == source and _cb_index(source, ir) in fp32_buffers and _cb_index(destination, ir) in bf16_buffers:
                inits.append(op)
        pending = None
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    for init in inits:
        bindings.ttkernel.pack_reconfig_data_format(init.operands[1], loc=init.location, ip=ir.InsertionPoint(init))


def _hoist_fp32_transpose_init(init, ir):
    """Run the long init once per compiler-generated transpose loop."""
    loop = init.parent
    if loop.name != "scf.for" or not any(key in loop.attributes for key in ("ttl.subblock_loop_stride", "ttl.tile_loop_stride")):
        return

    # Repeating unpack hardware setup can clear SrcA_override while MATH
    # is still transposing the previous subblock's FP32 high and low halves.
    # Only move across a nonempty loop with the same CBs as its common init.
    bounds = [operand.owner for operand in loop.operands[:3]]
    if any(getattr(op, "name", None) != "arith.constant" for op in bounds):
        raise NotImplementedError("Wormhole FP32 transpose requires static tile loop bounds")
    lower, upper, step = (ir.IntegerAttr(op.attributes["value"]).value for op in bounds)
    if lower >= upper or step <= 0:
        return
    previous = None
    for view in loop.block.operations:
        if view.operation == loop:
            break
        previous = view.operation
    if previous is None or previous.name != "ttkernel.init_sfpu" or list(previous.operands) != list(init.operands):
        raise NotImplementedError("Wormhole FP32 transpose requires matching loop-invariant input and output CBs")

    source, destination = init.operands
    for view in init.block.operations:
        op = view.operation
        if op == init or op.name.startswith("arith."):
            continue
        if op.name in (
            "affine.linearize_index",
            "scf.yield",
            "ttkernel.tile_regs_acquire",
            "ttkernel.tile_regs_commit",
            "ttkernel.tile_regs_wait",
            "ttkernel.tile_regs_release",
        ):
            continue
        if op.name == "ttkernel.transpose_wh_tile" and op.operands[0] == source:
            continue
        if op.name in ("ttkernel.pack_tile", "ttkernel.pack_tile_block") and op.operands[1] == destination:
            continue
        raise NotImplementedError(f"Cannot hoist Wormhole FP32 transpose initialization across {op.name}")
    init.move_before(loop)


def _configure_fp32_transpose(module, ir, fp32_buffers):
    """Preserve FP32 input to transpose on the pinned TT-Lang revision."""
    attr_name = "ttl.unpack_to_dest_fp32"
    for function in module.body.operations:
        transpose_buffers = set()
        transpose_inits = []

        def visit(operation, transpose_buffers=transpose_buffers, transpose_inits=transpose_inits):
            if operation.name not in ("ttkernel.transpose_wh_tile", "ttkernel.transpose_wh_init"):
                return ir.WalkResult.ADVANCE
            index = _cb_index(operation.operands[0], ir)
            if index in fp32_buffers:
                if operation.name == "ttkernel.transpose_wh_init":
                    transpose_inits.append(operation)
                else:
                    transpose_buffers.add(index)
            return ir.WalkResult.ADVANCE

        function.operation.walk(visit)
        for init in transpose_inits:
            _hoist_fp32_transpose_init(init, ir)
        if transpose_buffers:
            # The pinned compiler selects FP32 DST but omits the transpose input
            # from its unpack set. The TT-Metal transpose needs both settings.
            attrs = function.attributes
            attrs[attr_name] = ir.DenseI32ArrayAttr.get(sorted(set(attrs[attr_name]) | transpose_buffers), module.context)


def _verify_full_fp32_matmul(module, bindings, expected_k_tiles):
    matmul_k_tiles = []

    def visit(operation):
        if operation.name == "ttkernel.matmul_block":
            dimension = operation.operands[-1].owner
            value = dimension.attributes["value"] if getattr(dimension, "name", None) == "arith.constant" else None
            matmul_k_tiles.append(bindings.ir.IntegerAttr(value).value if value is not None else None)
        return bindings.ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    if matmul_k_tiles != [expected_k_tiles]:
        raise NotImplementedError(f"TT-Lang could not keep all {expected_k_tiles} K tiles in one FP32 DST matmul")
