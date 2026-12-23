"""TTKernel and EmitC checks and rewrites for the pinned TT-Lang compiler."""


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
    for function in module.body.operations:
        _configure_fp32_transpose(function, ir, fp32_buffers)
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
        # Disabling L1 accumulation and CB bookkeeping do not reconfigure
        # the packer's data format. The final narrowing still needs a fence.
        if op.name == "ttkernel.pack_reconfig_l1_acc":
            flag = op.operands[0].owner
            if getattr(flag, "name", None) == "arith.constant" and int(flag.attributes["value"]) == 0:
                return ir.WalkResult.ADVANCE
        if op.name in ("ttkernel.cb_wait_front", "ttkernel.cb_pop_front", "ttkernel.cb_reserve_back"):
            return ir.WalkResult.ADVANCE
        if pending is not None and op.name == "ttkernel.init_sfpu" and pending.block == op.block:
            # The packer is shared across CBs. A narrowing operation may
            # read an earlier result while the last FP32 output is pending.
            destination = op.operands[1]
            if _cb_index(pending.operands[0], ir) in fp32_buffers and _cb_index(destination, ir) in bf16_buffers:
                inits.append(op)
        pending = None
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    for init in inits:
        bindings.ttkernel.pack_reconfig_data_format(init.operands[1], loc=init.location, ip=ir.InsertionPoint(init))


def _check_transpose_loop_body(child, init):
    """Only cross a single transpose loop nest without intervening reconfiguration."""
    source, destination = init.operands
    for view in child.block.operations:
        op = view.operation
        if op == child or op.name.startswith("arith.") or op.name in ("affine.linearize_index", "scf.yield"):
            continue
        if child == init:
            if op.name in (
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
            # With subblock sync, the packer reserves and publishes each subblock.
            if op.name in ("ttkernel.cb_reserve_back", "ttkernel.cb_push_back") and op.operands[0] == destination:
                continue
        raise NotImplementedError(f"Cannot hoist Wormhole FP32 transpose initialization across {op.name}")


def _hoist_fp32_transpose_init(init, ir):
    """Run the long init once per compiler-generated transpose loop nest."""
    # Repeating unpack hardware setup can clear SrcA_override while MATH
    # is still transposing the previous subblock's FP32 high and low halves.
    # Follow the common init across compiler loops only, never a user loop.
    outer = init
    while outer.parent.name == "scf.for" and any(
        key in outer.parent.attributes for key in ("ttl.subblock_loop_stride", "ttl.tile_loop_stride")
    ):
        bounds = [operand.owner for operand in outer.parent.operands[:3]]
        if any(getattr(op, "name", None) != "arith.constant" for op in bounds):
            raise NotImplementedError("Wormhole FP32 transpose requires static tile loop bounds")
        lower, upper, step = (ir.IntegerAttr(op.attributes["value"]).value for op in bounds)
        if lower >= upper or step <= 0:
            return
        _check_transpose_loop_body(outer, init)
        outer = outer.parent
    if outer == init:
        return

    previous = None
    for view in outer.block.operations:
        if view.operation == outer:
            break
        previous = view.operation
    if previous is None or previous.name != "ttkernel.init_sfpu" or list(previous.operands) != list(init.operands):
        raise NotImplementedError("Wormhole FP32 transpose requires matching loop-invariant input and output CBs")
    init.move_before(outer)


def _verify_transpose_unpack(cb, index):
    # UnpackToDestFp32 applies to a physical CB for the entire kernel. A
    # matmul or FPU op can produce that CB but cannot unpack it into SrcA/B.
    for use in cb.uses:
        name = use.owner.name
        if name in (
            "ttkernel.cb_wait_front",
            "ttkernel.cb_pop_front",
            "ttkernel.cb_reserve_back",
            "ttkernel.cb_push_back",
            "ttkernel.pack_tile",
            "ttkernel.pack_tile_block",
            "ttkernel.pack_waited_tile",
            "ttkernel.pack_reconfig_data_format",
            "ttkernel.init_sfpu",
            "ttkernel.copy_tile_init",
            "ttkernel.copy_tile",
            "ttkernel.transpose_wh_init",
            "ttkernel.transpose_wh_tile",
        ):
            continue
        if use.operand_number == 1 and name in ("ttkernel.unary_op_init_common", "ttkernel.unary_bcast_init"):
            continue
        if use.operand_number == 2 and name in (
            "ttkernel.binary_op_init_common",
            "ttkernel.mm_init",
            "ttkernel.mm_block_init",
            "ttkernel.reduce_init",
        ):
            continue
        raise NotImplementedError(
            f"Wormhole FP32 transpose requires UnpackToDestFp32 on CB {index}, incompatible with {name} operand {use.operand_number}"
        )


def _configure_fp32_transpose(function, ir, fp32_buffers):
    """Preserve FP32 input to transpose on the pinned TT-Lang revision."""
    transpose_buffers = set()
    transpose_inits = []
    arguments = []

    def visit(operation):
        if operation.name == "ttkernel.get_compile_time_arg_val":
            arguments.append(operation.results[0])
        elif operation.name in ("ttkernel.transpose_wh_tile", "ttkernel.transpose_wh_init"):
            index = _cb_index(operation.operands[0], ir)
            if index in fp32_buffers:
                if operation.name == "ttkernel.transpose_wh_init":
                    transpose_inits.append(operation)
                else:
                    transpose_buffers.add(index)
        return ir.WalkResult.ADVANCE

    function.operation.walk(visit)
    if not transpose_buffers:
        return
    # Distinct logical DFBs and even distinct SSA handles may share a CB.
    for cb in arguments:
        index = _cb_index(cb, ir)
        if index in transpose_buffers:
            _verify_transpose_unpack(cb, index)
    for init in transpose_inits:
        _hoist_fp32_transpose_init(init, ir)
    # The pinned compiler selects FP32 DST but omits the transpose input
    # from its unpack set. The TT-Metal transpose needs both settings.
    attr = "ttl.unpack_to_dest_fp32"
    unpack = set(function.attributes[attr]) | transpose_buffers
    function.attributes[attr] = ir.DenseI32ArrayAttr.get(sorted(unpack), function.context)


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


def lower_strided_rhs_blocks(module, bindings):
    """Expand noncontiguous transposed RHS panels after logical DST verification.

    Metal transposes the contents of B tiles, but matmul_block still reads
    consecutive tiles along N. B[N,K] needs stride K. Preserve the existing
    K loop and the row-major DST layout, including subblock base offsets.
    """
    ir, arith = bindings.ir, bindings.arith
    blocks = []

    def visit(op):
        if op.name in ("ttkernel.mm_block_init", "ttkernel.mm_block_init_short", "ttkernel.matmul_block"):
            transpose, cols, rows, depth = (ir.IntegerAttr(v.owner.attributes["value"]).value for v in op.operands[-4:])
            if transpose and cols > 1 and depth > 1:
                blocks.append((op, rows, cols, depth))
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit)

    def offset(base, distance):
        return arith.addi(base, arith.ConstantOp(base.type, distance).result) if distance else base

    for op, rows, cols, depth in blocks:
        with ir.InsertionPoint(op), op.location:
            one = arith.ConstantOp(op.operands[-2].type, 1).result
            op.operands[len(op.operands) - 3] = one
            op.operands[len(op.operands) - 2] = one
            if op.name == "ttkernel.matmul_block":
                a, b, left, right, dst, *dims = op.operands
                for row in range(rows):
                    for col in range(cols):
                        lhs = offset(left, row * depth)
                        rhs = offset(right, col * depth)
                        slot = offset(dst, row * cols + col)
                        bindings.ttkernel.matmul_block(a, b, lhs, rhs, slot, *dims)
                op.erase()


def _compute_calls(function, ir):
    calls = []

    def visit(op):
        if op.name == "emitc.call_opaque":
            calls.append((op, op.attributes["callee"].value))
        return ir.WalkResult.ADVANCE

    function.operation.walk(visit, ir.WalkOrder.PRE_ORDER)
    return calls


def _reconfigure_matmul(op, ir):
    # Operand order is the same as startup. Reprogram SrcA/SrcB in reverse
    # order and refresh the packer's output tile geometry as well as format.
    with ir.InsertionPoint(op):
        for name, args, template in (
            ("reconfig_full_operand", op.operands[:2], op.attributes["template_args"]),
            ("pack_reconfig_data_format", op.operands[2:], ir.ArrayAttr.get([ir.Attribute.parse('#emitc.opaque<"true">')])),
        ):
            ir.Operation.create(
                "emitc.call_opaque",
                operands=list(args),
                attributes={"callee": ir.StringAttr.get(name), "template_args": template},
                loc=op.location,
            )


def normalize_matmul_startup(function, ir):
    """Give each matmul kernel a single unconditional TT-Metal hardware startup.

    The pinned TTKernelToEmitC pass expands each long MM init to startup
    followed by a shape-specific init. Preserve all shape-specific calls.
    Only contiguous matmul work on the same CBs can reuse the configuration.
    """
    calls = _compute_calls(function, ir)
    startup = "compute_kernel_hw_startup"
    first = next((op for op, name in calls if name == startup), None)
    if first is None:
        return
    entry = function.body.blocks[0]
    initial = tuple(first.operands)
    if any(
        getattr(v.owner, "name", None) != "emitc.literal"
        or v.owner.operation.block != entry
        or "ttkernel.cb_ctarg_idx" not in v.owner.attributes
        for v in initial
    ):
        raise RuntimeError("Matmul startup requires kernel-wide compile-time CB indices")
    # CB literals dominate the first Compute API call, even for a guarded
    # transaction or a GEMM inside an outer user loop.
    anchor = next(view.operation for view in entry.operations if view.operation.name == "emitc.call_opaque" or view.operation.regions)
    reverse = ir.Attribute.parse('[#emitc.opaque<"SrcOrder::Reverse">]', context=function.context)
    configured = initial
    for op, name in calls:
        if name == startup:
            if len(op.operands) != 3 or "template_args" not in op.attributes or op.attributes["template_args"] != reverse:
                raise RuntimeError("Unexpected TT-Lang matmul hardware startup signature")
            # A loop backedge or branch may reach this point with any format.
            if op.block != entry or tuple(op.operands) != configured:
                with function.context:
                    _reconfigure_matmul(op, ir)
            configured = tuple(op.operands) if op.block == entry else None
            if op != first:
                op.erase()
        elif name not in (
            "matmul_init",
            "matmul_block_init",
            "matmul_tiles",
            "matmul_block",
            "tile_regs_acquire",
            "tile_regs_commit",
            "tile_regs_wait",
            "tile_regs_release",
            "pack_tile",
            "pack_tile_block",
        ):
            configured = None

    if first != anchor:
        first.move_before(anchor)
    normalized = _compute_calls(function, ir)
    if first.block != entry or normalized[0][0] != first or sum(name == startup for _, name in normalized) != 1:
        raise RuntimeError("Expected exactly one unconditional matmul hardware startup at kernel entry")
    function.operation.verify()


def lower_repack_layouts(module, bindings, expected):
    """Resolve raw offsets after TT-Lang assigns the two physical CBs.

    The pinned raw-element lowering assumes two 16x16 faces per face row,
    overrunning 32x16 and 8x32 pages. Each supported rectangle is a sequence
    of 16-column strips of the tile's height. Adjacent tiles concatenate
    those strips. Only replace addresses in the marked data movement loop.
    """
    ir, arith = bindings.ir, bindings.arith
    loops = []

    def visit(op):
        if op.name == "scf.for" and "tilelang.repack_layout" in op.attributes:
            loops.append(op)
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    if len(loops) != expected:
        raise RuntimeError("TT-Lang changed the repack loop count")
    for loop in loops:
        _lower_repack_layout(loop, ir, arith)
    module.operation.verify()


def _lower_repack_layout(loop, ir, arith):
    h, width, out_h, out_width, cols, transpose = loop.attributes["tilelang.repack_layout"]
    outer = loop.regions[0].blocks[0]
    inner = outer
    if cols != 1:
        (nested,) = [op for op in outer.operations if op.operation.name == "scf.for"]
        inner = nested.body
    (load,) = [op.operation for op in inner.operations if op.operation.name == "ttkernel.load_from_l1"]
    (store,) = [op.operation for op in inner.operations if op.operation.name == "ttkernel.store_to_l1"]
    with ir.InsertionPoint(load), load.location:
        i32 = ir.IntegerType.get_signless(32)

        def constant(value):
            return arith.ConstantOp(i32, value).result

        row = arith.index_cast(i32, outer.arguments[0])
        col = arith.index_cast(i32, inner.arguments[0]) if cols != 1 else constant(0)
        face = constant(16)

        def offset(i, j, height, span):
            height = constant(height)
            base = arith.muli(arith.divui(i, height), constant(span // 16))
            strip = arith.addi(base, arith.divui(j, face))
            line = arith.addi(arith.muli(strip, height), arith.remui(i, height))
            return arith.addi(arith.muli(line, face), arith.remui(j, face))

        load.operands[1] = offset(row, col, h, width)
        store.operands[2] = offset(col, row, out_h, out_width) if transpose else load.operands[1]
    del loop.attributes["tilelang.repack_layout"]
