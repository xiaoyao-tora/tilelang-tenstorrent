"""TTKernel and EmitC checks and rewrites for the pinned TT-Lang compiler."""

import math
import struct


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


# Only these Compute API calls leave the operand geometry and pack format
# unchanged on a native BF16 kernel. reduce_uninit restores the pack mask.
_BF16_CALLS = {
    "compute_kernel_hw_startup",
    "reconfig_full_operand",
    "pack_reconfig_data_format",
    "tile_regs_acquire",
    "tile_regs_commit",
    "tile_regs_wait",
    "tile_regs_release",
    "pack_tile",
    "pack_tile_block",
    "init_sfpu",
    "binary_op_init_common",
    "reduce_init",
    "reduce_tile",
    "reduce_uninit",
} | {
    name + suffix
    for name in (
        "matmul_block",
        "copy_tile",
        "unary_bcast",
        "fill_tile",
        "add_tiles",
        "sub_tiles",
        "mul_tiles",
        "binary_max_tile",
        "add_binary_tile",
        "sub_binary_tile",
        "mul_binary_tile",
        "div_binary_tile",
        "exp2_tile",
    )
    for suffix in ("", "_init")
}


def _emitc_integer(value, ir):
    owner = value.owner
    if getattr(owner, "name", None) == "emitc.constant" and isinstance(owner.attributes["value"], ir.IntegerAttr):
        return ir.IntegerAttr(owner.attributes["value"]).value
    return None


def _broadcast_loop(init, acquire, broadcast, ir):
    """Prove the first operation of a nonempty subblock loop sets up broadcast."""
    loop = acquire.parent
    if loop.name != "emitc.for" or loop.block != init.block or list(init.operands) != list(broadcast.operands):
        return None
    bounds = [_emitc_integer(v, ir) for v in loop.operands]
    if len(bounds) != 3 or None in bounds or bounds[0] >= bounds[1] or bounds[2] <= 0:
        return None
    outer = [v.operation for v in init.block.operations]
    body = [v.operation for v in acquire.block.operations]
    if outer[outer.index(init) + 1] == loop and body[:2] == [acquire, broadcast]:
        return acquire.block
    return None


def _broadcast_products(block, ir, default):
    """Match direct CB products and check every DST read through release.

    Delay unpack until the multiply. No CB operation, branch, unrecognized
    instruction or read of a removed temporary may intervene. A destination
    must be fresh because the binary FPU can accumulate into a dirty slot.
    """
    calls = []
    for view in block.operations:
        op = view.operation
        if op.name in ("emitc.add", "emitc.yield"):
            continue
        if op.name == "emitc.verbatim" and op.attributes["value"].value == default:
            continue
        if op.name != "emitc.call_opaque":
            return
        calls.append((op, op.attributes["callee"].value))
    if not calls or calls[0][1] != "tile_regs_acquire" or calls[-1][1] != "tile_regs_release":
        return
    last = max((i for i, (_, name) in enumerate(calls) if name == "mul_binary_tile"), default=0)
    if not last:
        return
    col = ir.Attribute.parse('[#emitc.opaque<"BroadcastType::COL">]', context=block.owner.context)
    pending = {}
    results = set()
    products = []
    setup = None
    for op, name in calls[1 : last + 1]:
        args = list(op.operands)
        if name in ("copy_tile_init", "unary_bcast_init", "mul_binary_tile_init"):
            setup = op, name
            continue
        if setup is None or setup[1] != name + "_init" or len(args) != 3:
            return
        dst = _emitc_integer(args[2], ir)
        if dst is None or dst in results:
            return
        if name in ("copy_tile", "unary_bcast"):
            if dst in pending or list(setup[0].operands) != args[:1]:
                return
            if name == "unary_bcast" and any(v.attributes["template_args"] != col for v in (setup[0], op)):
                return
            pending[dst] = (name, args[0], args[1])
        elif name == "mul_binary_tile":
            lhs = pending.pop(_emitc_integer(args[0], ir), None)
            rhs = pending.pop(_emitc_integer(args[1], ir), None)
            if not lhs or not rhs or lhs[0] != "copy_tile" or rhs[0] != "unary_bcast" or dst in pending:
                return
            products.append((op, lhs[1], rhs[1], lhs[2], rhs[2], args[2]))
            results.add(dst)
        else:
            return
    if pending:
        return
    # A later broadcast can reuse a dead input slot. Only retain consumers
    # that read a known result or a newly defined slot.
    for op, name in calls[last + 1 :]:
        if name in (
            "add_binary_tile_init",
            "div_binary_tile_init",
            "unary_bcast_init",
            "tile_regs_commit",
            "tile_regs_wait",
            "tile_regs_release",
        ):
            continue
        if name == "pack_tile":
            if _emitc_integer(op.operands[0], ir) not in results:
                return
            continue
        if name not in ("add_binary_tile", "div_binary_tile", "unary_bcast"):
            return
        x, y, dst = (_emitc_integer(v, ir) for v in op.operands)
        if dst is None or (name != "unary_bcast" and not {x, y}.issubset(results)):
            return
        results.add(dst)

    configured = None
    for op, lhs, rhs, i, j, dst in products:
        with ir.InsertionPoint(op):
            if (lhs, rhs) != configured:
                ir.Operation.create(
                    "emitc.call_opaque",
                    operands=[lhs, rhs],
                    attributes={
                        "callee": ir.StringAttr.get("mul_bcast_cols_init"),
                        "ttlang.opaque_header": ir.StringAttr.get("api/compute/bcast.h"),
                    },
                    loc=op.location,
                )
                configured = (lhs, rhs)
            ir.Operation.create(
                "emitc.call_opaque",
                operands=[lhs, rhs, i, j, dst],
                attributes={"callee": ir.StringAttr.get("mul_tiles_bcast_cols")},
                loc=op.location,
            )
    for op, _ in calls[1 : last + 1]:
        op.erase()


def _callee(op):
    return op.attributes["callee"].value if op.name == "emitc.call_opaque" else None


def _following(op):
    ops = [view.operation for view in op.block.operations]
    return ops[ops.index(op) + 1 :]


def _share_dst_broadcast(init, ir):
    """Use the last identical broadcast until its DST slot is overwritten."""
    ops = _following(init)
    loads = []
    for op in ops:
        if _callee(op) != "unary_bcast":
            break
        if (
            len(op.operands) != 3
            or op.operands[0] != init.operands[0]
            or "template_args" not in op.attributes
            or op.attributes["template_args"] != init.attributes["template_args"]
            or (loads and op.operands[1] != loads[0].operands[1])
        ):
            return
        loads.append(op)
    slots = [_emitc_integer(op.operands[2], ir) for op in loads]
    if len(slots) < 2 or len(set(slots)) != len(slots) or not all(s in range(8) for s in slots):
        return

    # Each removed definition remains live until its first overwrite or
    # release. Check every use before editing. A binary op reads both
    # operands before writing its result, including for an in-place divide.
    pending = set(slots[:-1])
    uses = []
    for op in ops[len(loads) :]:
        name = _callee(op)
        if name == "tile_regs_release":
            break
        if op.name == "emitc.add" or name in (
            "copy_tile_init",
            "mul_binary_tile_init",
            "sub_binary_tile_init",
            "add_binary_tile_init",
            "div_binary_tile_init",
            "tile_regs_commit",
            "tile_regs_wait",
        ):
            continue
        if name == "pack_tile":
            src = _emitc_integer(op.operands[0], ir)
            if src is None or src in pending:
                return
            continue
        if name not in ("copy_tile", "mul_binary_tile", "sub_binary_tile", "add_binary_tile", "div_binary_tile") or len(op.operands) != 3:
            return
        if name != "copy_tile":
            for index in (0, 1):
                src = _emitc_integer(op.operands[index], ir)
                if src is None:
                    return
                if src in pending:
                    uses.append((op, index))
        dst = _emitc_integer(op.operands[2], ir)
        if dst is None or dst == slots[-1]:
            return
        pending.discard(dst)
        if not pending:
            break
    else:
        return
    for op, index in uses:
        op.operands[index] = loads[-1].operands[2]
    for op in loads[:-1]:
        op.erase()


# Use the pinned LLK's two Newton iterations and FP32 reciprocal. Rounding
# either the reciprocal or the numerators early changes the BF16 quotient.
_DIV_PAIR = """#if defined(TRISC_MATH)
    {
        static_assert(!DST_ACCUM_MODE);
        const auto divide_face = [](uint32_t x, uint32_t y, uint32_t denom) {
            for (int row = 0; row < 8; ++row) {
                // Same RNE bias as float32_to_bf16_rne. BF16 DST already
                // drops the low half on store. Never reuse this as FP32.
                const auto tilelang_round_for_store = [](sfpi::vFloat x) {
                    sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(x);
                    return sfpi::as<sfpi::vFloat>(bits + 0x7fffU + ((bits >> 16) & 1));
                };
                sfpi::vFloat d = sfpi::dst_reg[denom * 32];
                sfpi::vFloat r = ckernel::sfpu::sfpu_reciprocal_iter<2>(d);
                sfpi::vFloat a = sfpi::dst_reg[x * 32];
                sfpi::vFloat b = sfpi::dst_reg[y * 32];
                sfpi::vFloat p = a * r;
                sfpi::vFloat q = b * r;
                v_if(d == 0) {
                    sfpi::vFloat inf = std::numeric_limits<float>::infinity();
                    p = sfpi::copysgn(inf, a);
                    q = sfpi::copysgn(inf, b);
                    v_if(a == 0) { p = std::numeric_limits<float>::quiet_NaN(); } v_endif;
                    v_if(b == 0) { q = std::numeric_limits<float>::quiet_NaN(); } v_endif;
                } v_endif;
                sfpi::dst_reg[%s * 32] = tilelang_round_for_store(p);
                sfpi::dst_reg[%s * 32] = tilelang_round_for_store(q);
                sfpi::dst_reg++;
            }
        };
        _llk_math_eltwise_binary_sfpu_params_(divide_face, """


def _emit_math_code(ir, code, loc):
    ir.Operation.create("emitc.verbatim", attributes={"value": ir.StringAttr.get(code)}, loc=loc)


def _binary_group(init, ir, name):
    """Stop before any intervening setup, control flow or nonstandard call."""
    for op in _following(init):
        if _callee(op) != name or len(op.operands) != 3 or set(op.attributes.keys()) != {"callee"}:
            break
        if not all(_emitc_integer(value, ir) in range(8) for value in op.operands):
            break
        yield op


def _pair_bf16_divisions(init, ir):
    divisions = list(_binary_group(init, ir, "div_binary_tile"))
    for left, right in zip(divisions[::2], divisions[1::2]):
        x, d, out_x = (_emitc_integer(v, ir) for v in left.operands)
        y, other, out_y = (_emitc_integer(v, ir) for v in right.operands)
        # The first quotient must not redefine either input of the
        # second division. The second may overwrite the common divisor.
        if d != other or len({x, y, d}) != 3 or out_x in (y, d, out_y):
            continue
        outputs = ("x" if x == out_x else out_x, "y" if y == out_y else out_y)
        code = _DIV_PAIR % outputs + f"{x}, {y}, {d}, VectorMode::RC);\n    }}\n#else"
        with ir.InsertionPoint(left):
            _emit_math_code(ir, code, left.location)
        with ir.InsertionPoint.after(right):
            _emit_math_code(ir, "#endif", right.location)


# In SFPU mode ADDR_MOD_2 selects physical register 6. Configure the
# two-row advance once per uninterrupted group after its binary init.
_REPLAY_GUARD = "#if defined(TRISC_MATH) && defined(TTI_REPLAY)"
_SFPU_ADDR_MODE = "addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);"


def _emit_bf16_group(ops, ir, instructions, stores, setup=()):
    """Record one vector across all slots. Only the last store advances DST."""
    for i, (src, dst) in enumerate(stores):
        mode = 2 if i == len(stores) - 1 else 3
        instructions.append(f"TTI_SFPSTORE({src}, 0, ADDR_MOD_{mode}, {dst * 64});")
    length = len(instructions)
    code = f"""{_REPLAY_GUARD}
    {{
        static_assert(!DST_ACCUM_MODE);
        static_assert(ckernel::math::replay_buf_offset >= {length});
        {_SFPU_ADDR_MODE}
"""
    for line in (*setup, f"TTI_REPLAY(0, {length}, 0, 1);", *instructions):
        code += f"        {line}\n"
    code += f"""        const auto face = [](uint32_t, uint32_t, uint32_t) {{
            #pragma GCC unroll 8
            for (int row = 0; row < 8; ++row) {{
                TTI_REPLAY(0, {length}, 0, 0);
            }}
        }};
        _llk_math_eltwise_binary_sfpu_params_(face, 0, 0, 0, VectorMode::RC);
    }}
#else"""
    with ir.InsertionPoint(ops[0]):
        _emit_math_code(ir, code, ops[0].location)
    with ir.InsertionPoint.after(ops[-1]):
        _emit_math_code(ir, "#endif", ops[-1].location)


def _replay_bf16_add_sub(init, ir, name):
    """Use L0..L3 for left operands/results and up to four more registers for RHS values."""
    ops = list(_binary_group(init, ir, name))
    if not 1 <= len(ops) <= 4:
        return
    loads, arithmetic, outputs = [], [], []
    rhs = {}
    for i, op in enumerate(ops):
        left, right, dst = (_emitc_integer(v, ir) for v in op.operands)
        if left in outputs or right in outputs or dst in outputs:
            return
        loads.append(f"TTI_SFPLOAD({i}, 0, ADDR_MOD_3, {left * 64});")
        if right not in rhs:
            rhs[right] = len(ops) + len(rhs)
            loads.append(f"TTI_SFPLOAD({rhs[right]}, 0, ADDR_MOD_3, {right * 64});")
        # Match the LLK operand order and default (truncating) BF16 store.
        if name == "add_binary_tile":
            arithmetic.append(f"TTI_SFPADD(p_sfpu::LCONST_1, {i}, {rhs[right]}, {i}, 0);")
        else:
            arithmetic.append(f"TTI_SFPMAD({rhs[right]}, p_sfpu::LCONST_neg1, {i}, {i}, 0);")
        outputs.append(dst)
    if len(ops) == 1:
        arithmetic.append("TTI_SFPNOP;")  # Wait one cycle before consuming the result.
    _emit_bf16_group(ops, ir, loads + arithmetic, list(enumerate(outputs)))


def _bf16_fill_group(init, ir):
    """Match consecutive fills of distinct slots from the same finite FP32 literal."""
    ops, outputs = [], []
    for op in _following(init):
        if _callee(op) != "fill_tile":
            break
        if len(op.operands) != 2 or set(op.attributes.keys()) != {"callee"} or (ops and op.operands[1] != ops[0].operands[1]):
            return
        dst = _emitc_integer(op.operands[0], ir)
        if dst not in range(8) or dst in outputs:
            return
        ops.append(op)
        outputs.append(dst)
    if not ops:
        return
    value = ops[0].operands[1]
    if getattr(value.owner, "name", None) != "emitc.constant" or not isinstance(value.type, ir.F32Type):
        return
    attr = value.owner.attributes["value"]
    if not isinstance(attr, ir.FloatAttr) or not math.isfinite(attr.value):
        return
    return outputs, struct.unpack("<I", struct.pack("<f", attr.value))[0]


def _replay_bf16_fills(init, ir):
    fills = _bf16_fill_group(init, ir)
    if not fills or len(fills[0]) < 2:
        return
    outputs, bits = fills
    ops = _following(init)[: len(outputs)]
    setup = [
        f"TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, {bits & 0xFFFF});",
        f"TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, {bits >> 16});",
    ]
    _emit_bf16_group(ops, ir, [], [(0, dst) for dst in outputs], setup)


def _unary_replay(name, setup, instructions, *, store="", params=""):
    """Keep the replay below the LLK's math buffer, including load/store."""
    length = len(instructions)
    if not 1 <= length <= 16:
        raise ValueError("Wormhole SFPU replay must fit in the first 16 entries")
    program = "\n        ".join([*setup, f"TTI_REPLAY(0, {length}, 0, 1);", *instructions])
    return f"""{_REPLAY_GUARD}
    const auto tilelang_{name}_setup = []({params}) __attribute__((noinline)) {{
        static_assert(!DST_ACCUM_MODE);
        static_assert(ckernel::math::replay_buf_offset >= {length});
        {_SFPU_ADDR_MODE}
        {program}
    }};
    const auto tilelang_{name} = [](uint32_t dst) __attribute__((noinline)) {{
        _llk_math_eltwise_sfpu_start_(dst);
        const auto face = []() {{
            #pragma GCC unroll 8
            for (int row = 0; row < 8; ++row) {{
                TTI_REPLAY(0, {length}, 0, 0);{store}
            }}
        }};
        _llk_math_eltwise_sfpu_apply_vector_mode_(face, VectorMode::RC);
        _llk_math_eltwise_sfpu_done_();
    }};
#endif"""


# The pinned _sfpu_exp2_bf16_ uses the same three FP32 coefficients for
# every vector. Preserve their exact bits and the order of both Horner MADs.
_EXP2_REPLAY = _unary_replay(
    "exp2",
    [
        f"TTI_SFPLOADI({reg}, sfpi::SFPLOADI_MOD0_{part}, {imm:#06x});"
        for reg, bits in enumerate((0x27ACA418, 0x33A85ADA, 0x3F803885), start=4)
        for part, imm in (("LOWER", bits & 0xFFFF), ("UPPER", bits >> 16))
    ],
    [
        "TTI_SFPLOAD(0, 0, ADDR_MOD_3, 0);",
        # Clamp x + 127 to [0, 255] and convert to fixed point with 23 fractional bits.
        "TTI_SFPADDI(0x42fe, 0, 0);",
        "TTI_SFPLOADI(1, sfpi::SFPLOADI_MOD0_FLOATB, 0x437f);",
        "TTI_SFPSWAP(0, 0, p_sfpu::LCONST_0, 1);",
        "TTI_SFPSWAP(0, 1, 0, 1);",
        "TTI_SFPEXEXP(0, 0, 1, sfpi::SFPEXEXP_MOD1_DEBIAS);",
        "TTI_SFPEXMAN(0, 0, 0, sfpi::SFPEXMAN_MOD1_PAD8);",
        "TTI_SFPSHFT(0, 1, 0, 0);",
        # L3 keeps the fraction. Extract the exponent from L0 during the first MAD's latency.
        "TTI_SFPEXMAN(0, 0, 3, sfpi::SFPEXMAN_MOD1_PAD9);",
        "TTI_SFPCAST(3, 3, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);",
        "TTI_SFPMAD(3, 4, 5, 1, 0);",
        "TTI_SFPEXEXP(0, 0, 2, sfpi::SFPEXEXP_MOD1_NODEBIAS);",
        "TTI_SFPMAD(3, 1, 6, 1, 0);",
        "TTI_SFPNOP;",
        "TTI_SFPSETEXP(0, 1, 2, 0);",
        "TTI_SFP_STOCH_RND(0, 0, 0, 2, 2, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);",
    ],
    # The seventeenth instruction must stay outside the recorded sequence.
    store="\n                TTI_SFPSTORE(2, 0, ADDR_MOD_2, 0);",
)


# A normal constant in L2 cannot trigger the LLK's RHS-zero case. Keep
# masking LHS zeros and exactly the integer RNE rule of the binary replay.
_SCALE_REPLAY = _unary_replay(
    "scale",
    ["TTI_SFPLOADI(4, sfpi::SFPLOADI_MOD0_USHORT, 1);"],
    [
        "TTI_SFPLOADI(1, sfpi::SFPLOADI_MOD0_USHORT, 0x7fff);",
        "TT_SFPLOAD(3, 0, ADDR_MOD_3, offset);",
        "TTI_SFPMUL(3, 2, p_sfpu::LCONST_0, 0, 0);",
        "TTI_SFPSETCC(0, 3, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);",
        "TTI_SFPIADD(0, 0, 1, sfpi::SFPIADD_MOD1_CC_NONE);",
        "TTI_SFPSHFT2(0xff0, 0, 0, sfpi::SFPSHFT2_MOD1_SHFT_IMM);",
        "TTI_SFPAND(0, 4, 0, 0);",
        "TTI_SFPIADD(0, 0, 1, sfpi::SFPIADD_MOD1_CC_NONE);",
        "TTI_SFPENCC(3, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);",
        "TTI_SFPSTORE(1, 0, ADDR_MOD_2, 0);",
    ],
    params="uint32_t offset",
)


def _scale_group(init, ir):
    """Prove all uses of a constant fill are RHS reads of in-place products."""
    fills = _bf16_fill_group(init, ir)
    if not fills:
        return
    slots, bits = fills
    if not 0 < ((bits >> 23) & 0xFF) < 255:
        return
    ops = _following(init)[len(slots) :]
    if not ops or _callee(ops[0]) != "mul_binary_tile_init" or ops[0].operands or set(ops[0].attributes.keys()) != {"callee"}:
        return
    products = list(_binary_group(ops[0], ir, "mul_binary_tile"))
    if not products:
        return
    # Address each input relative to its output. All products must use
    # the same nonnegative offset to share a single replay recording.
    pending = set(slots)
    offsets = set()
    for product in products:
        left, right, out = (_emitc_integer(v, ir) for v in product.operands)
        if right not in pending or left in pending or out not in (left, right) or left < out:
            return
        pending.discard(out)
        offsets.add(left - out)
    if len(offsets) != 1:
        return
    # An unrecognized operation or block boundary can hide a later DST read.
    for op in ops[1 + len(products) :]:
        name = _callee(op)
        if name == "tile_regs_release" and not op.operands and set(op.attributes.keys()) == {"callee"}:
            # fill_tile stores to BF16 DST by truncating the FP32 literal.
            return ops[0], products, bits >> 16, offsets.pop() * 64
        if name in ("tile_regs_commit", "tile_regs_wait", "exp2_tile_init") and not op.operands and set(op.attributes.keys()) == {"callee"}:
            continue
        unary = name == "exp2_tile" and len(op.operands) == 1 and set(op.attributes.keys()) == {"callee"}
        pack = name == "pack_tile" and len(op.operands) in (2, 3)
        if not unary and not pack:
            return
        src = _emitc_integer(op.operands[0], ir)
        if src not in range(8) or src in pending:
            return


def _replay_bf16_unary(calls, ir, *, scale, exp):
    """Select before rewriting the fallback calls, so liveness sees the original block."""
    replaced = set()
    helpers = {}
    for init, name in calls:
        if init.operands or set(init.attributes.keys()) != {"callee"}:
            continue
        if scale and name == "fill_tile_init":
            match = _scale_group(init, ir)
            if not match:
                continue
            mul_init, ops, literal, offset = match
            replaced.update((init, mul_init))
            first = init
            kind = "scale"
            helpers[kind] = _SCALE_REPLAY
            setup = f"    mul_binary_tile_init();\n    TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, {literal:#06x});\n    tilelang_scale_setup({offset});"
        elif exp and name == "exp2_tile_init":
            ops = []
            for op in _following(init):
                if _callee(op) != "exp2_tile" or len(op.operands) != 1 or set(op.attributes.keys()) != {"callee"}:
                    break
                if _emitc_integer(op.operands[0], ir) not in range(8):
                    break
                ops.append(op)
            if not ops:
                continue
            first = ops[0]
            kind = "exp2"
            helpers[kind] = _EXP2_REPLAY
            setup = "    tilelang_exp2_setup();"
        else:
            continue
        with ir.InsertionPoint(first):
            _emit_math_code(ir, f"{_REPLAY_GUARD}\n{setup}", first.location)
            for op in ops:
                ir.Operation.create(
                    "emitc.call_opaque",
                    operands=[op.operands[-1]],
                    attributes={"callee": ir.StringAttr.get(f"tilelang_{kind}")},
                    loc=op.location,
                )
            _emit_math_code(ir, "#else", ops[-1].location)
        with ir.InsertionPoint.after(ops[-1]):
            _emit_math_code(ir, "#endif", ops[-1].location)
    if helpers:
        with ir.InsertionPoint.after(calls[0][0]):
            _emit_math_code(ir, "\n".join(helpers.values()), calls[0][0].location)
    return replaced


# Share one body across all DST indices to limit the math kernel's size.
_MUL_REPLAY_GUARD = _REPLAY_GUARD + " && defined(TT_SFPLOADMACRO) && !defined(DISABLE_SFPLOADMACRO)"
_MUL_REPLAY = (
    _MUL_REPLAY_GUARD
    + """
    const auto tilelang_mul_setup = []() __attribute__((noinline)) {
        """
    + _SFPU_ADDR_MODE
    + """
        TTI_SFPLOADI(4, sfpi::SFPLOADI_MOD0_USHORT, 1);
        // Macro 0 tests L3 on the simple unit alongside SFPMUL.
        // Bit 8 selects instruction-counted delay.
        TTI_SFPSETCC(0, 3, 12, sfpi::SFPSETCC_MOD1_LREG_NE0);
        TTI_SFPCONFIG((1 << 3) | 4, 4, 1);
        TTI_SFPCONFIG(0x100, 8, 1);
    };
    const auto tilelang_mul_rne = [](uint32_t left, uint32_t right, uint32_t out) __attribute__((noinline)) {
        static_assert(ckernel::math::replay_buf_offset >= 11);
        static_assert(!DST_ACCUM_MODE);
        TTI_REPLAY(0, 11, 0, 1);
        // Seed L1 before either input test. Masked lanes keep 0x00007fff,
        // whose upper half stores as +0 in BF16 DST.
        TTI_SFPLOADI(1, sfpi::SFPLOADI_MOD0_USHORT, 0x7fff);
        TT_SFPLOADMACRO(3, 0, ADDR_MOD_3, left * 64);
        TT_SFPLOAD(2, 0, ADDR_MOD_3, right * 64);
        TTI_SFPMUL(3, 2, p_sfpu::LCONST_0, 0, 0);
        TTI_SFPSETCC(0, 2, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);
        // Add the full product before reusing L0 for its original bit 16.
        // The second add rounds halfway cases to an even BF16 mantissa.
        TTI_SFPIADD(0, 0, 1, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPSHFT2(0xff0, 0, 0, sfpi::SFPSHFT2_MOD1_SHFT_IMM);
        TTI_SFPAND(0, 4, 0, 0);
        TTI_SFPIADD(0, 0, 1, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPENCC(3, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
        TT_SFPSTORE(1, 0, ADDR_MOD_2, out * 64);
        const auto face = [](uint32_t, uint32_t, uint32_t) {
            #pragma GCC unroll 8
            for (int row = 0; row < 8; ++row) {
                TTI_REPLAY(0, 11, 0, 0);
            }
        };
        _llk_math_eltwise_binary_sfpu_params_(face, 0, 0, 0, VectorMode::RC);
    };
#endif"""
)


def _replay_bf16_products(function, ir, excluded=()):
    """Replace only ordinary, statically addressed multiplies after BF16 startup checks."""
    calls = _compute_calls(function, ir)
    groups = []
    for init, name in calls:
        if init in excluded or name != "mul_binary_tile_init" or init.operands or set(init.attributes.keys()) != {"callee"}:
            continue
        group = list(_binary_group(init, ir, "mul_binary_tile"))
        if group:
            groups.append(group)
    if not groups:
        return

    with ir.InsertionPoint.after(calls[0][0]):
        _emit_math_code(ir, _MUL_REPLAY, calls[0][0].location)
    # Each product completes a full DST traversal before the next one.
    # Only L4, the address modifier and the load macro persist across calls.
    # Restore macro control before any nonstandard or intervening operation.
    for group in groups:
        with ir.InsertionPoint(group[0]):
            _emit_math_code(ir, f"{_MUL_REPLAY_GUARD}\n    tilelang_mul_setup();", group[0].location)
            for op in group:
                ir.Operation.create(
                    "emitc.call_opaque",
                    operands=list(op.operands),
                    attributes={"callee": ir.StringAttr.get("tilelang_mul_rne")},
                    loc=op.location,
                )
            _emit_math_code(ir, "    TTI_SFPCONFIG(0, 8, 1);\n#else", group[-1].location)
        with ir.InsertionPoint.after(group[-1]):
            _emit_math_code(ir, "#endif", group[-1].location)


def reuse_bf16_startup(
    function, ir, configs, *, fpu_broadcast_mul=False, replay_mul=False, pair_div=False, replay_groups=False, replay_exp=False
):
    """Keep operation setup and source-zero semantics after one matmul startup."""
    attrs = function.attributes
    if "fp32_dest_acc_en" not in attrs or ir.BoolAttr(attrs["fp32_dest_acc_en"]).value:
        return
    if "ttl.unpack_to_dest_fp32" not in attrs or len(attrs["ttl.unpack_to_dest_fp32"]):
        return
    calls = _compute_calls(function, ir)
    if not calls or calls[0][1] != "compute_kernel_hw_startup" or calls[0][0].block != function.body.blocks[0]:
        return
    names = [name for _, name in calls]
    if names.count("compute_kernel_hw_startup") != 1 or "unary_bcast_init" not in names or not _BF16_CALLS.issuperset(names):
        return
    if not configs or any(cfg.data_format != "bfloat16" or cfg.tile != (32, 32) for cfg in configs):
        return

    if any(name == "unary_bcast_init" and (len(op.operands) != 2 or "template_args" not in op.attributes) for op, name in calls):
        return

    # The three long APIs all redo unpack, pack and DST synchronization.
    # Preserve the math thread's signed-zero mode at the original call site,
    # including on branch entry and loop backedges. Startup sets both cached
    # source formats. All allowed operations use that same pair of formats.
    preserve = "MATH((ckernel::math::_configure_unary_preserve_zero_flag_state_()));"
    default = (
        "MATH((ckernel::math::_configure_default_zero_flag_state_("
        "ckernel::math::src_zero_flag_srca_fmt, ckernel::math::src_zero_flag_srcb_fmt)));"
    )
    broadcast_loops = []
    for i, (op, name) in enumerate(calls):
        if name in ("init_sfpu", "binary_op_init_common"):
            # Require a separate operation-specific init. Never rely on the
            # default datacopy or binary unpack setup from the long API.
            if i + 2 >= len(calls) or names[i + 1] != "tile_regs_acquire":
                continue
            short, callee = calls[i + 2]
            if op.block != short.block or calls[i + 1][0].block != op.block:
                if name == "init_sfpu" and callee == "unary_bcast_init":
                    block = _broadcast_loop(op, calls[i + 1][0], short, ir)
                    if block is not None:
                        broadcast_loops.append(block)
                        op.erase()
                continue
            if name == "binary_op_init_common":
                if callee not in ("add_tiles_init", "sub_tiles_init", "mul_tiles_init") or list(short.operands) != list(op.operands[:2]):
                    continue
            elif callee != "fill_tile_init" and (
                callee not in ("copy_tile_init", "unary_bcast_init", "reduce_init") or short.operands[0] != op.operands[0]
            ):
                continue
            elif callee == "unary_bcast_init":
                # Broadcast immediately restores the default mode.
                op.erase()
                continue
        elif name != "unary_bcast_init":
            continue
        with ir.InsertionPoint(op):
            code = preserve if name == "init_sfpu" else default
            ir.Operation.create("emitc.verbatim", attributes={"value": ir.StringAttr.get(code)}, loc=op.location)
            if name == "unary_bcast_init":
                ir.Operation.create(
                    "emitc.call_opaque",
                    operands=[op.operands[0]],
                    attributes={"callee": op.attributes["callee"], "template_args": op.attributes["template_args"]},
                    loc=op.location,
                )
        op.erase()
    if fpu_broadcast_mul:
        for block in broadcast_loops:
            _broadcast_products(block, ir, default)
    calls = _compute_calls(function, ir)
    # The fill helper also uses the binary LLK traversal. Require its
    # header after optional FPU selection has removed any SFPU products.
    replay_groups = replay_groups and any(
        name in ("add_binary_tile", "sub_binary_tile", "mul_binary_tile", "div_binary_tile") for _, name in calls
    )
    for op, name in calls:
        if name == "unary_bcast_init":
            _share_dst_broadcast(op, ir)
    calls = _compute_calls(function, ir)
    replaced = _replay_bf16_unary(calls, ir, scale=replay_groups and replay_mul, exp=replay_exp)
    for op, name in calls:
        if op in replaced:
            continue
        if pair_div and name == "div_binary_tile_init":
            _pair_bf16_divisions(op, ir)
        elif replay_groups and not op.operands and set(op.attributes.keys()) == {"callee"}:
            if name == "fill_tile_init":
                _replay_bf16_fills(op, ir)
            elif name in ("add_binary_tile_init", "sub_binary_tile_init"):
                _replay_bf16_add_sub(op, ir, name.removesuffix("_init"))
    if replay_mul:
        _replay_bf16_products(function, ir, replaced)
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


def _same_kernel_op(lhs, rhs, bindings):
    """Compare SSA operands by identity, allowing local induction variables."""
    if lhs.name != rhs.name or dict(lhs.attributes) != dict(rhs.attributes):
        return False
    if len(lhs.operands) != len(rhs.operands) or any(bindings.get(x, x) != y for x, y in zip(lhs.operands, rhs.operands)):
        return False
    if len(lhs.results) != len(rhs.results) or any(x.type != y.type for x, y in zip(lhs.results, rhs.results)):
        return False
    if lhs.regions or rhs.regions:
        if lhs.name != "scf.for":
            return False
        a, b = lhs.regions[0].blocks[0], rhs.regions[0].blocks[0]
        if list(a.arguments.types) != list(b.arguments.types):
            return False
        inner = dict(bindings)
        inner.update(zip(a.arguments, b.arguments))
        if len(a.operations) != len(b.operations) or not all(
            _same_kernel_op(x.operation, y.operation, inner) for x, y in zip(a.operations, b.operations)
        ):
            return False
    bindings.update(zip(lhs.results, rhs.results))
    return True


def factor_compute_prefix(module, bindings):
    """Share identical operations after all per-core CB lifetimes are resolved."""
    for func in module.body.operations:
        if "fp32_dest_acc_en" not in func.attributes or func.attributes["fp32_dest_acc_en"].value:
            continue
        # TT-Lang also propagates the DST settings to data movement threads.
        if "ttkernel.thread" not in func.attributes or func.attributes["ttkernel.thread"] != bindings.ttkernel.ir.ThreadTypeAttr.get(
            module.context, "compute"
        ):
            continue
        ir = bindings.ir
        block = func.body.blocks[0]
        ops = [v.operation for v in block.operations]
        branches = [op for op in ops if op.name == "scf.if"]
        if len(branches) < 2:
            continue
        if any(getattr(op.operands[0].owner, "name", None) != "arith.cmpi" for op in branches):
            continue
        guards = [op.operands[0].owner.operation for op in branches]
        if not all(int(op.attributes["predicate"]) == int(bindings.arith.CmpIPredicate.eq) for op in guards):
            continue
        coord = guards[0].operands[0]
        if getattr(coord.owner, "name", None) != "arith.index_cast" or getattr(coord.owner.operands[0].owner, "name", None) not in (
            "ttkernel.my_logical_x_",
            "ttkernel.my_logical_y_",
        ):
            continue
        if not all(op.operands[0] == coord and getattr(op.operands[1].owner, "name", None) == "arith.constant" for op in guards):
            continue
        points = {int(op.operands[1].owner.attributes["value"]) for op in guards}
        if len(points) != len(guards) or any(op.results or op.regions[1].blocks for op in branches):
            continue
        first = branches[0]
        if any(op not in branches + guards for op in ops[ops.index(first) : ops.index(branches[-1])]):
            continue
        paths = [[v.operation for v in branch.regions[0].blocks[0].operations] for branch in branches]
        if any(len(path) < 2 or path[0].results or not _same_kernel_op(paths[0][0], path[0], {}) for path in paths):
            continue
        # Guard comparisons are pure and have no interleaved effects. Only
        # combine disjoint points on one coordinate, never overlapping ranges.
        for test in guards[1:]:
            test.move_before(first)
        with ir.InsertionPoint(first), first.location:
            _emit_common_runs(bindings, [(test.result, path[:-1]) for test, path in zip(guards, paths)])
        for branch in branches:
            branch.erase()


def _emit_common_runs(bindings, paths):
    # A group shares its maximal common prefix, then splits on the next
    # differing operation. Stop at any value escaping the shared prefix.
    groups = []
    for cond, path in paths:
        if not path:
            continue
        for group in groups:
            if not path[0].results and _same_kernel_op(path[0], group[0][1][0], {}):
                group.append((cond, path))
                break
        else:
            groups.append([(cond, path)])
    for group in groups:
        cond, path = group[0]
        length = len(path)
        for other, items in group[1:]:
            cond = bindings.arith.ori(cond, other)
            length = min(length, len(items))
            for i in range(1, length):
                if path[i].results or not _same_kernel_op(path[i], items[i], {}):
                    length = i
                    break
        shared = bindings.scf.IfOp(cond, has_else=False)
        with bindings.ir.InsertionPoint(shared.then_block):
            end = bindings.scf.YieldOp([])
        for op in path[:length]:
            op.move_before(end.operation)
        with bindings.ir.InsertionPoint(end.operation):
            _emit_common_runs(bindings, [(test, ops[length:]) for test, ops in group])


def replay_bf16_rounding(casts, ir):
    """Read each FP32 vector once and round in place in verified DST groups."""
    if not 2 <= len(casts) <= 4:
        return
    # Slots 0..15 belong to the SFPU. The matmul MOP uses the separate
    # half starting at math::replay_buf_offset. Keep the original SFPU init,
    # DST synchronization and face traversal. Other threads and host-side
    # traces still see the standard TT-Metal tile calls.
    code = """#if defined(TRISC_MATH) && defined(TTI_REPLAY)
    static_assert(ckernel::math::replay_buf_offset >= 7);
    // The original init sets L12..14 to 1, 0x7fff and 0xffff0000.
    // Register shift reads L1 without modifying it. The immediate
    // variant would shift the destination in place instead.
    TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_SHORT, 0xfff0);
    TTI_REPLAY(0, 7, 0, 1);
    TTI_SFPLOAD(1, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 0);
    TTI_SFPSHFT2(1, 2, 0, sfpi::SFPSHFT2_MOD1_SHFT_LREG);
    TTI_SFPAND(0, 12, 0, 0);
    TTI_SFPIADD(0, 13, 1, sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPIADD(0, 0, 1, sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPAND(0, 14, 1, 0);
    TTI_SFPSTORE(1, InstrModLoadStore::FP32, ADDR_MOD_2, 0);
    const auto round_face = []() {
        #pragma GCC unroll 8
        for (int row = 0; row < 8; ++row) {
            TTI_REPLAY(0, 7, 0, 0);
        }
    };
"""
    # _narrowing_casts has proved the original slots are constant 0..N-1.
    for slot in range(len(casts)):
        code += f"    _llk_math_eltwise_unary_sfpu_params_(round_face, {slot}, VectorMode::RC);\n"
    with ir.InsertionPoint(casts[0]):
        ir.Operation.create("emitc.verbatim", attributes={"value": ir.StringAttr.get(code + "#else")}, loc=casts[0].location)
    with ir.InsertionPoint.after(casts[-1]):
        ir.Operation.create("emitc.verbatim", attributes={"value": ir.StringAttr.get("#endif")}, loc=casts[-1].location)
