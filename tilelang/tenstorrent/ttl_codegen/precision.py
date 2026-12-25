"""Separate incompatible block uses before TT-Lang forms fused computations."""

from collections import defaultdict


def _uses_default_unpack(use):
    # TT-Lang TTLOpsUtils.cpp routes these operands through the dataflow
    # buffer. Copies and SFPU arithmetic read FP32 directly into DST.
    if use.owner.name in ("ttl.matmul", "ttl.tile_matmul_block"):
        return use.operand_number < 2
    return use.owner.name in ("ttl.reduce", "ttl.block.broadcast", "ttl.transpose")


def separate_compute_consumers(emitter, function):
    """Inspect the completed SSA graph, including loop state and nested regions."""
    bindings = emitter.bindings
    ir = bindings.ir
    fp32 = bindings.ttcore.DataType.Float32
    bf16 = bindings.ttcore.DataType.BFloat16
    narrow = (bf16, bindings.ttcore.DataType.BFP_BFloat8, bindings.ttcore.DataType.BFP_BFloat4)
    sources = defaultdict(list)
    boundaries = {}  # Stable insertion order determines private CB numbering.
    shared = {}
    wormhole = str(emitter.device_mod.attrs["tt.target_arch"]) == "wormhole_b0"
    has_fp32_blocks = False

    def dtype(value):
        tile = bindings.ttcore.ir.TileType.maybe_downcast(value.type.element_type)
        return bindings.ttcore.DataType(tile.data_type_as_int)

    def visit(op):
        nonlocal has_fp32_blocks
        if op.name in ("ttl.attach_cb", "ttl.cb_reserve", "ttl.block.broadcast") and dtype(op.result) == fp32:
            has_fp32_blocks = True
            if op.name == "ttl.attach_cb":
                sources[op.operands[1]].append(op.result)
        elif wormhole and op.name == "ttl.store":
            value = op.operands[0]
            if (
                dtype(value) == bf16
                and getattr(value.owner, "name", None) not in (None, "ttl.attach_cb", "ttl.fill")
                and any(use.owner.name not in ("ttl.reduce", "ttl.store") for use in value.uses)
            ):
                shared[value] = None
        elif op.name == "ttl.typecast":
            source = op.operands[0]
            if dtype(source) in narrow and dtype(op.result) == fp32:
                boundaries[op.result] = None
            elif dtype(source) == fp32 and dtype(op.result) == bf16 and source.owner.name != "ttl.attach_cb":
                boundaries[source] = None
        return ir.WalkResult.ADVANCE

    function.operation.walk(visit)

    def materialize(value, uses):
        # Insert at the definition so the same block dominates every consumer.
        with ir.InsertionPoint.after(value.owner), value.location:
            block = emitter.materialize_block(value)
        for use in uses:
            use.owner.operands[use.operand_number] = block
        return block

    # A BF16 expression can feed both a store (e.g. to a reduction input)
    # and a later elementwise op. Replaying the producer after the store
    # can fuse a second matmul with a broadcast in the same DST section.
    # On Wormhole this can return zeros for nonzero differences.
    for value in shared:
        materialize(value, list(value.uses))

    if not has_fp32_blocks:
        # BF16 inputs and outputs can keep FP32 arithmetic in registers.
        return

    # Mixed ttl.compute arguments must feed tile_typecast directly. Keep
    # full-width arithmetic on the FP32 side of each conversion. A single
    # store or reduction is already a boundary, but two stores of the same
    # expression can be fused past the first consumer's wait.
    for value in boundaries:
        uses = list(value.uses)
        if not uses or (len(uses) == 1 and uses[0].owner.name in ("ttl.store", "ttl.reduce")):
            continue
        block = materialize(value, uses)
        sources[block.owner.operands[1]].append(block)

    # Unpack mode is fixed per CB across all waits. Give default-route
    # consumers their own copy only when the other route is also needed.
    for values in sources.values():
        if all(_uses_default_unpack(use) for value in values for use in value.uses):
            continue
        for value in values:
            default_uses = [use for use in value.uses if _uses_default_unpack(use)]
            if default_uses:
                materialize(value, default_uses)


def bf16_binary_inputs(module, bindings):
    """Prove that FPU selection cannot truncate any binary operand."""
    found = False
    safe = True

    def check(op):
        nonlocal found, safe
        if op.name in ("ttl.add", "ttl.sub", "ttl.mul"):
            found = True
            for operand in op.operands:
                tile = bindings.ttcore.ir.TileType.maybe_downcast(operand.type.element_type)
                if getattr(operand.owner, "name", None) != "ttl.attach_cb" or tile.data_type_as_int != int(
                    bindings.ttcore.DataType.BFloat16
                ):
                    safe = False
        return bindings.ir.WalkResult.ADVANCE

    module.operation.walk(check)
    return found and safe


def forward_terminal_copies(function, bindings):
    """Pack a single-use BF16 result directly into a final export or send CB."""
    for branch in function.body.blocks[0].operations:
        if branch.operation.name != "scf.if" or branch.operation.regions[1].blocks:
            continue
        ops = [view.operation for view in branch.then_block.operations]
        if len(ops) < 10 or [op.name for op in ops[-4:]] != ["ttl.store", "ttl.cb_push", "ttl.cb_pop", "scf.yield"]:
            continue
        if any(op.regions and op.name != "ttl.dst_section" for op in ops):
            continue
        copy, push, pop = ops[-4:-1]
        src, dst = pop.operands[0], push.operands[0]
        value, target = copy.operands
        if src == dst or src.type != dst.type or value.owner.name != "ttl.attach_cb" or target.owner.name != "ttl.cb_reserve":
            continue
        tile = bindings.ttcore.ir.TileType.maybe_downcast(value.type.element_type)
        if tile.data_type_as_int != int(bindings.ttcore.DataType.BFloat16) or tuple(tile.shape) != (32, 32):
            continue
        # Source and destination have distinct roles even if other cores
        # consume a local copy. Check the entire transaction on this path.
        local = [op for op in ops if src in op.operands]
        if [op.name for op in local] != ["ttl.cb_reserve", "ttl.cb_push", "ttl.cb_wait", "ttl.attach_cb", "ttl.cb_pop"]:
            continue
        reserve, publish, wait, attach, _ = local
        if attach.result != value or wait.result != attach.operands[0] or target.owner.operands[0] != dst:
            continue
        if any(len(list(result.uses)) != 1 for result in (reserve.result, value, wait.result, target)):
            continue
        store = next(iter(reserve.result.uses)).owner.operation
        if (
            store.block != branch.then_block
            or store.name != "ttl.store"
            or store.operands[1] != reserve.result
            or store.attributes
            or copy.attributes
        ):
            continue
        if [op for op in ops if dst in op.operands] != [target.owner.operation, push]:
            continue
        if any(
            op.name != "ttl.cb_pop" and op not in (publish, wait, attach, target.owner.operation) for op in ops[ops.index(store) + 1 : -4]
        ):
            continue
        # Preserve the final push order. Store before releasing any inputs.
        target.owner.operation.move_before(store)
        store.operands[1] = target
        for op in (copy, pop, attach, wait, publish, reserve):
            op.erase()
