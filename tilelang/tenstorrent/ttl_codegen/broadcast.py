"""Reuse BF16 pointwise results before broadcasting across multiple tiles."""

from collections import defaultdict

_ARITHMETIC = {"ttl.add", "ttl.sub", "ttl.mul"}
_EXP = {"ttl.exp", "ttl.exp2"}


def _matches(small, wide, broadcasts):
    # The leaves must be the very same SSA values, including the CB wait
    # generation. A one-tile grid may still need an intra-tile broadcast.
    a, b = small.owner, wide.owner
    if getattr(b, "name", None) == "ttl.block.broadcast":
        if b.operands[0] != small:
            return False
        broadcasts.append(b)
        return True
    if getattr(a, "name", None) not in _ARITHMETIC | {"ttl.fill"} or a.name != getattr(b, "name", None):
        return False
    if small.type.element_type != wide.type.element_type or dict(a.attributes) != dict(b.attributes):
        return False
    return all(_matches(x, y, broadcasts) for x, y in zip(a.operands, b.operands, strict=True))


def _last_store(op, positions):
    """Only follow single-use chains in this straight-line block."""
    while True:
        uses = list(op.result.uses)
        if len(uses) != 1:
            return None
        op = uses[0].owner.operation
        if op not in positions:
            return None
        if op.name == "ttl.store":
            return positions[op]
        if op.name not in _ARITHMETIC | {"ttl.div", "ttl.block.broadcast"}:
            return None


def _pairs(block):
    positions = {view.operation: i for i, view in enumerate(block.operations)}
    candidates = []
    for op in positions:
        if op.name not in _EXP:
            continue
        typ = op.result.type
        if list(typ.shape) == [1, 1]:
            candidates.append(op)
            continue
        # Amortize the extra single-tile pack and unpack over a wide block.
        if len(typ.shape) != 2 or min(typ.shape) != 1 or max(typ.shape) < 4:
            continue
        for small in reversed(candidates):
            if small.name != op.name or small.result.type.element_type != typ.element_type or dict(small.attributes) != dict(op.attributes):
                continue
            broadcasts = []
            if not _matches(small.operands[0], op.operands[0], broadcasts) or not broadcasts:
                continue
            attrs = broadcasts[0].attributes
            if any(dict(x.attributes) != dict(attrs) or x.result.type != typ for x in broadcasts):
                continue
            first, last = _last_store(small, positions), _last_store(op, positions)
            if first is not None and last is not None:
                yield positions[small], max(first, last), small, op, attrs
                candidates.remove(small)
                break


def _backup(module, ir):
    # The compiler ABI accepts ir.Module, while cloning the outer operation
    # returns a builtin.ModuleOp. Clone each independent function instead.
    copy = ir.Module.create(loc=module.operation.location)
    for key, attr in module.operation.attributes.items():
        copy.operation.attributes[key] = attr
    ip = ir.InsertionPoint(copy.body)
    for func in module.body.operations:
        func.operation.clone(ip=ip)
    return copy


def share_broadcast_expressions(module, bindings):
    """Keep the original program for a capacity fallback on constrained devices."""
    backup = None
    for func in module.body.operations:
        if "fp32_dest_acc_en" not in func.attributes or func.attributes["fp32_dest_acc_en"].value:
            continue
        entry = func.body.blocks[0]
        # Reuse scratch only among sibling, non-looping core branches.
        # Each completed store releases all its attached operands in TTLInsertCBSync.
        scratch = defaultdict(list)
        for branch in list(entry.operations):
            if branch.operation.name != "scf.if":
                continue
            block = branch.then_block
            if any(view.operation.regions for view in block.operations):
                continue
            ends = {}
            for start, end, small, wide, attrs in sorted(_pairs(block), key=lambda pair: pair[0]):
                typ = small.result.type
                tile = bindings.ttcore.ir.TileType.maybe_downcast(typ.element_type)
                if tile.data_type_as_int != int(bindings.ttcore.DataType.BFloat16) or tuple(tile.shape) != (32, 32):
                    continue
                if backup is None:
                    ir, ttl = bindings.ir, bindings.ttl
                    backup = _backup(module, ir)
                    next_index = (
                        max(
                            int(v.attributes["cb_index"])
                            for f in module.body.operations
                            for v in f.body.blocks[0].operations
                            if v.operation.name == "ttl.bind_cb"
                        )
                        + 1
                    )
                cb = next((item for item in scratch[typ] if ends.get(item, -1) < start), None)
                if cb is None:
                    with ir.InsertionPoint.at_block_begin(entry), small.location:
                        cb_type = ttl.CircularBufferType.get(module.context, list(typ.shape), typ.element_type, 1)
                        cb = ttl.bind_cb(cb_type, next_index, block_count=1)
                        cb.owner.attributes["ttl.compiler_allocated"] = ir.UnitAttr.get()
                    scratch[typ].append(cb)
                    next_index += 1
                ends[cb] = end
                (use,) = small.result.uses
                with ir.InsertionPoint.after(small), small.location:
                    ttl.store(small.result, ttl.cb_reserve(typ, cb))
                    ttl.cb_push(cb)
                    saved = ttl.attach_cb(typ, ttl.cb_wait(typ, cb), cb)
                use.owner.operands[use.operand_number] = saved
                with ir.InsertionPoint(wide), wide.location:
                    result = ttl.block_broadcast(wide.result.type, saved, attrs["dims"], attrs["shape"])
                wide.result.replace_all_uses_with(result)
                wide.erase()
    return backup
