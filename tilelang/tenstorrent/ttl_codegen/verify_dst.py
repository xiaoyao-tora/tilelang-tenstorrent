"""Check the pinned TTKernel schedule before conversion to EmitC."""

from __future__ import annotations

from dataclasses import replace

from .block_gemm import BlockGemms
from .dst import DstGemm


class _ScheduleMismatch(RuntimeError):
    pass


def _require(condition, message):
    if not condition:
        raise _ScheduleMismatch(f"TTKernel DST GEMM verification failed: {message}")


def _constant(value):
    owner = value.owner
    _require(getattr(owner, "name", None) == "arith.constant", "expected a static integer")
    return int(owner.attributes["value"])


class _Block:
    """Consume the complete operation sequence, including nested loop bodies."""

    def __init__(self, block):
        self.block = block
        self.ops = [op.operation for op in block.operations if op.operation.name != "arith.constant"]
        self.pos = 0

    @property
    def name(self):
        return self.ops[self.pos].name if self.pos < len(self.ops) else "end of block"

    integer = staticmethod(_constant)

    def pop(self, name):
        _require(self.name == name, f"expected {name}, found {self.name}")
        op = self.ops[self.pos]
        self.pos += 1
        return op

    def take(self, name, *operands):
        op = self.pop(name)
        _require(len(op.operands) == len(operands), f"unexpected {name} operand count")
        for i, (actual, expected) in enumerate(zip(op.operands, operands, strict=True)):
            if isinstance(expected, int):
                actual = self.integer(actual)
            _require(actual == expected, f"incorrect {name} operand {i}")
        return op

    def finish(self, terminator):
        self.take(terminator)
        _require(self.pos == len(self.ops), f"unexpected operation after {terminator}")

    def reduction(self, extent, body):
        # Canonicalization folds a unit-trip loop, including its induction variable.
        if extent == 1 and self.name != "scf.for":
            body(self, 0)
            return
        loop = self.take("scf.for", 0, extent, 1)
        block = loop.regions[0].blocks[0]
        nested = _Block(block)
        body(nested, block.arguments[0])
        nested.finish("scf.yield")


def bind_dst_gemm(module, plan: DstGemm | BlockGemms) -> DstGemm | BlockGemms:
    """Capture logical-to-physical assignments before TTL conversion erases bind_cb."""
    func = next(op for op in module.body.operations if op.attributes["sym_name"].value == plan.symbol)
    indices, outputs = {}, {}
    partial = None
    for op in func.body.blocks[0].operations:
        if op.operation.name != "ttl.bind_cb":
            continue
        logical = int(op.attributes["dfb_id"])
        _require(logical not in indices, "duplicate logical DFB binding")
        indices[logical] = int(op.attributes["cb_index"])
        if "tilelang.l1_partial" in op.attributes:
            _require(partial is None and "ttl.compiler_allocated" in op.attributes, "invalid private L1 partial")
            partial = logical
        if "tilelang.gemm_result" in op.attributes:
            ordinal = int(op.attributes["tilelang.gemm_result"])
            _require(ordinal not in outputs and "ttl.compiler_allocated" in op.attributes, "invalid private GEMM result")
            outputs[ordinal] = indices[logical]
    if isinstance(plan, BlockGemms):
        _require(outputs.keys() == set(range(len(plan.blocks))), "missing or unexpected GEMM result")
        bound = []
        for ordinal, gemm in enumerate(plan.blocks):
            _require(gemm.lhs in indices and gemm.rhs in indices, "missing GEMM input")
            cbs = indices[gemm.lhs], indices[gemm.rhs], outputs[ordinal]
            _require(len(set(cbs)) == 3, "aliased physical CBs for live GEMM operands")
            bound.append(replace(gemm, physical_cbs=cbs))
        return replace(plan, blocks=tuple(bound))
    _require((partial is not None) == (plan.private_partial or plan.epilogue is not None), "missing or unexpected L1 partial")
    if partial is not None:
        physical = indices.pop(partial)
        _require(physical not in indices.values(), "aliased L1 partial")
        plan = replace(plan, partial_cb=physical)
    _require(indices.keys() == plan.buffer_tiles.keys(), "missing or unexpected TRISC DFB binding")
    _require(len(set(indices.values())) == len(indices), "aliased physical CBs for live DST GEMM operands")
    return replace(plan, physical_cbs=tuple(indices.items()))


def verify_dst_gemm(ttl_api, module, plan: DstGemm | BlockGemms):
    """Prove slot ownership, exact K coverage and the one final output transaction."""
    from ttl import ir
    from ttl.dialects import ttcore, ttkernel

    compute = [name for name, kind in ttl_api.get_ttkernel_names(module) if kind == "compute"]
    _require(compute == [plan.symbol], "expected one compute kernel")
    func = next(op for op in module.body.operations if op.attributes["sym_name"].value == plan.symbol)
    _require(len(func.body.blocks) == 1, "unexpected compute control flow")
    _require(func.attributes["fp32_dest_acc_en"].value == plan.fp32, "incorrect fp32_dest_acc_en")
    _require(not func.attributes["dst_full_sync_en"].value, "expected double-buffered DST")
    seq = _Block(func.body.blocks[0])
    configs = {cfg.dfb_index: cfg for cfg in ttl_api._resolve_dfb_configs(module)}
    args = {}
    while seq.name == "ttkernel.get_compile_time_arg_val":
        arg = seq.take("ttkernel.get_compile_time_arg_val")
        index = int(arg.attributes["arg_index"])
        _require(index in configs and index not in args, "invalid or duplicate physical CB index")
        args[index] = arg.result

    def checked_cb(index, storage, tiles):
        _require(index in args, "missing physical CB argument")
        cfg = configs[index]
        _require(
            cfg.data_format == storage and cfg.tile == (32, 32) and cfg.num_tiles == tiles,
            "incorrect physical CB format or size",
        )
        dtype = {"bfloat16": ttcore.DataType.BFloat16, "float32": ttcore.DataType.Float32}[storage]
        tile = ttcore.ir.TileType.get(module.context, 32, 32, int(dtype))
        with ir.Location.unknown(module.context):
            memref = ir.MemRefType.get([tiles * cfg.block_count], tile)
            _require(args[index].type == ttkernel.ir.CBType.get(module.context, memref), "incorrect TTKernel CB type")
        return args[index]

    if isinstance(plan, BlockGemms):
        _verify_blocks(seq, plan, checked_cb)
        return
    indices = dict(plan.physical_cbs)
    _require(indices.keys() == plan.buffer_tiles.keys(), "missing DFB allocation proof")
    expected = set(indices.values())
    if plan.private_partial or plan.epilogue:
        _require(plan.partial_cb is not None and plan.partial_cb not in expected, "invalid L1 partial binding")
        expected.add(plan.partial_cb)
    _require(args.keys() == expected, "physical CB arguments disagree with TTL allocation")
    _require(plan.slots > 0, "invalid DST slot range")
    sizes = plan.buffer_tiles
    cbs = {
        logical: checked_cb(index, plan.output_storage if logical == plan.output else plan.storage, sizes[logical])
        for logical, index in indices.items()
    }
    # Only unit-trip output loops can disappear during canonicalization.
    outputs = []
    for extent in plan.output_loops:
        if extent != 1:
            loop = seq.take("scf.for", 0, extent, 1)
            outputs.append(seq)
            seq = _Block(loop.regions[0].blocks[0])
    partial = cbs[plan.output]
    if plan.private_partial or plan.epilogue:
        _require(configs[plan.partial_cb].block_count == 1, "expected one partial block")
        partial = checked_cb(plan.partial_cb, "float32" if plan.private_partial else "bfloat16", plan.slots)
    if plan.use_l1:
        _verify_l1_transaction(seq, plan, cbs, sizes, partial)
    else:
        _verify_transaction(seq, plan, cbs[plan.lhs], cbs[plan.rhs], partial, cbs, sizes)
    if plan.epilogue:
        from .verify_epilogue import verify_gemm_epilogue

        verify_gemm_epilogue(seq, plan, {**cbs, None: partial})
    for parent in reversed(outputs):
        seq.finish("scf.yield")
        seq = parent
    seq.finish("func.return")


class _Buffers:
    """Track panel lifetimes and physical reuse of private FP32 result CBs."""

    def __init__(self, results, parent=None):
        self.results = results
        self.parent = parent
        self.live = {}
        self.reserved = {}
        self.published = {}

    def owner(self, cb):
        if cb in self.live or cb in self.reserved or cb in self.published:
            return self
        return self.parent.owner(cb) if self.parent else None

    def check_panel(self, cb, tiles, reuse):
        # Hoisting an iteration-local wait would silently reuse stale data.
        # Match the exact scope, then require a pop in that same scope.
        owner = self
        for _ in range(reuse):
            _require(owner.parent is not None, "missing enclosing panel scope")
            owner = owner.parent
        _require(owner.live.get(cb) == tiles, "missing full-panel wait in the expected scope")

    def check(self, op):
        if op.name in ("ttkernel.cb_reserve_back", "ttkernel.cb_push_back"):
            cb, count = op.operands
            if cb not in self.results:
                return
            if op.name == "ttkernel.cb_reserve_back":
                _require(self.owner(cb) is None, "reuse of a live GEMM result")
                self.reserved[cb] = _constant(count)
            else:
                _require(self.reserved.pop(cb, None) == _constant(count), "push without matching reservation")
                self.published[cb] = _constant(count)
        elif op.name == "ttkernel.cb_wait_front":
            cb, count = op.operands
            if cb in self.results:
                _require(self.published.pop(cb, None) == _constant(count), "wait without matching push")
            _require(self.owner(cb) is None, "duplicate CB wait")
            self.live[cb] = _constant(count)
        elif op.name == "ttkernel.cb_pop_front":
            cb, count = op.operands
            _require(self.live.pop(cb, None) == _constant(count), "pop without matching wait")
        else:
            for cb in self.results.intersection(op.operands):
                owner = self.owner(cb)
                _require(owner is not None and cb not in owner.published, "GEMM result used outside its lifetime")
                if op.name in ("ttkernel.pack_tile_block", "ttkernel.pack_tile"):
                    _require(cb in owner.reserved, "pack overwrites a live GEMM result")

    def finish(self):
        _require(not self.live and not self.reserved and not self.published, "buffers not released after use")


def _verify_blocks(seq, plan, checked_cb):
    """Check every GEMM, including guarded per-Core bodies, in emission order."""
    pending = iter(plan.blocks)
    # Private results may reuse the physical CB of a disjoint temporary.
    # Track its whole lifetime, including reuse before or after the GEMM.
    results = set()
    for gemm in plan.blocks:
        _require(len(gemm.physical_cbs) == 3 and min(gemm.m, gemm.n, gemm.k) > 0, "invalid GEMM allocation or dimensions")
        results.add(checked_cb(gemm.physical_cbs[2], "float32", gemm.slots))

    def visit(block, allowed, packer_on, parent=None, inherited_dst=False, loops=()):
        has_gemm = False
        buffers = _Buffers(results, parent)
        acquired = False
        while block.pos < len(block.ops):
            op = block.ops[block.pos]
            if (
                op.name == "ttkernel.cb_reserve_back"
                and block.pos + 1 < len(block.ops)
                and block.ops[block.pos + 1].name == "ttkernel.mm_block_init"
            ):
                _require(not (inherited_dst or acquired), "DST already acquired at GEMM entry")
                _require(not packer_on, "Packer L1 accumulation may be enabled at GEMM entry")
                gemm = next(pending, None)
                _require(allowed and gemm is not None, "unexpected GEMM transaction")
                has_gemm = True
                _require(len(loops) == len(gemm.loops), "incorrect GEMM loop nesting")
                for loop, (lo, hi) in zip(loops, gemm.loops, strict=True):
                    _require(tuple(map(_constant, loop.operands)) == (lo, hi, 1), "incorrect GEMM loop bounds")
                x, y, out = gemm.physical_cbs
                lhs = checked_cb(x, gemm.storage, gemm.m * gemm.k)
                rhs = checked_cb(y, gemm.storage, gemm.k * gemm.n)
                output = checked_cb(out, "float32", gemm.slots)
                if gemm.stages:
                    _require(buffers.owner(lhs) is None and buffers.owner(rhs) is None, "streamed panel already live")
                else:
                    buffers.check_panel(lhs, gemm.m * gemm.k, gemm.panel_reuse[0])
                    buffers.check_panel(rhs, gemm.k * gemm.n, gemm.panel_reuse[1])
                _require(
                    buffers.owner(output) is None,
                    "GEMM result overwrites a live CB",
                )
                _verify_transaction(block, gemm, lhs, rhs, output)
                block.take("ttkernel.cb_wait_front", output, gemm.slots)
                buffers.live[output] = gemm.slots
                continue
            _require(not op.name.startswith(("ttkernel.matmul", "ttkernel.mm_")), f"unexpected {op.name}")
            if op.name == "ttkernel.tile_regs_acquire":
                _require(not (inherited_dst or acquired), "overlapping DST acquisitions")
                acquired = True
            elif op.name == "ttkernel.tile_regs_release":
                _require(acquired, "release without a matching DST acquisition")
                acquired = False
            elif op.name == "ttkernel.pack_reconfig_l1_acc":
                # Row reductions can temporarily enable L1 accumulation.
                # A conditional reset cannot prove it ran on every path.
                packer_on = bool(_constant(op.operands[0]))
            buffers.check(op)
            after = packer_on
            for region in op.regions:
                for nested in region.blocks:
                    is_loop = op.name == "scf.for"
                    exit_packer, nested_gemm = visit(
                        _Block(nested),
                        allowed and (is_loop or (op.name == "scf.if" and not loops)),
                        packer_on,
                        buffers,
                        inherited_dst or acquired,
                        (*loops, op) if is_loop else loops,
                    )
                    if is_loop and nested_gemm:
                        _require(not exit_packer, "Packer L1 accumulation may be enabled on GEMM loop backedge")
                    has_gemm |= nested_gemm
                    after |= exit_packer
            packer_on = after
            block.pos += 1
        buffers.finish()
        _require(not acquired, "missing DST release")
        return packer_on, has_gemm

    visit(seq, True, False)
    _require(next(pending, None) is None, "missing GEMM transaction")


def _verify_transaction(seq, plan, lhs, rhs, output, cbs=None, sizes=None):
    seq.take("ttkernel.cb_reserve_back", output, plan.slots)
    if plan.stages:
        if not isinstance(plan, DstGemm):
            _require(0 < plan.slots <= 4 and plan.stages > 1 and not plan.transpose_rhs, "invalid streamed GEMM")
            cbs = {plan.lhs: lhs, plan.rhs: rhs}
            _require(
                len(plan.waits) == len(plan.releases) == 2 and set(plan.waits) == set(plan.releases) == cbs.keys(), "invalid panel lifetime"
            )
            sizes = {plan.lhs: plan.m * plan.k, plan.rhs: plan.n * plan.k}
        _verify_section(seq, plan, lhs, rhs, output, 0, 0, plan.m, plan.n, cbs, sizes)
    else:
        covered = 0
        for row, col, height, width in plan.subblocks():
            _require(0 < height * width <= 4 and col + width <= plan.n, "invalid DST subblock")
            _require(height == 1 or width == plan.n, "non-contiguous DST subblock")
            _require(row * plan.n + col == covered, "missing or overlapping GEMM output")
            _verify_section(seq, plan, lhs, rhs, output, row, col, height, width)
            covered += height * width
        _require(covered == plan.slots, "incomplete GEMM output")
    seq.take("ttkernel.cb_push_back", output, plan.slots)


def _verify_section(seq, plan, lhs, rhs, output, row, col, height, width, cbs=None, sizes=None):
    transpose_rhs = not isinstance(plan, DstGemm) and plan.transpose_rhs
    dims = (int(transpose_rhs), width, height, plan.k)
    seq.take("ttkernel.mm_block_init", lhs, rhs, output, *dims)
    seq.take("ttkernel.tile_regs_acquire")
    seq.take("ttkernel.mm_block_init_short", lhs, rhs, *dims)

    def matmul(block, kt):
        def panel_index(base, stride):
            if isinstance(kt, int):
                return base + kt * stride
            step = kt if stride == 1 else block.take("arith.muli", kt, stride).result
            return step if base == 0 else block.take("arith.addi", step, base).result

        left = panel_index(row * plan.k, 1)
        if transpose_rhs and row == col and block.name == "ttkernel.matmul_block":
            # The two panel offsets coincide and CSE may reuse the LHS index.
            right = left
        else:
            right = panel_index(col * plan.k, 1) if transpose_rhs else panel_index(col, plan.n)
        block.take("ttkernel.matmul_block", lhs, rhs, left, right, 0, *dims)

    def stage(block, _):
        for i in plan.waits:
            block.take("ttkernel.cb_wait_front", cbs[i], sizes[i])
        block.reduction(plan.k, matmul)
        for i in plan.releases:
            block.take("ttkernel.cb_pop_front", cbs[i], sizes[i])

    if plan.stages:
        seq.reduction(plan.stages, stage)
    else:
        seq.reduction(plan.k, matmul)
    seq.take("ttkernel.tile_regs_commit")
    seq.take("ttkernel.tile_regs_wait")
    start = row * plan.n + col
    if not start and seq.name == "ttkernel.pack_tile_block":
        seq.take("ttkernel.pack_tile_block", 0, output, height * width)
    else:
        for index in range(height * width):
            pack = seq.take("ttkernel.pack_tile", index, output, start + index)
            if start:
                _require(pack.attributes["out_of_order"].value, "subblock pack requires an absolute output index")
    seq.take("ttkernel.tile_regs_release")


class _Panel(_Block):
    """Resolve TT-Lang's static subblock indices for one panel, never unroll the stream."""

    def __init__(self, block, indices):
        super().__init__(block)
        self.indices = indices

    def integer(self, value):
        return self.indices[value] if value in self.indices else _constant(value)

    @property
    def name(self):
        # lower-affine leaves only integer additions and multiplications
        # for the absolute panel and output tile offsets.
        while super().name in ("arith.addi", "arith.muli"):
            op = self.ops[self.pos]
            a, b = map(self.integer, op.operands)
            self.indices[op.result] = a + b if op.name == "arith.addi" else a * b
            self.pos += 1
        return super().name

    def offsets(self, name, *positions):
        _require(self.name == name, f"expected {name}, found {self.name}")
        operands = self.ops[self.pos].operands
        return tuple(self.integer(operands[i]) for i in positions)

    @classmethod
    def consume(cls, seq, slots):
        panel = cls(seq.block, {})
        panel.pos = seq.pos
        yield from panel.subblocks(slots)
        seq.pos = panel.pos

    def subblocks(self, remaining, depth=0):
        while self.name == "scf.for":
            start, end, step = self.offsets("scf.for", 0, 1, 2)
            _require(depth < 2 and start == 0 and 0 < step <= end <= remaining, "invalid subblock bounds")
            loop = self.take("scf.for", start, end, step)
            body = loop.regions[0].blocks[0]
            trips = range(start, end, step)
            for i in trips:
                nested = _Panel(body, {**self.indices, body.arguments[0]: i})
                yield from nested.subblocks(remaining // len(trips), depth + 1)
                nested.finish("scf.yield")
        while self.name == "ttkernel.tile_regs_acquire" or (depth and self.name == "ttkernel.cb_reserve_back"):
            yield self


def _verify_l1_transaction(seq, plan, cbs, sizes, partial):
    lhs, rhs, output = cbs[plan.lhs], cbs[plan.rhs], cbs[plan.output]
    capacity = 4 if plan.fp32 else 8
    seq.take("ttkernel.cb_reserve_back", partial, plan.slots)
    layouts = set()
    while seq.name == "ttkernel.mm_block_init":
        width, height = map(_constant, seq.ops[seq.pos].operands[4:6])
        _require(0 < width <= plan.n and 0 < height <= plan.m and width * height <= capacity, "invalid L1 subblock")
        seq.take("ttkernel.mm_block_init", lhs, rhs, partial, 0, width, height, plan.k)
        layouts.add((width, height))
    seq.take("ttkernel.pack_reconfig_l1_acc", 0)

    def pack(block, cb, offsets, covered):
        block.take("ttkernel.tile_regs_commit")
        block.take("ttkernel.tile_regs_wait")
        for slot, offset in enumerate(offsets):
            op = block.take("ttkernel.pack_tile", slot, cb, offset)
            _require(op.attributes["out_of_order"].value, "L1 pack requires absolute addressing")
            _require(0 <= offset < plan.slots and offset not in covered, "overlapping or invalid output tile")
            covered.add(offset)
        block.take("ttkernel.tile_regs_release")

    def stage(block, iv):
        for i in plan.waits:
            block.take("ttkernel.cb_wait_front", cbs[i], sizes[i])
        covered = set()
        for sub in _Panel.consume(block, plan.slots):
            sub.take("ttkernel.tile_regs_acquire")
            width, height = sub.offsets("ttkernel.mm_block_init_short", 3, 4)
            _require((width, height) in layouts, "missing L1 matmul initialization")
            dims = (0, width, height, plan.k)
            sub.take("ttkernel.mm_block_init_short", lhs, rhs, *dims)
            inner = None
            if sub.name == "scf.for":
                inner = sub.take("scf.for", 0, plan.k, 1).regions[0].blocks[0]
            else:
                _require(plan.k == 1, "missing panel K loop")
            for k in range(plan.k):
                mm = _Panel(inner, {**sub.indices, inner.arguments[0]: k}) if inner is not None else sub
                if k == 0:
                    left, col = mm.offsets("ttkernel.matmul_block", 2, 3)
                    row = left // plan.k
                    _require(0 <= row <= plan.m - height and 0 <= col <= plan.n - width, "invalid panel origin")
                mm.take("ttkernel.matmul_block", lhs, rhs, row * plan.k + k, k * plan.n + col, 0, *dims)
                if inner is not None:
                    mm.finish("scf.yield")
            offsets = [(row + i) * plan.n + col + j for i in range(height) for j in range(width)]
            pack(sub, partial, offsets, covered)
        _require(len(covered) == plan.slots, "incomplete L1 panel")
        # Only the first complete panel can turn on accumulation. No other
        # packs may execute until the mode has been switched off again.
        if isinstance(iv, int):
            block.take("ttkernel.pack_reconfig_l1_acc", 1)
        else:
            cond = block.take("arith.cmpi", iv, 0)
            _require(int(cond.attributes["predicate"]) == 0, "expected first-panel equality")
            guard = block.take("scf.if", cond.result)
            _require(not guard.regions[1].blocks, "unexpected L1 else branch")
            enable = _Block(guard.regions[0].blocks[0])
            enable.take("ttkernel.pack_reconfig_l1_acc", 1)
            enable.finish("scf.yield")
        for i in plan.releases:
            block.take("ttkernel.cb_pop_front", cbs[i], sizes[i])

    seq.reduction(plan.stages, stage)
    seq.take("ttkernel.cb_push_back", partial, plan.slots)
    seq.take("ttkernel.pack_reconfig_l1_acc", 0)
    if not plan.private_partial:
        return
    seq.take("ttkernel.cb_wait_front", partial, plan.slots)
    seq.take("ttkernel.cb_reserve_back", output, plan.slots)
    if plan.target_arch == "wormhole_b0":
        seq.take("ttkernel.pack_reconfig_data_format", output)
    seq.take("ttkernel.init_sfpu", partial, output)
    converted = set()
    for sub in _Panel.consume(seq, plan.slots):
        sub.take("ttkernel.tile_regs_acquire")
        sub.take("ttkernel.copy_tile_init", partial)
        offsets = []
        while sub.name == "ttkernel.copy_tile":
            (offset,) = sub.offsets("ttkernel.copy_tile", 1)
            sub.take("ttkernel.copy_tile", partial, offset, len(offsets))
            offsets.append(offset)
        _require(0 < len(offsets) <= capacity, "invalid narrowing subblock")
        _narrowing_casts(sub, len(offsets))
        pack(sub, output, offsets, converted)
    _require(len(converted) == plan.slots, "incomplete final narrowing")
    seq.take("ttkernel.cb_push_back", output, plan.slots)
    seq.take("ttkernel.cb_pop_front", partial, plan.slots)


def _narrowing_casts(seq, slots):
    casts = [seq.take("ttkernel.typecast_tile_init")]
    casts.extend(seq.take("ttkernel.typecast_tile", i) for i in range(slots))
    for op in casts:
        _require(
            str(op.attributes["in_dtype"]) == "#ttcore.supportedDataTypes<f32>"
            and str(op.attributes["out_dtype"]) == "#ttcore.supportedDataTypes<bf16>",
            "unexpected narrowing",
        )
    return casts


def _reuse_binary_config(seq, output, slots, configs):
    """Reuse the native BF16 configuration for a final, pointwise add or subtract."""
    prefix = seq.ops[seq.pos : seq.pos + 6]
    if len(prefix) != 6 or prefix[3].name != "ttkernel.binary_op_init_common":
        return
    first, _, _, common, _, init = prefix
    if init.name not in ("ttkernel.add_tiles_init", "ttkernel.sub_tiles_init"):
        return
    lhs, rhs, dst = common.operands
    if output not in (lhs, rhs) or len({lhs, rhs, dst}) != 3:
        return
    for cb in (lhs, rhs, dst):
        if getattr(cb.owner, "name", None) != "ttkernel.get_compile_time_arg_val":
            return
        cfg = configs.get(int(cb.owner.attributes["arg_index"]))
        if cfg is None or cfg.data_format != "bfloat16" or cfg.tile != (32, 32) or cfg.num_tiles != slots:
            return

    def inputs(name):
        # Release order may differ from wait order. Keep both unchanged.
        pending = {lhs, rhs}
        while pending:
            _require(seq.name == name, f"expected {name} on both inputs")
            cb = seq.ops[seq.pos].operands[0]
            _require(cb in pending, f"duplicate or unexpected {name}")
            seq.take(name, cb, slots)
            pending.remove(cb)

    try:
        inputs("ttkernel.cb_wait_front")
        seq.take("ttkernel.cb_reserve_back", dst, slots)
        seq.take(common.name, lhs, rhs, dst)
        seq.take("ttkernel.tile_regs_acquire")
        seq.take(init.name, lhs, rhs)
        for i in range(slots):
            seq.take(init.name.removesuffix("_init"), lhs, rhs, i, i, i)
        seq.take("ttkernel.tile_regs_commit")
        seq.take("ttkernel.tile_regs_wait")
        seq.take("ttkernel.pack_tile_block", 0, dst, slots)
        seq.take("ttkernel.tile_regs_release")
        inputs("ttkernel.cb_pop_front")
        seq.take("ttkernel.cb_push_back", dst, slots)
        seq.finish("scf.yield")
    except _ScheduleMismatch:
        return
    # The operation-specific init configures both unpack and math. It uses
    # CB descriptors only. No tile may be read before both waits complete.
    init.move_before(first)
    common.erase()


def _fold_narrowing(block, plan, configs):
    """Recognize one full-K transaction followed by a one-to-one DST reload."""
    seq = _Block(block)
    if len(seq.ops) < 16 or plan.slots > 4 or plan.loops or plan.storage != "bfloat16":
        return
    inputs = 0 if plan.stages else 2
    if [op.name for op in seq.ops[: inputs + 2]] != ["ttkernel.cb_wait_front"] * inputs + [
        "ttkernel.cb_reserve_back",
        "ttkernel.mm_block_init",
    ]:
        return
    reserve, init, _, short_init = seq.ops[inputs : inputs + 4]
    lhs, rhs, partial = init.operands[:3]
    if tuple(int(x.owner.attributes["arg_index"]) for x in (lhs, rhs, partial)) != plan.physical_cbs:
        return
    panels = {lhs: plan.m * plan.k, rhs: plan.k * plan.n}
    if not plan.stages:
        seq.take("ttkernel.cb_wait_front", lhs, panels[lhs])
        seq.take("ttkernel.cb_wait_front", rhs, panels[rhs])
    _verify_transaction(seq, plan, lhs, rhs, partial)
    publish = seq.ops[seq.pos - 1]
    pack = seq.ops[seq.pos - 3]
    if pack.name != "ttkernel.pack_tile_block":
        return
    commit = seq.ops[seq.pos - 5]
    if commit.name != "ttkernel.tile_regs_commit":
        return
    wait = seq.take("ttkernel.cb_wait_front", partial, plan.slots)
    if not plan.stages:
        seq.take("ttkernel.cb_pop_front", lhs, panels[lhs])
        seq.take("ttkernel.cb_pop_front", rhs, panels[rhs])
    if seq.name != "ttkernel.cb_reserve_back":
        return
    start = seq.pos
    output = seq.ops[start].operands[0]
    if output in (lhs, rhs, partial):
        return
    cfg = configs[int(output.owner.attributes["arg_index"])]
    if cfg.data_format != "bfloat16" or cfg.tile != (32, 32) or cfg.num_tiles != plan.slots:
        return
    seq.take("ttkernel.cb_reserve_back", output, plan.slots)
    seq.take("ttkernel.pack_reconfig_data_format", output)
    seq.take("ttkernel.init_sfpu", partial, output)
    seq.take("ttkernel.tile_regs_acquire")
    seq.take("ttkernel.copy_tile_init", partial)
    for slot in range(plan.slots):
        seq.take("ttkernel.copy_tile", partial, slot, slot)
    casts = _narrowing_casts(seq, plan.slots)
    seq.take("ttkernel.tile_regs_commit")
    seq.take("ttkernel.tile_regs_wait")
    seq.take("ttkernel.pack_tile_block", 0, output, plan.slots)
    seq.take("ttkernel.tile_regs_release")
    seq.take("ttkernel.cb_pop_front", partial, plan.slots)
    stop = seq.pos
    seq.take("ttkernel.cb_push_back", output, plan.slots)
    # Both paths have identical slots and ordering. Retain every SFPU
    # round-to-nearest-even operation after the full reduction, before pack.
    reserve.operands[0] = init.operands[2] = pack.operands[1] = output
    for op in casts:
        op.move_before(commit)
    # _verify_section matched long init, acquire and short init with
    # identical operands and dimensions. The long init already emits
    # matmul_block_init and acquire changes only DST ownership.
    for op in [short_init, publish, wait, *seq.ops[start:stop]]:
        if op not in casts:
            op.erase()
    _reuse_binary_config(seq, output, plan.slots, configs)
    return casts[1:]


def fold_guarded_narrowing(ttl_api, module, plan):
    """Run only after verifying every original GEMM and private CB lifetime."""
    if not isinstance(plan, BlockGemms):
        return
    func = next(op for op in module.body.operations if op.attributes["sym_name"].value == plan.symbol)
    branches = [op for op in func.body.blocks[0].operations if op.operation.name == "scf.if"]
    if len(branches) != len(plan.blocks):
        return
    configs = {cfg.dfb_index: cfg for cfg in ttl_api._resolve_dfb_configs(module)}
    groups = []
    for branch, gemm in zip(branches, plan.blocks, strict=True):
        try:
            casts = _fold_narrowing(branch.then_block, gemm, configs)
            if casts:
                groups.append(casts)
        except _ScheduleMismatch:
            # The epilogue is optional. Keep the verified unfused schedule.
            continue
    return groups
