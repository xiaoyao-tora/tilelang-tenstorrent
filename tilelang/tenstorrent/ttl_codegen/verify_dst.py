"""Check the pinned TTKernel schedule before conversion to EmitC."""

from __future__ import annotations

from dataclasses import replace

from .block_gemm import BlockGemms
from .dst import DstGemm


def _require(condition, message):
    if not condition:
        raise RuntimeError(f"TTKernel DST GEMM verification failed: {message}")


def _constant(value):
    owner = value.owner
    _require(getattr(owner, "name", None) == "arith.constant", "expected a static integer")
    return int(owner.attributes["value"])


class _Block:
    """Consume the complete operation sequence, including nested loop bodies."""

    def __init__(self, block):
        self.ops = [op.operation for op in block.operations if op.operation.name != "arith.constant"]
        self.pos = 0

    @property
    def name(self):
        return self.ops[self.pos].name if self.pos < len(self.ops) else "end of block"

    def take(self, name, *operands):
        _require(self.name == name, f"expected {name}, found {self.name}")
        op = self.ops[self.pos]
        self.pos += 1
        _require(len(op.operands) == len(operands), f"unexpected {name} operand count")
        for i, (actual, expected) in enumerate(zip(op.operands, operands, strict=True)):
            if isinstance(expected, int):
                actual = _constant(actual)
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
    for op in func.body.blocks[0].operations:
        if op.operation.name != "ttl.bind_cb":
            continue
        logical = int(op.attributes["dfb_id"])
        _require(logical not in indices, "duplicate logical DFB binding")
        indices[logical] = int(op.attributes["cb_index"])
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
    _require(indices.keys() == {plan.lhs, plan.rhs, plan.output}, "missing or unexpected TRISC DFB binding")
    _require(len(set(indices.values())) == 3, "aliased physical CBs for live DST GEMM operands")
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
    _require(indices.keys() == {plan.lhs, plan.rhs, plan.output}, "missing DFB allocation proof")
    _require(args.keys() == set(indices.values()), "physical CB arguments disagree with TTL allocation")
    _require(0 < plan.slots <= (4 if plan.fp32 else 8), "invalid DST slot range")
    sizes = {plan.lhs: plan.m * plan.k, plan.rhs: plan.k * plan.n, plan.output: plan.slots}
    cbs = {
        logical: checked_cb(index, plan.output_storage if logical == plan.output else plan.storage, sizes[logical])
        for logical, index in indices.items()
    }
    _verify_transaction(seq, plan, cbs[plan.lhs], cbs[plan.rhs], cbs[plan.output], cbs, sizes)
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
    if isinstance(plan, DstGemm):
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

    if isinstance(plan, DstGemm):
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
