"""Check the pinned TTKernel schedule before conversion to EmitC."""

from __future__ import annotations

from dataclasses import replace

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


def bind_dst_gemm(module, plan: DstGemm) -> DstGemm:
    """Capture logical-to-physical assignments before TTL conversion erases bind_cb."""
    func = next(op for op in module.body.operations if op.attributes["sym_name"].value == plan.symbol)
    indices = {}
    for op in func.body.blocks[0].operations:
        if op.operation.name != "ttl.bind_cb":
            continue
        logical = int(op.attributes["dfb_id"])
        _require(logical not in indices, "duplicate logical DFB binding")
        indices[logical] = int(op.attributes["cb_index"])
    _require(indices.keys() == {plan.lhs, plan.rhs, plan.output}, "missing or unexpected TRISC DFB binding")
    _require(len(set(indices.values())) == 3, "aliased physical CBs for live DST GEMM operands")
    return replace(plan, physical_cbs=tuple(indices.items()))


def verify_dst_gemm(ttl_api, module, plan: DstGemm):
    """Prove slot ownership, exact K coverage and the one final output transaction."""
    from ttl import ir
    from ttl.dialects import ttcore, ttkernel

    compute = [name for name, kind in ttl_api.get_ttkernel_names(module) if kind == "compute"]
    _require(compute == [plan.symbol], "expected one compute kernel")
    func = next(op for op in module.body.operations if op.attributes["sym_name"].value == plan.symbol)
    _require(len(func.body.blocks) == 1, "unexpected compute control flow")
    _require(func.attributes["fp32_dest_acc_en"].value == plan.fp32, "incorrect fp32_dest_acc_en")
    _require(not func.attributes["dst_full_sync_en"].value, "expected double-buffered DST")
    _require(0 < plan.slots <= (4 if plan.fp32 else 8), "invalid DST slot range")
    seq = _Block(func.body.blocks[0])
    configs = {cfg.dfb_index: cfg for cfg in ttl_api._resolve_dfb_configs(module)}
    dtype = {"bfloat16": ttcore.DataType.BFloat16, "float32": ttcore.DataType.Float32}[plan.storage]
    tile = ttcore.ir.TileType.get(module.context, 32, 32, int(dtype))
    indices = dict(plan.physical_cbs)
    _require(indices.keys() == {plan.lhs, plan.rhs, plan.output}, "missing DFB allocation proof")
    args = {}
    while seq.name == "ttkernel.get_compile_time_arg_val":
        arg = seq.take("ttkernel.get_compile_time_arg_val")
        index = int(arg.attributes["arg_index"])
        _require(index in configs and index not in args, "invalid or duplicate physical CB index")
        args[index] = arg.result
    _require(args.keys() == set(indices.values()), "physical CB arguments disagree with TTL allocation")
    sizes = {plan.lhs: plan.m * plan.k, plan.rhs: plan.k * plan.n, plan.output: plan.slots}
    cbs = {}
    for logical, index in indices.items():
        cfg = configs[index]
        tiles = sizes[logical]
        _require(
            cfg.data_format == plan.storage and cfg.tile == (32, 32) and cfg.num_tiles == tiles,
            "incorrect physical CB format or size",
        )
        with ir.Location.unknown(module.context):
            memref = ir.MemRefType.get([tiles * cfg.block_count], tile)
            _require(args[index].type == ttkernel.ir.CBType.get(module.context, memref), "incorrect TTKernel CB type")
        cbs[logical] = args[index]
    lhs, rhs, output = cbs[plan.lhs], cbs[plan.rhs], cbs[plan.output]
    dims = (0, plan.n, plan.m, plan.k)
    seq.take("ttkernel.cb_reserve_back", output, plan.slots)
    seq.take("ttkernel.mm_block_init", lhs, rhs, output, *dims)
    seq.take("ttkernel.tile_regs_acquire")
    seq.take("ttkernel.mm_block_init_short", lhs, rhs, *dims)

    def matmul(block, kt):
        rhs_index = kt
        if plan.k > 1 and plan.n > 1:
            rhs_index = block.take("arith.muli", kt, plan.n).result
        block.take("ttkernel.matmul_block", lhs, rhs, kt, rhs_index, 0, *dims)

    def stage(block, _):
        for i in plan.waits:
            block.take("ttkernel.cb_wait_front", cbs[i], sizes[i])
        block.reduction(plan.k, matmul)
        for i in plan.releases:
            block.take("ttkernel.cb_pop_front", cbs[i], sizes[i])

    seq.reduction(plan.stages, stage)
    seq.take("ttkernel.tile_regs_commit")
    seq.take("ttkernel.tile_regs_wait")
    if seq.name == "ttkernel.pack_tile_block":
        seq.take("ttkernel.pack_tile_block", 0, output, plan.slots)
    else:
        for index in range(plan.slots):
            seq.take("ttkernel.pack_tile", index, output, index)
    seq.take("ttkernel.tile_regs_release")
    seq.take("ttkernel.cb_push_back", output, plan.slots)
    seq.finish("func.return")
