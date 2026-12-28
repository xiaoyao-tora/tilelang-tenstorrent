"""Check the post-reduction CB transactions and the values packed from DST."""

import math
import struct

from .expression import _UNARY
from .gemm_epilogue import fill_literal
from .verify_dst import _Panel, _constant, _require


_UNARY_TILES = {name + "_tile": name for name in _UNARY.values() if name not in ("log2", "neg")}
_UNARY_TILES["negative_tile"] = "neg"
_INIT_FOR_TILE = {
    **{name + "_tile": "rounding_op_tile" for name in ("ceil", "floor", "frac", "trunc")},
    "mul_unary_tile": "binop_with_scalar_tile",
}
_CB_BINARY_TILES = {"add_tiles": "add", "sub_tiles": "sub", "mul_tiles": "mul"}
_BINARY_TILES = {
    "add_binary_tile": "add",
    "sub_binary_tile": "sub",
    "mul_binary_tile": "mul",
    "div_binary_tile": "div",
    "binary_min_tile": "min",
    "binary_max_tile": "max",
}


def _describe_value(expr):
    name, *args = expr
    if name == "cb":
        return "completed sum" if args[0] is None else f"CB[{args[0]}]"
    if name == "literal":
        return repr(struct.unpack("<f", args[0])[0])
    if name == "silu":
        name = "SiLU"
    return f"{name}({', '.join(map(_describe_value, args))})"


def _verify_pointwise(seq, inputs, output, plan, expected):
    """Replay the value currently in each slot, including overwrites and copies."""
    common = None
    if seq.name == "ttkernel.binary_op_init_common":
        lhs, rhs, dest = seq.pop(seq.name).operands
        _require(lhs in inputs and rhs in inputs and dest == output, "incorrect binary configuration")
        common = (lhs, rhs)
    else:
        init = seq.pop("ttkernel.init_sfpu")
        _require(init.operands[0] in inputs and init.operands[1] == output, "incorrect epilogue SFPU configuration")

    slots = plan.slots
    covered = set()

    def verify_subblock(block, base, count):
        block.take("ttkernel.tile_regs_acquire")
        values = {}
        initialized = None
        first_binary = True

        def slot(value):
            index = _constant(value)
            _require(0 <= index < 8, "invalid BF16 epilogue slot")
            return index

        def read(value):
            index = slot(value)
            _require(index in values, "read of uninitialized GEMM epilogue slot")
            return values[index]

        def load(cb, offset):
            _require(cb in inputs, "incorrect GEMM epilogue source")
            return ("cb", inputs[cb]), block.integer(offset)

        def binary(op, lhs, rhs):
            a, i = lhs
            b, j = rhs
            _require(i is None or j is None or i == j, "mismatched GEMM epilogue tile offsets")
            return (op, a, b), i if i is not None else j

        while block.name != "ttkernel.tile_regs_commit":
            _require(block.name.startswith("ttkernel."), f"unexpected GEMM epilogue operation {block.name}")
            op = block.pop(block.name)
            name = op.name.removeprefix("ttkernel.")
            if name.endswith("_init"):
                kind = name.removesuffix("_init")
                args = tuple(op.operands)
                if kind == "copy_tile":
                    _require(len(args) == 1 and args[0] in inputs, "incorrect GEMM epilogue copy source")
                elif kind in _CB_BINARY_TILES:
                    _require(len(args) == 2 and all(cb in inputs for cb in args), "incorrect GEMM epilogue initialization")
                    if first_binary:
                        _require(common == args, "incorrect binary configuration")
                        first_binary = False
                else:
                    _require(
                        kind in _BINARY_TILES
                        or kind in ("copy_dest_values", "fill_tile")
                        or kind in _UNARY_TILES
                        or kind in _INIT_FOR_TILE.values(),
                        f"unexpected GEMM epilogue operation {name}",
                    )
                initialized = kind, args
                continue
            _require(initialized and initialized[0] == _INIT_FOR_TILE.get(name, name), f"missing initialization of {name}")
            if name == "copy_tile":
                cb, offset, dst = op.operands
                _require(initialized[1] == (cb,), "incorrect GEMM epilogue copy initialization")
                values[slot(dst)] = load(cb, offset)
            elif name == "copy_dest_values":
                src, dst = op.operands
                values[slot(dst)] = read(src)
            elif name == "fill_tile":
                dst, scalar = op.operands
                _require(getattr(scalar.owner, "name", None) == "arith.constant", "expected a constant tile fill")
                values[slot(dst)] = fill_literal(scalar.owner.attributes["value"].value), None
            elif name in _CB_BINARY_TILES:
                a, b, i, j, dst = op.operands
                _require(initialized[1] == (a, b), "incorrect GEMM epilogue operands")
                values[slot(dst)] = binary(_CB_BINARY_TILES[name], load(a, i), load(b, j))
            elif name in _BINARY_TILES:
                a, b, dst = op.operands
                values[slot(dst)] = binary(_BINARY_TILES[name], read(a), read(b))
            elif name == "mul_unary_tile":
                # ExpressionEmitter lowers log2(x) as log(x) times a float32 immediate.
                dst, scale = op.operands
                arg, offset = read(dst)
                bits = struct.unpack("I", struct.pack("f", 1.0 / math.log(2.0)))[0]
                _require(arg[0] == "log" and _constant(scale) == bits, "incorrect log2 scaling")
                values[slot(dst)] = ("log2", arg[1]), offset
            elif name in _UNARY_TILES:
                (dst,) = op.operands
                arg, offset = read(dst)
                values[slot(dst)] = (_UNARY_TILES[name], arg), offset
            else:
                _require(False, f"unexpected GEMM epilogue operation {name}")

        block.take("ttkernel.tile_regs_commit")
        block.take("ttkernel.tile_regs_wait")
        if block.name == "ttkernel.pack_tile_block":
            block.take("ttkernel.pack_tile_block", 0, output, count)
            packs = [(i, i) for i in range(count)]
        else:
            packs = []
            while block.name == "ttkernel.pack_tile":
                op = block.pop("ttkernel.pack_tile")
                _require(op.operands[1] == output and op.attributes["out_of_order"].value, "incorrect GEMM epilogue pack")
                packs.append((slot(op.operands[0]), block.integer(op.operands[2])))
        block.take("ttkernel.tile_regs_release")
        _require(0 < len(packs) <= 8, "invalid GEMM epilogue pack count")
        for src, local in packs:
            offset = base + local
            _require(0 <= local < count and offset not in covered, "overlapping or out-of-bounds epilogue pack")
            if values.get(src) != (expected, offset):
                _require(False, f"incorrect GEMM epilogue value in DST[{src}], expected {_describe_value(expected)} at tile {offset}")
            covered.add(offset)

    # The outer reserve checks space without moving the CB pointer. With
    # subblock sync, each push advances the base of the next local pack.
    per_subblock = None
    for block in _Panel.consume(seq, slots):
        reserved = block.name == "ttkernel.cb_reserve_back"
        _require(per_subblock is None or reserved == per_subblock, "mixed epilogue synchronization")
        per_subblock = reserved
        if reserved:
            _require(plan.subblock_sync and not plan.use_l1, "unexpected epilogue subblock reserve")
            base = len(covered)
            (count,) = block.offsets("ttkernel.cb_reserve_back", 1)
            _require(0 < count <= slots - base, "invalid epilogue subblock reservation")
            block.take("ttkernel.cb_reserve_back", output, count)
            verify_subblock(block, base, count)
            _require(len(covered) == base + count, "incomplete epilogue subblock pack")
            block.take("ttkernel.cb_push_back", output, count)
        else:
            verify_subblock(block, 0, slots)
    _require(len(covered) == slots, "incomplete epilogue pack")
    if not per_subblock:
        seq.take("ttkernel.cb_push_back", output, slots)


def verify_gemm_epilogue(seq, plan, cbs):
    """Match the original transactions, separately validating the math at each store."""
    sync = {"tl.tt.dfb_wait": "cb_wait_front", "tl.tt.dfb_reserve": "cb_reserve_back", "tl.tt.dfb_release": "cb_pop_front"}
    inputs = {}
    for name, ident, expected in plan.epilogue.events:
        cb = cbs[ident]
        if name == "tl.tt.dfb_compute":
            _verify_pointwise(seq, inputs, cb, plan, expected)
        else:
            _require(name in sync, f"invalid epilogue DFB operation {name}")
            seq.take(f"ttkernel.{sync[name]}", cb, plan.slots)
            if name == "tl.tt.dfb_wait":
                inputs[cb] = ident
            elif name == "tl.tt.dfb_release":
                del inputs[cb]
    _require(not inputs, "unreleased GEMM epilogue inputs")
