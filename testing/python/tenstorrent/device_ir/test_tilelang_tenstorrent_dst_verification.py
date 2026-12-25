"""Mutation tests for the Device IR contract consumed by DST codegen."""

import pytest

from examples.tenstorrent.summa import make_summa
from testing.python.tenstorrent._support.reference import _core_statements, _with_core_statements
from testing.python.tenstorrent.e2e.gemm_variation.epilogue import make_gemm_epilogue
from testing.python.tenstorrent.e2e.gemm_variation.kernel import make_balanced_gemm
from tilelang import tvm
from tilelang.tenstorrent import codegen, lower_tenstorrent_ir, transform
from tvm import tirx

_TARGET = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})


def _lower(schedule, **options):
    config = dict(core_m=2, core_n=2, k_stages=2, block_m=64, block_n=64, block_k=32, accum_dtype="bfloat16")
    func = make_summa(dm_schedule=schedule, gemm_accumulation="dst", **(config | options))
    return lower_tenstorrent_ir(tvm.IRModule({"main": func}), _TARGET)


def _rewrite(mod, symbol, kind, mutate):
    func = mod[symbol]
    body = tirx.stmt_functor.ir_transform(func.body, None, mutate, [kind])
    assert not body.same_as(func.body)
    mod.update_func(mod.get_global_var(symbol), func.with_body(body))


def _reject(mod, message):
    with pytest.raises(ValueError, match=message):
        transform.VerifyTenstorrentDeviceIR()(mod)
    with pytest.raises(ValueError, match=message):
        codegen.build_ttl_without_compile(mod, _TARGET)


@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize(
    "axis,offset",
    [(0, 64), (1, 64), (0, -32), (1, -32), (0, 32), (1, 32), (1, None), (1, "overflow")],
)
def test_dst_output_region_bounds(schedule, axis, offset):
    mod = _lower(schedule)

    def shift(call):
        if call.op.name != "tl.tt.dfb_to_tensor_nd":
            return None
        attrs = dict(call.annotations)
        starts = list(attrs["tt.starts"])
        if offset == "overflow":
            starts[axis] = tirx.IntImm("int64", 2**63 - 32)
        elif offset is None:
            # Halving the stride overlaps one tile of the adjacent block.
            starts[axis] = starts[axis] // 2
        else:
            starts[axis] = starts[axis] + offset
        attrs["tt.starts"] = starts
        return tirx.Call(call.dtype, call.op, call.args, attrs, call.span)

    writer = "main_brisc" if schedule == "row_col" else "main_ncrisc"
    _rewrite(mod, writer, "tirx.Call", shift)
    _reject(mod, "overlap" if offset is None else "bounds")


@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize("mutation", ["false", "conditional", "outer_if", "init", "match", "allocation", "iter_var"])
def test_dst_requires_unconditional_trisc(schedule, mutation):
    mod = _lower(schedule)

    def change(node):
        block = node.block
        if block.name_hint != "tt_device_core_work":
            return None
        condition = tirx.call_intrin("int32", tvm.ir.Op.get("tl.tt.core_x")) == 0
        if mutation == "outer_if":
            return tirx.IfThenElse(condition, node, None)
        if mutation in ("false", "conditional"):
            return tirx.SBlockRealize([], False if mutation == "false" else condition, block)
        buf = tirx.decl_buffer((32, 32), "bfloat16", scope="local.fragment")
        src = tirx.decl_buffer((32, 32), "bfloat16", scope="local.fragment")
        match = tirx.MatchBufferRegion(buf, tirx.BufferRegion(src, [tvm.ir.Range(0, 32)] * 2))
        axes = [tirx.IterVar(tvm.ir.Range(0, 1), tirx.Var("i", "int32"), tirx.IterVar.DataPar)] if mutation == "iter_var" else []
        changed = tirx.SBlock(
            axes,
            [],
            [],
            block.name_hint,
            block.body,
            init=tirx.Evaluate(0) if mutation == "init" else None,
            match_buffers=[match] if mutation == "match" else [],
            alloc_buffers=[src] if mutation in ("allocation", "match") else [],
            annotations=block.annotations,
        )
        return tirx.SBlockRealize([0] if axes else [], True, changed)

    _rewrite(mod, "main_trisc", "tirx.SBlockRealize", change)
    _reject(mod, "unconditional canonical TRISC")


@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize("padding", [0, 32])
def test_dst_valid_output_region(schedule, padding):
    from testing.python.tenstorrent._support.dst_summa import make_b_first_summa

    # Exactly reach the last row/column or leave the last tile untouched.
    program = make_b_first_summa(
        core_m=2,
        core_n=2,
        block_m=32,
        block_n=32,
        block_k=32,
        k_stages=2,
        input_dtype="bfloat16",
        accum_dtype="bfloat16",
        dm_schedule=schedule,
        output_padding=padding,
    )
    mod = lower_tenstorrent_ir(tvm.IRModule({"main": program}), _TARGET)
    transform.VerifyTenstorrentDeviceIR()(mod)


def _rewrite_stage(mod, change):
    def replace(seq):
        if len(seq.seq) == 5 and isinstance(seq.seq[2], tirx.Evaluate) and seq.seq[2].value.op.name == "tl.tt.gemm_update":
            return tirx.SeqStmt(change(list(seq.seq)))
        return None

    _rewrite(mod, "main_trisc", "tirx.SeqStmt", replace)


@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize("pos", [0, 3], ids=["wait", "release"])
def test_dst_reject_duplicate_panel_transaction(schedule, pos):
    mod = _lower(schedule)

    def duplicate(stage):
        stage[pos + 1] = stage[pos]
        return stage

    _rewrite_stage(mod, duplicate)
    _reject(mod, "DFB|wait|release")


@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize("pos", [0, 3], ids=["wait", "release"])
def test_dst_reversed_panel_transactions(monkeypatch, schedule, pos):
    ttl_api = pytest.importorskip("ttl.ttl_api")
    from tilelang.tenstorrent.ttlang_adapter import compile_ttl_module

    mod = _lower(schedule, block_m=32)

    def swap(stage):
        stage[pos], stage[pos + 1] = stage[pos + 1], stage[pos]
        return stage

    _rewrite_stage(mod, swap)
    artifact = codegen.build_ttl_without_compile(mod, _TARGET)
    plan = artifact.metadata.dst_gemm
    assert (plan.waits if pos == 0 else plan.releases) == (plan.rhs, plan.lhs)
    cpp = None

    def inspect(module, *args, **kwargs):
        nonlocal cpp
        cpp = ttl_api.ttkernel_to_cpp_by_name(module, plan.symbol)

    monkeypatch.setattr(ttl_api, "_compile_ttnn_kernel", inspect)
    compile_ttl_module(artifact)
    assert cpp is not None and "matmul_block(" in cpp


@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize("fault", ["overlap", "bounds"])
def test_streaming_gemm_checks_every_output_iteration(schedule, fault):
    program = make_balanced_gemm(256, 256, 128, bm=64, bn=64, bk=64, grid_x=2, grid_y=2, dm_schedule=schedule)
    mod = lower_tenstorrent_ir(tvm.IRModule({"main": program}), _TARGET)

    def shift(call):
        if call.op.name != "tl.tt.dfb_to_tensor_nd":
            return None
        attrs = dict(call.annotations)
        row, col = attrs["tt.starts"]
        # The first block at each core stays in bounds. Only subsequent
        # iterations of the inner output loop expose the invalid stride.
        attrs["tt.starts"] = [row, col // 128 * 128 if fault == "overlap" else col + (col % 128) * 4]
        return tirx.Call(call.dtype, call.op, call.args, attrs, call.span)

    writer = "main_brisc" if schedule == "row_col" else "main_ncrisc"
    _rewrite(mod, writer, "tirx.Call", shift)
    with pytest.raises(ValueError, match=fault):
        codegen.build_ttl_without_compile(mod, _TARGET)


@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize("block", [64, 96])
@pytest.mark.parametrize("order", ["one_ahead", "all_ahead", "conditional", "extra_wait"])
def test_gemm_side_input_progress(schedule, block, order):
    program = make_gemm_epilogue(
        "silu_native_residual", block_m=block, block_n=block, dm_schedule=schedule, core_m=1, core_n=1, blocks_m=2, blocks_n=3
    )
    mod = lower_tenstorrent_ir(tvm.IRModule({"main": program}), _TARGET)
    if order == "extra_wait":

        def double_wait(stmt):
            if isinstance(stmt.value, tirx.Call) and stmt.value.op.name == "tl.tt.dfb_copy_wait":
                return tirx.For(tirx.Var("repeat", "int32"), 0, 2, tirx.ForKind.SERIAL, stmt)

        _rewrite(mod, "main_ncrisc", "tirx.Evaluate", double_wait)
        with pytest.raises(ValueError, match="copy completion multiplicity"):
            transform._verify_streaming_gemm(mod)
        return

    func = mod["main_ncrisc"]
    (mi,) = _core_statements(func)
    ni = mi.body
    panels, *rest = ni.body.seq
    side, stores = rest[:3], rest[3:]
    assert [s.value.op.name for s in side] == ["tl.tt.dfb_reserve", "tl.tt.tensor_to_dfb_nd", "tl.tt.dfb_copy_wait"]

    def nest(body):
        return tirx.For(mi.loop_var, mi.min, mi.extent, mi.kind, tirx.For(ni.loop_var, ni.min, ni.extent, ni.kind, body))

    if order == "conditional":
        # Four publications for six consumers.
        partial = tirx.IfThenElse(ni.loop_var < 2, tirx.SeqStmt(side), None)
        work = [nest(tirx.SeqStmt([panels, partial, *stores]))]
    elif order == "all_ahead":
        # Counts match, but the producer can never reach the first panel
        # because TRISC needs it before releasing the first depth-one side CB.
        i, j = tirx.Var("i", "int32"), tirx.Var("j", "int32")
        load = side[1].value
        attrs = dict(load.annotations)
        attrs["tt.starts"] = [tirx.stmt_functor.substitute(v, {mi.loop_var: i, ni.loop_var: j}) for v in attrs["tt.starts"]]
        side[1] = tirx.Evaluate(tirx.Call(load.dtype, load.op, load.args, attrs, load.span))
        prefetch = tirx.For(i, 0, mi.extent, mi.kind, tirx.For(j, 0, ni.extent, ni.kind, tirx.SeqStmt(side)))
        work = [prefetch, nest(tirx.SeqStmt([panels, *stores]) if stores else panels)]
    else:
        work = [nest(tirx.SeqStmt([*side, panels, *stores]))]
    mod.update_func(mod.get_global_var("main_ncrisc"), _with_core_statements(func, work))
    if order == "one_ahead":
        transform._verify_streaming_gemm(mod)
    else:
        with pytest.raises(ValueError, match="predicate must resolve on each Core|separate transfer loops"):
            transform._verify_streaming_gemm(mod)
