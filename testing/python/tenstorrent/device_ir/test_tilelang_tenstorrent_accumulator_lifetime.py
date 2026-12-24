"""Check K coverage within each initialization of a nested GEMM accumulator."""

import pytest

from testing.python.tenstorrent._support.reference import _core_statements, _with_core_statements
from tilelang import tvm
from tilelang.tenstorrent import language as T, lower_tenstorrent_ir, transform
from tvm import tirx


def _lower(program, arch="wormhole_b0"):
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    return lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)


def _nested_gemm(rows, cols, stages, panel=64):
    m, n, k = 32 * rows, 32 * cols, panel * stages

    @T.prim_func
    def program(a: T.Tensor((m, k), "bfloat16"), b: T.Tensor((k, n), "bfloat16"), out: T.Tensor((m, n), "bfloat16")):
        with T.Kernel(1, 1, threads=1):
            lhs = T.alloc_shared((32, panel), "bfloat16")
            rhs = T.alloc_shared((panel, 32), "bfloat16")
            acc = T.alloc_fragment((32, 32), "bfloat16")
            for i in T.serial(rows):
                for j in T.serial(cols):
                    T.clear(acc)
                    for stage in T.serial(stages):
                        T.copy(a[i * 32 : i * 32 + 32, stage * panel : stage * panel + panel], lhs)
                        T.copy(b[stage * panel : stage * panel + panel, j * 32 : j * 32 + 32], rhs)
                        T.gemm(lhs, rhs, acc, clear_accum=False)
                    T.copy(acc, out[i * 32 : i * 32 + 32, j * 32 : j * 32 + 32])

    return program


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("rows,cols,stages", [(1, 1, 4), (2, 3, 1), (2, 3, 4), (5, 13, 32)])
def test_k_tiles_per_output_block(arch, rows, cols, stages):
    program = _nested_gemm(rows, cols, stages, panel=256)
    mod = _lower(program, arch)
    (family,) = mod.attrs["tt.accumulator_families"]
    assert family.prototype.full_k_tiles == 8 * stages
    assert transform.VerifyTenstorrentDeviceIR()(mod).same_as(mod)


def test_nested_k_loops_and_multiple_update_sites():
    @T.prim_func
    def split_reduction(a: T.Tensor((64, 256), "bfloat16"), b: T.Tensor((256, 32), "bfloat16"), c: T.Tensor((64, 32), "bfloat16")):
        with T.Kernel(1, 1, threads=1):
            lhs = T.alloc_shared((32, 32), "bfloat16")
            rhs = T.alloc_shared((32, 32), "bfloat16")
            acc = T.alloc_fragment((32, 32), "bfloat16")
            for i in T.serial(2):
                T.clear(acc)
                for outer in T.serial(2):
                    for inner in T.serial(3):
                        start = (outer * 3 + inner) * 32
                        T.copy(a[i * 32 : i * 32 + 32, start : start + 32], lhs)
                        T.copy(b[start : start + 32, :], rhs)
                        T.gemm(lhs, rhs, acc, clear_accum=False)
                for tail in T.serial(2):
                    start = (6 + tail) * 32
                    T.copy(a[i * 32 : i * 32 + 32, start : start + 32], lhs)
                    T.copy(b[start : start + 32, :], rhs)
                    T.gemm(lhs, rhs, acc, clear_accum=False)
                T.copy(acc, c[i * 32 : i * 32 + 32, :])

    mod = _lower(split_reduction)
    assert mod.attrs["tt.accumulator_families"][0].prototype.full_k_tiles == 2 * 3 + 2


def _with_epilogue():
    @T.prim_func
    def gemm_epilogue(a: T.Tensor((64, 256), "bfloat16"), b: T.Tensor((256, 32), "bfloat16"), c: T.Tensor((64, 32), "bfloat16")):
        with T.Kernel(1, 1, threads=1):
            lhs = T.alloc_shared((32, 64), "bfloat16")
            rhs = T.alloc_shared((64, 32), "bfloat16")
            acc = T.alloc_fragment((32, 32), "bfloat16")
            out = T.alloc_shared((32, 32), "bfloat16")
            for i in T.serial(2):
                T.clear(acc)
                for k in T.serial(4):
                    T.copy(a[i * 32 : i * 32 + 32, k * 64 : k * 64 + 64], lhs)
                    T.copy(b[k * 64 : k * 64 + 64, :], rhs)
                    T.gemm(lhs, rhs, acc, clear_accum=False)
                for row, col in T.Tiles(out):
                    out[row, col] = acc[row, col] + acc[row, col]
                T.copy(out, c[i * 32 : i * 32 + 32, :])

    return _lower(gemm_epilogue)


def test_compute_value_gemm_counts_updates_per_block():
    mod = _with_epilogue()
    assert "compute_value_gemm" in mod["main_trisc"].script()
    assert mod.attrs["tt.accumulator_families"][0].prototype.full_k_tiles == 8


def _loop(var, extent, *body):
    stmt = body[0] if len(body) == 1 else tirx.SeqStmt(list(body))
    return tirx.For(var, 0, extent, tirx.ForKind.SERIAL, stmt)


def test_compute_value_cannot_materialize_in_sibling_loop():
    mod = _with_epilogue()
    gv = mod.get_global_var("main_trisc")
    func = mod[gv]
    (blocks,) = _core_statements(func)
    init, state_init, k, result, *writeback = blocks.body.seq
    first = _loop(blocks.loop_var, blocks.extent, init, state_init, k, result)
    other = _loop(tirx.Var("other", "int32"), blocks.extent, *writeback)
    mod.update_func(gv, _with_core_statements(func, [first, other]))
    with pytest.raises(ValueError, match="GEMM materialization must share"):
        transform.VerifyTenstorrentDeviceIR()(mod)


@pytest.mark.parametrize(
    "fault,message",
    [
        ("short_k", "materialization must follow all full-K updates"),
        ("long_k", "GEMM updates exceed accumulator full-K updates"),
        ("conditional_update", "predicate must resolve on each Core"),
        ("sibling_init", "GEMM update must execute unconditionally"),
        ("sibling_store", "GEMM materialization must share"),
    ],
)
def test_nested_accumulator_rejects_invalid_lifetime(fault, message):
    mod = _lower(_nested_gemm(2, 3, 4))
    gv = mod.get_global_var("main_trisc")
    func = mod[gv]
    (mi,) = _core_statements(func)
    ni = mi.body
    init, k, reserve, store = ni.body.seq

    if fault in ("sibling_init", "sibling_store"):
        # Equal trip counts in two separate loops cannot prove that each
        # initialization dominates the corresponding update and output.
        other = tirx.Var("other", "int32")
        if fault == "sibling_init":
            first = _loop(other, ni.extent, init)
            second = _loop(ni.loop_var, ni.extent, k, reserve, store)
        else:
            first = _loop(ni.loop_var, ni.extent, init, k)
            second = _loop(other, ni.extent, reserve, store)
        replacement = _loop(mi.loop_var, mi.extent, first, second)
    else:
        stage = list(k.body.seq)
        if fault == "conditional_update":
            stage[2] = tirx.IfThenElse(k.loop_var < 2, stage[2], None)
        extent = {"short_k": 3, "long_k": 5, "conditional_update": 4}[fault]
        inner = _loop(ni.loop_var, ni.extent, init, _loop(k.loop_var, extent, *stage), reserve, store)
        replacement = _loop(mi.loop_var, mi.extent, inner)

    mod.update_func(gv, _with_core_statements(func, [replacement]))
    with pytest.raises(ValueError, match=message):
        transform.VerifyTenstorrentDeviceIR()(mod)
