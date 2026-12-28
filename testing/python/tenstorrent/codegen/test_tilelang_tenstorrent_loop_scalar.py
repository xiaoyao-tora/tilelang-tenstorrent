"""A bounded loop index can select a constant tile inside the compute loop."""

import importlib.util
from pathlib import Path

import pytest
from tilelang import tvm
from tilelang.tenstorrent import codegen, language as T, lower_tenstorrent_ir
from tilelang.tenstorrent.ttl_codegen.bindings import TTLANG_REVISION

from testing.python.tenstorrent.codegen.test_tilelang_tenstorrent_pipeline_wait import _index
from testing.python.tenstorrent.hardware.utils import compile_kernel
from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_phase5_pipeline import make_pipeline

pytestmark = pytest.mark.skipif(importlib.util.find_spec("ttl") is None, reason=f"requires pinned TT-Lang compiler {TTLANG_REVISION}")


def _build(program, arch):
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    return codegen.build_ttl_without_compile(device, target)


def _selected_fill(op, iv, iteration):
    """Follow the emitted branches, including any negative-start rebasing."""
    from ttl.dialects import arith

    if op.operation.name == "ttl.fill":
        return op.value.value
    compare = op.operands[0].owner
    assert compare.name == "arith.cmpi" and int(compare.attributes["predicate"]) == arith.CmpIPredicate.slt
    lhs, rhs = (_index(arg, iv, iteration) for arg in compare.operands)
    assert min(lhs, rhs) >= 0
    block = op.then_block if lhs < rhs else op.else_block
    (child,) = [child for child in block.operations if child.operation.name in ("scf.if", "ttl.fill")]
    return _selected_fill(child, iv, iteration)


def _check_values(program, arch, expected):
    artifact = _build(program, arch)
    with artifact.context:
        assert artifact.operation.verify()
        compute = next(f for f in artifact.body.operations if f.sym_name.value.endswith("_trisc"))
        (loop,) = [op for op in compute.body.blocks[0].operations if op.operation.name == "scf.for"]
        iterations = range(*map(_index, loop.operands))
        selections = [op for op in loop.body.operations if op.operation.name in ("scf.if", "ttl.fill")]
        assert [sum(_selected_fill(op, loop.induction_variable, i) for op in selections) for i in iterations] == list(expected)


def _compile(program, arch, monkeypatch):
    if importlib.util.find_spec("ttnn") is None:
        pytest.skip("public TTNN JIT requires the ttnn package")
    monkeypatch.setenv("TTLANG_COMPILE_ONLY", "1")
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    compiled = compile_kernel(program, arch).adapter.compiled_kernel
    path = next(path for path, kind in compiled.kernel_paths if kind == "compute")
    return Path(path).read_text()


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("start,policy", [(0, "delayed"), (4, "delayed"), (-2, "delayed"), (4, "conservative")])
def test_loop_scalar_in_tile_expression(arch, start, policy, monkeypatch):
    program = make_pipeline(stages=3, extent=5, start=start, wait_policy=policy)
    _check_values(program, arch, range(start, start + 5))
    source = _compile(program, arch, monkeypatch)
    # Only the fills are specialized. Both additions and the CB protocol
    # for the temporary remain outside the selection in the compiled kernel.
    assert source.count("for (") == 1
    assert source.count("fill_tile(") == 5
    # Wormhole SrcA/SrcB truncate FP32 inputs before the first add.
    fpu_adds = 0 if arch == "wormhole_b0" else 1
    assert source.count("add_tiles(") == fpu_adds
    assert source.count("add_binary_tile(") == 2 - fpu_adds
    assert source.count(".wait_front(") == source.count(".pop_front(") == 4


def test_single_iteration_fragment_reaches_outer_store():
    @T.prim_func
    def program(a: T.Tensor((32, 32), "bfloat16"), out: T.Tensor((32, 32), "bfloat16")):
        with T.Kernel(1, 1, threads=1):
            x = T.alloc_shared((32, 32), "bfloat16")
            y = T.alloc_fragment((32, 32), "bfloat16")
            T.copy(a, x)
            for k in T.serial(3, 4):
                for i, j in T.Tiles(y):
                    y[i, j] = x[i, j] + T.Cast("bfloat16", k)
            T.copy(y, out)

    artifact = _build(program, "wormhole_b0")
    with artifact.context:
        assert artifact.operation.verify()
        compute = next(f for f in artifact.body.operations if f.sym_name.value.endswith("_trisc"))
        (fill,) = [op for op in compute.body.blocks[0].operations if op.operation.name == "ttl.fill"]
        assert fill.value.value == 3


@pytest.mark.parametrize("extent", [1, 5, 513])
def test_repeated_bfloat16_loop_scalar(extent, monkeypatch):
    start = -256 if extent == 513 else -1

    @T.prim_func
    def program(a: T.Tensor((32, 32), "bfloat16"), out: T.Tensor((32, 32), "bfloat16")):
        with T.Kernel(1, 1, threads=1):
            x = T.alloc_shared((32, 32), "bfloat16")
            y = T.alloc_shared((32, 32), "bfloat16")
            for k in T.serial(start, start + extent):
                T.copy(a, x)
                for i, j in T.Tiles(y):
                    y[i, j] = x[i, j] * T.Cast("bfloat16", k) + T.Cast("bfloat16", k)
                T.copy(y, out)

    _check_values(program, "wormhole_b0", range(start, start + extent))
    source = _compile(program, "wormhole_b0", monkeypatch)
    assert source.count("fill_tile(") == (26 if extent == 513 else extent)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("start,extent,fills", [(0, 32, 32), (-17, 33, 13), (4, 64, 16), (2**24 - 64, 65, 18), (-512, 1024, 26)])
def test_long_loop_digits(arch, start, extent, fills, monkeypatch):
    program = make_pipeline(stages=3, extent=extent, start=start)
    _check_values(program, arch, range(start, start + extent))
    source = _compile(program, arch, monkeypatch)
    digits = 1 if extent <= 32 else ((extent - 1).bit_length() + 2) // 3
    assert source.count("for (") == 1
    assert source.count("fill_tile(") == fills
    # Two additions in the user expression plus one per extra digit.
    assert source.count("add_tiles(") + source.count("add_binary_tile(") == 2 + digits - 1
    assert source.count(".wait_front(") == source.count(".pop_front(") == 3 + digits


@pytest.mark.parametrize("start,extent,reason", [(2**24, 2, "exact integer range"), (-(2**24) - 1, 33, "exact integer range")])
def test_loop_scalar_bounds_report_source(start, extent, reason):
    program = make_pipeline(stages=3, extent=extent, start=start)
    with pytest.raises(NotImplementedError, match=f"loop variable 'k'.*{reason}") as exc:
        _build(program, "wormhole_b0")
    assert str(program.span.source_name.name) in str(exc.value)
    assert f":{program.span.line}:" in str(exc.value)
