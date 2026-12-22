"""Regression tests for Device TIR to initial TTL lowering."""

import importlib.util
import re

import pytest

from tilelang import tvm
from tilelang.tenstorrent import codegen, language as T, lower_tenstorrent_ir
from tilelang.tenstorrent.ttl_codegen.bindings import TTLANG_REVISION, load_bindings


TARGET = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})


def _bindings():
    if importlib.util.find_spec("ttl") is None:
        pytest.skip(f"requires pinned TT-Lang compiler {TTLANG_REVISION}")
    return load_bindings()


def _compile_to_cpp(monkeypatch, device, target):
    _bindings()
    from ttl import ttl_api

    from tilelang.tenstorrent.ttlang_adapter import compile_ttl_module

    artifact = codegen.build_ttl_without_compile(device, target)

    # Run the real compiler and C++ translator up to the TTNN packaging boundary.
    kernels = {}

    def sources(module, *args, **kwargs):
        for name, _ in ttl_api.get_ttkernel_names(module):
            kernels[name] = ttl_api.ttkernel_to_cpp_by_name(module, name)

    monkeypatch.setattr(ttl_api, "_compile_ttnn_kernel", sources)
    compile_ttl_module(artifact)
    assert set(kernels) == {"main_trisc", "main_ncrisc", "main_brisc"}
    assert all("kernel_main" in source for source in kernels.values())
    return kernels


@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize("grid", [(2, 2), (3, 2), (3, 1), (1, 3)])
def test_summa_pipe_schedule_compiles_to_cpp(monkeypatch, schedule, grid):
    from examples.tenstorrent.summa import make_summa

    width, height = grid
    program = make_summa(
        core_m=height, core_n=width, k_stages=2, block_m=32, block_n=32, block_k=32, accum_dtype="bfloat16", dm_schedule=schedule
    )
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), TARGET)
    kernels = _compile_to_cpp(monkeypatch, device, TARGET)
    if schedule == "row_col":
        for name, line_length in (("main_ncrisc", width), ("main_brisc", height)):
            if line_length == 1:
                continue
            dm = kernels[name]
            send = re.search(r"\.async_write(?:_multicast)?\(CoreLocalMem<uint32_t>\((\w+)\.get_write_ptr\(\)\)", dm)
            assert send is not None
            cb = send.group(1)
            reserve = dm.rindex(f"{cb}.reserve_back(", 0, send.start())
            publish = dm.index(f"{cb}.push_back(", reserve)
            assert ".async_read_barrier()" in dm[reserve : send.start()]
            assert ".async_write_barrier()" in dm[send.start() : publish]
            assert "MCAST_INCL_SRC" not in dm


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("accumulation", ["default", "dst"])
def test_row_col_shared_read_only_tensor(monkeypatch, arch, accumulation):
    @T.prim_func
    def square(A: T.Tensor((64, 64), "bfloat16"), C: T.Tensor((64, 64), "bfloat16")):
        T.func_attr({"tt.dm_schedule": "row_col", "tt.gemm_accumulation": accumulation})
        with T.Kernel(2, 2, threads=1) as (x, y):
            lhs = T.alloc_shared((32, 32), "bfloat16")
            rhs = T.alloc_shared((32, 32), "bfloat16")
            acc = T.alloc_fragment((32, 32), "bfloat16")
            T.clear(acc)
            for k in T.serial(2):
                if x == 0:
                    T.copy(A[y * 32 : y * 32 + 32, k * 32 : k * 32 + 32], lhs)
                T.comm.broadcast(src=lhs, dst=lhs, src_core=(0, y), dst_cores=T.comm.CoreRange((0, y), (2, y + 1)))
                if y == 0:
                    T.copy(A[k * 32 : k * 32 + 32, x * 32 : x * 32 + 32], rhs)
                T.comm.broadcast(src=rhs, dst=rhs, src_core=(x, 0), dst_cores=T.comm.CoreRange((x, 0), (x + 1, 2)))
                T.gemm(lhs, rhs, acc, clear_accum=False)
            T.copy(acc, C[y * 32 : y * 32 + 32, x * 32 : x * 32 + 32])

    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": square}), target)
    row, col = device["main_ncrisc"], device["main_brisc"]
    assert list(map(int, row.attrs["tt.tensor_arg_indices"])) == [0]
    assert list(map(int, col.attrs["tt.tensor_arg_indices"])) == [0, 1]
    assert not row.params[0].same_as(col.params[0])
    assert not row.buffer_map[row.params[0]].data.same_as(col.buffer_map[col.params[0]].data)
    _compile_to_cpp(monkeypatch, device, target)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize("iterations,postlude", [(2, False), (1, True), (2, True)])
def test_loopback_without_source_compute(monkeypatch, arch, depth, schedule, iterations, postlude):
    end = iterations * 32
    rows = end + 32 if postlude else end

    @T.prim_func
    def line(A: T.Tensor((rows, 32), "bfloat16"), C: T.Tensor((rows, 64), "bfloat16")):
        T.func_attr({"tt.dm_schedule": schedule})
        with T.Kernel(3, 1, threads=1) as (x, y):
            panel = T.alloc_shared((32, 32), "bfloat16", annotations={"tt.dfb_block_count": depth})
            for k in T.serial(iterations):
                if x == 1:
                    T.copy(A[k * 32 : k * 32 + 32, :], panel)
                T.comm.broadcast(src=panel, dst=panel, src_core=(1, y), dst_cores=T.comm.CoreRange((0, y), (3, y + 1)))
                if x == 0:
                    T.copy(panel, C[k * 32 : k * 32 + 32, 0:32])
                if x == 2:
                    T.copy(panel, C[k * 32 : k * 32 + 32, 32:64])
            # With a postlude the planner must drain each panel inside the
            # structured loop, even on the Core without a local computation.
            if postlude:
                extra = T.alloc_shared((32, 32), "bfloat16")
                if x == 1:
                    T.copy(A[end:rows, :], extra)
                    T.copy(extra, C[end:rows, 0:32])
                    T.copy(extra, C[end:rows, 32:64])

    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": line}), target)
    kernels = _compile_to_cpp(monkeypatch, device, target)
    sender = "main_ncrisc" if schedule == "row_col" else "main_brisc"
    assert "MCAST_INCL_SRC" in kernels[sender]
