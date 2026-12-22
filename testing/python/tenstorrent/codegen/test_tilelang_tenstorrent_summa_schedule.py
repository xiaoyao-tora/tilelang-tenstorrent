"""Regression tests for Device TIR to initial TTL lowering."""

import importlib.util
import re

import pytest

from tilelang import tvm
from tilelang.tenstorrent import codegen, lower_tenstorrent_ir
from tilelang.tenstorrent.ttl_codegen.bindings import TTLANG_REVISION, load_bindings


TARGET = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})


def _bindings():
    if importlib.util.find_spec("ttl") is None:
        pytest.skip(f"requires pinned TT-Lang compiler {TTLANG_REVISION}")
    return load_bindings()


@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize("grid", [(2, 2), (3, 2), (3, 1), (1, 3)])
def test_summa_pipe_schedule_compiles_to_cpp(monkeypatch, schedule, grid):
    _bindings()
    from ttl import ttl_api

    from examples.tenstorrent.summa import make_summa
    from tilelang.tenstorrent.ttlang_adapter import compile_ttl_module

    width, height = grid
    program = make_summa(
        core_m=height, core_n=width, k_stages=2, block_m=32, block_n=32, block_k=32, accum_dtype="bfloat16", dm_schedule=schedule
    )
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)

    # Run the real compiler and C++ translator up to the TTNN packaging boundary.
    kernels = {}

    def sources(module, *args, **kwargs):
        for name, _ in ttl_api.get_ttkernel_names(module):
            kernels[name] = ttl_api.ttkernel_to_cpp_by_name(module, name)

    monkeypatch.setattr(ttl_api, "_compile_ttnn_kernel", sources)
    compile_ttl_module(artifact)
    assert set(kernels) == {"main_trisc", "main_ncrisc", "main_brisc"}
    assert all("kernel_main" in source for source in kernels.values())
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
