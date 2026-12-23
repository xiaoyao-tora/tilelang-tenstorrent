"""Per-core streaming GEMM storage at the pinned offline TT-Lang L1 limit."""

import pytest

from examples.tenstorrent.summa import make_summa
from testing.python.tenstorrent._support.numeric import serial_gemm
from tilelang import tvm
from tilelang.tenstorrent import codegen, language as T, lower_tenstorrent_ir, ttlang_adapter
from tilelang.tenstorrent.ttl_codegen.artifact import build_module_metadata


def _pipeline(m, n, panel, depth):
    annotations = {"tt.dfb_block_count": depth, "tt.tile_shape": (32, 32)}

    @T.prim_func
    def main(
        a: T.Tensor((2 * m, panel * 5), "bfloat16"), b: T.Tensor((panel * 5, 2 * n), "bfloat16"), c: T.Tensor((2 * m, 2 * n), "bfloat16")
    ):
        with T.Kernel(2, 2, threads=1) as (x, y):
            lhs = T.alloc_shared((m, panel), "bfloat16", annotations=annotations)
            rhs = T.alloc_shared((panel, n), "bfloat16", annotations=annotations)
            acc = T.alloc_fragment((m, n), "float32")
            T.clear(acc)
            for k in T.Pipelined(5, num_stages=depth):
                T.copy(a[y * m : y * m + m, k * panel : k * panel + panel], lhs)
                T.copy(b[k * panel : k * panel + panel, x * n : x * n + n], rhs)
                T.gemm(lhs, rhs, acc, clear_accum=False)
            T.copy(acc, c[y * m : y * m + m, x * n : x * n + n])

    return main


def _case(schedule, m, n, k, depth, storage, accum, output):
    # The endpoint schedule has both send and receive buffers on source cores.
    # row_col forwards a locally loaded panel from its own buffer.
    copies = 2 if schedule == "endpoint" else 1
    if schedule == "pipeline":
        program = _pipeline(32 * m, 32 * n, 32 * k, depth)
    elif schedule == "serial":
        program = serial_gemm(output, m=32 * m, n=32 * n, panel=32 * k, storage=storage, accum=accum)
    else:
        program = make_summa(core_m=2, core_n=2, block_m=32 * m, block_n=32 * n, block_k=32 * k, k_stages=4, dm_schedule=schedule)
    buffers = [(storage, m * k, depth), (storage, k * n, depth)] * copies
    buffers.append((output, m * n, 1))
    if output != accum:
        buffers.append((accum, m * n, 1))
    return program, sorted(buffers)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize(
    "schedule,m,n,k,depth,storage,accum,output,kib",
    [
        ("serial", 12, 16, 5, 1, "bfloat16", "float32", "bfloat16", 1432),
        ("serial", 13, 18, 8, 1, "bfloat16", "float32", "float32", 1432),
        ("serial", 13, 18, 4, 1, "float32", "float32", "float32", 1432),
        ("serial", 18, 22, 8, 1, "bfloat16", "bfloat16", "bfloat16", 1432),
        ("endpoint", 13, 13, 2, 2, "bfloat16", "float32", "bfloat16", 1430),
        ("row_col", 13, 13, 4, 2, "bfloat16", "float32", "bfloat16", 1430),
        ("pipeline", 10, 16, 3, 3, "bfloat16", "float32", "bfloat16", 1428),
    ],
)
def test_streaming_budget(arch, schedule, m, n, k, depth, storage, accum, output, kib):
    pytest.importorskip("ttl")
    pytest.importorskip("ttnn")
    from ttl import ir
    from ttl.compiler_options import CompilerOptions
    from ttl.constants import DEFAULT_L1_CB_BUDGET_BYTES

    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})

    def lower(width, count):
        program, buffers = _case(schedule, m, n, width, count, storage, accum, output)
        device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
        return device, buffers

    def size(buffers):
        return sum(tiles * blocks * (4096 if dtype == "float32" else 2048) for dtype, tiles, blocks in buffers)

    device, buffers = lower(k, depth)
    budget = size(buffers)
    assert budget == kib * 1024 <= DEFAULT_L1_CB_BUDGET_BYTES
    # Lower's logical per-core budget must include private partials. It is
    # independent of TT-Lang's physical allocation and explicit override.
    with pytest.raises(ValueError, match=rf"L1 logical payload lower bound {budget} bytes exceeds"):
        build_module_metadata(device.with_attr("tt.l1_capacity_bytes", budget - 1))
    exact = device.with_attr("tt.l1_capacity_bytes", budget)
    artifact = codegen.build_ttl_without_compile(exact, target)
    assert artifact.metadata.dst_gemm.use_l1
    assert artifact.metadata.launch_grid == ((1, 1) if schedule == "serial" else (2, 2))
    # At the fallback limit exercise TT-Lang's own default. Below the limit
    # set the override to the exact physical footprint.
    override = 0 if budget == DEFAULT_L1_CB_BUDGET_BYTES else budget
    package = ttlang_adapter.compile_ttl_module(artifact, compiler_options=CompilerOptions(l1_budget=override))
    cbs = package.cb_configs
    assert len({cb.dfb_index for cb in cbs}) == len(cbs)
    assert sorted((cb.data_format, cb.num_tiles, cb.block_count) for cb in cbs) == buffers
    assert sum(cb.page_size * cb.num_tiles * cb.block_count for cb in cbs) == budget
    assert package.num_dfb_resets == package.pipe_sram_scratch_bytes == 0

    def reject(mod, required, limit=0):
        error = rf"requires {required} L1 bytes but the budget is {limit or DEFAULT_L1_CB_BUDGET_BYTES}"
        with pytest.raises(ir.MLIRError, match=error):
            ttlang_adapter.compile_ttl_module(
                codegen.build_ttl_without_compile(mod, target), compiler_options=CompilerOptions(l1_budget=limit)
            )

    reject(exact, budget, budget - 1)
    # Increase just one physical dimension past the default budget.
    larger, expanded = lower(k, depth + 1) if schedule == "pipeline" else lower(k + 1, depth)
    assert size(expanded) > DEFAULT_L1_CB_BUDGET_BYTES
    reject(larger, size(expanded))
