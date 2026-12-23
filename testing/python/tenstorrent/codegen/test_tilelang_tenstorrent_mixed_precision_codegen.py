"""Mixed-precision requests must have a verifiable full-K schedule."""

from pathlib import Path
import re

import pytest

from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_gemm_accumulators import program as repeated_update
from tilelang import tvm
from tilelang.tenstorrent import codegen, lower_tenstorrent_ir, ttlang_adapter
from tilelang.tenstorrent import language as T

TARGET = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})
METADATA = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}


def mixed_gemm_program(size=64, output_dtype="bfloat16", transpose=False):
    @T.prim_func
    def main(A: T.Tensor((size, size), "bfloat16"), B: T.Tensor((size, size), "bfloat16"), C: T.Tensor((size, size), output_dtype)):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((size, size), "bfloat16", annotations=METADATA)
            b = T.alloc_shared((size, size), "bfloat16", annotations=METADATA)
            accumulator = T.alloc_fragment((size, size), "float32")
            output = T.alloc_shared((size, size), output_dtype, annotations=METADATA)
            T.copy(A, a)
            T.copy(B, b)
            T.clear(accumulator)
            T.gemm(a, b, accumulator, transpose_B=transpose)
            T.copy(accumulator, output)
            T.copy(output, C)

    return main


def test_required_full_fp32_is_rejected_before_optional_bindings(monkeypatch):
    from tilelang.tenstorrent import ttlang_adapter
    from tilelang.tenstorrent.ttl_codegen import module
    from tilelang.tenstorrent.ttl_codegen.artifact import TenstorrentTTLModuleNode, build_module_metadata

    device = lower_tenstorrent_ir(tvm.IRModule({"main": repeated_update()}), TARGET)

    def unexpected_load():
        pytest.fail("unsupported precision must be rejected before loading TT-Lang")

    monkeypatch.setattr(module, "load_bindings", unexpected_load)
    monkeypatch.setattr(ttlang_adapter, "load_bindings", unexpected_load)
    with pytest.raises(NotImplementedError, match="hard-require API") as emitted:
        codegen.build_ttl_without_compile(device, TARGET)
    artifact = TenstorrentTTLModuleNode(None, None, build_module_metadata(device), None)
    with pytest.raises(NotImplementedError, match="hard-require API") as compiled:
        ttlang_adapter.compile_ttl_module(artifact)
    assert str(compiled.value) == str(emitted.value)
    assert "main_trisc" in str(emitted.value)


def test_mixed_gemm_rejects_unprovable_full_fp32():
    device = lower_tenstorrent_ir(tvm.IRModule({"main": repeated_update()}), TARGET)
    with pytest.raises(NotImplementedError, match="hard-require API"):
        codegen.build_ttl_without_compile(device, TARGET)


def test_multicore_mixed_gemm_checks_full_k_before_epilogue():
    from testing.python.tenstorrent._support.numeric import compile_numeric
    from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_lower_composition import multicore_gemm_epilogue

    artifact, _ = compile_numeric(multicore_gemm_epilogue(), "wormhole_b0")
    (block,) = artifact.metadata.dst_gemm.blocks
    assert block.k == 1 and block.slots == 1 and artifact.metadata.dst_gemm.fp32
    assert artifact.metadata.precision_policy[0].matmul_full_fp32 == "required"
    source = artifact.inspect_source()
    assert source.index("ttl.tile_matmul_block") < source.index("ttl.tile_store") < source.index("ttl.add")


def test_all_fp32_fragment_rejects_split_k_updates():
    pytest.importorskip("ttl")
    from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_gemm_accumulators import program

    frontend = program(input_dtype="float32", accum_dtype="float32", output_dtype="float32")
    device = lower_tenstorrent_ir(tvm.IRModule({"main": frontend}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    assert artifact.metadata.full_fp32_k_tiles == 2
    with pytest.raises(NotImplementedError, match="all 2 K tiles in one FP32 DST matmul"):
        ttlang_adapter.compile_ttl_module(artifact)


def test_mixed_attention_unit_trip_loops():
    pytest.importorskip("ttl")
    from examples.tenstorrent.flash_attn import make_flash_attention

    program = make_flash_attention(batch=1, heads=1, seq_q=64, seq_kv=32, head_dim=32, core_q=2, core_bh=1)
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    qk, pv = artifact.metadata.dst_gemm.blocks
    assert qk.loops == pv.loops == ()
    assert artifact.inspect_source().count("ttl.tile_matmul_block") == 2


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("size", [32, 64, 96, 160])
@pytest.mark.parametrize("output_dtype, transpose", [("bfloat16", False), ("float32", False), ("bfloat16", True)])
def test_full_k_before_export(arch, size, output_dtype, transpose):
    from testing.python.tenstorrent._support.numeric import compile_numeric

    artifact, adapter = compile_numeric(mixed_gemm_program(size, output_dtype, transpose), arch)
    assert artifact.metadata.dst_gemm.fp32
    (block,) = artifact.metadata.dst_gemm.blocks
    assert block.slots == (size // 32) ** 2
    assert block.k == size // 32
    covered = []
    for row, col, height, width in block.subblocks():
        assert 1 <= height * width <= 4
        covered.extend((row + i) * block.n + col + j for i in range(height) for j in range(width))
    assert covered == list(range(block.slots))
    source = str(artifact)
    assert block.transpose_rhs == transpose
    assert source.index("ttl.tile_matmul_block") < source.index("ttl.tile_store")
    if output_dtype == "bfloat16":
        assert source.rindex("ttl.tile_store") < source.index("ttl.typecast")
    else:
        assert "ttl.typecast" not in source
    package = adapter.compiled_kernel
    (compute,) = (cfg for (_, kind), cfg in zip(package.kernel_paths, package.kernel_configs, strict=True) if kind == "compute")
    assert compute.fp32_dest_acc_en
    if arch == "wormhole_b0" and output_dtype == "bfloat16":
        (cpp,) = (Path(path).read_text() for path, kind in package.kernel_paths if kind == "compute")
        # The packer must finish the FP32 result before switching to the
        # physical BF16 output CB chosen by the allocator.
        init = re.search(r"init_sfpu\(get_compile_time_arg_val\(\d+\), (get_compile_time_arg_val\(\d+\))\);", cpp)
        assert init and init.start() < cpp.index("typecast_tile_init")
        assert cpp[: init.start()].rstrip().endswith(f"pack_reconfig_data_format({init[1]});")


@pytest.mark.parametrize("size", [32, 64])
def test_full_k_wormhole_fp32_transpose_unpack(size):
    from testing.python.tenstorrent._support.numeric import compile_numeric

    @T.prim_func
    def main(A: T.Tensor((size, size), "float32"), B: T.Tensor((size, size), "float32"), C: T.Tensor((size, size), "float32")):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((size, size), "float32")
            b = T.alloc_shared((size, size), "float32")
            acc = T.alloc_fragment((size, size), "float32")
            c = T.alloc_shared((size, size), "float32")
            d = T.alloc_shared((size, size), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.clear(acc)
            T.gemm(a, b, acc)
            T.copy(acc, c)
            T.transpose(c, d)
            T.copy(d, C)

    artifact, adapter = compile_numeric(main, "wormhole_b0")
    import ttnn

    assert artifact.metadata.dst_gemm.blocks
    package = adapter.compiled_kernel
    ((cpp, config),) = (
        (Path(path).read_text(), cfg)
        for (path, kind), cfg in zip(package.kernel_paths, package.kernel_configs, strict=True)
        if kind == "compute"
    )
    inputs = re.findall(r"transpose_wh_tile\(get_compile_time_arg_val\((\d+)\)", cpp)
    assert inputs and config.fp32_dest_acc_en
    assert all(config.unpack_to_dest_mode[int(cb)] == ttnn.UnpackToDestMode.UnpackToDestFp32 for cb in inputs)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("output_dtype", ["bfloat16", "float32"])
def test_serial_full_k(arch, output_dtype):
    from testing.python.tenstorrent._support.numeric import compile_numeric, serial_gemm

    artifact, adapter = compile_numeric(serial_gemm(output_dtype), arch)
    plan = artifact.metadata.dst_gemm
    assert plan.fp32 and plan.stages == 3 and plan.slots == 2
    assert plan.storage == "bfloat16" and plan.output_storage == output_dtype
    assert adapter.tensor_abi[-1].dtype == output_dtype


@pytest.mark.parametrize("output_dtype", ["bfloat16", "float32"])
def test_serial_gemm_retains_unit_contribution(output_dtype):
    import numpy as np

    from testing.python.tenstorrent._support.numeric import cancellation_inputs, serial_gemm
    from testing.python.tenstorrent._support.reference import interpret

    device = lower_tenstorrent_ir(tvm.IRModule({"main": serial_gemm(output_dtype)}), TARGET)
    lhs, rhs = cancellation_inputs()
    inputs = [lhs.float().numpy(), rhs.float().numpy(), np.full((32, 64), np.nan, "float32")]
    assert (lhs[:, :64].float() @ rhs[:64].float()).bfloat16().eq(256).all()
    for seed in range(3):
        actual, _ = interpret(device, inputs, seed=seed)
        np.testing.assert_array_equal(actual[-1], np.ones((32, 64), "float32"))


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
def test_explicit_grid_keeps_full_k_for_large_output(arch):
    """One full-K transaction per core avoids a nine-slot accumulator."""
    import numpy as np

    from testing.python.tenstorrent._support.numeric import compile_numeric
    from testing.python.tenstorrent._support.reference import interpret

    @T.prim_func
    def main(A: T.Tensor((96, 96), "bfloat16"), B: T.Tensor((96, 96), "bfloat16"), C: T.Tensor((96, 96), "bfloat16")):
        with T.Kernel(3, 3, threads=1) as (x, y):
            a = T.alloc_shared((32, 96), "bfloat16")
            b = T.alloc_shared((96, 32), "bfloat16")
            acc = T.alloc_fragment((32, 32), "float32")
            out = T.alloc_shared((32, 32), "bfloat16")
            T.copy(A[x * 32 : x * 32 + 32, :], a)
            T.copy(B[:, y * 32 : y * 32 + 32], b)
            T.clear(acc)
            T.gemm(a, b, acc)
            T.copy(acc, out)
            T.copy(out, C[x * 32 : x * 32 + 32, y * 32 : y * 32 + 32])

    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": main}), target)
    # The middle product varies by row and column. Rounding 4096 + [1,9]
    # to BF16 would lose the entire contribution before cancellation.
    lhs = np.zeros((96, 96), dtype="float32")
    rhs = np.ones_like(lhs)
    lhs[:, 0], lhs[:, 32], lhs[:, 64] = 4096, 1 + np.arange(96) % 3, -4096
    rhs[32, :] = 1 + np.arange(96) % 3
    actual, _ = interpret(device, [lhs, rhs, np.full_like(lhs, np.nan)])
    np.testing.assert_array_equal(actual[-1], lhs @ rhs)

    artifact, _ = compile_numeric(main, arch)
    (block,) = artifact.metadata.dst_gemm.blocks
    assert artifact.metadata.dst_gemm.fp32 and block.slots == 1 and block.k == 3
    source = str(artifact)
    assert "ttl.launch_grid = [3, 3]" in source
    assert source.index("ttl.tile_matmul_block") < source.index("ttl.tile_store") < source.index("ttl.typecast")
