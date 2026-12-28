"""Check Wormhole precision and full-K GEMM allocation without opening a device."""

import pytest

from testing.python.tenstorrent._support import wormhole_programs as wh
from testing.python.tenstorrent._support.numeric import compile_numeric
from tilelang.tenstorrent import ttlang_adapter


@pytest.fixture(autouse=True)
def _compile_only(monkeypatch):
    monkeypatch.setenv("TTLANG_COMPILE_ONLY", "1")
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")


def _compile(program):
    _, adapter = compile_numeric(program, "wormhole_b0")
    return adapter.compiled_kernel


def _fp32_dst_enabled(compiled):
    (compute,) = [config for (_, thread), config in zip(compiled.kernel_paths, compiled.kernel_configs, strict=True) if thread == "compute"]
    return compute.fp32_dest_acc_en


@pytest.mark.parametrize("rows, cols", wh.TRANSPOSE_SIZES)
def test_fp32_strips(rows, cols):
    _compile(wh.transpose_fp32(rows, cols))
    _compile(wh.copy_fp32(rows, cols))


def test_fp32_whole_block():
    _compile(wh.transpose_fp32(64, 96, block_cols=96))


@pytest.mark.parametrize("m, n, k", wh.GEMM_SIZES)
@pytest.mark.parametrize("fp32", [False, True], ids=["bf16", "fp32"])
def test_gemm_auto_dst(m, n, k, fp32):
    program = wh.gemm_fp32_kernel(m, n, k) if fp32 else wh.gemm_kernel(m, n, k, accum_dtype="bfloat16")
    assert _fp32_dst_enabled(_compile(program)) == fp32


@pytest.mark.parametrize("m, n, k", wh.GEMM_SIZES)
def test_bf16_storage_rounds_after_full_k(m, n, k):
    artifact, adapter = compile_numeric(wh.gemm_kernel(m, n, k), "wormhole_b0")
    (block,) = artifact.metadata.dst_gemm.blocks
    assert block.k == k // wh.TILE and block.storage == "bfloat16"
    assert _fp32_dst_enabled(adapter.compiled_kernel)
    source = artifact.inspect_source()
    assert source.rindex("ttl.tile_store") < source.index("ttl.typecast")


@pytest.mark.parametrize("cores, m, n, k", wh.FRAGMENT_CASES)
def test_gemm_fp32_fragment(monkeypatch, cores, m, n, k):
    # Inspect TT-Lang's physical bindings before conversion erases ttl.bind_cb.
    # The epilogue consumes a private FP32 result. Unrelated CBs can be reused.
    bind = ttlang_adapter.bind_dst_gemm
    blocks = []

    def capture(module, plan):
        bound = bind(module, plan)
        blocks.extend(bound.blocks)
        return bound

    monkeypatch.setattr(ttlang_adapter, "bind_dst_gemm", capture)
    compiled = _compile(wh.gemm_fp32_kernel(m, n, k, fragment=True, cores=cores))
    assert _fp32_dst_enabled(compiled)
    (block,) = blocks
    assert (block.m, block.n, block.k) == (m // wh.TILE, n // wh.TILE, k // wh.TILE)
    lhs, rhs, result = block.physical_cbs
    assert result not in (lhs, rhs)
    buffers = {cb.dfb_index: cb for cb in compiled.cb_configs}
    assert buffers[result].data_format == "float32"
    assert buffers[result].num_tiles >= block.m * block.n


@pytest.mark.parametrize("m, n, k", wh.GEMM_SIZES)
@pytest.mark.parametrize("column_bias", [False, True], ids=["matrix-bias", "column-bias"])
def test_gemm_epilogue(m, n, k, column_bias):
    _compile(wh.fused_kernel(m, n, k, column_bias))
    _compile(wh.scale_bias_kernel(m, n, column_bias))
