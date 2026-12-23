"""Physical subtile layouts through Device IR, TTL and TTKernel."""

from pathlib import Path

import numpy as np
import pytest

from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
from testing.python.tenstorrent._support.numeric import compile_numeric
from testing.python.tenstorrent._support.reference import interpret
from testing.python.tenstorrent._support.subtile import shared_gemm, shared_reduce
from tilelang.tenstorrent.capabilities import lower_capability

pytestmark = pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])


def _compute(adapter):
    return next(Path(path).read_text() for path, kind in adapter.compiled_kernel.kernel_paths if kind == "compute")


@pytest.mark.parametrize(
    "lhs,rhs,out,transpose",
    [((height, 32), (32, 32), (height, 32), trans) for height in (1, 2, 4, 8, 16) for trans in (False, True)]
    + [
        ((16, 32), (32, 16), (16, 16), False),
        ((32, 32), (32, 16), (32, 16), False),
        ((32, 16), (16, 32), (32, 32), False),
        ((16, 32), (16, 32), (16, 16), True),
    ],
)
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_subtile_matmul(arch, lhs, rhs, out, transpose, dtype):
    assert lower_capability(
        "gemm", arch=arch, input_dtype=dtype, tile_shape=lhs, rhs_tile_shape=rhs, output_tile_shape=out, transpose_b=transpose
    ).device_lower
    program = shared_gemm(lhs, rhs, out, transpose=transpose, dtype=dtype)
    artifact, adapter = compile_numeric(program, arch)
    assert [arg.tile_shape for arg in adapter.tensor_abi] == [lhs, rhs, out]
    assert "ttl.matmul" in str(artifact)
    assert "matmul_block(" in _compute(adapter)
    device = lower_and_roundtrip(program, arch=arch, symbol="main").restored_tirx
    m, k = adapter.tensor_abi[0].shape
    n = adapter.tensor_abi[-1].shape[1]
    x = np.arange(m * k, dtype="float32").reshape(m, k) % 3 - 1
    y = np.arange(k * n, dtype="float32").reshape(k, n) % 5 - 2
    actual, _ = interpret(device, [x, y.T if transpose else y, np.full((m, n), np.nan, "float32")])
    np.testing.assert_array_equal(actual[-1], x @ y)


def test_subtile_mixed_gemm(arch):
    artifact, _ = compile_numeric(shared_gemm((16, 32), (32, 16), (16, 16), output_dtype="float32"), arch)
    source = str(artifact)
    assert source.count("ttl.typecast") == 2
    assert source.rindex("ttl.typecast") < source.index("ttl.matmul")


@pytest.mark.parametrize("tile,axis", [((8, 32), 1)] + [(t, axis) for t in [(16, 16), (16, 32), (32, 16), (32, 32)] for axis in (0, 1)])
@pytest.mark.parametrize("kind,dtype", [("sum", "float32"), ("max", "bfloat16")])
def test_subtile_reduction(arch, tile, axis, kind, dtype):
    assert lower_capability("reduce", arch=arch, tile_shape=tile, keepdims=True, reduction_kind=kind, reduction_axis=axis).device_lower
    artifact, adapter = compile_numeric(shared_reduce(tile, axis, dtype=dtype, kind=kind), arch)
    assert adapter.tensor_abi[-1].shape == ((tile[0] * 2, 1) if axis else (1, tile[1] * 3))
    assert "ttl.reduce" in str(artifact)
    assert "ReduceDim::REDUCE_" + ("ROW" if axis else "COL") in _compute(adapter)


def test_reject_subtile_geometry(arch):
    for tiles in [((16, 16), (16, 32), (16, 32)), ((16, 32), (16, 32), (16, 32)), ((16, 32), (32, 16), (32, 32))]:
        with pytest.raises(NotImplementedError, match="unsupported GEMM physical"):
            lower_and_roundtrip(shared_gemm(*tiles), arch=arch, symbol="main")
    with pytest.raises(NotImplementedError, match="subtile reduction"):
        lower_and_roundtrip(shared_reduce((8, 32), 0), arch=arch, symbol="main")


@pytest.mark.parametrize("tile,axis", [((32, 32), 0), ((32, 32), 1), ((16, 16), 0), ((16, 16), 1), ((16, 32), 0), ((32, 16), 0)])
@pytest.mark.parametrize("kind,dtype", [("sum", "float32"), ("max", "bfloat16")])
def test_reduce_to_vector(arch, tile, axis, kind, dtype):
    assert lower_capability("reduce", arch=arch, tile_shape=tile, reduction_kind=kind, reduction_axis=axis).device_lower
    program = shared_reduce(tile, axis, kind=kind, dtype=dtype, keepdims=False)
    artifact, adapter = compile_numeric(program, arch)
    source = str(artifact)
    width = 2 if axis else 3
    length = width * tile[1]
    assert adapter.tensor_abi[-1].shape == (length,)
    assert f"shape = [1, {length}]" in source
    assert ("ttl.transpose" in source) == bool(axis)
    cpp = _compute(adapter)
    assert ("transpose_wh_tile(" in cpp) == bool(axis)
    if axis:
        assert cpp.index("reduce_tile<") < cpp.index("transpose_wh_tile(")
    x = np.arange(6 * tile[0] * tile[1], dtype=np.float32).reshape(2 * tile[0], 3 * tile[1]) % 19 - 9
    device = lower_and_roundtrip(program, arch=arch, symbol="main").restored_tirx
    actual, _ = interpret(device, [x, np.full((length,), np.nan, "float32")])
    expected = (np.sum if kind == "sum" else np.max)(x, axis=axis)
    np.testing.assert_array_equal(actual[-1], expected)


@pytest.mark.parametrize("tile", [(8, 32), (16, 32), (32, 16)])
@pytest.mark.parametrize("kind,dtype", [("sum", "float32"), ("max", "bfloat16")])
def test_rectangular_row_vector(arch, tile, kind, dtype, tmp_path):
    from testing.python.tenstorrent._support.repack import pages, replay_repack

    assert lower_capability("reduce", arch=arch, tile_shape=tile, reduction_kind=kind, reduction_axis=1).device_lower
    # Cross two face columns and a page boundary, with a partial final page.
    tile_rows = 5 if tile == (8, 32) else 3
    program = shared_reduce(tile, 1, keepdims=False, dtype=dtype, kind=kind, tile_rows=tile_rows)
    artifact, adapter = compile_numeric(program, arch)
    assert "ttl.reduce" in str(artifact) and "ttl.transpose " not in str(artifact)
    h, w = tile
    length = tile_rows * h
    assert adapter.tensor_abi[-1].shape == (length,)
    reduced = np.arange(length * w, dtype="uint16" if dtype == "bfloat16" else "uint32").reshape(length, w)
    target = np.empty((h, (length + w - 1) // w * w), dtype=reduced.dtype)
    target.view("uint8").fill(0xA5)
    target[0, :length] = reduced[:, 0]
    replay_repack(adapter, tmp_path, [(pages(reduced, tile), pages(target, tile))])
    x = np.arange(length * 3 * w, dtype="float32").reshape(length, 3 * w) % 19 - 9
    device = lower_and_roundtrip(program, arch=arch, symbol="main").restored_tirx
    actual, _ = interpret(device, [x, np.full((length,), np.nan, "float32")])
    np.testing.assert_array_equal(actual[-1], getattr(np, kind)(x, axis=1))


@pytest.mark.parametrize("keepdims", [True, False])
@pytest.mark.parametrize("kind", ["sum", "max"])
def test_short_reduction_widens_before_arithmetic(arch, keepdims, kind, tmp_path):
    from testing.python.tenstorrent._support.repack import pages, replay_repack

    tile = (8, 32)
    program = shared_reduce(tile, 1, dtype="bfloat16", output_dtype="float32", keepdims=keepdims, kind=kind, tile_rows=5)
    artifact, adapter = compile_numeric(program, arch)
    source = str(artifact)
    assert "ttl.typecast" not in source
    assert "8x32, f32" in next(line for line in source.splitlines() if "ttl.reduce" in line)
    # Exercise both signs, infinities, NaNs, subnormals and page boundaries.
    bits = np.arange(40 * 96, dtype="uint16").reshape(40, 96) * 263
    bits[0, :8] = [0, 0x8000, 1, 0x7F80, 0xFF80, 0x7FC1, 0xFFFE, 0xFFFF]
    transfers = [(pages(bits, tile), pages(bits.astype("uint32") << 16, tile))]
    if not keepdims:
        cols = np.arange(40 * 32, dtype="uint32").reshape(40, 32)
        row = np.full((8, 64), 0xA5A5A5A5, dtype="uint32")
        row[0, :40] = cols[:, 0]
        transfers.append((pages(cols, tile), pages(row, tile)))
    replay_repack(adapter, tmp_path, transfers)
    device = lower_and_roundtrip(program, arch=arch, symbol="main").restored_tirx
    x = np.zeros((40, 96), dtype="float32")
    x[:, [0, 32, 64]] = [4096, 1, -4096]
    expected = getattr(x, kind)(axis=1, keepdims=keepdims)
    result, _ = interpret(device, [x, np.zeros_like(expected)])
    np.testing.assert_array_equal(result[-1], expected)


@pytest.mark.parametrize("tile", [(16, 32), (32, 16)])
def test_rectangular_row_vector_widens_before_reduce(arch, tile):
    artifact, _ = compile_numeric(shared_reduce(tile, 1, dtype="bfloat16", output_dtype="float32", keepdims=False), arch)
    source = str(artifact)
    assert source.index("ttl.typecast") < source.index("ttl.reduce")
    assert "f32" in next(line for line in source.splitlines() if "ttl.raw_element_read" in line)


def test_short_widen_all_bf16_patterns(arch, tmp_path):
    from testing.python.tenstorrent._support.repack import pages, replay_repack
    from tilelang.tenstorrent import language as T

    @T.prim_func
    def main(A: T.Tensor((256, 256), "bfloat16"), C: T.Tensor((256, 256), "float32")):
        T.annotate_tile_shape((8, 32))
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((256, 256), "bfloat16")
            c = T.alloc_shared((256, 256), "float32")
            T.copy(A, a)
            T.copy(a, c)
            T.copy(c, C)

    _, adapter = compile_numeric(main, arch)
    assert len(adapter.compiled_kernel.cb_configs) == 2
    bits = np.arange(65536, dtype="uint16").reshape(256, 256)
    tile = (8, 32)
    replay_repack(adapter, tmp_path, [(pages(bits, tile), pages(bits.astype("uint32") << 16, tile))])
