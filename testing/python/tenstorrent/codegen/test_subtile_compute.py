"""Physical subtile layouts through Device IR, TTL and TTKernel."""

from pathlib import Path

import pytest

from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
from testing.python.tenstorrent._support.numeric import compile_numeric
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
    artifact, adapter = compile_numeric(shared_gemm(lhs, rhs, out, transpose=transpose, dtype=dtype), arch)
    assert [arg.tile_shape for arg in adapter.tensor_abi] == [lhs, rhs, out]
    assert "ttl.matmul" in str(artifact)
    assert "matmul_block(" in _compute(adapter)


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
