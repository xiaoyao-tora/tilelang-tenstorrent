"""Same-format transfers can bypass compute when the loaded block has one reader."""

from pathlib import Path

import pytest

from testing.python.tenstorrent._support.numeric import compile_numeric, physical_program
from tilelang.tenstorrent import language as T

pytestmark = pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])


def pipelined_transfer(fmt):
    @T.prim_func
    def main(A: T.Tensor((128, 32), "bfloat16"), C: T.Tensor((128, 32), "bfloat16")):
        T.annotate_storage_format({A: fmt, C: fmt})
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 32), "bfloat16", annotations={"tt.storage_format": fmt})
            for k in T.Pipelined(4, num_stages=2):
                T.copy(A[k * 32 : k * 32 + 32, :], a)
                T.copy(a, C[k * 32 : k * 32 + 32, :])

    return main


@pytest.mark.parametrize("fmt,pipeline", [("", False), ("bfp_bf4", False), ("bfp_bf8", False), ("bfp_bf4", True), ("bfp_bf8", True)])
def test_bfp_transfer_preserves_physical_block(arch, fmt, pipeline):
    program = pipelined_transfer(fmt) if pipeline else physical_program((32, 32), copy=True, fmt=fmt)
    artifact, adapter = compile_numeric(program, arch)
    assert all(abi.storage_format == fmt for abi in adapter.tensor_abi)
    source = str(artifact)
    assert "ttl.typecast " not in source and "ttl.store " not in source
    assert source.count("ttl.copy ") >= 2
    for path, kind in adapter.compiled_kernel.kernel_paths:
        if kind == "compute":
            cpp = Path(path).read_text()
            assert "typecast_tile" not in cpp and "copy_tile(" not in cpp


@pytest.mark.parametrize("fmt", ["", "bfp_bf4", "bfp_bf8"])
@pytest.mark.parametrize("export_first", [False, True])
def test_bfp_snapshot_and_compute_have_independent_consumers(arch, fmt, export_first):
    @T.prim_func
    def main(A: T.Tensor((32, 32), "bfloat16"), B: T.Tensor((32, 32), "bfloat16"), C: T.Tensor((32, 32), "bfloat16")):
        if fmt:
            T.annotate_storage_format({A: fmt, B: fmt})
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 32), "bfloat16", annotations={"tt.storage_format": fmt})
            c = T.alloc_shared((32, 32), "bfloat16")
            T.copy(A, a)
            if export_first:
                T.copy(a, B)
            for i, j in T.Tiles(c):
                c[i, j] = a[i, j] + a[i, j]
            if not export_first:
                T.copy(a, B)
            T.copy(c, C)

    artifact, adapter = compile_numeric(main, arch)
    assert [abi.storage_format for abi in adapter.tensor_abi] == [fmt, fmt, ""]
    assert "ttl.add " in str(artifact)
