"""The tile of a communication payload must survive every transport hop."""

from pathlib import Path
import re

import pytest

from testing.python.tenstorrent._support.collective_cases import make_collective
from testing.python.tenstorrent._support.numeric import compile_numeric
from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_lower_shared_grid_v04 import loopback_transfer, point_transfer
from tilelang.tenstorrent import language as T
from tilelang.tenstorrent.capabilities import lower_capability


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("tile", [(16, 16), (16, 32), (32, 16), (8, 32), (4, 32), (2, 32), (1, 32)])
@pytest.mark.parametrize("kind", ["transfer", "broadcast", "all_gather", "all_reduce"])
def test_subtile_communication(arch, tile, kind):
    assert lower_capability(kind, arch=arch, multicore=True, tile_shape=tile).device_lower
    if kind in ("transfer", "broadcast"):
        program = point_transfer if kind == "transfer" else loopback_transfer
    else:
        program = make_collective(kind, "grid", 2, ny=1, dtype="bfloat16", panel=(tile[0], 2 * tile[1]))
    artifact, adapter = compile_numeric(program.with_attr("tt.physical_tile_shape", list(tile)), arch)
    assert all(arg.tile_shape == tile for arg in adapter.tensor_abi)
    assert f"!ttcore.tile<{tile[0]}x{tile[1]}," in str(artifact)
    assert "!ttcore.tile<32x32," not in str(artifact)
    # Check the NoC payload byte count, independently of TTNN Tensor page size.
    expected = 32 * 32 * 4 if kind in ("transfer", "broadcast") else tile[0] * tile[1] * 2 * 2
    sizes = []
    for path, _ in adapter.compiled_kernel.kernel_paths:
        source = Path(path).read_text()
        constants = dict(re.findall(r"int32_t (v\d+) = (\d+);", source))
        for value in re.findall(r"get_read_ptr\(\)\), (?:unicast|mcast)_ep, (v\d+),", source):
            sizes.append(int(constants[value]))
    assert set(sizes) == {expected}


def test_reject_mismatched_endpoint_tiles():
    @T.prim_func
    def main(A: T.Tensor((32, 32), "float32"), C: T.Tensor((32, 32), "float32")):
        T.annotate_tile_shape({A: (16, 32), C: (32, 16)})
        with T.Kernel(2, 1, threads=1) as (x, _y):
            src = T.alloc_shared((32, 32), "float32", annotations={"tt.tile_shape": (16, 32)})
            dst = T.alloc_shared((32, 32), "float32", annotations={"tt.tile_shape": (32, 16)})
            if x == 0:
                T.copy(A, src)
            T.comm.transfer(src=src, dst=dst, src_core=(0, 0), dst_cores=(1, 0))
            if x == 1:
                T.copy(dst, C)

    with pytest.raises(NotImplementedError, match="communication requires matching physical tile"):
        compile_numeric(main, "wormhole_b0")


def test_reject_unaligned_communication_at_lower():
    # Whole Tensor transfers allow boundary pages. Keep the invalid region
    # on the collective itself so the Tensor alignment check cannot mask it.
    @T.prim_func
    def main(A: T.Tensor((48, 32), "float32"), C: T.Tensor((48, 32), "float32")):
        with T.Kernel(2, 1, threads=1) as (x, _y):
            src = T.alloc_shared((48, 32), "float32")
            dst = T.alloc_shared((48, 32), "float32")
            T.copy(A, src)
            T.comm.all_reduce(src=src, dst=dst, group=T.comm.CoreRange((0, 0), (2, 1)), op="sum")
            if x == 0:
                T.copy(dst, C)

    with pytest.raises(NotImplementedError, match="communication source.*tile-aligned"):
        compile_numeric(main, "wormhole_b0")


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
def test_transpose_before_and_after_transfer(arch):
    from testing.python.tenstorrent._support.repack import transpose_transfer

    main = transpose_transfer()

    _, adapter = compile_numeric(main, arch)
    brisc = next(
        text for path, _ in adapter.compiled_kernel.kernel_paths if ".get_read_ptr()), unicast_ep" in (text := Path(path).read_text())
    )
    payload = re.search(r"(cb_ctarg_\d+)\.get_read_ptr\(\)\), unicast_ep", brisc)[1]
    assert brisc.index(payload + ".push_back") < brisc.index(payload + ".wait_front") < brisc.index(".async_write(")
    assert brisc.index(".async_write_barrier()") < brisc.index(payload + ".pop_front")
    assert brisc.count(".get_write_ptr()") == 2
