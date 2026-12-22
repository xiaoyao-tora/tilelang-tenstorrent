"""Physical tiles are independent of the logical Tensor and DFB shapes."""

import pytest

from testing.python.tenstorrent._support.numeric import compile_numeric, physical_program
from tilelang.tenstorrent.capabilities import lower_capability

pytestmark = pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])


@pytest.mark.parametrize("tile", [(16, 32), (32, 16), (16, 16), (8, 32), (4, 32), (2, 32), (1, 32)])
def test_elementwise(arch, tile):
    assert lower_capability("elementwise", arch=arch, tile_shape=tile).device_lower
    artifact, adapter = compile_numeric(physical_program(tile), arch)
    assert all(abi.tile_shape == tile for abi in adapter.tensor_abi)
    assert f"2x2x!ttcore.tile<{tile[0]}x{tile[1]}" in str(artifact)


@pytest.mark.parametrize("tile", [(32, 32), (8, 32), (16, 16)])
@pytest.mark.parametrize("dtype", ["int32", "uint32", "uint16"])
def test_repeated_integer_operand(arch, tile, dtype):
    # The verifier may specialize scalar addresses but must not rewrite
    # x + x into an unsupported integer tile literal times x.
    artifact, adapter = compile_numeric(physical_program(tile, dtype), arch)
    assert "ttl.add " in str(artifact) and "ttl.mul " not in str(artifact)
    assert all(abi.tile_shape == tile and abi.dtype == dtype for abi in adapter.tensor_abi)


@pytest.mark.parametrize(
    "tile,dtype,fmt", [((1, 16), "uint8", ""), ((8, 16), "float32", ""), ((8, 32), "bfloat16", "bfp_bf8"), ((4, 16), "bfloat16", "bfp_bf4")]
)
def test_transfer(arch, tile, dtype, fmt):
    artifact, adapter = compile_numeric(physical_program(tile, dtype, copy=True, fmt=fmt), arch)
    assert all(abi.tile_shape == tile for abi in adapter.tensor_abi)
    assert "ttl.store " not in str(artifact)


@pytest.mark.parametrize(
    "tile,dtype,fmt,tile_bytes",
    [
        ((1, 16), "uint8", "", 16),
        ((8, 16), "float32", "", 512),
        ((8, 32), "bfloat16", "bfp_bf8", 272),
        ((4, 16), "bfloat16", "bfp_bf4", 48),
    ],
)
def test_physical_payload(arch, tile, dtype, fmt, tile_bytes):
    from tilelang.tenstorrent import transform
    from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip

    mod = lower_and_roundtrip(physical_program(tile, dtype, copy=True, fmt=fmt), arch=arch, symbol="main").restored_tirx
    (group,) = mod.attrs["tt.dfb_storage_groups"]
    assert tuple(map(int, group.block_shape_in_tiles)) == (2, 2)
    payload = int(group.block_count) * 4 * tile_bytes
    transform.VerifyTenstorrentDeviceIR()(mod.with_attr("tt.l1_capacity_bytes", payload))
    with pytest.raises(ValueError, match="L1 logical payload lower bound.*exceeds"):
        transform.VerifyTenstorrentDeviceIR()(mod.with_attr("tt.l1_capacity_bytes", payload - 1))


@pytest.mark.parametrize(
    "tile,kwargs,diagnostic",
    [
        ((2, 16), {}, "physical tile shape is unsupported"),
        ((8, 32), {"fmt": "bfp_bf8"}, "direct Tensor load|BFP compute requires"),
    ],
)
def test_reject_movement_only_compute(arch, tile, kwargs, diagnostic):
    from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip

    with pytest.raises((ValueError, NotImplementedError), match=diagnostic):
        lower_and_roundtrip(physical_program(tile, **kwargs), arch=arch, symbol="main")


def test_kernel_geometry_must_agree(arch):
    from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip

    program = physical_program((16, 32))
    with pytest.raises(NotImplementedError, match="must match the kernel physical tile"):
        lower_and_roundtrip(program.with_attr("tt.physical_tile_shape", [32, 16]), arch=arch, symbol="main")
    with pytest.raises(NotImplementedError, match="Unsupported Tenstorrent physical tile shape"):
        lower_and_roundtrip(program.with_attr("tt.physical_tile_shape", [5, 32]), arch=arch, symbol="main")
