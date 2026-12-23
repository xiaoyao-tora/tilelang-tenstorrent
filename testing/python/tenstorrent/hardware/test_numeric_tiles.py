"""Check masks and integer values independently of floating tolerances."""

import pytest
import torch

from testing.python.tenstorrent._support.numeric import (
    cancellation_inputs,
    compare_program,
    physical_program,
    physical_transpose,
    serial_gemm,
    streaming_inputs,
    unpack_program,
)
from testing.python.tenstorrent.dtype.test_tilelang_tenstorrent_integer_support import storage_program
from testing.python.tenstorrent.hardware.kernels import make_add
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device


@pytest.mark.timeout(120)
@pytest.mark.parametrize("dtype", ["int32", "uint32", "uint16", "bfloat16", "float32"])
@pytest.mark.parametrize("preallocated", [False, True])
def test_numeric_tiles(ttnn_module, tt_device, tt_arch, dtype, preallocated):
    ttnn = ttnn_module
    floating = dtype in ("float32", "bfloat16")
    program = compare_program(dtype, "gt") if floating else make_add(dtype)
    kernel = compile_kernel(program, tt_arch)
    x = torch.arange(1024).reshape(32, 32) % 13
    if floating or dtype == "int32":
        x -= 6
    y = x.T.contiguous()
    expected = x > y if floating else x + y

    def upload(tensor):
        return ttnn.from_torch(
            tensor.to(getattr(torch, dtype)),
            dtype=getattr(ttnn, dtype),
            layout=ttnn.TILE_LAYOUT,
            device=tt_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    args = [upload(x), upload(y)]
    if preallocated:
        args.append(upload(torch.zeros_like(x)))
    result = kernel(*args)
    if preallocated:
        assert result is args[-1]
    assert result.dtype == getattr(ttnn, dtype)
    assert torch.equal(from_device(ttnn, result).double(), expected.double())


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "fmt,raw_copy",
    [("uint8", True), ("bfp_bf4", False), ("bfp_bf8", False), ("bfp_bf4", True), ("bfp_bf8", True)],
)
def test_storage_transfer(ttnn_module, tt_device, tt_arch, fmt, raw_copy):
    ttnn = ttnn_module
    if fmt == "uint8":
        program = storage_program(fmt)
        x = torch.arange(1024).reshape(32, 32).to(torch.uint8)
        dtype = ttnn.uint8
    else:
        program = physical_program((32, 32), copy=True, fmt=fmt) if raw_copy else unpack_program(fmt)
        x = torch.linspace(-4, 4, 4096).reshape(64, 64)
        dtype = ttnn.bfloat4_b if fmt == "bfp_bf4" else ttnn.bfloat8_b
    source = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=tt_device)
    expected = from_device(ttnn, source).float()
    result = compile_kernel(program, tt_arch)(source)
    assert result.dtype == (source.dtype if raw_copy else ttnn.float32)
    assert torch.equal(from_device(ttnn, result).float(), expected)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("tile", [(8, 32), (16, 16), (16, 32), (32, 16)])
def test_small_tile_add(ttnn_module, tt_device, tt_arch, tile):
    ttnn = ttnn_module
    kernel = compile_kernel(physical_program(tile), tt_arch)
    x = (torch.arange(4 * tile[0] * tile[1]) % 127).reshape(2 * tile[0], 2 * tile[1]).bfloat16()
    source = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=tt_device, tile=ttnn.Tile(tile))
    result = kernel(source)
    assert tuple(result.get_tile().tile_shape) == tile
    assert torch.equal(from_device(ttnn, result), 2 * x)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("output_dtype", ["bfloat16", "float32"])
def test_serial_full_k_cancellation(ttnn_module, tt_device, tt_arch, output_dtype):
    from testing.python.tenstorrent.hardware.utils import to_device

    kernel = compile_kernel(serial_gemm(output_dtype), tt_arch)
    result = kernel(*(to_device(ttnn_module, x, tt_device) for x in cancellation_inputs()))
    assert result.dtype == getattr(ttnn_module, output_dtype)
    assert torch.equal(from_device(ttnn_module, result).float(), torch.ones(32, 64))


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "storage,accum,output",
    [
        ("bfloat16", "bfloat16", "bfloat16"),
        ("float32", "float32", "float32"),
        ("bfloat16", "float32", "bfloat16"),
        ("bfloat16", "float32", "float32"),
    ],
)
def test_packer_l1_cancellation(ttnn_module, tt_device, tt_arch, storage, accum, output):
    from testing.python.tenstorrent.hardware.utils import to_device

    kernel = compile_kernel(serial_gemm(output, m=96, n=96, storage=storage, accum=accum), tt_arch)
    lhs, rhs = streaming_inputs(storage, accum)
    # A second launch with different signs must overwrite the old L1 payload.
    for x in (lhs, -lhs):
        result = kernel(to_device(ttnn_module, x, tt_device), to_device(ttnn_module, rhs, tt_device))
        assert result.dtype == getattr(ttnn_module, output)
        assert torch.equal(from_device(ttnn_module, result).float(), x.float() @ rhs.float())


@pytest.mark.timeout(120)
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("tile,swap", [((16, 16), False), ((16, 32), False), ((32, 16), False), ((16, 32), True), ((32, 16), True)])
def test_small_tile_transpose(ttnn_module, tt_device, tt_arch, dtype, tile, swap):
    ttnn = ttnn_module
    shape = (32, 48) if tile == (16, 16) else (64, 96)
    target = tile[::-1] if swap else tile
    kernel = compile_kernel(physical_transpose(tile, dtype, shape, output_tile=target if swap else None), tt_arch)
    x = (torch.arange(shape[0] * shape[1]) % 127).reshape(shape).to(getattr(torch, dtype))
    source = ttnn.from_torch(x, dtype=getattr(ttnn, dtype), layout=ttnn.TILE_LAYOUT, device=tt_device, tile=ttnn.Tile(tile))
    result = kernel(source)
    assert tuple(result.get_tile().tile_shape) == target
    assert result.dtype == source.dtype
    assert torch.equal(from_device(ttnn, result), x.T)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("transpose", [False, True])
def test_subtile_matmul(ttnn_module, tt_device, tt_arch, transpose):
    from testing.python.tenstorrent._support.subtile import shared_gemm

    ttnn = ttnn_module
    lhs, rhs, out = (16, 32), (16, 32) if transpose else (32, 16), (16, 16)
    program = shared_gemm(lhs, rhs, out, transpose=transpose)
    x = (torch.arange(32 * 64).reshape(32, 64) % 3 - 1).bfloat16()
    y = (torch.arange(64 * 32).reshape(64, 32) % 5 - 2).bfloat16()
    args = [
        ttnn.from_torch(value.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=tt_device, tile=ttnn.Tile(tile))
        for value, tile in [(x, lhs), (y.T if transpose else y, rhs)]
    ]
    result = compile_kernel(program, tt_arch)(*args)
    assert tuple(result.get_tile().tile_shape) == out
    assert torch.equal(from_device(ttnn, result).float(), x.float() @ y.float())


@pytest.mark.timeout(120)
@pytest.mark.parametrize("tile,axis", [((8, 32), 1), ((16, 16), 0)])
def test_subtile_keepdims(ttnn_module, tt_device, tt_arch, tile, axis):
    from testing.python.tenstorrent._support.subtile import shared_reduce

    ttnn = ttnn_module
    x = (torch.arange(6 * tile[0] * tile[1]).reshape(2 * tile[0], 3 * tile[1]) % 11 - 5).bfloat16()
    source = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=tt_device, tile=ttnn.Tile(tile))
    result = compile_kernel(shared_reduce(tile, axis), tt_arch)(source)
    assert torch.equal(from_device(ttnn, result).float(), x.float().sum(dim=axis, keepdim=True))


@pytest.mark.timeout(120)
def test_compact_l1_windows(ttnn_module, tt_device, tt_arch):
    from testing.python.tenstorrent._support.subtile import overlapping_windows

    ttnn = ttnn_module
    x = torch.arange(96).reshape(2, 48).to(torch.uint8)
    source = ttnn.from_torch(
        x, dtype=ttnn.uint8, layout=ttnn.TILE_LAYOUT, device=tt_device, tile=ttnn.Tile((1, 16)), memory_config=ttnn.L1_MEMORY_CONFIG
    )
    result = compile_kernel(overlapping_windows(), tt_arch)(source)
    assert torch.equal(from_device(ttnn, result), torch.cat([x[:, :32], x[:, 16:]], dim=0))


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "tile,axis", [((16, 16), 0), ((16, 16), 1), ((32, 32), 0), ((32, 32), 1), ((8, 32), 1), ((16, 32), 1), ((32, 16), 1)]
)
def test_reduce_to_vector(ttnn_module, tt_device, tt_arch, tile, axis):
    from testing.python.tenstorrent._support.subtile import shared_reduce

    ttnn = ttnn_module
    x = torch.arange(6 * tile[0] * tile[1]).reshape(2 * tile[0], 3 * tile[1]).float() % 19 - 9
    source = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=tt_device, tile=ttnn.Tile(tile))
    result = compile_kernel(shared_reduce(tile, axis, dtype="float32", keepdims=False), tt_arch)(source)
    assert torch.equal(from_device(ttnn, result), x.sum(dim=axis))


@pytest.mark.timeout(120)
@pytest.mark.parametrize("keepdims", [True, False])
def test_short_fp32_reduction(ttnn_module, tt_device, tt_arch, keepdims):
    from testing.python.tenstorrent._support.subtile import shared_reduce

    ttnn = ttnn_module
    tile = (8, 32)
    x = torch.zeros((40, 96), dtype=torch.bfloat16)
    x[:, 0], x[:, 32], x[:, 64] = 4096, 1 + torch.arange(40) % 3, -4096
    source = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=tt_device, tile=ttnn.Tile(tile))
    program = shared_reduce(tile, 1, dtype="bfloat16", output_dtype="float32", keepdims=keepdims, tile_rows=5)
    result = compile_kernel(program, tt_arch)(source)
    assert result.dtype == ttnn.float32
    assert torch.equal(from_device(ttnn, result), x.float().sum(dim=1, keepdim=keepdims))


@pytest.mark.timeout(120)
@pytest.mark.parametrize("case", ["serial", "pipeline", "guard", "feedback", "transfer"])
def test_scheduled_repack(ttnn_module, tt_device, tt_arch, case):
    from testing.python.tenstorrent._support.repack import guarded_transpose, loop_carried_transpose, panel_transpose, transpose_transfer

    ttnn = ttnn_module
    if case in ("serial", "pipeline"):
        program = panel_transpose(case == "pipeline")
        rows = 128
    elif case == "guard":
        program, rows = guarded_transpose(), 64
    elif case == "feedback":
        program, rows = loop_carried_transpose(), 32
    else:
        program, rows = transpose_transfer(), 32
    x = torch.arange(rows * 64, dtype=torch.float32).reshape(rows, 64)
    expected = 8 * x if case == "feedback" else x if case == "transfer" else x.T
    source = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=tt_device, tile=ttnn.Tile((16, 32)))
    result = compile_kernel(program, tt_arch)(source)
    assert torch.equal(from_device(ttnn, result), expected)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("size,transpose", [(96, False), (160, True)])
def test_full_k_output_subblocks(ttnn_module, tt_device, tt_arch, size, transpose):
    from testing.python.tenstorrent._support.numeric import mixed_gemm_program
    from testing.python.tenstorrent.hardware.utils import to_device

    # Each 32-wide tile starts at a different phase. Premature BF16 packing
    # erases the middle product, while a misplaced pack changes its phase.
    x = torch.zeros((size, size), dtype=torch.bfloat16)
    y = torch.ones_like(x)
    x[:, 0], x[:, 32], x[:, 64] = 4096, 1 + torch.arange(size) % 3, -4096
    y[32, :] = 1 + torch.arange(size) % 3
    rhs = y.T.contiguous() if transpose else y
    kernel = compile_kernel(mixed_gemm_program(size, transpose=transpose), tt_arch)
    result = kernel(to_device(ttnn_module, x, tt_device), to_device(ttnn_module, rhs, tt_device))
    assert torch.equal(from_device(ttnn_module, result).float(), x.float() @ y.float())
