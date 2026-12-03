from __future__ import annotations

from statistics import quantiles
from time import perf_counter

import pytest
import torch

from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device
from tilelang.tenstorrent import language as T


pytestmark = pytest.mark.timeout(120)

# Exercise the user loop separately from the compiler's whole-block tile loop.
_BLOCK_ROWS, _BLOCK_COLS = 64, 32
_DFB_ANNOTATIONS = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}
_WARMUP_RUNS = 10
_TIMED_RUNS = 100


def transpose_fp32(rows: int, cols: int, *, block_cols: int = _BLOCK_COLS):
    block_rows = _BLOCK_ROWS

    @T.prim_func
    def test_001_transpose(X: T.Tensor((rows, cols), "float32"), Y: T.Tensor((cols, rows), "float32")):
        with T.Kernel(1, 1, threads=1):
            source = T.alloc_shared((block_rows, block_cols), "float32", annotations=_DFB_ANNOTATIONS)
            transposed = T.alloc_shared((block_cols, block_rows), "float32", annotations=_DFB_ANNOTATIONS)
            for block in T.serial((rows // block_rows) * (cols // block_cols)):
                row = (block // (cols // block_cols)) * block_rows
                col = (block % (cols // block_cols)) * block_cols
                T.copy(X[row : row + block_rows, col : col + block_cols], source)
                T.transpose(source, transposed)
                T.copy(transposed, Y[col : col + block_cols, row : row + block_rows])

    return test_001_transpose


def copy_fp32(rows: int, cols: int):
    block_rows, block_cols = _BLOCK_ROWS, _BLOCK_COLS

    @T.prim_func
    def test_001_copy(X: T.Tensor((rows, cols), "float32"), Y: T.Tensor((rows, cols), "float32")):
        with T.Kernel(1, 1, threads=1):
            source = T.alloc_shared((block_rows, block_cols), "float32", annotations=_DFB_ANNOTATIONS)
            for block in T.serial((rows // block_rows) * (cols // block_cols)):
                row = (block // (cols // block_cols)) * block_rows
                col = (block % (cols // block_cols)) * block_cols
                T.copy(X[row : row + block_rows, col : col + block_cols], source)
                T.copy(source, Y[row : row + block_rows, col : col + block_cols])

    return test_001_copy


def _assert_exact(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    mismatches = (~torch.isfinite(actual) | (actual != expected)).nonzero()
    if len(mismatches):
        row, col = mismatches[0].tolist()
        pytest.fail(
            f"{len(mismatches)} mismatched elements. First mismatch at ({row}, {col}), "
            f"expected {expected[row, col].item()}, got {actual[row, col].item()}."
        )


def test_whole_block_transpose_fp32(ttnn_module, tt_device, tt_arch):
    if tt_arch != "wormhole_b0":
        pytest.skip("Wormhole FP32 transpose regression")
    # Two subblocks of three tiles. Reinitializing UNPACK in the second
    # iteration used to corrupt the last two tiles of the first subblock.
    x = torch.arange(64 * 96, dtype=torch.float32).reshape(64, 96)
    kernel = compile_kernel(transpose_fp32(64, 96, block_cols=96), tt_arch)
    output = kernel(to_device(ttnn_module, x, tt_device))
    _assert_exact(from_device(ttnn_module, output), x.T)


def _measure(ttnn, device, kernel, source, output) -> tuple[float, float]:
    for _ in range(_WARMUP_RUNS):
        kernel(source, output)
    ttnn.synchronize_device(device)

    samples = []
    for _ in range(_TIMED_RUNS):
        start = perf_counter()
        kernel(source, output)
        ttnn.synchronize_device(device)
        samples.append(perf_counter() - start)
    percentiles = quantiles(samples, n=100, method="inclusive")
    return percentiles[49], percentiles[94]


@pytest.mark.parametrize(("rows", "cols"), [(64, 96), (256, 384)], ids=["64x96", "256x384"])
def test_001_transpose_fp32(ttnn_module, tt_device, tt_arch, rows, cols):
    if tt_arch != "wormhole_b0":
        pytest.skip("Wormhole FP32 transpose regression")
    ttnn = ttnn_module
    generator = torch.Generator().manual_seed(0)
    # Keep each coordinate unique and exercise the low bits of the FP32 mantissa.
    indices = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
    host_source = indices + 0.5 * torch.rand((rows, cols), generator=generator, dtype=torch.float32)
    source = to_device(ttnn, host_source, tt_device)
    tt_device.enable_program_cache()

    cases = (
        ("transpose", transpose_fp32(rows, cols), host_source.T),
        ("copy", copy_fp32(rows, cols), host_source),
    )
    launches = []
    for name, program, expected in cases:
        kernel = compile_kernel(program, tt_arch)
        output = ttnn.empty(
            expected.shape,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=tt_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        assert kernel(source, output) is output
        _assert_exact(from_device(ttnn, output), expected)
        launches.append((name, kernel, output))

    logical_bytes = 2 * host_source.numel() * host_source.element_size()
    for name, kernel, output in launches:
        p50, p95 = _measure(ttnn, tt_device, kernel, source, output)
        print(
            f"{name} {rows}x{cols} FP32, 1x1 core, DRAM TILE_LAYOUT, "
            f"{logical_bytes} bytes, {_WARMUP_RUNS} warmups, {_TIMED_RUNS} samples, "
            f"p50 {p50 * 1e6:.2f} us, p95 {p95 * 1e6:.2f} us, "
            f"effective {logical_bytes / p50 / 1e9:.3f} GB/s at p50"
        )
