"""Exercise output reuse across both the K and independent output loops."""

import os

import pytest
import torch

from testing.python.tenstorrent.e2e.gemm_variation.kernel import make_balanced_gemm
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device

pytestmark = pytest.mark.timeout(180)


def run_twice(ttnn, device, arch, program, a, b, *extra):
    kernel = compile_kernel(program, arch)
    inputs = [to_device(ttnn, x, device) for x in (a, b, *extra)]
    out = to_device(ttnn, torch.full((a.shape[0], b.shape[1]), float("nan"), dtype=a.dtype), device)
    kernel(*inputs, out)
    first = from_device(ttnn, out).clone()
    kernel(*inputs, out)
    actual = from_device(ttnn, out)
    assert actual.dtype == torch.bfloat16 and actual.shape == (a.shape[0], b.shape[1])
    assert torch.isfinite(actual).all() and torch.equal(actual, first)
    return actual.float()


@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize("stages", [1, 4])
@pytest.mark.parametrize("accum,bm,bn", [("bfloat16", 64, 128), ("bfloat16", 96, 96), ("float32", 64, 64), ("float32", 64, 96)])
def test_independent_outputs(ttnn_module, tt_device, tt_arch, schedule, stages, accum, bm, bn):
    m, n, k = 4 * bm, 6 * bn, 64 * stages
    program = make_balanced_gemm(m, n, k, bm=bm, bn=bn, dm_schedule=schedule, accum_dtype=accum)
    gen = torch.Generator().manual_seed(29)
    a, b = [torch.randint(-1, 2, shape, generator=gen).bfloat16() for shape in ((m, k), (k, n))]
    if accum == "float32" and stages == 4:
        # Distinguish full-K accumulation from rounding after each panel.
        a[:, ::64] = 0
        a[0] = b[:, 0] = 0
        a[0, ::64] = 1
        b[::64, 0] = torch.tensor([4096, 1, -4096, 1], dtype=b.dtype)
    result = run_twice(ttnn_module, tt_device, tt_arch, program, a, b)
    torch.testing.assert_close(result, a.float() @ b.float(), rtol=0, atol=0)


@pytest.mark.skipif(os.getenv("TILELANG_TT_RUN_EXPERIMENTAL_SUMMA") != "1", reason="opt-in large SUMMA device tests")
@pytest.mark.parametrize("bn", [256, 128])
def test_balanced_large(ttnn_module, tt_device, tt_arch, bn):
    m, n, k, bm = 10240, 13312, 8192, 256
    grid = tt_device.compute_with_storage_grid_size()
    if grid.y < 8 or grid.x < (4 if bn == 256 else 8):
        pytest.skip("device grid is too small for this decomposition")
    gen = torch.Generator().manual_seed(29)
    a, b = [torch.randn(shape, dtype=torch.bfloat16, generator=gen) * 0.02 for shape in ((m, k), (k, n))]
    program = make_balanced_gemm(m, n, k, bm=bm, bn=bn, bk=256, grid_x=8, grid_y=8)
    actual = run_twice(ttnn_module, tt_device, tt_arch, program, a, b)
    ref = a.float() @ b.float()

    def block_norms(tensor):
        return tensor.reshape(m // bm, bm, n // bn, bn).norm(dim=(1, 3))

    assert (block_norms(actual - ref) / block_norms(ref)).max() < 0.04
