"""Check that each output consumes the complete sum for its own K loop."""

import pytest
import torch

from testing.python.tenstorrent.e2e.gemm_variation.epilogue import make_gemm_epilogue
from testing.python.tenstorrent.e2e.gemm_variation.runner import run_twice

pytestmark = pytest.mark.timeout(180)


@pytest.mark.parametrize("schedule", ["row_col", "endpoint"])
@pytest.mark.parametrize("block", [64, 96])
@pytest.mark.parametrize(
    "kind", ["silu_native", "silu", "relu", "residual", "silu_native_residual", "affine", "silu_mul", "reuse_residual"]
)
def test_multiple_outputs(ttnn_module, tt_device, tt_arch, schedule, block, kind):
    program = make_gemm_epilogue(kind, dm_schedule=schedule, block_m=block, block_n=block, blocks_m=2, blocks_n=2)
    gen = torch.Generator().manual_seed(47)
    size = 4 * block
    a, b, r, s = [
        torch.randn(shape, dtype=torch.bfloat16, generator=gen) * 0.125 for shape in ((size, 256), (256, size), (size, size), (size, size))
    ]
    x = a.float() @ b.float()
    extra = ()
    if kind == "affine":
        expected, extra = x * r.float() + s.float(), (r, s)
    elif kind == "reuse_residual":
        expected, extra = x * r.float() + r.float(), (r,)
    elif kind == "silu_mul":
        expected = torch.nn.functional.silu(x) * x
    elif kind == "relu":
        expected = x.relu()
    else:
        expected = torch.nn.functional.silu(x) if kind.startswith("silu") else x
        if kind.endswith("residual"):
            expected, extra = expected + r.float(), (r,)
    actual = run_twice(ttnn_module, tt_device, tt_arch, program, a, b, *extra)
    assert (actual - expected).norm() / expected.norm() < 0.04


@pytest.mark.parametrize("block", [64, 96, 256])
def test_cancel_before_activation(ttnn_module, tt_device, tt_arch, block):
    size = block * 2
    program = make_gemm_epilogue("silu_native_residual", block_m=block, block_n=block, k_stages=2)
    a = torch.zeros((size, 128), dtype=torch.bfloat16)
    b = torch.zeros((128, size), dtype=a.dtype)
    a[:, ::64] = 1
    b[0] = 2
    b[64] = -2
    residual = torch.ones((size, size), dtype=a.dtype)
    actual = run_twice(ttnn_module, tt_device, tt_arch, program, a, b, residual)
    torch.testing.assert_close(actual, residual.float(), rtol=0, atol=0)
