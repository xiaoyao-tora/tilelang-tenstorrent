import pytest
import torch

from testing.python.tenstorrent.e2e.silu_linear.kernel import make_silu_linear


@pytest.mark.timeout(120)
@pytest.mark.parametrize("size", [32, 64])
def test_silu_linear(check_kernel, rand, size):
    a, b, bias = (rand(size, size) for _ in range(3))
    expected = torch.nn.functional.silu(a.float() @ b.float() + bias.float())
    check_kernel(make_silu_linear(size), (a, b, bias), expected, rtol=0.02, atol=0.025)
