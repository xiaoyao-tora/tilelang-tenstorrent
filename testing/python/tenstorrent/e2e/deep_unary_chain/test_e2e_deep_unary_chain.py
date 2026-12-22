import pytest
import torch

from testing.python.tenstorrent.e2e.deep_unary_chain.kernel import make_deep_unary_chain


@pytest.mark.timeout(120)
@pytest.mark.parametrize("size", [32, 64])
def test_deep_unary_chain(check_kernel, rand, size):
    a, b, c = (rand(size, size) for _ in range(3))
    value = a.float().abs().tanh().tanh()
    value = (value + b.float()).tanh().abs()
    value = torch.relu(value + c.float())
    expected = torch.nn.functional.silu(value).abs().tanh().abs().tanh().tanh()
    check_kernel(make_deep_unary_chain(size), (a, b, c), expected, rtol=0.02, atol=0.01)
