import pytest
import torch

from testing.python.tenstorrent.e2e.max_min_fusion.kernel import make_max_min_fusion


@pytest.mark.timeout(120)
@pytest.mark.parametrize("size", [32, 64])
def test_max_min_fusion(check_kernel, rand, size):
    a, b = rand(size, size), rand(size, size)
    expected = torch.maximum(a, b).float() + torch.minimum(a, b).float()
    check_kernel(make_max_min_fusion(size), (a, b), expected, rtol=torch.finfo(torch.bfloat16).eps, atol=0)
