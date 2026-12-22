import pytest
import torch

from testing.python.tenstorrent.e2e.linear_all_gather.kernel import make_linear_all_gather
from testing.python.tenstorrent.hardware.utils import torch_dtype


@pytest.mark.timeout(120)
@pytest.mark.parametrize("cores, m, n, k", [(2, 32, 32, 32), (4, 32, 32, 64)])
@pytest.mark.parametrize("dtype, rtol, atol", [("float32", 0.005, 0.005), ("bfloat16", 0.02, 0.025)])
def test_linear_all_gather(check_kernel, rand, cores, m, n, k, dtype, rtol, atol):
    x = rand(m, k, dtype=torch_dtype(dtype))
    weights = rand(cores, k, n, dtype=x.dtype)
    full_weight = torch.cat(weights.unbind(), dim=1)
    expected = (x.float() @ full_weight.float()).expand(cores, -1, -1)
    program = make_linear_all_gather(cores, m, n, k, dtype)
    check_kernel(program, (x.repeat(cores, 1, 1), weights), expected, rtol=rtol, atol=atol, output_dtype=x.dtype)
