import pytest
import torch

from testing.python.tenstorrent.e2e.linear_all_reduce.kernel import make_linear_all_reduce
from testing.python.tenstorrent.hardware.utils import torch_dtype


@pytest.mark.timeout(120)
@pytest.mark.parametrize("cores, m, n, k", [(2, 32, 32, 32), (4, 32, 32, 64)])
@pytest.mark.parametrize("dtype, rtol, atol", [("float32", 0.005, 0.005), ("bfloat16", 0.02, 0.025)])
def test_linear_all_reduce(check_kernel, rand, cores, m, n, k, dtype, rtol, atol):
    a = rand(cores, m, k, dtype=torch_dtype(dtype))
    b = rand(cores, k, n, dtype=a.dtype)
    full_a = torch.cat(a.unbind(), dim=1)
    full_b = torch.cat(b.unbind(), dim=0)
    expected = (full_a.float() @ full_b.float()).expand(cores, -1, -1)
    program = make_linear_all_reduce(cores, m, n, k, dtype)
    check_kernel(program, (a, b), expected, rtol=rtol, atol=atol, output_dtype=a.dtype)
