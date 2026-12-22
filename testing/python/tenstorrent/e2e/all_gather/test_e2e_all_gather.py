import pytest
import torch

from testing.python.tenstorrent.e2e.all_gather.kernel import make_all_gather
from testing.python.tenstorrent.hardware.utils import torch_dtype


@pytest.mark.timeout(120)
@pytest.mark.parametrize("cores, rows, cols", [(2, 32, 32), (4, 32, 32), (2, 64, 32), (4, 32, 64)])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_all_gather(check_kernel, rand, cores, rows, cols, dtype):
    shards = rand(cores, rows, cols, dtype=torch_dtype(dtype))
    expected = torch.cat(shards.unbind(), dim=1).expand(cores, -1, -1)
    program = make_all_gather(cores, rows, cols, dtype)
    check_kernel(program, (shards,), expected, rtol=0, atol=0, output_dtype=shards.dtype)
