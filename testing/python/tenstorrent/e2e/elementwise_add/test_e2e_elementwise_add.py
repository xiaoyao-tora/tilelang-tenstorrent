import pytest
import torch

from testing.python.tenstorrent.e2e.elementwise_add.kernel import make_elementwise_add
from testing.python.tenstorrent.hardware.utils import torch_dtype


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "rows, cols, core_rows, dtype, rtol, atol",
    [
        (64, 64, 2, "bfloat16", torch.finfo(torch.bfloat16).eps, 0),
        (64, 64, 2, "float32", 0, 5e-4),
    ],
)
def test_elementwise_add(check_kernel, rand, rows, cols, core_rows, dtype, rtol, atol):
    a, b = (rand(rows, cols, dtype=torch_dtype(dtype)) for _ in range(2))
    program = make_elementwise_add(rows, cols, core_rows=core_rows, dtype=dtype)
    check_kernel(program, (a, b), a.float() + b.float(), rtol=rtol, atol=atol, output_dtype=a.dtype)
