import pytest
import torch

from testing.python.tenstorrent.e2e.transpose_copy.kernel import make_transpose_copy
from testing.python.tenstorrent.hardware.utils import torch_dtype


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "rows, cols, block_cols, dtype, rtol",
    [
        (64, 96, 96, "bfloat16", torch.finfo(torch.bfloat16).eps),
        (64, 96, 96, "float32", 0),
        (64, 96, 32, "float32", 0),
    ],
)
def test_transpose_copy(check_kernel, rand, rows, cols, block_cols, dtype, rtol):
    x = rand(rows, cols, dtype=torch_dtype(dtype))
    program = make_transpose_copy(rows, cols, block_cols=block_cols, dtype=dtype)
    check_kernel(program, (x,), x.float().T + 1, rtol=rtol, atol=0, output_dtype=x.dtype)
