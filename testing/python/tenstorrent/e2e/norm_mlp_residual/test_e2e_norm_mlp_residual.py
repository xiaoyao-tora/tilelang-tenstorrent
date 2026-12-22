import pytest
import torch

from testing.python.tenstorrent.e2e.norm_mlp_residual.kernel import make_norm_mlp_residual


@pytest.mark.timeout(120)
@pytest.mark.parametrize("size, epsilon", [(32, 1e-5), (64, 1e-5)])
def test_norm_mlp_residual(check_kernel, rand, size, epsilon):
    x, residual = rand(size, size), rand(size, size)
    w_fc, w_proj = (rand(size, size, low=-0.125, high=0.125) for _ in range(2))
    normalized = torch.nn.functional.rms_norm(x.float(), (size,), eps=epsilon)
    expected = torch.relu(normalized @ w_fc.float()).square() @ w_proj.float() + residual.float()
    program = make_norm_mlp_residual(size, epsilon=epsilon)
    check_kernel(program, (x, residual, w_fc, w_proj), expected, rtol=0.02, atol=0.04)
