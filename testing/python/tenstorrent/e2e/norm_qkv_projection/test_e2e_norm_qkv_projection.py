import pytest
import torch

from testing.python.tenstorrent.e2e.norm_qkv_projection.kernel import make_norm_qkv_projection


@pytest.mark.timeout(120)
@pytest.mark.parametrize("size, epsilon", [(32, 1e-5), (64, 1e-5)])
def test_norm_qkv_projection(check_kernel, rand, size, epsilon):
    x = rand(size, size)
    weights = [rand(size, size, low=-0.125, high=0.125) for _ in range(3)]
    normalized = torch.nn.functional.rms_norm(x.float(), (size,), eps=epsilon)
    expected = tuple(normalized @ weight.float() for weight in weights)
    program = make_norm_qkv_projection(size, epsilon=epsilon)
    check_kernel(program, (x, *weights), expected, rtol=0.02, atol=0.025)
