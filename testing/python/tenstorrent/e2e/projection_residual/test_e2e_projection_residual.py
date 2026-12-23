import pytest

from testing.python.tenstorrent.e2e.projection_residual.kernel import make_projection_residual


@pytest.mark.timeout(120)
@pytest.mark.parametrize("size", [32, 64])
def test_projection_residual(check_kernel, rand, size):
    attention, weight, residual = (rand(size, size) for _ in range(3))
    expected = attention.float() @ weight.float() + residual.float()
    check_kernel(make_projection_residual(size), (attention, weight, residual), expected, rtol=0.02, atol=0.025)
