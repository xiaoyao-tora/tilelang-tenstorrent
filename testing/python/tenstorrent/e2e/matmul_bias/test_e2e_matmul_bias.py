import pytest

from testing.python.tenstorrent.e2e.matmul_bias.kernel import make_matmul_bias


@pytest.mark.timeout(120)
@pytest.mark.parametrize("size", [32, 64])
def test_matmul_bias(check_kernel, rand, size):
    a, b, bias = (rand(size, size) for _ in range(3))
    expected = a.float() @ b.float() + bias.float()
    check_kernel(make_matmul_bias(size), (a, b, bias), expected, rtol=0.02, atol=0.025)
