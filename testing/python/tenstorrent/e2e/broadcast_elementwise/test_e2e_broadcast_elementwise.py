import pytest

from testing.python.tenstorrent.e2e.broadcast_elementwise.kernel import make_broadcast_elementwise


@pytest.mark.timeout(120)
@pytest.mark.parametrize("rows, cols", [(32, 32), (64, 64)])
def test_broadcast_elementwise(check_kernel, rand, rows, cols):
    a, b = rand(rows, cols), rand(rows, cols)
    c = rand(32, cols)
    expected = a.float() * b.float() + c[:1, :].float()
    check_kernel(make_broadcast_elementwise(rows, cols), (a, b, c), expected, rtol=0.01, atol=0.003)
