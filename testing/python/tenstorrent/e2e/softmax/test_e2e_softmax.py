import pytest

from testing.python.tenstorrent.e2e.softmax.kernel import make_softmax


@pytest.mark.timeout(120)
@pytest.mark.parametrize("rows, cols", [(32, 32), (64, 64)])
def test_softmax(check_kernel, rand, rows, cols):
    x = rand(rows, cols, low=-3, high=3)
    check_kernel(make_softmax(rows, cols), (x,), x.float().softmax(-1), rtol=0.02, atol=0.002)
