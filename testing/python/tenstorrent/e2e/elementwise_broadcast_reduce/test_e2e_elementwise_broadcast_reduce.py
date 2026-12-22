import pytest

from testing.python.tenstorrent.e2e.elementwise_broadcast_reduce.kernel import make_elementwise_broadcast_reduce


@pytest.mark.timeout(120)
@pytest.mark.parametrize("rows, cols", [(32, 32), (64, 64)])
def test_elementwise_broadcast_reduce(check_kernel, rand, rows, cols):
    # Keep both radicands positive, including after BF16 rounding.
    a = rand(rows, cols, low=0.875, high=1.125)
    b = rand(rows, 32, low=-0.2, high=0.2)
    c = rand(32, cols, low=-0.2, high=0.2)
    d = rand(32, 32, low=-0.2, high=0.2)
    # Make each broadcast large enough to detect a missing term after reduction.
    b[0, 0], c[0, 0], d[0, 0] = 0.375, 0.4375, 0.3125
    squares = b[:, :1].float().square() + c[:1, :].float().square() + d[:1, :1].float().square()
    y = (a.float().square() + squares).sqrt().sum(dim=1, keepdim=True).expand(rows, 32)
    z = (a.float().square() - squares).sqrt().sum(dim=0, keepdim=True).expand(32, cols)
    check_kernel(make_elementwise_broadcast_reduce(rows, cols), (a, b, c, d), (y, z), rtol=0.02, atol=0.08)
