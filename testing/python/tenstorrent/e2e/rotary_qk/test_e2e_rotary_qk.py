import pytest

from testing.python.tenstorrent.e2e.rotary_qk.kernel import make_rotary_qk


@pytest.mark.timeout(120)
@pytest.mark.parametrize("rows, hidden", [(32, 32), (64, 64)])
def test_rotary_qk(check_kernel, rand, rows, hidden):
    q, k = rand(rows, hidden), rand(rows, hidden)
    cos = rand(rows, hidden, low=-1, high=1)
    # The shared workload implements only the cosine products of a rotary transform.
    expected = (q.float() * cos.float(), k.float() * cos.float())
    check_kernel(make_rotary_qk(rows, hidden), (q, k, cos), expected, rtol=0.01, atol=0.0001)
