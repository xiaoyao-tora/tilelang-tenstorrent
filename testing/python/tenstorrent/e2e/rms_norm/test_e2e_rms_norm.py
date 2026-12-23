import pytest
import torch

from testing.python.tenstorrent.e2e.rms_norm.kernel import make_rms_norm


@pytest.mark.timeout(120)
@pytest.mark.parametrize("rows, hidden, epsilon", [(32, 32, 1e-5), (64, 64, 1e-5)])
def test_rms_norm(check_kernel, rand, rows, hidden, epsilon):
    x = rand(rows, hidden)
    weight = rand(rows, hidden, low=0.5, high=1.5)
    expected = torch.nn.functional.rms_norm(x.float(), (hidden,), eps=epsilon) * weight.float()
    program = make_rms_norm(rows, hidden, epsilon=epsilon)
    check_kernel(program, (x, weight), expected, rtol=0.01, atol=0.002)
