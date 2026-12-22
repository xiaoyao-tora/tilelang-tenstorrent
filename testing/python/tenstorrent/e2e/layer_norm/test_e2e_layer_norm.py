import pytest
import torch

from testing.python.tenstorrent.e2e.layer_norm.kernel import make_layer_norm


@pytest.mark.timeout(120)
@pytest.mark.parametrize("rows, hidden, core_rows, epsilon", [(32, 32, 1, 1e-5), (64, 64, 2, 1e-5)])
def test_layer_norm(check_kernel, rand, rows, hidden, core_rows, epsilon):
    x = rand(rows, hidden)
    weight = rand(rows // core_rows, hidden, low=0.5, high=1.5)
    bias = rand(rows // core_rows, hidden)
    normalized = torch.nn.functional.layer_norm(x.float(), (hidden,), eps=epsilon)
    expected = normalized * weight.float().repeat(core_rows, 1) + bias.float().repeat(core_rows, 1)
    program = make_layer_norm(rows, hidden, core_rows=core_rows, epsilon=epsilon)
    check_kernel(program, (x, weight, bias), expected, rtol=0.01, atol=0.002)
