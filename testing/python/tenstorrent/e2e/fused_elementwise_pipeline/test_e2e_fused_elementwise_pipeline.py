import pytest

from testing.python.tenstorrent.e2e.fused_elementwise_pipeline.kernel import make_fused_elementwise_pipeline


@pytest.mark.timeout(120)
@pytest.mark.parametrize("blocks, num_stages", [(2, 2), (4, 2)])
def test_fused_elementwise_pipeline(check_kernel, rand, blocks, num_stages):
    x = rand(blocks, 32, 32, low=-2, high=2)
    expected = (x.float().square() + 1).sqrt().log1p().tanh().clamp(-0.75, 0.75)
    program = make_fused_elementwise_pipeline(blocks, num_stages=num_stages)
    check_kernel(program, (x,), expected, rtol=0.01, atol=0.005)
