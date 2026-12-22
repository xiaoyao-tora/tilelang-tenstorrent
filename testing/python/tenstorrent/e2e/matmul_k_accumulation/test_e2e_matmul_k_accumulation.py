import pytest

from testing.python.tenstorrent.e2e.matmul_k_accumulation.kernel import make_matmul_k_accumulation


@pytest.mark.timeout(120)
@pytest.mark.parametrize("blocks, num_stages", [(2, 2), (4, 2)])
def test_matmul_k_accumulation(check_kernel, rand, blocks, num_stages):
    a, b = rand(32, blocks * 32), rand(blocks * 32, 32)
    program = make_matmul_k_accumulation(blocks, num_stages=num_stages)
    check_kernel(program, (a, b), a.float() @ b.float(), rtol=0.02, atol=0.035)
