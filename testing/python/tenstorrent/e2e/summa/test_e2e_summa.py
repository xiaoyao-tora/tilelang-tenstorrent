import pytest

from testing.python.tenstorrent.e2e.summa.kernel import make_summa


@pytest.mark.timeout(120)
@pytest.mark.parametrize("core_m, core_n, k_stages, block", [(2, 2, 2, 32)])
def test_summa(check_kernel, rand, core_m, core_n, k_stages, block):
    a = rand(core_m * block, k_stages * block)
    b = rand(k_stages * block, core_n * block)
    program = make_summa(
        core_m=core_m,
        core_n=core_n,
        k_stages=k_stages,
        block_m=block,
        block_n=block,
        block_k=block,
        accum_dtype="bfloat16",
    )
    check_kernel(program, (a, b), a.float() @ b.float(), rtol=0.02, atol=0.025)
