import pytest
import torch

from testing.python.tenstorrent.e2e.flash_attention.kernel import make_flash_attention


@pytest.mark.timeout(120)
@pytest.mark.parametrize("batch, heads, seq_q, seq_kv, head_dim, core_q", [(1, 1, 64, 64, 32, 2)])
def test_flash_attention(check_kernel, rand, batch, heads, seq_q, seq_kv, head_dim, core_q):
    q = rand(batch, heads, seq_q, head_dim, low=-1, high=1)
    k, v = (rand(batch, heads, seq_kv, head_dim, low=-1, high=1) for _ in range(2))
    program = make_flash_attention(
        batch=batch,
        heads=heads,
        seq_q=seq_q,
        seq_kv=seq_kv,
        head_dim=head_dim,
        core_q=core_q,
        core_bh=1,
        block_q=32,
        block_kv=32,
        accum_dtype="bfloat16",
    )
    expected = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())
    check_kernel(program, (q, k, v), expected, rtol=0.05, atol=0.01)
