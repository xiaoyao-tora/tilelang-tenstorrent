"""Exact BF16 examples for overwrites and updates of shared GEMM outputs."""

import pytest
import torch

from tilelang.tenstorrent import language as T
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device


def make_shared_gemm(stages, clear):
    k = stages * 32
    panel = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.prim_func
    def main(A: T.Tensor((32, k), "bfloat16"), B: T.Tensor((k, 32), "bfloat16"), C: T.Tensor((32, 32), "bfloat16")):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 32), "bfloat16", annotations=panel)
            b = T.alloc_shared((32, 32), "bfloat16", annotations=panel)
            c = T.alloc_shared((32, 32), "bfloat16", annotations=panel)
            if not clear:
                T.fill(c, 1)
            for stage in T.serial(stages):
                T.copy(A[:, stage * 32 : (stage + 1) * 32], a)
                T.copy(B[stage * 32 : (stage + 1) * 32, :], b)
                T.gemm(a, b, c, clear_accum=clear)
            T.copy(c, C)

    return main


@pytest.mark.timeout(120)
@pytest.mark.parametrize("stages,clear,expected", [(1, True, 2), (1, False, 3), (2, False, 6)])
def test_shared_gemm_accumulation(ttnn_module, tt_device, tt_arch, stages, clear, expected):
    # Each panel has a single nonzero outer product. The updates add 2 then 3.
    a = torch.zeros((32, stages * 32), dtype=torch.bfloat16)
    b = torch.zeros((stages * 32, 32), dtype=torch.bfloat16)
    a[:, ::32] = 1
    b[0, :] = 2
    if stages == 2:
        b[32, :] = 3
    inputs = [to_device(ttnn_module, tensor, tt_device) for tensor in (a, b)]
    kernel = compile_kernel(make_shared_gemm(stages, clear), tt_arch)
    for _ in range(2):
        result = from_device(ttnn_module, kernel(*inputs))
        torch.testing.assert_close(result, torch.full_like(result, expected), atol=0, rtol=0)
