"""Exact BF16 examples for overwrites and updates of shared GEMM outputs."""

import pytest
import torch

from tilelang.tenstorrent import language as T
from testing.python.tenstorrent.hardware.kernels import make_shared_gemm
from testing.python.tenstorrent.hardware.report import check_close
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device


def make_staged_shared_gemm(stages, clear):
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
    kernel = compile_kernel(make_staged_shared_gemm(stages, clear), tt_arch)
    for _ in range(2):
        result = from_device(ttnn_module, kernel(*inputs))
        torch.testing.assert_close(result, torch.full_like(result, expected), atol=0, rtol=0)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("zero_product", [True, False], ids=["zero", "nonzero"])
def test_shared_gemm_accumulates_input(ttnn_module, tt_device, tt_arch, zero_product):
    # Exactly representable values distinguish a missing bias from a duplicated one.
    lhs = torch.eye(32, dtype=torch.bfloat16)
    if zero_product:
        lhs.zero_()
    rhs = torch.arange(32).repeat(32, 1).to(torch.bfloat16)
    bias = (torch.arange(32) + 1).repeat(32, 1).T.contiguous().to(torch.bfloat16)
    inputs = [to_device(ttnn_module, x, tt_device) for x in (lhs, rhs, bias)]
    kernel = compile_kernel(make_shared_gemm(), tt_arch)
    result = from_device(ttnn_module, kernel(*inputs))
    expected = bias.float() + lhs.float() @ rhs.float()
    check_close(result.float(), expected, rtol=0, atol=0)
