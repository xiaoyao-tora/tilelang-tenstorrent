"""Check loop completion and every output tile on TTNN."""

import pytest
import torch
from tilelang.tenstorrent import language as T

from testing.python.tenstorrent._support.loop_cases import LOOP_CASES, loop_case
from testing.python.tenstorrent.hardware.report import check_close
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device


def _check_outputs(ttnn_module, tt_device, tt_arch, program, inputs, expected):
    kernel = compile_kernel(program, tt_arch)
    sources = [to_device(ttnn_module, value, tt_device) for value in inputs]
    outputs = [to_device(ttnn_module, torch.full_like(value, float("nan")), tt_device) for value in expected]
    result = kernel(*sources, *outputs)
    ttnn_module.synchronize_device(tt_device)
    results = (result,) if len(outputs) == 1 else result
    for output, actual, reference in zip(outputs, results, expected, strict=True):
        assert actual is output
        check_close(from_device(ttnn_module, output), reference, rtol=0, atol=0)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("case", LOOP_CASES)
def test_loop_results(ttnn_module, tt_device, tt_arch, case):
    _check_outputs(ttnn_module, tt_device, tt_arch, *loop_case(case))


def _indexed_loop(schedule, start):
    def iterations():
        if schedule == "serial":
            return T.serial(start, start + 5)
        return T.Pipelined(start, start + 5, num_stages=3)

    @T.prim_func
    def program(A: T.Tensor((32, 96), "float32"), B: T.Tensor((96, 32), "float32"), C: T.Tensor((160, 32), "float32")):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 32), "float32")
            b = T.alloc_shared((32, 32), "float32")
            c = T.alloc_shared((32, 32), "float32")
            for k in iterations():
                col = (2 - k) % 3 * 32
                row = ((k - 2) // 3 + 1) * 32
                out = (k - start) * 32
                T.copy(A[:, col : col + 32], a)
                T.copy(B[row : row + 32, :], b)
                for i, j in T.Tiles(c):
                    c[i, j] = a[i, j] + b[i, j] + T.Cast("float32", k)
                T.copy(c, C[out : out + 32, :])

    # Encode the two page IDs at different scales so a wrong row cannot
    # cancel a wrong column or a shifted induction variable.
    tile = torch.arange(1024, dtype=torch.float32).reshape(32, 32) % 13
    a = [tile + 1024 * (page + 1) for page in range(3)]
    b = [3 * tile.T + 64 * (page + 1) for page in range(3)]
    expected = torch.cat([a[(2 - k) % 3] + b[(k - 2) // 3 + 1] + k for k in range(start, start + 5)])
    return program, (torch.cat(a, dim=1), torch.cat(b)), (expected,)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("schedule,start", [("serial", 1), ("pipelined", -1)])
def test_signed_page_indices_and_loop_scalar(ttnn_module, tt_device, tt_arch, schedule, start):
    _check_outputs(ttnn_module, tt_device, tt_arch, *_indexed_loop(schedule, start))
