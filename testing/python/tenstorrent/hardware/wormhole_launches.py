"""Prepare Wormhole launches and references outside the benchmark timer."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch

from testing.python.tenstorrent._support import wormhole_programs as wh
from testing.python.tenstorrent.hardware import utils
from testing.python.tenstorrent.hardware.report import check_close


@dataclass
class Launch:
    name: str
    call: Callable[[], object]
    output: object
    expected: torch.Tensor
    seed: int
    rtol: float
    atol: float

    def check(self, ttnn):
        result = self.call()
        assert result is self.output
        return self.check_output(ttnn)

    def check_output(self, ttnn):
        actual = utils.from_device(ttnn, self.output)
        check_close(actual, self.expected, seed=self.seed, rtol=self.rtol, atol=self.atol)
        return actual


def _output(ttnn, device, expected):
    # An unwritten element must fail even when its reference happens to be zero.
    return utils.to_device(ttnn, torch.full(expected.shape, float("nan"), dtype=expected.dtype), device)


def transpose_launches(ttnn, device, rows, cols):
    # Keep each coordinate unique and exercise the low bits of the FP32 mantissa.
    indices = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
    host = indices + 0.5 * torch.rand((rows, cols), generator=torch.Generator().manual_seed(0), dtype=torch.float32)
    source = utils.to_device(ttnn, host, device)
    for name, program, expected in (("transpose", wh.transpose_fp32, host.T), ("copy", wh.copy_fp32, host)):
        kernel = utils.compile_kernel(program(rows, cols), "wormhole_b0")
        output = _output(ttnn, device, expected)
        yield Launch(name, partial(kernel, source, output), output, expected, seed=0, rtol=0, atol=0)


def _operands(m, n, k, *, fp32):
    generator = torch.Generator().manual_seed(31 if fp32 else 29)
    a = torch.rand((m, k), generator=generator, dtype=torch.float32) - 0.5
    b = torch.rand((k, n), generator=generator, dtype=torch.float32) - 0.5
    return (a, b) if fp32 else (a.bfloat16(), b.bfloat16())


def gemm_launch(ttnn, device, m, n, k, *, fp32, fragment=False, cores=1):
    host_a, host_b = _operands(cores * m, n, k, fp32=fp32)
    product = host_a.float() @ host_b.float()
    if fp32:
        program = wh.gemm_fp32_kernel(m, n, k, fragment=fragment, cores=cores)
        expected = 0.5 * product if fragment else product
        # Wormhole uses reduced precision for matrix products of FP32 inputs.
        seed, rtol, atol = 31, 5e-3, (1e-2 if fragment else 5e-3)
    else:
        program = wh.gemm_kernel(m, n, k)
        expected = product.bfloat16()
        seed, rtol, atol = 29, 0.02, 0.012
    a, b = (utils.to_device(ttnn, t, device) for t in (host_a, host_b))
    output = _output(ttnn, device, expected)
    kernel = utils.compile_kernel(program, "wormhole_b0")
    return Launch("gemm", partial(kernel, a, b, output), output, expected, seed, rtol, atol)


def epilogue_launches(ttnn, device, m, n, k, column_bias):
    host_a, host_b = _operands(m, n, k, fp32=False)
    columns = torch.arange(n, dtype=torch.float32)[None, :] / n - 0.5
    if column_bias:
        host_bias = columns.bfloat16()
        packed_bias = host_bias.expand(wh.TILE, n).contiguous()
    else:
        host_bias = (columns + torch.arange(m, dtype=torch.float32)[:, None] / (2 * m)).bfloat16()
        packed_bias = host_bias

    product = host_a.float() @ host_b.float()
    expected_fused = (0.5 * product + host_bias.float()).bfloat16()
    # The separate GEMM stores a BF16 intermediate before scaling.
    expected_staged = (0.5 * product.bfloat16().float() + host_bias.float()).bfloat16()
    a, b, bias = (utils.to_device(ttnn, t, device) for t in (host_a, host_b, packed_bias))
    fused_output = _output(ttnn, device, expected_fused)
    fused = utils.compile_kernel(wh.fused_kernel(m, n, k, column_bias), "wormhole_b0")
    yield Launch("fused", partial(fused, a, b, bias, fused_output), fused_output, expected_fused, seed=29, rtol=0.02, atol=0.012)

    intermediate = _output(ttnn, device, expected_staged)
    staged_output = _output(ttnn, device, expected_staged)
    gemm = utils.compile_kernel(wh.gemm_kernel(m, n, k), "wormhole_b0")
    scale_bias = utils.compile_kernel(wh.scale_bias_kernel(m, n, column_bias), "wormhole_b0")

    def staged():
        gemm(a, b, intermediate)
        return scale_bias(intermediate, bias, staged_output)

    yield Launch("staged", staged, staged_output, expected_staged, seed=29, rtol=0.02, atol=0.012)
