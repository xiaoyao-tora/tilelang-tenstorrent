"""Run one GEMM twice with a reused output and check deterministic completion."""

import torch

from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device


def run_twice(ttnn, device, arch, program, a, b, *extra):
    kernel = compile_kernel(program, arch)
    inputs = [to_device(ttnn, x, device) for x in (a, b, *extra)]
    out = to_device(ttnn, torch.full((a.shape[0], b.shape[1]), float("nan"), dtype=a.dtype), device)
    kernel(*inputs, out)
    first = from_device(ttnn, out).clone()
    kernel(*inputs, out)
    actual = from_device(ttnn, out)
    assert actual.dtype == torch.bfloat16 and actual.shape == (a.shape[0], b.shape[1])
    assert torch.isfinite(actual).all() and torch.equal(actual, first)
    return actual.float()
