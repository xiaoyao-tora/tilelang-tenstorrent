"""Run one GEMM twice with a reused output and check deterministic completion."""

import torch

from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device


def run_twice(ttnn, device, arch, program, a, b, *extra):
    kernel = compile_kernel(program, arch)
    inputs = [to_device(ttnn, x, device) for x in (a, b, *extra)]
    poison = torch.full((a.shape[0], b.shape[1]), float("nan"), dtype=a.dtype)
    out = to_device(ttnn, poison, device)
    kernel(*inputs, out)
    first = from_device(ttnn, out).clone()
    # Reuse the allocation, but make skipped or partial writes observable.
    host = ttnn.from_torch(poison, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    ttnn.copy_host_to_device_tensor(host, out)
    kernel(*inputs, out)
    actual = from_device(ttnn, out)
    assert actual.dtype == torch.bfloat16 and actual.shape == (a.shape[0], b.shape[1])
    assert torch.isfinite(actual).all(), "second launch did not produce a finite result for every output"
    assert torch.equal(actual, first)
    return actual.float()
