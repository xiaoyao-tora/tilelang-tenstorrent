"""Check masks and integer values independently of floating tolerances."""

import pytest
import torch

from testing.python.tenstorrent._support.numeric import compare_program
from testing.python.tenstorrent.hardware.kernels import make_add
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device


@pytest.mark.timeout(120)
@pytest.mark.parametrize("dtype", ["int32", "uint32", "uint16", "bfloat16", "float32"])
@pytest.mark.parametrize("preallocated", [False, True])
def test_numeric_tiles(ttnn_module, tt_device, tt_arch, dtype, preallocated):
    ttnn = ttnn_module
    floating = dtype in ("float32", "bfloat16")
    program = compare_program(dtype, "gt") if floating else make_add(dtype)
    kernel = compile_kernel(program, tt_arch)
    x = torch.arange(1024).reshape(32, 32) % 13
    if floating or dtype == "int32":
        x -= 6
    y = x.T.contiguous()
    expected = x > y if floating else x + y

    def upload(tensor):
        return ttnn.from_torch(
            tensor.to(getattr(torch, dtype)),
            dtype=getattr(ttnn, dtype),
            layout=ttnn.TILE_LAYOUT,
            device=tt_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    args = [upload(x), upload(y)]
    if preallocated:
        args.append(upload(torch.zeros_like(x)))
    result = kernel(*args)
    if preallocated:
        assert result is args[-1]
    assert result.dtype == getattr(ttnn, dtype)
    assert torch.equal(from_device(ttnn, result).double(), expected.double())
