"""Use non-neutral TTNN padding to expose reader and page indexing bugs."""

import pytest
import torch

from testing.python.tenstorrent._support.tile_tails import tail_add, tail_gemm, tail_reduce
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device


@pytest.mark.timeout(120)
@pytest.mark.parametrize("kind", ["add", "sum", "max", "gemm"])
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_boundary_pages(ttnn_module, tt_device, tt_arch, kind, dtype):
    ttnn = ttnn_module
    shape = (33, 45)
    data = -(torch.arange(33 * 45).reshape(shape) % 3 + 1).to(getattr(torch, dtype))
    inputs = [data]
    if kind == "add":
        program = tail_add(shape, dtype)
        inputs.append(data.flip(0))
        expected = data + inputs[1]
    elif kind == "gemm":
        program = tail_gemm(33, 37, 45, dtype)
        inputs.append((torch.arange(45 * 37).reshape(45, 37) % 2).to(data.dtype))
        expected = (data.float() @ inputs[1].float()).to(data.dtype)
    else:
        axis = int(kind == "max")
        program = tail_reduce(shape, dtype, kind, axis, keepdims=bool(axis))
        expected = torch.amax(data, 1, keepdim=True) if axis else data.sum(0)
    kernel = compile_kernel(program, tt_arch)
    tensors = [ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=tt_device, pad_value=19.0) for x in inputs]
    result = kernel(*tensors)
    ttnn.synchronize_device(tt_device)
    torch.testing.assert_close(from_device(ttnn, result), expected, rtol=0, atol=0)
