"""Observe TT-Metal cache growth separately from TileLang compilation reuse."""

import pytest
import torch

from testing.python.tenstorrent.hardware.kernels import make_add
from testing.python.tenstorrent.hardware.report import check_close
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device


@pytest.mark.timeout(120)
def test_program_cache_on_new_tensor_addresses(ttnn_module, tt_device, tt_arch, request):
    # A unique kernel symbol keeps this measurement independent of the other
    # Add tests without clearing programs already resident on the device.
    kernels = [
        compile_kernel(make_add(dtype).with_attr("global_symbol", "program_cache_add"), tt_arch) for dtype in ("float32", "bfloat16")
    ]
    tt_device.enable_program_cache()
    batches = []
    for i, dtype in enumerate((torch.float32, torch.float32, torch.bfloat16, torch.bfloat16)):
        tensors = [torch.full((32, 32), value, dtype=dtype) for value in (i, 3 * i + 1, float("nan"))]
        batches.append([to_device(ttnn_module, value, tt_device) for value in tensors])
    ttnn_module.synchronize_device(tt_device)
    sizes = [tt_device.num_program_cache_entries()]
    for i, (a, b, c) in enumerate(batches):
        assert kernels[i // 2](a, b, c) is c
        ttnn_module.synchronize_device(tt_device)
        sizes.append(tt_device.num_program_cache_entries())
    for i, (_, _, c) in enumerate(batches):
        check_close(
            from_device(ttnn_module, c), torch.full((32, 32), 4 * i + 1, dtype=torch.float32 if i < 2 else torch.bfloat16), rtol=0, atol=0
        )
    request.node.user_properties.append(("program_cache_entries", sizes))
    assert sizes[1] > sizes[0] and sizes[3] > sizes[2]
    assert sizes[2] == sizes[1] and sizes[4] == sizes[3]
