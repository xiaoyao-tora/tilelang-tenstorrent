"""Check direct transfers, orthogonal multicast and generated BF16 FlashAttention on TTNN."""

import math

import pytest
import torch

from testing.python.tenstorrent._support.multicore_cases import COMMUNICATION_CASES, FLASH, multicore_case
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device


@pytest.mark.timeout(180)
@pytest.mark.parametrize("name", (*COMMUNICATION_CASES, FLASH))
def test_multicore_results(request, ttnn_module, tt_device, tt_arch, name):
    case = multicore_case(name)
    dtype = case.inputs[0].dtype
    request.node.user_properties.extend(
        [
            ("seed", case.seed),
            ("timeout_seconds", 180),
            ("rounds", case.rounds),
            ("input_shapes", [list(t.shape) for t in case.inputs]),
            ("output_shape", list(case.expected.shape)),
            ("dtype", str(dtype)),
            ("rtol", case.rtol),
            ("atol", case.atol),
        ]
    )
    kernel = compile_kernel(case.program, tt_arch)
    inputs = [to_device(ttnn_module, tensor, tt_device) for tensor in case.inputs]
    output = to_device(ttnn_module, torch.full_like(case.expected, float("nan"), dtype=dtype), tt_device)
    result = kernel(*inputs, output)
    assert result is output
    ttnn_module.synchronize_device(tt_device)
    actual = from_device(ttnn_module, output)
    assert actual.dtype == dtype and actual.shape == case.expected.shape
    error = (actual.float() - case.expected).abs()
    peak, mean = error.max().item(), error.mean().item()
    request.node.user_properties.extend(
        [("max_abs_err", peak if math.isfinite(peak) else None), ("mean_abs_err", mean if math.isfinite(mean) else None)]
    )
    case.check(actual)
