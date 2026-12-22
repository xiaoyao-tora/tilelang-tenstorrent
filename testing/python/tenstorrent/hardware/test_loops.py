"""Check loop completion and every output tile on TTNN."""

import pytest
import torch

from testing.python.tenstorrent._support.loop_cases import LOOP_CASES, loop_case
from testing.python.tenstorrent.hardware.report import check_close
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device


@pytest.mark.timeout(120)
@pytest.mark.parametrize("case", LOOP_CASES)
def test_loop_results(ttnn_module, tt_device, tt_arch, case):
    program, inputs, expected = loop_case(case)
    kernel = compile_kernel(program, tt_arch)
    sources = [to_device(ttnn_module, value, tt_device) for value in inputs]
    outputs = [to_device(ttnn_module, torch.full_like(value, float("nan")), tt_device) for value in expected]
    result = kernel(*sources, *outputs)
    ttnn_module.synchronize_device(tt_device)
    results = (result,) if len(outputs) == 1 else result
    for output, actual, reference in zip(outputs, results, expected, strict=True):
        assert actual is output
        check_close(from_device(ttnn_module, output), reference, rtol=0, atol=0)
