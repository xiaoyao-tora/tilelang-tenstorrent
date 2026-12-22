"""Run independent multi-core collective programs on TTNN."""

import pytest
import torch

from testing.python.tenstorrent._support.collective_cases import COLLECTIVE_CASES, collective_tensors, make_collective
from testing.python.tenstorrent.hardware.report import check_close
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device


@pytest.mark.timeout(120)
@pytest.mark.parametrize("case", COLLECTIVE_CASES)
def test_collective_results_on_every_core(ttnn_module, tt_device, tt_arch, case):
    options = COLLECTIVE_CASES[case]
    inputs, expected = collective_tensors(**options)
    kernel = compile_kernel(make_collective(**options), tt_arch)
    source = to_device(ttnn_module, inputs, tt_device)
    output = to_device(ttnn_module, torch.full_like(expected, float("nan")), tt_device)
    result = kernel(source, output)
    assert result is output
    ttnn_module.synchronize_device(tt_device)
    check_close(from_device(ttnn_module, output), expected, rtol=0, atol=0, seed=19)
