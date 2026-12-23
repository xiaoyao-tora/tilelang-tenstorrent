from __future__ import annotations

import pytest
import torch

from testing.python.tenstorrent.hardware.kernels import make_add
from testing.python.tenstorrent.hardware.report import check_close
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device


@pytest.mark.timeout(180)
@pytest.mark.parametrize("output_count", [1, 2], ids=["reuse", "alternate"])
def test_repeated_launch_reuses_compiled_kernel_without_stale_results(ttnn_module, tt_device, tt_arch, output_count):
    kernel = compile_kernel(make_add("float32"), tt_arch)
    outputs = [to_device(ttnn_module, torch.zeros((32, 32), dtype=torch.float32), tt_device) for _ in range(output_count)]
    addresses = [output.buffer_address() for output in outputs]
    assert len(set(addresses)) == output_count

    for iteration in range(4):
        # Vary both inputs so a stale input or an old result in either slot is observable.
        left, right = iteration + 1, 10 + 2 * iteration
        lhs = to_device(ttnn_module, torch.full((32, 32), left, dtype=torch.float32), tt_device)
        rhs = to_device(ttnn_module, torch.full((32, 32), right, dtype=torch.float32), tt_device)
        slot = iteration % output_count
        output = outputs[slot]
        context = f"launch {iteration + 1}, output {slot} at {addresses[slot]}, expected {left} + {right} = {left + right}"
        result = kernel(lhs, rhs, output)
        assert result is output, context
        assert result.buffer_address() == addresses[slot], context
        actual = from_device(ttnn_module, result).float()
        check_close(
            actual,
            torch.full((32, 32), left + right, dtype=torch.float32),
            rtol=0,
            atol=0,
            msg=lambda msg, context=context: f"{context}\n{msg}",
        )
