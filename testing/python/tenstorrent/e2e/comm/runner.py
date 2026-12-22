"""Compile a PrimFunc, run it through TTNN and check each returned tensor."""

import torch

from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device


def run_and_check(ttnn, device, arch, program, inputs, expected, *, rtol, atol, output_dtype=torch.bfloat16):
    kernel = compile_kernel(program, arch)
    device_inputs = [to_device(ttnn, tensor, device) for tensor in inputs]
    outputs = kernel(*device_inputs)
    if not isinstance(outputs, (list, tuple)):
        outputs = (outputs,)
    if isinstance(expected, torch.Tensor):
        expected = (expected,)

    assert len(outputs) == len(expected), f"expected {len(expected)} outputs, got {len(outputs)}"
    for index, (output, reference) in enumerate(zip(outputs, expected)):
        actual = from_device(ttnn, output)
        assert actual.dtype == output_dtype, f"output {index}: expected {output_dtype}, got {actual.dtype}"
        assert torch.isfinite(actual).all(), f"output {index} contains NaN or Inf"
        torch.testing.assert_close(
            actual.float(), reference.float(), rtol=rtol, atol=atol, msg=lambda message, i=index: f"output {i}: {message}"
        )
