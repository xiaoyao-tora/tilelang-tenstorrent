"""Run mixed-precision workloads through the public TTNN adapter."""

import pytest
import torch

from testing.python.tenstorrent._support.reduction_cases import REDUCTION_CASES, reduction_case
from testing.python.tenstorrent.hardware.utils import assert_close, compile_kernel, from_device, to_device


@pytest.mark.timeout(120)
@pytest.mark.parametrize("case_id,overrides", REDUCTION_CASES)
def test_reduction_workload(ttnn_module, tt_device, tt_arch, case_id, overrides):
    program, inputs, expected = reduction_case(case_id, overrides)
    kernel = compile_kernel(program, tt_arch)
    tensors = [to_device(ttnn_module, value, tt_device) for value in inputs]
    result = kernel(*tensors)
    outputs = (result,) if len(expected) == 1 else result
    for tensor, ref in zip(outputs, expected, strict=True):
        actual = from_device(ttnn_module, tensor)
        assert actual.dtype == ref.dtype
        if case_id in ("rms_norm.default", "softmax.default"):
            # An absolute tolerance of 0.08 would accept all-zero probabilities or a dropped small RMSNorm row.
            torch.testing.assert_close(actual.float(), ref.float(), rtol=0.02, atol=5e-4)
        else:
            assert_close(actual, ref, "bfloat16" if ref.dtype == torch.bfloat16 else "float32")
        if case_id == "softmax.default":
            torch.testing.assert_close(actual.float().sum(1), torch.ones(actual.shape[0]), rtol=0, atol=0.01)
        if case_id == "rms_norm.default":
            assert torch.count_nonzero(actual[0]) == 0
