"""Check lowered Device IR against whole-tensor formulas without a TT device."""

import numpy as np
import pytest
import torch
from tilelang import tvm
from tilelang.tenstorrent import device_ir as D
from tilelang.tenstorrent import lower_tenstorrent_ir

from testing.python.tenstorrent._support.reduction_cases import REDUCTION_CASES, reduction_case
from testing.python.tenstorrent._support.reference import interpret_values


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("case_id,overrides", REDUCTION_CASES)
def test_reduction_workload_values(case_id, overrides, arch):
    program, inputs, expected = reduction_case(case_id, overrides)
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    mod = D.expand_current_device_tables(lower_tenstorrent_ir(tvm.IRModule({"main": program}), target))
    tensors = [t.float().numpy() for t in inputs] + [np.full(t.shape, np.nan, np.float32) for t in expected]
    arrays, snapshots = interpret_values(mod, tensors)
    outputs = arrays[len(inputs) :]
    for actual, ref in zip(outputs, expected, strict=True):
        np.testing.assert_allclose(actual, ref.float().numpy(), rtol=8e-3 if ref.dtype == torch.bfloat16 else 5e-6, atol=1e-6)
    if case_id == "layer_norm.multicore":
        variance, mean = torch.var_mean(inputs[0].float(), dim=1, keepdim=True, correction=0)
        for name, ref in (("row_sum", mean), ("row_variance_sum", variance)):
            values = [v for v in mod.attrs["tt.compute_value_table"] if v.buffer.name == name]
            assert len(values) == 2 and all(str(v.buffer.dtype) == "float32" for v in values)
            rows = np.concatenate([snapshots[int(v.value_id)] for v in values])
            np.testing.assert_allclose(rows / inputs[0].shape[1], ref.numpy(), rtol=2e-6, atol=1e-7)
    if case_id == "softmax.default":
        np.testing.assert_allclose(outputs[0].sum(1), 1.0, atol=4e-3)
