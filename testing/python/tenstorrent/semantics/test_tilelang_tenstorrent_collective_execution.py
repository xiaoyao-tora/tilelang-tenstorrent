"""Check per-core collective results in the executable Device IR model."""

import numpy as np
import pytest

from testing.python.tenstorrent._support.collective_cases import COLLECTIVE_CASES, collective_tensors, make_collective
from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
from testing.python.tenstorrent._support.reference import interpret


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("case", COLLECTIVE_CASES)
def test_collective_device_results(arch, case):
    options = COLLECTIVE_CASES[case]
    inputs, expected = collective_tensors(**options)
    device = lower_and_roundtrip(make_collective(**options), symbol="main", arch=arch).device
    tensors, _ = interpret(device, [inputs.float().numpy(), np.full(expected.shape, np.nan, "float32")])
    np.testing.assert_array_equal(tensors[1], expected.float().numpy())


@pytest.mark.parametrize("op", ["sum", "max", "min", "gather"])
def test_single_rank_collective_copies_to_the_destination(op):
    kind = "all_gather" if op == "gather" else "all_reduce"
    program = make_collective(kind, "grid", 2, nx=1, ny=1, op=op)
    device = lower_and_roundtrip(program, symbol="main", arch="wormhole_b0").device
    data = np.arange(64 * 32, dtype="float32").reshape(64, 32)
    tensors, _ = interpret(device, [data, np.full_like(data, np.nan)])
    np.testing.assert_array_equal(tensors[1], data)
