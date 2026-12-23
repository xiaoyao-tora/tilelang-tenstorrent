"""Compare loop results with the same exact references used by the hardware tests."""

import numpy as np
import pytest

from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
from testing.python.tenstorrent._support.loop_cases import LOOP_CASES, loop_case
from testing.python.tenstorrent._support.reference import interpret


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("case", LOOP_CASES)
def test_device_loop_results(arch, case):
    program, inputs, expected = loop_case(case)
    device = lower_and_roundtrip(program, symbol="main", arch=arch).device
    args = [value.numpy() for value in inputs] + [np.full_like(value.numpy(), np.nan) for value in expected]
    for seed in range(3):
        tensors, _ = interpret(device, args, seed=seed)
        for actual, reference in zip(tensors[len(inputs) :], expected, strict=True):
            np.testing.assert_array_equal(actual, reference.numpy())


def test_interpreter_blocks_if_updated_state_cannot_fit():
    from testing.python.tenstorrent.device_ir.test_tilelang_tenstorrent_phase4_device import replace_group

    # Keep the two-block update protocol but remove the second slot.
    # Reserving before the previous generation is released must now stall.
    program, inputs, expected = loop_case("shared-2")
    device = lower_and_roundtrip(program, symbol="main", arch="wormhole_b0").device
    groups = list(device.attrs["tt.dfb_storage_groups"])
    (state,) = [i for i, group in enumerate(groups) if group.producer_slot == group.consumer_slot == "trisc"]
    groups[state] = replace_group(groups[state], block_count=1)
    broken = device.with_attr("tt.dfb_storage_groups", groups)
    with pytest.raises(AssertionError, match="Device streams deadlocked"):
        interpret(broken, [inputs[0].numpy(), np.full_like(expected[0].numpy(), np.nan)])
