"""Validate independent transport and dense attention references before device execution."""

import numpy as np
import pytest
import torch

from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
from testing.python.tenstorrent._support.multicore_cases import COMMUNICATION_CASES, FLASH, MIXED_FLASH, MULTICORE_CASES, multicore_case
from testing.python.tenstorrent._support.reference import interpret


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("name", MULTICORE_CASES)
def test_multicore_device_results(arch, name):
    case = multicore_case(name)
    device = lower_and_roundtrip(case.program, symbol="main", arch=arch).device
    inputs = [x.float().numpy() for x in case.inputs]
    for seed in range(3):
        tensors, _ = interpret(device, [*inputs, np.full(case.expected.shape, np.nan, "float32")], seed=seed)
        case.check(torch.from_numpy(tensors[-1]))


@pytest.mark.parametrize("name", COMMUNICATION_CASES)
def test_route_or_round_errors_are_observable(name):
    case = multicore_case(name)
    corrupted = case.expected.clone()
    if name == "point":
        corrupted.fill_(float("nan"))
    elif name == "orthogonal-loop":
        corrupted[-256:] = corrupted[:256]
    else:
        # Overwrite the second site or column payload with the first site or row.
        corrupted[32:64] = corrupted[:32]
    with pytest.raises(AssertionError):
        case.check(corrupted)


@pytest.mark.parametrize("panel", ["key", "value"])
def test_attention_rejects_replaying_first_panel(panel):
    case = multicore_case(FLASH)
    q, k, v = case.inputs
    stale = k if panel == "key" else v
    stale[:, :, 32:] = stale[:, :, :32]
    actual = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())
    with pytest.raises(AssertionError):
        case.check(actual)


def test_mixed_attention_detects_early_qk_rounding():
    case = multicore_case(MIXED_FLASH)
    q, k, v = (x.float() for x in case.inputs)
    scores = q[..., :32] @ k[..., :32].transpose(-2, -1)
    rounded = scores.bfloat16().float() + q[..., 32:] @ k[..., 32:].transpose(-2, -1)
    assert torch.all(rounded[:, :, 3] == 0)
    corrupted = (rounded / 8).softmax(-1) @ v
    with pytest.raises(AssertionError):
        case.check(corrupted)
