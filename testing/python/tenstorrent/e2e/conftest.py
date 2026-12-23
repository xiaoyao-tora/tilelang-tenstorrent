"""Fixtures shared by the Tenstorrent end-to-end numerical tests."""

from functools import partial

import pytest
import torch

from testing.python.tenstorrent.e2e.comm.runner import run_and_check


@pytest.fixture
def rand():
    """Generate repeatable inputs without changing the global PyTorch RNG."""
    generator = torch.Generator().manual_seed(42)

    def sample(*shape, low=-0.5, high=0.5, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=torch.float32).uniform_(low, high, generator=generator).to(dtype)

    return sample


@pytest.fixture
def check_kernel(ttnn_module, tt_device, tt_arch):
    return partial(run_and_check, ttnn_module, tt_device, tt_arch)
