"""Compile the TTNN transport and attention cases through the public JIT on both targets."""

import importlib.util
from pathlib import Path

import pytest
import torch

from testing.python.tenstorrent._support.multicore_cases import COMMUNICATION_CASES, FLASH, multicore_case
from testing.python.tenstorrent.hardware.utils import compile_kernel


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("name", (*COMMUNICATION_CASES, FLASH))
def test_multicore_jit(arch, name, monkeypatch):
    if any(importlib.util.find_spec(package) is None for package in ("ttl", "ttnn")):
        pytest.skip("requires the pinned TT-Lang compiler and TTNN")
    monkeypatch.setenv("TTLANG_COMPILE_ONLY", "1")
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    from ttl.ttl_api import CompiledTTNNKernel

    case = multicore_case(name)
    adapter = compile_kernel(case.program, arch).adapter
    metadata = adapter.device_artifact.metadata
    assert metadata.target_arch == arch
    assert metadata.launch_grid == ((2, 2) if name.startswith("orthogonal") else (2, 1))
    assert adapter.result_idx == [len(case.inputs)]
    for operand, host in zip(adapter.tensor_abi, (*case.inputs, case.expected), strict=True):
        assert operand.shape == tuple(host.shape)
        assert operand.dtype == ("bfloat16" if case.inputs[0].dtype == torch.bfloat16 else "float32")
    package = adapter.compiled_kernel
    assert isinstance(package, CompiledTTNNKernel)
    assert package.num_pipe_sync_semaphores > 0
    paths = {Path(path) for path, _ in package.kernel_paths}
    assert len(paths) == 3 and all(path.stat().st_size > 0 for path in paths)
