"""Opt-in long runs on one compiled kernel and a fixed output allocation."""

import json
import os
from pathlib import Path

import pytest

from testing.python.tenstorrent._support.endurance import ENDURANCE_CASES, TIMEOUT_SECONDS, run_endurance
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device


@pytest.mark.timeout(TIMEOUT_SECONDS)
@pytest.mark.parametrize("name", ENDURANCE_CASES)
def test_endurance(request, tmp_path, ttnn_module, tt_device, tt_arch, name):
    raw = os.environ.get("TILELANG_TT_ENDURANCE_ROUNDS")
    if raw is None:
        pytest.skip("set TILELANG_TT_ENDURANCE_ROUNDS to run repeated collective and state checks")
    rounds = int(raw)
    directory = Path(os.environ.get("TILELANG_TT_ENDURANCE_DIR", tmp_path))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{tt_arch}-{name}.json"

    def prepare(program, initial):
        kernel = compile_kernel(program, tt_arch)
        output = to_device(ttnn_module, initial, tt_device)
        address = output.buffer_address()

        def launch(value):
            source = to_device(ttnn_module, value, tt_device)
            result = kernel(source, output)
            ttnn_module.synchronize_device(tt_device)
            assert result is output and result.buffer_address() == address
            return from_device(ttnn_module, output)

        return launch

    request.node.user_properties.extend([("progress_file", str(path)), ("rtol", 0), ("atol", 0)])
    try:
        run_endurance(name, rounds, tt_arch, path, prepare)
    finally:
        if path.exists():
            request.node.user_properties.extend(json.loads(path.read_text(encoding="utf-8")).items())
