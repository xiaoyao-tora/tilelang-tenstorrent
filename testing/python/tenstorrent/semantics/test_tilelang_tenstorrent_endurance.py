"""Check progress reporting and stale-output detection independently of TTNN."""

import json

import pytest
import torch

from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
from testing.python.tenstorrent._support.endurance import ENDURANCE_CASES, TIMEOUT_SECONDS, run_endurance
from testing.python.tenstorrent._support.reference import interpret


@pytest.mark.parametrize("name", ENDURANCE_CASES)
@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
def test_endurance_device_results(tmp_path, name, arch):
    path = tmp_path / "progress.json"

    def prepare(program, initial):
        device = lower_and_roundtrip(program, symbol="main", arch=arch).device
        output = initial.numpy()

        def launch(value):
            step = json.loads(path.read_text())["last_completed"]
            arrays, _ = interpret(device, [value.numpy(), output], seed=step)
            output[:] = arrays[-1]
            return torch.from_numpy(output)

        return launch

    run_endurance(name, 3, arch, path, prepare)
    result = json.loads(path.read_text())
    assert result["status"] == "passed" and result["last_completed"] == result["rounds"] == 3
    assert result["timeout_seconds"] == TIMEOUT_SECONDS and result["elapsed_seconds"] > 0


@pytest.mark.parametrize("fault", ["stale", "exception"])
def test_endurance_preserves_last_checked_launch_on_failure(tmp_path, fault):
    path = tmp_path / "progress.json"

    def prepare(program, output):
        def launch(value):
            if torch.isnan(output).all():
                output.copy_(torch.cat([value + n for n in (2, 4, 6, 6)]))
            else:
                progress = json.loads(path.read_text())
                assert progress["status"] == "running" and progress["last_completed"] == 1
                if fault == "exception":
                    raise RuntimeError("launch failed")
            return output

        return launch

    with pytest.raises(RuntimeError if fault == "exception" else AssertionError):
        run_endurance("shared-2", 3, "wormhole_b0", path, prepare)
    result = json.loads(path.read_text())
    assert result["status"] == "failed" and result["last_completed"] == 1
    if fault == "stale":
        assert result["max_abs_err"] == 1


@pytest.mark.parametrize("rounds", [0, 10001])
def test_endurance_rejects_invalid_length(tmp_path, rounds):
    with pytest.raises(ValueError, match="TILELANG_TT_ENDURANCE_ROUNDS"):
        run_endurance("sum-grid", rounds, "blackhole", tmp_path / "progress.json", None)
