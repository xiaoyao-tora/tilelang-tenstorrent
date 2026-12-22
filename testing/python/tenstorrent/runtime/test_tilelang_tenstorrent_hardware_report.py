"""Acceptance evidence must distinguish skipped, interrupted and completed launches."""

import json
from types import SimpleNamespace

import pytest
import torch

from testing.python.tenstorrent.hardware.report import DeviceReport, check_close, observe, target_arch


def test_report_does_not_relabel_physical_architectures():
    assert target_arch("Arch.WORMHOLE_B0") == "wormhole_b0"
    assert target_arch("BLACKHOLE", "blackhole") == "blackhole"
    with pytest.raises(ValueError, match="detected blackhole"):
        target_arch("Blackhole", "wormhole_b0")
    assert target_arch(None, "wormhole_b0", simulator=True) == "wormhole_b0"


def test_report_records_actual_error_before_failure():
    measurements = []
    with observe(measurements):
        with pytest.raises(AssertionError):
            check_close(torch.tensor([2.5]), torch.tensor([1.0]), rtol=0, atol=0, seed=19)
        with pytest.raises(AssertionError):
            check_close(torch.tensor([float("nan")]), torch.tensor([1.0]), rtol=0, atol=0)
    assert measurements[0]["max_abs_err"] == 1.5
    assert measurements[0]["seed"] == 19
    assert measurements[1]["max_abs_err"] is None
    json.dumps(measurements, allow_nan=False)


def test_report_requires_successful_teardown(tmp_path):
    path = tmp_path / "result.json"
    sink = DeviceReport(path)
    item = SimpleNamespace(nodeid="case", get_closest_marker=lambda _: SimpleNamespace(args=(120,)))
    sink.pytest_collection_finish(SimpleNamespace(items=[item]))
    assert json.loads(path.read_text())["counts"] == {"not_run": 1}

    def stage(when, outcome):
        sink.pytest_runtest_logreport(
            SimpleNamespace(
                nodeid="case",
                when=when,
                duration=0.1,
                passed=outcome == "passed",
                skipped=outcome == "skipped",
                failed=outcome == "failed",
                user_properties=[("seed", 23)],
                longreprtext="diagnostic",
            )
        )
        return json.loads(path.read_text())["cases"]["case"]

    sink.pytest_runtest_logstart("case", None)
    assert stage("call", "passed")["status"] == "running"
    assert stage("teardown", "failed")["status"] == "failed"
    sink.pytest_collection_finish(SimpleNamespace(items=[item]))
    sink.pytest_runtest_logstart("case", None)
    assert stage("setup", "skipped")["status"] == "skipped"
    assert stage("teardown", "passed")["status"] == "skipped"
    sink.pytest_collection_finish(SimpleNamespace(items=[item]))
    sink.pytest_runtest_logstart("case", None)
    stage("call", "passed")
    result = stage("teardown", "passed")
    assert result["status"] == "passed" and result["properties"]["seed"] == 23
